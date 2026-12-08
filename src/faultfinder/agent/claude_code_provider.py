"""Claude through a locally installed, logged-in Claude Code CLI, as a ``Provider``.

Each agent turn is one headless call, ``claude -p``, with:
- our system prompt instead of Claude Code's (``--system-prompt``), plus a section describing the tools;
- no built-in tools, no MCP servers, no settings, plugins, hooks or slash commands, no saved session,
  and an empty working directory, so nothing from the machine's setup reaches the model;
- a JSON schema for the reply (``--json-schema``): the model returns a short plan and the tool calls it
  wants, and the agent loop runs them exactly as it runs native tool calls from the API.

The conversation so far is rendered as text in the single user message. This keeps our loop in
charge of every step, limit and span, at the cost of native tool calling and of prompt caching for
the conversation (the system prompt and tool list are still cached by Claude Code).

Billing: with a Claude subscription login this costs no money. The ``cost_usd`` figures in traces
and reports are the API list price of the same tokens, labelled as such, not an amount spent. If
``ANTHROPIC_API_KEY`` is set, Claude Code bills that key instead, so this provider refuses to run.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from typing import Any

from faultfinder.agent.model import (
    Block,
    DeadlineExceeded,
    Message,
    ModelError,
    ModelRequest,
    ModelResponse,
    TextBlock,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
    TransientModelError,
    Usage,
    call_with_retries,
)

TIMEOUT_S = 600
MAX_CALLS_PER_TURN = 6
RETRY_DELAYS_S = (5.0, 20.0)  # waits before the second and third attempt at a call that failed transiently
_TRANSIENT_STATUS = frozenset({429, 500, 502, 503, 529})


class ClaudeCodeUnavailable(RuntimeError):
    """The CLI is missing, or an API key in the environment would be billed instead of the subscription."""


def _reply_schema(tools: list[ToolSpec]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            # Named and described as a short plan: a field asking for "your reasoning" reads as a request
            # for the model's private chain of thought, which Claude declines.
            "plan": {"type": "string", "description": "One or two sentences: what you will check next and why"},
            "calls": {
                "type": "array",
                "maxItems": MAX_CALLS_PER_TURN,
                "items": {
                    "type": "object",
                    "properties": {
                        "tool": {"type": "string", "enum": [t.name for t in tools]},
                        "input_json": {"type": "string", "description": "The tool's input as a JSON object"},
                    },
                    "required": ["tool", "input_json"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["plan", "calls"],
        "additionalProperties": False,
    }


def _tool_section(tools: list[ToolSpec]) -> str:
    lines = [
        "\n\n# Tools",
        "You act only through these tools. Each turn, reply with a short plan and the tool calls to make now "
        f"(up to {MAX_CALLS_PER_TURN}; calls in one turn run in order and you see all results next turn). "
        "Give each call's input as a JSON object string matching the tool's schema.",
    ]
    lines.extend(f"\n## {t.name}\n{t.description}\nInput schema: {json.dumps(t.input_schema)}" for t in tools)
    return "\n".join(lines)


def _render(block: Block) -> str:
    if isinstance(block, TextBlock):
        return block.text
    if isinstance(block, ToolUseBlock):
        return f"[call {block.id}] {block.name} {json.dumps(block.input)}"
    if isinstance(block, ToolResultBlock):
        flag = " (error)" if block.is_error else ""
        return f"[result {block.tool_use_id}]{flag}\n{block.content}"
    return ""


def render_conversation(messages: list[Message]) -> str:
    """The whole conversation as one text: the briefing, then each turn's plan, calls and results."""
    parts = []
    for i, message in enumerate(messages):
        body = "\n".join(text for b in message.content if (text := _render(b)))
        if i == 0:
            parts.append(body)
        elif message.role == "assistant":
            parts.append(f"=== Your turn {(i + 1) // 2} ===\n{body}")
        else:
            parts.append(f"=== Results ===\n{body}")
    parts.append("=== Next step ===\nReply with a short plan and the next tool calls.")
    return "\n\n".join(parts)


class ClaudeCodeProvider:
    name = "claude-code"

    def __init__(self, executable: str = "claude") -> None:
        found = shutil.which(executable)
        if found is None:
            raise ClaudeCodeUnavailable(f"{executable!r} is not on PATH; install Claude Code and log in")
        if os.environ.get("ANTHROPIC_API_KEY"):
            raise ClaudeCodeUnavailable("ANTHROPIC_API_KEY is set, so Claude Code would bill it; unset it first")
        self.executable = found

    def command(self, request: ModelRequest) -> list[str]:
        cmd = [
            self.executable, "-p", "--output-format", "json", "--model", request.model,
            "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence",
            "--disable-slash-commands", "--system-prompt", request.system + _tool_section(request.tools),
            "--json-schema", json.dumps(_reply_schema(request.tools)),
        ]  # fmt: skip
        if request.effort:
            cmd += ["--effort", request.effort]
        return cmd

    def complete(self, request: ModelRequest, *, deadline: float | None = None) -> ModelResponse:
        """One call, retried on transient failures while the deadline allows. A failure that persists is raised."""
        return call_with_retries(lambda left: self._call(request, left), RETRY_DELAYS_S, deadline)

    def _call(self, request: ModelRequest, time_left: float | None) -> ModelResponse:
        timeout = TIMEOUT_S if time_left is None else min(TIMEOUT_S, time_left)
        with tempfile.TemporaryDirectory(prefix="faultfinder-cc-") as cwd:
            try:
                done = subprocess.run(
                    self.command(request),
                    input=render_conversation(request.messages),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=timeout,
                    cwd=cwd,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                if timeout < TIMEOUT_S:
                    raise DeadlineExceeded(f"claude -p was stopped at the run's deadline ({timeout:.0f} s)") from exc
                raise TransientModelError(f"claude -p did not answer within {TIMEOUT_S} s") from exc
        return parse_result(done.stdout, done.stderr, turn=len(request.messages) // 2 + 1, exit_code=done.returncode)


def parse_result(stdout: str, stderr: str, *, turn: int, exit_code: int = 0) -> ModelResponse:
    """Turn the CLI's JSON result into a ``ModelResponse``. Tool-call ids are stable per turn."""
    try:
        result = json.loads(stdout)
    except json.JSONDecodeError as exc:
        tail = (stderr or stdout).strip().splitlines()[-1:] or ["no output"]
        raise TransientModelError(f"claude -p failed (exit {exit_code}): {tail[0]}") from exc
    if not isinstance(result, dict):
        raise ModelError(f"claude -p returned JSON that is not an object: {type(result).__name__}")
    if result.get("is_error") or result.get("subtype") != "success":
        message = f"claude -p failed: {result.get('subtype')}: {str(result.get('result', ''))[:300]}"
        if result.get("api_error_status") in _TRANSIENT_STATUS:
            raise TransientModelError(message)
        raise ModelError(message)
    if result.get("stop_reason") == "refusal":
        return ModelResponse(
            id=str(result.get("session_id", "")), model="", content=[], stop_reason="refusal", usage=Usage()
        )
    reply = result.get("structured_output")
    if not isinstance(reply, dict):
        raise ModelError("claude -p returned no structured output")

    content: list[Block] = []
    if plan := str(reply.get("plan", "")).strip():
        content.append(TextBlock(text=plan))
    for i, call in enumerate(reply.get("calls", [])):
        try:
            arguments = json.loads(call["input_json"])
        except (json.JSONDecodeError, TypeError):
            arguments = None
        if not isinstance(arguments, dict):
            # Passed on as-is; the tool rejects it and the model sees why, as with any bad input.
            arguments = {"unparsed_input": str(call.get("input_json"))}
        content.append(ToolUseBlock(id=f"cc{turn}_{i}", name=str(call["tool"]), input=arguments))

    raw = result.get("usage", {})
    models = list(result.get("modelUsage", {}))
    return ModelResponse(
        id=str(result.get("session_id", "")),
        model=models[0] if models else "",
        content=content,
        stop_reason="tool_use" if any(isinstance(b, ToolUseBlock) for b in content) else "end_turn",
        usage=Usage(
            input_tokens=int(raw.get("input_tokens", 0)),
            output_tokens=int(raw.get("output_tokens", 0)),
            cache_read_tokens=int(raw.get("cache_read_input_tokens", 0)),
            cache_write_tokens=int(raw.get("cache_creation_input_tokens", 0)),
        ),
        latency_ms=float(result.get("duration_ms", 0)),
    )
