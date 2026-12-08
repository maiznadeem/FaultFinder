"""The Claude Code provider: the command it runs, the conversation it sends, the reply it parses."""

from __future__ import annotations

import json
import subprocess
import time

import pytest

from faultfinder.agent.claude_code_provider import (
    ClaudeCodeProvider,
    ClaudeCodeUnavailable,
    parse_result,
    render_conversation,
)
from faultfinder.agent.model import (
    DeadlineExceeded,
    Message,
    ModelError,
    ModelRequest,
    TextBlock,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
)

TOOLS = [ToolSpec(name="list_deploys", description="List deploys.", input_schema={"type": "object", "properties": {}})]


def _result(structured: object, **extra: object) -> str:
    """The shape `claude -p --output-format json` prints (trimmed to the fields we read)."""
    body = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "session_id": "s-1",
        "duration_ms": 5440,
        "usage": {
            "input_tokens": 2,
            "output_tokens": 1022,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 1194,
        },
        "modelUsage": {"claude-haiku-5-5": {}},
        "structured_output": structured,
    }
    body.update(extra)
    return json.dumps(body)


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> ClaudeCodeProvider:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("shutil.which", lambda name: f"/bin/{name}")
    return ClaudeCodeProvider()


def test_command_isolates_the_call_from_the_machine_setup(provider: ClaudeCodeProvider) -> None:
    request = ModelRequest(model="claude-haiku-5-5", system="SYS", messages=[], tools=TOOLS, effort="low")
    cmd = provider.command(request)
    flags = " ".join(cmd)
    for flag in (
        "--tools  --strict-mcp-config",
        "--setting-sources  --no-session-persistence",
        "--disable-slash-commands",
    ):
        assert flag in flags
    system = cmd[cmd.index("--system-prompt") + 1]
    assert system.startswith("SYS") and "## list_deploys" in system
    schema = json.loads(cmd[cmd.index("--json-schema") + 1])
    assert schema["properties"]["calls"]["items"]["properties"]["tool"]["enum"] == ["list_deploys"]
    assert "reasoning" not in json.dumps(schema)  # Claude declines fields that ask for its private reasoning
    assert cmd[-2:] == ["--effort", "low"]


def test_an_api_key_in_the_environment_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """Claude Code would silently bill the key instead of the subscription."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setattr("shutil.which", lambda name: f"/bin/{name}")
    with pytest.raises(ClaudeCodeUnavailable, match="ANTHROPIC_API_KEY"):
        ClaudeCodeProvider()


def test_conversation_is_rendered_turn_by_turn() -> None:
    messages = [
        Message(role="user", content=[TextBlock(text="ALERT x")]),
        Message(
            role="assistant",
            content=[TextBlock(text="check deploys"), ToolUseBlock(id="cc1_0", name="list_deploys", input={})],
        ),
        Message(role="user", content=[ToolResultBlock(tool_use_id="cc1_0", content="abc123 09:08", is_error=False)]),
    ]
    text = render_conversation(messages)
    assert text.startswith("ALERT x\n\n=== Your turn 1 ===\ncheck deploys\n[call cc1_0] list_deploys {}")
    assert "=== Results ===\n[result cc1_0]\nabc123 09:08" in text
    assert text.endswith("Reply with a short plan and the next tool calls.")


def test_reply_becomes_tool_calls_with_stable_ids() -> None:
    reply = {
        "plan": "Look at deploys.",
        "calls": [{"tool": "list_deploys", "input_json": "{}"}, {"tool": "list_deploys", "input_json": "not json"}],
    }
    response = parse_result(_result(reply), "", turn=3)
    assert response.text == "Look at deploys."
    uses = response.tool_uses
    assert [u.id for u in uses] == ["cc3_0", "cc3_1"]
    assert uses[1].input == {"unparsed_input": "not json"}  # the tool rejects it and the model sees why
    assert response.stop_reason == "tool_use"
    assert (response.usage.output_tokens, response.usage.cache_write_tokens) == (1022, 1194)
    assert response.model == "claude-haiku-5-5"


def test_no_calls_means_end_of_turn() -> None:
    assert parse_result(_result({"plan": "done", "calls": []}), "", turn=1).stop_reason == "end_turn"


@pytest.mark.parametrize(
    ("stdout", "message"),
    [
        ("not json", "claude -p failed"),
        (_result(None, subtype="error_max_turns", is_error=True), "error_max_turns"),
        (_result(None), "no structured output"),
    ],
)
def test_failures_become_model_errors(stdout: str, message: str) -> None:
    with pytest.raises(ModelError, match=message):
        parse_result(stdout, "boom", turn=1)


def test_refusals_are_reported_as_refusals() -> None:
    assert parse_result(_result(None, stop_reason="refusal"), "", turn=1).stop_reason == "refusal"


def test_transient_failures_are_retried(provider: ClaudeCodeProvider, monkeypatch: pytest.MonkeyPatch) -> None:
    outputs = iter(
        ["", _result(None, is_error=True, subtype="error", api_error_status=529), _result({"plan": "p", "calls": []})]
    )
    monkeypatch.setattr(provider, "_call", lambda request, left: parse_result(next(outputs), "", turn=1))
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    request = ModelRequest(model="m", system="s", messages=[], tools=TOOLS)
    assert provider.complete(request).stop_reason == "end_turn"


def test_persistent_failures_surface(provider: ClaudeCodeProvider, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(provider, "_call", lambda request, left: parse_result("", "", turn=1, exit_code=1))
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    with pytest.raises(ModelError, match="exit 1"):
        provider.complete(ModelRequest(model="m", system="s", messages=[], tools=TOOLS))


def test_non_transient_errors_are_not_retried(provider: ClaudeCodeProvider, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def once(request: ModelRequest, left: float | None) -> object:
        calls.append(1)
        return parse_result(_result(None, is_error=True, subtype="error", api_error_status=400), "", turn=1)

    monkeypatch.setattr(provider, "_call", once)
    with pytest.raises(ModelError):
        provider.complete(ModelRequest(model="m", system="s", messages=[], tools=TOOLS))
    assert len(calls) == 1


def test_a_call_is_stopped_at_the_deadline(provider: ClaudeCodeProvider, monkeypatch: pytest.MonkeyPatch) -> None:
    timeouts: list[float] = []

    def hangs(*args: object, timeout: float, **kwargs: object) -> object:
        timeouts.append(timeout)
        raise subprocess.TimeoutExpired("claude", timeout)

    monkeypatch.setattr("subprocess.run", hangs)
    request = ModelRequest(model="m", system="s", messages=[], tools=TOOLS)
    with pytest.raises(DeadlineExceeded):
        provider.complete(request, deadline=time.monotonic() + 30)
    assert len(timeouts) == 1 and timeouts[0] <= 30  # not the 600 s a call may take without a deadline


def test_no_retry_waits_past_the_deadline(provider: ClaudeCodeProvider, monkeypatch: pytest.MonkeyPatch) -> None:
    slept: list[float] = []
    monkeypatch.setattr(provider, "_call", lambda request, left: parse_result("", "", turn=1, exit_code=1))
    monkeypatch.setattr("time.sleep", slept.append)
    request = ModelRequest(model="m", system="s", messages=[], tools=TOOLS)
    with pytest.raises(ModelError, match="exit 1"):
        provider.complete(request, deadline=time.monotonic() + 3)  # the first retry would wait 5 s
    assert slept == []


def test_a_json_reply_that_is_not_an_object_is_a_model_error() -> None:
    with pytest.raises(ModelError, match="not an object"):
        parse_result("[1, 2]", "", turn=1)
