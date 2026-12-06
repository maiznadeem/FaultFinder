"""The Anthropic Messages API as a ``Provider``.

Prompt caching uses the API's top-level ``cache_control``, which marks the last cacheable block,
so every turn re-reads the tools, the system prompt and the conversation so far from cache.
The SDK's own OpenTelemetry spans are switched off: this project emits provider-neutral spans
itself (``faultfinder.tracing``), and two sets would double-count tokens.
"""

from __future__ import annotations

import time
from typing import Any

import anthropic

from faultfinder.agent.model import (
    Block,
    ModelError,
    ModelRequest,
    ModelResponse,
    RedactedThinkingBlock,
    StopReason,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
    Usage,
)

_STOP_REASONS: dict[str, StopReason] = {
    "end_turn": "end_turn",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "refusal": "refusal",
    "model_context_window_exceeded": "context_exceeded",
}


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str | None = None, *, max_retries: int = 4, timeout_s: float = 120.0) -> None:
        self._client = anthropic.Anthropic(
            api_key=api_key, max_retries=max_retries, timeout=timeout_s, open_telemetry=False
        )

    def complete(self, request: ModelRequest) -> ModelResponse:
        params: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_tokens,
            "system": request.system,
            "messages": [m.model_dump(mode="json") for m in request.messages],
            "tools": [t.model_dump(mode="json") for t in request.tools],
            "cache_control": {"type": "ephemeral"},
        }
        if request.effort is not None:
            params["output_config"] = {"effort": request.effort}
        started = time.perf_counter()
        try:
            message = self._client.messages.create(**params)
        except anthropic.APIError as exc:
            raise ModelError(f"{type(exc).__name__}: {exc}") from exc
        latency = (time.perf_counter() - started) * 1000
        usage = message.usage
        return ModelResponse(
            id=message.id,
            model=message.model,
            content=[block for raw in message.content if (block := _convert(raw)) is not None],
            stop_reason=_STOP_REASONS.get(str(message.stop_reason), "other"),
            usage=Usage(
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_tokens=usage.cache_read_input_tokens or 0,
                cache_write_tokens=usage.cache_creation_input_tokens or 0,
            ),
            latency_ms=round(latency, 1),
        )


def _convert(raw: Any) -> Block | None:
    kind = getattr(raw, "type", None)
    if kind == "text":
        return TextBlock(text=raw.text)
    if kind == "tool_use":
        return ToolUseBlock(id=raw.id, name=raw.name, input=dict(raw.input))
    if kind == "thinking":
        return ThinkingBlock(thinking=raw.thinking, signature=raw.signature)
    if kind == "redacted_thinking":
        return RedactedThinkingBlock(data=raw.data)
    return None
