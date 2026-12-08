"""The Anthropic Messages API as a ``Provider``.

Prompt caching uses the API's top-level ``cache_control``, which marks the last cacheable block,
so every turn re-reads the tools, the system prompt and the conversation so far from cache.
The SDK's own OpenTelemetry spans are switched off: this project emits provider-neutral spans
itself (``faultfinder.tracing``), and two sets would double-count tokens.

Retries are this provider's, not the SDK's, so that each attempt and each wait can be bounded by the
run's deadline. The cost is that a rate limit's ``retry-after`` header is not read.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import anthropic

from faultfinder.agent.model import (
    Block,
    DeadlineExceeded,
    ModelError,
    ModelRequest,
    ModelResponse,
    RedactedThinkingBlock,
    StopReason,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
    TransientModelError,
    Usage,
    call_with_retries,
)

RETRY_DELAYS_S = (1.0, 4.0, 15.0, 30.0)
_TRANSIENT_STATUS = frozenset({408, 409, 429}) | frozenset(range(500, 600))
_STOP_REASONS: dict[str, StopReason] = {
    "end_turn": "end_turn",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "refusal": "refusal",
    "model_context_window_exceeded": "context_exceeded",
}


class AnthropicProvider:
    name = "anthropic"

    def __init__(
        self, api_key: str | None = None, *, retry_delays_s: Sequence[float] = RETRY_DELAYS_S, timeout_s: float = 120.0
    ) -> None:
        self._client = anthropic.Anthropic(api_key=api_key, max_retries=0, timeout=timeout_s, open_telemetry=False)
        self.retry_delays_s = tuple(retry_delays_s)
        self.timeout_s = timeout_s

    def complete(self, request: ModelRequest, *, deadline: float | None = None) -> ModelResponse:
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
        return call_with_retries(lambda left: self._create(params, left), self.retry_delays_s, deadline)

    def _create(self, params: dict[str, Any], time_left: float | None) -> ModelResponse:
        timeout = self.timeout_s if time_left is None else min(self.timeout_s, time_left)
        started = time.perf_counter()
        try:
            message = self._client.messages.create(**params, timeout=timeout)
        except anthropic.APITimeoutError as exc:
            if timeout < self.timeout_s:
                raise DeadlineExceeded(f"the API call was stopped at the run's deadline ({timeout:.0f} s)") from exc
            raise TransientModelError(f"{type(exc).__name__}: {exc}") from exc
        except anthropic.APIError as exc:
            transient = isinstance(exc, anthropic.APIConnectionError) or (
                isinstance(exc, anthropic.APIStatusError) and exc.status_code in _TRANSIENT_STATUS
            )
            raise (TransientModelError if transient else ModelError)(f"{type(exc).__name__}: {exc}") from exc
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
