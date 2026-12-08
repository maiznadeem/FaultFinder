"""Provider-neutral types for talking to a model with tools.

The agent loop only sees these types. A provider (Anthropic, a recording, a test script) turns a
``ModelRequest`` into a ``ModelResponse``. Keeping this seam small is what makes record/replay and
swapping providers cheap.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable, Sequence
from typing import Annotated, Any, Literal, Protocol

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class TextBlock(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ThinkingBlock(BaseModel):
    """Model reasoning. Kept verbatim in the history, because the API requires it back unchanged."""

    type: Literal["thinking"] = "thinking"
    thinking: str
    signature: str = ""


class RedactedThinkingBlock(BaseModel):
    """Reasoning the provider returns encrypted. Passed back unchanged like ``ThinkingBlock``."""

    type: Literal["redacted_thinking"] = "redacted_thinking"
    data: str


class ToolUseBlock(BaseModel):
    type: Literal["tool_use"] = "tool_use"
    id: str
    name: str
    input: dict[str, Any]


class ToolResultBlock(BaseModel):
    type: Literal["tool_result"] = "tool_result"
    tool_use_id: str
    content: str
    is_error: bool = False


Block = Annotated[
    TextBlock | ThinkingBlock | RedactedThinkingBlock | ToolUseBlock | ToolResultBlock, Field(discriminator="type")
]


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: list[Block]


class ToolSpec(BaseModel):
    name: str
    description: str
    input_schema: dict[str, Any]


class ModelRequest(BaseModel):
    model: str
    system: str
    messages: list[Message]
    tools: list[ToolSpec]
    max_tokens: int = 4096
    effort: Literal["low", "medium", "high"] | None = None
    sample: int = Field(default=0, ge=0, exclude=True)
    """Which repeat of a run this request belongs to. Never sent to the model; it only keeps repeats apart."""

    def digest(self) -> str:
        """A stable hash of everything that determines the model's answer, and of the sample.

        Sample 0 leaves the hash exactly as it was before samples existed, so every older recording still replays.
        """
        payload = self.model_dump(mode="json")
        if self.sample:
            payload["sample"] = self.sample
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


StopReason = Literal["end_turn", "tool_use", "max_tokens", "refusal", "context_exceeded", "other"]


class Usage(BaseModel):
    """Token counts as billed. ``input_tokens`` excludes cache reads and writes, as in the Anthropic API."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    @property
    def total_input(self) -> int:
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
        )


class ModelResponse(BaseModel):
    id: str
    model: str
    content: list[Block]
    stop_reason: StopReason
    usage: Usage
    latency_ms: float = 0.0
    replayed: bool = Field(default=False, exclude=True)
    """Answered from a recording rather than by a model; such a response cost nothing now."""

    @property
    def tool_uses(self) -> list[ToolUseBlock]:
        return [b for b in self.content if isinstance(b, ToolUseBlock)]

    @property
    def text(self) -> str:
        return "\n".join(b.text for b in self.content if isinstance(b, TextBlock))


class ModelError(RuntimeError):
    """The provider failed after its own retries (network, rate limit, server error)."""


class TransientModelError(ModelError):
    """A failure worth retrying: no answer in time, unreadable output, an overload or a server error."""


class DeadlineExceeded(ModelError):
    """The caller's deadline passed before the provider could answer."""


class Provider(Protocol):
    """Anything that can answer a ``ModelRequest``.

    ``deadline`` is a ``time.monotonic()`` value. A provider that calls a model bounds every attempt, and every
    wait between attempts, by it, so a call ends at most a few seconds after the deadline (the time it takes to
    stop a subprocess or drop a connection) with an answer, ``DeadlineExceeded`` or another ``ModelError``.
    """

    name: str

    def complete(self, request: ModelRequest, *, deadline: float | None = None) -> ModelResponse: ...


def call_with_retries[T](
    attempt: Callable[[float | None], T], delays: Sequence[float], deadline: float | None = None
) -> T:
    """Run ``attempt(time_left)``; after a ``TransientModelError``, wait the next delay and try again.

    ``time_left`` is the seconds until ``deadline`` (None without one). A retry whose wait would reach the
    deadline is not made: the last error is raised instead.
    """
    for delay in (*delays, None):
        left = None if deadline is None else deadline - time.monotonic()
        if left is not None and left <= 0:
            raise DeadlineExceeded("the run's deadline passed before the model call")
        try:
            return attempt(left)
        except TransientModelError as exc:
            if delay is None or (deadline is not None and time.monotonic() + delay >= deadline):
                raise
            logger.warning("%s; retrying in %.0f s", exc, delay)
            time.sleep(delay)
    raise AssertionError("unreachable")
