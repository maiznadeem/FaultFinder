"""Provider-neutral types for talking to a model with tools.

The agent loop only sees these types. A provider (Anthropic, a recording, a test script) turns a
``ModelRequest`` into a ``ModelResponse``. Keeping this seam small is what makes record/replay and
swapping providers cheap.
"""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Any, Literal, Protocol

from pydantic import BaseModel, Field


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

    def digest(self) -> str:
        """A stable hash of everything that determines the model's answer."""
        return hashlib.sha256(json.dumps(self.model_dump(mode="json"), sort_keys=True).encode()).hexdigest()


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

    @property
    def tool_uses(self) -> list[ToolUseBlock]:
        return [b for b in self.content if isinstance(b, ToolUseBlock)]

    @property
    def text(self) -> str:
        return "\n".join(b.text for b in self.content if isinstance(b, TextBlock))


class ModelError(RuntimeError):
    """The provider failed after its own retries (network, rate limit, server error)."""


class Provider(Protocol):
    """Anything that can answer a ``ModelRequest``."""

    name: str

    def complete(self, request: ModelRequest) -> ModelResponse: ...
