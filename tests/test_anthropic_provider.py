"""The Anthropic provider's mapping to and from the Messages API, against a fake SDK client."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import anthropic
import pytest

from faultfinder.agent.anthropic_provider import AnthropicProvider
from faultfinder.agent.model import (
    Message,
    ModelError,
    ModelRequest,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
)


class _FakeMessages:
    def __init__(self, result: object) -> None:
        self.result = result
        self.params: dict[str, Any] = {}

    def create(self, **params: Any) -> object:
        self.params = params
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def _provider(result: object) -> tuple[AnthropicProvider, _FakeMessages]:
    provider = AnthropicProvider(api_key="test-key")
    fake = _FakeMessages(result)
    provider._client = SimpleNamespace(messages=fake)  # type: ignore[assignment]
    return provider, fake


REQUEST = ModelRequest(
    model="claude-sonnet-5-5",
    system="be careful",
    messages=[
        Message(role="user", content=[TextBlock(text="alert")]),
        Message(role="assistant", content=[ToolUseBlock(id="t1", name="list_deploys", input={})]),
        Message(role="user", content=[ToolResultBlock(tool_use_id="t1", content="none", is_error=False)]),
    ],
    tools=[ToolSpec(name="list_deploys", description="d", input_schema={"type": "object", "properties": {}})],
    max_tokens=1000,
    effort="low",
)


def test_request_mapping_and_response_conversion() -> None:
    message = SimpleNamespace(
        id="msg_1",
        model="claude-sonnet-5-5",
        stop_reason="tool_use",
        content=[
            SimpleNamespace(type="thinking", thinking="hmm", signature="sig"),
            SimpleNamespace(type="text", text="Looking."),
            SimpleNamespace(type="tool_use", id="t2", name="show_deploy", input={"id": "abc"}),
        ],
        usage=SimpleNamespace(
            input_tokens=10, output_tokens=5, cache_read_input_tokens=900, cache_creation_input_tokens=None
        ),
    )
    provider, fake = _provider(message)
    response = provider.complete(REQUEST)

    assert fake.params["cache_control"] == {"type": "ephemeral"}
    assert fake.params["output_config"] == {"effort": "low"}
    assert "temperature" not in fake.params  # rejected by the 2026-10-21 API
    assert fake.params["messages"][2]["content"][0] == {
        "type": "tool_result",
        "tool_use_id": "t1",
        "content": "none",
        "is_error": False,
    }
    assert [type(b) for b in response.content] == [ThinkingBlock, TextBlock, ToolUseBlock]
    assert response.stop_reason == "tool_use"
    assert (response.usage.input_tokens, response.usage.cache_read_tokens, response.usage.cache_write_tokens) == (
        10,
        900,
        0,
    )


def test_sdk_tracing_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """Our own spans cover model calls; the SDK's would count every token twice."""
    seen: dict[str, Any] = {}
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kwargs: seen.update(kwargs))
    AnthropicProvider(api_key="test-key")
    assert seen["open_telemetry"] is False


def test_unknown_stop_reasons_map_to_other() -> None:
    usage = SimpleNamespace(input_tokens=1, output_tokens=1, cache_read_input_tokens=0, cache_creation_input_tokens=0)
    message = SimpleNamespace(id="m", model="x", stop_reason="pause_turn", content=[], usage=usage)
    assert _provider(message)[0].complete(REQUEST).stop_reason == "other"


def test_api_errors_become_model_errors() -> None:
    error = anthropic.APIConnectionError(request=SimpleNamespace())  # type: ignore[arg-type]
    with pytest.raises(ModelError, match="APIConnectionError"):
        _provider(error)[0].complete(REQUEST)
