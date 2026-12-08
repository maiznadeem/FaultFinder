"""The Anthropic provider's mapping to and from the Messages API, against a fake SDK client."""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest

from faultfinder.agent.anthropic_provider import AnthropicProvider
from faultfinder.agent.model import (
    DeadlineExceeded,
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
    """Answers with each result in turn (the last one repeats); raises the ones that are exceptions."""

    def __init__(self, *results: object) -> None:
        self.results = list(results)
        self.params: dict[str, Any] = {}
        self.calls = 0

    def create(self, **params: Any) -> object:
        self.params = params
        result = self.results[min(self.calls, len(self.results) - 1)]
        self.calls += 1
        if isinstance(result, Exception):
            raise result
        return result


def _provider(*results: object, delays: tuple[float, ...] = ()) -> tuple[AnthropicProvider, _FakeMessages]:
    provider = AnthropicProvider(api_key="test-key", retry_delays_s=delays)
    fake = _FakeMessages(*results)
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


def _message() -> object:
    usage = SimpleNamespace(input_tokens=1, output_tokens=1, cache_read_input_tokens=0, cache_creation_input_tokens=0)
    return SimpleNamespace(id="m", model="x", stop_reason="end_turn", content=[], usage=usage)


def test_transient_errors_are_retried_and_others_are_not(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    overloaded = anthropic.InternalServerError("overloaded", response=_response(529), body=None)
    provider, fake = _provider(overloaded, _message(), delays=(1.0,))
    assert provider.complete(REQUEST).stop_reason == "end_turn"
    assert fake.calls == 2

    bad = anthropic.BadRequestError("bad", response=_response(400), body=None)
    provider, fake = _provider(bad, _message(), delays=(1.0,))
    with pytest.raises(ModelError, match="BadRequestError"):
        provider.complete(REQUEST)
    assert fake.calls == 1


def test_each_attempt_is_bounded_by_the_deadline() -> None:
    provider, fake = _provider(_message())
    provider.complete(REQUEST, deadline=time.monotonic() + 30)
    assert fake.params["timeout"] <= 30  # not the provider's 120 s

    timed_out = anthropic.APITimeoutError(request=SimpleNamespace())  # type: ignore[arg-type]
    provider, fake = _provider(timed_out)
    with pytest.raises(DeadlineExceeded):
        provider.complete(REQUEST, deadline=time.monotonic() + 30)


def _response(status: int) -> httpx2.Response:
    return httpx2.Response(status, request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
