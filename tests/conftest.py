"""Shared fixtures: one real incident, and a scripted model that stands in for a provider."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cache
from pathlib import Path

import pytest

from faultfinder.agent.model import Block, ModelRequest, ModelResponse, StopReason, TextBlock, ToolUseBlock, Usage
from faultfinder.sandbox.scenario import Case, GroundTruth, Incident, Scenario, build

Step = Callable[[ModelRequest], ModelResponse] | ModelResponse
REPO = Path(__file__).parents[1]
MANIFEST = REPO / "evals" / "dataset_manifest.json"  # by absolute path, so tests pass from any directory


@cache
def _bundle_case() -> tuple[Scenario, Incident, GroundTruth]:
    scenario = build(
        Case("fixture", "bundle_discount_keyerror", seed=11, distractors=("document_cache_ttl", "log_charge_amount"))
    )
    incident, truth = scenario.run()
    return scenario, incident, truth


@pytest.fixture
def bundle_case() -> tuple[Scenario, Incident, GroundTruth]:
    return _bundle_case()


@cache
def run_benchmark_case(case_id: str) -> tuple[Scenario, Incident, GroundTruth]:
    """A benchmark case, simulated once per test session however many tests use it."""
    from faultfinder.evals import dataset  # noqa: PLC0415  (keeps conftest import-light for every test module)

    scenario = build(dataset.by_id()[case_id])
    incident, truth = scenario.run()
    return scenario, incident, truth


def reply(*blocks: Block, stop: StopReason = "tool_use", usage: Usage | None = None) -> ModelResponse:
    return ModelResponse(
        id="msg_test",
        model="claude-sonnet-5-5",
        content=list(blocks),
        stop_reason=stop,
        usage=usage or Usage(input_tokens=1_000, output_tokens=100),
    )


def call(name: str, call_id: str = "toolu_1", **args: object) -> ToolUseBlock:
    return ToolUseBlock(id=call_id, name=name, input=dict(args))


def text(value: str) -> TextBlock:
    return TextBlock(text=value)


class ScriptedProvider:
    """Answers each request with the next scripted step. Records the requests it saw."""

    name = "scripted"

    def __init__(self, steps: Sequence[Step]) -> None:
        self.steps = list(steps)
        self.requests: list[ModelRequest] = []
        self.deadlines: list[float | None] = []

    def complete(self, request: ModelRequest, *, deadline: float | None = None) -> ModelResponse:
        self.requests.append(request)
        self.deadlines.append(deadline)
        if not self.steps:
            raise AssertionError("the agent asked for more turns than the script has")
        step = self.steps.pop(0)
        return step(request) if callable(step) else step
