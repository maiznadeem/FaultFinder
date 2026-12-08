"""The agent loop's control flow, driven by a scripted model: success, recovery, and every stop."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from conftest import ScriptedProvider, call, reply, text

from faultfinder.agent.loop import AgentConfig, Limits, RunResult, run_agent
from faultfinder.agent.model import (
    DeadlineExceeded,
    ModelError,
    ModelRequest,
    ModelResponse,
    ToolResultBlock,
    ToolUseBlock,
    Usage,
)
from faultfinder.agent.provenance import Traced
from faultfinder.agent.store import ReplayMiss, ResponseStore, StoredProvider
from faultfinder.agent.tools import Toolset
from faultfinder.evals import dataset
from faultfinder.evals.runner import simulate
from faultfinder.sandbox.scenario import GroundTruth, Incident, Scenario
from faultfinder.tracing import RunTracer

Case3 = tuple[Scenario, Incident, GroundTruth]
REPO = Path(__file__).parents[1]


def _diagnosis(truth: GroundTruth, log_id: int, **overrides: object) -> dict[str, object]:
    body: dict[str, object] = {
        "summary": "Deploy added a bundle discount table without an entry for 3-item carts.",
        "cause_kind": "code_change",
        "culprit_deploy": truth.deploy_id,
        "culprit_location": "shop/api.py:48",
        "evidence": [
            {"kind": "log", "ref": str(log_id), "why": "KeyError: 3 at the new line"},
            {"kind": "deploy", "ref": truth.deploy_id, "why": "added the lookup"},
        ],
        "fix": [
            {
                "path": "shop/api.py",
                "old": "BUNDLE_DISCOUNT_PCT[len(items)]",
                "new": "BUNDLE_DISCOUNT_PCT.get(len(items), 0)",
            }
        ],
        "fix_rationale": "Missing sizes get no discount instead of raising.",
        "confidence": 0.9,
    }
    body.update(overrides)
    return body


def _run(
    incident: Incident,
    provider: ScriptedProvider | StoredProvider,
    limits: Limits | None = None,
    trace: Path | None = None,
) -> RunResult:
    tracer = RunTracer(trace, run_id="test-run")
    try:
        return run_agent(incident, provider, AgentConfig(limits=limits or Limits()), tracer)
    finally:
        tracer.close()


def test_investigates_then_submits(bundle_case: Case3, tmp_path: Path) -> None:
    _, incident, truth = bundle_case
    log_id = min(truth.evidence_log_ids)
    provider = ScriptedProvider(
        [
            reply(text("Errors first."), call("count_logs", "t1", level="ERROR", group_by="exception_type")),
            reply(call("list_deploys", "t2"), call("show_deploy", "t3", id=truth.deploy_id)),
            reply(call("submit_diagnosis", "t4", **_diagnosis(truth, log_id))),
        ]
    )
    result = _run(incident, provider, trace=tmp_path / "trace.jsonl")
    assert result.status == "diagnosed"
    assert result.diagnosis is not None and result.diagnosis.culprit_deploy == truth.deploy_id
    assert (result.turns, result.tool_calls) == (3, 4)
    assert result.cost_usd > 0
    # the second request carries the first tool's result; parallel calls are answered together
    second = provider.requests[2].messages[-1].content
    assert [b.tool_use_id for b in second if isinstance(b, ToolResultBlock)] == ["t2", "t3"]

    spans = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text().splitlines()]
    names = [s["name"] for s in spans]
    assert names.count("chat claude-sonnet-5-5") == 3
    assert names.count("execute_tool show_deploy") == 1
    root = next(s for s in spans if s["name"] == "invoke_agent faultfinder")
    assert root["parent_id"] is None
    assert all(s["parent_id"] == root["span_id"] for s in spans if s is not root)
    chat = next(s for s in spans if s["name"].startswith("chat"))
    assert chat["attributes"]["gen_ai.usage.input_tokens"] == 1_000
    assert chat["attributes"]["gen_ai.provider.name"] == "scripted"
    assert root["attributes"]["faultfinder.status"] == "diagnosed"


def test_bad_tool_input_is_returned_to_the_model(bundle_case: Case3) -> None:
    _, incident, truth = bundle_case
    provider = ScriptedProvider(
        [
            reply(call("search_logs", "t1", limit=999)),
            reply(call("submit_diagnosis", "t2", **_diagnosis(truth, min(truth.evidence_log_ids)))),
        ]
    )
    result = _run(incident, provider)
    assert result.status == "diagnosed"
    error = provider.requests[1].messages[-1].content[0]
    assert isinstance(error, ToolResultBlock) and error.is_error and "limit" in error.content


def test_invented_citations_are_rejected_and_repaired(bundle_case: Case3) -> None:
    _, incident, truth = bundle_case
    bogus = _diagnosis(truth, 99_999_999)
    provider = ScriptedProvider(
        [
            reply(call("submit_diagnosis", "t1", **bogus)),
            reply(call("submit_diagnosis", "t2", **_diagnosis(truth, min(truth.evidence_log_ids)))),
        ]
    )
    result = _run(incident, provider)
    assert result.status == "diagnosed"
    rejection = provider.requests[1].messages[-1].content[0]
    assert isinstance(rejection, ToolResultBlock) and "log line '99999999' does not exist" in rejection.content


def test_repeated_invalid_submissions_end_the_run(bundle_case: Case3) -> None:
    _, incident, truth = bundle_case
    bogus = _diagnosis(truth, 99_999_999)
    provider = ScriptedProvider([reply(call("submit_diagnosis", f"t{i}", **bogus)) for i in range(3)])
    result = _run(incident, provider, Limits(max_invalid_submissions=2))
    assert result.status == "no_diagnosis"


def test_silence_is_nudged_then_ends(bundle_case: Case3) -> None:
    provider = ScriptedProvider([reply(text("Thinking..."), stop="end_turn") for _ in range(3)])
    result = _run(bundle_case[1], provider)
    assert result.status == "no_diagnosis"
    assert result.turns == 3


def test_turn_limit(bundle_case: Case3) -> None:
    provider = ScriptedProvider([reply(call("list_deploys", f"t{i}")) for i in range(5)])
    result = _run(bundle_case[1], provider, Limits(max_turns=2))
    assert (result.status, result.turns) == ("budget_exhausted", 2)


def test_spend_limit(bundle_case: Case3) -> None:
    pricey = Usage(input_tokens=200_000, output_tokens=10_000)  # $0.50 on Sonnet 5.5
    provider = ScriptedProvider([reply(call("list_deploys", f"t{i}"), usage=pricey) for i in range(5)])
    result = _run(bundle_case[1], provider, Limits(max_cost_usd=0.75))
    assert result.status == "budget_exhausted"
    assert result.turns == 2
    assert result.cost_usd == 1.0


def test_tool_call_limit(bundle_case: Case3) -> None:
    provider = ScriptedProvider([reply(*(call("list_deploys", f"t{i}") for i in range(4)))])
    result = _run(bundle_case[1], provider, Limits(max_tool_calls=3))
    assert result.status == "budget_exhausted"


def test_refusal_and_provider_failure_are_statuses(bundle_case: Case3) -> None:
    refused = _run(bundle_case[1], ScriptedProvider([reply(text("No."), stop="refusal")]))
    assert refused.status == "refused"

    def boom(_: ModelRequest) -> ModelResponse:
        raise ModelError("overloaded")

    failed = _run(bundle_case[1], ScriptedProvider([boom]))
    assert (failed.status, failed.detail) == ("model_error", "overloaded")


def test_record_then_replay_reproduces_the_run(bundle_case: Case3, tmp_path: Path) -> None:
    _, incident, truth = bundle_case
    script = [
        reply(call("list_deploys", "t1")),
        reply(call("submit_diagnosis", "t2", **_diagnosis(truth, min(truth.evidence_log_ids)))),
    ]
    store = ResponseStore(tmp_path / "rec")
    recorded = _run(incident, StoredProvider("record", store, ScriptedProvider(list(script))))
    replayed = _run(incident, StoredProvider("replay", store, None))
    assert replayed.status == recorded.status == "diagnosed"
    assert replayed.diagnosis == recorded.diagnosis
    assert replayed.cost_usd == recorded.cost_usd
    assert (recorded.live_cost_usd, replayed.live_cost_usd) == (recorded.cost_usd, 0.0)  # a replay costs nothing


def test_a_recorded_run_replays_whatever_key_order_the_model_wrote_its_input_in(
    bundle_case: Case3, tmp_path: Path
) -> None:
    """The store keeps a response with its keys sorted. A run that acted on the model's own order would quote
    labels in an order its replay never sees, and the replay would miss at the next turn."""
    _, incident, truth = bundle_case
    unsorted = {"status": "5xx", "route": "GET /nowhere"}  # matches no series, so the error quotes the labels
    script = [
        reply(ToolUseBlock(id="t1", name="query_metric", input={"name": "http_requests", "labels": unsorted})),
        reply(call("submit_diagnosis", "t2", **_diagnosis(truth, min(truth.evidence_log_ids)))),
    ]
    store = ResponseStore(tmp_path / "rec")
    recorded = _run(incident, StoredProvider("record", store, ScriptedProvider(list(script))))
    replayed = _run(incident, StoredProvider("replay", store, None))
    assert recorded.status == "diagnosed"
    assert (replayed.status, replayed.detail) == ("diagnosed", recorded.detail)


def test_replay_fails_loudly_when_the_agent_changed(bundle_case: Case3, tmp_path: Path) -> None:
    store = ResponseStore(tmp_path / "empty")
    provider = StoredProvider("replay", store, None)
    with pytest.raises(ReplayMiss):  # what the store raises ...
        provider.complete(ModelRequest(model="m", system="s", messages=[], tools=[]))
    result = _run(bundle_case[1], provider)
    assert result.status == "model_error"  # ... the loop turns into a status
    assert "no recorded response" in result.detail


# The first request of the committed v1.3 Haiku run of bundle_discount_keyerror-0 (recordings/eval).
RECORDED_KEY = "a844a85719c6d5edd179da84be9f629dde5856af070b285d6aba66f202eeabf5"


def test_sample_zero_keeps_the_recorded_key_and_each_other_sample_gets_its_own() -> None:
    incident, _ = simulate(dataset.by_id()["bundle_discount_keyerror-0"])
    provider = ScriptedProvider([reply(text("No."), stop="refusal")] * 3)
    for sample in (0, 1, 2):
        tracer = RunTracer(None, run_id="sample")
        run_agent(incident, provider, AgentConfig(model="claude-haiku-5-5"), tracer, sample=sample)
        tracer.close()
    keys = [request.digest() for request in provider.requests]
    assert keys[0] == RECORDED_KEY
    assert ResponseStore(REPO / "recordings" / "eval" / "claude-haiku-5-5").get(provider.requests[0]) is not None
    assert len(set(keys)) == 3
    assert "sample" not in provider.requests[1].model_dump()  # it keys recordings; it is never sent to a model


def test_an_unpriced_model_ends_the_run_before_any_call(bundle_case: Case3) -> None:
    provider = ScriptedProvider([])
    tracer = RunTracer(None, run_id="unpriced")
    result = run_agent(bundle_case[1], provider, AgentConfig(model="claude-unknown-1"), tracer)
    tracer.close()
    assert result.status == "model_error" and "no price is known" in result.detail
    assert provider.requests == []


def test_a_crashing_tool_becomes_an_error_result_and_a_log_record(
    bundle_case: Case3, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _, incident, truth = bundle_case
    real_call = Toolset.call_traced

    def call_with_a_bug(self: Toolset, name: str, raw: dict[str, object]) -> Traced:
        if name == "list_deploys":
            raise ZeroDivisionError("division by zero")
        return real_call(self, name, raw)

    monkeypatch.setattr(Toolset, "call_traced", call_with_a_bug)
    provider = ScriptedProvider(
        [
            reply(call("list_deploys", "t1")),
            reply(call("submit_diagnosis", "t2", **_diagnosis(truth, min(truth.evidence_log_ids)))),
        ]
    )
    result = _run(incident, provider)
    assert result.status == "diagnosed"
    error = provider.requests[1].messages[-1].content[0]
    assert isinstance(error, ToolResultBlock) and error.is_error
    assert error.content == "the tool failed: ZeroDivisionError: division by zero"
    assert "tool list_deploys failed" in caplog.text


def test_a_call_cut_off_at_the_deadline_ends_the_run_as_out_of_time(bundle_case: Case3) -> None:
    def stopped(_: ModelRequest) -> ModelResponse:
        raise DeadlineExceeded("stopped at the deadline")

    provider = ScriptedProvider([stopped])
    started = time.monotonic()
    result = _run(bundle_case[1], provider, Limits(max_wall_s=60))
    assert (result.status, result.detail) == ("budget_exhausted", "ran longer than 60 s")
    (deadline,) = provider.deadlines
    assert deadline is not None and started < deadline <= time.monotonic() + 60


@pytest.mark.parametrize(
    "config",
    [
        AgentConfig(),
        AgentConfig(model="claude-haiku-5-5", effort="low", defence="spotlight", loop_version=1),
        AgentConfig(model="claude-opus-5-5", effort="high", defence="none", loop_version=2),
    ],
)
def test_a_version_string_parses_back_to_its_config(config: AgentConfig) -> None:
    assert AgentConfig.from_version(config.version) == config


@pytest.mark.parametrize("version", ["perturbed:wrong_cause:claude-haiku-5-5/default/v1", "m/default/v2", "m/x/v1"])
def test_a_string_that_is_not_a_version_of_this_prompt_parses_to_none(version: str) -> None:
    assert AgentConfig.from_version(version) is None


def test_a_fix_that_does_not_apply_is_sent_back(bundle_case: Case3) -> None:
    """Regression: Opus proposed replacing text that occurs twice in the config, so its fix never applied."""
    _, incident, truth = bundle_case
    ambiguous = _diagnosis(
        truth, min(truth.evidence_log_ids), fix=[{"path": "shop/config.toml", "old": "timeout_ms = ", "new": "x"}]
    )
    good = _diagnosis(truth, min(truth.evidence_log_ids))
    provider = ScriptedProvider(
        [reply(call("submit_diagnosis", "t1", **ambiguous)), reply(call("submit_diagnosis", "t2", **good))]
    )
    result = _run(incident, provider)
    assert result.status == "diagnosed" and result.turns == 2
    rejection = provider.requests[1].messages[-1].content[0]
    assert isinstance(rejection, ToolResultBlock) and "the fix does not apply" in rejection.content


def test_loop_version_one_accepts_a_fix_without_checking_it(bundle_case: Case3) -> None:
    """Older agent versions stay runnable, so their recorded runs replay exactly."""
    _, incident, truth = bundle_case
    fix = [{"path": "shop/config.toml", "old": "timeout_ms = ", "new": "x"}]
    ambiguous = _diagnosis(truth, min(truth.evidence_log_ids), fix=fix)
    provider = ScriptedProvider([reply(call("submit_diagnosis", "t1", **ambiguous))])
    tracer = RunTracer(None, run_id="v1")
    result = run_agent(incident, provider, AgentConfig(loop_version=1), tracer)
    tracer.close()
    assert (result.status, result.turns) == ("diagnosed", 1)
    assert AgentConfig(loop_version=1).version.endswith("/v1")
