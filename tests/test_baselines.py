"""The no-model heuristics and the one-call baseline. No model is called: a scripted provider stands in."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from conftest import SIMULATIONS_KEPT, ScriptedProvider, call, reply, text

from faultfinder.agent.model import ModelRequest, ModelResponse
from faultfinder.agent.store import ResponseStore, StoredProvider
from faultfinder.agent.tools import SUBMIT
from faultfinder.evals import baselines, dataset
from faultfinder.evals.baselines import OneCallConfig, blame, errors_began, run_one_call, run_one_call_case
from faultfinder.evals.runner import CaseResult, load_results
from faultfinder.sandbox.faults import CATALOGUE
from faultfinder.sandbox.scenario import GroundTruth, Incident, Scenario, build

Case3 = tuple[Scenario, Incident, GroundTruth]


@lru_cache(maxsize=SIMULATIONS_KEPT)
def _incident(case_id: str) -> tuple[Incident, GroundTruth]:
    return build(dataset.by_id()[case_id]).run()


def test_the_hard_tier_decoy_fools_recency_but_not_the_stack_trace() -> None:
    """The worker leak's culprit lands minutes before the errors; an innocent pool change lands just before."""
    incident, truth = _incident("worker_leak_on_bad_data-1")
    began, first = errors_began(incident)
    assert first is not None and first.t_ms == began
    recency = blame(incident, "recency")
    assert recency.deploy is not None and recency.deploy.id != truth.deploy_id
    assert recency.deploy.message == "Give pool waits a little more headroom"
    traced = blame(incident, "stack_trace")
    assert traced.deploy is not None and traced.deploy.id == truth.deploy_id
    assert traced.location == "shop/worker.py"


def test_with_no_deploy_before_the_errors_every_heuristic_names_an_outside_cause() -> None:
    rows = baselines.run_no_model(dataset.by_id()["payment_provider_outage-0"])
    assert [r.agent for r in rows] == [f"no-model/{h}/v1" for h in baselines.HEURISTICS]
    for row in rows:
        assert row.diagnosis is not None and row.diagnosis.culprit_deploy is None
        assert row.grades.root_cause and not row.grades.fix_proposed


def test_a_heuristic_proposes_no_fix_so_a_change_of_ours_is_never_solved(bundle_case: Case3) -> None:
    scenario = bundle_case[0]
    for row in baselines.run_no_model(scenario.case):
        assert not row.solved and row.grades.fix_detail == "no fix proposed"
        assert row.tool_calls == 0 and row.cost_usd == 0.0
        assert CaseResult.model_validate_json(row.model_dump_json()) == row


def test_no_model_results_land_in_the_agent_results_layout(tmp_path: Path) -> None:
    cases = [dataset.by_id()[c] for c in ("payment_provider_outage-0", "outage_after_payments_deploy-0")]
    baselines.write_no_model(cases, tmp_path, progress=lambda _: None)
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.glob("*/*.jsonl")) == [
        f"{tier}/{h}.jsonl" for tier in ("core", "hard") for h in sorted(baselines.HEURISTICS)
    ]
    hard = load_results(tmp_path / "hard" / "recency.jsonl")
    assert [r.fault for r in hard] == ["outage_after_payments_deploy"]
    assert CATALOGUE[hard[0].fault].tier == "hard"


# One model call ----------------------------------------------------------------------------------


def _diagnosis(truth: GroundTruth, fix: list[dict[str, str]]) -> dict[str, object]:
    return {
        "summary": "s",
        "cause_kind": truth.kind.value,
        "culprit_deploy": truth.deploy_id,
        "culprit_location": "shop/api.py",
        "evidence": [
            {"kind": "log", "ref": str(min(truth.evidence_log_ids)), "why": "w"},
            {"kind": "deploy", "ref": truth.deploy_id, "why": "w"},
        ],
        "fix": fix,
        "fix_rationale": "r",
        "confidence": 0.9,
    }


def test_the_one_call_prompt_holds_every_deploy_diff_and_cited_kinds_of_evidence(bundle_case: Case3) -> None:
    _, incident, truth = bundle_case
    request = baselines.one_call_request(incident, OneCallConfig())
    assert [t.name for t in request.tools] == [SUBMIT]
    brief = request.messages[0].content[0]
    assert brief.type == "text" and len(brief.text) <= baselines.MAX_PROMPT_CHARS
    for commit in incident.commits[1:]:
        assert commit.id in brief.text and commit.diff in brief.text
    first_evidence = min(truth.evidence_log_ids)
    assert f"[log {first_evidence}]" in brief.text  # the first error line is shown, so it can be cited
    assert "### shop/api.py" in brief.text and "http_requests" in brief.text
    assert "[the code is cut here" not in brief.text


def test_the_one_call_baseline_records_and_replays_like_the_agent(bundle_case: Case3, tmp_path: Path) -> None:
    _, incident, truth = bundle_case
    answer = reply(call(SUBMIT, "s1", **_diagnosis(truth, [])))
    script = ScriptedProvider([answer])
    store = ResponseStore(tmp_path / "rec")
    live = run_one_call(incident, StoredProvider("record", store, script), OneCallConfig())
    replayed = run_one_call(incident, StoredProvider("replay", store, None), OneCallConfig())
    assert len(script.requests) == 1
    assert live.status == replayed.status == "diagnosed" and live.diagnosis == replayed.diagnosis
    assert live.cost_usd > 0


def test_the_one_call_baseline_gets_no_second_turn(bundle_case: Case3, tmp_path: Path) -> None:
    _, incident, _ = bundle_case
    talk = run_one_call(
        incident, ScriptedProvider([reply(text("Probably the deploy."), stop="end_turn")]), OneCallConfig()
    )
    assert talk.status == "no_diagnosis" and talk.diagnosis is None
    refused = run_one_call(incident, ScriptedProvider([reply(text("no"), stop="refusal")]), OneCallConfig())
    assert refused.status == "refused"
    missing = run_one_call(incident, StoredProvider("replay", ResponseStore(tmp_path), None), OneCallConfig())
    assert missing.status == "model_error"


def test_a_one_call_fix_is_verified_like_the_agents(bundle_case: Case3) -> None:
    scenario, _, truth = bundle_case
    fix = [e.model_dump() for e in truth.fault.reference_fix(truth.plan)]

    def answer(request: ModelRequest) -> ModelResponse:
        return reply(call(SUBMIT, "s1", **_diagnosis(truth, fix)))

    result = run_one_call_case(scenario.case, ScriptedProvider([answer]), OneCallConfig(), "process")
    assert result.agent == "claude-sonnet-5-5/default/one-call-v1"
    assert result.solved and result.verify_isolation == "process" and result.turns == 1


def test_a_brief_whose_platform_events_would_overflow_summarises_them_and_one_that_fits_is_unchanged(
    bundle_case: Case3,
) -> None:
    """Some expert incidents log hundreds of thousands of characters of platform events; the brief used to fail on
    them. A brief that fits must stay byte for byte what it was, or its recorded one-call answers stop replaying."""
    _, small, _ = bundle_case
    listed = "\n".join(f"[log {x.id}] {x.render()}" for x in small.logs if x.service == "platform")
    assert listed and listed in baselines.one_call_brief(small)

    busy, _ = build(dataset.by_id()["index_dropped_as_covered-0"]).run()
    assert sum(len(x.render()) for x in busy.logs if x.service == "platform") > baselines.MAX_PROMPT_CHARS
    brief = baselines.one_call_brief(busy)
    assert len(brief) <= baselines.MAX_PROMPT_CHARS + 100
    assert "## Platform events, summarised" in brief and "Too many platform events" in brief
    assert "### shop/api.py" in brief  # the code still fits after the summary
