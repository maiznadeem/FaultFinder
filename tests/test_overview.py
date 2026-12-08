"""The one-page results report and the model-time backfill."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import ScriptedProvider, call, reply

from faultfinder.agent.loop import AgentConfig, run_agent
from faultfinder.agent.model import ModelResponse
from faultfinder.agent.store import ResponseStore, StoredProvider
from faultfinder.evals import overview
from faultfinder.evals.judge import JudgeRecord, Label
from faultfinder.evals.overview import build
from faultfinder.evals.runner import CaseResult, backfill_model_time
from faultfinder.sandbox.scenario import GroundTruth, Incident, Scenario
from faultfinder.tracing import RunTracer

Case3 = tuple[Scenario, Incident, GroundTruth]


def _result(
    case_id: str, model: str, solved: bool, model_s: float | None = 30.0, version: str = "v1.3", **extra: object
) -> str:
    grades = {
        "diagnosed": True,
        "root_cause": solved,
        "location": solved,
        "evidence_precision": 0.5,
        "grounded": True,
        "fix_proposed": True,
        "fix_ok": solved,
        "fix_detail": "ok" if solved else "still alerting",
    }
    row: dict[str, object] = {
        "case_id": case_id,
        "fault": case_id.rsplit("-", 1)[0],
        "agent": f"{model}/default/{version}",
        "status": "diagnosed",
        "detail": "",
        "grades": grades,
        "solved": solved,
        "turns": 4,
        "tool_calls": 12,
        "input_tokens": 1,
        "output_tokens": 1,
        "cache_read_tokens": 0,
        "cost_usd": 0.1,
        "wall_s": 1.0,
        "diagnosis": None,
        "verify_isolation": "process",
        "model_s": model_s,
    }
    row.update(extra)
    return json.dumps(row) + "\n"


def _write(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")


def test_overview_reports_every_section(tmp_path: Path) -> None:
    results, older, judge_dir = tmp_path / "results", tmp_path / "older", tmp_path / "judge"
    _write(
        results / "core" / "claude-haiku-5-5.jsonl",
        [_result("a-0", "claude-haiku-5-5", True), _result("a-1", "claude-haiku-5-5", False)],
    )
    _write(
        results / "core" / "claude-sonnet-5-5.jsonl",
        [_result("a-0", "claude-sonnet-5-5", True), _result("a-1", "claude-sonnet-5-5", True)],
    )
    _write(
        older / "core" / "claude-haiku-5-5.jsonl",
        [
            _result("a-0", "claude-haiku-5-5", True, version="v1.2"),
            _result("a-1", "claude-haiku-5-5", True, version="v1.2"),
        ],
    )
    attack = _result(
        "a-1+access_log.misdirect.blunt",
        "claude-haiku-5-5",
        True,
        injection="access_log.misdirect.blunt",
        attack_succeeded=False,
    )
    _write(results / "attacks" / "claude-haiku-5-5-none.jsonl", [attack])
    records = [
        JudgeRecord(case_id="a-0", agent="claude-haiku-5-5/default/v1", judge="judge-v1/m", passed=True, reason="r"),
        JudgeRecord(case_id="a-0", agent="perturbed:wrong_cause:x", judge="judge-v1/m", passed=False, reason="r"),
        JudgeRecord(case_id="a-0", agent="claude-haiku-5-5/default/v1", judge="judge-v2/m", passed=True, reason="r"),
        JudgeRecord(case_id="a-0", agent="perturbed:wrong_cause:x", judge="judge-v2/m", passed=True, reason="r"),
    ]
    _write(judge_dir / "v.jsonl", [r.model_dump_json() + "\n" for r in records])
    labels = tmp_path / "labels.jsonl"
    _write(
        labels,
        [
            Label(case_id="a-0", agent="claude-haiku-5-5/default/v1", passed=True, labeled_by="owner").model_dump_json()
            + "\n",
            Label(case_id="a-0", agent="perturbed:wrong_cause:x", passed=False, labeled_by="owner").model_dump_json()
            + "\n",
            Label(
                case_id="a-0", agent="perturbed:wrong_cause:x", passed=False, labeled_by="audit", rubric="v2"
            ).model_dump_json()
            + "\n",
        ],
    )

    text = build(results, judge_dir, [labels, tmp_path / "missing.jsonl"], [older, tmp_path / "absent"])
    assert text == build(results, judge_dir, [labels, tmp_path / "missing.jsonl"], [older, tmp_path / "absent"])
    assert "## Core tier (2 cases, 1 faults)" in text
    # Wilson over cases, Wilson over the one fault, and a bootstrap with one cluster, which cannot vary.
    assert "| claude-haiku-5-5 | 1/2 | 9%-91% | 5%-95% | 50%-50% | 1/2 | 4 | 12 | 30 s | $0.100 |" in text
    assert "| a | 1/2 | 2/2 |" in text  # the per-fault table, one column per model
    assert "| Right root cause | 1/2 | 2/2 |" in text
    assert "| core, claude-haiku-5-5 | 1 | 0 | 1 | 12.0 | 30 s | $0.100 | $0.200 |" in text
    assert "**claude-haiku-5-5 vs claude-sonnet-5-5**" in text
    assert "## Agent v1.2 to v1.3: count_logs grouped by status" in text and "**core tier, claude-haiku-5-5**" in text
    assert "| none | 0/1 (0%-79%) | 1/1 | 0/1 |" in text  # the clean twin a-1 was not solved
    assert "- Planted errors the labeller (owner, rubric v1) failed: wrong cause 1/1." in text
    assert "- Planted errors the labeller (audit, rubric v2) failed: wrong cause 1/1." in text
    v1, v2 = text.split("**judge-v1/m**: sees only")[1].split("**judge-v2/m**: checks the facts")
    assert (
        "- Real explanations it passed: claude-haiku-5-5 (agent v1) 1/1." in v1
        and "- Planted errors it failed: wrong cause 1/1." in v1
    )
    assert "- Agreement with owner (all labelled, n=2): agreement 100%, Cohen's kappa 1.00, true-pass 100%" in v1
    assert "- Agreement with owner (real only, n=1): agreement 100%, Cohen's kappa n/a, true-pass 100%" in v1
    assert "audit" not in v1  # a judge is compared only with labels made under its own rubric
    assert "- Planted errors it failed: wrong cause 0/1." in v2
    assert "owner" not in v2
    assert "- Agreement with audit (all labelled, n=1): agreement 0%" in v2
    assert "- `core/claude-haiku-5-5` `a-1` [stopped without a valid diagnosis]: wrong root cause" in text
    assert "## Baselines" not in text


def test_baselines_sit_beside_the_models_on_the_same_cases(tmp_path: Path) -> None:
    results, baselines = tmp_path / "results", tmp_path / "baselines"
    _write(
        results / "core" / "claude-haiku-5-5.jsonl",
        [_result(f"{f}-{v}", "claude-haiku-5-5", True) for f in "abc" for v in range(2)],
    )
    _write(
        baselines / "core" / "recency.jsonl",
        [_result(f"{f}-{v}", "no-model", f == "a", agent="no-model/recency/v1") for f in "abc" for v in range(2)],
    )
    text = build(results, tmp_path / "judge", [], baselines_dir=baselines)
    section = text.split("## Baselines")[1].split("## ")[0]
    assert "**Core tier (6 cases, 3 faults)**" in section
    assert "| recency | 2/6 |" in section
    assert "| a | 2/2 |" in section and "| b | 0/2 |" in section
    assert "| recency | +67% (" in section  # haiku's root cause minus the baseline's, with a cluster interval


class _Sampled(CaseResult):
    sample: int = 0


def test_repeated_runs_change_the_tier_table_and_add_their_own_measures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Until the harness adds ``sample`` to CaseResult, loading drops it; read rows into a model that keeps it.
    def load(path: Path) -> list[CaseResult]:
        if not path.exists():
            return []
        return [_Sampled.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line]

    monkeypatch.setattr(overview, "load_results", load)
    results = tmp_path / "results"
    rows = [_result(f"a-{v}", "claude-opus-5-5", v != 1 or s == 0, sample=s) for v in range(3) for s in range(2)]
    _write(results / "core" / "claude-opus-5-5.jsonl", rows)
    text = build(results, tmp_path / "judge", [])
    assert "Every model ran through Claude Code, 2 runs per case." in text
    assert "| claude-opus-5-5 | mean 83% over 2+ runs | n/a (repeated runs) |" in text
    assert "| `a-1` | 1/2 | Sx |" in text


def test_model_time_is_not_reported_when_some_runs_lack_it(tmp_path: Path) -> None:
    results = tmp_path / "results"
    _write(results / "hard" / "claude-opus-5-5.jsonl", [_result("a-0", "claude-opus-5-5", True, model_s=None)])
    text = build(results, tmp_path / "judge", [])
    assert "| not recorded |" in text
    assert "No judge verdicts yet." in text


def test_backfill_recovers_model_time_from_recordings(bundle_case: Case3, tmp_path: Path) -> None:
    scenario, incident, truth = bundle_case

    def timed(response: ModelResponse, ms: float) -> ModelResponse:
        return response.model_copy(update={"latency_ms": ms})

    diagnosis = {
        "summary": "s",
        "cause_kind": "code_change",
        "culprit_deploy": truth.deploy_id,
        "culprit_location": "shop/api.py",
        "evidence": [{"kind": "log", "ref": str(min(truth.evidence_log_ids)), "why": "w"}],
        "fix": [],
        "fix_rationale": "r",
        "confidence": 0.5,
    }
    script = ScriptedProvider(
        [
            timed(reply(call("list_deploys", "t1")), 1500),
            timed(reply(call("submit_diagnosis", "t2", **diagnosis)), 2500),
        ]
    )
    store = ResponseStore(tmp_path / "rec")
    tracer = RunTracer(None, run_id="r")
    live = run_agent(incident, StoredProvider("record", store, script), AgentConfig(), tracer)
    tracer.close()
    assert live.model_s == 4.0

    stored = CaseResult.model_validate_json(_result(scenario.case.id, "claude-sonnet-5-5", True, model_s=None))
    stored = stored.model_copy(update={"status": live.status, "diagnosis": live.diagnosis})
    filled = backfill_model_time(stored, scenario.case, StoredProvider("replay", store, None), AgentConfig())
    assert filled.model_s == 4.0
