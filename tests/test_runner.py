"""The evaluation runner: repeats, resume, parallel runs, the live-spend budget, and reading older result rows."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path

import pytest
from conftest import ScriptedProvider, Step, call, reply, run_benchmark_case, text

from faultfinder import atomic
from faultfinder.agent.loop import AgentConfig, Limits
from faultfinder.agent.model import ModelError, ModelRequest, ModelResponse, Provider, Usage
from faultfinder.agent.store import ResponseStore, StoredProvider
from faultfinder.agent.tools import Diagnosis, DiagnosisV2
from faultfinder.evals import dataset, runner
from faultfinder.evals.runner import CaseResult, backfill_file, load_results, run_suite
from faultfinder.sandbox.scenario import Case, GroundTruth, Incident, Scenario
from faultfinder.verify import Verdict

Case3 = tuple[Scenario, Incident, GroundTruth]
REPO = Path(__file__).parents[1]
HAIKU = AgentConfig(model="claude-haiku-5-5")
COMMITTED = REPO / "evals" / "results-v1.3" / "core" / "claude-haiku-5-5.jsonl"
CASES = ["bundle_discount_keyerror-0", "connection_leak-1", "payment_provider_outage-4"]
SAME_RUN = ("status", "grades", "turns", "tool_calls", "input_tokens", "output_tokens", "cost_usd", "diagnosis")


def _silent_run(usage: Usage | None = None) -> list[Step]:
    """One run's script: a turn without a tool call, three times, which ends it with no diagnosis."""
    return [reply(text("hmm"), stop="end_turn", usage=usage) for _ in range(3)]


def _suite(
    tmp_path: Path,
    provider: Provider,
    cases: list[str],
    *,
    budget_usd: float = 5.0,
    repeats: int = 1,
    jobs: int = 1,
    on_result: Callable[[CaseResult], None] = lambda _: None,
) -> list[CaseResult]:
    by_id = dataset.by_id()
    return run_suite(
        [by_id[c] for c in cases],
        provider,
        HAIKU,
        isolation="process",
        results_path=tmp_path / "results.jsonl",
        runs_dir=tmp_path / "runs",
        budget_usd=budget_usd,
        repeats=repeats,
        jobs=jobs,
        on_result=on_result,
    )


def test_parallel_and_sequential_runs_of_recorded_cases_give_the_same_results(tmp_path: Path) -> None:
    """Replays committed runs both ways. Each must also match the committed row, so neither path drifted."""
    committed = {r.case_id: r for r in load_results(COMMITTED) if r.case_id in CASES}
    recordings = ResponseStore(REPO / "recordings" / "eval" / HAIKU.model)
    outcomes = []
    for jobs in (1, 3):
        _suite(tmp_path / f"jobs{jobs}", StoredProvider("replay", recordings, None), CASES, jobs=jobs)
        rows = load_results(tmp_path / f"jobs{jobs}" / "results.jsonl")
        outcomes.append({r.case_id: r.model_dump(include=set(SAME_RUN)) for r in rows})
    sequential, parallel = outcomes
    assert sequential == parallel
    assert sequential == {c: committed[c].model_dump(include=set(SAME_RUN)) for c in CASES}


def test_repeats_get_their_own_answers_and_resume_skips_finished_samples(tmp_path: Path) -> None:
    store = ResponseStore(tmp_path / "rec")
    script = ScriptedProvider(_silent_run() * 2)
    rows = _suite(tmp_path, StoredProvider("cache", store, script), CASES[:1], repeats=2)
    assert [r.sample for r in rows] == [0, 1]
    assert script.steps == []  # sample 1 asked the model again instead of reusing sample 0's recording
    assert (tmp_path / "runs" / f"{CASES[0]}~1" / "run.json").exists()

    more = ScriptedProvider(_silent_run())
    rows = _suite(tmp_path, StoredProvider("cache", store, more), CASES[:1], repeats=3)
    assert [r.sample for r in rows] == [2]
    assert [r.sample for r in load_results(tmp_path / "results.jsonl")] == [0, 1, 2]


def test_the_budget_counts_live_calls_only(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    pricey = Usage(input_tokens=100_000, output_tokens=0)  # $0.01 a turn on Haiku 5.5
    live = ScriptedProvider(_silent_run(pricey) * 3)
    rows = _suite(tmp_path / "live", live, CASES, budget_usd=0.02)
    assert len(rows) == 1  # $0.03 spent after the first run, so no second run starts
    assert "Budget reached" in caplog.text and "2 runs not started" in caplog.text

    store = ResponseStore(tmp_path / "rec")
    recorder = StoredProvider("record", store, ScriptedProvider(_silent_run(pricey) * 2))
    _suite(tmp_path / "record", recorder, CASES[:2])
    replayed = _suite(tmp_path / "replay", StoredProvider("replay", store, None), CASES[:2], budget_usd=0.02)
    assert len(replayed) == 2  # replays spend nothing, so the budget never stops them
    assert all(r.cost_usd == 0.03 for r in replayed)  # while reports keep the list price


def test_an_interrupted_suite_keeps_finished_runs_and_resumes_the_rest(tmp_path: Path) -> None:
    def interrupt(_: CaseResult) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _suite(tmp_path, ScriptedProvider(_silent_run() * 3), CASES, on_result=interrupt)
    lines = (tmp_path / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["case_id"] == CASES[0]
    rows = _suite(tmp_path, ScriptedProvider(_silent_run() * 2), CASES)
    assert [r.case_id for r in rows] == CASES[1:]


def _overloaded(_: ModelRequest) -> ModelResponse:
    raise ModelError("529 overloaded")


def test_retry_errors_reruns_only_provider_failures_and_replaces_their_rows(tmp_path: Path) -> None:
    # First pass, one turn per run: the provider fails, the run spends its turn, the model refuses.
    first = ScriptedProvider([_overloaded, reply(call("list_deploys", "t1")), reply(text("no"), stop="refusal")])
    by_id = dataset.by_id()
    tight = AgentConfig(model="claude-haiku-5-5", limits=Limits(max_turns=1))

    def suite(provider: Provider, *, retry: bool) -> list[CaseResult]:
        return run_suite(
            [by_id[c] for c in CASES],
            provider,
            tight,
            isolation="process",
            results_path=tmp_path / "results.jsonl",
            runs_dir=tmp_path / "runs",
            budget_usd=5.0,
            retry_errors=retry,
        )

    assert [r.status for r in suite(first, retry=False)] == ["model_error", "budget_exhausted", "refused"]
    assert suite(ScriptedProvider([]), retry=False) == []  # a plain resume skips every stored row, failures too
    rerun = suite(ScriptedProvider([reply(call("list_files", "t1"))]), retry=True)
    assert [(r.case_id, r.status) for r in rerun] == [(CASES[0], "budget_exhausted")]
    stored = load_results(tmp_path / "results.jsonl")
    assert [(r.case_id, r.status) for r in stored] == [
        (CASES[0], "budget_exhausted"),  # in the failed row's place, not appended
        (CASES[1], "budget_exhausted"),
        (CASES[2], "refused"),
    ]
    assert suite(ScriptedProvider([]), retry=True) == []  # nothing transient is left


def test_a_retried_row_is_swapped_in_place_and_every_other_line_is_kept_byte_for_byte(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"
    lines = [
        '{"case_id":"a-0","sample":0,"status":"diagnosed","odd spacing":  1}\n',
        '{"case_id":"b-0","sample":1,"status":"model_error"}\n',
        '{"case_id":"b-0","sample":0,"status":"model_error"}\n',
    ]
    path.write_text("".join(lines), encoding="utf-8")
    new = CaseResult.model_validate_json(COMMITTED.read_text(encoding="utf-8").splitlines()[0]).model_copy(
        update={"case_id": "b-0", "sample": 1}
    )
    replaces = {("b-0", 1)}
    runner.store_result(path, new, replaces)
    assert path.read_text(encoding="utf-8") == lines[0] + new.model_dump_json() + "\n" + lines[2]
    assert replaces == set()


def test_an_older_row_gets_its_config_and_fix_fact_from_what_it_stored() -> None:
    (row,) = [json.loads(line) for line in COMMITTED.read_text(encoding="utf-8").splitlines()[:1]]
    assert "config" not in row and "sample" not in row
    result = CaseResult.model_validate(row)
    assert result.config == HAIKU and result.sample == 0
    assert result.fix_applied is True
    unapplied = row | {"grades": row["grades"] | {"fix_ok": False, "fix_detail": "patch does not apply: x"}}
    assert CaseResult.model_validate(unapplied).fix_applied is False


def test_backfill_replays_with_the_effort_the_run_used(bundle_case: Case3, tmp_path: Path) -> None:
    """Regression: backfill rebuilt the agent without its effort setting, so such runs missed their recordings."""
    scenario, _, _ = bundle_case
    config = AgentConfig(model="claude-sonnet-5-5", effort="low")
    root = tmp_path / "rec"
    script = ScriptedProvider([reply(call("list_deploys", "t1")), *_silent_run()])
    recorder = StoredProvider("record", ResponseStore(root / config.model), script)
    (recorded,) = run_suite(
        [scenario.case], recorder, config, isolation="process", results_path=tmp_path / "r.jsonl",
        runs_dir=tmp_path / "runs", budget_usd=5.0,
    )  # fmt: skip
    old_style = recorded.model_dump(mode="json", exclude={"config", "model_s"})
    path = tmp_path / "old.jsonl"
    path.write_text(json.dumps(old_style) + "\n", encoding="utf-8")
    (filled,) = backfill_file(path, root, {scenario.case.id: scenario.case})
    assert filled.model_s == recorded.model_s


def _outside_cause_with_a_fix(case_id: str) -> list[Step]:
    """A run that blames the outside cause and still proposes a config change: shorter timeout, more retries."""
    _, incident, truth = run_benchmark_case(case_id)
    timeout = re.search(r"timeout_ms = \d+", incident.files["shop/config.toml"])
    assert timeout is not None
    fix = [
        {"path": "shop/config.toml", "old": timeout.group(0), "new": "timeout_ms = 700"},
        {"path": "shop/config.toml", "old": "max_retries = 1", "new": "max_retries = 3"},
    ]
    diagnosis = {
        "summary": "The payment provider slowed down.",
        "cause_kind": "external_dependency",
        "culprit_deploy": None,
        "culprit_location": None,
        "evidence": [{"kind": "log", "ref": str(min(truth.evidence_log_ids)), "why": "a payment timeout"}],
        "fix": fix,
        "fix_rationale": "Hedge the slow share of calls.",
        "confidence": 0.8,
    }
    return [reply(call("submit_diagnosis", "s1", **diagnosis))]


@pytest.mark.parametrize(
    ("case_id", "verified"), [("provider_partial_slowdown-1", True), ("payment_provider_outage-0", False)]
)
def test_a_mitigation_for_an_outside_cause_is_verified_only_where_one_is_allowed(
    case_id: str, verified: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run and the regrade both verify a fix for an outside cause whose fault accepts a mitigation, and only
    then; for every older outside cause a code change is wrong whether or not it would hold."""
    checked: list[str] = []

    def healthy(
        case: Case, edits: object, isolation: str, now_ms: float | None = None, thread_pools: bool = False
    ) -> Verdict:
        checked.append(case.id)
        return Verdict(applied=True, healthy=True, detail="no alerts", isolation="process")

    monkeypatch.setattr(runner, "verify_isolated", healthy)
    (result,) = _suite(tmp_path, ScriptedProvider(_outside_cause_with_a_fix(case_id)), [case_id])
    assert checked == ([case_id] if verified else [])
    assert (result.verify_isolation is not None, result.grades.fix_ok, result.solved) == (verified,) * 3
    regraded = runner.regrade(result, dataset.by_id()[case_id])
    assert regraded.grades == result.grades


def test_a_v2_diagnosis_keeps_its_extra_fields_through_a_results_file(tmp_path: Path) -> None:
    (row,) = load_results(COMMITTED)[:1]
    assert type(row.diagnosis) is Diagnosis
    v2 = DiagnosisV2.model_validate(
        row.diagnosis.model_dump() | {"contributing_deploys": ["d-2"], "trigger": "a traffic rise"}
    )
    path = tmp_path / "r.jsonl"
    atomic.write_jsonl(path, [row, row.model_copy(update={"diagnosis": v2, "sample": 1})])
    v1_back, v2_back = load_results(path)
    assert type(v2_back.diagnosis) is DiagnosisV2 and v2_back.diagnosis == v2
    assert type(v1_back.diagnosis) is Diagnosis and v1_back.diagnosis == row.diagnosis
    assert "trigger" not in json.loads(path.read_text(encoding="utf-8").splitlines()[0])["diagnosis"]


def test_every_committed_results_file_still_loads() -> None:
    files = sorted((REPO / "evals").glob("results*/*/*.jsonl")) + sorted(
        (REPO / "evals" / "baselines").rglob("*.jsonl")
    )
    assert len(files) > 80
    for path in files:
        rows = load_results(path)
        assert rows, path
        for r in rows:
            v2 = r.config is not None and r.config.has("multi_cause")
            assert r.diagnosis is None or type(r.diagnosis) is (DiagnosisV2 if v2 else Diagnosis), path


def test_a_verifier_that_times_out_leaves_a_transient_row_that_retry_errors_runs_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A timed-out verifier says nothing about the fix, so the run is not the agent's failure and is not final."""

    def timed_out(
        case: Case, edits: object, isolation: str, now_ms: float | None = None, thread_pools: bool = False
    ) -> Verdict:
        return Verdict(applied=True, healthy=False, detail="verification timed out after 180 s", isolation="process")

    monkeypatch.setattr(runner, "verify_isolated", timed_out)
    case_id = "provider_partial_slowdown-1"
    (row,) = _suite(tmp_path, ScriptedProvider(_outside_cause_with_a_fix(case_id)), [case_id])
    assert (row.status, row.fix_applied, row.solved) == ("verify_error", None, False)
    assert row.detail.startswith("verification timed out")
    _, again = runner.finished_runs(tmp_path / "results.jsonl", retry=True)
    assert again == {(case_id, 0)}


def test_a_row_cut_off_mid_write_is_left_out_and_the_next_append_starts_on_a_line_of_its_own(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"
    whole = load_results(COMMITTED)[:2]
    path.write_text(whole[0].model_dump_json() + "\n" + whole[1].model_dump_json()[:40], encoding="utf-8")
    assert [r.case_id for r in load_results(path)] == [whole[0].case_id]
    runner.store_result(path, whole[1], set())
    assert [r.case_id for r in load_results(path)] == [whole[0].case_id, whole[1].case_id]
    path.write_text("not json\n" + whole[0].model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_results(path)  # damage before the last line is an error, not something to skip


def test_a_retry_after_a_torn_append_replaces_its_row_instead_of_crashing(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"
    rows = load_results(COMMITTED)[:2]
    failed = rows[0].model_copy(update={"status": "model_error"})
    path.write_text(failed.model_dump_json() + "\n" + rows[1].model_dump_json()[:40], encoding="utf-8")
    runner.store_result(path, rows[0], {(rows[0].case_id, rows[0].sample)})
    assert [(r.case_id, r.status) for r in load_results(path)] == [(rows[0].case_id, rows[0].status)]


def test_two_evaluations_cannot_write_one_results_file_at_once(tmp_path: Path) -> None:
    results = tmp_path / "results.jsonl"
    lock = runner._hold(results)
    try:
        with pytest.raises(runner.ResultsBusy, match="another evaluation"):
            _suite(tmp_path, ScriptedProvider([]), ["bundle_discount_keyerror-0"])
    finally:
        lock.unlink()
    assert not results.with_name("results.jsonl.lock").exists()
