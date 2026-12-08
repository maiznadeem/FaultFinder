"""The evaluation runner: repeats, resume, parallel runs, the live-spend budget, and reading older result rows."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from conftest import ScriptedProvider, Step, call, reply, text

from faultfinder.agent.loop import AgentConfig
from faultfinder.agent.model import Provider, Usage
from faultfinder.agent.store import ResponseStore, StoredProvider
from faultfinder.evals import dataset
from faultfinder.evals.runner import CaseResult, backfill_file, load_results, run_suite
from faultfinder.sandbox.scenario import GroundTruth, Incident, Scenario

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
