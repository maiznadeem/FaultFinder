"""The speed-ups change no result. Each shortcut gives what the long way gives, and each cache's key covers every
input, so a changed input is never served an old answer."""

from __future__ import annotations

import random
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import pytest
from conftest import REPO, run_benchmark_case

from faultfinder.agent.loop import AgentConfig, run_agent
from faultfinder.agent.store import ResponseStore, StoredProvider
from faultfinder.evals import dataset, replay_check, runner, stats
from faultfinder.evals.replay_check import RowCheck
from faultfinder.evals.runner import CaseResult, Shared, load_results
from faultfinder.sandbox import loader, world
from faultfinder.sandbox.changes import Edit
from faultfinder.sandbox.loader import ForbiddenCode
from faultfinder.sandbox.metrics import STEP_MS, build_series, series_until
from faultfinder.sandbox.scenario import Case, GroundTruth, Incident, verify_fix, verify_fix_at
from faultfinder.tracing import RunTracer
from faultfinder.verify import Verdict, judged_the_fix

CASE = Case("perf", "bundle_discount_keyerror", seed=11)
FIX = [Edit(path="shop/api.py", old="a", new="b")]


def _changed(value: object) -> object:
    """A value of the same kind as ``value`` that differs from it."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, tuple):
        return (*value, "x")
    return f"{value}x"


@pytest.fixture
def simulations(monkeypatch: pytest.MonkeyPatch) -> list[Case]:
    """Every case ``runner.simulate`` is asked for; it answers with a stand-in instead of simulating."""
    asked: list[Case] = []

    def fake(case: Case) -> tuple[Incident, GroundTruth]:
        asked.append(case)
        return (object(), object())  # type: ignore[return-value]

    monkeypatch.setattr(runner, "simulate", fake)
    return asked


def test_a_case_is_simulated_once_and_a_change_to_any_field_of_its_recipe_simulates_again(
    simulations: list[Case],
) -> None:
    shared = Shared()
    first = shared.incident(CASE)
    assert shared.incident(CASE) is first
    for field in fields(Case):  # every field is an input to the simulation, so every field is in the key
        change: dict[str, Any] = {field.name: _changed(getattr(CASE, field.name))}
        other = replace(CASE, **change)
        assert shared.incident(other) is not first, field.name
    assert len(simulations) == 1 + len(fields(Case))


def test_an_incident_is_let_go_after_its_counted_uses(simulations: list[Case]) -> None:
    shared = Shared({CASE: 2})
    shared.incident(CASE)
    shared.incident(CASE)
    assert len(simulations) == 1
    shared.incident(CASE)  # a use beyond the count builds it again rather than failing
    assert len(simulations) == 2


def test_a_fix_is_verified_once_per_case_edits_isolation_and_world_and_a_verifier_failure_is_tried_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    verified: list[tuple[str, str, str, bool]] = []
    details = {"a": "no alerts", "slow": "verification timed out after 180 s", "dead": "verifier failed: boom"}

    def fake(
        case: Case, edits: list[Edit], isolation: str, now_ms: float | None = None, thread_pools: bool = False
    ) -> Verdict:
        verified.append((case.id, edits[0].new, isolation, thread_pools))
        return Verdict(applied=True, healthy=True, detail=details.get(edits[0].new, "x"), isolation="process")

    monkeypatch.setattr(runner, "verify_isolated", fake)
    shared = Shared()
    verdict = shared.verdict(CASE, FIX, "process", 0.0)
    verdict.detail = "changed by a caller"
    assert shared.verdict(CASE, FIX, "process", 0.0).detail == "x"  # a caller's copy, not the kept one
    assert len(verified) == 1
    shared.verdict(replace(CASE, seed=12), FIX, "process", 0.0)
    shared.verdict(CASE, [Edit(path="shop/api.py", old="a", new="c")], "process", 0.0)
    shared.verdict(CASE, [Edit(path="shop/db.py", old="a", new="b")], "process", 0.0)
    shared.verdict(CASE, [Edit(path="shop/api.py", old="z", new="b")], "process", 0.0)
    shared.verdict(CASE, [*FIX, *FIX], "process", 0.0)
    shared.verdict(CASE, FIX, "docker", 0.0)
    assert len(verified) == 7
    shared.verdict(CASE, FIX, "process", 0.0, thread_pools=True)  # agent v1.5's world is another verdict
    shared.verdict(CASE, FIX, "process", 0.0, thread_pools=True)
    assert len(verified) == 8 and verified[-1][3]
    for failing in ("slow", "dead"):
        edits = [Edit(path="shop/api.py", old="a", new=failing)]
        shared.verdict(CASE, edits, "process", 0.0)
        shared.verdict(CASE, edits, "process", 0.0)
    assert len(verified) == 12


def test_only_the_parents_own_failures_are_not_judgements_of_the_fix() -> None:
    def judged(detail: str) -> bool:
        return judged_the_fix(Verdict(applied=True, healthy=False, detail=detail, isolation="process"))

    assert not judged("verification timed out after 180 s")
    assert not judged("verifier failed: Traceback")
    for worker_says in ("patch does not apply: x", "service failed to run with the patch: x", "still alerting"):
        assert judged(worker_says)


def _state(incident: Incident, truth: GroundTruth) -> str:
    commits = [(c.id, c.at_ms, c.author, c.message, c.before, c.after) for c in incident.commits]
    return repr((incident.alert, incident.now_ms, incident.logs, incident.series, commits, truth))


def test_a_run_leaves_the_incident_it_shares_as_it_found_it() -> None:
    """Shared runs are handed the same incident and ground truth, so no run may change them. This replays a
    committed run with many tool calls, verifies its fix and grades it, and compares everything before and after."""
    path = REPO / "evals" / "results-v1.3" / "core" / "claude-haiku-5-5.jsonl"
    stored = max(
        (r for r in load_results(path) if r.case_id.startswith("bundle_discount_keyerror")), key=lambda r: r.tool_calls
    )
    case = dataset.by_id()[stored.case_id]
    shared = Shared()
    incident, truth = shared.incident(case)
    before = _state(incident, truth)
    provider = StoredProvider("replay", ResponseStore(REPO / "recordings" / "eval" / "claude-haiku-5-5"), None)
    config = stored.config or AgentConfig(model="claude-haiku-5-5")
    tracer = RunTracer(None, run_id="perf")
    try:
        result = run_agent(incident, provider, config, tracer, sample=stored.sample)
    finally:
        tracer.close()
    assert result.tool_calls == stored.tool_calls > 5
    assert _state(incident, truth) == before


def test_the_snapshot_series_cut_from_the_whole_run_equal_series_built_to_the_snapshot() -> None:
    scenario, incident, _ = run_benchmark_case("bundle_discount_keyerror-1")
    telemetry = world.simulate(scenario.spec)
    duration = scenario.spec.duration_ms
    built = build_series(telemetry, duration)
    assert series_until(built, duration, telemetry, incident.now_ms) == incident.series
    whole = [STEP_MS, incident.now_ms - STEP_MS, incident.now_ms, (duration // STEP_MS) * STEP_MS]
    after_end = (duration // STEP_MS + 1) * STEP_MS  # a whole minute past the run, as a minefield snapshot can be
    others = [0.0, 1.0, incident.now_ms + 1.0, duration, after_end]  # not cut: built again
    for end in whole + others:
        assert series_until(built, duration, telemetry, end) == build_series(telemetry, end), end


def test_the_verifier_told_the_snapshot_time_judges_as_it_does_from_the_incident() -> None:
    scenario, incident, truth = run_benchmark_case("bundle_discount_keyerror-1")
    for edits in (truth.fault.reference_fix(truth.plan), [], [Edit(path="shop/api.py", old="nope", new="x")]):
        assert verify_fix_at(scenario, incident.now_ms, edits) == verify_fix(scenario, incident, edits)


def test_a_shop_file_is_checked_and_compiled_once_and_any_change_compiles_it_again() -> None:
    source = "def f():\n    return 1\n"
    code = loader._checked_code("shop/a.py", source)
    assert loader._checked_code("shop/a.py", source) is code
    assert loader._checked_code("shop/b.py", source).co_filename == "shop/b.py"
    assert loader._checked_code("shop/a.py", source.replace("1", "2")) is not code
    for _ in range(2):  # a forbidden file is refused on every load, never served from the cache
        with pytest.raises(ForbiddenCode):
            loader._checked_code("shop/a.py", "x = ().__class__\n")


@pytest.mark.parametrize("n", [1, 2, 3, 7, 8, 9, 40, 1000])
def test_the_bootstrap_draws_the_indices_random_choice_would(n: int) -> None:
    fast, slow = random.Random(n), random.Random(n)
    items = list(range(n))
    assert stats._choices(fast, n, 3_000) == [slow.choice(items) for _ in range(3_000)]
    assert fast.random() == slow.random()  # and leaves the generator where choice would


def test_a_replay_shares_one_simulation_per_case_and_reports_in_the_order_given(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rows = replay_check.choose([REPO / "evals" / "results-v1.3" / "core"], 1)
    rows = rows + rows[:1]  # the first case again, last
    assert len({row.case_id for _, row in rows}) > 1
    seen: list[str] = []
    replayed: list[tuple[str, Shared | None]] = []

    def fake(label: str, stored: CaseResult, recordings: Path, runs: Path, shared: Shared | None = None) -> RowCheck:
        replayed.append((stored.case_id, shared))
        return RowCheck(file=label, case_id=stored.case_id, sample=0, status="x", seconds=0.0)

    monkeypatch.setattr(replay_check, "replay_row", fake)
    checks = replay_check.replay(rows, tmp_path, on_check=lambda c: seen.append(c.case_id))
    assert seen == [c.case_id for c in checks] == [row.case_id for _, row in rows]
    first, again = replayed[0], next(r for r in replayed[1:] if r[0] == replayed[0][0])
    assert first[1] is again[1] is not None
