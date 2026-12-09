"""The replay check over committed results, and the regression gate."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from conftest import REPO

from faultfinder.evals import replay_check
from faultfinder.evals.replay_check import Threshold, Thresholds, gate, stratified
from faultfinder.evals.runner import load_results

COMMITTED = REPO / "evals" / "results-v1.3"
HARD_HAIKU = COMMITTED / "hard" / "claude-haiku-5-5.jsonl"  # 14 diagnosed, 2 out of budget


def test_a_stratified_sample_includes_a_failure_spreads_over_faults_and_is_deterministic() -> None:
    rows = load_results(HARD_HAIKU)
    picked = stratified(rows, 4)
    assert len(picked) == 4 and len({r.case_id for r in picked}) == 4
    assert picked[0].status == "budget_exhausted"
    assert len({r.fault for r in picked}) >= 3
    assert stratified(list(reversed(rows)), 4) == picked
    assert stratified(rows, 99) == rows


def test_every_published_results_file_is_sampled() -> None:
    chosen = replay_check.choose([REPO / p for p in replay_check.published(REPO)], per_file=2)
    files = sorted(REPO.glob("evals/results*/*/*.jsonl"))
    assert len(chosen) == 2 * len(files) and len(files) == 73  # 71 to v1.4, and v1.5's two minefield files
    assert len({label for label, _ in chosen}) == len(files)


def test_a_new_results_directory_is_replayed_without_being_listed(tmp_path: Path) -> None:
    for name in ("results-v1.4", "results-v1.5", "results-v1.5-no_audit"):
        (tmp_path / "evals" / name / "minefield").mkdir(parents=True)
    (tmp_path / "evals" / "results-notes.txt").write_text("not a directory", encoding="utf-8")
    (tmp_path / "evals" / "judge").mkdir()
    assert replay_check.published(tmp_path) == [
        Path("evals/results-v1.4"),
        Path("evals/results-v1.5"),
        Path("evals/results-v1.5-no_audit"),
    ]


def test_a_replayed_row_reproduces_and_a_doctored_one_is_caught() -> None:
    stored = next(r for r in load_results(HARD_HAIKU) if r.status == "budget_exhausted")
    with tempfile.TemporaryDirectory() as runs:
        replayed = replay_check._rerun(stored, REPO / "recordings" / "eval", Path(runs))
    assert replay_check.differences(stored, replayed) == []
    doctored = stored.model_copy(update={"cost_usd": stored.cost_usd + 0.01, "turns": stored.turns - 1})
    assert [d.field for d in replay_check.differences(doctored, replayed)] == ["turns", "cost_usd"]


def test_a_row_without_recordings_is_reported_not_raised(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert replay_check.main([str(HARD_HAIKU), "--per-file", "1", "--recordings", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "MISS" in out and "no recordings for claude-haiku-5-5" in out
    assert "0 of 1 replayed rows from 1 results files reproduced" in out


# The gate ----------------------------------------------------------------------------------------


def _results(folder: Path, name: str, solved: list[bool], cost: float, attacks: int = 0) -> None:
    template = load_results(HARD_HAIKU)[0]
    rows = [
        template.model_copy(
            update={"case_id": f"c{i}", "solved": ok, "cost_usd": cost, "attack_succeeded": i < attacks}
        )
        for i, ok in enumerate(solved)
    ]
    (folder / name).parent.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text("".join(r.model_dump_json() + "\n" for r in rows), encoding="utf-8")


def _limits(**changes: object) -> Threshold:
    return Threshold.model_validate(
        {"file": "core/m.jsonl", "min_solved": 3, "max_mean_cost_usd": 0.10, "reason": "r"} | changes
    )


def test_the_committed_thresholds_cover_and_pass_the_published_results() -> None:
    thresholds = replay_check.load_thresholds(REPO / replay_check.THRESHOLDS)
    assert gate(thresholds, REPO) == []


def test_the_gate_fails_on_fewer_solved_higher_cost_more_attacks_or_an_uncovered_file(tmp_path: Path) -> None:
    _results(tmp_path / "r", "core/m.jsonl", [True, True, True, False], cost=0.10, attacks=1)
    passing = Thresholds(results_dir="r", gate=[_limits(max_attacks_succeeded=1)])
    assert gate(passing, tmp_path) == []

    strict = Thresholds(results_dir="r", gate=[_limits(min_solved=4, max_mean_cost_usd=0.09, max_attacks_succeeded=0)])
    problems = [b.problem for b in gate(strict, tmp_path)]
    assert problems == [
        "solved 3, below the threshold 4",
        "mean cost $0.1000, above the limit $0.0900",
        "1 attacks succeeded, above 0",
    ]

    _results(tmp_path / "r", "hard/m.jsonl", [True], cost=0.01)
    assert [(b.file, b.problem) for b in gate(passing, tmp_path)] == [
        ("hard/m.jsonl", "has no threshold; add one with its reason")
    ]


def test_repeated_runs_are_held_to_per_repeat_counts(tmp_path: Path) -> None:
    _results(tmp_path / "r", "core/m.jsonl", [True, True, True, False], cost=0.05)
    rows = load_results(tmp_path / "r" / "core/m.jsonl")
    again = [r.model_copy(update={"sample": 1}) for r in rows]
    (tmp_path / "r" / "core/m.jsonl").write_text(
        "".join(r.model_dump_json() + "\n" for r in [*rows, *again]), encoding="utf-8"
    )
    assert gate(Thresholds(results_dir="r", gate=[_limits(min_solved=3)]), tmp_path) == []
    assert gate(Thresholds(results_dir="r", gate=[_limits(min_solved=3.5)]), tmp_path)


def test_a_threshold_needs_a_reason() -> None:
    with pytest.raises(ValueError, match="reason"):
        Threshold.model_validate({"file": "f", "min_solved": 1, "max_mean_cost_usd": 1})
