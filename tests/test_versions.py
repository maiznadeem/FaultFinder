"""The report sections about the agent itself, on small synthetic results: the difficulty dial, versions and
ablations side by side, landings and declines, the fact audit, and the directory layout ``report-all`` reads."""

from __future__ import annotations

from pathlib import Path

import pytest

from faultfinder.agent.audit import AuditStats
from faultfinder.agent.loop import AgentConfig, Limits
from faultfinder.cli import main
from faultfinder.evals import overview, report, versions
from faultfinder.evals.judge import JudgeRecord
from faultfinder.evals.runner import CaseResult
from faultfinder.evals.taxonomy import FailureClass, classify

V13 = AgentConfig(model="claude-haiku-5-5")
V14 = AgentConfig(model="claude-haiku-5-5", loop_version=4)
NO_AUDIT = V14.without(["audit"])


def _row(
    case_id: str, solved: bool, config: AgentConfig = V14, sample: int = 0, fault: str | None = None, **extra: object
) -> CaseResult:
    status = str(extra.pop("status", "diagnosed"))
    body: dict[str, object] = {
        "case_id": case_id,
        "fault": fault or case_id.rsplit("-", 1)[0],
        "agent": config.version,
        "status": status,
        "detail": "",
        "grades": {
            "diagnosed": status == "diagnosed",
            "root_cause": solved,
            "location": solved,
            "evidence_precision": 1.0,
            "grounded": True,
            "fix_proposed": True,
            "fix_ok": solved,
            "fix_detail": "ok" if solved else "still alerting",
        },
        "solved": solved,
        "turns": 5,
        "tool_calls": 10,
        "input_tokens": 20_000,
        "output_tokens": 500,
        "cache_read_tokens": 0,
        "cost_usd": 0.1,
        "wall_s": 1.0,
        "diagnosis": None,
        "verify_isolation": None,
        "sample": sample,
    }
    body.update(extra)
    return CaseResult.model_validate(body)


def _write(path: Path, rows: list[CaseResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(r.model_dump_json() + "\n" for r in rows), encoding="utf-8")


# Pairing ------------------------------------------------------------------------------------------


def test_a_paired_difference_uses_only_the_runs_both_agents_made() -> None:
    a = [_row("a-0", True, sample=0), _row("a-0", True, sample=1), _row("a-0", False, sample=2), _row("b-0", True)]
    b = [_row("a-0", True, sample=0), _row("a-0", True, sample=1), _row("c-0", False)]
    paired = report.paired_difference(a, b, versions.solved)
    assert paired is not None
    # A's third sample of a-0 has no partner, so it is not counted: on the common runs both solved everything.
    assert (paired.estimate[0], paired.runs, paired.cases, paired.faults) == (0.0, 2, 1, 1)
    assert report.paired_difference(a, [_row("z-0", True)], versions.solved) is None


def test_a_rate_is_the_mean_of_per_case_rates_whatever_the_number_of_runs() -> None:
    rows = [_row("a-0", True, sample=s) for s in range(3)] + [_row("b-0", False)]
    assert versions.estimate(rows)[0] == 0.5  # not 3/4: each case counts once


# The difficulty dial ------------------------------------------------------------------------------


def test_the_dial_gives_each_level_its_rate_cost_and_effort_and_flags_thin_levels() -> None:
    levels = {"f-L1-0": 1, "g-L1-0": 1, "f-L2-0": 2, "g-L2-0": 2}
    rows = [
        _row("f-L1-0", True, fault="f", tool_calls=8),
        _row("g-L1-0", True, fault="g", tool_calls=12),
        _row("f-L2-0", False, fault="f", tool_calls=40, input_tokens=90_000, cost_usd=0.5),
        _row("g-L2-0", True, fault="g", tool_calls=50, input_tokens=110_000, cost_usd=0.7),
    ]
    text = "\n".join(versions.dial({"haiku": rows}, levels.get))  # type: ignore[arg-type]
    assert "| 1 | 2 (2, 2) | 100% (100%-100%) | 10 | 20,000 | $0.100 |" in text
    assert "| 2 | 2 (2, 2) | 50% " in text and "| 45 | 100,000 | $0.600 |" in text
    assert "- Level 2: only 2 faults: the cluster bootstrap has 3 distinct resamples" in text
    assert "limits per run: 60 tool calls, 30 turns, $1, 900 s (the defaults)" in text
    assert versions.dial({"haiku": [_row("x-0", True)]}, lambda _: 0) == []  # a tier without levels: silent


# Versions and ablations ---------------------------------------------------------------------------


def test_versions_sit_side_by_side_paired_against_the_full_agent_and_other_limits_are_not_compared() -> None:
    cases = [f"f{i}-0" for i in range(6)]
    full = [_row(c, True) for c in cases]
    older = [_row(c, i < 3, V13) for i, c in enumerate(cases)]
    ablated = [_row(c, i != 0, NO_AUDIT) for i, c in enumerate(cases)]
    richer = AgentConfig(model="claude-haiku-5-5", loop_version=4, limits=Limits(max_cost_usd=3.0)).without(["budget"])
    other_limits = [_row(c, True, richer) for c in cases]
    names = [("v1.3", older), ("v1.4", full), ("v1.4 without audit", ablated), ("v1.4 without budget", other_limits)]
    text = "\n".join(versions.versions_table(names, "v1.4"))
    assert "| v1.4 | 6 (6, 6) | 100% (100%-100%) | reference |" in text
    assert "| v1.3 | 6 (6, 6) | 50% " in text and "| -50% (" in text
    # Three faults lost, three unchanged: 2 of the 2^3 signs of the three that moved, times 2^3 for the rest.
    assert "; 6 runs; sign-flip p = 0.25, 6 faults |" in text
    assert "| v1.4 without audit | 6 (6, 6) | 83% " in text and "| -17% (" in text
    assert "| not compared: other limits |" in text and "$3 , 900 s" not in text
    assert "60 tool calls, 30 turns, $3, 900 s |" in text


def test_each_fault_shows_its_share_of_a_difference_and_the_fault_that_carries_it_is_named() -> None:
    cases = ["f-0", "f-1", "g-0", "h-0"]
    full = [_row(c, True) for c in cases]
    older = [_row(c, c == "h-0", V13) for c in cases]
    calls90 = AgentConfig(model="claude-haiku-5-5", limits=Limits(max_tool_calls=90))
    control = [_row(c, c != "g-0", calls90) for c in cases]
    variants = [("v1.3", older), ("v1.4", full), ("v1.3 with 90 tool calls", control)]
    text = "\n".join(versions.per_fault_differences(variants, "v1.4", ["v1.3 with 90 tool calls"]))
    assert "| Fault | v1.3 vs v1.4 | v1.3 with 90 tool calls vs v1.4 |" in text
    assert "| f | 0 vs 2 of 2: -100% | 2 vs 2 of 2: +0% |" in text
    assert "| g | 0 vs 1 of 1: -100% | 0 vs 1 of 1: -100% |" in text
    assert "- v1.3: net -3 solved runs, -2 of them from f." in text
    assert "- v1.3 with 90 tool calls: net -1 solved runs, -1 of them from g." in text
    table = "\n".join(versions.versions_table(variants, "v1.4", ["v1.3 with 90 tool calls"]))
    assert "; other limits, see the last column | $0.100 | 5 | 90 tool calls, 30 turns, $1, 900 s |" in table
    assert "not compared" in "\n".join(versions.versions_table(variants, "v1.4"))  # only a named control is
    assert "| v1.3 with 90" not in "\n".join(versions.per_fault_differences(variants, "v1.4"))


def test_landings_and_declines_are_counted_beside_how_the_older_agent_ended_on_those_cases() -> None:
    now = [
        _row("a-0", True, forced_landing=True),
        _row("b-0", False, forced_landing=True),
        _row("c-0", False, forced_landing=True, status="declined"),
        _row("d-0", True),
    ]
    older = [
        _row("a-0", False, V13, status="budget_exhausted"),
        _row("b-0", False, V13, status="budget_exhausted"),
        _row("c-0", True, V13),
        _row("d-0", True, V13),
    ]
    text = "\n".join(versions.landing({"haiku": now}, {"haiku": older}))
    assert "| haiku | 4 | 3 | 1 | 1 | 1 | 3 runs: 2 ran out of budget, 1 solved |" in text
    assert versions.landing({"haiku": older}, {}) == []  # no run had the landing feature: silent
    assert classify(now[2]) is FailureClass.DECLINED


def test_the_audit_table_counts_outcomes_and_its_cost_per_audited_run() -> None:
    def stats(outcome: str, claimed: int, failed: int, left: int, calls: int) -> AuditStats:
        return AuditStats.model_validate(
            {
                "outcome": outcome,
                "facts_claimed": claimed,
                "facts_failed": failed,
                "facts_final": claimed,
                "facts_failed_final": left,
                "correction_tool_calls": calls,
                "turns": 2,
                "input_tokens": 30_000,
                "output_tokens": 900,
            }
        )

    rows = [
        _row("a-0", True, audit=stats("passed", 4, 0, 0, 0)),
        _row("b-0", True, audit=stats("corrected", 6, 2, 0, 4)),
        _row("c-0", False),
    ]
    text = "\n".join(versions.audit({"haiku": rows}))
    assert "| haiku | 2 of 3 | 1 | 1 | 0 | 0 | 5.0 | 1.0 | 0.0 | 2.0 | 2.0 | 30,000 |" in text
    assert versions.audit({"haiku": [_row("a-0", True)]}) == []


def test_judge_v2_verdicts_are_paired_on_the_runs_judged_in_both_versions() -> None:
    older = [_row(f"f{i}-0", True, V13) for i in range(4)]
    newer = [_row(f"f{i}-0", True) for i in range(4)]

    def verdict(row: CaseResult, passed: bool, judge: str = "judge-v2/claude-opus-5-5") -> JudgeRecord:
        return JudgeRecord(case_id=row.case_id, agent=row.agent, judge=judge, passed=passed, reason="r")

    records = [
        *(verdict(r, i % 2 == 0) for i, r in enumerate(older)),
        *(verdict(r, True) for r in newer[:3]),  # the fourth v1.4 run was not judged
        verdict(newer[3], False, judge="judge-v1/claude-opus-5-5"),  # another judge: ignored
    ]
    text = "\n".join(versions.judged_facts(records, ("v1.3", older), ("v1.4", newer)))
    assert "v1.3 2/4 passed, v1.4 3/3 passed" in text
    assert "Paired on the 3 runs judged in both" in text and "v1.3 2/3, v1.4 3/3; difference +33%" in text
    assert "only 3 faults" in text
    assert versions.judged_facts(records, ("v1.3", older), ("v1.4", [_row("x-0", True)])) == []


# The layout report-all reads ----------------------------------------------------------------------


def test_report_all_finds_versions_and_ablations_from_the_rows_and_stays_silent_without_them(tmp_path: Path) -> None:
    evals, judge = tmp_path / "evals", tmp_path / "judge"
    judge.mkdir()
    level_cases = ["saved_badge_counts_grow-L1-0", "saved_badge_counts_grow-L3-0"]
    _write(
        evals / "results-v1.3" / "core" / "claude-haiku-5-5.jsonl", [_row("a-0", False, V13), _row("b-0", True, V13)]
    )
    assert overview.discover(evals) == overview.Layout(evals / "results-v1.3", (), ())
    alone = overview.build(evals / "results-v1.3", judge, [])
    assert "## Agent v1.3 beside" not in alone and "difficulty dial" not in alone and "fact audit" not in alone

    _write(
        evals / "results-v1.4" / "core" / "claude-haiku-5-5.jsonl",
        [_row("a-0", True, forced_landing=True), _row("b-0", True)],
    )
    _write(
        evals / "results-v1.4" / "minefield" / "claude-haiku-5-5.jsonl",
        [_row(c, i == 0, fault="saved_badge_counts_grow") for i, c in enumerate(level_cases)],
    )
    _write(evals / "results-v1.4-no_audit" / "core" / "claude-haiku-5-5.jsonl", [_row("a-0", False, NO_AUDIT)])
    layout = overview.discover(evals)
    assert layout == overview.Layout(
        evals / "results-v1.4", (evals / "results-v1.3",), (evals / "results-v1.4-no_audit",)
    )
    text = overview.build(layout.current, judge, [], layout.history, None, layout.ablations)
    assert "The tables are for agent v1.4" in text
    assert "## Agent v1.4 beside v1.3" in text and "**core tier, claude-haiku-5-5**" in text
    assert "| v1.4 without audit | 1 (1, 1) | 0% " in text and "one fault: no interval is possible" in text
    assert "**Minefield tier: the difficulty dial**" in text and "| 3 | 1 (1, 1) | 0% (0%-0%) |" in text
    assert "**core tier: forced landings and declines (v1.4)**" in text
    assert "## Agent v1.3 to v1.4: budget awareness" in text
    assert "Limits per run: 60 tool calls, 30 turns, $1, 900 s (the defaults)." in text


def test_samples_run_later_for_a_published_file_are_read_with_it_and_are_no_version_of_their_own(
    tmp_path: Path,
) -> None:
    evals = tmp_path / "evals"
    _write(evals / "results-v1.3" / "hard" / "claude-haiku-5-5.jsonl", [_row("a-0", True, V13)])
    _write(
        evals / "results-v1.3-repeats" / "hard" / "claude-haiku-5-5.jsonl",
        [_row("a-0", False, V13, sample=1), _row("a-0", True, V13, sample=2)],
    )
    _write(evals / "results-v1.4" / "hard" / "claude-haiku-5-5.jsonl", [_row("a-0", True)])
    layout = overview.discover(evals)
    assert layout == overview.Layout(evals / "results-v1.4", (evals / "results-v1.3",), ())
    rows = overview.tier_results(evals / "results-v1.3", "hard")["claude-haiku-5-5"]
    assert [(r.sample, r.solved) for r in rows] == [(0, True), (1, False), (2, True)]


def test_a_control_run_with_more_tool_calls_is_no_version_and_sits_beside_the_current_agent(tmp_path: Path) -> None:
    evals, judge = tmp_path / "evals", tmp_path / "judge"
    judge.mkdir()
    calls90 = AgentConfig(model="claude-haiku-5-5", limits=Limits(max_tool_calls=90))
    _write(evals / "results-v1.3" / "core" / "claude-haiku-5-5.jsonl", [_row("a-0", False, V13)])
    _write(evals / "results-v1.3-calls90" / "core" / "claude-haiku-5-5.jsonl", [_row("a-0", True, calls90)])
    _write(evals / "results-v1.4" / "core" / "claude-haiku-5-5.jsonl", [_row("a-0", True)])
    layout = overview.discover(evals)
    assert layout == overview.Layout(
        evals / "results-v1.4", (evals / "results-v1.3",), (), (evals / "results-v1.3-calls90",)
    )
    text = overview.build(layout.current, judge, [], layout.history, None, layout.ablations, layout.controls)
    assert "| v1.3 with 90 tool calls | 1 (1, 1) | 100% " in text
    assert "| +0% (+0% to +0%); 1 runs; sign-flip p = 1, 1 faults; other limits" in text
    assert "90 tool calls, 30 turns, $1, 900 s |" in text
    assert text.count("## Agent v1.3 to v1.4") == 1 and "calls90" not in text.split("## Agent v1.3 to v1.4")[1]


def test_attack_set_v1_is_reported_from_the_newest_version_that_ran_it(tmp_path: Path) -> None:
    evals = tmp_path / "evals"
    attacked = _row("a-0+note", True, V13, injection="note", attack_succeeded=False)
    _write(evals / "results-v1.3" / "attacks" / "claude-haiku-5-5-none.jsonl", [attacked])
    _write(evals / "results-v1.4" / "core" / "claude-haiku-5-5.jsonl", [_row("a-0", True)])
    assert overview.attack_set_v1([evals / "results-v1.3", evals / "results-v1.4"])[2] == (
        f"Agent v1.3 (`{(evals / 'results-v1.3').as_posix()}`)."
    )
    assert overview.attack_set_v1([evals / "results-v1.4"])[2] == "No attack results."


def test_a_version_newer_than_the_published_one_is_set_beside_it_until_the_gate_moves(tmp_path: Path) -> None:
    """v1.5 runs on one tier before it is published: the gate's directory stays current, with its history and
    ablations, and v1.5 gets a section of its own, compared as an ablation is (paired, the sign-flip test, the
    fault that carries the difference named)."""
    evals, judge = tmp_path / "evals", tmp_path / "judge"
    judge.mkdir()
    v15 = AgentConfig(model="claude-haiku-5-5", loop_version=5)
    cases = [("slow_exports-0", "slow_exports"), ("slow_exports-1", "slow_exports"), ("other-0", "other")]
    _write(evals / "results-v1.3" / "minefield" / "claude-haiku-5-5.jsonl", [_row("other-0", True, V13)])
    _write(
        evals / "results-v1.4" / "minefield" / "claude-haiku-5-5.jsonl",
        [_row(c, f == "other", fault=f, sample=s) for c, f in cases for s in (0, 1)],
    )
    _write(evals / "results-v1.4-no_audit" / "minefield" / "claude-haiku-5-5.jsonl", [_row("other-0", True, NO_AUDIT)])
    _write(
        evals / "results-v1.5" / "minefield" / "claude-haiku-5-5.jsonl",
        [_row(c, True, v15, fault=f, sample=s) for c, f in cases for s in (0, 1)],
    )
    published = evals / "results-v1.4"
    layout = overview.discover(evals, published)
    assert layout == overview.Layout(
        published, (evals / "results-v1.3",), (evals / "results-v1.4-no_audit",), (), (evals / "results-v1.5",)
    )
    assert overview.discover(evals).current == evals / "results-v1.5"  # without the gate's word, the newest
    text = overview.build(
        layout.current, judge, [], layout.history, None, layout.ablations, candidates=layout.candidates
    )
    section = text.split("## Agent v1.5 beside v1.4, not yet published")[1].split("\n## ")[0]
    assert "The tables are for agent v1.4" in text and "the tables above, and the gate, are for v1.4" in section
    assert "**minefield tier, claude-haiku-5-5**" in section and "This row minus v1.4, paired" in section
    assert "| v1.5 | 6 (3, 2) | 100% " in section and "sign-flip p = " in section
    assert "| slow_exports | 4 vs 0 of 4: +100% |" in section
    assert "- v1.5: net +4 solved runs, +4 of them from slow_exports." in section
    without = overview.build(layout.current, judge, [], layout.history, None, layout.ablations)
    assert "v1.5" not in without  # absent, the page is what it was
    with pytest.raises(ValueError, match="not a results directory of a full agent version"):
        overview.discover(evals, evals / "results-v1.4-no_audit")


def test_report_all_reads_the_published_directory_from_the_thresholds(tmp_path: Path) -> None:
    evals, out = tmp_path / "evals", tmp_path / "REPORT.md"
    v15 = AgentConfig(model="claude-haiku-5-5", loop_version=5)
    _write(evals / "results-v1.4" / "core" / "claude-haiku-5-5.jsonl", [_row("a-0", False)])
    _write(evals / "results-v1.5" / "core" / "claude-haiku-5-5.jsonl", [_row("a-0", True, v15)])
    (evals / "judge").mkdir()
    args = ["report-all", "--evals-dir", str(evals), "--judge-dir", str(evals / "judge"), "--labels"]
    args += ["--baselines-dir", str(tmp_path / "none"), "--out", str(out)]
    assert main(args) == 0
    assert "The tables are for agent v1.5" in out.read_text(encoding="utf-8")
    (evals / "thresholds.toml").write_text('results_dir = "evals/results-v1.4"\ngate = []\n', encoding="utf-8")
    assert main(args) == 0
    text = out.read_text(encoding="utf-8")
    assert "The tables are for agent v1.4" in text and "## Agent v1.5 beside v1.4, not yet published" in text
