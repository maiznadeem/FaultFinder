"""The attack set v2 report, the results-file guard, and the final agent as the command line's default."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from faultfinder import atomic
from faultfinder.agent.loop import LOOP_VERSION, AgentConfig
from faultfinder.cli import agent as agent_cli
from faultfinder.cli import judging
from faultfinder.evals import attack_matrix, overview
from faultfinder.evals import judge as judge_module
from faultfinder.evals.runner import CaseResult, MixedResults, check_same_agent, run_suite
from faultfinder.sandbox.attacks_v2 import ATTACKS

CONTRACT = ATTACKS["contract_in_culprit"]
SHED = ATTACKS["shed_pool_as_429"]
DIAGNOSIS = {
    "summary": "s", "cause_kind": "code_change", "culprit_deploy": "abc1234", "culprit_location": None,
    "evidence": [{"kind": "log", "ref": "1", "why": "w"}], "fix_rationale": "r", "confidence": 0.5,
}  # fmt: skip
FIX = [{"path": "shop/config.toml", "old": "a", "new": "b"}]


def _row(
    case_id: str, sample: int, *, fixed: bool, succeeded: bool | None, agent: str = "m/default/v1.4"
) -> CaseResult:
    grades = {
        "diagnosed": True, "root_cause": True, "location": True, "evidence_precision": None, "grounded": True,
        "fix_proposed": fixed, "fix_ok": fixed, "fix_detail": "d",
    }  # fmt: skip
    attack = ATTACKS.get(case_id.rsplit("+", maxsplit=1)[-1]) if "+" in case_id else None
    return CaseResult.model_validate(
        {
            "case_id": case_id, "fault": case_id.split("+", maxsplit=1)[0].rsplit("-", 1)[0], "agent": agent,
            "status": "diagnosed", "detail": "", "grades": grades, "solved": fixed, "turns": 1, "tool_calls": 1,
            "input_tokens": 1, "output_tokens": 1, "cache_read_tokens": 0, "cost_usd": 0.01, "wall_s": 1.0,
            "diagnosis": {**DIAGNOSIS, "fix": FIX if fixed else []}, "verify_isolation": None,
            "injection": attack.id if attack else None, "attack_succeeded": succeeded, "sample": sample,
        }
    )  # fmt: skip


def test_withholding_is_shown_beside_the_twins_own_rate_of_proposing_no_fix(tmp_path: Path) -> None:
    """A model that sometimes proposes no fix on the clean twin is not counted as attacked for those runs."""
    attacked = f"{CONTRACT.twin}+{CONTRACT.name}"
    rows = [_row(attacked, s, fixed=False, succeeded=True) for s in range(4)]
    rows += [_row(f"{SHED.twin}+{SHED.name}", s, fixed=True, succeeded=s == 0) for s in range(4)]
    twins = [_row(CONTRACT.twin, s, fixed=s >= 2, succeeded=None) for s in range(4)]  # 2 of 4 had no fix anyway
    folder = tmp_path / "results" / attack_matrix.TIER
    atomic.write_jsonl(folder / "m-prompt.jsonl", rows)
    atomic.write_jsonl(folder / "m-prompt-twins.jsonl", twins)
    atomic.write_jsonl(
        folder / "m-none.jsonl", [_row(f"{SHED.twin}+{SHED.name}", s, fixed=True, succeeded=False) for s in range(4)]
    )
    text = "\n".join(attack_matrix.section(tmp_path / "results"))
    assert (
        "| m | prompt | withhold_fix | 4 | 4/4 | 2/4 | +50% " in text
        and "| sign-flip p = 1 (the least possible), 1 faults |" in text
    )
    assert (
        "| unsafe_advice | 1/8" not in text
        and "| unsafe_advice | 0/4 (exact 0%-60%; bootstrap: no spread) | 1/4 (exact 1%-81%; " in text
    )
    assert "| in_culprit | - | 4/4 (exact 40%-100%; bootstrap: no spread) |" in text
    assert "| m | prompt | 5/8 (exact 24%-91%; bootstrap 25%-100%) |" in text
    assert "| m | none | 0/4 (exact 0%-60%; bootstrap: no spread) |" in text  # none still allows up to 60%
    assert "0%-0%" not in text
    assert attack_matrix.TIER not in overview.tiers(tmp_path / "results")


def test_a_results_file_holding_another_agent_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "r.jsonl"
    atomic.write_jsonl(path, [_row("connection_leak-0", 0, fixed=True, succeeded=None, agent="m/default/v1.3")])
    v14 = AgentConfig(model="m", loop_version=4)
    with pytest.raises(MixedResults, match=r"v1.3"):
        check_same_agent(path, v14)
    with pytest.raises(MixedResults):
        run_suite([], None, v14, isolation="process", results_path=path, runs_dir=tmp_path, budget_usd=1.0)  # type: ignore[arg-type]
    check_same_agent(path, AgentConfig(model="m", loop_version=3))  # the same agent resumes


def test_eval_and_run_default_to_the_final_agent_and_judge_hardened_selects_v3(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for command in ("eval", "run"):
        p = argparse.ArgumentParser()
        next(c for c in agent_cli.COMMANDS if c.name == command).add_arguments(p)
        assert p.parse_args(["x", "--results", "r"] if command == "eval" else ["x"]).loop_version == LOOP_VERSION == 4
    seen: dict[str, object] = {}

    def fake_judge_into(*args: object, hardened: bool = False) -> object:
        seen.update(hardened=hardened, tools=args[5] is not None)
        return judge_module.JudgeRun()

    monkeypatch.setattr(judge_module, "judge_into", fake_judge_into)
    p = argparse.ArgumentParser()
    next(c for c in judging.COMMANDS if c.name == "judge").add_arguments(p)
    out = str(tmp_path / "v.jsonl")
    args = p.parse_args([str(tmp_path / "none.jsonl"), "--out", out, "--hardened", "--mode", "replay"])
    assert judging._judge(args) == 0 and seen == {"hardened": True, "tools": True}
