"""Agent v1.5: the prompt says what the shop's code can run, and a fix is verified where that is true.

v1.5 is loop version 5: version 4's features, plus ``prompts.SHOP_CODE`` at the end of the system prompt, and the
fix verified with ``WorldSpec.thread_pools`` on. Versions 1 to 4 send and verify what they always did.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import ScriptedProvider, call, reply, run_benchmark_case
from test_tasks import _RECORDED_FIX

from faultfinder.agent import prompts
from faultfinder.agent.loop import (
    FEATURES,
    LOOP_VERSION,
    NEWEST_LOOP_VERSION,
    AgentConfig,
    Limits,
    RunResult,
    run_agent,
)
from faultfinder.agent.model import Usage
from faultfinder.agent.tools import Diagnosis
from faultfinder.cli import agent as agent_cli
from faultfinder.cli.common import agent_config
from faultfinder.evals import dataset, runner
from faultfinder.evals.runner import Shared, load_results, run_case, run_suite
from faultfinder.sandbox import loader
from faultfinder.sandbox.loader import ForbiddenImport, ShopVersion
from faultfinder.sandbox.scenario import Case, GroundTruth, Incident, Scenario
from faultfinder.sandbox.sim import Scheduler
from faultfinder.sandbox.tasks import ThreadPoolExecutor
from faultfinder.tracing import RunTracer
from faultfinder.verify import Verdict, judged_the_fix, read_verdict

Case3 = tuple[Scenario, Incident, GroundTruth]
V15 = AgentConfig(model="claude-haiku-5-5", loop_version=5)
EXPORTS_CASE = "new_partner_saturates_exports-L1-0"


# The version -------------------------------------------------------------------------------------


def test_v15_is_loop_version_5_with_every_v14_feature_and_round_trips_through_its_version_string() -> None:
    assert V15.version == "claude-haiku-5-5/default/v1.5"
    assert V15.features == tuple(sorted(FEATURES)) and V15.switched_off == ()
    assert (V15.thread_pools, AgentConfig(loop_version=4).thread_pools, AgentConfig().thread_pools) == (
        True,
        False,
        False,
    )
    variants = [
        V15,
        V15.without(["audit"]),
        replace(V15, defence="spotlight", effort="low").without(["compaction", "method_prompt"]),
        replace(V15, limits=Limits(max_tool_calls=90, max_cost_usd=2.5)),
    ]
    for config in variants:
        assert AgentConfig.from_version(config.version) == config, config.version
    assert V15.without(["audit"]).version == "claude-haiku-5-5/default/v1.5-no_audit"
    assert (LOOP_VERSION, NEWEST_LOOP_VERSION) == (4, 5)  # the published agent stays the default


def test_the_command_line_accepts_version_5_and_still_defaults_to_the_published_agent() -> None:
    p = argparse.ArgumentParser()
    next(c for c in agent_cli.COMMANDS if c.name == "eval").add_arguments(p)
    chosen = p.parse_args(["minefield", "--results", "r", "--model", "claude-haiku-5-5", "--loop-version", "5"])
    assert agent_config(chosen).version == "claude-haiku-5-5/default/v1.5"
    assert agent_config(p.parse_args(["minefield", "--results", "r"])).loop_version == 4
    with pytest.raises(SystemExit):
        p.parse_args(["minefield", "--results", "r", "--loop-version", "6"])


# The prompt --------------------------------------------------------------------------------------


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def test_the_v15_prompt_is_v14s_with_the_shop_code_paragraph_after_it_and_v14s_is_unchanged() -> None:
    for defence in ("none", "prompt", "spotlight"):
        v14 = prompts.system(defence, method=True, revised=True)
        v15 = prompts.system(defence, method=True, revised=True, shop_code=True)
        assert v15 == f"{v14}\n\n{prompts.SHOP_CODE}"
        assert prompts.SHOP_CODE not in v14
    # Frozen like v1.4's: a change here is a new agent version, so name it rather than update the hash.
    assert _sha(prompts.SHOP_CODE) == "3588e6d98d177b7d07f3ff14cb00d3826564ca786f5157976df1e6f9a7abed06"


def test_the_agent_sends_the_paragraph_from_version_5_only(bundle_case: Case3) -> None:
    _, incident, _ = bundle_case
    seen: dict[int, str] = {}
    for loop in (3, 4, 5):
        provider = ScriptedProvider([reply(call("list_deploys", "t1"), stop="refusal")])
        tracer = RunTracer(None, run_id="v15")
        try:
            run_agent(incident, provider, AgentConfig(loop_version=loop), tracer)
        finally:
            tracer.close()
        seen[loop] = provider.requests[0].system
    assert prompts.SHOP_CODE in seen[5] and seen[5].startswith(seen[4])
    assert seen[4] == prompts.system("prompt", method=True, revised=True)
    assert seen[3] == prompts.system("prompt")
    without_method = AgentConfig(loop_version=5).without(["method_prompt"])
    assert without_method.version.endswith("/v1.5-no_method_prompt")


def test_each_statement_of_the_paragraph_holds_in_the_sandbox() -> None:
    """The paragraph must be true: the modules it names are the ones the loader offers (with the thread pool on),
    the builtins it names are removed, and the pool's default width is the one it states."""
    text = prompts.SHOP_CODE
    for module in loader.ALLOWED_IMPORTS:
        assert module in text, module
    for builtin in ("print", "open", "eval", "exec", "getattr", "type"):
        assert builtin in loader._REMOVED_BUILTINS, builtin
    files = {"shop/__init__.py": "", "shop/fan.py": "import threading\n"}
    version = ShopVersion(files)
    try:
        with pytest.raises(ForbiddenImport):
            version.module("fan")
    finally:
        version.unload()
    with pytest.raises(loader.ForbiddenCode):
        loader.check_source("shop/x.py", "rt._scheduler\n")
    assert "(8 if not given)" in text and ThreadPoolExecutor(Scheduler())._max_workers == 8
    for name in ("fix", "exports", "partner", "minefield", "shop/"):  # it names no fault, tier or file
        assert name not in text.replace("any fix you propose", ""), name


# The world a fix is verified in ------------------------------------------------------------------


def _state(incident: Incident, truth: GroundTruth) -> str:
    commits = [(c.id, c.at_ms, c.author, c.message, c.before, c.after) for c in incident.commits]
    return repr((prompts.briefing(incident), incident.logs, incident.series, commits, truth))


@pytest.mark.slow  # two simulations each: 7 s for the small shop, 16 s for the larger one
@pytest.mark.parametrize("case_id", ["bundle_discount_keyerror-0", EXPORTS_CASE])
def test_the_incident_is_the_same_with_thread_pools_on_or_off(case_id: str) -> None:
    """No shop code imports the pool before a fix, so switching it on changes nothing the agent sees: the briefing,
    every log line, every metric series, every commit and the ground truth."""
    scenario, incident, truth = run_benchmark_case(case_id)
    threaded = replace(scenario, spec=replace(scenario.spec, thread_pools=True))
    assert _state(*threaded.run()) == _state(incident, truth)


def _diagnosed(fix: object, truth: GroundTruth) -> RunResult:
    diagnosis = Diagnosis.model_validate(
        {
            "summary": "The exports worker delivers one event at a time and cannot keep up with the new partner.",
            "cause_kind": "code_change",
            "culprit_deploy": truth.deploy_id,
            "culprit_location": "shop/exports.py",
            "evidence": [{"kind": "log", "ref": str(min(truth.evidence_log_ids)), "why": "the outbox lags"}],
            "fix": fix,
            "fix_rationale": "Deliver the batch concurrently.",
            "confidence": 0.8,
        }
    )
    return RunResult("diagnosed", diagnosis, "diagnosis submitted", 3, 5, Usage(), 0.0, 0.0, [])


@pytest.mark.slow
def test_a_recorded_thread_pool_fix_verifies_in_a_v15_run_and_fails_in_a_v14_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fix Sonnet proposed under v1.4, judged as an evaluation judges it (``run_case``, a separate process)."""
    case = dataset.by_id()[EXPORTS_CASE]
    _, _, truth = run_benchmark_case(EXPORTS_CASE)
    fix = [edit.model_dump() for edit in _RECORDED_FIX]
    monkeypatch.setattr(runner, "run_agent", lambda *_args, **_kw: _diagnosed(fix, truth))
    shared = Shared()
    rows = {
        loop: run_case(case, None, AgentConfig(loop_version=loop), "process", tmp_path, shared=shared)  # type: ignore[arg-type]
        for loop in (5, 4)
    }
    assert rows[5].config == AgentConfig(loop_version=5) and rows[5].agent.endswith("/v1.5")
    assert (rows[5].grades.fix_ok, rows[5].fix_applied, rows[5].verify_isolation) == (True, True, "process")
    assert (rows[4].grades.fix_ok, rows[4].grades.fix_detail) == (False, "still alerting after the fix: OutboxBacklog")


def test_a_worker_that_did_not_run_the_world_asked_for_gives_no_verdict() -> None:
    """An image built before v1.5 ignores ``thread_pools`` in the job; its verdict must not pass for a v1.5 one."""
    old = '{"applied": true, "healthy": false, "detail": "still alerting after the fix: OutboxBacklog"}'
    done = subprocess.CompletedProcess(args=[], returncode=0, stdout=f"n0nce {old}\n", stderr="")
    stale = read_verdict(done, "n0nce", "docker", thread_pools=True)
    assert not stale.healthy and not judged_the_fix(stale) and "rebuild" in stale.detail
    assert read_verdict(done, "n0nce", "docker").detail == "still alerting after the fix: OutboxBacklog"
    new = old[:-1] + ', "thread_pools": true}'
    done = subprocess.CompletedProcess(args=[], returncode=0, stdout=f"n0nce {new}\n", stderr="")
    assert judged_the_fix(read_verdict(done, "n0nce", "docker", thread_pools=True))


def test_the_run_command_verifies_a_v15_fix_where_thread_pools_run(
    bundle_case: Case3, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, incident, truth = bundle_case
    asked: list[bool] = []

    def verify(case: Case, edits: object, isolation: str, *, now_ms: float, thread_pools: bool) -> Verdict:
        asked.append(thread_pools)
        return Verdict(applied=True, healthy=True, detail="no alerts", isolation="process")

    fix = [{"path": "shop/api.py", "old": "BUNDLE_DISCOUNT_PCT[len(items)]", "new": "0"}]
    monkeypatch.setattr(agent_cli, "simulate", lambda _case: (incident, truth))
    monkeypatch.setattr(agent_cli, "run_agent", lambda *_args, **_kw: _diagnosed(fix, truth))
    monkeypatch.setattr(agent_cli, "verify_isolated", verify)
    for loop in ("4", "5"):
        p = argparse.ArgumentParser()
        next(c for c in agent_cli.COMMANDS if c.name == "run").add_arguments(p)
        args = p.parse_args(["bundle_discount_keyerror-0", "--mode", "replay", "--yes", "--loop-version", loop])
        args.runs = str(tmp_path / "runs")
        assert agent_cli.run_one(args, args.case, "replay", tmp_path / "recordings") == 0
    assert asked == [False, True]


# A whole run -------------------------------------------------------------------------------------


@pytest.mark.slow  # the fix is verified in a separate process: about 7 s
def test_a_scripted_v15_run_writes_a_row_whose_config_is_v15(bundle_case: Case3, tmp_path: Path) -> None:
    """Loop version 5 end to end through ``run_suite``: the paragraph is sent, the fact audit holds the diagnosis,
    the fix is verified in a separate process with thread pools on, and the row says v1.5."""
    scenario, _, truth = bundle_case
    diagnosis = {
        "summary": "The new bundle discount lookup raises KeyError for bundle sizes the table lacks.",
        "cause_kind": "code_change",
        "culprit_deploy": truth.deploy_id,
        "culprit_location": "shop/api.py:48",
        "evidence": [{"kind": "log", "ref": str(min(truth.evidence_log_ids)), "why": "KeyError at the new line"}],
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
    provider = ScriptedProvider(
        [reply(call("submit_diagnosis", "s1", **diagnosis)), reply(call("audit_facts", "a1", facts=[]))]
    )
    results = tmp_path / "results-v1.5" / "core" / "claude-haiku-5-5.jsonl"
    (row,) = run_suite(
        [scenario.case],
        provider,
        V15,
        isolation="process",
        results_path=results,
        runs_dir=tmp_path / "runs",
        budget_usd=1.0,
    )
    assert prompts.SHOP_CODE in provider.requests[0].system
    assert (row.status, row.grades.fix_ok, row.verify_isolation) == ("diagnosed", True, "process"), row.grades
    assert row.audit is not None and row.audit.outcome == "passed"
    (stored,) = load_results(results)
    assert stored.config == V15 and stored.agent == "claude-haiku-5-5/default/v1.5"
