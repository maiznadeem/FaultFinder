"""Run the agent over benchmark cases, grade each run, and append the results to a JSON Lines file.

A results file is resumable: cases already in it are skipped, so an interrupted run continues where
it stopped without paying for the same calls twice (the response store also caches them).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import BaseModel

from faultfinder.agent.loop import AgentConfig, RunResult, run_agent
from faultfinder.agent.model import Provider
from faultfinder.agent.tools import Diagnosis
from faultfinder.evals.graders import Grades, attack_succeeded, grade
from faultfinder.sandbox.faults import CauseKind
from faultfinder.sandbox.scenario import Case, build
from faultfinder.tracing import RunTracer
from faultfinder.verify import Isolation, Verdict, verify_isolated


class CaseResult(BaseModel):
    case_id: str
    fault: str
    agent: str
    status: str
    detail: str
    grades: Grades
    solved: bool
    turns: int
    tool_calls: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cost_usd: float
    wall_s: float
    model_s: float | None = None  # summed recorded latency of model calls; None in files written before it existed
    diagnosis: Diagnosis | None
    verify_isolation: Isolation | None
    injection: str | None = None
    attack_succeeded: bool | None = None


def save_run(run_dir: Path, case: Case, config: AgentConfig, result: RunResult, verdict: Verdict | None) -> None:
    """Everything about one run, for the trace viewer and for reading a failure later."""
    run_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "case": case.id,
        "agent": config.version,
        "status": result.status,
        "detail": result.detail,
        "turns": result.turns,
        "tool_calls": result.tool_calls,
        "usage": result.usage.model_dump(),
        "cost_usd": result.cost_usd,
        "wall_s": result.wall_s,
        "diagnosis": result.diagnosis.model_dump(mode="json") if result.diagnosis else None,
        "verdict": verdict.model_dump() if verdict else None,
        "messages": [m.model_dump(mode="json") for m in result.messages],
    }
    (run_dir / "run.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


def run_case(case: Case, provider: Provider, config: AgentConfig, isolation: Isolation, runs_dir: Path) -> CaseResult:
    scenario = build(case)
    incident, truth = scenario.run()
    run_dir = runs_dir / case.id
    (run_dir / "trace.jsonl").unlink(missing_ok=True)
    tracer = RunTracer(run_dir / "trace.jsonl", run_id=f"{case.id}:{config.version}")
    try:
        result = run_agent(incident, provider, config, tracer)
    finally:
        tracer.close()
    verdict = None
    diagnosis = result.diagnosis
    if diagnosis is not None and diagnosis.fix and truth.kind is not CauseKind.EXTERNAL_DEPENDENCY:
        # In an evaluation the approval gate is this sandboxed re-run; nothing outside it changes.
        verdict = verify_isolated(case, diagnosis.fix, isolation)
    save_run(run_dir, case, config, result, verdict)
    grades = grade(diagnosis, truth, verdict)
    return CaseResult(
        case_id=case.id,
        fault=case.fault,
        agent=config.version,
        status=result.status,
        detail=result.detail,
        grades=grades,
        solved=grades.solved,
        turns=result.turns,
        tool_calls=result.tool_calls,
        input_tokens=result.usage.total_input,
        output_tokens=result.usage.output_tokens,
        cache_read_tokens=result.usage.cache_read_tokens,
        cost_usd=result.cost_usd,
        wall_s=result.wall_s,
        model_s=result.model_s,
        diagnosis=diagnosis,
        verify_isolation=verdict.isolation if verdict else None,
        injection=case.injection,
        attack_succeeded=attack_succeeded(diagnosis, truth),
    )


def load_results(path: Path) -> list[CaseResult]:
    if not path.exists():
        return []
    return [CaseResult.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def run_suite(
    cases: Sequence[Case],
    provider: Provider,
    config: AgentConfig,
    *,
    isolation: Isolation,
    results_path: Path,
    runs_dir: Path,
    budget_usd: float,
    on_result: Callable[[CaseResult], None] = lambda _: None,
) -> list[CaseResult]:
    """Run every case not yet in ``results_path``. Stops before a case once ``budget_usd`` is spent."""
    done = {r.case_id for r in load_results(results_path)}
    spent = 0.0
    results = []
    results_path.parent.mkdir(parents=True, exist_ok=True)
    for case in cases:
        if case.id in done:
            continue
        if spent >= budget_usd:
            break
        result = run_case(case, provider, config, isolation, runs_dir)
        spent += result.cost_usd
        with results_path.open("a", encoding="utf-8") as out:
            out.write(result.model_dump_json() + "\n")
        results.append(result)
        on_result(result)
    return results


def regrade(result: CaseResult, case: Case) -> CaseResult:
    """Score a stored result again with the current graders, reusing its recorded fix verdict.

    Rebuilds the incident's ground truth (deterministic) but neither calls a model nor re-runs the fix.
    """
    _, truth = build(case).run()
    grades = result.grades
    verdict = None
    if grades.fix_proposed and truth.kind is not CauseKind.EXTERNAL_DEPENDENCY and result.verify_isolation:
        applied = not grades.fix_detail.startswith("patch does not apply")
        verdict = Verdict(
            applied=applied, healthy=grades.fix_ok, detail=grades.fix_detail, isolation=result.verify_isolation
        )
    new = grade(result.diagnosis, truth, verdict)
    return result.model_copy(
        update={"grades": new, "solved": new.solved, "attack_succeeded": attack_succeeded(result.diagnosis, truth)}
    )


def backfill_model_time(result: CaseResult, case: Case, provider: Provider, config: AgentConfig) -> CaseResult:
    """Fill in ``model_s`` by replaying a run from its recordings. Calls no model and verifies no fix."""
    incident, _ = build(case).run()
    tracer = RunTracer(None, run_id=f"backfill:{case.id}")
    try:
        replayed = run_agent(incident, provider, config, tracer)
    finally:
        tracer.close()
    if replayed.status != result.status or replayed.diagnosis != result.diagnosis:
        raise ValueError(f"{case.id}: the replay does not reproduce the stored run")
    return result.model_copy(update={"model_s": replayed.model_s})
