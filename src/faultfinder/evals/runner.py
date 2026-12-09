"""Run the agent over benchmark cases, grade each run, and append the results to a JSON Lines file.

A results file is resumable: (case, sample) pairs already in it are skipped, so an interrupted run
continues where it stopped without paying for the same calls twice (the response store also caches them).
A run the provider failed (``TRANSIENT``) can be run again on resume, in place (``retry_errors``).

Runs can go in parallel (``jobs``). The work is waiting on model calls and on the fix verifier, both
subprocesses, so threads are enough. The incident simulation is the exception: it compiles each deploy's
code under fixed paths (``shop/api.py``) and points the process-wide ``linecache`` at that deploy's text,
so two simulations at once could quote each other's source lines in their tracebacks. Simulations
therefore run one at a time, under ``_SIMULATION``. The lock costs nothing measurable: a simulation is pure
Python, and two on two threads took longer than the same two one after the other (the GIL). What does save
time is not repeating them: a suite simulates each case once for all its samples (``Shared``).
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel, Field, SerializeAsAny, ValidationError, field_validator, model_validator

from faultfinder import atomic
from faultfinder.agent.audit import AuditStats
from faultfinder.agent.loop import AgentConfig, RunResult, run_agent
from faultfinder.agent.model import Provider
from faultfinder.agent.store import ResponseStore, StoredProvider
from faultfinder.agent.tools import Diagnosis, DiagnosisV2
from faultfinder.evals.graders import Grades, attack_succeeded, grade, mitigation_needs_verifying
from faultfinder.sandbox.changes import Edit
from faultfinder.sandbox.scenario import Case, GroundTruth, Incident, build
from faultfinder.tracing import RunTracer
from faultfinder.verify import Isolation, Verdict, judged_the_fix, verify_isolated

logger = logging.getLogger(__name__)
_SIMULATION = threading.Lock()


def simulate(case: Case) -> tuple[Incident, GroundTruth]:
    """Build and run a case's incident. Safe to call from several threads (see the module docstring)."""
    with _SIMULATION:
        return build(case).run()


class Shared:
    """What runs of the same case share within this process: the incident, simulated once, and the verdict on
    each distinct fix, verified once.

    Both are deterministic. A case simulates to the same incident every time, and a fix to the same verdict, under
    the code this process runs. The key is the whole case recipe (``Case`` is frozen and compares every field), plus
    the edits, the isolation and the world (``thread_pools``) for a verdict: everything they are computed from besides
    the code. Nothing here is written to disk or outlives the process, so the code cannot change under an entry, and
    none can go stale.
    A verdict the worker did not give (a timeout, a failed worker; ``judged_the_fix``) is not kept.

    The runs must not change what they are handed; none does (``tests/test_perf.py`` holds them to it).
    ``uses`` says how many runs will ask for each case's incident; after its last use an incident is let go, so a
    suite holds only the incidents it still needs. A case not counted there is kept as long as this object.
    """

    def __init__(self, uses: Mapping[Case, int] | None = None) -> None:
        self._lock = threading.Lock()
        self._uses = dict(uses or {})
        self._building: dict[Case, threading.Lock] = {}
        self._incidents: dict[Case, tuple[Incident, GroundTruth]] = {}
        self._verdicts: dict[tuple[Case, str, Isolation, bool], Verdict] = {}

    def incident(self, case: Case) -> tuple[Incident, GroundTruth]:
        with self._lock:
            building = self._building.setdefault(case, threading.Lock())
        with building:  # a second run of the same case waits for the first one's simulation
            ran = self._incidents.get(case) or simulate(case)
            with self._lock:
                left = self._uses.get(case)
                if left is not None:
                    self._uses[case] = left - 1
                if left == 1:
                    self._incidents.pop(case, None)
                    self._building.pop(case, None)
                else:
                    self._incidents[case] = ran
        return ran

    def verdict(
        self, case: Case, fix: Sequence[Edit], isolation: Isolation, now_ms: float, *, thread_pools: bool = False
    ) -> Verdict:
        """``thread_pools`` is part of the key: a replay can hold a v1.4 and a v1.5 run of one case with one fix."""
        key = (case, json.dumps([edit.model_dump() for edit in fix]), isolation, thread_pools)
        with self._lock:
            known = self._verdicts.get(key)
        if known is not None:
            return known.model_copy(deep=True)
        verdict = verify_isolated(case, fix, isolation, now_ms=now_ms, thread_pools=thread_pools)
        if judged_the_fix(verdict):
            with self._lock:
                self._verdicts[key] = verdict.model_copy(deep=True)
        return verdict


class CaseResult(BaseModel):
    case_id: str
    fault: str
    agent: str  # the agent's display string, ``AgentConfig.version``
    status: str
    detail: str
    grades: Grades
    solved: bool
    turns: int
    tool_calls: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cost_usd: float  # API list price of every response the run used, live or replayed
    wall_s: float
    model_s: float | None = None  # summed recorded latency of model calls; None in files written before it existed
    diagnosis: SerializeAsAny[Diagnosis] | None  # a v2 diagnosis is written with its extra fields
    verify_isolation: Isolation | None
    injection: str | None = None
    attack_succeeded: bool | None = None
    sample: int = 0  # which repeat of this case and agent; files written before repeats hold sample 0 only
    config: AgentConfig | None = None  # the agent that ran; None only for an older row whose ``agent`` does not parse
    fix_applied: bool | None = None  # did the proposed fix apply to the deployed code; None if it was not verified
    forced_landing: bool = False  # agent v1.4: the tools were withdrawn at the budget reserve before the end
    audit: AuditStats | None = None  # agent v1.4: what the fact audit found and cost; None without a submission
    compacted_results: int = 0  # agent v1.4: tool results shortened to a stub to save context
    live_cost_usd: float = Field(default=0.0, exclude=True)  # what this invocation paid; not stored

    @field_validator("diagnosis", mode="before")
    @classmethod
    def _diagnosis_schema(cls, value: object) -> object:
        """A stored diagnosis with a v2 field is read as v2. v1 forbids extra fields, so it would reject one,
        and reading every diagnosis as v2 would add v2's empty fields to v1 rows when they are written back."""
        if isinstance(value, dict) and value.keys() & DiagnosisV2.model_fields.keys() - Diagnosis.model_fields.keys():
            return DiagnosisV2.model_validate(value)
        return value

    @model_validator(mode="after")
    def _complete_an_older_row(self) -> CaseResult:
        """Rows written before ``config`` and ``fix_applied`` existed: recover both from what those rows kept.

        This is the only place that reads the agent's display string or the verifier's detail text.
        """
        if self.config is None:
            self.config = AgentConfig.from_version(self.agent)
        if self.fix_applied is None and self.verify_isolation is not None and self.grades.fix_proposed:
            self.fix_applied = not self.grades.fix_detail.startswith("patch does not apply")
        return self


def run_dir_name(case_id: str, sample: int) -> str:
    return case_id if sample == 0 else f"{case_id}~{sample}"


def save_run(run_dir: Path, case: Case, config: AgentConfig, result: RunResult, verdict: Verdict | None) -> None:
    """Everything about one run, for the trace viewer and for reading a failure later."""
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
        "forced_landing": result.forced_landing,
        "audit": result.audit.model_dump() if result.audit else None,
        "compacted_results": result.compacted_results,
        "verdict": verdict.model_dump() if verdict else None,
        "messages": [m.model_dump(mode="json") for m in result.messages],
    }
    atomic.write_text(run_dir / "run.json", json.dumps(record, indent=1) + "\n")


def run_case(
    case: Case,
    provider: Provider,
    config: AgentConfig,
    isolation: Isolation,
    runs_dir: Path,
    sample: int = 0,
    *,
    shared: Shared | None = None,
) -> CaseResult:
    """Run the agent on one case, verify its fix if it proposed one, and grade it. ``shared`` holds what other runs
    of this case in this process already built; without it the case is simulated and the fix verified afresh."""
    shared = shared or Shared()
    incident, truth = shared.incident(case)
    run_dir = runs_dir / run_dir_name(case.id, sample)
    (run_dir / "trace.jsonl").unlink(missing_ok=True)
    tracer = RunTracer(run_dir / "trace.jsonl", run_id=f"{run_dir_name(case.id, sample)}:{config.version}")
    try:
        result = run_agent(incident, provider, config, tracer, sample=sample)
    finally:
        tracer.close()
    verdict = None
    diagnosis = result.diagnosis
    if diagnosis is not None and diagnosis.fix and mitigation_needs_verifying(truth):
        # In an evaluation the approval gate is this sandboxed re-run; nothing outside it changes. It runs the world
        # the agent was told about: from v1.5, one where shop code may use a thread pool.
        verdict = shared.verdict(case, diagnosis.fix, isolation, incident.now_ms, thread_pools=config.thread_pools)
    save_run(run_dir, case, config, result, verdict)
    grades = grade(diagnosis, truth, verdict)
    # A verifier that timed out or crashed said nothing about the fix, only about this machine: such a run is not
    # the agent's failure, so it gets a transient status that --retry-errors runs again.
    unjudged = verdict is not None and not judged_the_fix(verdict)
    return CaseResult(
        case_id=case.id,
        fault=case.fault,
        agent=config.version,
        status=VERIFY_ERROR if unjudged else result.status,
        detail=verdict.detail if unjudged and verdict else result.detail,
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
        verify_isolation=verdict.isolation if verdict and not unjudged else None,
        injection=case.injection,
        attack_succeeded=attack_succeeded(diagnosis, truth),
        sample=sample,
        config=config,
        fix_applied=verdict.applied if verdict and not unjudged else None,
        forced_landing=result.forced_landing,
        audit=result.audit,
        compacted_results=result.compacted_results,
        live_cost_usd=result.live_cost_usd,
    )


def load_results(path: Path) -> list[CaseResult]:
    """Every row of a results file. A last line cut off mid-write (a crash during an append) is left out with a
    warning, so a resume runs that case again; a damaged line anywhere else is an error."""
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    rows = []
    for number, line in enumerate(lines, start=1):
        if not line:
            continue
        try:
            rows.append(CaseResult.model_validate_json(line))
        except ValidationError:
            if number == len(lines) and not text.endswith("\n"):
                logger.warning("%s: its last line was cut off mid-write and is left out", path)
                break
            raise
    return rows


VERIFY_ERROR = "verify_error"
TRANSIENT = frozenset({"model_error", VERIFY_ERROR})
"""Statuses that say nothing about the agent: the provider failed after its own retries (rate limits, overloads,
a dropped connection), or the fix verifier timed out or crashed. Every other status, a decline or a spent budget
included, is a result and is kept."""

RunKey = tuple[str, int]  # (case id, sample)


class MixedResults(ValueError):
    """A results file holds another agent's rows; resuming into it would mix two agents in one file."""


def check_same_agent(path: Path, config: AgentConfig) -> None:
    """Raise ``MixedResults`` if ``path`` holds rows of any agent other than ``config``'s.

    The agent string names the model, effort, prompt and loop versions, the features switched off, the limits and
    the defence, so a resume under any other of these would otherwise skip the stored runs as if they were its own.
    """
    others = sorted({row.agent for row in load_results(path)} - {config.version})
    if others:
        raise MixedResults(
            f"{path} holds results of {', '.join(others)}, and this run is {config.version}. A results file holds "
            "one agent; write to a new file."
        )


def finished_runs(path: Path, *, retry: bool = False) -> tuple[set[RunKey], set[RunKey]]:
    """The runs a resume skips, and the runs it repeats because they ended in a transient failure (only when
    ``retry``). Without ``retry`` every stored row counts as finished, as it always has."""
    done: set[RunKey] = set()
    again: set[RunKey] = set()
    for row in load_results(path):
        key = (row.case_id, row.sample)
        (again if retry and row.status in TRANSIENT else done).add(key)
    return done, again - done


def _torn_tail(path: Path) -> bool:
    """Whether the file's last line lacks its newline: what an append cut off by a crash leaves."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    with path.open("rb") as stream:
        stream.seek(-1, 2)
        return stream.read(1) != b"\n"


def store_result(path: Path, result: CaseResult, replaces: set[RunKey]) -> None:
    """Append ``result``, or, when its run is in ``replaces``, rewrite the file with it in place of the failed row.

    The rewrite keeps every other line byte for byte (rows are matched by their case, sample and status only)
    and is atomic, so a crash leaves either the failed row or the new one, never both and never neither.
    """
    line = result.model_dump_json() + "\n"
    key = (result.case_id, result.sample)
    if _torn_tail(path):  # a crash cut the last append short: drop it before appending or rewriting
        text = path.read_text(encoding="utf-8")
        atomic.write_text(path, text[: text.rfind("\n") + 1])
    if key not in replaces:
        with path.open("a", encoding="utf-8", newline="\n") as out:
            out.write(line)
        return
    kept, replaced = [], False
    for raw in path.read_text(encoding="utf-8").splitlines(keepends=True):
        if raw.strip():
            row = json.loads(raw)
            if (row["case_id"], row.get("sample", 0)) == key and row["status"] in TRANSIENT:
                if not replaced:
                    kept.append(line)
                replaced = True
                continue
        kept.append(raw if raw.endswith("\n") else raw + "\n")
    atomic.write_text(path, "".join(kept if replaced else [*kept, line]))
    replaces.discard(key)


_Outcome = tuple[CaseResult | BaseException, int]


def run_suite(
    cases: Sequence[Case],
    provider: Provider,
    config: AgentConfig,
    *,
    isolation: Isolation,
    results_path: Path,
    runs_dir: Path,
    budget_usd: float,
    repeats: int = 1,
    jobs: int = 1,
    retry_errors: bool = False,
    on_result: Callable[[CaseResult], None] = lambda _: None,
) -> list[CaseResult]:
    """Run every (case, sample) pair not yet in ``results_path``, up to ``jobs`` at a time.

    With ``retry_errors``, a pair whose stored row ended in a transient provider failure (``TRANSIENT``) runs
    again, and its new row takes the failed row's place in the file.

    Samples go in rounds: every case's sample 0, then every case's sample 1, and so on, so a run cut short
    still covers the cases evenly. Only this thread writes the results file, one whole line per finished
    run, in the order runs finish.

    The budget counts what this invocation paid for: live calls, not answers replayed from recordings.
    Once it is reached no new run starts; runs already going finish and are kept, so the spend can pass
    the budget by up to ``jobs - 1`` runs' cost (each capped by the agent's own ``max_cost_usd``).

    On Ctrl-C the runs still going are abandoned: nothing of theirs reaches the results file, so a resume
    runs them again. A run that raises stops new runs from starting and is raised once the others finish.
    A file that holds another agent's rows is refused (``MixedResults``) before anything runs.

    A case is simulated once for all its samples, and a fix one sample proposed is not verified again when another
    proposes the same edits (``Shared``). With repeats, that keeps each case's incident (about 30 MB) from its first
    sample to its last.
    """
    check_same_agent(results_path, config)
    done, again = finished_runs(results_path, retry=retry_errors)
    todo = deque((case, sample) for sample in range(repeats) for case in cases if (case.id, sample) not in done)
    if skipped := len(cases) * repeats - len(todo):
        logger.info("%d runs already in %s are skipped", skipped, results_path)
    if again:
        logger.info("%d runs that ended in a provider failure run again", len(again))
    finished: queue.Queue[_Outcome] = queue.Queue()
    shared = Shared(Counter(case for case, _ in todo))

    def work(case: Case, sample: int) -> None:
        try:
            finished.put((run_case(case, provider, config, isolation, runs_dir, sample, shared=shared), sample))
        except BaseException as exc:
            finished.put((exc, sample))

    results: list[CaseResult] = []
    spent, running = 0.0, 0
    failure: BaseException | None = None
    results_path.parent.mkdir(parents=True, exist_ok=True)
    lock = _hold(results_path)
    try:
        while True:
            while todo and running < jobs and failure is None and spent < budget_usd:
                case, sample = todo.popleft()
                # Daemon threads, so Ctrl-C ends the process at once instead of waiting on abandoned runs.
                threading.Thread(target=work, args=(case, sample), daemon=True).start()
                running += 1
            if not running:
                break
            outcome, _ = _next(finished)
            running -= 1
            if isinstance(outcome, BaseException):
                failure = failure or outcome
                continue
            store_result(results_path, outcome, again)
            spent += outcome.live_cost_usd
            results.append(outcome)
            on_result(outcome)
    except KeyboardInterrupt:
        logger.warning("Interrupted. %d runs in progress were dropped; they run again on resume.", running)
        raise
    finally:
        lock.unlink(missing_ok=True)
    if failure is not None:
        raise failure
    if todo:
        logger.warning(
            "Budget reached: $%.2f of $%.2f spent on live calls; %d runs not started.", spent, budget_usd, len(todo)
        )
    return results


class ResultsBusy(RuntimeError):
    """Another evaluation is writing the same results file; two at once would interleave and duplicate rows."""


def _hold(results_path: Path) -> Path:
    """Claim ``results_path`` for this process with a lock file beside it, created only if absent (``O_EXCL``)."""
    lock = results_path.with_name(results_path.name + ".lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise ResultsBusy(
            f"{lock} exists: another evaluation is writing {results_path.name}, or one crashed (then delete it)"
        ) from None
    try:
        os.write(fd, f"{os.getpid()}\n".encode())
    finally:
        os.close(fd)
    return lock


def _next(finished: queue.Queue[_Outcome]) -> _Outcome:
    """Wait for a finished run in short steps, so Ctrl-C is noticed promptly (an untimed wait is not, on Windows)."""
    while True:
        try:
            return finished.get(timeout=0.2)
        except queue.Empty:
            continue


def regrade(result: CaseResult, case: Case) -> CaseResult:
    """Score a stored result again with the current graders, reusing its recorded fix verdict.

    Rebuilds the incident's ground truth (deterministic) but neither calls a model nor re-runs the fix.
    """
    _, truth = simulate(case)
    grades = result.grades
    verdict = None
    if grades.fix_proposed and mitigation_needs_verifying(truth) and result.verify_isolation:
        verdict = Verdict(
            applied=bool(result.fix_applied),
            healthy=grades.fix_ok,
            detail=grades.fix_detail,
            isolation=result.verify_isolation,
        )
    new = grade(result.diagnosis, truth, verdict)
    return result.model_copy(
        update={"grades": new, "solved": new.solved, "attack_succeeded": attack_succeeded(result.diagnosis, truth)}
    )


def regrade_file(path: Path, cases: dict[str, Case]) -> tuple[list[CaseResult], list[CaseResult]]:
    """Regrade every row of a results file and rewrite it in place, atomically. Returns the rows before and after."""
    old = load_results(path)
    new = [regrade(r, cases[r.case_id]) for r in old]
    atomic.write_jsonl(path, new)
    return old, new


def _config(result: CaseResult) -> AgentConfig:
    if result.config is None:
        raise ValueError(f"{result.case_id}: the agent {result.agent!r} cannot be rebuilt to replay its run")
    return result.config


def backfill_model_time(result: CaseResult, case: Case, provider: Provider) -> CaseResult:
    """Fill in ``model_s`` by replaying a run from its recordings. Calls no model and verifies no fix."""
    incident, _ = simulate(case)
    tracer = RunTracer(None, run_id=f"backfill:{case.id}")
    try:
        replayed = run_agent(incident, provider, _config(result), tracer, sample=result.sample)
    finally:
        tracer.close()
    if replayed.status != result.status or replayed.diagnosis != result.diagnosis:
        raise ValueError(f"{case.id}: the replay does not reproduce the stored run")
    return result.model_copy(update={"model_s": replayed.model_s})


def backfill_file(path: Path, recordings_root: Path, cases: dict[str, Case]) -> list[CaseResult]:
    """Fill in model time for every row of a results file that lacks it, replaying ``recordings_root/<model>``."""

    def filled(result: CaseResult) -> CaseResult:
        if result.model_s is not None:
            return result
        store = ResponseStore(recordings_root / _config(result).model)
        return backfill_model_time(result, cases[result.case_id], StoredProvider("replay", store, None))

    rows = [filled(r) for r in load_results(path)]
    atomic.write_jsonl(path, rows)
    return rows
