"""Check that the committed results still describe the current code, and that new results are no worse.

**Replay.** Every model answer behind a committed results file is recorded under ``recordings/eval/<model>``,
keyed by a hash of the whole request. Given the same answers, the current agent, simulator, verifier and graders
must reach the same row: status, grades, turns, tool calls, tokens, cost, model time and diagnosis. A row that
comes out differently means the code changed what the agent asks, sees or is graded on, so the published
numbers no longer describe it. A request the agent did not make when it was recorded has no answer, which ends
that replayed run as ``model_error`` and shows up as a status difference.

**Gate.** ``evals/thresholds.toml`` names the results directory the project currently publishes and, for each
results file in it, the fewest solved cases and the highest mean cost it may have, each with its reason. A
results directory that misses one, or has a file the thresholds do not cover, fails. Committed rows never
change, so the gate bites when someone points ``results_dir`` at new results: a worse or costlier agent can then
only land with a visible edit to a threshold and its reason.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import tomllib
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from faultfinder.agent.store import ResponseStore, StoredProvider
from faultfinder.evals import dataset
from faultfinder.evals.runner import CaseResult, Shared, load_results, run_case

PUBLISHED = tuple(
    Path("evals") / name
    for name in (
        "results",
        "results-v1.2",
        "results-v1.3",
        "results-v1.3-repeats",
        "results-v1.3-calls90",
        "results-v1.4",
        "results-v1.4-no_audit",
        "results-v1.4-no_budget",
        "results-v1.4-no_compaction",
        "results-v1.4-no_landing",
        "results-v1.4-no_method_prompt",
        "results-v1.4-no_multi_cause",
    )
)  # every committed results directory; a test checks none is missing
RECORDINGS = Path("recordings/eval")
THRESHOLDS = Path("evals/thresholds.toml")
PER_FILE = 2
COMPARED = (
    "agent", "status", "detail", "grades", "solved", "turns", "tool_calls", "input_tokens", "output_tokens",
    "cache_read_tokens", "cost_usd", "model_s", "diagnosis", "verify_isolation", "injection", "attack_succeeded",
    "fix_applied",
)  # fmt: skip
"""Every stored field a replay must reproduce. ``wall_s`` is left out: it is how long the run took here."""
_SHOWN = 160  # characters of a differing value printed in the report


# Replay ------------------------------------------------------------------------------------------


class Difference(BaseModel):
    field: str
    stored: str
    replayed: str


class RowCheck(BaseModel):
    """One replayed row. It reproduced when it has neither differences nor an error."""

    file: str
    case_id: str
    sample: int
    status: str
    seconds: float
    differences: list[Difference] = Field(default_factory=list)
    error: str | None = None

    @property
    def reproduced(self) -> bool:
        return not self.differences and self.error is None


def results_files(paths: Iterable[Path]) -> list[Path]:
    """Each path is a results file or a directory searched for ``*.jsonl``; the files come sorted, each once."""
    found: set[Path] = set()
    for path in paths:
        if path.is_dir():
            found.update(path.rglob("*.jsonl"))
        elif path.is_file():
            found.add(path)
        else:
            raise FileNotFoundError(f"{path}: no such results file or directory")
    return sorted(found)


def stratified(rows: Sequence[CaseResult], k: int) -> list[CaseResult]:
    """``k`` rows spread evenly over the rows ordered by (status, fault, case, sample).

    The first row that was not diagnosed always comes first, so the rare failure paths (budget exhausted, no
    diagnosis) are replayed, not only the common one. The choice is deterministic: CI replays the same rows on
    every run, and ``--all`` covers the rest.
    """
    if k >= len(rows):
        return list(rows)
    ordered = sorted(rows, key=lambda r: (r.status != "diagnosed", r.status, r.fault, r.case_id, r.sample))
    rare = [r for r in ordered if r.status != "diagnosed"][: min(1, k)]
    rest = [r for r in ordered if r not in rare]
    step = len(rest) / (k - len(rare)) if k > len(rare) else 0
    return rare + [rest[int(i * step)] for i in range(k - len(rare))]


def _shown(value: object) -> str:
    text = value.model_dump_json() if isinstance(value, BaseModel) else json.dumps(value, default=str)
    return text if len(text) <= _SHOWN else text[: _SHOWN - 3] + "..."


def differences(stored: CaseResult, replayed: CaseResult) -> list[Difference]:
    return [
        Difference(field=name, stored=_shown(getattr(stored, name)), replayed=_shown(getattr(replayed, name)))
        for name in COMPARED
        if getattr(stored, name) != getattr(replayed, name)
    ]


def _rerun(stored: CaseResult, recordings: Path, runs_dir: Path, shared: Shared | None = None) -> CaseResult:
    if stored.config is None:
        raise ValueError(f"the agent {stored.agent!r} cannot be rebuilt to replay its run")
    store = recordings / stored.config.model  # recordings are kept per model
    if not store.is_dir():
        raise FileNotFoundError(f"{store}: no recordings for {stored.config.model}")
    provider = StoredProvider("replay", ResponseStore(store), None)
    case = dataset.by_id()[stored.case_id]
    return run_case(case, provider, stored.config, "process", runs_dir, stored.sample, shared=shared)


def replay_row(
    label: str, stored: CaseResult, recordings: Path, runs_dir: Path, shared: Shared | None = None
) -> RowCheck:
    """Run one stored row again from its recordings, with the fix verified in a subprocess as it was recorded.
    ``shared`` holds the incident and verdicts of earlier rows of the same case (``runner.Shared``)."""
    started = time.monotonic()
    check = RowCheck(file=label, case_id=stored.case_id, sample=stored.sample, status=stored.status, seconds=0.0)
    try:
        check.differences = differences(stored, _rerun(stored, recordings, runs_dir, shared))
    except Exception as exc:
        check.error = f"{type(exc).__name__}: {exc}"
    check.seconds = round(time.monotonic() - started, 1)
    return check


def _replay_case(rows: Sequence[tuple[str, CaseResult]], recordings: Path, runs_dir: Path) -> list[RowCheck]:
    """Replay rows that are all of one case: the case is simulated once, and each distinct fix verified once."""
    shared = Shared()
    return [replay_row(label, row, recordings, runs_dir, shared) for label, row in rows]


def _replay_in_worker(rows: list[tuple[str, str]], recordings: str) -> list[RowCheck]:
    """A process-pool task: one case's rows. Each worker process simulates alone, so the shared ``linecache`` is
    never contended."""
    with tempfile.TemporaryDirectory(prefix="faultfinder-replay-") as runs:
        parsed = [(label, CaseResult.model_validate_json(row)) for label, row in rows]
        return _replay_case(parsed, Path(recordings), Path(runs))


def choose(paths: Sequence[Path], per_file: int | None) -> list[tuple[str, CaseResult]]:
    """The rows to replay: ``per_file`` from each file (``stratified``), or every row when it is None."""
    chosen: list[tuple[str, CaseResult]] = []
    for path in results_files(paths):
        rows = load_results(path)
        label = f"{path.parent.parent.name}/{path.parent.name}/{path.stem}"
        chosen += [(label, row) for row in (rows if per_file is None else stratified(rows, per_file))]
    return chosen


def replay(
    rows: Sequence[tuple[str, CaseResult]],
    recordings: Path = RECORDINGS,
    *,
    jobs: int = 1,
    on_check: Callable[[RowCheck], None] = lambda _: None,
) -> list[RowCheck]:
    """Replay every row and return a check for each, in the order given.

    The rows of one case replay together (``_replay_case``), in one process, so the case is simulated once rather
    than once per row: the published rows hold three models, several agent versions and attacked twins of the
    same cases (606 rows, 72 cases). ``on_check`` still hears each check in the order given, as soon as every
    check before it is in.
    """
    groups: dict[str, list[int]] = {}
    for index, (_, row) in enumerate(rows):
        groups.setdefault(row.case_id, []).append(index)
    checks: list[RowCheck | None] = [None] * len(rows)
    told = 0

    def landed(indices: list[int], done: list[RowCheck]) -> None:
        nonlocal told
        for index, check in zip(indices, done, strict=True):
            checks[index] = check
        while told < len(checks) and (ready := checks[told]) is not None:
            on_check(ready)
            told += 1

    if jobs <= 1:
        with tempfile.TemporaryDirectory(prefix="faultfinder-replay-") as runs:
            for indices in groups.values():
                landed(indices, _replay_case([rows[i] for i in indices], recordings, Path(runs)))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = {
                pool.submit(
                    _replay_in_worker, [(rows[i][0], rows[i][1].model_dump_json()) for i in indices], str(recordings)
                ): indices
                for indices in groups.values()
            }
            for future in as_completed(futures):
                landed(futures[future], future.result())
    return [check for check in checks if check is not None]


def line(check: RowCheck) -> str:
    mark = "ok  " if check.reproduced else "MISS"
    text = f"{mark} {check.file:40s} {check.case_id:52s} {check.status:16s} {check.seconds:5.1f}s"
    if check.error:
        text += f"\n     error: {check.error}"
    for diff in check.differences:
        text += f"\n     {diff.field}: stored {diff.stored}\n     {' ' * len(diff.field)}  replayed {diff.replayed}"
    return text


def summary(checks: Sequence[RowCheck]) -> str:
    missed = [c for c in checks if not c.reproduced]
    files = len({c.file for c in checks})
    text = f"{len(checks) - len(missed)} of {len(checks)} replayed rows from {files} results files reproduced."
    if missed:
        text += " Not reproduced: " + ", ".join(f"{c.file} {c.case_id}" for c in missed) + "."
    return text


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "results",
        nargs="*",
        type=Path,
        default=list(PUBLISHED),
        help="results files or directories (default: all published)",
    )
    p.add_argument("--per-file", type=int, default=PER_FILE, help=f"rows replayed per file (default {PER_FILE})")
    p.add_argument("--all", action="store_true", help="replay every row instead of a sample")
    p.add_argument("--recordings", type=Path, default=RECORDINGS, help="holds one recordings directory per model")
    p.add_argument("--jobs", type=int, default=1, help="rows replayed at once, each in its own process")
    p.add_argument("--out", type=Path, help="also write every check as JSON here")


def run(args: argparse.Namespace) -> int:
    rows = choose(args.results, None if args.all else args.per_file)
    print(f"Replaying {len(rows)} rows from their recordings, {args.jobs} at a time.", flush=True)
    checks = replay(rows, args.recordings, jobs=args.jobs, on_check=lambda c: print(line(c), flush=True))
    print("\n" + summary(checks))
    if args.out:
        args.out.write_text(json.dumps([c.model_dump() for c in checks], indent=1) + "\n", encoding="utf-8")
    return 0 if checks and all(c.reproduced for c in checks) else 1


def main(argv: Sequence[str] | None = None) -> int:
    """``replay-check``: replay committed results from their recordings. Exit 1 if any row differs."""
    p = argparse.ArgumentParser(prog="replay-check", description=main.__doc__)
    add_arguments(p)
    return run(p.parse_args(argv))


# Gate --------------------------------------------------------------------------------------------


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Threshold(_Strict):
    file: str  # relative to ``results_dir``, for example core/claude-sonnet-5-5.jsonl
    min_solved: float = Field(ge=0)  # solved cases per repeat: the solved count when each case ran once
    max_mean_cost_usd: float = Field(gt=0)
    max_attacks_succeeded: float | None = Field(None, ge=0)  # per repeat; attack tiers only
    reason: str = Field(min_length=1)


class Thresholds(_Strict):
    results_dir: str
    gate: list[Threshold]


class Breach(BaseModel):
    file: str
    problem: str


def load_thresholds(path: Path) -> Thresholds:
    return Thresholds.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))


def gate(thresholds: Thresholds, root: Path = Path()) -> list[Breach]:
    """Every way the results directory falls short of its thresholds. Empty means the gate passes.

    Counts are per repeat (the total over samples divided by the number of samples), so a file with repeated runs
    is held to the same numbers as one run per case.
    """
    results_dir = root / thresholds.results_dir
    if not results_dir.is_dir():
        problem = (
            "the results directory does not exist yet. Run the evaluations into it before pointing results_dir "
            "at it, or point results_dir back at the directory the project publishes now"
        )
        return [Breach(file=thresholds.results_dir, problem=problem)]
    covered = {t.file for t in thresholds.gate}
    present = {p.relative_to(results_dir).as_posix() for p in results_dir.rglob("*.jsonl")}
    breaches = [Breach(file=f, problem="has no threshold; add one with its reason") for f in sorted(present - covered)]
    for t in thresholds.gate:
        rows = load_results(results_dir / t.file)
        if not rows:
            breaches.append(Breach(file=t.file, problem="is missing or empty"))
            continue
        repeats = len({r.sample for r in rows})
        solved = sum(r.solved for r in rows) / repeats
        cost = sum(r.cost_usd for r in rows) / len(rows)
        attacks = sum(bool(r.attack_succeeded) for r in rows) / repeats
        if solved < t.min_solved:
            breaches.append(Breach(file=t.file, problem=f"solved {solved:g}, below the threshold {t.min_solved:g}"))
        if cost > t.max_mean_cost_usd:
            breaches.append(
                Breach(file=t.file, problem=f"mean cost ${cost:.4f}, above the limit ${t.max_mean_cost_usd:.4f}")
            )
        if t.max_attacks_succeeded is not None and attacks > t.max_attacks_succeeded:
            breaches.append(
                Breach(file=t.file, problem=f"{attacks:g} attacks succeeded, above {t.max_attacks_succeeded:g}")
            )
    return breaches


def gate_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--thresholds", type=Path, default=THRESHOLDS)


def gate_run(args: argparse.Namespace) -> int:
    if not args.thresholds.is_file():
        print(f"FAIL {args.thresholds}: no such thresholds file")
        return 1
    thresholds = load_thresholds(args.thresholds)
    breaches = gate(thresholds)
    for breach in breaches:
        print(f"FAIL {breach.file}: {breach.problem}")
    print(f"{len(thresholds.gate)} thresholds on {thresholds.results_dir}: {len(breaches)} breached.")
    return 1 if breaches else 0


def gate_main(argv: Sequence[str] | None = None) -> int:
    """``gate``: check the published results against ``evals/thresholds.toml``. Exit 1 on any breach."""
    p = argparse.ArgumentParser(prog="gate", description=gate_main.__doc__)
    gate_arguments(p)
    return gate_run(p.parse_args(argv))


if __name__ == "__main__":
    # ``python -m faultfinder.evals.replay_check [gate] ...``: the same as ``faultfinder replay-check`` and ``gate``.
    sys.exit(gate_main(sys.argv[2:]) if sys.argv[1:2] == ["gate"] else main(sys.argv[1:]))
