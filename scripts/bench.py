"""Time the slow paths and count the work behind each, so a regression shows up as a number.

    uv run python scripts/bench.py                  # every path, three runs each
    uv run python scripts/bench.py simulate replay  # some of them (a prefix picks several)
    uv run python scripts/bench.py --runs 5

Wall time depends on what else the machine is doing, so each path runs several times and the median and the
spread are printed. Beside it goes a count that does not: simulations and fix verifiers started, modules imported,
or Python function calls made (counted in one extra, profiled run, so the profiler never slows a timed one).
"""

from __future__ import annotations

import argparse
import contextlib
import cProfile
import io
import pstats
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import faultfinder.sandbox.scenario as scenario_module
from faultfinder import cli
from faultfinder.agent.tools import Toolset
from faultfinder.evals import dataset, replay_check, runner, stats
from faultfinder.sandbox.scenario import build

CORE_CASE = "bundle_discount_keyerror-1"
MINEFIELD_CASE = "saved_badge_counts_grow-L3-1"
REPLAY_CASE = "bundle_discount_keyerror-1"  # nine committed rows: three models in three results directories

Run = Callable[[], str]  # one timed run; returns what it did, counted
Bench = tuple[Run, Run | None]  # the timed run, and an optional extra run that counts the work instead


def _calls(fn: Callable[[], object]) -> str:
    """Python function calls ``fn`` makes: the profiler's count, the same on any machine."""
    profile = cProfile.Profile()
    profile.runcall(fn)
    return f"{pstats.Stats(profile).total_calls:,} function calls"  # type: ignore[attr-defined]


@contextlib.contextmanager
def _counting(counts: dict[str, int]) -> Iterator[None]:
    """Count the simulations this process runs (``Scenario.run`` calls the world's ``simulate`` by this name) and
    the fix verifiers it starts (``verify`` starts each with ``subprocess.run``), by wrapping both."""
    simulate, run = getattr(scenario_module, "simulate"), subprocess.run  # noqa: B009

    def counted_simulate(*args: Any) -> Any:
        counts["simulations"] += 1
        return simulate(*args)

    def counted_run(command: list[str], *args: Any, **kwargs: Any) -> Any:
        counts["verifiers"] += "faultfinder.verify" in command
        return run(command, *args, **kwargs)

    setattr(scenario_module, "simulate", counted_simulate)  # noqa: B010
    setattr(subprocess, "run", counted_run)  # noqa: B010
    try:
        yield
    finally:
        setattr(scenario_module, "simulate", simulate)  # noqa: B010
        setattr(subprocess, "run", run)  # noqa: B010


def _simulate(case_id: str) -> Bench:
    case = dataset.by_id()[case_id]
    return (lambda: str(len(build(case).run()[0].logs)) + " log lines"), lambda: _calls(lambda: build(case).run())


def _replay() -> Bench:
    rows = replay_check.choose(list(replay_check.PUBLISHED), None)
    chosen = [(label, row) for label, row in rows if row.case_id == REPLAY_CASE]

    def run() -> str:
        counts = {"simulations": 0, "verifiers": 0}
        with _counting(counts):
            checks = replay_check.replay(chosen)
        return (
            f"{sum(c.reproduced for c in checks)} of {len(chosen)} rows reproduced; {counts['simulations']} "
            f"simulations here, {counts['verifiers']} fix verifiers"
        )

    return run, None


def _startup(command: str) -> Bench:
    exe = Path(sys.executable).with_name("faultfinder")

    def run() -> str:
        subprocess.run([str(exe), command], capture_output=True, check=True)
        return ""

    def imports() -> str:
        done = subprocess.run(
            [sys.executable, "-X", "importtime", "-c", "import faultfinder.cli"],
            capture_output=True,
            text=True,
            check=True,
        )
        return f"{len(done.stderr.splitlines()) - 1} modules imported by faultfinder.cli"

    return run, imports


def _report_all() -> Bench:
    def run() -> str:
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            cli.main(["report-all", "--out", str(Path(tmp) / "REPORT.md")])
        return ""

    diffs = [float(i % 7) - 3 for i in range(40)]
    return run, lambda: "one paired bootstrap of 40 cases: " + _calls(lambda: stats.paired_bootstrap(diffs))


def _tools() -> Bench:
    incident, _ = runner.simulate(dataset.by_id()[MINEFIELD_CASE])
    calls: list[tuple[str, dict[str, object]]] = [
        ("search_logs", {"query": "error"}),
        ("search_logs", {"level": "ERROR", "limit": 50}),
        ("count_logs", {"group_by": "status"}),
        ("count_logs", {"query": "timeout", "group_by": "event"}),
        ("search_code", {"pattern": "SELECT"}),
        ("query_metric", {"name": "http_latency_p95"}),
    ]

    def run() -> str:
        tools = Toolset(incident)
        chars = sum(len(tools.call(name, dict(args))) for name, args in calls)
        return f"{len(calls)} tool calls over {len(incident.logs):,} log lines, {chars:,} characters out"

    return run, None


PATHS: dict[str, Callable[[], Bench]] = {
    "simulate-core": lambda: _simulate(CORE_CASE),
    "simulate-minefield": lambda: _simulate(MINEFIELD_CASE),
    "replay": _replay,
    "startup-help": lambda: _startup("--help"),
    "startup-cases": lambda: _startup("cases"),
    "report-all": _report_all,
    "tools": _tools,
}


def main() -> int:
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("paths", nargs="*", help=f"any of {', '.join(PATHS)} (default: all)")
    p.add_argument("--runs", type=int, default=3)
    args = p.parse_args()
    chosen = [name for name in PATHS if not args.paths or any(name.startswith(a) for a in args.paths)]
    print(f"{'path':20s} {'median':>9s} {'spread':>15s}  work", flush=True)
    for name in chosen:
        run, count = PATHS[name]()
        times, work = [], ""
        for _ in range(args.runs):
            started = time.perf_counter()
            work = run()
            times.append(time.perf_counter() - started)
        if count is not None:
            work = count()
        spread = f"{min(times):.2f}-{max(times):.2f} s"
        print(f"{name:20s} {statistics.median(times):8.2f}s {spread:>15s}  {work}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
