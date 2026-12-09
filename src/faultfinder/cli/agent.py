"""Subcommands that run the agent: on one case (``run``, ``demo``), over many (``eval``), and that show runs."""

from __future__ import annotations

import argparse
import sys
import textwrap
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from faultfinder.agent.loop import AgentConfig, RunResult, run_agent
from faultfinder.agent.store import Mode
from faultfinder.cli.common import (
    MODES,
    Command,
    add_agent_options,
    add_cases_argument,
    add_run_options,
    add_version_options,
    agent_config,
    choose_cases,
    provider,
)
from faultfinder.evals import dataset, report
from faultfinder.evals.runner import (
    TRANSIENT,
    CaseResult,
    MixedResults,
    check_same_agent,
    finished_runs,
    load_results,
    run_suite,
    save_run,
    simulate,
)
from faultfinder.sandbox.changes import EditError, apply_edits, unified_diff
from faultfinder.tracing import RunTracer
from faultfinder.verify import IsolationUnavailable, verify_isolated
from faultfinder.viewer import view

# Shipped inside the package, so the demo never reads recordings from whatever directory it runs in.
DEMO_MODEL = "claude-sonnet-5-5"
DEMO_RECORDINGS = Path(__file__).parents[1] / "demo_recordings"
EVAL_RECORDINGS = Path("recordings/eval")  # one directory per model, as committed


def _print_event(kind: str, data: dict[str, object]) -> None:
    if kind == "model":
        text = str(data["text"]).strip()
        if text:
            print(textwrap.indent(textwrap.fill(text, 100), "  > "))
    elif kind == "tool":
        raw = data["input"]
        shown = raw.items() if isinstance(raw, dict) and data["name"] != "submit_diagnosis" else []
        args = ", ".join(f"{k}={v!r}" for k, v in shown) or ("..." if raw else "")
        mark = f"  [error: {data['error']}]" if data["error"] else ""
        print(f"  - {data['name']}({args[:140]}){mark}")


def _show_diagnosis(result: RunResult) -> None:
    print(
        f"\nStatus: {result.status} ({result.detail}). {result.turns} turns, {result.tool_calls} tool calls, "
        f"{result.model_s:.0f} s of model time, ${result.cost_usd:.4f} at API list price."
    )
    if result.forced_landing:
        print("The budget ran low, so the tools were withdrawn and an answer was asked for.")
    if (audit := result.audit) is not None:
        print(
            f"Fact audit {audit.outcome}: {audit.facts_claimed} facts traced, {audit.facts_failed} problems found, "
            f"{audit.facts_failed_final} left; {audit.turns} extra turns."
        )
    d = result.diagnosis
    if d is None:
        return
    where = f"{d.cause_kind}, deploy {d.culprit_deploy}, {d.culprit_location}"
    print(f"\nRoot cause ({where}), confidence {d.confidence:.0%}:")
    print(textwrap.indent(textwrap.fill(d.summary, 100), "  "))
    print("Evidence:")
    for item in d.evidence:
        print(f"  - {item.kind} {item.ref}: {item.why}")


def _approve(prompt: str, assume_yes: bool) -> bool:
    if assume_yes:
        print(f"{prompt} [y/N] y (--yes)")
        return True
    if not sys.stdin.isatty():
        print(f"{prompt} not approved: no terminal to ask in (pass --yes to approve).")
        return False
    try:
        answer = input(f"{prompt} [y/N] ")
    except EOFError:  # Windows reports NUL as a terminal; reading it ends at once
        print("\nnot approved: nothing to read an answer from (pass --yes to approve).")
        return False
    return answer.strip().lower() in ("y", "yes")


def run_one(args: argparse.Namespace, case_id: str, mode: Mode, recordings: Path | None) -> int:
    case = dataset.by_id().get(case_id)
    if case is None:
        sys.exit(f"Unknown case {case_id!r}; see `faultfinder cases`.")
    config = agent_config(args)
    print(f"Building incident {case.id} ...")
    incident, _ = simulate(case)
    print(f"ALERT {incident.alert.name}: {incident.alert.summary}\nAgent {config.version}, mode {mode}.\n")
    run_dir = Path(args.runs) / f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{case.id}"
    tracer = RunTracer(run_dir / "trace.jsonl", run_id=run_dir.name)
    try:
        result = run_agent(incident, provider(mode, recordings, args.provider), config, tracer, _print_event)
    finally:
        tracer.close()
    _show_diagnosis(result)
    verdict = None
    if result.diagnosis and result.diagnosis.fix:
        try:
            patched = apply_edits(incident.files, result.diagnosis.fix)
        except EditError as exc:
            print(f"\nThe proposed fix does not apply: {exc}")
        else:
            print("\nProposed fix (nothing has been applied):\n")
            print(unified_diff(incident.files, patched))
            if _approve("Deploy this fix into the sandbox and re-run the traffic?", args.yes):
                print(f"Verifying in an isolated {args.isolation} sandbox ...")
                try:
                    verdict = verify_isolated(
                        case,
                        result.diagnosis.fix,
                        args.isolation,
                        now_ms=incident.now_ms,
                        thread_pools=config.thread_pools,
                    )
                except IsolationUnavailable as exc:
                    sys.exit(str(exc))
                state = "RESOLVED" if verdict.healthy else "NOT RESOLVED"
                print(f"{state}: {verdict.detail}")
    elif result.diagnosis:
        print(f"\nNo code change proposed: {result.diagnosis.fix_rationale}")
    save_run(run_dir, case, config, result, verdict)
    print(f"\nRun saved to {run_dir}. See it with: faultfinder trace {run_dir}")
    return 0 if result.status == "diagnosed" else 1


def _run_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("case")
    p.add_argument("--mode", choices=MODES, default="live")
    p.add_argument("--recordings", default=None)
    p.add_argument("--yes", action="store_true", help="approve the proposed fix without asking")
    add_agent_options(p)
    add_version_options(p)


def _run(args: argparse.Namespace) -> int:
    return run_one(args, args.case, args.mode, Path(args.recordings) if args.recordings else None)


def _demo_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--yes", action="store_true")
    add_agent_options(p)


def _demo(args: argparse.Namespace) -> int:
    args.model = DEMO_MODEL
    return run_one(args, dataset.DEMO_CASE, "replay", DEMO_RECORDINGS)


def _eval_arguments(p: argparse.ArgumentParser) -> None:
    add_cases_argument(p)
    p.add_argument("--defence", choices=["none", "prompt", "spotlight"], default="prompt")
    add_run_options(p, None)
    p.add_argument("--repeats", type=int, default=1, help="run each case this many times (samples 0 to K-1)")
    p.add_argument("--jobs", type=int, default=1, help="run this many cases at once")
    add_agent_options(p)
    add_version_options(p)


def _eval(args: argparse.Namespace) -> int:
    chosen = choose_cases(args.cases)
    if not chosen:
        sys.exit("No cases matched.")
    if args.repeats < 1 or args.jobs < 1:
        sys.exit("--repeats and --jobs must be at least 1.")
    config = agent_config(args)
    results_path = Path(args.results)
    try:
        check_same_agent(results_path, config)
    except MixedResults as exc:
        sys.exit(str(exc))
    samples = f" x {args.repeats} samples" if args.repeats > 1 else ""
    print(
        f"Evaluating {config.version} on {len(chosen)} cases{samples}, budget ${args.budget:.2f}, "
        f"limits {limits_text(config)}, results in {results_path}",
        flush=True,
    )
    done, _ = finished_runs(results_path, retry=args.retry_errors)
    planned = {(c.id, s) for c in chosen for s in range(args.repeats)}
    tally = Tally(len(planned - done))
    if planned & done:
        print(f"{len(planned & done)} runs are already in {results_path} and are skipped.", flush=True)
    try:
        run_suite(
            chosen,
            provider(args.mode, eval_recordings(args.recordings, config), args.provider),
            config,
            isolation=args.isolation,
            results_path=results_path,
            runs_dir=runs_dir_for(Path(args.runs), results_path),
            budget_usd=args.budget,
            repeats=args.repeats,
            jobs=args.jobs,
            retry_errors=args.retry_errors,
            on_result=tally.add,
        )
    except IsolationUnavailable as exc:
        sys.exit(str(exc))
    print("\n".join(report.summary(load_results(results_path))))
    print(tally.summary(results_path), flush=True)
    return 0


def eval_recordings(given: str | None, config: AgentConfig) -> Path:
    """Where an evaluation reads and writes responses: ``--recordings`` if given, else ``recordings/eval/<model>``.

    The committed responses are kept per model, and replay-check and backfill read them there. An evaluation that
    wrote to the shared root instead would neither reuse them nor leave its own where replay-check looks.
    """
    return Path(given) if given else EVAL_RECORDINGS / config.model


def runs_dir_for(runs: Path, results_path: Path) -> Path:
    """One trace directory per results file: ``runs/<version dir>/<tier>/<model>``.

    Named by the results file's stem alone, the traces of two versions or tiers of one model overwrote each other.
    """
    return runs.joinpath(*results_path.with_suffix("").parts[-3:])


def limits_text(config: AgentConfig) -> str:
    limits = config.limits
    return (
        f"{limits.max_tool_calls} tool calls, {limits.max_turns} turns, ${limits.max_cost_usd:g}, "
        f"{limits.max_wall_s:g} s per run"
    )


class Tally:
    """One progress line per finished run, for a log someone watches, and the invocation's totals at the end."""

    def __init__(self, planned: int) -> None:
        self.planned = planned
        self.done = self.solved = 0
        self.cost = self.live = 0.0
        self.statuses: Counter[str] = Counter()

    def add(self, r: CaseResult) -> None:
        self.done += 1
        self.solved += r.solved
        self.cost += r.cost_usd
        self.live += r.live_cost_usd
        self.statuses[r.status] += 1
        mark = "SOLVED" if r.solved else "failed"
        extra = " landed" * r.forced_landing + (f" audit {r.audit.outcome}" if r.audit else "")
        print(
            f"  [{self.done}/{self.planned}] {r.case_id} sample {r.sample}: {mark} {r.status}, turns {r.turns}, "
            f"${r.cost_usd:.4f}; so far {self.solved} solved, ${self.cost:.2f} list price "
            f"(${self.live:.2f} live){extra}",
            flush=True,
        )

    def summary(self, results_path: Path) -> str:
        statuses = ", ".join(f"{n} {s}" for s, n in sorted(self.statuses.items())) or "none"
        failed = sum(self.statuses[s] for s in TRANSIENT)
        text = (
            f"This invocation: {self.done} of {self.planned} runs to do finished ({statuses}); {self.solved} solved; "
            f"${self.cost:.2f} at list price, ${self.live:.2f} of it live."
        )
        if failed:
            text += f" {failed} provider failures; run the same command with --retry-errors to run them again."
        return text + f" Results in {results_path}."


def _cases(args: argparse.Namespace) -> int:
    for tier, make in dataset.TIERS.items():
        for case in make():
            print(f"{tier:8s} {case.id:60s} distractors={len(case.distractors)} brownout={case.brownout}")
    return 0


def _trace_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("run_dir")
    p.add_argument("--html", help="also write a timeline page to this file")


def _trace(args: argparse.Namespace) -> int:
    print(view(Path(args.run_dir), Path(args.html) if args.html else None))
    return 0


COMMANDS = [
    Command("cases", "list the benchmark cases", lambda p: None, _cases),
    Command("run", "run the agent on one case", _run_arguments, _run),
    Command("demo", "replay a recorded run; needs no API key", _demo_arguments, _demo),
    Command("eval", "run the agent over benchmark cases and grade it", _eval_arguments, _eval),
    Command("trace", "show one run's spans", _trace_arguments, _trace),
]
