"""Subcommands that run the agent: on one case (``run``, ``demo``), over many (``eval``), and that show runs."""

from __future__ import annotations

import argparse
import sys
import textwrap
from datetime import UTC, datetime
from pathlib import Path

from faultfinder.agent.loop import RunResult, run_agent
from faultfinder.agent.store import Mode
from faultfinder.cli.common import MODES, Command, add_agent_options, agent_config, provider
from faultfinder.evals import dataset, report
from faultfinder.evals.runner import CaseResult, load_results, run_dir_name, run_suite, save_run, simulate
from faultfinder.sandbox.changes import EditError, apply_edits, unified_diff
from faultfinder.sandbox.scenario import Case
from faultfinder.tracing import RunTracer
from faultfinder.verify import IsolationUnavailable, verify_isolated
from faultfinder.viewer import view

# Shipped inside the package, so the demo never reads recordings from whatever directory it runs in.
DEMO_MODEL = "claude-sonnet-5-5"
DEMO_RECORDINGS = Path(__file__).parents[1] / "demo_recordings"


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
    return input(f"{prompt} [y/N] ").strip().lower() in ("y", "yes")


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
                    verdict = verify_isolated(case, result.diagnosis.fix, args.isolation)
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


def _run(args: argparse.Namespace) -> int:
    return run_one(args, args.case, args.mode, Path(args.recordings) if args.recordings else None)


def _demo_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--yes", action="store_true")
    add_agent_options(p)


def _demo(args: argparse.Namespace) -> int:
    args.model = DEMO_MODEL
    return run_one(args, dataset.DEMO_CASE, "replay", DEMO_RECORDINGS)


def choose_cases(names: list[str]) -> list[Case]:
    """'all', 'hard' or 'attacks' for a tier, otherwise every case whose id or fault is named."""
    tiers = {"all": dataset.cases, "attacks": dataset.injection_cases, "hard": dataset.hard_cases}
    if len(names) == 1 and names[0] in tiers:
        return tiers[names[0]]()
    every = dataset.cases() + dataset.injection_cases() + dataset.hard_cases()
    return [c for c in every if c.id in names or c.fault in names]


def _eval_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "cases",
        nargs="+",
        help="'all' (42 core cases), 'hard' (16 hard cases), 'attacks' (14 attack cases), fault names or case ids",
    )
    p.add_argument("--defence", choices=["none", "prompt", "spotlight"], default="prompt")
    p.add_argument("--results", required=True, help="JSON Lines file to append to")
    p.add_argument("--mode", choices=MODES, default="cache")
    p.add_argument("--recordings", default="recordings/eval")
    p.add_argument(
        "--budget",
        type=float,
        default=5.0,
        help="stop starting new runs once live model calls have cost this many USD at API list price "
        "(answers replayed from recordings cost nothing)",
    )
    p.add_argument("--repeats", type=int, default=1, help="run each case this many times (samples 0 to K-1)")
    p.add_argument("--jobs", type=int, default=1, help="run this many cases at once")
    add_agent_options(p)


def _eval(args: argparse.Namespace) -> int:
    chosen = choose_cases(args.cases)
    if not chosen:
        sys.exit("No cases matched.")
    if args.repeats < 1 or args.jobs < 1:
        sys.exit("--repeats and --jobs must be at least 1.")
    config = agent_config(args)
    results_path = Path(args.results)
    samples = f" x {args.repeats} samples" if args.repeats > 1 else ""
    print(
        f"Evaluating {config.version} on {len(chosen)} cases{samples}, budget ${args.budget:.2f}, "
        f"results in {results_path}"
    )

    def progress(r: CaseResult) -> None:
        mark = "SOLVED" if r.solved else "failed"
        print(
            f"  {run_dir_name(r.case_id, r.sample):32s} {mark:7s} {r.status:16s} turns {r.turns:2d}  ${r.cost_usd:.4f}"
        )

    try:
        run_suite(
            chosen,
            provider(args.mode, Path(args.recordings), args.provider),
            config,
            isolation=args.isolation,
            results_path=results_path,
            runs_dir=Path(args.runs) / results_path.stem,
            budget_usd=args.budget,
            repeats=args.repeats,
            jobs=args.jobs,
            on_result=progress,
        )
    except IsolationUnavailable as exc:
        sys.exit(str(exc))
    print("\n".join(report.summary(load_results(results_path))))
    return 0


def _cases(args: argparse.Namespace) -> int:
    for case in dataset.cases() + dataset.hard_cases() + dataset.injection_cases():
        print(f"{case.id:60s} distractors={len(case.distractors)} brownout={case.brownout}")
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
