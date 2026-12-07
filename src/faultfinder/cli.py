"""Command line: run the agent on a case, replay the demo, run and report evaluations, view a trace."""

from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from faultfinder.agent.anthropic_provider import AnthropicProvider
from faultfinder.agent.claude_code_provider import ClaudeCodeProvider, ClaudeCodeUnavailable
from faultfinder.agent.loop import AgentConfig, Limits, RunResult, run_agent
from faultfinder.agent.model import Provider
from faultfinder.agent.prompts import Defence
from faultfinder.agent.store import Mode, ResponseStore, StoredProvider
from faultfinder.evals import dataset, judge, labelling, overview, perturb, report
from faultfinder.evals.runner import (
    CaseResult,
    backfill_model_time,
    load_results,
    regrade,
    run_suite,
    save_run,
)
from faultfinder.sandbox.changes import EditError, apply_edits, unified_diff
from faultfinder.sandbox.faults import CATALOGUE
from faultfinder.sandbox.scenario import Case, Incident, build
from faultfinder.tracing import RunTracer
from faultfinder.verify import IsolationUnavailable, verify_isolated
from faultfinder.viewer import view

# Shipped inside the package, so the demo never reads recordings from whatever directory it runs in.
DEMO_MODEL = "claude-sonnet-5-5"
DEMO_RECORDINGS = Path(__file__).parent / "demo_recordings"


def _provider(mode: Mode, recordings: Path | None, provider: str = "claude-code") -> StoredProvider:
    inner: Provider | None = None
    if mode != "replay":
        if provider == "anthropic":
            if not os.environ.get("ANTHROPIC_API_KEY"):
                sys.exit("Set ANTHROPIC_API_KEY to use the API provider (or use --provider claude-code).")
            inner = AnthropicProvider()
        else:
            try:
                inner = ClaudeCodeProvider()
            except ClaudeCodeUnavailable as exc:
                sys.exit(str(exc))
    store = ResponseStore(recordings) if recordings else None
    return StoredProvider(mode, store, inner)


def _config(args: argparse.Namespace) -> AgentConfig:
    defence: Defence = getattr(args, "defence", "prompt")
    return AgentConfig(model=args.model, effort=args.effort, limits=Limits(max_cost_usd=args.max_cost), defence=defence)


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


def cmd_run(args: argparse.Namespace, case_id: str, mode: Mode, recordings: Path | None) -> int:
    case = dataset.by_id().get(case_id)
    if case is None:
        sys.exit(f"Unknown case {case_id!r}; see `faultfinder cases`.")
    config = _config(args)
    print(f"Building incident {case.id} ...")
    scenario = build(case)
    incident, _ = scenario.run()
    print(f"ALERT {incident.alert.name}: {incident.alert.summary}\nAgent {config.version}, mode {mode}.\n")
    run_dir = Path(args.runs) / f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{case.id}"
    tracer = RunTracer(run_dir / "trace.jsonl", run_id=run_dir.name)
    try:
        result = run_agent(incident, _provider(mode, recordings, args.provider), config, tracer, _print_event)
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


def cmd_eval(args: argparse.Namespace) -> int:
    every = dataset.cases() + dataset.injection_cases() + dataset.hard_cases()
    if args.cases == ["all"]:
        chosen: list[Case] = dataset.cases()
    elif args.cases == ["attacks"]:
        chosen = dataset.injection_cases()
    elif args.cases == ["hard"]:
        chosen = dataset.hard_cases()
    else:
        chosen = [c for c in every if c.id in args.cases or c.fault in args.cases]
    if not chosen:
        sys.exit("No cases matched.")
    config = _config(args)
    results_path = Path(args.results)
    print(f"Evaluating {config.version} on {len(chosen)} cases, budget ${args.budget:.2f}, results in {results_path}")

    def progress(r: CaseResult) -> None:
        mark = "SOLVED" if r.solved else "failed"
        print(f"  {r.case_id:32s} {mark:7s} {r.status:16s} turns {r.turns:2d}  ${r.cost_usd:.4f}")

    try:
        run_suite(
            chosen,
            _provider(args.mode, Path(args.recordings), args.provider),
            config,
            isolation=args.isolation,
            results_path=results_path,
            runs_dir=Path(args.runs) / results_path.stem,
            budget_usd=args.budget,
            on_result=progress,
        )
    except IsolationUnavailable as exc:
        sys.exit(str(exc))
    results = load_results(results_path)
    print("\n".join(report.summary(results)))
    return 0


def cmd_regrade(args: argparse.Namespace) -> int:
    cases = dataset.by_id()
    for name in args.results:
        path = Path(name)
        old = load_results(path)
        new = [regrade(r, cases[r.case_id]) for r in old]
        for before, after in zip(old, new, strict=True):
            if before.grades != after.grades or before.attack_succeeded != after.attack_succeeded:
                print(f"{path.name}: {after.case_id}: solved {before.solved} -> {after.solved}")
        path.write_text("".join(r.model_dump_json() + "\n" for r in new), encoding="utf-8")
        print(f"{path}: {sum(r.solved for r in new)}/{len(new)} solved after regrading")
    return 0


def cmd_backfill_time(args: argparse.Namespace) -> int:
    cases = dataset.by_id()
    for name in args.results:
        path = Path(name)
        results = load_results(path)
        filled = []
        for result in results:
            if result.model_s is not None:
                filled.append(result)
                continue
            model, _, rest = result.agent.partition("/")
            defence: Defence = (
                "spotlight" if rest.endswith("+spotlight") else "none" if rest.endswith("+none") else "prompt"
            )
            store = ResponseStore(Path(args.recordings_root) / model)
            loop_version = int(rest.split("/")[1].split("+")[0].partition(".")[2] or 1)  # "v1" -> 1, "v1.2" -> 2
            config = AgentConfig(model=model, defence=defence, loop_version=loop_version)
            filled.append(
                backfill_model_time(result, cases[result.case_id], StoredProvider("replay", store, None), config)
            )
        path.write_text("".join(r.model_dump_json() + "\n" for r in filled), encoding="utf-8")
        print(f"{path}: model time filled for {sum(r.model_s is not None for r in filled)}/{len(filled)} runs")
    return 0


def cmd_report_all(args: argparse.Namespace) -> int:
    labels = [Path(p) for p in args.labels]
    text = overview.build(Path(args.results_dir), Path(args.judge_dir), labels, [Path(d) for d in args.history])
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    results = load_results(Path(args.results))
    clean = load_results(Path(args.clean)) if args.clean else []
    text = report.render(args.title, results, clean=clean)
    if args.compare:
        text += (
            "\n## Compared with another version\n\n"
            + "\n".join(report.compare(load_results(Path(args.compare)), results))
            + "\n"
        )
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"Wrote {args.out}")
    else:
        print(text)
    return 0


def _jsonl[M: BaseModel](path: Path, model: type[M]) -> list[M]:
    return [model.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def cmd_judge(args: argparse.Namespace) -> int:
    results = load_results(Path(args.results))
    provider = _provider(args.mode, Path(args.recordings), args.provider)
    mechanisms = {fault.id: fault.mechanism for fault in CATALOGUE.values()}
    cases = dataset.by_id()
    incidents: dict[str, Incident] = {}

    def incident_for(case_id: str) -> Incident:
        if case_id not in incidents:
            incidents[case_id] = build(cases[case_id]).run()[0]
        return incidents[case_id]

    records = judge.judge_results(results, provider, args.model, mechanisms, incident_for if args.with_tools else None)
    Path(args.out).write_text("".join(r.model_dump_json() + "\n" for r in records), encoding="utf-8")
    passed = sum(r.passed for r in records)
    print(f"Judged {len(records)} explanations with {args.model}: {passed} passed. Wrote {args.out}")
    return 0


def cmd_label_page(args: argparse.Namespace) -> int:
    results = [r for path in args.results for r in load_results(Path(path))]
    items = labelling.sample(results, args.size, seed=args.seed)
    mechanisms = {fault.id: fault.mechanism for fault in CATALOGUE.values()}
    out = Path(args.out)
    out.write_text(labelling.page(items, mechanisms), encoding="utf-8")
    keys = out.with_suffix(".keys.json")
    keys.write_text(json.dumps(labelling.key_map(items), indent=1), encoding="utf-8")
    unsolved = sum(not r.solved for r in items)
    print(f"Wrote {out}: {len(items)} explanations ({unsolved} from unsolved runs), shuffled and blind.")
    print(f"The key file {keys} maps them back; keep it from the labeller.")
    return 0


def cmd_import_labels(args: argparse.Namespace) -> int:
    keys = json.loads(Path(args.keys).read_text(encoding="utf-8"))
    labels = labelling.import_labels(Path(args.downloaded).read_text(encoding="utf-8"), keys, args.labeller)
    Path(args.out).write_text("".join(label.model_dump_json() + "\n" for label in labels), encoding="utf-8")
    print(f"Wrote {len(labels)} labels to {args.out}")
    return 0


def cmd_agreement(args: argparse.Namespace) -> int:
    records = [r for path in args.verdicts for r in _jsonl(Path(path), judge.JudgeRecord)]
    labels = _jsonl(Path(args.labels), judge.Label)
    subsets: list[tuple[str, Callable[[str], bool]]] = [
        ("All", lambda agent: True),
        ("Real explanations", lambda agent: not perturb.is_perturbed(agent)),
        ("Planted errors", perturb.is_perturbed),
    ]
    for name, keep in subsets:
        try:
            result = judge.compare_with_labels(records, labels, keep)
        except ValueError:
            print(f"{name}: no explanation graded by both.")
            continue
        print(f"{name}: {result.n} graded by both; {result.describe()}.")
    return 0


def cmd_perturb(args: argparse.Namespace) -> int:
    results = [r for path in args.results for r in load_results(Path(path))]
    provider = _provider(args.mode, Path(args.recordings), args.provider)
    rewritten = perturb.perturbed_results(results, provider, args.model, args.count, seed=args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("".join(r.model_dump_json() + "\n" for r in rewritten), encoding="utf-8")
    print(f"Wrote {len(rewritten)} explanations with one planted error each to {args.out}")
    return 0


def _agent_options(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--provider",
        choices=["claude-code", "anthropic"],
        default="claude-code",
        help="claude-code: your logged-in Claude Code (no API key); anthropic: the API with ANTHROPIC_API_KEY",
    )
    p.add_argument("--model", default="claude-sonnet-5-5")
    p.add_argument("--effort", choices=["low", "medium", "high"], default=None)
    p.add_argument("--max-cost", type=float, default=1.0, help="stop a run after this many USD")
    p.add_argument("--runs", default="runs", help="where run directories go")
    p.add_argument("--isolation", choices=["docker", "process"], default="docker")


def _judging_commands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    jd = sub.add_parser("judge", help="grade the written explanations in a results file with a model")
    jd.add_argument("results")
    jd.add_argument("--out", required=True, help="JSON Lines file for the verdicts")
    jd.add_argument("--mode", choices=["live", "record", "replay", "cache"], default="cache")
    jd.add_argument("--recordings", default="recordings/judge")
    jd.add_argument("--provider", choices=["claude-code", "anthropic"], default="claude-code")
    jd.add_argument("--model", default="claude-opus-5-5")
    jd.add_argument(
        "--with-tools", action="store_true", help="judge v2: check every fact with the agent's read-only tools"
    )
    lp = sub.add_parser("label-page", help="write a blind HTML page for labelling explanations by hand")
    lp.add_argument("results", nargs="+")
    lp.add_argument("--out", required=True)
    lp.add_argument("--size", type=int, default=30)
    lp.add_argument("--seed", type=int, default=0)
    bf = sub.add_parser("backfill-time", help="fill in model time for older results by replaying their recordings")
    bf.add_argument("results", nargs="+")
    bf.add_argument("--recordings-root", default="recordings/eval")
    ra = sub.add_parser("report-all", help="write one page with every measured result")
    ra.add_argument("--results-dir", default="evals/results-v1.3", help="the current agent's results")
    ra.add_argument("--judge-dir", default="evals/judge")
    ra.add_argument(
        "--labels",
        nargs="*",
        default=["evals/labels/owner.jsonl", "evals/labels/opus-audit.jsonl", "evals/labels/opus-audit-v2.jsonl"],
        help="label files; each labeller is reported separately, and missing files are skipped",
    )
    ra.add_argument(
        "--history",
        nargs="*",
        default=["evals/results", "evals/results-v1.2"],
        help="earlier agent versions' results, oldest first, each compared with the next",
    )
    ra.add_argument("--out", default="evals/REPORT.md")
    rg = sub.add_parser("regrade", help="score stored results again with the current graders (no model calls)")
    rg.add_argument("results", nargs="+")
    il = sub.add_parser("import-labels", help="turn the labelling page's download into labels")
    il.add_argument("downloaded")
    il.add_argument("--keys", required=True, help="the .keys.json written beside the page")
    il.add_argument("--out", required=True)
    il.add_argument("--labeller", default="owner")
    pt = sub.add_parser("perturb", help="rewrite real explanations with one planted error each, to test the judge")
    pt.add_argument("results", nargs="+")
    pt.add_argument("--out", required=True)
    pt.add_argument("--count", type=int, default=8)
    pt.add_argument("--seed", type=int, default=0)
    pt.add_argument("--mode", choices=["live", "record", "replay", "cache"], default="cache")
    pt.add_argument("--recordings", default="recordings/judge")
    pt.add_argument("--provider", choices=["claude-code", "anthropic"], default="claude-code")
    pt.add_argument("--model", default="claude-opus-5-5")
    ag = sub.add_parser("agreement", help="compare judge verdicts with labels")
    ag.add_argument("labels")
    ag.add_argument("verdicts", nargs="+")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="faultfinder", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("cases", help="list the benchmark cases")
    run = sub.add_parser("run", help="run the agent on one case")
    run.add_argument("case")
    run.add_argument("--mode", choices=["live", "record", "replay", "cache"], default="live")
    run.add_argument("--recordings", default=None)
    run.add_argument("--yes", action="store_true", help="approve the proposed fix without asking")
    _agent_options(run)
    demo = sub.add_parser("demo", help="replay a recorded run; needs no API key")
    demo.add_argument("--yes", action="store_true")
    _agent_options(demo)
    ev = sub.add_parser("eval", help="run the agent over benchmark cases and grade it")
    ev.add_argument(
        "cases",
        nargs="+",
        help="'all' (42 core cases), 'hard' (16 hard cases), 'attacks' (14 attack cases), fault names or case ids",
    )
    ev.add_argument("--defence", choices=["none", "prompt", "spotlight"], default="prompt")
    ev.add_argument("--results", required=True, help="JSON Lines file to append to")
    ev.add_argument("--mode", choices=["live", "record", "replay", "cache"], default="cache")
    ev.add_argument("--recordings", default="recordings/eval")
    ev.add_argument("--budget", type=float, default=5.0, help="stop starting new cases after this many USD")
    _agent_options(ev)
    rep = sub.add_parser("report", help="write a Markdown report from a results file")
    rep.add_argument("results")
    rep.add_argument("--compare", help="another results file to compare with, case by case")
    rep.add_argument("--clean", help="results without attacks, to compare attack cases with their clean twins")
    rep.add_argument("--title", default="Evaluation report")
    rep.add_argument("--out")
    _judging_commands(sub)
    tr = sub.add_parser("trace", help="show one run's spans")
    tr.add_argument("run_dir")
    tr.add_argument("--html", help="also write a timeline page to this file")
    return parser


def cmd_cases(args: argparse.Namespace) -> int:
    for case in dataset.cases() + dataset.hard_cases() + dataset.injection_cases():
        print(f"{case.id:60s} distractors={len(case.distractors)} brownout={case.brownout}")
    return 0


def cmd_trace(args: argparse.Namespace) -> int:
    print(view(Path(args.run_dir), Path(args.html) if args.html else None))
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    args.model = DEMO_MODEL
    return cmd_run(args, dataset.DEMO_CASE, "replay", DEMO_RECORDINGS)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    commands: dict[str, Callable[[argparse.Namespace], int]] = {
        "cases": cmd_cases,
        "run": lambda a: cmd_run(a, a.case, a.mode, Path(a.recordings) if a.recordings else None),
        "demo": cmd_demo,
        "eval": cmd_eval,
        "report": cmd_report,
        "judge": cmd_judge,
        "agreement": cmd_agreement,
        "label-page": cmd_label_page,
        "perturb": cmd_perturb,
        "import-labels": cmd_import_labels,
        "regrade": cmd_regrade,
        "report-all": cmd_report_all,
        "backfill-time": cmd_backfill_time,
        "trace": cmd_trace,
    }
    return commands[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
