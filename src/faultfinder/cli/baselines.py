"""Subcommands that score the baselines: the no-model heuristics, and one model call per case."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from faultfinder.cli.common import Command, add_cases_argument, add_model_options, add_run_options, choose_cases
from faultfinder.cli.common import provider as make_provider
from faultfinder.evals import report
from faultfinder.evals.baselines import OneCallConfig, run_one_call_suite, write_no_model
from faultfinder.evals.runner import CaseResult, load_results
from faultfinder.verify import IsolationUnavailable


def _baseline_arguments(p: argparse.ArgumentParser) -> None:
    add_cases_argument(p)
    p.add_argument(
        "--out",
        default="evals/baselines",
        help="directory for <tier>/<heuristic>.jsonl; rows for these cases are replaced, others kept",
    )


def _baseline(args: argparse.Namespace) -> int:
    chosen = choose_cases(args.cases)
    if not chosen:
        sys.exit("No cases matched.")
    print(f"Scoring the no-model heuristics on {len(chosen)} cases into {args.out}")
    for path in write_no_model(chosen, Path(args.out), progress=lambda _: None):
        rs = load_results(path)
        print(
            f"  {path.parent.name}/{path.stem}: root cause {sum(r.grades.root_cause for r in rs)}/{len(rs)}, "
            f"solved {sum(r.solved for r in rs)}/{len(rs)}"
        )
    return 0


def _one_call_arguments(p: argparse.ArgumentParser) -> None:
    add_cases_argument(p)
    add_run_options(p, "recordings/baselines")
    add_model_options(p)
    p.add_argument("--max-tokens", type=int, default=OneCallConfig.max_tokens, help="the answer's token limit")


def _one_call(args: argparse.Namespace) -> int:
    chosen = choose_cases(args.cases)
    if not chosen:
        sys.exit("No cases matched.")
    config = OneCallConfig(model=args.model, effort=args.effort, max_tokens=args.max_tokens)
    results_path = Path(args.results)
    print(f"One call per case, {config.version}, on {len(chosen)} cases, budget ${args.budget:.2f}, in {results_path}")

    def progress(r: CaseResult) -> None:
        mark = "SOLVED" if r.solved else "failed"
        cause = "right cause" if r.grades.root_cause else "wrong cause"
        print(f"  {r.case_id:32s} {mark:7s} {cause:11s} {r.status:12s} ${r.cost_usd:.4f}", flush=True)

    try:
        run_one_call_suite(
            chosen,
            make_provider(args.mode, Path(args.recordings), args.provider),
            config,
            isolation=args.isolation,
            results_path=results_path,
            budget_usd=args.budget,
            retry_errors=args.retry_errors,
            on_result=progress,
        )
    except IsolationUnavailable as exc:
        sys.exit(str(exc))
    print("\n".join(report.summary(load_results(results_path))))
    return 0


COMMANDS = [
    Command(
        "baseline", "score the no-model heuristics on benchmark cases (no model calls)", _baseline_arguments, _baseline
    ),
    Command(
        "baseline-one-call",
        "ask a model once per case, with the whole incident in one message, and grade it like the agent",
        _one_call_arguments,
        _one_call,
    ),
]
