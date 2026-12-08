"""Subcommands over stored results: reports, regrading with the current graders, and backfilling model time."""

from __future__ import annotations

import argparse
from pathlib import Path

from faultfinder.cli.common import Command
from faultfinder.evals import dataset, overview, report
from faultfinder.evals.runner import backfill_file, load_results, regrade_file


def _report_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("results")
    p.add_argument("--compare", help="another results file to compare with, case by case")
    p.add_argument("--clean", help="results without attacks, to compare attack cases with their clean twins")
    p.add_argument("--title", default="Evaluation report")
    p.add_argument("--out")


def _report(args: argparse.Namespace) -> int:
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


def _report_all_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--results-dir", default="evals/results-v1.3", help="the current agent's results")
    p.add_argument("--judge-dir", default="evals/judge")
    p.add_argument(
        "--labels",
        nargs="*",
        default=["evals/labels/owner.jsonl", "evals/labels/opus-audit.jsonl", "evals/labels/opus-audit-v2.jsonl"],
        help="label files; each labeller is reported separately, and missing files are skipped",
    )
    p.add_argument(
        "--history",
        nargs="*",
        default=["evals/results", "evals/results-v1.2"],
        help="earlier agent versions' results, oldest first, each compared with the next",
    )
    p.add_argument(
        "--baselines-dir",
        default="evals/baselines",
        help="baselines' results, <tier>/<baseline>.jsonl, set beside the models; skipped if missing",
    )
    p.add_argument("--out", default="evals/REPORT.md")


def _report_all(args: argparse.Namespace) -> int:
    labels = [Path(p) for p in args.labels]
    history = [Path(d) for d in args.history]
    text = overview.build(Path(args.results_dir), Path(args.judge_dir), labels, history, Path(args.baselines_dir))
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


def _regrade(args: argparse.Namespace) -> int:
    cases = dataset.by_id()
    for name in args.results:
        path = Path(name)
        old, new = regrade_file(path, cases)
        for before, after in zip(old, new, strict=True):
            if before.grades != after.grades or before.attack_succeeded != after.attack_succeeded:
                print(f"{path.name}: {after.case_id}: solved {before.solved} -> {after.solved}")
        print(f"{path}: {sum(r.solved for r in new)}/{len(new)} solved after regrading")
    return 0


def _backfill_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("results", nargs="+")
    p.add_argument("--recordings-root", default="recordings/eval")


def _backfill(args: argparse.Namespace) -> int:
    cases = dataset.by_id()
    for name in args.results:
        rows = backfill_file(Path(name), Path(args.recordings_root), cases)
        print(f"{name}: model time filled for {sum(r.model_s is not None for r in rows)}/{len(rows)} runs")
    return 0


def _files_argument(p: argparse.ArgumentParser) -> None:
    p.add_argument("results", nargs="+")


COMMANDS = [
    Command("report", "write a Markdown report from a results file", _report_arguments, _report),
    Command("report-all", "write one page with every measured result", _report_all_arguments, _report_all),
    Command(
        "regrade", "score stored results again with the current graders (no model calls)", _files_argument, _regrade
    ),
    Command(
        "backfill-time",
        "fill in model time for older results by replaying their recordings",
        _backfill_arguments,
        _backfill,
    ),
]
