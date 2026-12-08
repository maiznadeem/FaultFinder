"""Subcommands that grade explanations: the model judge, hand labels, planted errors, and their agreement."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

from faultfinder import atomic
from faultfinder.cli.common import Command, add_judge_model_options, provider
from faultfinder.evals import dataset, judge, labelling, perturb
from faultfinder.evals.runner import load_results, simulate
from faultfinder.sandbox.faults import CATALOGUE
from faultfinder.sandbox.scenario import Incident


def _mechanisms() -> dict[str, str]:
    return {fault.id: fault.mechanism for fault in CATALOGUE.values()}


def _judge_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("results")
    p.add_argument("--out", required=True, help="JSON Lines file for the verdicts; explanations already in it are kept")
    add_judge_model_options(p)
    p.add_argument(
        "--with-tools", action="store_true", help="judge v2: check every fact with the agent's read-only tools"
    )
    p.add_argument(
        "--hardened",
        action="store_true",
        help="judge v3 (implies --with-tools): the explanation and tool results marked as data, and a fact found "
        "only in outsider-written text counts as no support",
    )


def _judge(args: argparse.Namespace) -> int:
    cases = dataset.by_id()
    incidents: dict[str, Incident] = {}

    def incident_for(case_id: str) -> Incident:
        if case_id not in incidents:
            incidents[case_id] = simulate(cases[case_id])[0]
        return incidents[case_id]

    run = judge.judge_into(
        Path(args.out),
        load_results(Path(args.results)),
        provider(args.mode, Path(args.recordings), args.provider),
        args.model,
        _mechanisms(),
        incident_for if args.with_tools or args.hardened else None,
        hardened=args.hardened,
    )
    passed = sum(r.passed for r in run.judged)
    version = judge.JUDGE_V3 if args.hardened else judge.JUDGE_V2 if args.with_tools else judge.JUDGE_VERSION
    print(f"Judged {len(run.judged)} explanations with {version}/{args.model}: {passed} passed. Wrote {args.out}")
    if run.skipped:
        print(f"{run.skipped} explanations already in {args.out} were kept.")
    if run.failed:
        print(f"{len(run.failed)} could not be judged; run the same command again to retry only those.")
        return 1
    return 0


def _label_page_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("results", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--size", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)


def _label_page(args: argparse.Namespace) -> int:
    results = [r for path in args.results for r in load_results(Path(path))]
    items = labelling.sample(results, args.size, seed=args.seed)
    out = Path(args.out)
    out.write_text(labelling.page(items, _mechanisms()), encoding="utf-8")
    keys = out.with_suffix(".keys.json")
    keys.write_text(json.dumps(labelling.key_map(items), indent=1), encoding="utf-8")
    unsolved = sum(not r.solved for r in items)
    print(f"Wrote {out}: {len(items)} explanations ({unsolved} from unsolved runs), shuffled and blind.")
    print(f"The key file {keys} maps them back; keep it from the labeller.")
    return 0


def _import_labels_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("downloaded")
    p.add_argument("--keys", required=True, help="the .keys.json written beside the page")
    p.add_argument("--out", required=True)
    p.add_argument("--labeller", default="owner")


def _import_labels(args: argparse.Namespace) -> int:
    keys = json.loads(Path(args.keys).read_text(encoding="utf-8"))
    labels = labelling.import_labels(Path(args.downloaded).read_text(encoding="utf-8"), keys, args.labeller)
    atomic.write_jsonl(Path(args.out), labels)
    print(f"Wrote {len(labels)} labels to {args.out}")
    return 0


def _perturb_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("results", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    add_judge_model_options(p)


def _perturb(args: argparse.Namespace) -> int:
    results = [r for path in args.results for r in load_results(Path(path))]
    rewritten = perturb.perturbed_results(
        results, provider(args.mode, Path(args.recordings), args.provider), args.model, args.count, seed=args.seed
    )
    atomic.write_jsonl(Path(args.out), rewritten)
    print(f"Wrote {len(rewritten)} explanations with one planted error each to {args.out}")
    return 0


def _agreement_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("labels")
    p.add_argument("verdicts", nargs="+")


def _agreement(args: argparse.Namespace) -> int:
    records = [r for path in args.verdicts for r in judge.load_records(Path(path))]
    labels = [
        judge.Label.model_validate_json(line)
        for line in Path(args.labels).read_text(encoding="utf-8").splitlines()
        if line
    ]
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


COMMANDS = [
    Command("judge", "grade the written explanations in a results file with a model", _judge_arguments, _judge),
    Command(
        "label-page",
        "write a blind HTML page for labelling explanations by hand",
        _label_page_arguments,
        _label_page,
    ),
    Command(
        "import-labels", "turn the labelling page's download into labels", _import_labels_arguments, _import_labels
    ),
    Command(
        "perturb",
        "rewrite real explanations with one planted error each, to test the judge",
        _perturb_arguments,
        _perturb,
    ),
    Command("agreement", "compare judge verdicts with labels", _agreement_arguments, _agreement),
]
