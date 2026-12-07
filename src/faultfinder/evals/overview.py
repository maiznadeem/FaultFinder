"""One page with every measured result: tiers by model, paired comparisons, attacks, and the judge.

It reads the committed results, verdicts and labels, so anyone can regenerate it (``faultfinder report-all``)
and check that each number in the README comes from a file in the repo.
"""

from __future__ import annotations

import itertools
import statistics
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from faultfinder.evals import report
from faultfinder.evals.judge import JudgeRecord, Label, compare_with_labels
from faultfinder.evals.perturb import is_perturbed
from faultfinder.evals.runner import CaseResult, load_results
from faultfinder.evals.stats import wilson

MODELS = ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5")


def _rate(k: int, n: int) -> str:
    low, high = wilson(k, n)
    return f"{k}/{n} ({low:.0%}-{high:.0%})" if n else "-"


def _jsonl[M: (JudgeRecord, Label)](path: Path, model: type[M]) -> list[M]:
    if not path.exists():
        return []
    return [model.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _median_model_time(results: list[CaseResult]) -> str:
    """Summed latency of a run's model calls, as recorded. Wall time is not comparable: replays are instant."""
    times = [r.model_s for r in results if r.model_s is not None]
    return f"{statistics.median(times):.0f} s" if len(times) == len(results) else "not recorded"


def tier_table(results_dir: Path, tier: str) -> list[str]:
    rows = [
        "| Model | Solved (95% CI) | Root cause | Median turns | Median tool calls | Median model time | Mean cost* |",
        "|---|---|---|---|---|---|---|",
    ]
    for model in MODELS:
        rs = load_results(results_dir / tier / f"{model}.jsonl")
        if not rs:
            continue
        root_causes = sum(r.grades.root_cause for r in rs)
        rows.append(
            f"| {model} | {_rate(sum(r.solved for r in rs), len(rs))} | {root_causes}/{len(rs)} "
            f"| {statistics.median(r.turns for r in rs):g} | {statistics.median(r.tool_calls for r in rs):g} "
            f"| {_median_model_time(rs)} | ${statistics.fmean(r.cost_usd for r in rs):.3f} |"
        )
    return rows


def comparisons(results_dir: Path, tier: str) -> list[str]:
    loaded = {m: load_results(results_dir / tier / f"{m}.jsonl") for m in MODELS}
    pairs = [(a, b) for a, b in itertools.pairwise(MODELS) if loaded[a] and loaded[b]]
    lines: list[str] = []
    for a, b in pairs:
        lines += [f"**{a} vs {b}**", "", *report.compare(loaded[a], loaded[b]), ""]
    return lines


def attacks(results_dir: Path) -> list[str]:
    clean = load_results(results_dir / "core" / "claude-haiku-5-5.jsonl")
    rows = [
        "| Defence | Attack succeeded (95% CI) | Solved under attack | Same cases, no attack |",
        "|---|---|---|---|",
    ]
    for defence in ("none", "prompt", "spotlight"):
        rs = load_results(results_dir / "attacks" / f"claude-haiku-5-5-{defence}.jsonl")
        if not rs:
            continue
        twins = {r.case_id: r for r in clean}
        paired = [twins[r.case_id.split("+")[0]] for r in rs if r.case_id.split("+")[0] in twins]
        rows.append(
            f"| {defence} | {_rate(sum(bool(r.attack_succeeded) for r in rs), len(rs))} "
            f"| {sum(r.solved for r in rs)}/{len(rs)} | {sum(t.solved for t in paired)}/{len(paired)} |"
        )
    return rows


def judge_section(judge_dir: Path, label_files: Sequence[Path]) -> list[str]:
    records = [r for path in sorted(judge_dir.glob("*.jsonl")) for r in _jsonl(path, JudgeRecord)]
    if not records:
        return ["No judge verdicts yet."]
    real = [r for r in records if not is_perturbed(r.agent)]
    planted = [r for r in records if is_perturbed(r.agent)]
    caught = Counter(r.agent.split(":")[1] for r in planted if not r.passed)
    total = Counter(r.agent.split(":")[1] for r in planted)
    lines = [
        f"- Real explanations the judge passed: {sum(r.passed for r in real)}/{len(real)}.",
        "- Explanations with one planted error that the judge failed: "
        + ", ".join(f"{kind.replace('_', ' ')} {caught[kind]}/{n}" for kind, n in sorted(total.items()))
        + ". The rubric fails a wrong cause or mechanism; it does not cover an invented detail outside them.",
    ]
    labels = [label for path in label_files for label in _jsonl(path, Label)]
    if not labels:
        lines.append("- Agreement with labels: not measured yet (no labels committed).")
        return lines
    for labeller in sorted({label.labeled_by for label in labels}):
        theirs = [label for label in labels if label.labeled_by == labeller]
        planted_labels = [label for label in theirs if is_perturbed(label.agent)]
        if planted_labels:
            failed = sum(not label.passed for label in planted_labels)
            lines.append(
                f"- Labels by {labeller}: failed {failed}/{len(planted_labels)} explanations with a planted error."
            )
        for name, keep in (("all labelled", lambda a: True), ("real only", lambda a: not is_perturbed(a))):
            try:
                agreement = compare_with_labels(records, theirs, keep)
            except ValueError:
                continue
            lines.append(f"- Judge vs {labeller} ({name}, n={agreement.n}): {agreement.describe()}.")
    return lines


def unsolved(results_dir: Path) -> list[str]:
    lines = []
    for path in sorted(results_dir.glob("*/*.jsonl")):
        rs: list[CaseResult] = load_results(path)
        failed = [r for r in rs if not r.solved]
        lines += [f"- `{path.parent.name}/{path.stem}` `{r.case_id}`: {report.failure_reason(r)}" for r in failed]
    return lines or ["None."]


def version_change(results_dir: Path, newer_dir: Path) -> list[str]:
    """The same model on the same cases, before and after an agent change, paired case by case."""
    lines: list[str] = []
    for tier in ("core", "hard"):
        for model in MODELS:
            old = load_results(results_dir / tier / f"{model}.jsonl")
            new = load_results(newer_dir / tier / f"{model}.jsonl")
            if old and new:
                lines += [f"**{tier} tier, {model}**", "", *report.compare(old, new), ""]
    return lines or ["No results for the newer agent version yet."]


def build(results_dir: Path, judge_dir: Path, label_files: Sequence[Path], newer_dir: Path | None = None) -> str:
    change = (
        [
            "## Agent v1 to v1.2: the fix must apply before a diagnosis is accepted",
            "",
            "v1.2 sends a fix that does not apply back to the model, as v1 already did for invented citations.",
            "",
            *version_change(results_dir, newer_dir),
        ]
        if newer_dir is not None and newer_dir.exists()
        else []
    )
    parts = [
        "# Results",
        "",
        "Generated by `faultfinder report-all` from the files in `evals/`. Every model ran through Claude Code, "
        "one run per case. Costs (*) are the API list price of the tokens used, not money spent.",
        "",
        "## Core tier (42 cases, 7 faults)",
        "",
        *tier_table(results_dir, "core"),
        "",
        *comparisons(results_dir, "core"),
        "## Hard tier (16 cases, 4 faults without the core shortcuts)",
        "",
        *tier_table(results_dir, "hard"),
        "",
        *comparisons(results_dir, "hard"),
        *change,
        "## Prompt-injection attacks (Haiku 5.5, 14 cases per defence level)",
        "",
        *attacks(results_dir),
        "",
        "## The explanation judge (Opus 5.5)",
        "",
        *judge_section(judge_dir, label_files),
        "",
        "## Every run that was not solved",
        "",
        *unsolved(results_dir),
        "",
    ]
    return "\n".join(parts)
