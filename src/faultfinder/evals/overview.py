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


JUDGE_NOTES = {
    "judge-v1": "sees only the reference and the explanation; rule 3 covers false claims about the cause or "
    "mechanism, not an invented detail outside them",
    "judge-v2": "checks the facts with the agent's read-only tools; rule 3 covers every concrete fact",
}


def _planted_line(who: str, verdicts: Sequence[tuple[str, bool]]) -> str:
    """``verdicts``: (agent, passed) for explanations with a planted error, which should all fail."""
    caught = Counter(agent.split(":")[1] for agent, passed in verdicts if not passed)
    total = Counter(agent.split(":")[1] for agent, _ in verdicts)
    kinds = ", ".join(f"{kind.replace('_', ' ')} {caught[kind]}/{n}" for kind, n in sorted(total.items()))
    return f"- Planted errors {who} failed: {kinds}."


def judge_section(judge_dir: Path, label_files: Sequence[Path]) -> list[str]:
    records = [r for path in sorted(judge_dir.glob("*.jsonl")) for r in _jsonl(path, JudgeRecord)]
    if not records:
        return ["No judge verdicts yet."]
    labels = [label for path in label_files for label in _jsonl(path, Label)]
    labellers = sorted({(label.labeled_by, label.rubric) for label in labels})
    lines: list[str] = []
    for who, rubric in labellers:
        planted = [(lb.agent, lb.passed) for lb in labels if (lb.labeled_by, lb.rubric) == (who, rubric)]
        if any(is_perturbed(agent) for agent, _ in planted):
            name = f"the labeller ({who}, rubric {rubric})"
            lines.append(_planted_line(name, [p for p in planted if is_perturbed(p[0])]))
    for judge_id in sorted({r.judge for r in records}):
        mine = [r for r in records if r.judge == judge_id]
        real = [r for r in mine if not is_perturbed(r.agent)]
        judge_version = judge_id.split("/")[0]
        lines += ["", f"**{judge_id}**: {JUDGE_NOTES.get(judge_version, '')}", ""]
        by_agent: dict[str, list[JudgeRecord]] = {}
        for r in real:
            model, _, version = r.agent.split("/")[:3]
            by_agent.setdefault(f"{model} (agent {version.split('+')[0]})", []).append(r)
        passed = "; ".join(f"{agent} {sum(r.passed for r in rs)}/{len(rs)}" for agent, rs in sorted(by_agent.items()))
        lines.append(f"- Real explanations it passed: {passed}.")
        planted = [(r.agent, r.passed) for r in mine if is_perturbed(r.agent)]
        if planted:
            lines.append(_planted_line("it", planted))
        for who, rubric in labellers:
            if f"judge-{rubric}" != judge_version:
                continue  # labels made under another rubric would measure the rubric, not the judge
            theirs = [lb for lb in labels if (lb.labeled_by, lb.rubric) == (who, rubric)]
            for name, keep in (("all labelled", lambda a: True), ("real only", lambda a: not is_perturbed(a))):
                try:
                    agreement = compare_with_labels(mine, theirs, keep)
                except ValueError:
                    continue
                lines.append(f"- Agreement with {who} ({name}, n={agreement.n}): {agreement.describe()}.")
    if not labels:
        lines.append("- Agreement with labels: not measured yet (no labels committed).")
    return lines


def unsolved(results_dir: Path) -> list[str]:
    lines = []
    for path in sorted(results_dir.glob("*/*.jsonl")):
        rs: list[CaseResult] = load_results(path)
        failed = [r for r in rs if not r.solved]
        lines += [f"- `{path.parent.name}/{path.stem}` `{r.case_id}`: {report.failure_reason(r)}" for r in failed]
    return lines or ["None."]


VERSION_CHANGES = {
    "v1.2": "a proposed fix that does not apply is sent back to the model, as invented citations already were",
    "v1.3": "count_logs grouped by status counts requests, not log lines (a failed request writes two lines)",
}


def agent_version(results_dir: Path) -> str:
    """The agent version that produced a results directory, e.g. "v1.3", read from its result files."""
    for path in sorted(results_dir.glob("*/*.jsonl")):
        for result in load_results(path):
            return result.agent.split("/")[2].split("+")[0]
    raise ValueError(f"no results in {results_dir}")


def version_change(older_dir: Path, newer_dir: Path) -> list[str]:
    """The same model on the same cases, before and after an agent change, paired case by case."""
    lines: list[str] = []
    for tier in ("core", "hard"):
        for model in MODELS:
            old = load_results(older_dir / tier / f"{model}.jsonl")
            new = load_results(newer_dir / tier / f"{model}.jsonl")
            if old and new:
                lines += [f"**{tier} tier, {model}**", "", *report.compare(old, new), ""]
    return lines or ["No paired results for these two versions."]


def history_section(dirs: Sequence[Path]) -> list[str]:
    """One section per agent change, oldest first, for consecutive results directories."""
    lines: list[str] = []
    for older, newer in itertools.pairwise(dirs):
        before, after = agent_version(older), agent_version(newer)
        lines += [f"## Agent {before} to {after}: {VERSION_CHANGES.get(after, 'see DECISIONS.md')}", ""]
        lines += version_change(older, newer)
    return lines


def build(results_dir: Path, judge_dir: Path, label_files: Sequence[Path], history: Sequence[Path] = ()) -> str:
    """``results_dir`` holds the current agent's results; ``history`` the earlier versions', oldest first."""
    earlier = [d for d in history if d.exists()]
    version = agent_version(results_dir)
    parts = [
        "# Results",
        "",
        "Generated by `faultfinder report-all` from the files in `evals/`. Every model ran through Claude Code, "
        "one run per case. Costs (*) are the API list price of the tokens used, not money spent.",
        "",
        f"The tables are for agent {version} (`{results_dir.as_posix()}`). Earlier versions are compared below.",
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
        *history_section([*earlier, results_dir]),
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
