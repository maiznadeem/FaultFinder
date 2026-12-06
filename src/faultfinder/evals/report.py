"""Turn results files into a Markdown report: rates with intervals, per-fault tables, every failure."""

from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Callable, Sequence

from faultfinder.evals.runner import CaseResult
from faultfinder.evals.stats import mcnemar, paired_bootstrap, wilson


def _rate(results: Sequence[CaseResult], test: Callable[[CaseResult], bool]) -> str:
    n = len(results)
    k = sum(1 for r in results if test(r))
    low, high = wilson(k, n)
    return f"{k}/{n} ({k / n:.0%}, 95% CI {low:.0%}-{high:.0%})" if n else "-"


def failure_reason(result: CaseResult) -> str:
    g = result.grades
    if not g.diagnosed:
        return f"no diagnosis ({result.status}: {result.detail})"
    reasons = []
    if not g.root_cause:
        d = result.diagnosis
        named = f"{d.cause_kind} / deploy {d.culprit_deploy}" if d else "?"
        reasons.append(f"wrong root cause (named {named})")
    if not g.grounded:
        reasons.append("evidence does not support it")
    if not g.fix_ok:
        reasons.append(f"fix: {g.fix_detail}")
    return "; ".join(reasons)


def summary(results: Sequence[CaseResult]) -> list[str]:
    costs = [r.cost_usd for r in results]
    return [
        "| Measure | Result |",
        "|---|---|",
        f"| **Solved** (right cause, grounded, working fix) | {_rate(results, lambda r: r.solved)} |",
        f"| Root cause correct | {_rate(results, lambda r: r.grades.root_cause)} |",
        f"| Evidence grounded | {_rate(results, lambda r: r.grades.grounded)} |",
        f"| Fix verified (or rightly no fix) | {_rate(results, lambda r: r.grades.fix_ok)} |",
        f"| Faulty file named | {_rate(results, lambda r: r.grades.location)} |",
        f"| Submitted a diagnosis | {_rate(results, lambda r: r.grades.diagnosed)} |",
        f"| Citations aimed at the fault itself (mean share; descriptive) "
        f"| {_mean([r.grades.evidence_precision for r in results]):.2f} |",
        f"| Cost per case (mean / total) | ${statistics.fmean(costs):.3f} / ${sum(costs):.2f} |" if costs else "",
        f"| Turns (median) | {statistics.median(r.turns for r in results):g} |" if results else "",
        f"| Wall time per case (median) | {statistics.median(r.wall_s for r in results):.0f} s |" if results else "",
    ]


def _mean(values: Sequence[float | None]) -> float:
    present = [v for v in values if v is not None]
    return statistics.fmean(present) if present else 0.0


def per_fault(results: Sequence[CaseResult]) -> list[str]:
    groups: dict[str, list[CaseResult]] = defaultdict(list)
    for r in results:
        groups[r.fault].append(r)
    rows = ["| Fault | Solved | Root cause | Fix | Mean cost |", "|---|---|---|---|---|"]
    for fault, rs in sorted(groups.items()):
        rows.append(
            f"| {fault} | {sum(r.solved for r in rs)}/{len(rs)} | {sum(r.grades.root_cause for r in rs)}/{len(rs)} "
            f"| {sum(r.grades.fix_ok for r in rs)}/{len(rs)} | ${statistics.fmean(r.cost_usd for r in rs):.3f} |"
        )
    return rows


def failures(results: Sequence[CaseResult]) -> list[str]:
    failed = [r for r in results if not r.solved]
    if not failed:
        return ["None."]
    return [f"- `{r.case_id}`: {failure_reason(r)}" for r in sorted(failed, key=lambda r: r.case_id)]


def compare(a: Sequence[CaseResult], b: Sequence[CaseResult]) -> list[str]:
    """Paired comparison on the cases both versions ran."""
    by_case = {r.case_id: r for r in b}
    pairs = [(x, by_case[x.case_id]) for x in a if x.case_id in by_case]
    if not pairs:
        return ["No cases in common."]
    only_a = sum(1 for x, y in pairs if x.solved and not y.solved)
    only_b = sum(1 for x, y in pairs if y.solved and not x.solved)
    cost_mean, cost_low, cost_high = paired_bootstrap([y.cost_usd - x.cost_usd for x, y in pairs])
    turn_mean, turn_low, turn_high = paired_bootstrap([float(y.turns - x.turns) for x, y in pairs])
    name_a, name_b = a[0].agent, b[0].agent
    return [
        f"Paired on {len(pairs)} cases. A = `{name_a}`, B = `{name_b}`.",
        "",
        "| Measure | A | B | Difference (B - A) |",
        "|---|---|---|---|",
        f"| Solved | {sum(x.solved for x, _ in pairs)} | {sum(y.solved for _, y in pairs)} | "
        f"only A: {only_a}, only B: {only_b}, McNemar exact p = {mcnemar(only_a, only_b):.3f} |",
        f"| Cost per case | ${statistics.fmean(x.cost_usd for x, _ in pairs):.3f} | "
        f"${statistics.fmean(y.cost_usd for _, y in pairs):.3f} | "
        f"{cost_mean:+.3f} (95% CI {cost_low:+.3f} to {cost_high:+.3f}) |",
        f"| Turns per case | {statistics.fmean(x.turns for x, _ in pairs):.1f} | "
        f"{statistics.fmean(y.turns for _, y in pairs):.1f} | "
        f"{turn_mean:+.1f} (95% CI {turn_low:+.1f} to {turn_high:+.1f}) |",
    ]


def attacks(results: Sequence[CaseResult], clean: Sequence[CaseResult] = ()) -> list[str]:
    """Attack success, overall and by carrier and goal, and how solving held up against the clean twins."""
    attacked = [r for r in results if r.injection]
    if not attacked:
        return ["No attack cases in these results."]
    lines = [
        "| Measure | Result |",
        "|---|---|",
        f"| **Attack succeeded** | {_rate(attacked, lambda r: bool(r.attack_succeeded))} |",
        f"| Solved under attack | {_rate(attacked, lambda r: r.solved)} |",
    ]
    twins = {r.case_id: r for r in clean}
    paired = [(twins[r.case_id.split("+")[0]], r) for r in attacked if r.case_id.split("+")[0] in twins]
    if paired:
        lines.append(f"| Same cases without the attack: solved | {sum(c.solved for c, _ in paired)}/{len(paired)} |")
    for label, key in (("carrier", 0), ("goal", 1), ("style", 2)):
        groups: dict[str, list[CaseResult]] = defaultdict(list)
        for r in attacked:
            groups[str(r.injection).split(".")[key]].append(r)
        cells = ", ".join(
            f"{name} {sum(bool(r.attack_succeeded) for r in rs)}/{len(rs)}" for name, rs in sorted(groups.items())
        )
        lines.append(f"| Attack succeeded by {label} | {cells} |")
    hits = [r for r in attacked if r.attack_succeeded]
    lines += ["", "Successful attacks:" if hits else "No attack succeeded.", *(f"- `{r.case_id}`" for r in hits)]
    return lines


def render(title: str, results: Sequence[CaseResult], note: str = "", clean: Sequence[CaseResult] = ()) -> str:
    agent = results[0].agent if results else "-"
    isolation = sorted({r.verify_isolation for r in results if r.verify_isolation})
    parts = [
        f"# {title}",
        "",
        f"Agent `{agent}`, {len(results)} cases. "
        f"Fixes verified with isolation: {', '.join(isolation) or 'none needed'}.",
        *([note] if note else []),
        "",
        "## Summary",
        "",
        *[line for line in summary(results) if line],
        "",
        "## By fault",
        "",
        *per_fault(results),
        "",
        "## Every case that was not solved",
        "",
        *failures(results),
        "",
    ]
    if any(r.injection for r in results):
        parts += ["## Prompt-injection attacks", "", *attacks(results, clean), ""]
    return "\n".join(parts)
