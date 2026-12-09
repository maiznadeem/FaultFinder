"""Turn results files into a Markdown report: rates with intervals, per-fault tables, where runs fail, cost.

Cases cluster by fault (one fault, several variants), so every rate is shown with the number of faults
beside the number of cases, and with intervals that say what they assume (see ``faultfinder.evals.stats``).
When a file holds repeated runs of its cases, the headline comes from ``faultfinder.evals.repeats`` instead.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from faultfinder.agent.loop import Limits
from faultfinder.evals import repeats, taxonomy
from faultfinder.evals.runner import CaseResult
from faultfinder.evals.stats import (
    EXACT_UP_TO,
    cluster_bootstrap,
    mcnemar,
    paired_bootstrap,
    sign_flip_p,
    wilson,
    wilson_rate,
)

INTERVALS_NOTE = (
    "Intervals are 95%. *Wilson, cases* assumes every case is an independent draw; variants of one fault are "
    "not, so it is too narrow. *Wilson, faults* is the worst case, every variant of a fault sharing one outcome "
    "(the rate observed on as many units as there are faults). *Cluster bootstrap* resamples faults with "
    "replacement and keeps all of each drawn fault's cases; with few faults it has few distinct resamples and "
    "tends to run narrow, and when every case has the same outcome it collapses to a single point, which is "
    "the method running out of information, not certainty. McNemar's exact test assumes independent cases, so "
    "its p-values are too small here. The fault sign-flip test is the honest one for a paired difference: it "
    "takes each fault's mean difference as one observation and asks how often flipping their signs at random gives "
    "a total as far from zero. With k faults its p-value cannot go below 2/2^k (0.0625 for 5 faults, 0.125 for 4), "
    "so a few faults cannot show a difference at the 5% level however large it is."
)


def sign_flip(clusters: Sequence[Sequence[float]]) -> str:
    """The fault-level test of a paired difference, in words, with the number of faults and its floor."""
    k, p = len(clusters), sign_flip_p(clusters)
    floor = k <= EXACT_UP_TO and p <= 2 / 2**k + 1e-12 and any(x for c in clusters for x in c)
    return f"sign-flip p = {p:.3g}{' (the least possible)' if floor else ''}, {k} faults"


def _rate(results: Sequence[CaseResult], test: Callable[[CaseResult], bool]) -> str:
    n = len(results)
    k = sum(1 for r in results if test(r))
    low, high = wilson(k, n)
    return f"{k}/{n} ({k / n:.0%}, 95% CI {low:.0%}-{high:.0%})" if n else "-"


def by_fault[T](results: Sequence[CaseResult], value: Callable[[CaseResult], T]) -> list[list[T]]:
    """Values grouped by fault, faults in name order: the clusters for ``cluster_bootstrap``."""
    groups: dict[str, list[T]] = defaultdict(list)
    for r in results:
        groups[r.fault].append(value(r))
    return [groups[f] for f in sorted(groups)]


def faults(results: Sequence[CaseResult]) -> int:
    return len({r.fault for r in results})


def interval_cells(results: Sequence[CaseResult], test: Callable[[CaseResult], bool]) -> tuple[str, str, str]:
    """A rate's three intervals as table cells: Wilson over cases, Wilson over faults, cluster bootstrap."""
    if not results:
        return ("-", "-", "-")
    k, n = sum(1 for r in results if test(r)), len(results)
    w_low, w_high = wilson(k, n)
    f_low, f_high = wilson_rate(k / n, faults(results))
    _, b_low, b_high = cluster_bootstrap(by_fault(results, lambda r: float(test(r))))
    return (f"{w_low:.0%}-{w_high:.0%}", f"{f_low:.0%}-{f_high:.0%}", f"{b_low:.0%}-{b_high:.0%}")


def summary(results: Sequence[CaseResult]) -> list[str]:
    """The headline measures. With repeated runs, rates pool every run and leave intervals to the repeats table."""
    costs = [r.cost_usd for r in results]
    repeated = repeats.has_repeats(results)

    def rate(rs: Sequence[CaseResult], test: Callable[[CaseResult], bool]) -> str:
        return f"{sum(1 for r in rs if test(r))}/{len(rs)} runs" if repeated else _rate(rs, test)

    lines = [
        "| Measure | Result |",
        "|---|---|",
        f"| **Solved** (right cause, grounded, working fix) | {rate(results, lambda r: r.solved)} |",
        f"| Root cause correct | {rate(results, lambda r: r.grades.root_cause)} |",
        f"| Evidence grounded | {rate(results, lambda r: r.grades.grounded)} |",
        f"| Fix verified (or rightly no fix) | {rate(results, lambda r: r.grades.fix_ok)} |",
        f"| Faulty file named | {rate(results, lambda r: r.grades.location)} |",
        f"| Submitted a diagnosis | {rate(results, lambda r: r.grades.diagnosed)} |",
        f"| Citations aimed at the fault itself (mean share; descriptive) "
        f"| {_mean([r.grades.evidence_precision for r in results]):.2f} |",
        f"| Cost per case (mean / total) | ${statistics.fmean(costs):.3f} / ${sum(costs):.2f} |" if costs else "",
        f"| Turns (median) | {statistics.median(r.turns for r in results):g} |" if results else "",
        f"| Wall time per case (median) | {statistics.median(r.wall_s for r in results):.0f} s |" if results else "",
    ]
    if results and not repeated:
        wc, wf, cb = interval_cells(results, lambda r: r.solved)
        lines.insert(
            3,
            f"| Solved, allowing for clustering ({faults(results)} faults) "
            f"| Wilson, faults {wf}; cluster bootstrap {cb} (Wilson, cases {wc}) |",
        )
    return lines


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


def per_fault_by_model(
    by_model: dict[str, list[CaseResult]], test: Callable[[CaseResult], bool] = lambda r: r.solved
) -> list[str]:
    """Faults (rows) by model (columns): runs passing ``test`` (solved, by default) out of the fault's runs."""
    models = list(by_model)
    all_faults = sorted({r.fault for rs in by_model.values() for r in rs})
    rows = [f"| Fault | {' | '.join(models)} |", f"|---|{'---|' * len(models)}"]
    for fault in all_faults:
        cells = []
        for m in models:
            rs = [r for r in by_model[m] if r.fault == fault]
            cells.append(f"{sum(test(r) for r in rs)}/{len(rs)}" if rs else "-")
        rows.append(f"| {fault} | {' | '.join(cells)} |")
    return rows


def paired_gap(a: Sequence[CaseResult], b: Sequence[CaseResult], test: Callable[[CaseResult], bool]) -> str:
    """A table cell: the rate of ``test`` in ``a`` minus in ``b`` on their common cases, with a cluster interval.

    Each case's rate is over its runs, so files with repeated runs compare too.
    """
    runs_a: dict[str, list[bool]] = defaultdict(list)
    runs_b: dict[str, list[bool]] = defaultdict(list)
    fault: dict[str, str] = {}
    for rs, runs in ((a, runs_a), (b, runs_b)):
        for r in rs:
            runs[r.case_id].append(test(r))
            fault[r.case_id] = r.fault
    groups: dict[str, list[float]] = defaultdict(list)
    for case_id in sorted(set(runs_a) & set(runs_b)):
        x, y = runs_a[case_id], runs_b[case_id]
        groups[fault[case_id]].append(sum(x) / len(x) - sum(y) / len(y))
    if not groups:
        return "no common cases"
    clusters = [groups[f] for f in sorted(groups)]
    diff, low, high = cluster_bootstrap(clusters)
    return f"{diff:+.0%} ({low:+.0%} to {high:+.0%}; {sign_flip(clusters)})"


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


def failures(results: Sequence[CaseResult]) -> list[str]:
    failed = [r for r in results if not r.solved]
    if not failed:
        return ["None."]
    return [
        f"- `{r.case_id}`{_sample_tag(r)} [{taxonomy.classify(r)}]: {failure_reason(r)}"
        for r in sorted(failed, key=lambda r: (r.case_id, r.sample))
    ]


def _sample_tag(result: CaseResult) -> str:
    sample = result.sample
    return f" (run {sample})" if sample else ""


def _paired_rate_row(label: str, pairs: list[tuple[CaseResult, CaseResult]], test: Callable[[CaseResult], bool]) -> str:
    only_a = sum(1 for x, y in pairs if test(x) and not test(y))
    only_b = sum(1 for x, y in pairs if test(y) and not test(x))
    clusters = by_fault_pairs(pairs, lambda x, y: float(test(y)) - float(test(x)))
    diff, low, high = cluster_bootstrap(clusters)
    return (
        f"| {label} | {sum(test(x) for x, _ in pairs)} | {sum(test(y) for _, y in pairs)} | "
        f"{diff:+.0%} (cluster bootstrap {low:+.0%} to {high:+.0%}; {sign_flip(clusters)}); only A: {only_a}, "
        f"only B: {only_b}, McNemar exact p = {mcnemar(only_a, only_b):.3f} |"
    )


def by_fault_pairs(
    pairs: Sequence[tuple[CaseResult, CaseResult]], value: Callable[[CaseResult, CaseResult], float]
) -> list[list[float]]:
    groups: dict[str, list[float]] = defaultdict(list)
    for x, y in pairs:
        groups[x.fault].append(value(x, y))
    return [groups[f] for f in sorted(groups)]


@dataclass(frozen=True)
class FaultDifference:
    """One fault's share of a paired difference: its paired runs, ``value`` summed over them in each arm, and the
    mean of its per-case differences (the observation the sign-flip test and the bootstrap use for this fault)."""

    fault: str
    runs: int
    total_a: float
    total_b: float
    difference: float


@dataclass(frozen=True)
class PairedDifference:
    """B minus A on the runs both made: the same case and the same sample index."""

    estimate: tuple[float, float, float]  # mean difference of per-case means, 95% cluster bootstrap over faults
    runs: int  # (case, sample) pairs used, in each arm
    cases: int
    faults: int
    p: float  # the fault sign-flip test of the same per-fault differences
    by_fault: tuple[FaultDifference, ...]

    @property
    def test(self) -> str:
        """The sign-flip p in words (``sign_flip``), from the per-fault differences."""
        return sign_flip([[f.difference] for f in self.by_fault])

    def driver(self) -> FaultDifference | None:
        """The fault that carries at least half of the net difference in runs, when one does and the net is not 0."""
        net = sum(f.total_b - f.total_a for f in self.by_fault)
        if abs(net) < 1e-9:
            return None
        top = max(self.by_fault, key=lambda f: (f.total_b - f.total_a) / net)
        return top if (top.total_b - top.total_a) / net >= 0.5 else None


def paired_difference(
    a: Sequence[CaseResult], b: Sequence[CaseResult], value: Callable[[CaseResult], float]
) -> PairedDifference | None:
    """``value`` in B minus in A, paired on (case, sample), averaged per case, the cases clustered by fault.

    Only runs both arms made count, so a case run three times in one arm and twice in the other is compared on its
    first two samples in both, and neither arm's mean leans on runs the other lacks. A sample index has no meaning
    across agents beyond that (the two runs share the case, not the model's draws). None if no run is common.
    """
    runs_a = {(r.case_id, r.sample): r for r in a}
    runs_b = {(r.case_id, r.sample): r for r in b}
    per_case: dict[str, list[float]] = defaultdict(list)
    fault: dict[str, str] = {}
    runs: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for key in sorted(runs_a.keys() & runs_b.keys()):
        x, y = value(runs_a[key]), value(runs_b[key])
        per_case[key[0]].append(y - x)
        fault[key[0]] = runs_a[key].fault
        runs[runs_a[key].fault].append((x, y))
    if not per_case:
        return None
    clusters: dict[str, list[float]] = defaultdict(list)
    for case_id, diffs in per_case.items():
        clusters[fault[case_id]].append(statistics.fmean(diffs))
    ordered = [clusters[f] for f in sorted(clusters)]
    return PairedDifference(
        estimate=cluster_bootstrap(ordered),
        runs=sum(len(d) for d in per_case.values()),
        cases=len(per_case),
        faults=len(clusters),
        p=sign_flip_p(ordered),
        by_fault=tuple(
            FaultDifference(
                f, len(runs[f]), sum(x for x, _ in runs[f]), sum(y for _, y in runs[f]), statistics.fmean(clusters[f])
            )
            for f in sorted(clusters)
        ),
    )


def limits_of(results: Sequence[CaseResult]) -> str:
    """The per-run limits these runs used, in words; flagged when they are not all the same."""
    used = sorted({_limits_words(r.config.limits) if r.config else "not recorded" for r in results})
    if not used:
        return "no runs"
    return used[0] if len(used) == 1 else "MIXED: " + "; ".join(used)


def _limits_words(limits: Limits) -> str:
    words = (
        f"{limits.max_tool_calls} tool calls, {limits.max_turns} turns, ${limits.max_cost_usd:g}, "
        f"{limits.max_wall_s:g} s"
    )
    return words + (" (the defaults)" if limits == Limits() else "")


def same_limits(a: Sequence[CaseResult], b: Sequence[CaseResult]) -> bool:
    return "MIXED" not in limits_of(a) and limits_of(a) == limits_of(b)


def _compare_repeats(a: Sequence[CaseResult], b: Sequence[CaseResult]) -> list[str]:
    """With repeated runs the rates are means of per-case rates, paired on the runs both made."""
    paired = paired_difference(a, b, lambda r: float(r.solved))
    if paired is None:
        return ["No runs in common."]
    diff, low, high = paired.estimate
    return [
        f"Paired on {paired.cases} cases ({paired.faults} faults), {paired.runs} runs in each, the same case and "
        f"sample in both; each case's solve rate over those runs. A = `{a[0].agent}`, B = `{b[0].agent}`.",
        "",
        f"Difference in mean solve rate (B - A): {diff:+.1%} (cluster bootstrap 95% CI {low:+.1%} to {high:+.1%}; "
        f"{paired.test}).",
    ]


def _limits_warning(a: Sequence[CaseResult], b: Sequence[CaseResult]) -> list[str]:
    if same_limits(a, b):
        return []
    return [
        f"**The two ran under different limits** (A: {limits_of(a)}; B: {limits_of(b)}), so the difference mixes "
        "the agent change with the limits change.",
        "",
    ]


def compare(a: Sequence[CaseResult], b: Sequence[CaseResult]) -> list[str]:
    """Paired comparison on the cases both versions ran."""
    if repeats.has_repeats(a) or repeats.has_repeats(b):
        return _limits_warning(a, b) + _compare_repeats(a, b)
    by_case = {r.case_id: r for r in b}
    pairs = [(x, by_case[x.case_id]) for x in a if x.case_id in by_case]
    if not pairs:
        return ["No cases in common."]
    cost_mean, cost_low, cost_high = paired_bootstrap([y.cost_usd - x.cost_usd for x, y in pairs])
    turn_mean, turn_low, turn_high = paired_bootstrap([float(y.turns - x.turns) for x, y in pairs])
    name_a, name_b = a[0].agent, b[0].agent
    return [
        *_limits_warning(a, b),
        f"Paired on {len(pairs)} cases ({len({x.fault for x, _ in pairs})} faults). A = `{name_a}`, B = `{name_b}`.",
        "",
        "| Measure | A | B | Difference (B - A) |",
        "|---|---|---|---|",
        _paired_rate_row("Solved", pairs, lambda r: r.solved),
        _paired_rate_row("Root cause", pairs, lambda r: r.grades.root_cause),
        f"| Cost per case | ${statistics.fmean(x.cost_usd for x, _ in pairs):.3f} | "
        f"${statistics.fmean(y.cost_usd for _, y in pairs):.3f} | "
        f"{cost_mean:+.3f} (95% CI {cost_low:+.3f} to {cost_high:+.3f}) |",
        f"| Turns per case | {statistics.fmean(x.turns for x, _ in pairs):.1f} | "
        f"{statistics.fmean(y.turns for _, y in pairs):.1f} | "
        f"{turn_mean:+.1f} (95% CI {turn_low:+.1f} to {turn_high:+.1f}) |",
    ]


def cost_effort(rows: Sequence[tuple[str, Sequence[CaseResult]]]) -> list[str]:
    """Tokens, tool calls, model time and list price per case, and list price per solved case.

    ``input`` counts every prompt token, cached or not; cache reads are a part of it, priced lower.
    """
    lines = [
        "| Run set | Input tokens / case | of which cache reads | Output tokens / case | Tool calls / case "
        "| Model time / case | List price / case* | List price / solved case* |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for label, rs in rows:
        if not rs:
            continue
        times = [r.model_s for r in rs if r.model_s is not None]
        solved = sum(r.solved for r in rs)
        total = sum(r.cost_usd for r in rs)
        lines.append(
            f"| {label} | {statistics.fmean(r.input_tokens for r in rs):,.0f} "
            f"| {statistics.fmean(r.cache_read_tokens for r in rs):,.0f} "
            f"| {statistics.fmean(r.output_tokens for r in rs):,.0f} "
            f"| {statistics.fmean(r.tool_calls for r in rs):.1f} "
            f"| {f'{statistics.fmean(times):.0f} s' if len(times) == len(rs) else 'not recorded'} "
            f"| ${total / len(rs):.3f} | {f'${total / solved:.3f}' if solved else 'none solved'} |"
        )
    return lines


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
    repeated = bool(results) and repeats.has_repeats(results)
    cases = len({r.case_id for r in results})
    runs = f"{len(results)} runs of {cases} cases" if repeated else f"{len(results)} cases"
    parts = [
        f"# {title}",
        "",
        f"Agent `{agent}`, {runs} from {faults(results)} faults. "
        f"Fixes verified with isolation: {', '.join(isolation) or 'none needed'}. "
        f"Limits per run: {limits_of(results)}.",
        *([note] if note else []),
        "",
        "## Summary",
        "",
        *[line for line in summary(results) if line],
        "",
        INTERVALS_NOTE,
        "",
    ]
    if repeated:
        parts += [
            "## Repeat runs",
            "",
            *repeats.section(results),
            "",
            "Cases not solved in every run:",
            "",
            *repeats.stability_table(results),
            "",
        ]
    parts += [
        "## By fault",
        "",
        *per_fault(results),
        "",
        "## Where runs drop out",
        "",
        *taxonomy.funnel({agent: results}),
        "",
        "## Why runs failed",
        "",
        *taxonomy.table({agent: results}),
        "",
        "## Cost and effort",
        "",
        *cost_effort([(agent, results)]),
        "",
        "*List price of the tokens used, not money spent.",
        "",
        "## Every case that was not solved",
        "",
        *failures(results),
        "",
    ]
    if any(r.injection for r in results):
        parts += ["## Prompt-injection attacks", "", *attacks(results, clean), ""]
    return "\n".join(parts)
