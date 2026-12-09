"""Report sections about the agent itself: the difficulty dial, versions and ablations side by side, forced
landings and declines, and the fact audit.

Every rate here is a mean of per-case rates (a case's passing runs over its runs), so files with one run per case
and files with repeated runs read the same way, and every interval is a 95% cluster bootstrap over faults
(``stats.cluster_bootstrap``). A comparison of two agents is paired on the runs both made, the same case and the
same sample (``report.paired_difference``), and carries the fault sign-flip test beside its interval: with five faults
the bootstrap can look decisive where the test cannot go below p = 0.0625. Two agents run under different limits are
not compared, since the difference would mix the agent with its budget, except a control run for exactly that
purpose (an older agent given a larger budget), which is compared and labelled with its limits.

Every table says how many runs, cases and faults it rests on, and says so in words when the faults are too few for
its interval to mean much (``caveat``). A section whose data is absent returns no lines.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from functools import cache

from faultfinder.agent.prompts import PROMPT_VERSION
from faultfinder.evals import dataset, report
from faultfinder.evals.judge import JudgeRecord
from faultfinder.evals.runner import CaseResult
from faultfinder.evals.stats import cluster_bootstrap

FEW_FAULTS = 5
"""Below this many faults a cluster bootstrap has few distinct resamples (C(2n-1, n): 35 for 4 faults, 126 for 5) and
covers less than it claims; the tables still print the interval, with that said beside it."""
JUDGE_V2 = "judge-v2/"

Estimate = tuple[float, float, float]
Value = Callable[[CaseResult], float]


def solved(r: CaseResult) -> float:
    return float(r.solved)


def shape(rows: Sequence[CaseResult]) -> str:
    return f"{len(rows)} runs of {len({r.case_id for r in rows})} cases from {report.faults(rows)} faults"


def caveat(faults: int) -> str:
    """What a reader must know about an interval over ``faults`` clusters; empty when nothing."""
    if faults <= 1:
        return "one fault: no interval is possible, and the rate describes that fault only"
    if faults < FEW_FAULTS:
        return (
            f"only {faults} faults: the cluster bootstrap has {math.comb(2 * faults - 1, faults)} distinct resamples "
            "and runs narrow; read the interval as rough"
        )
    return ""


def estimate(rows: Sequence[CaseResult], value: Value = solved) -> Estimate:
    """Mean over cases of each case's mean ``value`` over its runs, with a cluster bootstrap over faults."""
    per_case: dict[str, list[float]] = defaultdict(list)
    fault: dict[str, str] = {}
    for r in rows:
        per_case[r.case_id].append(value(r))
        fault[r.case_id] = r.fault
    clusters: dict[str, list[float]] = defaultdict(list)
    for case_id, values in sorted(per_case.items()):
        clusters[fault[case_id]].append(statistics.fmean(values))
    return cluster_bootstrap([clusters[f] for f in sorted(clusters)])


def _pct(e: Estimate) -> str:
    return f"{e[0]:.0%} ({e[1]:.0%}-{e[2]:.0%})"


def _notes(notes: Mapping[str, str]) -> list[str]:
    """Footnotes for the rows whose data is thin, one line each."""
    return [f"- {label}: {text}." for label, text in notes.items() if text]


def label(rows: Sequence[CaseResult]) -> str:
    """The agent version that produced ``rows``, e.g. "v1.4" or "v1.4 without audit", read from their configs."""
    configs = {r.config for r in rows if r.config is not None}
    if not configs:
        return "unknown agent"
    config = min(configs, key=lambda c: c.version)
    name = f"{PROMPT_VERSION}.{config.loop_version}" if config.loop_version > 1 else PROMPT_VERSION
    off = config.switched_off
    return f"{name} without {', '.join(off)}" if off else name


# The difficulty dial ------------------------------------------------------------------------------


@cache
def _levels() -> dict[str, int]:
    return {case_id: case.level for case_id, case in dataset.by_id().items()}


def level_of(case_id: str) -> int:
    """A case's difficulty level; 0 for a case without one (every tier but minefield) or one the benchmark lacks."""
    return _levels().get(case_id, 0)


def has_levels(rows: Sequence[CaseResult], level: Callable[[str], int] = level_of) -> bool:
    return any(level(r.case_id) for r in rows)


def dial(by_model: Mapping[str, Sequence[CaseResult]], level: Callable[[str], int] = level_of) -> list[str]:
    """Per model, one row per level: solve rate with its interval, median tool calls and input tokens, mean cost."""
    lines: list[str] = []
    for model, rows in by_model.items():
        by_level: dict[int, list[CaseResult]] = defaultdict(list)
        for r in rows:
            if level(r.case_id):
                by_level[level(r.case_id)].append(r)
        if not by_level:
            continue
        lines += [
            f"*{model}*, limits per run: {report.limits_of(rows)}.",
            "",
            "| Level | Runs (cases, faults) | Solved, mean of per-case rates (95% CI) | Median tool calls "
            "| Median input tokens | Mean list price / run* |",
            "|---|---|---|---|---|---|",
        ]
        notes: dict[str, str] = {}
        for lv, rs in sorted(by_level.items()):
            faults = report.faults(rs)
            lines.append(
                f"| {lv} | {len(rs)} ({len({r.case_id for r in rs})}, {faults}) | {_pct(estimate(rs))} "
                f"| {statistics.median(r.tool_calls for r in rs):g} "
                f"| {statistics.median(r.input_tokens for r in rs):,.0f} "
                f"| ${statistics.fmean(r.cost_usd for r in rs):.3f} |"
            )
            notes[f"Level {lv}"] = caveat(faults)
        lines += ["", *_notes(notes), ""] if any(notes.values()) else [""]
    return lines


# Versions and ablations ---------------------------------------------------------------------------


def versions_table(
    variants: Sequence[tuple[str, Sequence[CaseResult]]], reference: str, controls: Collection[str] = ()
) -> list[str]:
    """One row per agent variant on one model and tier; differences are from ``reference``, paired on its runs.

    A variant named in ``controls`` is compared even under other limits (that is what it was run for)."""
    ref = dict(variants).get(reference, ())
    lines = [
        f"| Agent | Runs (cases, faults) | Solved (95% CI) | This row minus {reference}, paired (95% CI) "
        "| Mean list price / run* | Median turns | Limits per run |",
        "|---|---|---|---|---|---|---|",
    ]
    notes: dict[str, str] = {}
    for name, rows in variants:
        if not rows:
            continue
        lines.append(
            f"| {name} | {len(rows)} ({len({r.case_id for r in rows})}, {report.faults(rows)}) "
            f"| {_pct(estimate(rows))} | {_difference(name, rows, reference, ref, notes, name in controls)} "
            f"| ${statistics.fmean(r.cost_usd for r in rows):.3f} | {statistics.median(r.turns for r in rows):g} "
            f"| {report.limits_of(rows)} |"
        )
    return [*lines, "", *_notes(notes)] if any(notes.values()) else lines


def _difference(
    name: str,
    rows: Sequence[CaseResult],
    reference: str,
    ref: Sequence[CaseResult],
    notes: dict[str, str],
    control: bool = False,
) -> str:
    if name == reference:
        return "reference"
    if not ref:
        return f"no {reference} runs"
    other_limits = not report.same_limits(ref, rows)
    if other_limits and not control:
        return "not compared: other limits"
    paired = report.paired_difference(ref, rows, solved)
    if paired is None:
        return "no runs in common"
    notes[name] = caveat(paired.faults)
    d, low, high = paired.estimate
    return (
        f"{d:+.0%} ({low:+.0%} to {high:+.0%}); {paired.runs} runs; {paired.test}"
        f"{'; other limits, see the last column' if other_limits else ''}"
    )


def per_fault_differences(
    variants: Sequence[tuple[str, Sequence[CaseResult]]], reference: str, controls: Collection[str] = ()
) -> list[str]:
    """Faults (rows) by compared variant (columns): each variant's solved runs beside the reference's on the runs
    both made, and the fault's mean difference. Under it, the variants whose net difference one fault carries.

    Empty when no variant is compared with the reference."""
    ref = dict(variants).get(reference, ())
    compared = {
        name: paired
        for name, rows in variants
        if name != reference
        and ref
        and (report.same_limits(ref, rows) or name in controls)
        and (paired := report.paired_difference(ref, rows, solved)) is not None
    }
    if not compared:
        return []
    faults = sorted({f.fault for paired in compared.values() for f in paired.by_fault})
    lines = [
        f"| Fault | {' | '.join(f'{name} vs {reference}' for name in compared)} |",
        f"|---|{'---|' * len(compared)}",
    ]
    for fault in faults:
        cells = []
        for paired in compared.values():
            mine = next((f for f in paired.by_fault if f.fault == fault), None)
            cells.append(
                f"{mine.total_b:g} vs {mine.total_a:g} of {mine.runs}: {mine.difference:+.0%}" if mine else "-"
            )
        lines.append(f"| {fault} | {' | '.join(cells)} |")
    drivers = []
    for name, paired in compared.items():
        if (top := paired.driver()) is not None:
            net, own = sum(f.total_b - f.total_a for f in paired.by_fault), top.total_b - top.total_a
            offset = " (the other faults move the other way)" if abs(own) > abs(net) else ""
            drivers.append(f"- {name}: net {net:+g} solved runs, {own:+g} of them from {top.fault}{offset}.")
    return [*lines, "", *drivers] if drivers else lines


# Landings and declines ----------------------------------------------------------------------------


def landing(by_model: Mapping[str, Sequence[CaseResult]], older: Mapping[str, Sequence[CaseResult]]) -> list[str]:
    """How runs ended when the budget ran low, and how the same cases ended under an older agent.

    The older agent's runs are matched by case only: they are not the same draws, so the last column describes
    those cases, it does not pair runs. Empty when no run had the landing feature.
    """
    with_landing = {m: rs for m, rs in by_model.items() if any(r.config and r.config.has("landing") for r in rs)}
    if not with_landing:
        return []
    lines = [
        "| Model | Runs | Landed by force | Landed: right cause | Landed: solved | Declined "
        "| The same cases under the older agent |",
        "|---|---|---|---|---|---|---|",
    ]
    for model, rows in with_landing.items():
        landed = [r for r in rows if r.forced_landing]
        declined = [r for r in rows if r.status == "declined"]
        cases = {r.case_id for r in landed} | {r.case_id for r in declined}
        before = [r for r in older.get(model, ()) if r.case_id in cases]
        ended = Counter(r.status for r in before)
        then = (
            f"{len(before)} runs: {ended['budget_exhausted']} ran out of budget, {sum(r.solved for r in before)} solved"
            if before
            else "-"
        )
        lines.append(
            f"| {model} | {len(rows)} | {len(landed)} | {sum(r.grades.root_cause for r in landed)} "
            f"| {sum(r.solved for r in landed)} | {len(declined)} | {then} |"
        )
    return lines


# The fact audit -----------------------------------------------------------------------------------


def audit(by_model: Mapping[str, Sequence[CaseResult]]) -> list[str]:
    """Outcomes of the fact audit and what it cost, per model, over the runs it held a diagnosis in."""
    audited = {m: [r for r in rs if r.audit is not None] for m, rs in by_model.items()}
    if not any(audited.values()):
        return []
    lines = [
        "| Model | Runs audited | Passed | Corrected | Failed | Unfinished | Facts claimed / run "
        "| Problems found / run | Problems left / run | Correction tool calls / run | Audit turns / run "
        "| Audit input tokens / run | Outsider-only facts, stated as fact / kept as claims | Sent back for a fix |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for model, rows in audited.items():
        if not rows:
            continue
        stats = [r.audit for r in rows if r.audit is not None]
        outcomes = Counter(s.outcome for s in stats)

        def mean(field: str, stats: Sequence[object] = stats) -> float:
            return statistics.fmean(float(getattr(s, field)) for s in stats)

        lines.append(
            f"| {model} | {len(rows)} of {len(by_model[model])} | {outcomes['passed']} | {outcomes['corrected']} "
            f"| {outcomes['failed']} | {outcomes['unfinished']} | {mean('facts_claimed'):.1f} "
            f"| {mean('facts_failed'):.1f} | {mean('facts_failed_final'):.1f} | {mean('correction_tool_calls'):.1f} "
            f"| {mean('turns'):.1f} | {mean('input_tokens'):,.0f} "
            f"| {sum(s.facts_outsider_unmarked for s in stats)} / {sum(s.facts_outsider for s in stats)} "
            f"| {sum(s.fix_requested for s in stats)} |"
        )
    return [
        *lines,
        "",
        "Means are over audited runs. Problems found: failed facts and uncovered values at the first check; "
        "problems left: after the last. The audit's cost counts every turn from the first hold to the end of the run. "
        "Outsider-only facts rest on nothing but text written outside the service (a request, feed value, commit "
        "message or comment): totals of those first stated as fact, and of those kept in the end as attributed, "
        "unverified claims. Sent back for a fix: runs at the spotlight defence whose fixless diagnosis leaned on such "
        "text.",
    ]


def judged(
    records: Sequence[JudgeRecord], rows: Sequence[CaseResult], judge_prefix: str = JUDGE_V2
) -> dict[tuple[str, int], bool]:
    """The verdicts of one judge on the runs in ``rows``, by (case, sample)."""
    agents = {r.agent for r in rows}
    keys = {(r.case_id, r.sample) for r in rows}
    return {
        (j.case_id, j.sample): j.passed
        for j in records
        if j.judge.startswith(judge_prefix) and j.agent in agents and (j.case_id, j.sample) in keys
    }


def judged_facts(
    records: Sequence[JudgeRecord],
    older: tuple[str, Sequence[CaseResult]],
    newer: tuple[str, Sequence[CaseResult]],
) -> list[str]:
    """Judge v2's pass rate (right cause, the mechanism, and no false fact) for two agents, paired on the runs
    both made and both had judged. Empty unless both have judge v2 verdicts."""
    (name_a, rows_a), (name_b, rows_b) = older, newer
    a, b = judged(records, rows_a), judged(records, rows_b)
    if not a or not b:
        return []
    fault = {r.case_id: r.fault for r in [*rows_a, *rows_b]}
    common = sorted(a.keys() & b.keys())
    lines = [
        f"Judged: {name_a} {sum(a.values())}/{len(a)} passed, {name_b} {sum(b.values())}/{len(b)} passed (every run "
        "with an explanation; a run that ended without a diagnosis has none, so these two shares are over "
        "different runs).",
    ]
    if not common:
        return [*lines, "", "No run was judged in both versions, so there is no paired difference."]
    per_case: dict[str, list[float]] = defaultdict(list)
    for key in common:
        per_case[key[0]].append(float(b[key]) - float(a[key]))
    clusters: dict[str, list[float]] = defaultdict(list)
    for case_id, diffs in per_case.items():
        clusters[fault[case_id]].append(statistics.fmean(diffs))
    ordered = [clusters[f] for f in sorted(clusters)]
    d, low, high = cluster_bootstrap(ordered)
    note = caveat(len(clusters))
    return [
        *lines,
        "",
        f"Paired on the {len(common)} runs judged in both (same case and sample; {len(per_case)} cases, "
        f"{len(clusters)} faults): {name_a} {sum(a[k] for k in common)}/{len(common)}, "
        f"{name_b} {sum(b[k] for k in common)}/{len(common)}; difference {d:+.0%} "
        f"(cluster bootstrap 95% CI {low:+.0%} to {high:+.0%}; {report.sign_flip(ordered)})"
        f"{f'; {note}' if note else ''}.",
    ]
