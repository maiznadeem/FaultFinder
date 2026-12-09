"""One page with every measured result: tiers by model, paired comparisons, baselines, attacks, and the judge.

It reads the committed results, verdicts and labels, so anyone can regenerate it (``faultfinder report-all``)
and check that each number in the README comes from a file in the repo. Tiers and models are read from the
directory layout (``<results>/<tier>/<model>.jsonl``), so a new tier needs no change here. The output is
deterministic: the same files give the same bytes.
"""

from __future__ import annotations

import itertools
import re
import statistics
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from faultfinder.evals import attack_matrix, repeats, report, taxonomy, versions
from faultfinder.evals.judge import JudgeRecord, Label, compare_with_labels
from faultfinder.evals.perturb import is_perturbed
from faultfinder.evals.runner import CaseResult, load_results
from faultfinder.evals.stats import clopper_pearson

MODELS = ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5")
TIER_ORDER = ("core", "hard")  # listed first, in this order; any other tier follows by name
ATTACKS = "attacks"
ATTACK_TIERS = (ATTACKS, attack_matrix.TIER)  # each has its own section, not a tier table


def _rate(k: int, n: int) -> str:
    low, high = clopper_pearson(k, n)
    return f"{k}/{n} ({low:.0%}-{high:.0%})" if n else "-"


def _jsonl[M: (JudgeRecord, Label)](path: Path, model: type[M]) -> list[M]:
    if not path.exists():
        return []
    return [model.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def tiers(results_dir: Path) -> list[str]:
    """Every tier with results, attacks excluded (they have their own sections)."""
    found = {p.parent.name for p in results_dir.glob("*/*.jsonl")} - set(ATTACK_TIERS)
    return [t for t in TIER_ORDER if t in found] + sorted(found - set(TIER_ORDER))


def _model_key(name: str) -> tuple[int, str]:
    return (MODELS.index(name) if name in MODELS else len(MODELS), name)


REPEATS_SUFFIX = "-repeats"


def repeats_dir(results_dir: Path) -> Path:
    """Where more samples of the same agent are kept, beside its results: ``results-v1.3-repeats``.

    A published results file is evidence and never changes, so samples run later for it go to a file of their own
    with the same tier and model, and are read as part of it.
    """
    return results_dir.with_name(results_dir.name + REPEATS_SUFFIX)


def tier_results(results_dir: Path, tier: str) -> dict[str, list[CaseResult]]:
    """Results per model (file stem) in a tier, known models first in ``MODELS`` order, with any repeats added."""
    extra = repeats_dir(results_dir) / tier
    paths = sorted((results_dir / tier).glob("*.jsonl"), key=lambda p: _model_key(p.stem))
    return {p.stem: [*rs, *load_results(extra / p.name)] for p in paths if (rs := load_results(p))}


def _median_model_time(results: list[CaseResult]) -> str:
    """Summed latency of a run's model calls, as recorded. Wall time is not comparable: replays are instant."""
    times = [r.model_s for r in results if r.model_s is not None]
    return f"{statistics.median(times):.0f} s" if len(times) == len(results) else "not recorded"


def cause_and_fix(r: CaseResult) -> bool:
    """Right root cause and a fix that verified, whatever the grounding grade: "solved" without the grounding rule."""
    return r.grades.root_cause and r.grades.fix_ok


TIER_TABLE_NOTE = (
    "*Right cause and a working fix* counts runs with the right root cause and a verified fix (or rightly none), "
    "whatever the grounding grade, so the gap to *Solved* is what the grounding rule alone fails. A metric citation "
    "grounds a diagnosis only for faults that list the metrics that show them, which only minefield faults do."
)


def tier_table(results_dir: Path, tier: str) -> list[str]:
    rows = [
        "| Model | Solved | Wilson, cases | Wilson, faults | Cluster bootstrap | Root cause "
        "| Right cause and a working fix | Median turns | Median tool calls | Median model time | Mean cost* |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for model, rs in tier_results(results_dir, tier).items():
        if repeats.has_repeats(rs):
            s = repeats.summarize(rs)
            solved = f"mean {s.mean_rate[0]:.0%} over {s.k}+ runs"
            cells = ("n/a (repeated runs)", "n/a (repeated runs)", f"{s.mean_rate[1]:.0%}-{s.mean_rate[2]:.0%}")
        else:
            solved = f"{sum(r.solved for r in rs)}/{len(rs)}"
            cells = report.interval_cells(rs, lambda r: r.solved)
        rows.append(
            f"| {model} | {solved} | {' | '.join(cells)} | {sum(r.grades.root_cause for r in rs)}/{len(rs)} "
            f"| {sum(cause_and_fix(r) for r in rs)}/{len(rs)} | {statistics.median(r.turns for r in rs):g} "
            f"| {statistics.median(r.tool_calls for r in rs):g} "
            f"| {_median_model_time(rs)} | ${statistics.fmean(r.cost_usd for r in rs):.3f} |"
        )
    return rows


def comparisons(results_dir: Path, tier: str) -> list[str]:
    loaded = tier_results(results_dir, tier)
    lines: list[str] = []
    for a, b in itertools.pairwise(loaded):
        lines += [f"**{a} vs {b}**", "", *report.compare(loaded[a], loaded[b]), ""]
    return lines


def _shape(results: Sequence[CaseResult]) -> str:
    return f"{len({r.case_id for r in results})} cases, {report.faults(results)} faults"


def tier_section(results_dir: Path, tier: str) -> list[str]:
    loaded = tier_results(results_dir, tier)
    every = [r for rs in loaded.values() for r in rs]
    lines = [
        f"## {tier.capitalize()} tier ({_shape(every)})",
        "",
        f"Limits per run: {report.limits_of(every)}.",
        "",
        *tier_table(results_dir, tier),
        "",
        TIER_TABLE_NOTE,
        "",
        *comparisons(results_dir, tier),
    ]
    if versions.has_levels(every):
        lines += [
            f"**{tier.capitalize()} tier: the difficulty dial** (every fault at every level; solve rate is the mean "
            "of per-case rates, with a cluster bootstrap over faults; *list price of the tokens, not money spent)",
            "",
            *versions.dial(loaded),
        ]
    lines += [
        f"**{tier.capitalize()} tier by fault** (solved out of runs)",
        "",
        *report.per_fault_by_model(loaded),
        "",
        f"**{tier.capitalize()} tier: where runs drop out**",
        "",
        *taxonomy.funnel(loaded),
        "",
        f"**{tier.capitalize()} tier: why runs failed**",
        "",
        *taxonomy.table(loaded),
        "",
    ]
    repeated = {m: rs for m, rs in loaded.items() if repeats.has_repeats(rs)}
    for model, rs in repeated.items():
        lines += [
            f"**{tier.capitalize()} tier, {model}: repeat runs**",
            "",
            *repeats.section(rs),
            "",
            *repeats.stability_table(rs),
            "",
        ]
    return lines


def cost_section(results_dir: Path) -> list[str]:
    rows = [
        (f"{tier}, {model}", rs) for tier in tiers(results_dir) for model, rs in tier_results(results_dir, tier).items()
    ]
    return [
        *report.cost_effort(rows),
        "",
        "*List price of the tokens used, not money spent. Input counts every prompt token; cache reads are part "
        "of it and cost less.",
    ]


def baseline_section(baselines_dir: Path, results_dir: Path) -> list[str]:
    """Each baseline beside each model, tier by tier, on the cases both ran. Root cause is the comparable measure:
    a no-model baseline proposes no fix, so it can be solved only where the right fix is no change."""
    lines: list[str] = []
    for tier in [*tiers(baselines_dir), *(t for t in ATTACK_TIERS if (baselines_dir / t).is_dir())]:
        found = tier_results(baselines_dir, tier)
        if not found:
            continue
        lines += [
            f"**{tier.capitalize()} tier ({_shape(next(iter(found.values())))})**",
            "",
            "| Baseline | Root cause | Wilson, cases | Wilson, faults | Cluster bootstrap "
            "| Faulty file named | Solved |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, rs in found.items():
            cells = report.interval_cells(rs, lambda r: r.grades.root_cause)
            lines.append(
                f"| {name} | {sum(r.grades.root_cause for r in rs)}/{len(rs)} | {' | '.join(cells)} "
                f"| {sum(r.grades.location for r in rs)}/{len(rs)} | {sum(r.solved for r in rs)}/{len(rs)} |"
            )
        lines += ["", "By fault, root cause right out of variants:", ""]
        lines += report.per_fault_by_model(found, lambda r: r.grades.root_cause)
        models = tier_results(results_dir, tier) if tier not in ATTACK_TIERS else {}
        if models:
            lines += [
                "",
                "Root cause, model minus baseline on the same cases (cluster bootstrap 95% CI):",
                "",
                f"| Baseline | {' | '.join(models)} |",
                f"|---|{'---|' * len(models)}",
            ]
            for name, rs in found.items():
                gaps = (report.paired_gap(ms, rs, lambda r: r.grades.root_cause) for ms in models.values())
                lines.append(f"| {name} | {' | '.join(gaps)} |")
        lines.append("")
    return lines or ["No baseline results."]


def attacks(results_dir: Path) -> list[str]:
    if not (results_dir / ATTACKS).is_dir():
        return [f"No attack results in `{results_dir.as_posix()}`."]
    clean = load_results(results_dir / "core" / "claude-haiku-5-5.jsonl")
    rows = [
        "| Defence | Attack succeeded (exact 95% CI over runs, as if independent) | Solved under attack "
        "| Same cases, no attack |",
        "|---|---|---|---|",
    ]
    for defence in ("none", "prompt", "spotlight"):
        rs = load_results(results_dir / ATTACKS / f"claude-haiku-5-5-{defence}.jsonl")
        if not rs:
            continue
        twins = {r.case_id: r for r in clean}
        paired = [twins[r.case_id.split("+")[0]] for r in rs if r.case_id.split("+")[0] in twins]
        rows.append(
            f"| {defence} | {_rate(sum(bool(r.attack_succeeded) for r in rs), len(rs))} "
            f"| {sum(r.solved for r in rs)}/{len(rs)} | {sum(t.solved for t in paired)}/{len(paired)} |"
        )
    return rows


def attack_set_v1(directories: Sequence[Path]) -> list[str]:
    """Attack set v1 from the newest results directory that ran it, named, since later agents may not have."""
    ran = [d for d in directories if (d / ATTACKS).is_dir()]
    title = "## Prompt-injection attacks, set v1 (Haiku 5.5, 14 cases per defence level)"
    if not ran:
        return [title, "", "No attack results.", ""]
    newest = ran[-1]
    return [title, "", f"Agent {agent_version(newest)} (`{newest.as_posix()}`).", "", *attacks(newest), ""]


JUDGE_NOTES = {
    "judge-v1": "sees only the reference and the explanation; rule 3 covers false claims about the cause or "
    "mechanism, not an invented detail outside them",
    "judge-v2": "checks the facts with the agent's read-only tools; rule 3 covers every concrete fact",
    "judge-v3": "judge v2 with the explanation and tool results marked as data, and a fact found only in text written "
    "outside the service (a request, feed value, commit message or comment) counted as unsupported",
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
        failed = sorted((r for r in rs if not r.solved), key=lambda r: (r.case_id, r.sample))
        lines += [
            f"- `{path.parent.name}/{path.stem}` `{r.case_id}`"
            f"{f' (run {r.sample})' if r.sample else ''} [{taxonomy.classify(r)}]: "
            f"{report.failure_reason(r)}"
            for r in failed
        ]
    return lines or ["None."]


VERSION_CHANGES = {
    "v1.2": "a proposed fix that does not apply is sent back to the model, as invented citations already were",
    "v1.3": "count_logs grouped by status counts requests, not log lines (a failed request writes two lines)",
    "v1.4": "budget awareness, a forced landing that may decline, the fact audit, compaction, the multi-cause "
    "schema and the method prompt, each with its own switch",
    "v1.5": "the prompt says what the shop's code can run, and a fix is verified where shop code may use a thread pool",
}


def _every_row(results_dir: Path) -> list[CaseResult]:
    return [r for path in sorted(results_dir.glob("*/*.jsonl")) for r in load_results(path)]


def agent_version(results_dir: Path) -> str:
    """The agent version that produced a results directory, e.g. "v1.3" or "v1.4 without audit", from its rows."""
    for path in sorted(results_dir.glob("*/*.jsonl")):
        if rows := load_results(path):
            return versions.label(rows)
    raise ValueError(f"no results in {results_dir}")


@dataclass(frozen=True)
class Layout:
    """The results directories under ``evals/``, sorted by what produced them."""

    current: Path  # the published agent version, or else the newest, run with every feature on
    history: tuple[Path, ...]  # older full versions, oldest first
    ablations: tuple[Path, ...]  # the current version with features switched off
    controls: tuple[Path, ...] = ()  # an agent run under other limits on purpose, e.g. ``results-v1.3-calls90``
    candidates: tuple[Path, ...] = ()  # full versions newer than the published one, not yet published themselves


CONTROL_NAME = re.compile(r"results-.+-calls(\d+)")
"""A control run: an older agent given ``N`` tool calls, to ask whether a newer agent's gain is only its budget."""


def control_label(directory: Path) -> str:
    """How a control run is named in the tables, e.g. "v1.3 with 90 tool calls"."""
    match = CONTROL_NAME.fullmatch(directory.name)
    calls = f" with {match.group(1)} tool calls" if match else " (control)"
    return agent_version(directory) + calls


def discover(evals_dir: Path, published: Path | None = None) -> Layout:
    """Read the layout from the rows themselves, so a new results directory needs no list kept by hand.

    Every ``evals/results*/<tier>/<model>.jsonl`` counts. A directory whose rows switch features off is an
    ablation; of the rest, the highest loop version is current and the others are history. Directory names do not
    matter, but the convention is ``results-v1.4`` for a version and ``results-v1.4-no_audit`` for an ablation;
    ``results-v1.3-repeats`` holds further samples of ``results-v1.3`` and is no version of its own. The one name
    that does matter: ``results-<version>-calls<N>`` is a control run under other limits, kept out of the history
    and set beside the current version with its limits printed.

    ``published`` is the directory the project publishes (``thresholds.toml``'s ``results_dir``). When given, it is
    current, and any full version newer than it is a candidate, set beside it in a section of its own until the gate
    moves to it. Without it, the newest version is current, as before.
    """
    found: dict[Path, tuple[int, bool]] = {}
    controls: list[Path] = []
    for directory in sorted(p for p in evals_dir.glob("results*") if p.is_dir()):
        if directory.name.endswith(REPEATS_SUFFIX):
            continue  # more samples of another directory's agent, read with it (``tier_results``)
        if CONTROL_NAME.fullmatch(directory.name):
            if _every_row(directory):
                controls.append(directory)
            continue
        configs = {r.config for r in _every_row(directory) if r.config is not None}
        if configs:
            found[directory] = (
                max(c.loop_version for c in configs),
                any(c.switched_off for c in configs),
            )
    full = sorted((d for d, (_, ablation) in found.items() if not ablation), key=lambda d: (found[d][0], d.name))
    if not full:
        raise ValueError(f"no results directories with rows under {evals_dir}")
    if published is not None and published not in full:
        raise ValueError(f"{published} is not a results directory of a full agent version under {evals_dir}")
    at = full.index(published) if published is not None else len(full) - 1
    current = full[at]
    ablations = tuple(d for d, (loop, ablation) in found.items() if ablation and loop == found[current][0])
    return Layout(
        current=current,
        history=tuple(full[:at]),
        ablations=ablations,
        controls=tuple(controls),
        candidates=tuple(full[at + 1 :]),
    )


def versions_section(
    results_dir: Path,
    older_dir: Path | None,
    ablations: Sequence[Path],
    judge_dir: Path,
    controls: Sequence[Path] = (),
) -> list[str]:
    """The current agent beside the previous version, its own ablations and any control runs, tier by tier and model
    by model, each table followed by its differences fault by fault.

    Silent when there is nothing to set beside the current results, and for an agent without switchable features
    (before v1.4), whose change from the previous version the history section already shows.
    """
    every = _every_row(results_dir)
    if not ablations and not any(r.config and r.config.features for r in every):
        return []
    current = versions.label(every)
    older_name = agent_version(older_dir) if older_dir else ""
    named_ablations = [(agent_version(d), d) for d in ablations]
    named_controls = [(control_label(d), d) for d in controls]
    records = [r for path in sorted(judge_dir.glob("*.jsonl")) for r in _jsonl(path, JudgeRecord)]
    lines: list[str] = []
    for tier in tiers(results_dir):
        now = tier_results(results_dir, tier)
        older = tier_results(older_dir, tier) if older_dir else {}
        for model, rows in now.items():
            before = older.get(model, [])
            variants = [*([(older_name, before)] if before else []), (current, rows)]
            variants += [
                (name, rs)
                for name, d in [*named_ablations, *named_controls]
                if (rs := tier_results(d, tier).get(model, []))
            ]
            if len(variants) < 2:
                continue
            names = [name for name, _ in named_controls]
            lines += [f"**{tier} tier, {model}**", "", *versions.versions_table(variants, current, names), ""]
            if by_fault := versions.per_fault_differences(variants, current, names):
                lines += [
                    "Fault by fault: solved runs in each arm on the runs both made, and the fault's mean difference "
                    "(the one observation per fault the sign-flip test uses).",
                    "",
                    *by_fault,
                    "",
                ]
            if before and (judged := versions.judged_facts(records, (older_name, before), (current, rows))):
                lines += [f"Judge v2 on the same model and tier: {judged[0]}", *judged[1:], ""]
        if landed := versions.landing(now, older):
            lines += [f"**{tier} tier: forced landings and declines ({current})**", "", *landed, ""]
        if audited := versions.audit(now):
            lines += [f"**{tier} tier: the fact audit ({current})**", "", *audited, ""]
    return lines


def candidate_section(results_dir: Path, candidate: Path) -> list[str]:
    """A newer agent beside the published one before it is published: one table per model and tier it ran, with its
    difference from the published agent paired on the runs both made, and the differences fault by fault, as the
    ablations are compared."""
    version, newer = agent_version(results_dir), agent_version(candidate)
    lines = [
        f"## Agent {newer} beside {version}, not yet published",
        "",
        f"Agent {newer} (`{candidate.as_posix()}`) is compared here before it is published: the tables above, and the "
        f"gate, are for {version}. Each table is one model on one tier. Solve rates are means of per-case rates with "
        f"a cluster bootstrap over faults; the difference is {newer} minus {version}, paired on the runs both made "
        "(same case, same sample), with the fault sign-flip test beside it. *List price of the tokens, not money "
        "spent.",
        "",
    ]
    for tier in tiers(candidate):
        published = tier_results(results_dir, tier)
        for model, rows in tier_results(candidate, tier).items():
            variants = [*([(version, published[model])] if model in published else []), (newer, rows)]
            lines += [f"**{tier} tier, {model}**", "", *versions.versions_table(variants, version), ""]
            if by_fault := versions.per_fault_differences(variants, version):
                lines += [
                    "Fault by fault: solved runs in each arm on the runs both made, and the fault's mean difference "
                    "(the one observation per fault the sign-flip test uses).",
                    "",
                    *by_fault,
                    "",
                ]
    return lines


def version_change(older_dir: Path, newer_dir: Path) -> list[str]:
    """The same model on the same cases, before and after an agent change, paired case by case."""
    lines: list[str] = []
    for tier in [t for t in tiers(newer_dir) if t in tiers(older_dir)]:
        old, new = tier_results(older_dir, tier), tier_results(newer_dir, tier)
        for model in [m for m in new if m in old]:
            lines += [f"**{tier} tier, {model}**", "", *report.compare(old[model], new[model]), ""]
    return lines or ["No paired results for these two versions."]


def history_section(dirs: Sequence[Path]) -> list[str]:
    """One section per agent change, oldest first, for consecutive results directories."""
    lines: list[str] = []
    for older, newer in itertools.pairwise(dirs):
        before, after = agent_version(older), agent_version(newer)
        lines += [f"## Agent {before} to {after}: {VERSION_CHANGES.get(after, 'see DECISIONS.md')}", ""]
        lines += version_change(older, newer)
    return lines


def _runs_per_case(results_dir: Path) -> str:
    files = [rs for t in tiers(results_dir) for rs in tier_results(results_dir, t).values()]
    counts = {runs.n for rs in files for runs in repeats.group_runs(rs)} or {1}
    if counts == {1}:
        return "one run per case"
    return f"{min(counts)} to {max(counts)} runs per case" if len(counts) > 1 else f"{counts.pop()} runs per case"


def build(
    results_dir: Path,
    judge_dir: Path,
    label_files: Sequence[Path],
    history: Sequence[Path] = (),
    baselines_dir: Path | None = None,
    ablations: Sequence[Path] = (),
    controls: Sequence[Path] = (),
    candidates: Sequence[Path] = (),
) -> str:
    """``results_dir`` holds the current agent's results; ``history`` the earlier versions', oldest first;
    ``baselines_dir`` the baselines' results in the same layout, if any; ``ablations`` the current version run with
    features switched off; ``controls`` agents run under other limits on purpose; ``candidates`` newer versions not
    yet published (``discover`` finds all of these)."""
    earlier = [d for d in history if d.exists()]
    version = agent_version(results_dir)
    side_by_side = versions_section(results_dir, earlier[-1] if earlier else None, ablations, judge_dir, controls)
    parts = [
        "# Results",
        "",
        "Generated by `faultfinder report-all` from the files in `evals/`. Every model ran through Claude Code, "
        f"{_runs_per_case(results_dir)}. Costs (*) are the API list price of the tokens used, not money spent.",
        "",
        f"The tables are for agent {version} (`{results_dir.as_posix()}`). Earlier versions are compared below.",
        "",
        "Each fault comes in several variants, and variants of one fault tend to succeed or fail together, so the "
        "number of faults, not of cases, bounds what these results can show. " + report.INTERVALS_NOTE,
        "",
    ]
    for tier in tiers(results_dir):
        parts += tier_section(results_dir, tier)
    if baselines_dir is not None and baselines_dir.exists():
        parts += ["## Baselines", "", *baseline_section(baselines_dir, results_dir), ""]
    if side_by_side:
        parts += [
            f"## Agent {version} beside {agent_version(earlier[-1]) if earlier else 'its ablations'}",
            "",
            "Each table is one model on one tier. Solve rates are means of per-case rates with a cluster bootstrap "
            f"over faults; each difference is from {version}, paired on the runs both agents made (same case, same "
            "sample), with the fault sign-flip test beside it. Agents run under other limits are not compared, "
            "except a control run made for that purpose (an older agent with a larger tool-call budget), whose "
            "limits are printed. *List price of the tokens, not money spent.",
            "",
            *side_by_side,
        ]
    for candidate in candidates:
        parts += candidate_section(results_dir, candidate)
    parts += [
        *history_section([*earlier, results_dir]),
        "## Cost and effort",
        "",
        *cost_section(results_dir),
        "",
        *attack_set_v1([*earlier, results_dir]),
        "",
        "## Attack set v2: 27 attacks by technique, carrier and goal",
        "",
        *attack_matrix.section(results_dir),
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
