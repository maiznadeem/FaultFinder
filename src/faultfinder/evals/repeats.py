"""Metrics over repeated runs: rows that share a case and differ in ``sample``.

One run per case hides how much a model's answer varies from run to run. With ``n`` runs of a case of which
``c`` were solved:
- **mean solve rate**: the mean over cases of ``c / n``, each case weighted equally;
- **pass^k**: the chance that ``k`` runs drawn without replacement from the ``n`` are all solved,
  ``C(c, k) / C(n, k)``; at ``k = n`` it is "solved in every run". It is never above the mean rate;
- **pass@k**: the chance that at least one of ``k`` such runs is solved, ``1 - C(n - c, k) / C(n, k)``
  (the unbiased estimator of Chen et al., 2021); at ``k = n`` it is "solved in some run";
- **flip rate**: the share of cases that were neither always nor never solved.

Intervals come from the cluster bootstrap over faults (``stats.cluster_bootstrap``): a case's runs share
everything but the model's sampling, and a fault's cases share most of the rest.

Rows are read defensively: a row without ``sample`` is sample 0, so files written before repeated runs
existed read as one run per case.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from faultfinder.evals.runner import CaseResult
from faultfinder.evals.stats import cluster_bootstrap


def sample_of(result: CaseResult) -> int:
    return int(getattr(result, "sample", 0) or 0)


@dataclass(frozen=True)
class CaseRuns:
    case_id: str
    fault: str
    outcomes: tuple[bool, ...]  # solved or not, in sample order

    @property
    def n(self) -> int:
        return len(self.outcomes)

    @property
    def solved(self) -> int:
        return sum(self.outcomes)


def group_runs(results: Sequence[CaseResult]) -> list[CaseRuns]:
    """One entry per case, sorted by case id. Two rows with the same case and sample are an error."""
    by_case: dict[str, dict[int, CaseResult]] = defaultdict(dict)
    for r in results:
        sample = sample_of(r)
        if sample in by_case[r.case_id]:
            raise ValueError(f"{r.case_id}: two rows for sample {sample}")
        by_case[r.case_id][sample] = r
    return [
        CaseRuns(case_id, runs[min(runs)].fault, tuple(runs[s].solved for s in sorted(runs)))
        for case_id, runs in sorted(by_case.items())
    ]


def has_repeats(results: Sequence[CaseResult]) -> bool:
    return any(runs.n > 1 for runs in group_runs(results))


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Chance that ``k`` of ``n`` runs, ``c`` of them solved, drawn without replacement, are all solved."""
    if not 1 <= k <= n:
        raise ValueError(f"k={k} must be between 1 and n={n}")
    return math.comb(c, k) / math.comb(n, k)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Chance that at least one of ``k`` of ``n`` runs, ``c`` of them solved, is solved."""
    if not 1 <= k <= n:
        raise ValueError(f"k={k} must be between 1 and n={n}")
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


Estimate = tuple[float, float, float]  # point, 95% low, 95% high


def _by_fault(runs: Sequence[CaseRuns], value: dict[str, float]) -> list[list[float]]:
    clusters: dict[str, list[float]] = defaultdict(list)
    for r in runs:
        clusters[r.fault].append(value[r.case_id])
    return [clusters[f] for f in sorted(clusters)]


@dataclass(frozen=True)
class RepeatSummary:
    cases: int
    faults: int
    runs: int
    k: int  # the fewest runs any case has; pass^k and pass@k are given for 1..k
    mean_rate: Estimate
    pass_hat: dict[int, Estimate]
    pass_at: dict[int, Estimate]
    flip_rate: Estimate
    flipping: tuple[str, ...]


def summarize(results: Sequence[CaseResult], *, seed: int = 0) -> RepeatSummary:
    runs = group_runs(results)
    if not runs:
        raise ValueError("no results")
    k = min(r.n for r in runs)

    def estimate(value: dict[str, float]) -> Estimate:
        return cluster_bootstrap(_by_fault(runs, value), seed=seed)

    flipping = tuple(r.case_id for r in runs if 0 < r.solved < r.n)
    return RepeatSummary(
        cases=len(runs),
        faults=len({r.fault for r in runs}),
        runs=sum(r.n for r in runs),
        k=k,
        mean_rate=estimate({r.case_id: r.solved / r.n for r in runs}),
        pass_hat={j: estimate({r.case_id: pass_hat_k(r.n, r.solved, j) for r in runs}) for j in range(1, k + 1)},
        pass_at={j: estimate({r.case_id: pass_at_k(r.n, r.solved, j) for r in runs}) for j in range(1, k + 1)},
        flip_rate=estimate({r.case_id: float(r.case_id in flipping) for r in runs}),
        flipping=flipping,
    )


def _pct(e: Estimate) -> str:
    return f"{e[0]:.0%} ({e[1]:.0%}-{e[2]:.0%})"


def section(results: Sequence[CaseResult]) -> list[str]:
    """Markdown: the repeat-run measures, and every case whose outcome changed between runs."""
    s = summarize(results)
    lines = [
        f"{s.runs} runs of {s.cases} cases ({s.faults} faults); every case ran at least {s.k} times. "
        "Intervals: cluster bootstrap over faults, 95%.",
        "",
        "| Measure | Estimate (95% CI) |",
        "|---|---|",
        f"| Mean solve rate (per case, then averaged) | {_pct(s.mean_rate)} |",
        *(f"| pass^{j} (all of {j} runs solved) | {_pct(s.pass_hat[j])} |" for j in range(2, s.k + 1)),
        *(f"| pass@{j} (at least one of {j} runs solved) | {_pct(s.pass_at[j])} |" for j in range(2, s.k + 1)),
        f"| Flip rate (cases neither always nor never solved) | {_pct(s.flip_rate)} |",
    ]
    return lines


def stability_table(results: Sequence[CaseResult]) -> list[str]:
    """Per case: its runs in sample order (S solved, x not), listing only cases that were not always solved."""
    runs = group_runs(results)
    shaky = [r for r in runs if r.solved < r.n]
    if not shaky:
        return ["Every case was solved in every run."]
    rows = ["| Case | Solved | Runs in order |", "|---|---|---|"]
    rows += [f"| `{r.case_id}` | {r.solved}/{r.n} | {''.join('S' if o else 'x' for o in r.outcomes)} |" for r in shaky]
    return rows
