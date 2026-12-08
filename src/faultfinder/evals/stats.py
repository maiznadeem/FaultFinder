"""Small-sample statistics for evaluation reports, written out so every number can be checked by hand.

The benchmark's cases are not independent: each fault comes in several variants (different seeds, nearby
commits, background noise), and a model that understands a fault tends to solve all of its variants. So
there are two sample sizes, the cases and the faults, and every interval here says which one it assumes.

- ``wilson``: a 95% interval for a rate that assumes the cases are independent draws. With clustered
  cases it is too narrow. Unlike the normal approximation it behaves at 0/n and n/n.
- ``wilson_rate``: the same interval for a rate observed on ``n`` units. Called with the number of faults
  it is the worst case for clustering: every variant of a fault has the same outcome, so a fault is one
  observation (a design effect equal to the variants per fault).
- ``cluster_bootstrap``: a 95% percentile interval for a mean, resampling whole faults with replacement
  and keeping every case of each drawn fault. It uses the clustering the data shows instead of assuming
  none or the worst. Its limits: with few faults it has few distinct resamples (4 faults allow 35) and
  tends to undercover; with one fault, or when every case has the same outcome, the interval collapses to
  the point. A 100%-100% interval is the method running out of information, not a claim of certainty,
  which is why the reports print it beside the Wilson intervals.
- ``mcnemar``: for comparing two agents on the same cases, only the cases where they disagree carry
  information; the exact two-sided binomial test on those counts. It assumes the discordant cases are
  independent, so with clustered cases its p-value is too small; read it beside the paired cluster
  bootstrap of the difference.
- ``paired_bootstrap``: an interval for the mean per-case difference of a continuous measure (cost,
  turns), resampling cases with a fixed seed so the report is reproducible. It assumes independent cases.

Every bootstrap is seeded, so the same inputs give the same interval.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

ROUNDS = 10_000


def wilson_rate(rate: float, n: float, z: float = 1.96) -> tuple[float, float]:
    """Wilson interval for a proportion ``rate`` observed on ``n`` units (``n`` need not be whole)."""
    if n <= 0:
        return (0.0, 1.0)
    denom = 1 + z * z / n
    centre = (rate + z * z / (2 * n)) / denom
    half = z * math.sqrt(max(0.0, rate * (1 - rate)) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    return wilson_rate(successes / n, n, z) if n else (0.0, 1.0)


def mcnemar(only_a: int, only_b: int) -> float:
    """Exact two-sided p-value that two agents are equally good, given their discordant cases."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2**n)
    return min(1.0, 2 * tail)


def _percentiles(draws: list[float], rounds: int) -> tuple[float, float]:
    draws.sort()
    return draws[int(0.025 * rounds)], draws[int(0.975 * rounds) - 1]


def _choices(rng: random.Random, n: int, count: int) -> list[int]:
    """The indices ``count`` calls of ``rng.choice`` on a sequence of ``n`` items pick, in order.

    ``choice`` draws ``getrandbits(n.bit_length())`` and draws again while that is ``n`` or more
    (``Random._randbelow_with_getrandbits``). Doing the same here, without a Python call per draw, gives the very
    same indices with far less overhead; ``tests/test_perf.py`` checks them against ``choice`` itself.
    """
    bits, draw = n.bit_length(), rng.getrandbits

    def again() -> int:  # a draw of n or more, which choice throws away; the next in the stream takes its place
        while (value := draw(bits)) >= n:
            pass
        return value

    return [value if (value := draw(bits)) < n else again() for _ in range(count)]


def paired_bootstrap(diffs: Sequence[float], *, rounds: int = ROUNDS, seed: int = 0) -> tuple[float, float, float]:
    """Mean of ``diffs`` and a 95% percentile interval for it."""
    if not diffs:
        return (0.0, 0.0, 0.0)
    n = len(diffs)
    picks = _choices(random.Random(seed), n, n * rounds)
    means = [sum([diffs[i] for i in picks[r * n : (r + 1) * n]]) / n for r in range(rounds)]
    low, high = _percentiles(means, rounds)
    return (sum(diffs) / n, low, high)


def cluster_bootstrap(
    clusters: Sequence[Sequence[float]], *, rounds: int = ROUNDS, seed: int = 0
) -> tuple[float, float, float]:
    """Mean over every observation, and a 95% percentile interval from resampling whole clusters.

    Each round draws as many clusters as there are, with replacement, and takes the mean of all the
    observations in the drawn clusters (a ratio estimator, so a larger cluster weighs more, as it does in the
    point estimate). With one observation per cluster this is exactly ``paired_bootstrap`` with the same seed.
    For a paired comparison, pass each cluster's per-case differences.
    """
    if any(not c for c in clusters):
        raise ValueError("every cluster needs at least one observation")
    if not clusters:
        return (0.0, 0.0, 0.0)
    totals = [(sum(c), len(c)) for c in clusters]
    k = len(totals)
    chosen = _choices(random.Random(seed), k, k * rounds)
    draws = []
    for r in range(rounds):
        picks = [totals[i] for i in chosen[r * k : (r + 1) * k]]
        draws.append(sum(s for s, _ in picks) / sum(m for _, m in picks))
    low, high = _percentiles(draws, rounds)
    return (sum(s for s, _ in totals) / sum(m for _, m in totals), low, high)
