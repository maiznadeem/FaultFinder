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
- ``clopper_pearson``: the exact 95% interval for a count over independent runs. It is conservative, and at 0/n
  it still says how high the rate could be (about 13% for 0/27), where a bootstrap collapses to 0%-0%.
- ``sign_flip_p``: for a paired difference, an exact test at the level of faults. Under no effect each fault's
  mean difference is as likely to have either sign, so the p-value is the share of the 2^k sign patterns whose
  total is at least as far from zero as the one observed. It assumes nothing about the cases inside a fault, and
  so it shows plainly how little a few faults can prove: with k faults it cannot go below 2/2^k (0.0625 for 5).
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
EXACT_UP_TO = 16
"""Up to this many clusters ``sign_flip_p`` enumerates every sign pattern (65,536 at 16); above, it samples them."""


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


def clopper_pearson(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided interval for a binomial rate: each limit is the rate at which the observed count sits in a
    tail of probability ``alpha / 2``. Found by bisection on the binomial sum, so it needs no beta quantiles."""
    if n <= 0:
        return (0.0, 1.0)
    if not 0 <= successes <= n:
        raise ValueError(f"{successes} successes out of {n}")

    def at_most(k: int, p: float) -> float:
        return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))

    def solve(k: int, target: float) -> float:
        """The rate at which P(X <= k) equals ``target``; that probability falls as the rate rises."""
        low, high = 0.0, 1.0
        for _ in range(60):
            mid = (low + high) / 2
            low, high = (mid, high) if at_most(k, mid) > target else (low, mid)
        return (low + high) / 2

    lower = 0.0 if successes == 0 else solve(successes - 1, 1 - alpha / 2)
    upper = 1.0 if successes == n else solve(successes, alpha / 2)
    return (lower, upper)


def sign_flip_p(clusters: Sequence[Sequence[float]], *, rounds: int = ROUNDS, seed: int = 0) -> float:
    """Two-sided p-value that the paired differences in ``clusters`` centre on zero, with the cluster as the unit.

    The statistic is the sum of the per-cluster mean differences, so each fault counts once whatever its number of
    cases. Up to ``EXACT_UP_TO`` clusters every one of the 2^k sign patterns is counted; above, ``rounds`` seeded
    random patterns are, with the observed pattern added to both counts so the estimate is never zero.
    """
    if any(not c for c in clusters):
        raise ValueError("every cluster needs at least one observation")
    means = [math.fsum(c) / len(c) for c in clusters]
    observed = abs(math.fsum(means)) - 1e-12 * (1 + sum(map(abs, means)))  # ties count as at least as extreme
    if len(means) <= EXACT_UP_TO:
        totals = [0.0]
        for m in means:
            totals = [t + m for t in totals] + [t - m for t in totals]
        return sum(abs(t) >= observed for t in totals) / len(totals)
    rng = random.Random(seed)
    hits = sum(abs(math.fsum(m if rng.random() < 0.5 else -m for m in means)) >= observed for _ in range(rounds))
    return (hits + 1) / (rounds + 1)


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
