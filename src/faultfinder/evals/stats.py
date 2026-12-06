"""Small-sample statistics for evaluation reports, written out so every number can be checked by hand.

- ``wilson``: a 95% interval for a rate. Unlike the normal approximation it behaves at 0/n and n/n,
  which matter on a 42-case benchmark.
- ``mcnemar``: for comparing two agents on the same cases, only the cases where they disagree carry
  information; the exact two-sided binomial test on those counts.
- ``paired_bootstrap``: an interval for the mean per-case difference of a continuous measure (cost,
  turns), resampling cases with a fixed seed so the report is reproducible.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar(only_a: int, only_b: int) -> float:
    """Exact two-sided p-value that two agents are equally good, given their discordant cases."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2**n)
    return min(1.0, 2 * tail)


def paired_bootstrap(diffs: Sequence[float], *, rounds: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of ``diffs`` and a 95% percentile interval for it."""
    if not diffs:
        return (0.0, 0.0, 0.0)
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(rounds))
    return (sum(diffs) / n, means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1])
