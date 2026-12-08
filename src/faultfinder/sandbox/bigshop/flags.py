"""Feature flags, from the ``[flags]`` table of the config.

A flag is ``true``, ``false``, or a number between 0 and 1: the share of customers who get the feature.
A customer's bucket is stable, so someone who sees a feature keeps seeing it as the share grows.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def enabled(config: Mapping[str, Any], name: str, customer_id: int | None = None) -> bool:
    value = config.get("flags", {}).get(name, False)
    if isinstance(value, bool):
        return value
    if customer_id is None or not isinstance(value, int | float):
        return False
    return bucket(customer_id, name) < value * 100


def bucket(customer_id: int, salt: str) -> int:
    """0 to 99. A small multiplicative hash: good enough to spread ids, and the same on every instance."""
    h = customer_id * 2_654_435_761
    for ch in salt:
        h = (h * 31 + ord(ch)) % 4_294_967_296
    return h % 100
