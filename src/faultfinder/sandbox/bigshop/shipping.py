"""Shipping prices. The carrier's rating API is the source of truth; our own table rates cover its outages.

A quote depends on the service, the destination zone, the first two digits of the postcode and the
weight bucket, so that is the cache key. Fallback prices are never cached: the next cart should try
the carrier again.
"""

from __future__ import annotations

from faultfinder.sandbox.platform import BadRequest, Runtime

from . import flags, util
from .errors import ShippingUnavailable

ZONES = ("domestic", "eu", "international")


def service_for(rt: Runtime, zone: str, customer_id: int) -> str:
    if zone == "international":
        return "international"
    if zone == "domestic" and flags.enabled(rt.config, "express_quotes", customer_id):
        return "express"
    return "standard"


def quote(
    rt: Runtime,
    zone: str,
    postcode: str,
    weight_g: int,
    goods_cents: int,
    customer_id: int,
    *,
    free_shipping: bool = False,
) -> int:
    """The shipping line for a cart, in cents."""
    settings = rt.config["shipping"]
    if zone not in ZONES:
        raise BadRequest(f"we do not ship to zone {zone!r}")
    if free_shipping or goods_cents >= settings["free_over_cents"]:
        return 0
    service = service_for(rt, zone, customer_id)
    key = f"ship:{service}:{zone}:{postcode[:2]}:{util.weight_bucket(weight_g)}"
    cached = rt.cache.get(key)
    if isinstance(cached, int):
        return cached
    timeout_ms = settings.get(f"{service}_timeout_ms", settings["timeout_ms"])
    try:
        cents = rt.carrier.quote(zone, service, weight_g, timeout_ms=timeout_ms)
    except (TimeoutError, ConnectionError) as exc:
        rt.log.warning("shipping.carrier_failed", zone=zone, service=service, error=str(exc))
        return table_rate(rt, zone, weight_g)
    rt.cache.set(key, cents, ttl_s=rt.config["cache"]["quote_ttl_s"])
    return cents


def table_rate(rt: Runtime, zone: str, weight_g: int) -> int:
    if not rt.config["shipping"]["fallback_to_table_rates"]:
        raise ShippingUnavailable(f"the carrier is unavailable and table rates are off ({zone})")
    with rt.pool.connection() as conn:
        rows = conn.execute("SELECT base_cents, per_500g_cents FROM shipping_rates WHERE zone = ?", (zone,))
    if not rows:
        raise ShippingUnavailable(f"no carrier quote and no table rate for {zone}")
    return int(rows[0]["base_cents"] + rows[0]["per_500g_cents"] * (util.weight_bucket(weight_g) - 1))
