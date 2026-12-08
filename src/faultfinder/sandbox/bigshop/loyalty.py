"""Loyalty points. One point per whole dollar of goods on a paid order, awarded by the worker.

Points are a ledger (``loyalty_points``); a balance is a sum over a customer's rows. The account page
shows the balance and the last few entries.
"""

from __future__ import annotations

from faultfinder.sandbox.platform import Connection, Runtime

POINTS_PER_DOLLAR = 1
TIERS = ((0, "member"), (500, "silver"), (2_000, "gold"))


def points_for(total_cents: int) -> int:
    return max(0, total_cents // 100) * POINTS_PER_DOLLAR


def tier(balance: int) -> str:
    name = TIERS[0][1]
    for threshold, label in TIERS:
        if balance >= threshold:
            name = label
    return name


def award(conn: Connection, customer_id: int, order_id: int, total_cents: int, now_ms: float) -> int:
    """Credit an order's points once. A second award for the same order is ignored."""
    seen = conn.execute(
        "SELECT id FROM loyalty_points WHERE customer_id = ? AND order_id = ? AND reason = 'order'",
        (customer_id, order_id),
    )
    if seen:
        return 0
    points = points_for(total_cents)
    conn.execute(
        "INSERT INTO loyalty_points (customer_id, points, reason, order_id, created_ms) VALUES (?, ?, 'order', ?, ?)",
        (customer_id, points, order_id, int(now_ms)),
    )
    return points


def summary(rt: Runtime, customer_id: int) -> dict[str, object]:
    with rt.pool.connection() as conn:
        total = conn.execute(
            "SELECT coalesce(sum(points), 0) AS balance FROM loyalty_points WHERE customer_id = ?", (customer_id,)
        )[0]["balance"]
        recent = conn.execute(
            "SELECT points, reason, order_id, created_ms FROM loyalty_points WHERE customer_id = ? "
            "ORDER BY created_ms DESC LIMIT 5",
            (customer_id,),
        )
    return {"customer_id": customer_id, "balance": total, "tier": tier(total), "recent": [dict(r) for r in recent]}
