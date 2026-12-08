"""Email preferences. A customer with no row gets the defaults: order updates on, marketing off."""

from __future__ import annotations

from faultfinder.sandbox.platform import BadRequest, Connection, Runtime

DEFAULTS = {"marketing": False, "order_updates": True, "price_drops": True}


def load(conn: Connection, customer_id: int) -> dict[str, bool]:
    rows = conn.execute(
        "SELECT marketing, order_updates, price_drops FROM email_preferences WHERE customer_id = ?", (customer_id,)
    )
    if not rows:
        return dict(DEFAULTS)
    return {name: bool(rows[0][name]) for name in DEFAULTS}


def wants(conn: Connection, customer_id: int, kind: str) -> bool:
    """Whether the customer agreed to this kind of email. Receipts are not optional and never ask."""
    return load(conn, customer_id)[kind]


def show(rt: Runtime, customer_id: int) -> dict[str, object]:
    with rt.pool.connection() as conn:
        return {"customer_id": customer_id, **load(conn, customer_id)}


def update(rt: Runtime, customer_id: int, changes: dict[str, bool]) -> dict[str, object]:
    unknown = sorted(set(changes) - set(DEFAULTS))
    if unknown:
        raise BadRequest(f"unknown preferences: {', '.join(unknown)}")
    with rt.pool.connection() as conn:
        merged = load(conn, customer_id) | changes
        conn.execute(
            "INSERT INTO email_preferences (customer_id, marketing, order_updates, price_drops, updated_ms) "
            "VALUES (?, ?, ?, ?, ?) ON CONFLICT (customer_id) DO UPDATE SET marketing = excluded.marketing, "
            "order_updates = excluded.order_updates, price_drops = excluded.price_drops, "
            "updated_ms = excluded.updated_ms",
            (customer_id, merged["marketing"], merged["order_updates"], merged["price_drops"], int(rt.now_ms())),
        )
    return {"customer_id": customer_id, **merged}
