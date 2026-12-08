"""The account page: who you are, what is on its way, and a few counts for the header."""

from __future__ import annotations

from faultfinder.sandbox.platform import Connection, NotFound, Runtime

OPEN_STATUSES = ("label_created", "in_transit", "out_for_delivery")


def open_shipments(conn: Connection, customer_id: int) -> list[dict[str, object]]:
    marks = ",".join("?" * len(OPEN_STATUSES))
    rows = conn.execute(
        "SELECT s.order_id, s.tracking_number, s.status, s.updated_ms FROM orders o "
        "JOIN shipments s ON s.order_id = o.id "
        f"WHERE o.customer_id = ? AND s.status IN ({marks}) ORDER BY s.updated_ms DESC",
        (customer_id, *OPEN_STATUSES),
    )
    return [dict(row) for row in rows]


def overview(rt: Runtime, customer_id: int) -> dict[str, object]:
    with rt.pool.connection() as conn:
        found = conn.execute("SELECT id, name, email FROM customers WHERE id = ?", (customer_id,))
        if not found:
            raise NotFound(f"customer {customer_id}")
        counts = conn.execute(
            "SELECT (SELECT count(*) FROM orders WHERE customer_id = ?) AS orders, "
            "(SELECT count(*) FROM wishlist_items WHERE customer_id = ?) AS saved, "
            "(SELECT count(*) FROM reviews WHERE customer_id = ?) AS reviews",
            (customer_id, customer_id, customer_id),
        )[0]
        shipments = open_shipments(conn, customer_id)
    return {
        "customer": dict(found[0]),
        "orders": counts["orders"],
        "saved": counts["saved"],
        "reviews": counts["reviews"],
        "on_the_way": shipments,
    }
