"""'Customers also bought': related products for a product page, from a table the worker rebuilds.

Reading is a primary-key lookup. Building is the expensive part (a self-join over recent order lines),
so it runs in the worker, never in a request.
"""

from __future__ import annotations

from faultfinder.sandbox.platform import Connection, Runtime

SHOWN = 6
LOOKBACK_ORDERS = 5_000


def related(rt: Runtime, product_id: int) -> dict[str, object]:
    key = f"related:{product_id}"
    cached = rt.cache.get(key)
    if isinstance(cached, dict):
        return cached
    with rt.pool.connection() as conn:
        rows = conn.execute(
            "SELECT r.related_id, p.name, p.price_cents FROM related_products r "
            "JOIN products p ON p.id = r.related_id WHERE r.product_id = ? ORDER BY r.score DESC LIMIT ?",
            (product_id, SHOWN),
        )
    result: dict[str, object] = {"product_id": product_id, "related": [dict(row) for row in rows]}
    rt.cache.set(key, result, ttl_s=600)
    return result


def rebuild(conn: Connection) -> int:
    """Recompute every product's related list from the latest orders. Returns how many pairs were written."""
    newest = conn.execute("SELECT coalesce(max(id), 0) AS id FROM orders")[0]["id"]
    pairs = conn.execute(
        "SELECT a.product_id AS product_id, b.product_id AS related_id, count(*) AS together "
        "FROM order_items a JOIN order_items b ON b.order_id = a.order_id AND b.product_id != a.product_id "
        "WHERE a.order_id > ? GROUP BY a.product_id, b.product_id",
        (newest - LOOKBACK_ORDERS,),
    )
    conn.execute("DELETE FROM related_products")
    for pair in pairs:
        conn.execute(
            "INSERT INTO related_products (product_id, related_id, score) VALUES (?, ?, ?)",
            (pair["product_id"], pair["related_id"], float(pair["together"])),
        )
    return len(pairs)
