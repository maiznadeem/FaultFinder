"""The product feed partners pull (price comparison sites). Built once and cached: it is the same for everyone."""

from __future__ import annotations

from faultfinder.sandbox.platform import Runtime

from . import util

FEED_TTL_S = 300
FEED_KEY = "feed:products"


def product_feed(rt: Runtime) -> dict[str, object]:
    cached = rt.cache.get(FEED_KEY)
    if isinstance(cached, dict):
        return cached
    with rt.pool.connection() as conn:
        rows = conn.execute(
            "SELECT p.id, p.name, p.price_cents, p.stock > 0 AS in_stock, coalesce(r.average, 0) AS rating "
            "FROM products p LEFT JOIN product_ratings r ON r.product_id = p.id ORDER BY p.id"
        )
    items = [
        {
            "id": row["id"],
            "title": row["name"],
            "price": util.money(row["price_cents"]),
            "availability": "in stock" if row["in_stock"] else "out of stock",
            "rating": round(row["rating"], 1),
        }
        for row in rows
    ]
    feed: dict[str, object] = {"items": items, "count": len(items)}
    rt.cache.set(FEED_KEY, feed, ttl_s=FEED_TTL_S)
    return feed
