"""Wishlists: a customer's saved products, with the price they saw when they saved each one.

Shared wishlists (a read-only page behind a share link) ran as a beta and are behind the
``shared_wishlists`` flag. Old share links still get visited; with the flag off they are a 404.
"""

from __future__ import annotations

from faultfinder.sandbox.platform import Connection, NotFound, Row, Runtime

from . import db, flags, outbox

MAX_ITEMS = 200


def items_for(conn: Connection, customer_id: int) -> list[Row]:
    return conn.execute(
        "SELECT w.product_id, w.price_seen_cents, w.added_ms, p.name, p.price_cents, p.stock "
        "FROM wishlist_items w JOIN products p ON p.id = w.product_id "
        "WHERE w.customer_id = ? ORDER BY w.added_ms DESC LIMIT ?",
        (customer_id, MAX_ITEMS),
    )


def describe(row: Row) -> dict[str, object]:
    return {
        "product_id": row["product_id"],
        "name": row["name"],
        "price_cents": row["price_cents"],
        "price_dropped": row["price_cents"] < row["price_seen_cents"],
        "in_stock": row["stock"] > 0,
    }


def show(rt: Runtime, customer_id: int) -> dict[str, object]:
    with rt.pool.connection() as conn:
        rows = items_for(conn, customer_id)
    return {"customer_id": customer_id, "items": [describe(row) for row in rows]}


def add(rt: Runtime, customer_id: int, product_id: int) -> dict[str, object]:
    now = rt.now_ms()
    with rt.pool.connection() as conn:
        product = db.product(conn, product_id)
        if product is None:
            raise NotFound(f"product {product_id}")
        added = conn.execute(
            "INSERT OR IGNORE INTO wishlist_items (customer_id, product_id, price_seen_cents, added_ms) "
            "VALUES (?, ?, ?, ?) RETURNING id",
            (customer_id, product_id, product["price_cents"], int(now)),
        )
        if added:
            outbox.publish(conn, "wishlist.added", {"customer_id": customer_id, "product_id": product_id}, now)
    return {"customer_id": customer_id, "product_id": product_id, "added": bool(added)}


def shared(rt: Runtime, token: str) -> dict[str, object]:
    if not flags.enabled(rt.config, "shared_wishlists"):
        raise NotFound("shared wishlists are not available")
    with rt.pool.connection() as conn:
        owner = conn.execute("SELECT customer_id FROM wishlist_shares WHERE token = ?", (token,))
        if not owner:
            raise NotFound(f"no shared wishlist {token}")
        rows = items_for(conn, owner[0]["customer_id"])
    return {"token": token, "items": [describe(row) for row in rows]}
