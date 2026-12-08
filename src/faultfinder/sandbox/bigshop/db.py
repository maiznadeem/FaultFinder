"""Database queries for orders, products and the job queue. Each function takes a pooled connection.

Newer features (reviews, coupons, wishlists, shipping, search) keep their queries in their own modules.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from faultfinder.sandbox.platform import Connection, Row


def recent_orders(conn: Connection, customer_id: int, limit: int) -> list[Row]:
    return conn.execute(
        "SELECT id, status, total_cents, created_ms FROM orders WHERE customer_id = ? ORDER BY id DESC LIMIT ?",
        (customer_id, limit),
    )


def item_counts(conn: Connection, order_ids: Sequence[int]) -> dict[int, int]:
    if not order_ids:
        return {}
    marks = ",".join("?" * len(order_ids))
    rows = conn.execute(
        f"SELECT order_id, sum(quantity) AS n FROM order_items WHERE order_id IN ({marks}) GROUP BY order_id",
        tuple(order_ids),
    )
    return {row["order_id"]: row["n"] for row in rows}


def product(conn: Connection, product_id: int) -> dict[str, object] | None:
    rows = conn.execute("SELECT id, name, price_cents, stock, weight_g FROM products WHERE id = ?", (product_id,))
    return dict(rows[0]) if rows else None


def products(conn: Connection, product_ids: Sequence[int]) -> dict[int, Row]:
    """Price, weight and stock for each product in a cart, by id. Unknown ids are simply missing."""
    if not product_ids:
        return {}
    marks = ",".join("?" * len(product_ids))
    rows = conn.execute(
        f"SELECT id, name, price_cents, stock, weight_g FROM products WHERE id IN ({marks})", tuple(product_ids)
    )
    return {row["id"]: row for row in rows}


def create_order(
    conn: Connection,
    customer_id: int,
    items: Sequence[dict[str, int]],
    unit_prices: dict[int, int],
    total_cents: int,
    now_ms: float,
) -> int:
    rows = conn.execute(
        "INSERT INTO orders (customer_id, status, total_cents, created_ms) VALUES (?, 'pending', ?, ?) RETURNING id",
        (customer_id, total_cents, int(now_ms)),
    )
    order_id = int(rows[0]["id"])
    for item in items:
        conn.execute(
            "INSERT INTO order_items (order_id, product_id, quantity, price_cents) VALUES (?, ?, ?, ?)",
            (order_id, item["product_id"], item["quantity"], unit_prices[item["product_id"]]),
        )
    return order_id


def set_status(conn: Connection, order_id: int, status: str, charge_id: str | None = None) -> None:
    conn.execute("UPDATE orders SET status = ?, charge_id = ? WHERE id = ?", (status, charge_id, order_id))


def enqueue(conn: Connection, kind: str, payload: dict[str, object], now_ms: float, delay_ms: float = 0) -> None:
    conn.execute(
        "INSERT INTO jobs (kind, payload, available_ms) VALUES (?, ?, ?)",
        (kind, json.dumps(payload), int(now_ms + delay_ms)),
    )


def claim_job(conn: Connection, now_ms: float) -> Row | None:
    """Take the oldest job that is due. Returns None when the queue is empty."""
    rows = conn.execute(
        "UPDATE jobs SET status = 'running' WHERE id = ("
        " SELECT id FROM jobs WHERE status = 'queued' AND available_ms <= ? ORDER BY id LIMIT 1"
        ") RETURNING id, kind, payload, attempts",
        (int(now_ms),),
    )
    return rows[0] if rows else None


def finish_job(conn: Connection, job_id: int, status: str) -> None:
    conn.execute("UPDATE jobs SET status = ? WHERE id = ?", (status, job_id))


def retry_job(conn: Connection, job_id: int, attempts: int, available_ms: float) -> None:
    conn.execute(
        "UPDATE jobs SET status = 'queued', attempts = ?, available_ms = ? WHERE id = ?",
        (attempts, int(available_ms), job_id),
    )
