"""Background worker: takes jobs from the queue table and runs them, one at a time."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from faultfinder.sandbox.platform import Runtime

from . import db, flags, loyalty, related


def send_receipt(rt: Runtime, payload: dict[str, Any]) -> None:
    total = int(payload["total_cents"])
    rt.mailer.send(int(payload["customer_id"]), f"Receipt for order {payload['order_id']}: {total / 100:.2f}")


def sync_inventory(rt: Runtime, payload: dict[str, Any]) -> None:
    """Apply a stock change sent by the warehouse feed. Some feeds also carry a new price."""
    delta = int(payload["delta"])
    with rt.pool.connection() as conn:
        conn.execute("UPDATE products SET stock = stock + ? WHERE id = ?", (delta, payload["product_id"]))
        if "price_cents" not in payload:
            return
        old = conn.execute("SELECT price_cents FROM products WHERE id = ?", (payload["product_id"],))
        new_price = int(payload["price_cents"])
        conn.execute("UPDATE products SET price_cents = ? WHERE id = ?", (new_price, payload["product_id"]))
        if old and new_price < old[0]["price_cents"] and flags.enabled(rt.config, "price_drop_emails"):
            db.enqueue(conn, "notify_price_drop", {"product_id": payload["product_id"]}, rt.now_ms())


def refresh_rating(rt: Runtime, payload: dict[str, Any]) -> None:
    product_id = int(payload["product_id"])
    with rt.pool.connection() as conn:
        row = conn.execute(
            "SELECT count(*) AS n, avg(rating) AS average FROM reviews WHERE product_id = ? AND status = 'published'",
            (product_id,),
        )[0]
        conn.execute(
            "INSERT INTO product_ratings (product_id, reviews, average, updated_ms) VALUES (?, ?, ?, ?) "
            "ON CONFLICT (product_id) DO UPDATE SET reviews = excluded.reviews, average = excluded.average, "
            "updated_ms = excluded.updated_ms",
            (product_id, row["n"], row["average"] or 0.0, int(rt.now_ms())),
        )


def send_delivery_notice(rt: Runtime, payload: dict[str, Any]) -> None:
    with rt.pool.connection() as conn:
        rows = conn.execute("SELECT customer_id FROM orders WHERE id = ?", (payload["order_id"],))
    if rows:
        rt.mailer.send(int(rows[0]["customer_id"]), f"Order {payload['order_id']} has been delivered")


def notify_price_drop(rt: Runtime, payload: dict[str, Any]) -> None:
    """Tell everyone who saved a product that it got cheaper than the price they saw."""
    with rt.pool.connection() as conn:
        rows = conn.execute(
            "SELECT w.customer_id, p.name, p.price_cents FROM wishlist_items w JOIN products p ON p.id = w.product_id "
            "WHERE w.product_id = ? AND p.price_cents < w.price_seen_cents",
            (payload["product_id"],),
        )
    for row in rows:
        rt.mailer.send(int(row["customer_id"]), f"{row['name']} is now {row['price_cents'] / 100:.2f}")


def send_return_label(rt: Runtime, payload: dict[str, Any]) -> None:
    rt.mailer.send(int(payload["customer_id"]), f"Your return label for return {payload['return_id']}")


def award_points(rt: Runtime, payload: dict[str, Any]) -> None:
    with rt.pool.connection() as conn:
        loyalty.award(conn, int(payload["customer_id"]), int(payload["order_id"]), int(payload["goods"]), rt.now_ms())


def refresh_related(rt: Runtime, payload: dict[str, Any]) -> None:
    """Rebuild 'customers also bought'. Enqueued from the back office after a big catalogue change."""
    with rt.pool.connection() as conn:
        pairs = related.rebuild(conn)
    rt.log.info("related.rebuilt", pairs=pairs)


HANDLERS: dict[str, Callable[[Runtime, dict[str, Any]], None]] = {
    "send_receipt": send_receipt,
    "sync_inventory": sync_inventory,
    "refresh_rating": refresh_rating,
    "send_delivery_notice": send_delivery_notice,
    "notify_price_drop": notify_price_drop,
    "send_return_label": send_return_label,
    "award_points": award_points,
    "refresh_related": refresh_related,
}


def run_once(rt: Runtime) -> bool:
    """Run one due job. Returns False when there was nothing to do."""
    with rt.pool.connection() as conn:
        job = db.claim_job(conn, rt.now_ms())
    if job is None:
        return False
    job_id, kind = job["id"], job["kind"]
    try:
        HANDLERS[kind](rt, json.loads(job["payload"]))
    except Exception as exc:
        attempts = job["attempts"] + 1
        settings = rt.config["worker"]
        with rt.pool.connection() as conn:
            if attempts >= settings["max_attempts"]:
                db.finish_job(conn, job_id, "dead")
                rt.log.error("job.dead_lettered", exc, job_id=job_id, kind=kind, attempts=attempts)
            else:
                delay_ms = settings["retry_base_s"] * 1000 * 2 ** (attempts - 1)
                db.retry_job(conn, job_id, attempts, rt.now_ms() + delay_ms)
                rt.log.warning("job.retry_scheduled", job_id=job_id, kind=kind, attempts=attempts, error=repr(exc))
        return True
    with rt.pool.connection() as conn:
        db.finish_job(conn, job_id, "done")
    return True
