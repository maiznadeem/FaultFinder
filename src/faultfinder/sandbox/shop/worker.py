"""Background worker: takes jobs from the queue table and runs them."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from faultfinder.sandbox.platform import Runtime

from . import db


def send_receipt(rt: Runtime, payload: dict[str, Any]) -> None:
    total = int(payload["total_cents"])
    rt.mailer.send(int(payload["customer_id"]), f"Receipt for order {payload['order_id']}: {total / 100:.2f}")


def sync_inventory(rt: Runtime, payload: dict[str, Any]) -> None:
    """Apply a stock change sent by the warehouse feed."""
    delta = int(payload["delta"])
    with rt.pool.connection() as conn:
        conn.execute("UPDATE products SET stock = stock + ? WHERE id = ?", (delta, payload["product_id"]))


HANDLERS: dict[str, Callable[[Runtime, dict[str, Any]], None]] = {
    "send_receipt": send_receipt,
    "sync_inventory": sync_inventory,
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
