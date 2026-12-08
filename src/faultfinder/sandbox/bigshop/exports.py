"""The exports worker: delivers outbox events to partners' webhooks. It runs beside the job worker.

Delivery is at least once. A partner that fails gets the event again later, with the wait doubling
each time, and after ``max_attempts`` the event is parked as dead for someone to look at.
"""

from __future__ import annotations

from faultfinder.sandbox.platform import Connection, Row, Runtime


def claim(conn: Connection, now_ms: float, limit: int) -> list[Row]:
    return conn.execute(
        "UPDATE outbox SET status = 'sending' WHERE id IN ("
        " SELECT id FROM outbox WHERE status = 'pending' AND next_attempt_ms <= ? ORDER BY id LIMIT ?"
        ") RETURNING id, partner, topic, payload, attempts, created_ms",
        (int(now_ms), limit),
    )


def mark(conn: Connection, outbox_id: int, status: str, attempts: int, next_attempt_ms: float = 0) -> None:
    conn.execute(
        "UPDATE outbox SET status = ?, attempts = ?, next_attempt_ms = ? WHERE id = ?",
        (status, attempts, int(next_attempt_ms), outbox_id),
    )


def deliver(rt: Runtime, event: Row) -> bool:
    settings = rt.config["exports"]
    attempts = event["attempts"] + 1
    try:
        rt.partners.post(event["partner"], event["topic"], event["payload"], timeout_ms=settings["timeout_ms"])
    except (TimeoutError, ConnectionError) as exc:
        rt.log.warning(
            "exports.delivery_failed",
            outbox_id=event["id"],
            partner=event["partner"],
            attempts=attempts,
            error=str(exc),
        )
        with rt.pool.connection() as conn:
            if attempts >= settings["max_attempts"]:
                mark(conn, event["id"], "dead", attempts)
            else:
                wait_ms = settings["retry_base_s"] * 1000 * 2 ** (attempts - 1)
                mark(conn, event["id"], "pending", attempts, rt.now_ms() + wait_ms)
        return False
    with rt.pool.connection() as conn:
        mark(conn, event["id"], "sent", attempts)
    return True


def run_once(rt: Runtime) -> bool:
    """Deliver one batch of due events. Returns False when there was nothing to send."""
    size = rt.config["exports"]["batch_size"]
    with rt.pool.connection() as conn:
        batch = claim(conn, rt.now_ms(), size)
    if len(batch) == size:
        # A full batch means events are waiting; say how long the oldest has, so lag shows in the logs.
        waited = rt.now_ms() - min(event["created_ms"] for event in batch)
        rt.log.warning("exports.lagging", batch=size, oldest_wait_ms=round(waited))
    for event in batch:
        deliver(rt, event)
    return bool(batch)
