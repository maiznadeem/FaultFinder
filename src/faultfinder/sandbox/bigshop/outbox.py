"""The transactional outbox: record partner events next to the change that caused them.

Handlers call ``publish`` with the connection they already hold, so the event exists if and only if the
change does. ``exports`` delivers the rows later, outside any request.
"""

from __future__ import annotations

import json

from faultfinder.sandbox.platform import Connection

TOPICS = ("order.paid", "review.created", "shipment.delivered", "wishlist.added")


def subscribers(conn: Connection, topic: str) -> list[str]:
    rows = conn.execute("SELECT name, topics FROM partners WHERE active = 1")
    return [row["name"] for row in rows if topic in row["topics"].split(",")]


def publish(conn: Connection, topic: str, payload: dict[str, object], now_ms: float) -> int:
    """Queue ``payload`` for every partner subscribed to ``topic``. Returns how many rows were written."""
    if topic not in TOPICS:
        raise ValueError(f"unknown outbox topic {topic!r}")
    body = json.dumps({"topic": topic, "at_ms": int(now_ms), **payload})
    names = subscribers(conn, topic)
    for name in names:
        conn.execute(
            "INSERT INTO outbox (partner, topic, payload, next_attempt_ms, created_ms) VALUES (?, ?, ?, ?, ?)",
            (name, topic, body, int(now_ms), int(now_ms)),
        )
    return len(names)
