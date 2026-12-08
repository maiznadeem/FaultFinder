"""Gift cards: check a balance, and spend from it at checkout.

The balance column is a cache of the ledger: every change writes a ledger row and updates the balance
in the same statement batch, so support can always explain a balance from its history.
"""

from __future__ import annotations

from faultfinder.sandbox.platform import BadRequest, Connection, NotFound, Runtime

from .errors import Forbidden


def card(conn: Connection, code: str) -> dict[str, object]:
    rows = conn.execute(
        "SELECT code, balance_cents, currency, expires_ms, frozen FROM gift_cards WHERE code = ?", (code.upper(),)
    )
    if not rows:
        raise NotFound("no such gift card")
    return dict(rows[0])


def balance(rt: Runtime, code: str) -> dict[str, object]:
    with rt.pool.connection() as conn:
        found = card(conn, code)
        history = conn.execute(
            "SELECT delta_cents, order_id, created_ms FROM gift_card_ledger WHERE code = ? ORDER BY id DESC LIMIT 5",
            (found["code"],),
        )
    expired = found["expires_ms"] is not None and rt.now_ms() >= int(str(found["expires_ms"]))
    return {
        "code": found["code"],
        "balance_cents": 0 if expired else found["balance_cents"],
        "expired": expired,
        "recent": [dict(row) for row in history],
    }


def spend(conn: Connection, code: str, amount_cents: int, order_id: int, now_ms: float) -> int:
    """Take up to ``amount_cents`` from the card for an order; returns what was taken."""
    found = card(conn, code)
    if found["frozen"]:
        raise Forbidden("this gift card is frozen; contact support")
    if found["expires_ms"] is not None and now_ms >= int(str(found["expires_ms"])):
        raise BadRequest("this gift card has expired")
    taken = min(amount_cents, int(str(found["balance_cents"])))
    if taken <= 0:
        return 0
    conn.execute("UPDATE gift_cards SET balance_cents = balance_cents - ? WHERE code = ?", (taken, found["code"]))
    conn.execute(
        "INSERT INTO gift_card_ledger (code, delta_cents, order_id, created_ms) VALUES (?, ?, ?, ?)",
        (found["code"], -taken, order_id, int(now_ms)),
    )
    return taken
