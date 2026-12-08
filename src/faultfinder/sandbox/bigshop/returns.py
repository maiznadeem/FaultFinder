"""Returns: a customer sends back part of an order within the return window and is refunded.

Customers start a return from the link in their order email, which carries the order id and a token,
so this route does not need a session. They pick a line of the order by its number on the email.

The refund is fixed when the return is requested, from the price actually paid for the line
(order_items.price_cents), never from today's price. Any discount is shared out over the lines in
proportion to their value, so returning half an order refunds half the discount too.
"""

from __future__ import annotations

from faultfinder.sandbox.platform import BadRequest, Connection, NotFound, Row, Runtime

from . import db
from .errors import Conflict, Forbidden

RETURN_WINDOW_MS = 30 * 86_400_000
REASONS = ("too_small", "too_large", "damaged", "not_as_described", "changed_mind")


def link_token(order_id: int, secret: str) -> str:
    h = 7
    for ch in f"{order_id}:{secret}":
        h = (h * 33 + ord(ch)) % 2_147_483_647
    return f"{h:08x}"


def order_lines(conn: Connection, order_id: int) -> list[Row]:
    return conn.execute(
        "SELECT id, product_id, quantity, price_cents FROM order_items WHERE order_id = ? ORDER BY id", (order_id,)
    )


def already_returned(conn: Connection, order_id: int, product_id: int) -> int:
    rows = conn.execute(
        "SELECT coalesce(sum(quantity), 0) AS n FROM returns WHERE order_id = ? AND product_id = ?",
        (order_id, product_id),
    )
    return int(rows[0]["n"])


def refund_for(lines: list[Row], line: Row, quantity: int, order_total: int) -> int:
    goods = sum(each["quantity"] * each["price_cents"] for each in lines)
    if goods <= 0:
        return 0
    # The total includes shipping, which is not refunded; any discount is what the total falls short of goods.
    paid_for_goods = min(goods, order_total)
    refund: int = round(line["price_cents"] * quantity * paid_for_goods / goods)
    return refund


def request_return(rt: Runtime, order_id: int, line: int, quantity: int, reason: str, token: str) -> dict[str, object]:
    if token != link_token(order_id, rt.config["returns"]["link_secret"]):
        raise Forbidden("this return link is not valid")
    if reason not in REASONS:
        raise BadRequest(f"reason must be one of {', '.join(REASONS)}")
    if quantity < 1:
        raise BadRequest("quantity must be at least 1")
    now = rt.now_ms()
    with rt.pool.connection() as conn:
        found = conn.execute(
            "SELECT customer_id, status, total_cents, created_ms FROM orders WHERE id = ?", (order_id,)
        )
        if not found:
            raise NotFound(f"order {order_id}")
        order = found[0]
        if order["status"] != "paid":
            raise Conflict(f"order {order_id} is {order['status']}, not paid")
        if now - order["created_ms"] > RETURN_WINDOW_MS:
            raise Conflict(f"order {order_id} is past the 30-day return window")
        lines = order_lines(conn, order_id)
        if not 1 <= line <= len(lines):
            raise BadRequest(f"order {order_id} has {len(lines)} lines")
        chosen = lines[line - 1]
        if already_returned(conn, order_id, chosen["product_id"]) + quantity > chosen["quantity"]:
            raise Conflict(f"line {line} of order {order_id} has already been returned")
        refund = refund_for(lines, chosen, quantity, order["total_cents"])
        rows = conn.execute(
            "INSERT INTO returns (order_id, product_id, quantity, reason, refund_cents, created_ms) "
            "VALUES (?, ?, ?, ?, ?, ?) RETURNING id",
            (order_id, chosen["product_id"], quantity, reason, refund, int(now)),
        )
        return_id = int(rows[0]["id"])
        db.enqueue(conn, "send_return_label", {"return_id": return_id, "customer_id": order["customer_id"]}, now)
    rt.log.info("return.requested", return_id=return_id, order_id=order_id, refund_cents=refund)
    return {"return_id": return_id, "refund_cents": refund, "status": "requested"}


def list_returns(rt: Runtime, customer_id: int) -> dict[str, object]:
    with rt.pool.connection() as conn:
        rows = conn.execute(
            "SELECT r.id, r.order_id, r.product_id, r.quantity, r.status, r.refund_cents FROM orders o "
            "JOIN returns r ON r.order_id = o.id WHERE o.customer_id = ? ORDER BY r.id DESC LIMIT 20",
            (customer_id,),
        )
    return {"customer_id": customer_id, "returns": [dict(row) for row in rows]}
