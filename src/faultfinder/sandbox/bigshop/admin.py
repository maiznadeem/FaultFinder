"""Reports for the back office. Low traffic: the dashboard refreshes the daily report about once a minute."""

from __future__ import annotations

from faultfinder.sandbox.platform import BadRequest, Connection, Runtime

DAY_MS = 86_400_000


def day_window(rt: Runtime, days_ago: int) -> tuple[int, int]:
    if not 0 <= days_ago <= 90:
        raise BadRequest("reports go back 90 days")
    end = int(rt.now_ms()) - days_ago * DAY_MS
    return end - DAY_MS, end


def totals(conn: Connection, start: int, end: int) -> dict[str, object]:
    row = conn.execute(
        "SELECT count(*) AS orders, coalesce(sum(total_cents), 0) AS revenue, "
        "sum(status = 'payment_failed') AS failed FROM orders WHERE created_ms >= ? AND created_ms < ?",
        (start, end),
    )[0]
    return {"orders": row["orders"], "revenue_cents": row["revenue"], "payment_failed": row["failed"] or 0}


def top_products(conn: Connection, start: int, end: int, limit: int = 10) -> list[dict[str, object]]:
    rows = conn.execute(
        "SELECT i.product_id, sum(i.quantity) AS units, sum(i.quantity * i.price_cents) AS revenue "
        "FROM orders o JOIN order_items i ON i.order_id = o.id "
        "WHERE o.created_ms >= ? AND o.created_ms < ? AND o.status = 'paid' "
        "GROUP BY i.product_id ORDER BY units DESC LIMIT ?",
        (start, end, limit),
    )
    return [dict(row) for row in rows]


def coupon_use(conn: Connection, start: int, end: int) -> list[dict[str, object]]:
    rows = conn.execute(
        "SELECT c.code, count(*) AS uses FROM coupon_redemptions r JOIN coupons c ON c.id = r.coupon_id "
        "WHERE r.created_ms >= ? AND r.created_ms < ? GROUP BY c.code ORDER BY uses DESC",
        (start, end),
    )
    return [dict(row) for row in rows]


def daily_report(rt: Runtime, days_ago: int = 0) -> dict[str, object]:
    start, end = day_window(rt, days_ago)
    with rt.pool.connection() as conn:
        report = {
            "from_ms": start,
            "to_ms": end,
            **totals(conn, start, end),
            "top_products": top_products(conn, start, end),
            "coupons": coupon_use(conn, start, end),
        }
    return report
