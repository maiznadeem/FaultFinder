"""HTTP handlers. Each takes the runtime and the request's parameters and returns the response body."""

from __future__ import annotations

from collections.abc import Sequence

from faultfinder.sandbox.platform import BadRequest, NotFound, PaymentDeclined, PaymentTimeout, Runtime

from . import db, payments


def get_product(rt: Runtime, product_id: int) -> dict[str, object]:
    key = f"product:{product_id}"
    cached = rt.cache.get(key)
    if isinstance(cached, dict):
        return cached
    with rt.pool.connection() as conn:
        product = db.product(conn, product_id)
    if product is None:
        raise NotFound(f"product {product_id}")
    rt.cache.set(key, product, ttl_s=rt.config["cache"]["product_ttl_s"])
    return product


def list_orders(rt: Runtime, customer_id: int) -> dict[str, object]:
    with rt.pool.connection() as conn:
        orders = db.recent_orders(conn, customer_id, limit=10)
        counts = db.item_counts(conn, [order["id"] for order in orders])
    return {
        "customer_id": customer_id,
        "orders": [{**dict(order), "items": counts.get(order["id"], 0)} for order in orders],
    }


def checkout(rt: Runtime, customer_id: int, items: Sequence[dict[str, int]]) -> dict[str, object]:
    if not items:
        raise BadRequest("cart is empty")
    with rt.pool.connection() as conn:
        unit_prices = db.prices(conn, [item["product_id"] for item in items])
        missing = [item["product_id"] for item in items if item["product_id"] not in unit_prices]
        if missing:
            raise BadRequest(f"unknown products: {missing}")
        total = sum(unit_prices[item["product_id"]] * item["quantity"] for item in items)
        order_id = db.create_order(conn, customer_id, items, unit_prices, total, rt.now_ms())

    try:
        charge_id = payments.charge(rt, order_id, total)
    except (PaymentTimeout, PaymentDeclined):
        with rt.pool.connection() as conn:
            db.set_status(conn, order_id, "payment_failed")
        raise

    with rt.pool.connection() as conn:
        db.set_status(conn, order_id, "paid", charge_id)
        db.enqueue(
            conn, "send_receipt", {"order_id": order_id, "customer_id": customer_id, "total_cents": total}, rt.now_ms()
        )
    rt.log.info("checkout.completed", order_id=order_id, total_cents=total)
    return {"order_id": order_id, "charge_id": charge_id}
