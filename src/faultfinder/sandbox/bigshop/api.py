"""HTTP handlers for product pages, order history and checkout. Newer features have their own modules."""

from __future__ import annotations

from collections.abc import Sequence

from faultfinder.sandbox.platform import NotFound, PaymentDeclined, PaymentTimeout, Runtime

from . import carts, coupons, db, giftcards, outbox, payments, reviews


def get_product(rt: Runtime, product_id: int) -> dict[str, object]:
    key = f"product:{product_id}"
    cached = rt.cache.get(key)
    if isinstance(cached, dict):
        return cached
    with rt.pool.connection() as conn:
        product = db.product(conn, product_id)
    if product is None:
        raise NotFound(f"product {product_id}")
    product["rating"] = reviews.summary(rt, product_id)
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


def checkout(
    rt: Runtime,
    customer_id: int,
    items: Sequence[dict[str, int]],
    coupon: str | None = None,
    zone: str = "domestic",
    postcode: str = "00000",
    gift_card: str | None = None,
) -> dict[str, object]:
    cart = carts.price_cart(rt, customer_id, items, coupon, zone, postcode)
    total = cart.total()
    with rt.pool.connection() as conn:
        order_id = db.create_order(conn, customer_id, items, cart.unit_prices, total, rt.now_ms())
        if cart.coupon is not None:
            coupons.redeem(conn, cart.coupon, customer_id, order_id, rt.now_ms())
        from_card = giftcards.spend(conn, gift_card, total, order_id, rt.now_ms()) if gift_card else 0

    try:
        charge_id = payments.charge(rt, order_id, total - from_card) if total > from_card else "gift-card"
    except (PaymentTimeout, PaymentDeclined):
        with rt.pool.connection() as conn:
            db.set_status(conn, order_id, "payment_failed")
        raise

    now = rt.now_ms()
    with rt.pool.connection() as conn:
        db.set_status(conn, order_id, "paid", charge_id)
        db.enqueue(conn, "send_receipt", {"order_id": order_id, "customer_id": customer_id, "total_cents": total}, now)
        db.enqueue(
            conn, "award_points", {"order_id": order_id, "customer_id": customer_id, "goods": cart.goods_cents}, now
        )
        outbox.publish(conn, "order.paid", {"order_id": order_id, "total_cents": total, "zone": zone}, now)
    rt.log.info("checkout.completed", order_id=order_id, total_cents=total)
    return {"order_id": order_id, "charge_id": charge_id}
