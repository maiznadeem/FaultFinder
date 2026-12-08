"""Pricing a cart: goods, coupon, shipping. Used by the cart page (``quote``) and by checkout."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from faultfinder.sandbox.platform import BadRequest, NotFound, Runtime

from . import coupons, db, shipping

MAX_LINES = 20
MAX_QUANTITY = 10


@dataclass(frozen=True)
class PricedCart:
    unit_prices: dict[int, int]
    goods_cents: int
    discount_cents: int
    shipping_cents: int
    weight_g: int
    coupon: coupons.Coupon | None

    def total(self) -> int:
        return self.goods_cents - self.discount_cents + self.shipping_cents


def validate(items: Sequence[dict[str, int]]) -> None:
    if not items:
        raise BadRequest("cart is empty")
    if len(items) > MAX_LINES:
        raise BadRequest(f"a cart holds at most {MAX_LINES} lines")
    for item in items:
        if not 1 <= item["quantity"] <= MAX_QUANTITY:
            raise BadRequest(f"quantity must be between 1 and {MAX_QUANTITY}")


def price_cart(
    rt: Runtime,
    customer_id: int,
    items: Sequence[dict[str, int]],
    coupon_code: str | None,
    zone: str,
    postcode: str,
) -> PricedCart:
    validate(items)
    ids = sorted({item["product_id"] for item in items})
    coupon = None
    with rt.pool.connection() as conn:
        found = db.products(conn, ids)
        missing = [i for i in ids if i not in found]
        if missing:
            raise BadRequest(f"unknown products: {missing}")
        goods = sum(found[item["product_id"]]["price_cents"] * item["quantity"] for item in items)
        if coupon_code:
            try:
                coupon = coupons.find(conn, coupon_code)
            except NotFound:
                raise BadRequest(f"there is no coupon {coupon_code!r}") from None
            coupons.check_usable(conn, coupon, customer_id, goods, rt.now_ms())
    weight = sum(found[item["product_id"]]["weight_g"] * item["quantity"] for item in items)
    discount = coupons.discount(coupon, goods)
    free = coupon is not None and coupon.kind == "free_shipping"
    ship = shipping.quote(rt, zone, postcode, weight, goods - discount, customer_id, free_shipping=free)
    return PricedCart(
        unit_prices={i: found[i]["price_cents"] for i in ids},
        goods_cents=goods,
        discount_cents=discount,
        shipping_cents=ship,
        weight_g=weight,
        coupon=coupon,
    )


def quote(
    rt: Runtime,
    customer_id: int,
    items: Sequence[dict[str, int]],
    coupon: str | None = None,
    zone: str = "domestic",
    postcode: str = "00000",
) -> dict[str, object]:
    cart = price_cart(rt, customer_id, items, coupon, zone, postcode)
    return {
        "goods_cents": cart.goods_cents,
        "discount_cents": cart.discount_cents,
        "shipping_cents": cart.shipping_cents,
        "total_cents": cart.total(),
        "coupon": cart.coupon.code if cart.coupon else None,
    }
