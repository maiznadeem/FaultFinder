"""Coupon codes: look one up, check it can be used on this cart, work out the discount, record the use."""

from __future__ import annotations

from dataclasses import dataclass

from faultfinder.sandbox.platform import BadRequest, Connection, NotFound

KINDS = ("percent", "fixed", "free_shipping")


@dataclass(frozen=True)
class Coupon:
    id: int
    code: str
    kind: str
    amount: int
    min_total_cents: int
    max_uses: int | None
    per_customer: int
    ends_ms: int | None


def normalise(code: str) -> str:
    """Codes are printed in capitals but typed any way; spaces creep in when they are copied from email."""
    return "".join(code.split()).upper()


def find(conn: Connection, code: str) -> Coupon:
    rows = conn.execute(
        "SELECT id, code, kind, amount, min_total_cents, max_uses, per_customer, ends_ms "
        "FROM coupons WHERE code = ? AND active = 1",
        (normalise(code),),
    )
    if not rows:
        raise NotFound(f"coupon {code!r}")
    row = rows[0]
    if row["kind"] not in KINDS:
        raise BadRequest(f"coupon {row['code']} has an unknown kind {row['kind']!r}")
    return Coupon(
        id=row["id"],
        code=row["code"],
        kind=row["kind"],
        amount=row["amount"],
        min_total_cents=row["min_total_cents"],
        max_uses=row["max_uses"],
        per_customer=row["per_customer"],
        ends_ms=row["ends_ms"],
    )


def check_usable(conn: Connection, coupon: Coupon, customer_id: int, subtotal_cents: int, now_ms: float) -> None:
    """Raise BadRequest with a message the cart can show if the coupon cannot be used right now."""
    if coupon.ends_ms is not None and now_ms >= coupon.ends_ms:
        raise BadRequest(f"coupon {coupon.code} has expired")
    if subtotal_cents < coupon.min_total_cents:
        raise BadRequest(f"coupon {coupon.code} needs a cart of at least {coupon.min_total_cents / 100:.2f}")
    rows = conn.execute(
        "SELECT count(*) AS total, sum(customer_id = ?) AS mine FROM coupon_redemptions WHERE coupon_id = ?",
        (customer_id, coupon.id),
    )
    total, mine = rows[0]["total"], rows[0]["mine"] or 0
    if coupon.max_uses is not None and total >= coupon.max_uses:
        raise BadRequest(f"coupon {coupon.code} has been used up")
    if mine >= coupon.per_customer:
        raise BadRequest(f"you have already used coupon {coupon.code}")


def discount(coupon: Coupon | None, subtotal_cents: int) -> int:
    """The amount taken off the goods. Free shipping is applied to the shipping line, not here."""
    if coupon is None or coupon.kind == "free_shipping":
        return 0
    if coupon.kind == "percent":
        return subtotal_cents * min(coupon.amount, 100) // 100
    return min(coupon.amount, subtotal_cents)


def redeem(conn: Connection, coupon: Coupon, customer_id: int, order_id: int, now_ms: float) -> None:
    conn.execute(
        "INSERT INTO coupon_redemptions (coupon_id, customer_id, order_id, created_ms) VALUES (?, ?, ?, ?)",
        (coupon.id, customer_id, order_id, int(now_ms)),
    )
