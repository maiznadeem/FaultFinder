"""What the larger shop needs from the world: its extra data, its traffic mix, and parameters for its routes.

Everything here draws from its own random streams, so the small shop's scenarios are untouched by it.
The sizes are chosen so that the queries a careful engineer would call cheap are cheap, and a scan of a
big table (reviews, orders) is slow enough to show up in the slow-query log.
"""

from __future__ import annotations

import json
import random
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

PRODUCTS = 300  # these three match faultfinder.sandbox.world, which seeds the tables they describe
CUSTOMERS = 3_000
ORDERS = 8_000

REVIEWS_PER_PRODUCT = (20, 100)
SHARED_WISHLISTS = 150  # share links created during the beta
CARRIER_SECRET = "whsec-7c1f0e"  # the [webhooks] secret in the shop's config
RETURNS_SECRET = "rtn-51d2"  # the [returns] secret
GIFT_CARDS = 200

LARGE_MIX: tuple[tuple[str, float], ...] = (
    ("GET /products/{id}", 0.205),
    ("GET /products/{id}/reviews", 0.07),
    ("GET /products/{id}/availability", 0.06),
    ("GET /products/{id}/related", 0.05),
    ("POST /reviews", 0.012),
    ("GET /search", 0.12),
    ("GET /orders", 0.06),
    ("POST /cart/quote", 0.09),
    ("POST /checkout", 0.065),
    ("GET /wishlist", 0.04),
    ("POST /wishlist", 0.05),
    ("GET /wishlist/shared/{token}", 0.004),
    ("GET /account", 0.04),
    ("GET /account/points", 0.02),
    ("GET /account/preferences", 0.008),
    ("POST /account/preferences", 0.004),
    ("GET /returns", 0.008),
    ("POST /returns", 0.006),
    ("GET /giftcards/{code}", 0.006),
    ("GET /feeds/products", 0.003),
    ("POST /webhooks/carrier", 0.07),
    ("GET /admin/reports/daily", 0.0015),
    ("GET /health", 0.0075),
)

_ADJECTIVES = (
    "waterproof", "merino", "insulated", "packable", "trail", "ultralight", "organic", "classic", "wool",
    "canvas", "leather", "bamboo", "thermal", "reflective", "recycled",
)  # fmt: skip
_NOUNS = (
    "jacket", "socks", "backpack", "tent", "headlamp", "bottle", "gloves", "beanie", "boots", "mug",
    "stove", "hammock", "poncho", "shorts", "fleece", "blanket", "lantern", "sandals", "cap", "scarf",
)  # fmt: skip
_TAGS = ("gift-idea", "bestseller", "new", "sale", "eco", "kids", "winter", "summer", "camping", "hiking")
_REVIEW_BODIES = (
    "Fits well and kept me warm on a cold morning.",
    "Arrived quickly, exactly as described.",
    "Good value, though the stitching could be better.",
    "Second one I have bought, still happy with it.",
    "The colour is lighter than in the pictures.",
    "Broke after two weeks, I want a refund.",
    "Perfect for weekend trips with the kids.",
    "Not bad, not great. Does the job.",
)
COUPONS: tuple[tuple[str, str, int, int, int | None], ...] = (
    # code, kind, amount, minimum cart in cents, overall limit
    ("WELCOME10", "percent", 10, 0, None),
    ("SPRING15", "percent", 15, 5_000, None),
    ("SHIPFREE", "free_shipping", 0, 3_000, None),
    ("TENOFF", "fixed", 1_000, 4_000, None),
    ("VIP25", "percent", 25, 10_000, 500),
    ("AUTUMN5", "fixed", 500, 0, 2_000),
)


def product_name(product_id: int) -> str:
    return f"{_ADJECTIVES[product_id % len(_ADJECTIVES)]} {_NOUNS[(product_id * 7) % len(_NOUNS)]}".title()


def share_token(n: int) -> str:
    return f"{(n * 2_654_435_761) % 16**10:010x}"


def tracking_number(order_id: int) -> str:
    return f"1Z{order_id:08d}"


def carrier_signature(tracking: str, status: str) -> str:
    """The carrier's checksum (the shop's ``webhooks.signature``), so simulated webhooks pass verification."""
    h = 0
    for ch in f"{tracking}|{status}|{CARRIER_SECRET}":
        h = (h * 131 + ord(ch)) % 4_294_967_291
    return f"{h:08x}"


def seed_large(conn: sqlite3.Connection, rng: random.Random, wishlist_rows: int) -> None:
    """Data the larger shop's tables hold when the window opens. Times are before the window (negative)."""
    conn.executemany(
        "UPDATE products SET name = ?, price_cents = ?, weight_g = ? WHERE id = ?",
        [
            (product_name(i), rng.randint(4, 60) * 100 - 1, rng.choice((150, 300, 450, 800, 1_200, 2_400, 4_000)), i)
            for i in range(1, PRODUCTS + 1)
        ],
    )
    conn.executemany(
        "UPDATE customers SET email = ? WHERE id = ?",
        [(f"customer{i}@example.com", i) for i in range(1, CUSTOMERS + 1)],
    )
    reviews, ratings = [], []
    for product_id in range(1, PRODUCTS + 1):
        scores = [rng.choices((1, 2, 3, 4, 5), (1, 1, 2, 4, 6))[0] for _ in range(rng.randint(*REVIEWS_PER_PRODUCT))]
        reviews += [
            (product_id, rng.randint(1, CUSTOMERS), s, rng.choice(_REVIEW_BODIES), "published", -rng.randint(1, 10**9))
            for s in scores
        ]
        ratings.append((product_id, len(scores), sum(scores) / len(scores), -1))
    conn.executemany(
        "INSERT INTO reviews (product_id, customer_id, rating, body, status, created_ms) VALUES (?, ?, ?, ?, ?, ?)",
        reviews,
    )
    conn.executemany(
        "INSERT INTO product_ratings (product_id, reviews, average, updated_ms) VALUES (?, ?, ?, ?)", ratings
    )
    conn.executemany(
        "INSERT INTO coupons (code, kind, amount, min_total_cents, max_uses, per_customer) VALUES (?, ?, ?, ?, ?, 1)",
        COUPONS,
    )
    conn.executemany(
        "INSERT INTO coupon_redemptions (coupon_id, customer_id, order_id, created_ms) VALUES (?, ?, ?, ?)",
        [
            (rng.randint(1, len(COUPONS)), rng.randint(1, CUSTOMERS), rng.randint(1, ORDERS), -rng.randint(1, 10**9))
            for _ in range(1_500)
        ],
    )
    conn.executemany(
        "INSERT OR IGNORE INTO wishlist_items (customer_id, product_id, price_seen_cents, added_ms) "
        "VALUES (?, ?, ?, ?)",
        [
            (rng.randint(1, CUSTOMERS), _popular_product(rng), rng.randint(5, 200) * 100 - 1, -rng.randint(1, 10**9))
            for _ in range(wishlist_rows)
        ],
    )
    conn.executemany(
        "INSERT INTO wishlist_shares (token, customer_id, created_ms) VALUES (?, ?, ?)",
        [(share_token(n), n, -rng.randint(1, 10**9)) for n in range(1, SHARED_WISHLISTS + 1)],
    )
    statuses = ("delivered",) * 8 + ("in_transit", "out_for_delivery", "label_created")
    conn.executemany(
        "INSERT INTO shipments (order_id, tracking_number, status, zone, updated_ms) VALUES (?, ?, ?, ?, ?)",
        [
            (i, tracking_number(i), rng.choice(statuses), _zone(rng), -rng.randint(1, 10**9))
            for i in range(1, ORDERS + 1)
        ],
    )
    conn.executemany(
        "INSERT INTO shipping_rates (zone, base_cents, per_500g_cents) VALUES (?, ?, ?)",
        [("domestic", 595, 100), ("eu", 1_390, 240)],
    )
    conn.executemany(
        "INSERT INTO partners (name, topics) VALUES (?, ?)",
        [("marketplace", "order.paid,shipment.delivered"), ("insights", "review.created,wishlist.added,order.paid")],
    )
    conn.executemany(
        "INSERT INTO product_tags (product_id, tag) VALUES (?, ?)",
        [(i, tag) for i in range(1, PRODUCTS + 1) for tag in rng.sample(_TAGS, rng.randint(1, 4))],
    )
    conn.executemany(
        "INSERT INTO outbox (partner, topic, payload, status, attempts, next_attempt_ms, created_ms) "
        "VALUES (?, 'order.paid', ?, 'sent', 1, ?, ?)",
        [
            (rng.choice(("marketplace", "insights")), json.dumps({"order_id": i}), -i * 60_000, -i * 60_000)
            for i in range(1, 2_001)
        ],
    )
    _seed_stock_and_loyalty(conn, rng)


def _seed_stock_and_loyalty(conn: sqlite3.Connection, rng: random.Random) -> None:
    conn.executemany(
        "INSERT INTO warehouses (id, code, region, ships_within_days) VALUES (?, ?, ?, ?)",
        [(1, "RNO", "home", 1), (2, "ATL", "home", 2), (3, "RTM", "eu", 2)],
    )
    conn.executemany(
        "INSERT INTO warehouse_stock (warehouse_id, product_id, on_hand, reserved) VALUES (?, ?, ?, ?)",
        [
            (w, p, rng.randint(0, 200), rng.randint(0, 5))
            for p in range(1, PRODUCTS + 1)
            for w in rng.sample((1, 2, 3), rng.randint(1, 3))
        ],
    )
    conn.executemany(
        "INSERT INTO gift_cards (code, balance_cents, expires_ms) VALUES (?, ?, ?)",
        [(gift_card(n), rng.choice((2_500, 5_000, 10_000)), None) for n in range(1, GIFT_CARDS + 1)],
    )
    conn.executemany(
        "INSERT INTO loyalty_points (customer_id, points, reason, order_id, created_ms) VALUES (?, ?, 'order', ?, ?)",
        [(rng.randint(1, CUSTOMERS), rng.randint(5, 400), i, -rng.randint(1, 10**9)) for i in range(1, ORDERS + 1)],
    )
    conn.executemany(
        "INSERT INTO email_preferences (customer_id, marketing, order_updates, price_drops, updated_ms) "
        "VALUES (?, ?, 1, ?, ?)",
        [
            (c, rng.random() < 0.3, rng.random() < 0.8, -rng.randint(1, 10**9))
            for c in rng.sample(range(1, CUSTOMERS), 900)
        ],
    )
    conn.executemany(
        "INSERT OR IGNORE INTO related_products (product_id, related_id, score) VALUES (?, ?, ?)",
        [(p, rng.randint(1, PRODUCTS), rng.randint(1, 40)) for p in range(1, PRODUCTS + 1) for _ in range(8)],
    )
    conn.executemany(
        "INSERT INTO returns (order_id, product_id, quantity, reason, status, refund_cents, created_ms) "
        "VALUES (?, ?, 1, 'changed_mind', 'refunded', ?, ?)",
        [
            (rng.randint(1, ORDERS), rng.randint(1, PRODUCTS), rng.randint(5, 60) * 100, -rng.randint(1, 10**9))
            for _ in range(300)
        ],
    )


def gift_card(n: int) -> str:
    return f"GC{(n * 7_919) % 1_000_003:07d}"


def return_token(order_id: int) -> str:
    """The token in an order email's return link (the shop's ``returns.link_token``)."""
    h = 7
    for ch in f"{order_id}:{RETURNS_SECRET}":
        h = (h * 33 + ord(ch)) % 2_147_483_647
    return f"{h:08x}"


def _popular_product(rng: random.Random) -> int:
    return min(PRODUCTS, int(rng.paretovariate(1.2)))


ZONE_WEIGHTS = (0.78, 0.12, 0.10)


@dataclass(frozen=True)
class Moment:
    """What the traffic looks like at one instant, for the few route parameters that change during a scenario."""

    zones: tuple[float, float, float] = ZONE_WEIGHTS  # domestic, eu, international
    stale_links: bool = True  # whether dead share links (a crawler, an old newsletter) are being visited


NOW = Moment()


def _zone(rng: random.Random, weights: tuple[float, float, float] = ZONE_WEIGHTS) -> str:
    return rng.choices(("domestic", "eu", "international"), weights)[0]


def _customer(rng: random.Random) -> int:
    return rng.randint(1, CUSTOMERS)


def _cart(rng: random.Random) -> list[dict[str, int]]:
    return [{"product_id": rng.randint(1, PRODUCTS), "quantity": rng.randint(1, 3)} for _ in range(rng.randint(1, 3))]


def cart_extras(rng: random.Random, at: Moment = NOW) -> dict[str, Any]:
    """Coupon, zone and postcode for a quote or checkout. One cart in eight carries a code, a few of them stale."""
    coupon = None
    if rng.random() < 0.125:
        coupon = rng.choice([c[0] for c in COUPONS] + ["SUMMER20", "welcome10 "])
    return {
        "coupon": coupon,
        "zone": _zone(rng, at.zones),
        "postcode": f"{rng.randint(10, 99)}{rng.randint(0, 999):03d}",
    }


def checkout_extras(rng: random.Random, at: Moment = NOW) -> dict[str, Any]:
    """A quote's extras, plus a gift card on one checkout in thirty."""
    card = gift_card(rng.randint(1, GIFT_CARDS)) if rng.random() < 1 / 30 else None
    return cart_extras(rng, at) | {"gift_card": card}


def _reviews_page(rng: random.Random, at: Moment = NOW) -> tuple[dict[str, Any], str]:
    product, page = _popular_product(rng), rng.choices((1, 2, 3), (0.85, 0.1, 0.05))[0]
    return {"product_id": product, "page": page}, f"/products/{product}/reviews?page={page}"


def _post_review(rng: random.Random, at: Moment = NOW) -> tuple[dict[str, Any], str]:
    params = {
        "customer_id": _customer(rng),
        "product_id": _popular_product(rng),
        "rating": rng.choices((1, 2, 3, 4, 5), (1, 1, 2, 4, 6))[0],
        "body": rng.choice(_REVIEW_BODIES),
    }
    return params, "/reviews"


SORT_SHARES = (("relevance", 0.86), ("price_asc", 0.07), ("newest", 0.05), ("rating", 0.02))


def _search(rng: random.Random, at: Moment = NOW) -> tuple[dict[str, Any], str]:
    words = [rng.choice(_NOUNS)]
    if rng.random() < 0.4:
        words.insert(0, rng.choice(_ADJECTIVES + _TAGS))
    q = " ".join(words)
    sort = rng.choices([s for s, _ in SORT_SHARES], [w for _, w in SORT_SHARES])[0]
    page = 1 if rng.random() < 0.9 else 2
    return {"q": q, "page": page, "sort": sort}, f"/search?q={q.replace(' ', '+')}&sort={sort}&page={page}"


def _quote(rng: random.Random, at: Moment) -> tuple[dict[str, Any], str]:
    return {"customer_id": _customer(rng), "items": _cart(rng)} | cart_extras(rng, at), "/cart/quote"


def _wishlist(rng: random.Random, at: Moment = NOW) -> tuple[dict[str, Any], str]:
    customer = _customer(rng)
    return {"customer_id": customer}, f"/wishlist?customer_id={customer}"


def _save(rng: random.Random, at: Moment = NOW) -> tuple[dict[str, Any], str]:
    return {"customer_id": _customer(rng), "product_id": _popular_product(rng)}, "/wishlist"


def _shared(rng: random.Random, at: Moment) -> tuple[dict[str, Any], str]:
    """Old beta share links: some still point at a wishlist, most were for accounts that never kept theirs."""
    live = rng.random() < 0.3
    token = (
        share_token(rng.randint(1, SHARED_WISHLISTS)) if live or not at.stale_links else f"{rng.getrandbits(40):010x}"
    )
    return {"token": token}, f"/wishlist/shared/{token}"


def _account(rng: random.Random, at: Moment = NOW) -> tuple[dict[str, Any], str]:
    customer = _customer(rng)
    return {"customer_id": customer}, f"/account?customer_id={customer}"


def _carrier_webhook(rng: random.Random, at: Moment = NOW) -> tuple[dict[str, Any], str]:
    order = rng.randint(1, ORDERS) if rng.random() < 0.995 else ORDERS + rng.randint(1, 50_000)
    tracking = tracking_number(order)
    status = rng.choice(("in_transit", "out_for_delivery", "delivered"))
    params = {"tracking_number": tracking, "status": status, "signature_hex": carrier_signature(tracking, status)}
    return params, "/webhooks/carrier"


def _daily_report(rng: random.Random, at: Moment = NOW) -> tuple[dict[str, Any], str]:
    days = 0 if rng.random() < 0.8 else rng.randint(1, 7)
    return {"days_ago": days}, f"/admin/reports/daily?days_ago={days}"


def _product_and_zone(rng: random.Random, at: Moment = NOW) -> tuple[dict[str, Any], str]:
    product, zone = _popular_product(rng), _zone(rng)
    return {"product_id": product, "zone": zone}, f"/products/{product}/availability?zone={zone}"


def _related(rng: random.Random, at: Moment = NOW) -> tuple[dict[str, Any], str]:
    product = _popular_product(rng)
    return {"product_id": product}, f"/products/{product}/related"


def _for_customer(path: str) -> Callable[[random.Random, Moment], tuple[dict[str, Any], str]]:
    def make(rng: random.Random, at: Moment = NOW) -> tuple[dict[str, Any], str]:
        customer = _customer(rng)
        return {"customer_id": customer}, f"{path}?customer_id={customer}"

    return make


def _set_preferences(rng: random.Random, at: Moment = NOW) -> tuple[dict[str, Any], str]:
    changes = {rng.choice(("marketing", "price_drops", "order_updates")): rng.random() < 0.5}
    return {"customer_id": _customer(rng), "changes": changes}, "/account/preferences"


def _return(rng: random.Random, at: Moment = NOW) -> tuple[dict[str, Any], str]:
    order = rng.randint(1, ORDERS)
    params = {
        "order_id": order,
        "line": 1 if rng.random() < 0.8 else 2,
        "quantity": 1,
        "reason": rng.choice(("too_small", "too_large", "damaged", "not_as_described", "changed_mind")),
        "token": return_token(order),
    }
    return params, "/returns"


def _gift_card(rng: random.Random, at: Moment = NOW) -> tuple[dict[str, Any], str]:
    code = gift_card(rng.randint(1, GIFT_CARDS)) if rng.random() < 0.8 else f"GC{rng.randint(0, 9_999_999):07d}"
    return {"code": code}, f"/giftcards/{code}"


LARGE_ROUTE_PARAMS: dict[str, Callable[[random.Random, Moment], tuple[dict[str, Any], str]]] = {
    "GET /products/{id}/reviews": _reviews_page,
    "GET /products/{id}/availability": _product_and_zone,
    "GET /products/{id}/related": _related,
    "GET /account/points": _for_customer("/account/points"),
    "GET /account/preferences": _for_customer("/account/preferences"),
    "POST /account/preferences": _set_preferences,
    "GET /returns": _for_customer("/returns"),
    "POST /returns": _return,
    "GET /giftcards/{code}": _gift_card,
    "GET /feeds/products": lambda rng, at: ({}, "/feeds/products"),
    "POST /reviews": _post_review,
    "GET /search": _search,
    "POST /cart/quote": _quote,
    "GET /wishlist": _wishlist,
    "POST /wishlist": _save,
    "GET /wishlist/shared/{token}": _shared,
    "GET /account": _account,
    "POST /webhooks/carrier": _carrier_webhook,
    "GET /admin/reports/daily": _daily_report,
    "GET /health": lambda rng, at: ({}, "/health"),
}
"""Parameters for the routes the small shop does not have. Product pages, order history and checkout keep theirs."""
