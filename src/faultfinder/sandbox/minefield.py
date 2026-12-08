"""The minefield tier's larger service: its dormant defects and its ordinary deploys.

**Dormant defects** are real bugs that a reviewer would flag, written into the service before the
incident window (they are part of the initial import), each one harmless in every incident where it is
dormant: its trigger never happens there. ``DormantDefect.dormant_in`` says how a test proves that from
the incident's own deploys and telemetry. An agent that reports the first textbook pattern it reads in
the code (a hand-acquired connection, a missing index, a retry loop, a long timeout) is wrong.

**Ordinary deploys** are the larger service's innocent commits: small config changes, refactors, a
new module. Some are large on purpose: "blame the biggest change" must not work. Every one applies with
every other one and with every dormant defect (tests apply them all together).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from faultfinder.sandbox.changes import Edit
from faultfinder.sandbox.fault_kit import FaultCommit

if TYPE_CHECKING:
    from faultfinder.sandbox.scenario import Incident  # scenario imports this module


Configs = list[dict[str, Any]]


@dataclass(frozen=True)
class DormantDefect:
    name: str
    what: str  # the defect, as a reviewer would write it up
    edits: tuple[Edit, ...]  # applied to the clean service before the initial import
    dormant_because: str
    # Given every config deployed in the incident and what the agent can see of it (logs and metrics): True
    # when the defect's trigger never occurred, so the defect cannot have contributed.
    dormant_in: Callable[[Configs, Incident], bool]


def _flag_off(name: str) -> Callable[[Configs, Incident], bool]:
    def check(configs: Configs, incident: Incident) -> bool:
        return all(not c.get("flags", {}).get(name, False) for c in configs)

    return check


def _no_slow_query_on(table: str) -> Callable[[Configs, Incident], bool]:
    def check(configs: Configs, incident: Incident) -> bool:
        return not any(
            line.event == "db.slow_query" and f"FROM {table}" in str(line.fields.get("statement"))
            for line in incident.logs
        )

    return check


def _partners_healthy(configs: Configs, incident: Incident) -> bool:
    failed = [s for s in incident.series if s.name == "partner_calls" and ("outcome", "ok") not in s.labels]
    return all(not p for s in failed for p in s.points) and not any(
        line.event == "exports.delivery_failed" for line in incident.logs
    )


def _express_off(configs: Configs, incident: Incident) -> bool:
    express = [s for s in incident.series if ("service", "express") in s.labels]
    return _flag_off("express_quotes")(configs, incident) and not express


_SHARED_CLEAN = (
    "    with rt.pool.connection() as conn:\n"
    '        owner = conn.execute("SELECT customer_id FROM wishlist_shares WHERE token = ?", (token,))\n'
    "        if not owner:\n"
    '            raise NotFound(f"no shared wishlist {token}")\n'
    '        rows = items_for(conn, owner[0]["customer_id"])\n'
)
_SHARED_LEAK = (
    "    conn = rt.pool.acquire()\n"
    '    owner = conn.execute("SELECT customer_id FROM wishlist_shares WHERE token = ?", (token,))\n'
    "    if not owner:\n"
    '        raise NotFound(f"no shared wishlist {token}")\n'
    '    rows = items_for(conn, owner[0]["customer_id"])\n'
    "    rt.pool.release(conn)\n"
)
SHARED_WISHLIST_LEAK = Edit(path="shop/wishlist.py", old=_SHARED_CLEAN, new=_SHARED_LEAK)

_POST = 'rt.partners.post(event["partner"], event["topic"], event["payload"], timeout_ms=settings["timeout_ms"])\n'
_FAILED_FIELDS = (
    '"exports.delivery_failed",\n',
    'outbox_id=event["id"],\n',
    'partner=event["partner"],\n',
    "attempts=attempts,\n",
    "error=str(exc),\n",
)
_DELIVER_CLEAN = (
    '    attempts = event["attempts"] + 1\n'
    "    try:\n"
    f"        {_POST}"
    "    except (TimeoutError, ConnectionError) as exc:\n"
    "        rt.log.warning(\n" + "".join(f"            {field}" for field in _FAILED_FIELDS) + "        )\n"
    "        with rt.pool.connection() as conn:\n"
    '            if attempts >= settings["max_attempts"]:\n'
    '                mark(conn, event["id"], "dead", attempts)\n'
    "            else:\n"
    '                wait_ms = settings["retry_base_s"] * 1000 * 2 ** (attempts - 1)\n'
    '                mark(conn, event["id"], "pending", attempts, rt.now_ms() + wait_ms)\n'
    "        return False\n"
)
_DELIVER_HAMMER = (
    '    attempts = event["attempts"]\n'
    '    for _ in range(settings["max_attempts"]):\n'
    "        attempts += 1\n"
    "        try:\n"
    f"            {_POST}"
    "            break\n"
    "        except (TimeoutError, ConnectionError) as exc:\n"
    "            rt.log.warning(\n"
    + "".join(f"                {field}" for field in _FAILED_FIELDS)
    + "            )\n"
    "    else:\n"
    "        with rt.pool.connection() as conn:\n"
    '            mark(conn, event["id"], "dead", attempts)\n'
    "        return False\n"
)
_PRICE_DROP_CLEAN = (
    '            (payload["product_id"],),\n'
    "        )\n"
    "    for row in rows:\n"
    "        rt.mailer.send(int(row[\"customer_id\"]), f\"{row['name']} is now {row['price_cents'] / 100:.2f}\")\n"
)
_PRICE_DROP_HELD = (
    '            (payload["product_id"],),\n'
    "        )\n"
    "        for row in rows:\n"
    "            rt.mailer.send(int(row[\"customer_id\"]), f\"{row['name']} is now {row['price_cents'] / 100:.2f}\")\n"
)

DORMANT: dict[str, DormantDefect] = {
    d.name: d
    for d in (
        DormantDefect(
            "shared_wishlist_leak",
            "wishlist.shared acquires a connection by hand and raises NotFound for an unknown token before "
            "releasing it, so every unknown share link would leak a pooled connection.",
            (SHARED_WISHLIST_LEAK,),
            "the shared_wishlists flag is off, so the handler returns 404 before it touches the pool",
            _flag_off("shared_wishlists"),
        ),
        DormantDefect(
            "coupon_code_unindexed",
            "coupons has no index on code, so every coupon lookup scans the table, and nothing stops two "
            "coupons sharing a code.",
            (
                Edit(
                    path="shop/migrations/0004_coupons.sql",
                    old="CREATE UNIQUE INDEX idx_coupons_code ON coupons (code);\n",
                    new="",
                ),
            ),
            "the table holds six coupons, so the scan costs about a millisecond and never reaches the slow-query log",
            _no_slow_query_on("coupons"),
        ),
        DormantDefect(
            "export_retry_no_backoff",
            "exports.deliver retries a failed partner call immediately, up to max_attempts times in a row "
            "with no wait, blocking the worker for up to ten seconds per event and dead-lettering an event "
            "after a few seconds of partner trouble.",
            (Edit(path="shop/exports.py", old=_DELIVER_CLEAN, new=_DELIVER_HAMMER),),
            "every partner call succeeds, so the retry loop never runs a second time",
            _partners_healthy,
        ),
        DormantDefect(
            "express_timeout_too_long",
            "express_timeout_ms is 8 s on a synchronous request path: longer than checkout's latency objective "
            "and longer than any client waits, so a slow express API would hold requests for seconds.",
            (Edit(path="shop/config.toml", old="express_timeout_ms = 2500", new="express_timeout_ms = 8000"),),
            "the express_quotes flag is off, so no quote uses the express service",
            _express_off,
        ),
        DormantDefect(
            "price_drop_mail_in_connection",
            "notify_price_drop sends one email per wishlister while still holding its pooled connection, so a "
            "popular product's price drop would hold a connection for seconds.",
            (Edit(path="shop/worker.py", old=_PRICE_DROP_CLEAN, new=_PRICE_DROP_HELD),),
            "the price_drop_emails flag is off and the warehouse feed sends no prices, so the job never runs",
            _flag_off("price_drop_emails"),
        ),
    )
}


# Ordinary deploys ------------------------------------------------------------------------------------

_MODERATION = '''\
"""Review moderation: decide whether a review is published straight away or held for a person.

Held words come from the config. A review is also held when it carries a link (spam, nearly always) or
when it is mostly capitals.
"""

from __future__ import annotations

from collections.abc import Sequence

from . import util

LINK_MARKERS = ("http://", "https://", "www.")


def has_link(body: str) -> bool:
    lowered = body.lower()
    return any(marker in lowered for marker in LINK_MARKERS)


def shouting(body: str) -> bool:
    letters = [ch for ch in body if ch.isalpha()]
    return len(letters) >= 20 and sum(ch.isupper() for ch in letters) / len(letters) > 0.7


def status(body: str, held_words: Sequence[str]) -> str:
    words = set(util.words(body))
    if words & set(held_words) or has_link(body) or shouting(body):
        return "held"
    return "published"
'''

_MODERATION_STATUS = (
    "def moderation_status(rt: Runtime, body: str) -> str:\n"
    '    """Reviews that mention money or lawyers go to a person first; '
    'the rest are published straight away."""\n'
    '    held = rt.config["reviews"]["held_words"]\n'
    '    return "held" if any(word in util.words(body) for word in held) else "published"\n'
    "\n\n"
)


NOISE: dict[str, FaultCommit] = {
    "product_cache_ttl": FaultCommit(
        "tom",
        "Cache product pages for two and a half minutes",
        (Edit(path="shop/config.toml", old="product_ttl_s = 120", new="product_ttl_s = 150"),),
    ),
    "held_words_chargeback": FaultCommit(
        "lena",
        "reviews: hold reviews that mention chargebacks",
        (
            Edit(
                path="shop/config.toml",
                old='held_words = ["refund", "scam", "lawyer"]',
                new='held_words = ["refund", "scam", "lawyer", "chargeback"]',
            ),
        ),
    ),
    "search_max_terms": FaultCommit(
        "priya",
        "search: allow five words per query",
        (Edit(path="shop/config.toml", old="max_terms = 4", new="max_terms = 5"),),
    ),
    "exports_batch_size": FaultCommit(
        "dana",
        "exports: claim twenty events per batch",
        (Edit(path="shop/config.toml", old="batch_size = 10", new="batch_size = 20"),),
    ),
    "reviews_page_size": FaultCommit(
        "marco",
        "reviews: twelve reviews per page to fill the new grid",
        (Edit(path="shop/config.toml", old="page_size = 10\nmin_body_chars", new="page_size = 12\nmin_body_chars"),),
    ),
    "wishlist_max_items": FaultCommit(
        "sam",
        "wishlist: show the latest 100 saved items",
        (Edit(path="shop/wishlist.py", old="MAX_ITEMS = 200", new="MAX_ITEMS = 100"),),
    ),
    "cart_max_lines": FaultCommit(
        "marco",
        "carts: allow 25 lines per cart for trade customers",
        (Edit(path="shop/carts.py", old="MAX_LINES = 20", new="MAX_LINES = 25"),),
    ),
    "coupon_dashes": FaultCommit(
        "lena",
        "coupons: ignore dashes typed inside a code",
        (
            Edit(
                path="shop/coupons.py",
                old='    return "".join(code.split()).upper()\n',
                new='    return "".join(code.split()).replace("-", "").upper()\n',
            ),
        ),
    ),
    "words_apostrophes": FaultCommit(
        "priya",
        "util: keep apostrophes inside search words",
        (
            Edit(
                path="shop/util.py",
                old='        if ch.isalnum() or (ch == "-" and current):\n',
                new='        if ch.isalnum() or (ch in "-\'" and current):\n',
            ),
            Edit(
                path="shop/util.py",
                old='            out.append(current.strip("-"))\n',
                new='            out.append(current.strip("-\'"))\n',
            ),
            Edit(
                path="shop/util.py",
                old='        out.append(current.strip("-"))\n    return',
                new='        out.append(current.strip("-\'"))\n    return',
            ),
        ),
    ),
    "webhook_delivered_log": FaultCommit(
        "sam",
        "webhooks: log each delivered parcel",
        (
            Edit(
                path="shop/webhooks.py",
                old='        if status == "delivered":\n',
                new='        if status == "delivered":\n'
                '            rt.log.info("shipment.delivered", order_id=order_id, tracking_number=tracking_number)\n',
            ),
        ),
    ),
    "admin_failed_share": FaultCommit(
        "dana",
        "admin: show the share of failed payments in the daily report",
        (
            Edit(
                path="shop/admin.py",
                old='    return {"orders": row["orders"], "revenue_cents": row["revenue"], '
                '"payment_failed": row["failed"] or 0}\n',
                new='    failed = row["failed"] or 0\n'
                "    return {\n"
                '        "orders": row["orders"],\n'
                '        "revenue_cents": row["revenue"],\n'
                '        "payment_failed": failed,\n'
                '        "payment_failed_share": round(failed / row["orders"], 3) if row["orders"] else 0.0,\n'
                "    }\n",
            ),
        ),
    ),
    "checkout_log_zone": FaultCommit(
        "tom",
        "checkout: log the shipping zone with each completed order",
        (
            Edit(
                path="shop/api.py",
                old='    rt.log.info("checkout.completed", order_id=order_id, total_cents=total)\n',
                new='    rt.log.info("checkout.completed", order_id=order_id, total_cents=total, zone=zone)\n',
            ),
        ),
    ),
    "receipt_wording": FaultCommit(
        "priya",
        "Friendlier receipt subject line",
        (Edit(path="shop/worker.py", old='f"Receipt for order {', new='f"Thanks for your order! Receipt for order {'),),
    ),
    "search_tag_order": FaultCommit(
        "priya",
        "search: list each product's tags in a stable order",
        (
            Edit(
                path="shop/search.py",
                old="WHERE product_id IN ({marks}) ORDER BY tag",
                new="WHERE product_id IN ({marks}) ORDER BY product_id, tag",
            ),
        ),
    ),
    "shipping_zone_aliases": FaultCommit(
        "dana",
        "shipping: accept the zone names the mobile app sends",
        (
            Edit(
                path="shop/shipping.py",
                old='ZONES = ("domestic", "eu", "international")\n',
                new='ZONES = ("domestic", "eu", "international")\n'
                'ALIASES = {"home": "domestic", "europe": "eu", "world": "international"}\n',
            ),
            Edit(
                path="shop/shipping.py",
                old='    settings = rt.config["shipping"]\n    if zone not in ZONES:\n',
                new='    settings = rt.config["shipping"]\n'
                "    zone = ALIASES.get(zone, zone)\n"
                "    if zone not in ZONES:\n",
            ),
        ),
    ),
    "moderation_module": FaultCommit(
        "lena",
        "reviews: move moderation into its own module; hold links and shouting",
        (
            Edit(path="shop/moderation.py", old="", new=_MODERATION),
            Edit(
                path="shop/reviews.py",
                old="from . import db, outbox, util\n",
                new="from . import db, moderation, outbox, util\n",
            ),
            Edit(
                path="shop/reviews.py",
                old=_MODERATION_STATUS,
                new="",
            ),
            Edit(
                path="shop/reviews.py",
                old="    status = moderation_status(rt, body)\n",
                new='    status = moderation.status(body, settings["held_words"])\n',
            ),
        ),
    ),
    "orders_page_twelve": FaultCommit(
        "tom",
        "orders: show the last twelve orders",
        (
            Edit(
                path="shop/api.py",
                old="recent_orders(conn, customer_id, limit=10)",
                new="recent_orders(conn, customer_id, limit=12)",
            ),
        ),
    ),
    "low_stock_three": FaultCommit(
        "dana",
        "availability: call stock low at three units, not five",
        (Edit(path="shop/availability.py", old="LOW_STOCK = 5", new="LOW_STOCK = 3"),),
    ),
    "feed_ttl_ten_minutes": FaultCommit(
        "priya",
        "feeds: comparison sites poll every ten minutes, cache the feed that long",
        (Edit(path="shop/feeds.py", old="FEED_TTL_S = 300", new="FEED_TTL_S = 600"),),
    ),
    "gift_card_history": FaultCommit(
        "sam",
        "gift cards: show the last ten ledger entries",
        (
            Edit(
                path="shop/giftcards.py",
                old="FROM gift_card_ledger WHERE code = ? ORDER BY id DESC LIMIT 5",
                new="FROM gift_card_ledger WHERE code = ? ORDER BY id DESC LIMIT 10",
            ),
        ),
    ),
    "loyalty_gold_threshold": FaultCommit(
        "marco",
        "loyalty: gold starts at 2,500 points",
        (Edit(path="shop/loyalty.py", old='(2_000, "gold")', new='(2_500, "gold")'),),
    ),
    "related_eight": FaultCommit(
        "lena",
        "related: show eight products under 'customers also bought'",
        (Edit(path="shop/related.py", old="SHOWN = 6", new="SHOWN = 8"),),
    ),
    "return_reason_late": FaultCommit(
        "dana",
        "returns: accept 'arrived late' as a reason",
        (
            Edit(
                path="shop/returns.py",
                old='REASONS = ("too_small", "too_large", "damaged", "not_as_described", "changed_mind")',
                new='REASONS = ("too_small", "too_large", "damaged", "not_as_described", "changed_mind", '
                '"arrived_late")',
            ),
        ),
    ),
    "rating_cache_ten_minutes": FaultCommit(
        "tom",
        "Cache rating summaries for ten minutes",
        (Edit(path="shop/config.toml", old="rating_ttl_s = 300", new="rating_ttl_s = 600"),),
    ),
    "exports_timeout_three_seconds": FaultCommit(
        "sam",
        "exports: give partners three seconds to answer",
        (Edit(path="shop/config.toml", old="timeout_ms = 2000", new="timeout_ms = 3000"),),
    ),
    "preferences_docstring": FaultCommit(
        "priya",
        "preferences: say that receipts ignore them",
        (
            Edit(
                path="shop/preferences.py",
                old='marketing off."""',
                new='marketing off.\n\nReceipts and return labels are always sent; these govern optional email.\n"""',
            ),
        ),
    ),
    "account_review_count": FaultCommit(
        "sam",
        "account: count only published reviews in the header",
        (
            Edit(
                path="shop/accounts.py",
                old='"(SELECT count(*) FROM reviews WHERE customer_id = ?) AS reviews",',
                new="\"(SELECT count(*) FROM reviews WHERE customer_id = ? AND status = 'published') AS reviews\",",
            ),
        ),
    ),
}
