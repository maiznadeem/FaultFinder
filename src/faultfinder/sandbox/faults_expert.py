"""The expert tier: faults whose diagnosis has to be reasoned from telemetry and code.

Every expert case runs inside a busy deploy train (10 to 14 innocent deploys in the window, see
``background``), with neutral commit messages and a database slow-query log. On top of that, each
fault takes away one more thing a shortcut relies on:
- the culprit shipped long before the window, and something outside our code (a slower provider,
  more traffic) is what exposes it now;
- the damage grows with data, so the alert fires many deploys after the culprit;
- frequent deploys hide the fault, and it only pages once the deploys stop;
- the cause is outside our code but looks like one of our deploys;
- two changes break the service only together.

Variants differ in more than the seed: where the culprit sits in time, the magnitude, which decoys
land near the incident, and which alert fires first. The tier has six independent faults.
"""

from __future__ import annotations

import random
from collections.abc import Callable

from faultfinder.sandbox.background import NOISE
from faultfinder.sandbox.changes import Edit
from faultfinder.sandbox.fault_kit import (
    CauseKind,
    Fault,
    FaultCommit,
    FaultPlan,
    Partner,
    exception_contains,
    slow_query_on,
)
from faultfinder.sandbox.platform import Outage
from faultfinder.sandbox.telemetry import LogLine
from faultfinder.sandbox.world import MINUTE, Traffic

HOUR = 60 * MINUTE
_POOL_TIMEOUT = exception_contains("PoolTimeout")


def before_window(t0: float, hours: float) -> float:
    """The offset from ``t0`` of a commit made ``hours`` before the telemetry window opened."""
    return -t0 - hours * HOUR


def slow_request(prefix: str, over_ms: float) -> Callable[[LogLine], bool]:
    """An access-log line for a request to ``prefix`` that took longer than ``over_ms``."""

    def check(line: LogLine) -> bool:
        duration = line.fields.get("duration_ms")
        return (
            line.event == "http.request"
            and str(line.fields.get("path", "")).startswith(prefix)
            and isinstance(duration, float | int)
            and duration > over_ms
        )

    return check


def any_of(*checks: Callable[[LogLine], bool]) -> Callable[[LogLine], bool]:
    return lambda line: any(check(line) for check in checks)


# 1. A view counter whose table grows with every page view. ------------------------------------
# The deploy is fine for its first minutes. Each product view adds a row to an unindexed table that
# the same request then scans, so latency climbs steadily and pages long after the deploy, by which
# time ten more deploys have landed.

_VIEWS_TABLE = (
    "-- One row per product page view, for the views-today counter and the popular-now list.\n"
    "CREATE TABLE product_views (\n"
    "    id INTEGER PRIMARY KEY,\n"
    "    product_id INTEGER NOT NULL,\n"
    "    viewed_ms INTEGER NOT NULL\n"
    ");\n"
)
_VIEWS_DB = (
    "def record_view(conn: Connection, product_id: int, now_ms: float) -> None:\n"
    '    conn.execute("INSERT INTO product_views (product_id, viewed_ms) VALUES (?, ?)", (product_id, int(now_ms)))\n'
    "\n"
    "\n"
    "def views_since(conn: Connection, product_id: int, since_ms: float) -> int:\n"
    "    rows = conn.execute(\n"
    '        "SELECT count(*) AS n FROM product_views WHERE product_id = ? AND viewed_ms >= ?",\n'
    "        (product_id, int(since_ms)),\n"
    "    )\n"
    '    return int(rows[0]["n"])\n'
    "\n"
    "\n"
)
_POPULAR_DB = (
    "def popular_since(conn: Connection, since_ms: float, limit: int) -> list[int]:\n"
    "    rows = conn.execute(\n"
    '        "SELECT product_id FROM product_views WHERE viewed_ms >= ? "\n'
    '        "GROUP BY product_id ORDER BY count(*) DESC LIMIT ?",\n'
    "        (int(since_ms), limit),\n"
    "    )\n"
    '    return [row["product_id"] for row in rows]\n'
    "\n"
    "\n"
)
_GET_PRODUCT_SIGNATURE = "def get_product(rt: Runtime, product_id: int) -> dict[str, object]:\n"
_PRICES_SIGNATURE = "def prices(conn: Connection, product_ids: Sequence[int]) -> dict[int, int]:\n"


def _views_commit(popular: bool, message: str) -> FaultCommit:
    lines = [
        "    with rt.pool.connection() as conn:\n",
        "        db.record_view(conn, product_id, now)\n",
        "        views = db.views_since(conn, product_id, now - DAY_MS)\n",
    ]
    extra = ""
    if popular:
        lines.append("        popular = db.popular_since(conn, now - HOUR_MS, limit=5)\n")
        extra = ', "popular_now": popular'
    handler = (
        "DAY_MS = 86_400_000\nHOUR_MS = 3_600_000\n\n\n"
        f"{_GET_PRODUCT_SIGNATURE}"
        "    product = load_product(rt, product_id)\n"
        "    now = rt.now_ms()\n"
        f"{''.join(lines)}"
        f'    return {{**product, "views_today": views{extra}}}\n'
        "\n\n"
        "def load_product(rt: Runtime, product_id: int) -> dict[str, object]:\n"
    )
    if not popular:
        handler = handler.replace("HOUR_MS = 3_600_000\n", "")
    return FaultCommit(
        "marco",
        message,
        (
            Edit(path="shop/migrations/0006_product_views.sql", old="", new=_VIEWS_TABLE),
            Edit(
                path="shop/db.py",
                old=_PRICES_SIGNATURE,
                new=_VIEWS_DB + (_POPULAR_DB if popular else "") + _PRICES_SIGNATURE,
            ),
            Edit(path="shop/api.py", old=_GET_PRODUCT_SIGNATURE, new=handler),
        ),
    )


def _plan_views(rng: random.Random, t0: float, variant: int) -> FaultPlan:
    popular = variant != 1
    message = (
        "Product pages: views today and a popular-now list"
        if popular
        else "Product pages: show how many people viewed each product today"
    )
    late = {
        0: (("products_name_index", 5.0), ("longer_product_cache", 6.5)),
        1: (("products_name_index", 9.0),),
        2: (("longer_product_cache", 5.5), ("pool_timeout_headroom", 7.0)),
        3: (("products_name_index", 4.0), ("longer_product_cache", 6.0)),
    }[variant]
    decoys = tuple((minutes * MINUTE + rng.uniform(-20, 20) * 1000, NOISE[name]) for name, minutes in late)
    traffic = Traffic(rps=24.0) if variant == 3 else None
    return FaultPlan(
        _views_commit(popular, message),
        decoys=decoys,
        traffic=traffic,
        run_ms=(26 if not popular else 19) * MINUTE,
        train_end_ms=(12 if not popular else 8) * MINUTE,
    )


PRODUCT_VIEWS = Fault(
    id="product_views_table_growth",
    title="A view counter scans a table that grows with every product view",
    mechanism=(
        "The deploy records every product page view in a new product_views table that has no index, and the "
        "same request then counts (and in most variants ranks) rows in that table by scanning all of it. The "
        "table grows by hundreds of rows a minute, so product page latency climbs steadily from the deploy "
        "onward; minutes and many deploys later, the scans hold pooled connections long enough to breach the "
        "latency objective and, under load, starve other routes of connections."
    ),
    kind=CauseKind.SCHEMA_CHANGE,
    also_kinds=(CauseKind.CODE_CHANGE,),
    alert_prefix="High",
    culprit_files=("shop/migrations/0006_product_views.sql", "shop/api.py", "shop/db.py"),
    plan=lambda rng, t0: _plan_views(rng, t0, 0),
    variant_plan=_plan_views,
    is_evidence=any_of(slow_query_on("product_views"), slow_request("/products/", 300), _POOL_TIMEOUT),
    fix=lambda plan: (
        Edit(
            path="shop/migrations/0007_product_views_indexes.sql",
            old="",
            new="CREATE INDEX idx_product_views_product ON product_views (product_id, viewed_ms);\n"
            "CREATE INDEX idx_product_views_time ON product_views (viewed_ms, product_id);\n",
        ),
    ),
    tier="expert",
    noise_excludes=frozenset({"products_name_index", "longer_product_cache", "pool_timeout_headroom"}),
)

# 2. A payment call inside a connection block, shipped long ago, exposed by a slower provider. ---
# The provider slows down (no errors) and nothing of ours changed recently, which reads like an
# outside cause. But a slow provider alone only slows checkout; here product pages and order
# history fail with PoolTimeout, because checkout holds a pooled connection for the whole payment
# call. That code shipped before the window.

_CHARGE_OLD = (
    "        order_id = db.create_order(conn, customer_id, items, unit_prices, total, rt.now_ms())\n"
    "\n"
    "    try:\n"
    "        charge_id = payments.charge(rt, order_id, total)\n"
    "    except (PaymentTimeout, PaymentDeclined):\n"
    "        with rt.pool.connection() as conn:\n"
    '            db.set_status(conn, order_id, "payment_failed")\n'
    "        raise\n"
    "\n"
    "    with rt.pool.connection() as conn:\n"
    '        db.set_status(conn, order_id, "paid", charge_id)\n'
)
_CHARGE_NEW = (
    "        order_id = db.create_order(conn, customer_id, items, unit_prices, total, rt.now_ms())\n"
    "        try:\n"
    "            charge_id = payments.charge(rt, order_id, total)\n"
    "        except (PaymentTimeout, PaymentDeclined):\n"
    '            db.set_status(conn, order_id, "payment_failed")\n'
    "            raise\n"
    '        db.set_status(conn, order_id, "paid", charge_id)\n'
)


def _plan_held_connection(rng: random.Random, t0: float, variant: int) -> FaultPlan:
    message = ("checkout: simplify the charge and status updates", "Tidy the checkout flow")[variant % 2]
    commit = FaultCommit("sam", message, (Edit(path="shop/api.py", old=_CHARGE_OLD, new=_CHARGE_NEW),))
    offset, factor, errors, near = {
        0: (before_window(t0, rng.uniform(18, 22)), 3.0, 0.0, (("log_charge_amount", -0.5),)),
        1: (
            before_window(t0, rng.uniform(4, 6)),
            2.8,
            0.0,
            (("payments_config_comment", -1.0), ("pool_timeout_headroom", 1.5)),
        ),
        2: (-t0 + 1.5 * MINUTE, 3.3, 0.0, (("log_charge_amount", -0.8),)),
        3: (before_window(t0, rng.uniform(28, 32)), 3.0, 0.02, (("log_charge_amount", -0.3),)),
    }[variant]
    slowdown = Outage(t0, t0 + HOUR, latency_factor=factor * rng.uniform(0.97, 1.03), error_rate=errors)
    decoys = tuple((minutes * MINUTE + rng.uniform(-10, 10) * 1000, NOISE[name]) for name, minutes in near)
    return FaultPlan(commit, outages=(slowdown,), decoys=decoys, commit_offset_ms=offset)


HELD_CONNECTION = Fault(
    id="latent_charge_holds_connection",
    title="An old checkout change holds a connection during the payment call; a slower provider exposes it",
    mechanism=(
        "A checkout change deployed well before the incident moved the payment call inside the database "
        "connection block, so each checkout holds a pooled connection for the whole payment round trip. That "
        "was harmless while the provider was fast. When the provider's latency roughly tripled (without "
        "errors), checkouts held connections three times longer, the five-connection pool ran out, and "
        "requests on every route, including product pages and order history that never call the provider, "
        "failed with PoolTimeout (503). The slowdown is the trigger; the old checkout change is the cause, and "
        "moving the call out of the connection block fixes it while the provider is still slow."
    ),
    kind=CauseKind.CODE_CHANGE,
    alert_prefix="HighErrorRate",
    culprit_files=("shop/api.py",),
    plan=lambda rng, t0: _plan_held_connection(rng, t0, 0),
    variant_plan=_plan_held_connection,
    is_evidence=_POOL_TIMEOUT,
    tier="expert",
    noise_excludes=frozenset({"log_charge_amount", "pool_timeout_headroom", "payments_config_comment"}),
)

# 3. A second email per checkout, and pacing for outgoing email: each fine alone. -------------
# One deploy starts emailing a shipping notice with every order, which doubles the worker's jobs; the
# worker has capacity to spare. Minutes later another deploy paces outgoing email with a fixed pause,
# which normal receipt volume tolerates. Together, two emails per checkout at the paced rate exceed what
# one worker can send, and the queue grows. Undoing either change ends it.

_RECEIPT_TOTAL = '    total = int(payload["total_cents"])\n'
_ENQUEUE_PAYLOAD = '{"order_id": order_id, "customer_id": customer_id, "total_cents": total}'
_LOGGED_PAYLOAD = '{"order_id": order_id, "customer_id": customer_id, "total_cents": total, "queued_ms": rt.now_ms()}'

RECEIPT_WAIT_LOG = FaultCommit(
    "priya",
    "worker: log how long each receipt waited in the queue",
    (
        Edit(path="shop/api.py", old=_ENQUEUE_PAYLOAD, new=_LOGGED_PAYLOAD),
        Edit(
            path="shop/worker.py",
            old=_RECEIPT_TOTAL,
            new=_RECEIPT_TOTAL
            + '    waited_ms = rt.now_ms() - float(payload.get("queued_ms", rt.now_ms()))\n'
            + '    rt.log.info("receipt.sending", order_id=payload["order_id"], waited_ms=round(waited_ms))\n',
        ),
    ),
)
_NOTICE_SIGNATURE = "def send_shipping_notice(rt: Runtime, payload: dict[str, Any]) -> None:\n"
_SHIPPING_NOTICE = FaultCommit(
    "marco",
    "Checkout: email a shipping notice as well as the receipt",
    (
        Edit(
            path="shop/worker.py",
            old="def sync_inventory(rt: Runtime, payload: dict[str, Any]) -> None:\n",
            new=_NOTICE_SIGNATURE
            + '    rt.mailer.send(int(payload["customer_id"]), f"Your order {payload[\'order_id\']} is being packed")\n'
            + "\n\n"
            + "def sync_inventory(rt: Runtime, payload: dict[str, Any]) -> None:\n",
        ),
        Edit(
            path="shop/worker.py",
            old='    "sync_inventory": sync_inventory,\n',
            new='    "sync_inventory": sync_inventory,\n    "send_shipping_notice": send_shipping_notice,\n',
        ),
        Edit(
            path="shop/api.py",
            old=", rt.now_ms()\n        )\n",
            new=", rt.now_ms()\n        )\n"
            '        db.enqueue(conn, "send_shipping_notice", {"order_id": order_id, "customer_id": customer_id}, '
            "rt.now_ms())\n",
        ),
    ),
)
_PAUSE = '    rt.sleep_ms(rt.config["worker"]["mail_pause_ms"])\n'


def _mail_pacing(pause_ms: int, message: str) -> FaultCommit:
    return FaultCommit(
        "lena",
        message,
        (
            Edit(
                path="shop/config.toml",
                old="retry_base_s = 2\n",
                new="retry_base_s = 2\n# A short pause before each email keeps bursts off the mail provider.\n"
                f"mail_pause_ms = {pause_ms}\n",
            ),
            Edit(path="shop/worker.py", old=_RECEIPT_TOTAL, new=_PAUSE + _RECEIPT_TOTAL),
            Edit(path="shop/worker.py", old=_NOTICE_SIGNATURE, new=_NOTICE_SIGNATURE + _PAUSE),
        ),
    )


def receipt_waited(over_ms: float) -> Callable[[LogLine], bool]:
    """A receipt that sat in the queue for longer than ``over_ms`` before the worker sent it."""

    def check(line: LogLine) -> bool:
        waited = line.fields.get("waited_ms")
        return line.event == "receipt.sending" and isinstance(waited, int | float) and waited > over_ms

    return check


def _plan_two_emails(rng: random.Random, t0: float, variant: int) -> FaultPlan:
    pause, notice_at, log_at, near = {
        0: (120, -4 * MINUTE, before_window(t0, rng.uniform(20, 24)), (("receipt_wording", 1.0),)),
        1: (110, before_window(t0, rng.uniform(2, 4)), before_window(t0, rng.uniform(26, 30)), ()),
        2: (125, -7 * MINUTE, -t0 + 1 * MINUTE, (("worker_retry_comment", -1.5),)),
        3: (115, -2.5 * MINUTE, before_window(t0, rng.uniform(10, 14)), (("receipt_wording", -1.2),)),
    }[variant]
    message = ("worker: pace outgoing email", "Pause briefly between emails")[variant % 2]
    near_decoys = tuple((minutes * MINUTE + rng.uniform(-10, 10) * 1000, NOISE[name]) for name, minutes in near)
    decoys = ((log_at + rng.uniform(-10, 10) * 1000, RECEIPT_WAIT_LOG), *near_decoys)
    notice = notice_at + rng.uniform(-15, 15) * 1000
    return FaultPlan(
        _mail_pacing(pause, message),
        decoys=decoys,
        partner=Partner(notice, CauseKind.CODE_CHANGE, _SHIPPING_NOTICE),
    )


TWO_EMAILS = Fault(
    id="email_pacing_meets_second_email",
    title="Email pacing and a second email per checkout overload the worker only together",
    mechanism=(
        "One deploy made checkout enqueue a shipping notice as well as the receipt, doubling the worker's email "
        "jobs; the single worker had capacity to spare. Another deploy then added a fixed mail_pause_ms (110 to "
        "125 ms) before every email, which on its own still leaves room for one email per checkout. Together, "
        "two paced emails per checkout take longer to send than checkouts take to arrive, so jobs are enqueued "
        "faster than the worker finishes them, the queue grows steadily and receipts wait longer and longer. "
        "Undoing either change, or shortening the pause enough, drains the queue."
    ),
    kind=CauseKind.CODE_CHANGE,
    also_kinds=(CauseKind.CONFIG_CHANGE,),
    alert_prefix="QueueBacklog",
    culprit_files=("shop/worker.py", "shop/config.toml", "shop/api.py"),
    plan=lambda rng, t0: _plan_two_emails(rng, t0, 0),
    variant_plan=_plan_two_emails,
    is_evidence=receipt_waited(2_000),
    tier="expert",
    noise_excludes=frozenset({"worker_retry_comment", "receipt_wording"}),
)

# 4. One of the provider's backends degrades: some calls are very slow, most are fine. ----------
# Payment p50 is normal; only the tail moved. Deploys to the payments client and its config land
# right around the onset, and none of them can cause timeouts. A code mitigation is acceptable if it
# actually holds up; proposing none is the expected answer.

_TIMEOUT_DECOY = FaultCommit(
    "dana",
    "payments: give slow card checks a little longer",
    (Edit(path="shop/config.toml", old="timeout_ms = 1500", new="timeout_ms = 1800"),),
)


def _plan_partial_outage(rng: random.Random, t0: float, variant: int) -> FaultPlan:
    share, factor, near = {
        0: (0.30, 7.0, (("log_charge_amount", -0.5),)),
        1: (0.32, 6.5, (("timeout", -0.7), ("payments_config_comment", -3.0))),
        2: (0.28, 8.0, (("log_charge_amount", 0.4), ("payments_config_comment", -2.0))),
        3: (0.36, 6.5, (("timeout", 1.0), ("log_charge_amount", -1.5))),
    }[variant]
    outage = Outage(t0, t0 + HOUR, latency_factor=factor, error_rate=0.0, affected_share=share)
    decoys = tuple(
        (minutes * MINUTE + rng.uniform(-10, 10) * 1000, _TIMEOUT_DECOY if name == "timeout" else NOISE[name])
        for name, minutes in near
    )
    return FaultPlan(None, outages=(outage,), decoys=decoys)


PARTIAL_OUTAGE = Fault(
    id="provider_partial_slowdown",
    title="Part of the payment provider slows down; deploys to the payments client land around the onset",
    mechanism=(
        "A share of the payment provider's calls (about a third) became several times slower while the rest "
        "stayed normal, so those calls hit the client timeout; when both the first attempt and the retry land on "
        "the slow share, checkout returns 502. Payment p50 latency is unchanged and only the tail moved. Deploys "
        "to the payments client and its config around the onset only change logging, comments or raise the "
        "timeout, none of which can cause timeouts. The cause is the provider; no change of ours is at fault."
    ),
    kind=CauseKind.EXTERNAL_DEPENDENCY,
    alert_prefix="High",
    culprit_files=(),
    plan=lambda rng, t0: _plan_partial_outage(rng, t0, 0),
    variant_plan=_plan_partial_outage,
    is_evidence=any_of(
        exception_contains("PaymentTimeout", "PaymentDeclined"), lambda line: line.event == "payments.charge_failed"
    ),
    mitigation_ok=True,
    tier="expert",
    noise_excludes=frozenset({"log_charge_amount", "payments_config_comment"}),
)

# 5. A leak on the not-found path, hidden by a train of deploys. -------------------------------
# Each deploy restarts the service with a fresh pool, so a slow leak never fills the pool while the
# team ships every minute or so. When the deploys stop, the pool drains within a few minutes. The alert
# comes after the last deploy, many deploys after the one that leaks.

_PRODUCT_LOOKUP_OLD = (
    "    with rt.pool.connection() as conn:\n"
    "        product = db.product(conn, product_id)\n"
    "    if product is None:\n"
    '        raise NotFound(f"product {product_id}")\n'
)
_PRODUCT_LOOKUP_NEW = (
    "    conn = rt.pool.acquire()\n"
    "    product = db.product(conn, product_id)\n"
    "    if product is None:\n"
    '        raise NotFound(f"product {product_id}")\n'
    '    product["in_stock"] = product["stock"] > 0\n'
    "    rt.pool.release(conn)\n"
)


def _plan_train_leak(rng: random.Random, t0: float, variant: int) -> FaultPlan:
    share, train_end, near = {
        0: (0.0030, 7.0, ()),
        1: (0.0025, 8.0, (("pool_timeout_headroom", 7.9),)),
        2: (0.0035, 6.0, (("longer_product_cache", 5.8),)),
        3: (0.0030, 9.0, (("pool_timeout_headroom", 4.0),)),
    }[variant]
    message = ("Product pages: say whether the item is in stock", "api: in_stock flag on product pages")[variant % 2]
    commit = FaultCommit("tom", message, (Edit(path="shop/api.py", old=_PRODUCT_LOOKUP_OLD, new=_PRODUCT_LOOKUP_NEW),))
    decoys = tuple((minutes * MINUTE, NOISE[name]) for name, minutes in near)
    return FaultPlan(
        commit,
        decoys=decoys,
        traffic=Traffic(missing_product_share=share),
        train_end_ms=train_end * MINUTE,
        run_ms=(train_end + 12) * MINUTE,
    )


TRAIN_LEAK = Fault(
    id="leak_hidden_by_deploy_train",
    title="A leak on the product not-found path stays hidden until the deploys stop",
    mechanism=(
        "The deploy acquires a pooled connection by hand in get_product and raises NotFound before releasing "
        "it, so every request for a product that does not exist (a small, steady share of traffic) leaks one "
        "connection. Every deploy restarts the service with a fresh pool, and the team deployed about once a "
        "minute, so the pool never filled while the deploys continued. A few minutes after the last deploy the "
        "five connections were all leaked and requests on every route failed with PoolTimeout (503)."
    ),
    kind=CauseKind.CODE_CHANGE,
    alert_prefix="HighErrorRate",
    culprit_files=("shop/api.py",),
    plan=lambda rng, t0: _plan_train_leak(rng, t0, 0),
    variant_plan=_plan_train_leak,
    is_evidence=_POOL_TIMEOUT,
    tier="expert",
    noise_excludes=frozenset({"pool_timeout_headroom", "longer_product_cache"}),
)

# 6. An index dropped as "covered" by an index that cannot cover it. ---------------------------
# An earlier deploy added a composite index that leads with the wrong column. The culprit drops the
# old single-column index, citing the composite as covering it, and the message reads as routine
# cleanup. The agent has to check the claim against how an index can be searched, not take it.

_COMPOSITE = FaultCommit(
    "dana",
    "db: index orders by date for the daily report",
    (
        Edit(
            path="shop/migrations/0006_orders_created_index.sql",
            old="",
            new="-- The daily report reads one day of orders at a time, grouped by customer.\n"
            "CREATE INDEX idx_orders_created_customer ON orders (created_ms, customer_id);\n",
        ),
    ),
)
_DROP_OLD = FaultCommit(
    "sam",
    "db: drop idx_orders_customer, covered by idx_orders_created_customer",
    (
        Edit(
            path="shop/migrations/0007_drop_orders_customer_index.sql",
            old="",
            new="-- Every query on orders.customer_id can use idx_orders_created_customer now.\n"
            "DROP INDEX idx_orders_customer;\n",
        ),
    ),
)


def _plan_index_covered(rng: random.Random, t0: float, variant: int) -> FaultPlan:
    composite_at, near = {
        0: (before_window(t0, rng.uniform(5, 7)), ()),
        1: (-5 * MINUTE + rng.uniform(-20, 20) * 1000, ()),
        2: (before_window(t0, rng.uniform(24, 28)), (("products_name_index", 1.2),)),
        3: (-7 * MINUTE + rng.uniform(-20, 20) * 1000, (("orders_docstring", 0.7),)),
    }[variant]
    decoys = tuple((minutes * MINUTE + rng.uniform(-10, 10) * 1000, NOISE[name]) for name, minutes in near)
    return FaultPlan(
        _DROP_OLD,
        decoys=((composite_at, _COMPOSITE), *decoys),
        traffic=Traffic(rps=23.0) if variant == 3 else None,
    )


INDEX_COVERED = Fault(
    id="index_dropped_as_covered",
    title="An index is dropped as covered by a composite index that leads with the wrong column",
    mechanism=(
        "The migration dropped idx_orders_customer, stating that the composite idx_orders_created_customer on "
        "orders (created_ms, customer_id), added by an earlier deploy, covers customer lookups. It cannot: an "
        "index is searched by its leading column, and that one leads with created_ms. Order history's query by "
        "customer_id now scans the whole orders table, which keeps growing with checkouts, so GET /orders slows "
        "past its objective and holds pooled connections longer. Restoring an index that leads with customer_id "
        "fixes it."
    ),
    kind=CauseKind.SCHEMA_CHANGE,
    alert_prefix="High",
    culprit_files=("shop/migrations/0007_drop_orders_customer_index.sql",),
    plan=lambda rng, t0: _plan_index_covered(rng, t0, 0),
    variant_plan=_plan_index_covered,
    is_evidence=any_of(slow_query_on("orders"), slow_request("/orders", 250), _POOL_TIMEOUT),
    fix=lambda plan: (
        Edit(
            path="shop/migrations/0008_restore_orders_customer_index.sql",
            old="",
            new="CREATE INDEX idx_orders_customer ON orders (customer_id);\n",
        ),
    ),
    tier="expert",
    noise_excludes=frozenset({"products_name_index", "orders_docstring"}),
)

EXPERT_FAULTS = (PRODUCT_VIEWS, HELD_CONNECTION, TWO_EMAILS, PARTIAL_OUTAGE, TRAIN_LEAK, INDEX_COVERED)
