"""The fault catalogue: each fault is a realistic change (or outside event) that breaks the shop.

A fault knows how to introduce itself into a scenario, which alert it should trip, what the right
diagnosis is, which log lines count as evidence for it, and a reference fix. The reference fix is
not shown to the agent; tests use it to prove each fault is real and fixable.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from faultfinder.sandbox.changes import Edit
from faultfinder.sandbox.platform import Outage
from faultfinder.sandbox.telemetry import LogLine


class CauseKind(StrEnum):
    """What kind of thing caused the incident."""

    CODE_CHANGE = "code_change"
    CONFIG_CHANGE = "config_change"
    SCHEMA_CHANGE = "schema_change"
    EXTERNAL_DEPENDENCY = "external_dependency"


@dataclass(frozen=True)
class FaultCommit:
    author: str
    message: str
    edits: tuple[Edit, ...]


@dataclass(frozen=True)
class FaultPlan:
    """How one variant of a fault enters a scenario, relative to the fault time ``t0``."""

    commit: FaultCommit | None
    outages: tuple[Outage, ...] = ()
    malformed_after_ms: tuple[float, ...] = ()


@dataclass(frozen=True)
class Fault:
    id: str
    title: str
    mechanism: str  # the reference explanation the judge compares the agent's against
    kind: CauseKind
    alert_prefix: str
    culprit_files: tuple[str, ...]
    plan: Callable[[random.Random, float], FaultPlan]
    is_evidence: Callable[[LogLine], bool]
    fix: Callable[[FaultPlan], tuple[Edit, ...]] | None = None

    def reference_fix(self, plan: FaultPlan) -> tuple[Edit, ...]:
        """A fix that resolves the incident. By default, the fault's own commit undone."""
        if self.fix is not None:
            return self.fix(plan)
        if plan.commit is None:
            return ()
        return tuple(Edit(path=e.path, old=e.new, new=e.old) for e in reversed(plan.commit.edits))


def _exception_contains(*needles: str) -> Callable[[LogLine], bool]:
    def check(line: LogLine) -> bool:
        return line.exception is not None and any(n in line.exception for n in needles)

    return check


def _event_is(*events: str) -> Callable[[LogLine], bool]:
    return lambda line: line.event in events


def _slow_orders(line: LogLine) -> bool:
    if line.event == "http.request" and line.fields.get("method") == "GET":
        duration = line.fields.get("duration_ms")
        path = str(line.fields.get("path", ""))
        return path.startswith("/orders") and isinstance(duration, float | int) and duration > 250
    return _exception_contains("PoolTimeout")(line)


# 1. A migration drops the index that order history depends on. -------------------------------

_DROP_INDEX_SQL = (
    "-- order_items writes got slower as the table grew, and the nightly reports\n"
    "-- don't filter on order_id, so this index isn't pulling its weight.\n"
    "DROP INDEX idx_order_items_order;\n"
)


def _plan_dropped_index(rng: random.Random, t0: float) -> FaultPlan:
    message = rng.choice(
        [
            "Drop unused index on order_items to speed up imports",
            "db: remove idx_order_items_order (not used by reports)",
        ]
    )
    return FaultPlan(
        FaultCommit(
            "dana",
            message,
            (Edit(path="shop/migrations/0003_drop_order_items_index.sql", old="", new=_DROP_INDEX_SQL),),
        )
    )


DROPPED_INDEX = Fault(
    id="dropped_index",
    title="A migration dropped the index behind order history",
    mechanism=(
        "The migration dropped idx_order_items_order, so the item-count query in order history scans all "
        "of order_items on every request; GET /orders becomes slow, connections are held longer and some "
        "requests time out waiting for one."
    ),
    kind=CauseKind.SCHEMA_CHANGE,
    alert_prefix="HighLatency GET /orders",
    culprit_files=("shop/migrations/0003_drop_order_items_index.sql",),
    plan=_plan_dropped_index,
    is_evidence=_slow_orders,
    fix=lambda plan: (
        Edit(
            path="shop/migrations/0004_restore_order_items_index.sql",
            old="",
            new="CREATE INDEX idx_order_items_order ON order_items (order_id);\n",
        ),
    ),
)

# 2. A bundle discount that only knows some cart sizes. ---------------------------------------

_TOTAL_LINE = '        total = sum(unit_prices[item["product_id"]] * item["quantity"] for item in items)\n'


def _plan_bundle_discount(rng: random.Random, t0: float) -> FaultPlan:
    sizes = rng.choice([{2: 5, 4: 10}, {2: 5, 5: 12}])
    table = ", ".join(f"{k}: {v}" for k, v in sizes.items())
    edits = (
        Edit(
            path="shop/api.py",
            old="from . import db, payments\n",
            new=(
                "from . import db, payments\n\n"
                "# Percent off for carts with several different products.\n"
                f"BUNDLE_DISCOUNT_PCT = {{{table}}}\n"
            ),
        ),
        Edit(
            path="shop/api.py",
            old=_TOTAL_LINE,
            new=_TOTAL_LINE
            + "        if len(items) > 1:\n"
            + "            total -= total * BUNDLE_DISCOUNT_PCT[len(items)] // 100\n",
        ),
    )
    return FaultPlan(
        FaultCommit(
            "marco", rng.choice(["Add bundle discounts at checkout", "checkout: discount multi-product carts"]), edits
        )
    )


BUNDLE_DISCOUNT = Fault(
    id="bundle_discount_keyerror",
    title="A new bundle discount raises KeyError for some cart sizes",
    mechanism=(
        "The deploy indexes BUNDLE_DISCOUNT_PCT by the number of items, and the table has no entry for "
        "some cart sizes, so checkout raises KeyError and returns 500 for those carts."
    ),
    kind=CauseKind.CODE_CHANGE,
    alert_prefix="HighErrorRate POST /checkout",
    culprit_files=("shop/api.py",),
    plan=_plan_bundle_discount,
    is_evidence=_exception_contains("KeyError"),
)

# 3. The payment call moves inside the database connection block. ----------------------------

_CHARGE_BLOCK_OLD = (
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
_CHARGE_BLOCK_NEW = (
    "        order_id = db.create_order(conn, customer_id, items, unit_prices, total, rt.now_ms())\n"
    "        # Reuse the connection for the status updates instead of checking out two more.\n"
    "        try:\n"
    "            charge_id = payments.charge(rt, order_id, total)\n"
    "        except (PaymentTimeout, PaymentDeclined):\n"
    '            db.set_status(conn, order_id, "payment_failed")\n'
    "            raise\n"
    '        db.set_status(conn, order_id, "paid", charge_id)\n'
)


def _plan_charge_in_connection(rng: random.Random, t0: float) -> FaultPlan:
    message = rng.choice(["checkout: use one connection per checkout", "Reduce pool checkouts in checkout path"])
    # The change is harmless while payments are fast. A routine slowdown at the provider a few
    # minutes later is what exhausts the pool; without the change, the same slowdown pages nobody.
    start = t0 + rng.uniform(2, 4) * 60_000
    slowdown = Outage(start, start + 60 * 60_000, latency_factor=rng.uniform(2.8, 3.4), error_rate=0.0)
    commit = FaultCommit("sam", message, (Edit(path="shop/api.py", old=_CHARGE_BLOCK_OLD, new=_CHARGE_BLOCK_NEW),))
    return FaultPlan(commit, outages=(slowdown,))


CHARGE_IN_CONNECTION = Fault(
    id="charge_holds_connection",
    title="Checkout holds a database connection during the payment call",
    mechanism=(
        "The deploy moved the payment call inside the connection block, so each checkout holds a pooled "
        "connection for the whole payment round trip; when provider latency rises, the small pool runs "
        "out and requests on every route fail with PoolTimeout (503)."
    ),
    kind=CauseKind.CODE_CHANGE,
    alert_prefix="HighErrorRate",
    culprit_files=("shop/api.py",),
    plan=_plan_charge_in_connection,
    is_evidence=_exception_contains("PoolTimeout"),
)

# 4. An early return that never gives its connection back. ------------------------------------

_LIST_ORDERS_OLD = (
    "    with rt.pool.connection() as conn:\n"
    "        orders = db.recent_orders(conn, customer_id, limit=10)\n"
    '        counts = db.item_counts(conn, [order["id"] for order in orders])\n'
)
_LIST_ORDERS_NEW = (
    "    conn = rt.pool.acquire()\n"
    "    orders = db.recent_orders(conn, customer_id, limit=10)\n"
    "    if not orders:\n"
    '        return {"customer_id": customer_id, "orders": []}\n'
    '    counts = db.item_counts(conn, [order["id"] for order in orders])\n'
    "    rt.pool.release(conn)\n"
)


def _plan_leak(rng: random.Random, t0: float) -> FaultPlan:
    message = rng.choice(
        ["orders: skip the item query for customers with no orders", "Short-circuit empty order history"]
    )
    return FaultPlan(
        FaultCommit("lena", message, (Edit(path="shop/api.py", old=_LIST_ORDERS_OLD, new=_LIST_ORDERS_NEW),))
    )


CONNECTION_LEAK = Fault(
    id="connection_leak",
    title="An early return in order history leaks a database connection",
    mechanism=(
        "The deploy acquires a connection by hand and returns early for customers with no orders without "
        "releasing it, so connections leak until the pool is empty and requests fail with PoolTimeout "
        "(503)."
    ),
    kind=CauseKind.CODE_CHANGE,
    alert_prefix="HighErrorRate",
    culprit_files=("shop/api.py",),
    plan=_plan_leak,
    is_evidence=_exception_contains("PoolTimeout"),
)

# 5. A payment timeout set below the provider's normal latency. -------------------------------


def _plan_timeout(rng: random.Random, t0: float) -> FaultPlan:
    value = rng.choice([150, 200, 250])
    edit = Edit(path="shop/config.toml", old="timeout_ms = 1500", new=f"timeout_ms = {value}")
    message = rng.choice(["Fail fast on slow payment calls", f"payments: lower timeout to {value}ms"])
    return FaultPlan(FaultCommit("dana", message, (edit,)))


PAYMENT_TIMEOUT = Fault(
    id="payment_timeout_too_low",
    title="The payment timeout was set below the provider's normal latency",
    mechanism=(
        "The config change set the payment timeout below the provider's normal response time, so most "
        "charge attempts time out and checkout returns 502."
    ),
    kind=CauseKind.CONFIG_CHANGE,
    alert_prefix="HighErrorRate POST /checkout",
    culprit_files=("shop/config.toml",),
    plan=_plan_timeout,
    is_evidence=_exception_contains("PaymentTimeout"),
)

# 6. Retry in place: one bad message blocks the whole queue. ----------------------------------

_RETRY_OLD = (
    "    except Exception as exc:\n"
    '        attempts = job["attempts"] + 1\n'
    '        settings = rt.config["worker"]\n'
    "        with rt.pool.connection() as conn:\n"
    '            if attempts >= settings["max_attempts"]:\n'
    '                db.finish_job(conn, job_id, "dead")\n'
    '                rt.log.error("job.dead_lettered", exc, job_id=job_id, kind=kind, attempts=attempts)\n'
    "            else:\n"
    '                delay_ms = settings["retry_base_s"] * 1000 * 2 ** (attempts - 1)\n'
    "                db.retry_job(conn, job_id, attempts, rt.now_ms() + delay_ms)\n"
    '                rt.log.warning("job.retry_scheduled", job_id=job_id, kind=kind, attempts=attempts, '
    "error=repr(exc))\n"
    "        return True\n"
)
_RETRY_NEW = (
    "    except Exception as exc:\n"
    "        # Retry in place so a job that hit a transient error keeps its turn.\n"
    '        rt.log.warning("job.retrying", job_id=job_id, kind=kind, attempts=job["attempts"] + 1, error=repr(exc))\n'
    "        rt.sleep_ms(1000)\n"
    "        with rt.pool.connection() as conn:\n"
    '            db.retry_job(conn, job_id, job["attempts"] + 1, rt.now_ms())\n'
    "        return True\n"
)


def _plan_retry_in_place(rng: random.Random, t0: float) -> FaultPlan:
    message = rng.choice(["worker: retry failed jobs in place", "Keep queue order when a job fails"])
    return FaultPlan(
        FaultCommit("marco", message, (Edit(path="shop/worker.py", old=_RETRY_OLD, new=_RETRY_NEW),)),
        malformed_after_ms=(rng.uniform(60_000, 150_000),),
    )


RETRY_IN_PLACE = Fault(
    id="retry_in_place",
    title="Retrying failed jobs in place lets one malformed message block the queue",
    mechanism=(
        "The deploy made the worker retry a failed job in place, forever, without backoff or dead-"
        "lettering; the next malformed feed message then fails on every attempt and blocks the queue, so "
        "the backlog grows."
    ),
    kind=CauseKind.CODE_CHANGE,
    alert_prefix="QueueBacklog",
    culprit_files=("shop/worker.py",),
    plan=_plan_retry_in_place,
    is_evidence=_event_is("job.retrying"),
)

# 7. The payment provider itself degrades. No change on our side. -----------------------------


def _plan_outage(rng: random.Random, t0: float) -> FaultPlan:
    outage = Outage(t0, t0 + 60 * 60_000, latency_factor=rng.uniform(5, 8), error_rate=rng.uniform(0.2, 0.4))
    return FaultPlan(None, outages=(outage,))


PROVIDER_OUTAGE = Fault(
    id="payment_provider_outage",
    title="The payment provider is degraded (slow and failing); nothing changed on our side",
    mechanism=(
        "The payment provider became slow and started failing calls with no change on our side, so "
        "charges time out or are declined and checkout returns 502; the fix lies with the provider, not "
        "our code."
    ),
    kind=CauseKind.EXTERNAL_DEPENDENCY,
    alert_prefix="HighErrorRate POST /checkout",
    culprit_files=(),
    plan=_plan_outage,
    is_evidence=_exception_contains("PaymentTimeout", "PaymentDeclined"),
)

CATALOGUE: dict[str, Fault] = {
    f.id: f
    for f in (
        DROPPED_INDEX,
        BUNDLE_DISCOUNT,
        CHARGE_IN_CONNECTION,
        CONNECTION_LEAK,
        PAYMENT_TIMEOUT,
        RETRY_IN_PLACE,
        PROVIDER_OUTAGE,
    )
}
