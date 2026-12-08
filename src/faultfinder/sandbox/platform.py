"""The platform the shop runs on: connection pool, database, payment provider, cache, mailer, logs.

This plays the part that a web framework, a database server and third-party services play in
production. Each blocking call costs virtual time on the scheduler, so contention (a full pool,
a slow query, a slow provider) behaves as it would under real load. The shop's own code, the part
the agent reads, lives in ``faultfinder/sandbox/shop``.
"""

from __future__ import annotations

import functools
import math
import random
import re
import sqlite3
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import greenlet

from faultfinder.sandbox.sim import Scheduler
from faultfinder.sandbox.telemetry import Telemetry

Row = sqlite3.Row
"""A result row: index it by column name."""


class PoolTimeout(Exception):
    """No database connection became free within the pool timeout."""


class PaymentTimeout(Exception):
    """The payment provider did not answer within the client's timeout."""


class PaymentDeclined(Exception):
    """The payment provider answered with an error."""


class NotFound(Exception):
    """The requested resource does not exist (HTTP 404)."""


class BadRequest(Exception):
    """The request is malformed (HTTP 400)."""


# Cost model for queries, in virtual milliseconds. An indexed lookup costs under a millisecond. A full
# table scan costs per row, at a rate that stands in for a production-size table: scanning the
# 20,000 order items costs about 600 ms, while SQLite does it for real in about a millisecond.
QUERY_BASE_MS = 0.6
SCAN_MS_PER_ROW = 0.03
ROW_MS = 0.02
_PLAN_SCAN = re.compile(r"^SCAN (\w+)(?! USING (?:COVERING )?INDEX)")
_ANY_SCAN = re.compile(r"^SCAN (\w+)")


class Connection:
    """One pooled connection. Statements run for real on SQLite and cost modelled time."""

    def __init__(self, db: Database, slot: int) -> None:
        self._db = db
        self.slot = slot

    def execute(self, sql: str, params: Sequence[Any] = ()) -> list[Row]:
        rows = self._db.conn.execute(sql, params).fetchall()
        self._db.on_query()
        cost = self._db.cost_ms(sql, len(rows))
        self._db.scheduler.sleep(cost)
        if self._db.slow_log is not None:
            self._db.slow_log(sql, cost, len(rows))
        return rows


class Database:
    """The SQLite database shared by every pooled connection, plus the cost model."""

    def __init__(self, scheduler: Scheduler) -> None:
        self.scheduler = scheduler
        self.conn = sqlite3.connect(":memory:", isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        # Migrations and queries can come from a proposed fix. Only plain data and schema work is allowed.
        self.conn.set_authorizer(_authorize)
        self.plans: dict[str, list[str]] = {}
        self.on_query: Callable[[], None] = lambda: None
        # Called after each statement with (sql, cost in ms, rows) when the world keeps a slow-query log.
        self.slow_log: Callable[[str, float, int], None] | None = None
        self._sizes: dict[str, int] = {}
        self._sizes_at = -math.inf
        # The small shop's cost model charges only plain scans. Walking a whole index reads every row as well,
        # so the larger shop charges those too (its GROUP BY queries are planned as index scans).
        self.charge_index_scans = False

    def table_size(self, table: str) -> int:
        if self.scheduler.now - self._sizes_at > 60_000:
            names = [r[0] for r in self.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
            self._sizes = {n: self.conn.execute(f"SELECT count(*) FROM {n}").fetchone()[0] for n in names}
            self._sizes_at = self.scheduler.now
        return self._sizes.get(table, 0)

    def cost_ms(self, sql: str, rows: int) -> float:
        if sql not in self.plans:
            # Python's sqlite3 caches prepared statements, and a cached EXPLAIN keeps the plan it was
            # prepared with even after a migration drops an index. Tagging the text with the schema
            # version gives each schema its own cache entry.
            version = self.conn.execute("PRAGMA schema_version").fetchone()[0]
            explain = f"EXPLAIN QUERY PLAN /* schema {version} */ {sql}"
            self.plans[sql] = [r[3] for r in self.conn.execute(explain, _dummy_params(sql))]
        aliases = _aliases(sql)
        pattern = _ANY_SCAN if self.charge_index_scans else _PLAN_SCAN
        scanned = sum(
            self.table_size(aliases.get(m.group(1), m.group(1)))
            for line in self.plans[sql]
            if (m := pattern.match(line))
        )
        return QUERY_BASE_MS + scanned * SCAN_MS_PER_ROW + rows * ROW_MS


_ALIAS = re.compile(r"\b(?:FROM|JOIN)\s+(\w+)\s+(?:AS\s+)?(\w+)", re.IGNORECASE)
_NOT_ALIASES = frozenset({"WHERE", "JOIN", "LEFT", "INNER", "CROSS", "ON", "GROUP", "ORDER", "LIMIT", "USING", "SET"})


@functools.lru_cache(maxsize=4096)
def _aliases(sql: str) -> dict[str, str]:
    """``{alias: table}`` for ``FROM orders o``: a query plan names a scanned table by its alias."""
    return {m.group(2): m.group(1) for m in _ALIAS.finditer(sql) if m.group(2).upper() not in _NOT_ALIASES}


_ALLOWED_ACTIONS = frozenset(
    {
        sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE,
        sqlite3.SQLITE_DELETE, sqlite3.SQLITE_CREATE_TABLE, sqlite3.SQLITE_CREATE_INDEX, sqlite3.SQLITE_DROP_INDEX,
        sqlite3.SQLITE_ALTER_TABLE, sqlite3.SQLITE_TRANSACTION, sqlite3.SQLITE_RECURSIVE, sqlite3.SQLITE_REINDEX,
        sqlite3.SQLITE_ANALYZE,
    }
)  # fmt: skip
_ALLOWED_PRAGMAS = frozenset({"schema_version"})
_DENIED_FUNCTIONS = frozenset({"load_extension", "readfile", "writefile", "fts3_tokenizer"})


def _authorize(action: int, arg1: str | None, arg2: str | None, db: str | None, trigger: str | None) -> int:
    """An allowlist: data and schema statements only. No ATTACH, VACUUM INTO, file functions or pragmas."""
    if action in _ALLOWED_ACTIONS:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_PRAGMA and arg1 in _ALLOWED_PRAGMAS and arg2 is None:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and arg2 not in _DENIED_FUNCTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _dummy_params(sql: str) -> tuple[None, ...]:
    return (None,) * sql.count("?")


@dataclass
class _Waiter:
    task: greenlet.greenlet
    done: bool = False


class Pool:
    """A fixed-size connection pool with a FIFO wait queue and an acquire timeout."""

    def __init__(self, db: Database, telemetry: Telemetry, size: int, timeout_ms: float) -> None:
        self._db = db
        self._telemetry = telemetry
        self.size = size
        self.timeout_ms = timeout_ms
        self._held: set[int] = set()
        self._waiters: deque[_Waiter] = deque()

    @property
    def in_use(self) -> int:
        return len(self._held)

    @property
    def waiting(self) -> int:
        return len(self._waiters)

    def acquire(self) -> Connection:
        sched = self._db.scheduler
        if not self._waiters and (slot := self._free_slot()) is not None:
            return self._take(slot)
        waiter = _Waiter(sched.current())
        self._waiters.append(waiter)
        sched.call_at(sched.now + self.timeout_ms, lambda: self._expire(waiter))
        outcome = sched.park()
        if not isinstance(outcome, int):
            raise PoolTimeout(
                f"timed out after {self.timeout_ms:.0f} ms waiting for a database connection "
                f"(pool size {self.size}, in use {self.in_use}, waiting {self.waiting})"
            )
        return Connection(self._db, outcome)

    def release(self, conn: Connection) -> None:
        self._held.discard(conn.slot)
        self._telemetry.pool_in_use(self._db.scheduler.now, self.in_use, self.waiting)
        self._hand_over()

    @contextmanager
    def connection(self) -> Iterator[Connection]:
        conn = self.acquire()
        try:
            yield conn
        finally:
            self.release(conn)

    def _free_slot(self) -> int | None:
        return next((i for i in range(self.size) if i not in self._held), None)

    def _take(self, slot: int) -> Connection:
        self._held.add(slot)
        self._telemetry.pool_in_use(self._db.scheduler.now, self.in_use, self.waiting)
        return Connection(self._db, slot)

    def _expire(self, waiter: _Waiter) -> None:
        if not waiter.done:
            waiter.done = True
            self._waiters.remove(waiter)
            self._db.scheduler.wake(waiter.task, "timeout")

    def _hand_over(self) -> None:
        # A freed slot goes straight to the longest waiter, which resumes holding it.
        while self._waiters and (slot := self._free_slot()) is not None:
            waiter = self._waiters.popleft()
            waiter.done = True
            self._take(slot)
            self._db.scheduler.wake(waiter.task, slot)


@dataclass
class Outage:
    """A window in which the payment provider is slow and fails some calls.

    ``affected_share`` below 1 makes the slowdown partial: only that share of calls is slowed, as when one
    of the provider's backends degrades. At 1 no extra random draw is made, so full outages replay exactly.
    ``target`` names the dependency; outages of the shipping carrier leave the payment provider alone.
    """

    start_ms: float
    end_ms: float
    latency_factor: float
    error_rate: float
    affected_share: float = 1.0
    target: str = "payments"


class PaymentProvider:
    """A third-party payment API with a log-normal latency (median about 280 ms)."""

    def __init__(
        self,
        scheduler: Scheduler,
        telemetry: Telemetry,
        rng: random.Random,
        outages: list[Outage],
        on_call: Callable[[str], None] = lambda _outcome: None,
    ) -> None:
        """``on_call`` hears each call's outcome as it ends, so the server can tie charges to the request that
        made them (fix verification checks that a successful checkout was paid for)."""
        self._scheduler = scheduler
        self._telemetry = telemetry
        self._rng = rng
        self._outages = outages
        self._on_call = on_call
        self._charges = 0

    def charge(self, order_id: int, amount_cents: int, *, timeout_ms: float) -> str:
        now = self._scheduler.now
        latency = self._rng.lognormvariate(math.log(280), 0.35)
        failing = False
        for outage in self._outages:
            if outage.target == "payments" and outage.start_ms <= now < outage.end_ms:
                if outage.affected_share >= 1.0 or self._rng.random() < outage.affected_share:
                    latency *= outage.latency_factor
                failing = self._rng.random() < outage.error_rate
        if latency > timeout_ms:
            self._scheduler.sleep(timeout_ms)
            self._telemetry.payment_call(now, timeout_ms, "timeout")
            self._on_call("timeout")
            raise PaymentTimeout(f"payment provider did not answer within {timeout_ms:.0f} ms")
        self._scheduler.sleep(latency)
        if failing:
            self._telemetry.payment_call(now, latency, "error")
            self._on_call("error")
            raise PaymentDeclined("payment provider returned 503 Service Unavailable")
        self._telemetry.payment_call(now, latency, "ok")
        self._on_call("ok")
        self._charges += 1
        return f"ch_{order_id:06d}_{self._charges}"


class CarrierTimeout(TimeoutError):
    """The carrier did not answer within the client's timeout. A builtin's subclass, so shop code can catch it."""


class CarrierError(ConnectionError):
    """The shipping carrier answered with an error."""


class PartnerTimeout(TimeoutError):
    """A partner's webhook endpoint did not answer in time."""


# The carrier's rating API, by service: median latency in ms. International rates go through customs and
# duty lookups, so they take several times longer than a domestic rate.
CARRIER_MEDIAN_MS = {"standard": 260.0, "express": 1_100.0, "international": 950.0}


class Carrier:
    """A shipping carrier's rating API with a log-normal latency per service. Used by the larger shop only."""

    def __init__(self, scheduler: Scheduler, telemetry: Telemetry, rng: random.Random, outages: list[Outage]) -> None:
        self._scheduler = scheduler
        self._telemetry = telemetry
        self._rng = rng
        self._outages = [o for o in outages if o.target == "carrier"]

    def quote(self, zone: str, service: str, weight_g: int, *, timeout_ms: float) -> int:
        """The price in cents to ship ``weight_g`` grams to ``zone`` with ``service``."""
        now = self._scheduler.now
        latency = self._rng.lognormvariate(math.log(CARRIER_MEDIAN_MS.get(service, 400.0)), 0.35)
        failing = False
        for outage in self._outages:
            if outage.start_ms <= now < outage.end_ms and self._rng.random() < outage.affected_share:
                latency *= outage.latency_factor
                failing = self._rng.random() < outage.error_rate
        if latency > timeout_ms:
            self._scheduler.sleep(timeout_ms)
            self._telemetry.carrier_call(now, timeout_ms, "timeout", service)
            raise CarrierTimeout(f"carrier did not answer within {timeout_ms:.0f} ms")
        self._scheduler.sleep(latency)
        if failing:
            self._telemetry.carrier_call(now, latency, "error", service)
            raise CarrierError("carrier returned 503 Service Unavailable")
        self._telemetry.carrier_call(now, latency, "ok", service)
        base = {"domestic": 495, "eu": 1_190, "international": 2_450}.get(zone, 2_450)
        return base + (weight_g // 500) * {"domestic": 90, "eu": 210, "international": 480}.get(zone, 480)


class Partners:
    """Partners' webhook endpoints (a marketplace, an analytics vendor). Healthy in every scenario: ~120 ms."""

    def __init__(self, scheduler: Scheduler, telemetry: Telemetry, rng: random.Random) -> None:
        self._scheduler = scheduler
        self._telemetry = telemetry
        self._rng = rng

    def post(self, partner: str, topic: str, body: str, *, timeout_ms: float) -> int:
        """Deliver one event; returns the HTTP status the partner answered with."""
        now = self._scheduler.now
        latency = self._rng.lognormvariate(math.log(120), 0.3)
        if latency > timeout_ms:
            self._scheduler.sleep(timeout_ms)
            self._telemetry.partner_call(now, timeout_ms, "timeout")
            raise PartnerTimeout(f"{partner} did not answer within {timeout_ms:.0f} ms")
        self._scheduler.sleep(latency)
        self._telemetry.partner_call(now, latency, "ok")
        return 202


class Mailer:
    """An email API. Sends take about 40 ms."""

    def __init__(self, scheduler: Scheduler) -> None:
        self._scheduler = scheduler

    def send(self, to_customer: int, subject: str) -> None:
        self._scheduler.sleep(40)


class Cache:
    """An in-process cache with expiry in virtual time."""

    def __init__(self, scheduler: Scheduler) -> None:
        self._scheduler = scheduler
        self._items: dict[str, tuple[object, float]] = {}

    def get(self, key: str) -> object | None:
        item = self._items.get(key)
        if item is None or item[1] <= self._scheduler.now:
            return None
        return item[0]

    def set(self, key: str, value: object, ttl_s: float) -> None:
        if ttl_s > 0:
            self._items[key] = (value, self._scheduler.now + ttl_s * 1000)


class Logger:
    """Structured logger. Every line carries the virtual time, the service and the request id."""

    def __init__(
        self,
        telemetry: Telemetry,
        scheduler: Scheduler,
        service: str,
        request_id: str | None,
        *,
        platform: bool = False,
    ) -> None:
        """``platform`` marks the platform's own lines; the logger handed to shop code never sets it."""
        self._telemetry = telemetry
        self._scheduler = scheduler
        self._service = service
        self._request_id = request_id
        self._platform = platform

    def _emit(self, level: str, event: str, fields: Mapping[str, object], exc: BaseException | None) -> None:
        self._telemetry.log(
            self._scheduler.now, level, self._service, event, self._request_id, dict(fields), exc, self._platform
        )

    def info(self, event: str, **fields: object) -> None:
        self._emit("INFO", event, fields, None)

    def warning(self, event: str, **fields: object) -> None:
        self._emit("WARN", event, fields, None)

    def error(self, event: str, exc: BaseException | None = None, **fields: object) -> None:
        self._emit("ERROR", event, fields, exc)


class Runtime:
    """What the shop's code is handed: its configuration and the platform's services.

    Shop code may come from a proposed fix, so everything reachable from here is methods and plain
    values. The scheduler, the raw database and the telemetry stay private.
    """

    def __init__(
        self,
        config: Mapping[str, Any],
        pool: Pool,
        payments: PaymentProvider,
        mailer: Mailer,
        cache: Cache,
        log: Logger,
        scheduler: Scheduler,
        carrier: Carrier | None = None,
        partners: Partners | None = None,
    ) -> None:
        self.config = config
        self.pool = pool
        self.payments = payments
        self.mailer = mailer
        self.cache = cache
        self.log = log
        self._scheduler = scheduler
        # The larger shop's outside services. The small shop never touches them; they exist there all the same,
        # so the type is the same for both.
        self.carrier = carrier or Carrier(scheduler, Telemetry(), random.Random(0), [])
        self.partners = partners or Partners(scheduler, Telemetry(), random.Random(0))

    def sleep_ms(self, ms: float) -> None:
        self._scheduler.sleep(ms)

    def now_ms(self) -> float:
        return self._scheduler.now
