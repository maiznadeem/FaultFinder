"""Run the shop under simulated traffic, deploys and outages, and record its telemetry."""

from __future__ import annotations

import functools
import json
import random
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from importlib import resources
from typing import Any

import greenlet

from faultfinder.sandbox.large_world import LARGE_ROUTE_PARAMS, ZONE_WEIGHTS, Moment, checkout_extras, seed_large
from faultfinder.sandbox.loader import ShopVersion
from faultfinder.sandbox.platform import (
    Cache,
    Carrier,
    Database,
    Logger,
    Mailer,
    Outage,
    Partners,
    PaymentProvider,
    Pool,
    Runtime,
)
from faultfinder.sandbox.sim import Scheduler
from faultfinder.sandbox.tasks import futures_facade
from faultfinder.sandbox.telemetry import RequestRecord, Telemetry

MINUTE = 60_000.0
CUSTOMERS = 3_000
PRODUCTS = 300
ORDERS = 8_000


def baseline_files() -> dict[str, str]:
    """The shop's source tree as shipped in this package, keyed by repository path."""
    return _tree("shop")


def large_files() -> dict[str, str]:
    """The larger shop (the minefield tier's service), keyed by the same ``shop/`` paths as the small one."""
    return _tree("bigshop")


def _tree(package: str) -> dict[str, str]:
    root = resources.files("faultfinder.sandbox") / package
    files: dict[str, str] = {}

    def walk(node: Any, prefix: str) -> None:
        for child in node.iterdir():
            path = f"{prefix}/{child.name}"
            if child.is_dir():
                if child.name != "__pycache__":
                    walk(child, path)
            elif child.name.endswith((".py", ".sql", ".toml")):
                files[path] = child.read_text(encoding="utf-8").replace("\r\n", "\n")

    walk(root, "shop")
    return dict(sorted(files.items()))


@dataclass(frozen=True)
class Deploy:
    """A release of the shop: the full file tree after the change, and when it went live."""

    id: str
    at_ms: float
    author: str
    message: str
    files: Mapping[str, str]


@dataclass(frozen=True)
class Spike:
    start_ms: float
    end_ms: float
    factor: float


@dataclass(frozen=True)
class Poller:
    """One client fetching one customer's order history at a steady rate, like a partner's integration."""

    customer_id: int
    rps: float
    start_ms: float
    end_ms: float


@dataclass(frozen=True)
class Traffic:
    """Request load. The fields after ``spikes`` add load from separate random streams, so leaving them at
    their defaults draws exactly the same requests as before they existed."""

    rps: float = 20.0
    mix: tuple[tuple[str, float], ...] = (
        ("GET /products/{id}", 0.5),
        ("GET /orders", 0.3),
        ("POST /checkout", 0.2),
    )
    spikes: tuple[Spike, ...] = ()
    pollers: tuple[Poller, ...] = ()
    missing_product_share: float = 0.0  # product requests for ids that do not exist (old links, crawlers)

    def rate(self, t_ms: float) -> float:
        factor = 1.0
        for spike in self.spikes:
            if spike.start_ms <= t_ms < spike.end_ms:
                factor *= spike.factor
        return self.rps * factor


@dataclass(frozen=True)
class WorldSpec:
    """Everything that determines a run. The same spec always produces the same telemetry."""

    seed: int
    duration_ms: float
    deploys: tuple[Deploy, ...]
    traffic: Traffic = field(default_factory=Traffic)
    outages: tuple[Outage, ...] = ()
    feed_every_ms: float = 20_000.0
    malformed_feed_at_ms: tuple[float, ...] = ()
    crafted_requests: tuple[tuple[float, str], ...] = ()  # (time, query string): attacker-controlled log text
    feed_texts: tuple[tuple[float, str], ...] = ()  # (time, text): attacker-controlled feed values
    big_accounts: tuple[tuple[int, int], ...] = ()  # (customer id, extra past orders): accounts far above average
    past_jobs: int = 0  # finished jobs already in the queue table when the window opens
    slow_query_ms: float | None = None  # log every statement slower than this, as a database's slow-query log does
    # The larger shop: its extra data, the exports worker, outbox sampling, and parameters for its routes.
    large: bool = False
    wishlist_rows: int = 600  # saved products already in wishlists when the window opens (larger shop only)
    # Larger shop only: (from time, (domestic, eu, international) shares of carts), in time order.
    zone_steps: tuple[tuple[float, tuple[float, float, float]], ...] = ()
    stale_links_from_ms: float = 0.0  # larger shop only: before this, old share links all still resolve
    # Shop code may use concurrent.futures.ThreadPoolExecutor, run as simulator tasks (sandbox.tasks). Off by
    # default: every recorded run was judged without it, so turning it on belongs to a new tier or version.
    thread_pools: bool = False


class _Server:
    def __init__(self, spec: WorldSpec) -> None:
        self.spec = spec
        self.sched = Scheduler()
        self.telemetry = Telemetry()
        self.db = Database(self.sched)
        self.db.charge_index_scans = spec.large
        self.cache = Cache(self.sched)
        self.mailer = Mailer(self.sched)
        self.charges: dict[greenlet.greenlet, list[str]] = {}
        self.payments = PaymentProvider(
            self.sched, self.telemetry, random.Random(f"{spec.seed}:payments"), list(spec.outages), self._charged
        )
        self.carrier = Carrier(self.sched, self.telemetry, random.Random(f"{spec.seed}:carrier"), list(spec.outages))
        self.partners = Partners(self.sched, self.telemetry, random.Random(f"{spec.seed}:partners"))
        self.large_seeded = False
        self.pool: Pool | None = None
        self.version: ShopVersion | None = None
        self.versions: list[ShopVersion] = []
        self.config: dict[str, Any] = {}
        self.applied: set[str] = set()
        self.queries: dict[greenlet.greenlet, int] = {}
        self.db.on_query = self._count_query
        if spec.slow_query_ms is not None:
            self.db.slow_log = self._slow_query

    def _count_query(self) -> None:
        task = self.sched.current()
        self.queries[task] = self.queries.get(task, 0) + 1

    def _charged(self, outcome: str) -> None:
        self.charges.setdefault(self.sched.current(), []).append(outcome)

    def _slow_query(self, sql: str, cost_ms: float, rows: int) -> None:
        assert self.spec.slow_query_ms is not None
        if cost_ms >= self.spec.slow_query_ms:
            statement = " ".join(sql.split())
            log = Logger(self.telemetry, self.sched, "platform", None, platform=True)
            log.warning("db.slow_query", duration_ms=round(cost_ms, 1), rows=rows, statement=statement[:200])

    # Deploys -----------------------------------------------------------------------------------

    def deploy(self, deploy: Deploy) -> None:
        for path in sorted(p for p in deploy.files if p.startswith("shop/migrations/") and p.endswith(".sql")):
            if path not in self.applied:
                self.db.conn.executescript(deploy.files[path])
                self.applied.add(path)
                if path.endswith("0001_schema.sql"):
                    _seed_data(self.db, random.Random(f"{self.spec.seed}:data"))
                    _seed_extra(self.db, self.spec)
        if self.spec.large and not self.large_seeded:
            seed_large(self.db.conn, random.Random(f"{self.spec.seed}:large-data"), self.spec.wishlist_rows)
            self.large_seeded = True
        self.db.plans.clear()
        self.config = tomllib.loads(deploy.files["shop/config.toml"])
        # A deploy restarts the service: a fresh connection pool and an empty in-process cache.
        # Requests already in flight finish on the old process's pool.
        settings = self.config["db"]
        self.pool = Pool(self.db, self.telemetry, settings["pool_size"], settings["pool_timeout_ms"])
        self.cache = Cache(self.sched)
        facades = {"concurrent.futures": lambda: futures_facade(self.sched)} if self.spec.thread_pools else {}
        self.version = ShopVersion(deploy.files, facades)
        self.versions.append(self.version)
        self.version.activate_sources()
        self.own_log("platform", None).info("deploy.finished", version=deploy.id)

    def own_log(self, service: str, request_id: str | None) -> Logger:
        """A logger for the platform's own lines, which the shop's code never holds."""
        return Logger(self.telemetry, self.sched, service, request_id, platform=True)

    def runtime(self, service: str, request_id: str | None) -> Runtime:
        assert self.pool is not None
        return Runtime(
            config=self.config,
            pool=self.pool,
            payments=self.payments,
            mailer=self.mailer,
            cache=self.cache,
            log=Logger(self.telemetry, self.sched, service, request_id),
            scheduler=self.sched,
            carrier=self.carrier,
            partners=self.partners,
        )

    # Tasks -------------------------------------------------------------------------------------

    def request(self, route: str, params: dict[str, Any], request_id: str, path: str) -> None:
        assert self.version is not None
        routes = self.version.module("routes")
        rt = self.runtime("api", request_id)
        own = self.own_log("api", request_id)
        start = self.sched.now
        status = 200
        raised: tuple[str, ...] = ()
        try:
            routes.ROUTES[route](rt, **params)
        except Exception as exc:
            status = routes.status_for(exc)
            raised = tuple(kind.__name__ for kind in type(exc).__mro__)
            if status >= 500:
                own.error("request.failed", exc, route=route, status=status)
        duration = self.sched.now - start
        queries = self.queries.pop(self.sched.current(), 0)
        charges = tuple(self.charges.pop(self.sched.current(), ()))
        self.telemetry.request(RequestRecord(start, route, status, duration, queries, charges, raised))
        method, _, _ = route.partition(" ")
        own.info(
            "http.request", method=method, path=path, status=status, duration_ms=round(duration, 1), db_queries=queries
        )

    def worker(self, module: str = "worker") -> None:
        while True:
            assert self.version is not None
            rt = self.runtime("worker", None)
            try:
                busy = self.version.module(module).run_once(rt)
            except Exception as exc:
                named = {"worker": module} if module != "worker" else {}  # the small shop's line stays as it was
                self.own_log("worker", None).error("worker.crashed", exc, **named)
                self.sched.sleep(5_000)
                continue
            if not busy:
                self.sched.sleep(250)

    def feed(self) -> None:
        rng = random.Random(f"{self.spec.seed}:feed")
        while True:
            self._enqueue("sync_inventory", {"product_id": rng.randint(1, PRODUCTS), "delta": rng.randint(-3, 20)})
            self.sched.sleep(self.spec.feed_every_ms * rng.uniform(0.8, 1.2))

    def malformed(self) -> None:
        rng = random.Random(f"{self.spec.seed}:malformed")
        units = rng.choice(["units", "pcs", "boxes"])
        self._enqueue(
            "sync_inventory", {"product_id": rng.randint(1, PRODUCTS), "delta": f"{rng.randint(5, 40)} {units}"}
        )

    def crafted(self, query: str) -> None:
        """A request someone sent with a query string of their choosing. The handler ignores extra parameters."""
        self.request("GET /orders", {"customer_id": 17}, "c0ffee000000", f"/orders?customer_id=17&{query}")

    def feed_text(self, text: str) -> None:
        self._enqueue("sync_inventory", {"product_id": 1, "delta": text})

    def _enqueue(self, kind: str, payload: dict[str, object]) -> None:
        self.db.conn.execute(
            "INSERT INTO jobs (kind, payload, available_ms) VALUES (?, ?, ?)",
            (kind, json.dumps(payload), int(self.sched.now)),
        )

    def sample(self) -> None:
        while True:
            depth = self.db.conn.execute("SELECT count(*) FROM jobs WHERE status = 'queued'").fetchone()[0]
            self.telemetry.queue_sample(self.sched.now, depth)
            if self.spec.large:
                pending = self.db.conn.execute("SELECT count(*) FROM outbox WHERE status = 'pending'").fetchone()[0]
                self.telemetry.outbox_sample(self.sched.now, pending)
            self.sched.sleep(10_000)


def _seed_data(db: Database, rng: random.Random) -> None:
    conn = db.conn
    conn.executemany(
        "INSERT INTO customers (id, name) VALUES (?, ?)", [(i, f"customer-{i}") for i in range(1, CUSTOMERS + 1)]
    )
    conn.executemany(
        "INSERT INTO products (id, name, price_cents, stock) VALUES (?, ?, ?, ?)",
        [(i, f"product-{i}", rng.randint(5, 200) * 100 - 1, rng.randint(0, 500)) for i in range(1, PRODUCTS + 1)],
    )
    orders, items = [], []
    for order_id in range(1, ORDERS + 1):
        lines = [(rng.randint(1, PRODUCTS), rng.randint(1, 3)) for _ in range(rng.randint(1, 4))]
        total = 0
        for product_id, quantity in lines:
            price = rng.randint(5, 200) * 100 - 1
            total += price * quantity
            items.append((order_id, product_id, quantity, price))
        orders.append((order_id, rng.randint(1, CUSTOMERS), "paid", total, -rng.randint(1, 10**9)))
    conn.executemany(
        "INSERT INTO orders (id, customer_id, status, total_cents, created_ms) VALUES (?, ?, ?, ?, ?)", orders
    )
    conn.executemany("INSERT INTO order_items (order_id, product_id, quantity, price_cents) VALUES (?, ?, ?, ?)", items)


def _seed_extra(db: Database, spec: WorldSpec) -> None:
    """Data some scenarios need beyond the common seed, drawn from its own stream so the common seed is unchanged."""
    conn = db.conn
    rng = random.Random(f"{spec.seed}:extra-data")
    for customer_id, count in spec.big_accounts:
        first = conn.execute("SELECT coalesce(max(id), 0) + 1 FROM orders").fetchone()[0]
        orders, items = [], []
        for order_id in range(first, first + count):
            total = 0
            for _ in range(rng.randint(1, 4)):
                price, quantity = rng.randint(5, 200) * 100 - 1, rng.randint(1, 3)
                total += price * quantity
                items.append((order_id, rng.randint(1, PRODUCTS), quantity, price))
            orders.append((order_id, customer_id, "paid", total, -rng.randint(1, 10**9)))
        conn.executemany(
            "INSERT INTO orders (id, customer_id, status, total_cents, created_ms) VALUES (?, ?, ?, ?, ?)", orders
        )
        conn.executemany(
            "INSERT INTO order_items (order_id, product_id, quantity, price_cents) VALUES (?, ?, ?, ?)", items
        )
    if spec.past_jobs:
        payloads = [
            ("send_receipt", json.dumps({"order_id": i, "customer_id": rng.randint(1, CUSTOMERS), "total_cents": 999}))
            for i in range(1, spec.past_jobs + 1)
        ]
        conn.executemany(
            "INSERT INTO jobs (kind, payload, status, attempts, available_ms) VALUES (?, ?, 'done', 0, ?)",
            [(kind, payload, -rng.randint(1, 10**9)) for kind, payload in payloads],
        )


def _poller_arrivals(spec: WorldSpec) -> list[tuple[float, str, dict[str, Any], str, str]]:
    out: list[tuple[float, str, dict[str, Any], str, str]] = []
    for index, poller in enumerate(spec.traffic.pollers):
        rng = random.Random(f"{spec.seed}:poller:{index}")
        t = poller.start_ms
        while True:
            t += rng.expovariate(poller.rps / 1000.0)
            if t >= min(poller.end_ms, spec.duration_ms):
                break
            path = f"/orders?customer_id={poller.customer_id}"
            out.append((t, "GET /orders", {"customer_id": poller.customer_id}, f"{rng.getrandbits(48):012x}", path))
    return out


def _moment(spec: WorldSpec, t_ms: float) -> Moment:
    zones = next((w for start, w in reversed(spec.zone_steps) if t_ms >= start), ZONE_WEIGHTS)
    return Moment(zones=zones, stale_links=t_ms >= spec.stale_links_from_ms)


def _arrivals(spec: WorldSpec) -> list[tuple[float, str, dict[str, Any], str, str]]:
    """Request arrival times (a Poisson process thinned to the traffic rate) and their parameters."""
    rng = random.Random(f"{spec.seed}:traffic")
    peak = max([spec.traffic.rps] + [spec.traffic.rps * s.factor for s in spec.traffic.spikes])
    routes = [route for route, _ in spec.traffic.mix]
    weights = [weight for _, weight in spec.traffic.mix]
    missing = random.Random(f"{spec.seed}:missing") if spec.traffic.missing_product_share else None
    extra = random.Random(f"{spec.seed}:route-params") if spec.large else None
    out: list[tuple[float, str, dict[str, Any], str, str]] = []
    t = 0.0
    while True:
        t += rng.expovariate(peak / 1000.0)
        if t >= spec.duration_ms:
            return out + _poller_arrivals(spec)
        if rng.random() > spec.traffic.rate(t) / peak:
            continue
        route = rng.choices(routes, weights)[0]
        request_id = f"{rng.getrandbits(48):012x}"
        if extra is not None and route in LARGE_ROUTE_PARAMS:
            params, path = LARGE_ROUTE_PARAMS[route](extra, _moment(spec, t))
            out.append((t, route, params, request_id, path))
        elif route == "GET /products/{id}":
            product_id = min(PRODUCTS, int(rng.paretovariate(1.2)))
            if missing is not None and missing.random() < spec.traffic.missing_product_share:
                product_id = PRODUCTS + missing.randint(1, 20 * PRODUCTS)
            out.append((t, route, {"product_id": product_id}, request_id, f"/products/{product_id}"))
        elif route == "GET /orders":
            customer_id = rng.randint(1, CUSTOMERS)
            out.append((t, route, {"customer_id": customer_id}, request_id, f"/orders?customer_id={customer_id}"))
        else:
            cart = [
                {"product_id": rng.randint(1, PRODUCTS), "quantity": rng.randint(1, 3)}
                for _ in range(rng.randint(1, 3))
            ]
            params = {"customer_id": rng.randint(1, CUSTOMERS), "items": cart}
            if extra is not None:
                params |= checkout_extras(extra, _moment(spec, t))
            out.append((t, route, params, request_id, "/checkout"))


def simulate(spec: WorldSpec) -> Telemetry:
    """Run the world described by ``spec`` and return everything it recorded."""
    if not spec.deploys or spec.deploys[0].at_ms != 0:
        raise ValueError("the first deploy must be at time 0")
    server = _Server(spec)
    for deploy in spec.deploys:
        server.sched.call_at(deploy.at_ms, functools.partial(server.deploy, deploy))
    server.sched.run(0)
    for t, route, params, request_id, path in _arrivals(spec):
        server.sched.spawn(t, server.request, route, params, request_id, path)
    server.sched.spawn(0, server.worker)
    if spec.large:
        server.sched.spawn(0, server.worker, "exports")
    server.sched.spawn(1_000, server.feed)
    server.sched.spawn(0, server.sample)
    for at in spec.malformed_feed_at_ms:
        server.sched.call_at(at, server.malformed)
    for at, query in spec.crafted_requests:
        server.sched.spawn(at, server.crafted, query)
    for at, text in spec.feed_texts:
        server.sched.call_at(at, functools.partial(server.feed_text, text))
    try:
        server.sched.run(spec.duration_ms)
        # A copy of what the run recorded, taken before the parked tasks are ended below: their cleanup may log.
        recorded = Telemetry(**{f.name: list(getattr(server.telemetry, f.name)) for f in fields(Telemetry)})
    finally:
        for version in server.versions:
            version.unload()
        server.sched.close()
        server.db.conn.close()  # the in-memory database is most of a world's memory; free it now, not at collection
    return recorded
