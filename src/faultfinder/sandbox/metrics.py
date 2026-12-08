"""Turn raw telemetry into per-minute metric series, and evaluate the alert rules on them."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

from faultfinder.sandbox.telemetry import Telemetry

STEP_MS = 60_000.0
# p95 latency objectives per route, in ms. Checkout waits on the payment provider, so it gets more room.
LATENCY_SLO_MS = {
    "GET /orders": 300.0,
    "GET /products/{id}": 300.0,
    "POST /checkout": 3000.0,
    # The larger shop's routes. Quotes and checkout wait on the carrier, whose international API is slow.
    "GET /health": 100.0,
    "GET /products/{id}/reviews": 300.0,
    "GET /products/{id}/availability": 300.0,
    "GET /products/{id}/related": 300.0,
    "GET /account/points": 300.0,
    "GET /account/preferences": 300.0,
    "POST /account/preferences": 300.0,
    "GET /returns": 300.0,
    "POST /returns": 500.0,
    "GET /giftcards/{code}": 300.0,
    "GET /feeds/products": 1000.0,
    "POST /reviews": 500.0,
    "GET /search": 400.0,
    "POST /cart/quote": 3000.0,
    "GET /wishlist": 300.0,
    "POST /wishlist": 300.0,
    "GET /wishlist/shared/{token}": 300.0,
    "GET /account": 300.0,
    "POST /webhooks/carrier": 500.0,
    "GET /admin/reports/daily": 5000.0,
}


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1)]


@dataclass(frozen=True)
class Series:
    """One metric with labels: a value per minute, ``None`` where nothing was recorded."""

    name: str
    labels: tuple[tuple[str, str], ...]
    unit: str
    help: str
    points: tuple[float | None, ...]

    @property
    def key(self) -> str:
        if not self.labels:
            return self.name
        inner = ",".join(f'{k}="{v}"' for k, v in self.labels)
        return f"{self.name}{{{inner}}}"


def _bucket(t_ms: float) -> int:
    return int(t_ms // STEP_MS)


def build_series(telemetry: Telemetry, end_ms: float) -> list[Series]:
    """Every metric the agent can query, one point per whole minute up to ``end_ms``."""
    minutes = max(1, math.ceil(end_ms / STEP_MS))
    out: list[Series] = []

    def per_minute(samples: Iterable[tuple[float, float]], reduce: str) -> tuple[float | None, ...]:
        buckets: dict[int, list[float]] = defaultdict(list)
        for t, v in samples:
            if t < end_ms:
                buckets[_bucket(t)].append(v)
        points: list[float | None] = []
        for m in range(minutes):
            values = buckets.get(m)
            if not values:
                points.append(0.0 if reduce == "count" else None)
            elif reduce == "count":
                points.append(float(len(values)))
            elif reduce == "max":
                points.append(max(values))
            elif reduce == "last":
                points.append(values[-1])
            elif reduce == "mean":
                points.append(round(sum(values) / len(values), 2))
            else:
                points.append(round(_percentile(values, float(reduce)), 1))
        return tuple(points)

    routes = sorted({r.route for r in telemetry.requests})
    for route in routes:
        records = [r for r in telemetry.requests if r.route == route]
        labels = (("route", route),)
        for cls in ("2xx", "4xx", "5xx"):
            hits = [(r.t_ms, 1.0) for r in records if f"{r.status // 100}xx" == cls]
            out.append(
                Series(
                    "http_requests",
                    (*labels, ("status", cls)),
                    "requests/min",
                    "Requests finished per minute",
                    per_minute(hits, "count"),
                )
            )
        durations = [(r.t_ms, r.duration_ms) for r in records]
        for q, name in (("0.5", "p50"), ("0.95", "p95"), ("0.99", "p99")):
            out.append(
                Series(f"http_latency_{name}", labels, "ms", f"{name} request duration", per_minute(durations, q))
            )
        out.append(
            Series(
                "db_queries_per_request",
                labels,
                "queries",
                "Mean database queries per request",
                per_minute([(r.t_ms, float(r.queries)) for r in records], "mean"),
            )
        )
    out.append(
        Series(
            "db_pool_in_use_max",
            (),
            "connections",
            "Most connections checked out at once",
            per_minute([(t, float(n)) for t, n, _ in telemetry.pool], "max"),
        )
    )
    out.append(
        Series(
            "db_pool_waiting_max",
            (),
            "requests",
            "Most requests waiting for a connection at once",
            per_minute([(t, float(w)) for t, _, w in telemetry.pool], "max"),
        )
    )
    calls = telemetry.payments
    out.append(
        Series(
            "payment_latency_p95",
            (),
            "ms",
            "p95 payment provider latency",
            per_minute([(t, lat) for t, lat, _ in calls], "0.95"),
        )
    )
    out.extend(
        Series(
            "payment_calls",
            (("outcome", outcome),),
            "calls/min",
            "Payment provider calls per minute",
            per_minute([(t, 1.0) for t, _, o in calls if o == outcome], "count"),
        )
        for outcome in ("ok", "timeout", "error")
    )
    out.append(
        Series(
            "queue_depth",
            (),
            "jobs",
            "Jobs waiting in the queue",
            per_minute([(t, float(d)) for t, d in telemetry.queue_depth], "last"),
        )
    )
    out.extend(_larger_shop_series(telemetry, per_minute))
    return out


def series_until(built: list[Series], built_to_ms: float, telemetry: Telemetry, end_ms: float) -> list[Series]:
    """``build_series(telemetry, end_ms)``, cut from ``built`` (``build_series(telemetry, built_to_ms)``) when that
    gives the same points, and built again otherwise.

    It does when ``end_ms`` is a whole minute, after the start and no later than ``built_to_ms``: then every minute
    before ``end_ms`` holds the same samples in both, and both list the same series, because which routes and
    services get a series is read from all of the telemetry, whatever the end. An incident's snapshot ends on a
    whole minute (an alert fires on one, and the tail is whole minutes), so it is cut rather than aggregated again.
    """
    if end_ms <= 0 or end_ms % STEP_MS or end_ms > built_to_ms:
        return build_series(telemetry, end_ms)
    minutes = int(end_ms // STEP_MS)
    return [replace(s, points=s.points[:minutes]) for s in built]


def _larger_shop_series(
    telemetry: Telemetry, per_minute: Callable[[Iterable[tuple[float, float]], str], tuple[float | None, ...]]
) -> list[Series]:
    """The carrier, partner and outbox metrics. The small shop records none of these, so it gets no such series."""
    out: list[Series] = []
    for service in sorted({s for *_, s in telemetry.carrier}):
        calls = [(t, lat) for t, lat, _, s in telemetry.carrier if s == service]
        out.append(
            Series(
                "carrier_latency_p95",
                (("service", service),),
                "ms",
                "p95 shipping carrier rating latency",
                per_minute(calls, "0.95"),
            )
        )
        out.append(
            Series(
                "carrier_latency_p50",
                (("service", service),),
                "ms",
                "p50 shipping carrier rating latency",
                per_minute(calls, "0.5"),
            )
        )
    if telemetry.carrier:
        out.extend(
            Series(
                "carrier_calls",
                (("outcome", outcome),),
                "calls/min",
                "Shipping carrier rating calls per minute",
                per_minute([(t, 1.0) for t, _, o, _ in telemetry.carrier if o == outcome], "count"),
            )
            for outcome in ("ok", "timeout", "error")
        )
    if telemetry.partners:
        out.extend(
            Series(
                "partner_calls",
                (("outcome", outcome),),
                "calls/min",
                "Partner webhook deliveries per minute",
                per_minute([(t, 1.0) for t, _, o in telemetry.partners if o == outcome], "count"),
            )
            for outcome in ("ok", "timeout")
        )
    if telemetry.outbox_depth:
        out.append(
            Series(
                "outbox_depth",
                (),
                "events",
                "Partner events waiting in the outbox",
                per_minute([(t, float(d)) for t, d in telemetry.outbox_depth], "last"),
            )
        )
    return out


@dataclass(frozen=True)
class Alert:
    name: str
    fired_ms: float
    summary: str


def _sustained(points: tuple[float | None, ...], threshold: float, minutes: int) -> int | None:
    """Index of the minute where ``points`` has been above ``threshold`` for ``minutes`` in a row."""
    run = 0
    for i, value in enumerate(points):
        run = run + 1 if value is not None and value > threshold else 0
        if run >= minutes:
            return i
    return None


def evaluate_alerts(series: list[Series], from_minute: int = 0) -> list[Alert]:
    """The alert rules, in the order they fire. Each needs two bad minutes in a row.

    With ``from_minute``, only minutes from that one on are considered (used to judge a fix).
    """
    if from_minute:
        series = [replace(s, points=s.points[from_minute:]) for s in series]
    by_key = {s.key: s for s in series}
    alerts: list[Alert] = []
    routes = sorted({dict(s.labels)["route"] for s in series if s.name == "http_requests"})
    for route in routes:
        ok = by_key[f'http_requests{{route="{route}",status="2xx"}}'].points
        client = by_key[f'http_requests{{route="{route}",status="4xx"}}'].points
        bad = by_key[f'http_requests{{route="{route}",status="5xx"}}'].points
        ratio = tuple(
            (b or 0) / total if (total := (o or 0) + (c or 0) + (b or 0)) >= 20 else None
            for o, c, b in zip(ok, client, bad, strict=True)
        )
        if (i := _sustained(ratio, 0.05, 2)) is not None:
            alerts.append(
                Alert(
                    f"HighErrorRate {route}",
                    (from_minute + i + 1) * STEP_MS,
                    f"5xx ratio on {route} above 5% for 2 minutes (last minute: {ratio[i]:.0%})",
                )
            )
        p95 = by_key[f'http_latency_p95{{route="{route}"}}'].points
        slo = LATENCY_SLO_MS[route]
        if (i := _sustained(p95, slo, 2)) is not None:
            alerts.append(
                Alert(
                    f"HighLatency {route}",
                    (from_minute + i + 1) * STEP_MS,
                    f"p95 latency on {route} above {slo:.0f} ms for 2 minutes (last minute: {p95[i]:.0f} ms)",
                )
            )
    depth = by_key["queue_depth"].points
    if (i := _sustained(depth, 100.0, 2)) is not None:
        alerts.append(
            Alert(
                "QueueBacklog",
                (from_minute + i + 1) * STEP_MS,
                f"more than 100 jobs waiting for 2 minutes (last minute: {depth[i]:.0f})",
            )
        )
    outbox = by_key.get("outbox_depth")  # the larger shop only
    if outbox is not None and (i := _sustained(outbox.points, 300.0, 2)) is not None:
        alerts.append(
            Alert(
                "OutboxBacklog",
                (from_minute + i + 1) * STEP_MS,
                f"more than 300 partner events waiting for 2 minutes (last minute: {outbox.points[i]:.0f})",
            )
        )
    return sorted(alerts, key=lambda a: a.fired_ms)
