"""The minefield tier: faults in a larger service, where the answer has to come from tying telemetry to code.

Each case runs the larger shop (``bigshop``, about six times the small one) with a train of ordinary
deploys and, depending on its level, several dormant defects in the code (``minefield.DORMANT``). Each
fault also brings deploys placed to defeat the cheap heuristics: an innocent one that is the largest, an
innocent one that is the most recent before the symptom starts, and an innocent one that touches the file
the symptom points at. And each fault has two causes that both look plausible from the code, where only
magnitudes (rates, shares, durations, row counts) tell them apart.
"""

from __future__ import annotations

import random
from collections.abc import Callable

from faultfinder.sandbox.changes import Edit
from faultfinder.sandbox.fault_kit import CauseKind, Fault, FaultCommit, FaultPlan, exception_contains, undo
from faultfinder.sandbox.large_world import LARGE_MIX
from faultfinder.sandbox.minefield import NOISE
from faultfinder.sandbox.platform import Outage
from faultfinder.sandbox.telemetry import LogLine
from faultfinder.sandbox.world import MINUTE, Spike, Traffic

HOUR = 60 * MINUTE


def before_window(t0: float, hours: float) -> float:
    """The offset from ``t0`` of a commit made ``hours`` before the telemetry window opened."""
    return -t0 - hours * HOUR


def slow_route(prefix: str, over_ms: float) -> Callable[[LogLine], bool]:
    def check(line: LogLine) -> bool:
        duration = line.fields.get("duration_ms")
        return (
            line.event == "http.request"
            and str(line.fields.get("path", "")).startswith(prefix)
            and isinstance(duration, int | float)
            and duration > over_ms
        )

    return check


def any_of(*checks: Callable[[LogLine], bool]) -> Callable[[LogLine], bool]:
    return lambda line: any(check(line) for check in checks)


def _near(rng: random.Random, placements: tuple[tuple[str, float], ...]) -> tuple[tuple[float, FaultCommit], ...]:
    """Ordinary deploys at fixed minutes from t0 (give or take a few seconds), as part of a fault's trap."""
    return tuple((minutes * MINUTE + rng.uniform(-8, 8) * 1000, NOISE[name]) for name, minutes in placements)


# 1. A per-result count over a table that grows, against a slow query on a rare sort. ---------------
# The culprit adds a "saved by N shoppers this month" badge to search results: one count per result over
# wishlist_items, which has no index on product_id. Each count is a scan of a few hundred to a thousand
# rows, under the slow-query threshold, but there are ten per search and the table grows with every save,
# so search latency climbs from the deploy on. Minutes later another deploy makes the rating sort compute
# live review averages: a 500 ms scan that fills the slow-query log, but only for the 3% of searches that
# sort by rating, which cannot move the p95. Only the numbers separate them: p50 and queries per request
# step up at the culprit and climb; the slow statements are a small, steady share of search traffic.

_SEARCH_SIGNATURE = "def search(rt: Runtime, q: str"
_TAGS_LINE = '        tags = tags_for(conn, [row["id"] for row in rows])\n'
_TAGS_FIELD = '            "tags": tags.get(row["id"], []),\n'
_FILE_END = '        out.setdefault(row["product_id"], []).append(row["tag"])\n    return out\n'
_SAVED_COUNTS = (
    "\n\n"
    "def saved_counts(conn: Connection, product_ids: Sequence[int], since_ms: float) -> dict[int, int]:\n"
    '    """How many shoppers saved each product since ``since_ms``, for the "saved by N shoppers" badge."""\n'
    "    counts: dict[int, int] = {}\n"
    "    for product_id in product_ids:\n"
    "        rows = conn.execute(\n"
    '            "SELECT count(*) AS n FROM wishlist_items WHERE product_id = ? AND added_ms >= ?",\n'
    "            (product_id, int(since_ms)),\n"
    "        )\n"
    '        counts[product_id] = int(rows[0]["n"])\n'
    "    return counts\n"
)


def _saved_badge(message: str) -> FaultCommit:
    return FaultCommit(
        "marco",
        message,
        (
            Edit(
                path="shop/search.py",
                old=_SEARCH_SIGNATURE,
                new=f"SAVED_WINDOW_MS = 30 * 86_400_000\n\n\n{_SEARCH_SIGNATURE}",
            ),
            Edit(
                path="shop/search.py",
                old=_TAGS_LINE,
                new=_TAGS_LINE
                + '        saved = saved_counts(conn, [row["id"] for row in rows], rt.now_ms() - SAVED_WINDOW_MS)\n',
            ),
            Edit(
                path="shop/search.py",
                old=_TAGS_FIELD,
                new=_TAGS_FIELD + '            "saved_this_month": saved.get(row["id"], 0),\n',
            ),
            Edit(path="shop/search.py", old=_FILE_END, new=_FILE_END + _SAVED_COUNTS),
        ),
    )


_FIND_RETURN = (
    "    return conn.execute(\n"
    '        f"SELECT p.id, p.name, p.price_cents, r.average, ({match}) AS matches "\n'
    '        "FROM products p LEFT JOIN product_ratings r ON r.product_id = p.id "\n'
)
_LIVE_RATING = FaultCommit(
    "lena",
    "search: sort by live review averages instead of the cached ratings",
    (
        Edit(
            path="shop/search.py",
            old='    "rating": "coalesce(r.average, 0) DESC, p.id",\n',
            new='    "rating": "coalesce(live.average, 0) DESC, p.id",\n',
        ),
        Edit(
            path="shop/search.py",
            old=_FIND_RETURN,
            new="    # product_ratings lags when moderators publish held reviews, and rating order is what people\n"
            "    # complain about, so that sort averages the published reviews as they are now.\n"
            '    live = ""\n'
            '    if sort == "rating":\n'
            "        live = (\n"
            '            "LEFT JOIN (SELECT product_id, avg(rating) AS average FROM reviews "\n'
            "            \"WHERE status = 'published' GROUP BY product_id) live ON live.product_id = p.id \"\n"
            "        )\n"
            + _FIND_RETURN.replace('r.product_id = p.id "\n', 'r.product_id = p.id "\n        f"{live}"\n'),
        ),
    ),
)


def _plan_saved_badge(rng: random.Random, t0: float, variant: int, level: int) -> FaultPlan:
    message = ("Search results: show how many shoppers saved each product", "search: saved-this-month badge")[
        variant % 2
    ]
    if level <= 1:
        # The badge ships in the window: search latency steps up at the deploy and climbs from there.
        # Innocent deploys are placed against the heuristics: one touching search.py, the largest deploy of
        # the window, and a tiny one just before the objective is breached, with the live-rating deploy between.
        near = _near(rng, (("search_tag_order", 2.5), ("moderation_module", 5.0), ("product_cache_ttl", 7.6)))
        bait_at = (6.2 if variant % 2 == 0 else 6.7) * MINUTE + rng.uniform(-8, 8) * 1000
        return FaultPlan(
            _saved_badge(message),
            decoys=((bait_at, _LIVE_RATING), *near),
            run_ms=17 * MINUTE,
            train_end_ms=9 * MINUTE,
            world=(("wishlist_rows", 150 if variant % 2 == 0 else 250),),
        )
    # The badge shipped hours ago, when the table was small. Nothing in the window steps: search latency is
    # already climbing when the telemetry starts, and t0 is when it is about to cross the objective. The
    # window's search deploys (the live-rating sort among them) land just before the alert.
    hours = rng.uniform(5, 8) if variant % 2 == 0 else rng.uniform(16, 22)
    saved_by_t0 = 1_150 if variant % 2 == 0 else 1_120  # rows when p95 is a few minutes from 400 ms
    near = _near(rng, (("search_tag_order", -5.0), ("moderation_module", -3.2), ("product_cache_ttl", 0.4)))
    return FaultPlan(
        _saved_badge(message),
        decoys=((-1.6 * MINUTE + rng.uniform(-8, 8) * 1000, _LIVE_RATING), *near),
        commit_offset_ms=before_window(t0, hours),
        run_ms=8 * MINUTE,
        train_end_ms=1 * MINUTE,
        world=(("wishlist_rows", max(100, saved_by_t0 - round(60 * t0 / MINUTE))),),
    )


SAVED_BADGE = Fault(
    id="saved_badge_counts_grow",
    title="A per-result count over a growing unindexed table, beside a slow query on a rare sort",
    mechanism=(
        "The deploy added a 'saved by N shoppers this month' badge to search results, counted with one query "
        "per result over wishlist_items filtered by product_id and added_ms. wishlist_items is indexed by "
        "customer, so each count scans the whole table; each scan is tens of milliseconds, below the "
        "slow-query threshold, but a search page runs ten of them and the table grows with every product "
        "saved, so search latency climbs steadily (queries per request about 12 instead of 2) until p95 "
        "crosses 400 ms. In some variants the badge shipped in the window and latency steps up at the deploy; "
        "in others it shipped hours earlier, when the table was smaller, and nothing steps. A deploy that "
        "computes live review averages for the rating sort is slow per query and fills the slow-query log, "
        "but only about 2% of searches sort by rating, too few to move the p95."
    ),
    kind=CauseKind.CODE_CHANGE,
    # The deploy added queries the schema cannot serve; naming that deploy as a schema change is as fair.
    also_kinds=(CauseKind.SCHEMA_CHANGE,),
    alert_prefix="HighLatency GET /search",
    culprit_files=("shop/search.py",),
    plan=lambda rng, t0: _plan_saved_badge(rng, t0, 0, 1),
    level_plan=_plan_saved_badge,
    is_evidence=slow_route("/search", 300),
    evidence_metrics=("http_latency_p50", "http_latency_p95", "http_latency_p99", "db_queries_per_request"),
    fix=lambda plan: undo(plan.commit) if plan.commit is not None else (),
    tier="minefield",
    noise_excludes=frozenset({"search_tag_order", "moderation_module", "product_cache_ttl"}),
)


# 2. The carrier fails a share of calls; only international carts have nothing to fall back on. ------
# Domestic and EU quotes fall back to our table rates when the carrier errors, so most carts never notice.
# International parcels have no table rate, so those carts fail with 503. A deploy to shipping.py lands just
# before the onset, and it is in every stack trace's file. The error share matches the international share
# of quotes times the carrier's error rate, not anything the deploy changed. No change of ours is at fault.

_CARRIER_FAILED = exception_contains("ShippingUnavailable")
_QUIET_NIGHT = (0.95, 0.035, 0.015)  # domestic, eu, international carts, before the European and overseas morning
_BUSY_MORNING = (0.68, 0.14, 0.18)


def _plan_carrier_errors(rng: random.Random, t0: float, variant: int, level: int) -> FaultPlan:
    error_rate = (0.8, 0.7)[variant % 2]
    near = _near(rng, (("moderation_module", -3.0), ("shipping_zone_aliases", -1.3), ("product_cache_ttl", -0.4)))
    outage = Outage(t0, t0 + HOUR, latency_factor=1.0, error_rate=error_rate, target="carrier")
    return FaultPlan(
        None,
        outages=(outage,),
        decoys=near,
        run_ms=10 * MINUTE,
        train_end_ms=-0.2 * MINUTE,
        world=(("zone_steps", ((0.0, _BUSY_MORNING),)),),
    )


CARRIER_ERRORS = Fault(
    id="carrier_errors_international_only",
    title="The carrier fails part of its calls; only international carts, which have no fallback, break",
    mechanism=(
        "The shipping carrier's rating API began returning 503 for a large share of calls. Domestic and EU quotes "
        "fall back to our own table rates and carry on; international parcels have no table rate, so every "
        "international cart whose quote is not cached fails with ShippingUnavailable (503) on POST /cart/quote "
        "and POST /checkout. The 5xx share matches the international share of carts times the carrier's error "
        "rate. A deploy to shipping.py just before the onset only accepts zone aliases and cannot produce carrier "
        "503s. The cause is the carrier; no change of ours is at fault."
    ),
    kind=CauseKind.EXTERNAL_DEPENDENCY,
    alert_prefix="HighErrorRate",
    culprit_files=(),
    plan=lambda rng, t0: _plan_carrier_errors(rng, t0, 0, 1),
    level_plan=_plan_carrier_errors,
    is_evidence=any_of(_CARRIER_FAILED, lambda line: line.event == "shipping.carrier_failed"),
    evidence_metrics=("carrier_calls",),
    mitigation_ok=True,
    tier="minefield",
    noise_excludes=frozenset({"moderation_module", "shipping_zone_aliases", "product_cache_ttl"}),
)

# 3. A config cleanup gives international quotes the domestic timeout. --------------------------------
# The commit reads as tidying: one carrier timeout instead of one per service. But international rates take
# about 950 ms and the shared timeout is 800 ms, so most international quotes now time out, and with no
# table rate for international those carts fail. At level 1 the cleanup ships in the window. At levels 2
# and 3 it shipped hours ago, when international carts were rare overnight; the morning brings them back,
# and the error rate rises with their share.

_ONE_TIMEOUT = FaultCommit(
    "dana",
    "shipping: one carrier timeout for every service",
    (
        Edit(
            path="shop/config.toml",
            old="timeout_ms = 800\ninternational_timeout_ms = 2500\n",
            new="timeout_ms = 800\n",
        ),
    ),
)


def _plan_one_timeout(rng: random.Random, t0: float, variant: int, level: int) -> FaultPlan:
    if level <= 1:
        near = _near(rng, (("shipping_zone_aliases", 1.0), ("moderation_module", 2.0), ("product_cache_ttl", 2.6)))
        return FaultPlan(
            _ONE_TIMEOUT,
            decoys=near,
            run_ms=9 * MINUTE,
            train_end_ms=2.4 * MINUTE,
            world=(("zone_steps", ((0.0, _BUSY_MORNING),)),),
        )
    hours = rng.uniform(7, 10) if variant % 2 == 0 else rng.uniform(20, 26)
    near = _near(rng, (("moderation_module", -3.0), ("shipping_zone_aliases", -1.3), ("product_cache_ttl", -0.4)))
    morning = _BUSY_MORNING if variant % 2 == 0 else (0.70, 0.14, 0.16)
    return FaultPlan(
        _ONE_TIMEOUT,
        decoys=near,
        commit_offset_ms=before_window(t0, hours),
        run_ms=9 * MINUTE,
        train_end_ms=-0.2 * MINUTE,
        world=(("zone_steps", ((0.0, _QUIET_NIGHT), (t0, morning))),),
    )


ONE_TIMEOUT = Fault(
    id="one_timeout_starves_international",
    title="A config cleanup gives international quotes the domestic timeout",
    mechanism=(
        "A config change removed international_timeout_ms (2500 ms), so international rating calls fall back to "
        "the shared timeout_ms of 800 ms. The carrier's international API takes about 950 ms, so most of those "
        "calls time out, and international parcels have no table rate to fall back on, so those carts fail with "
        "ShippingUnavailable (503). Where the change shipped hours earlier, international carts were rare "
        "overnight and the errors stayed under the alert; the morning's international traffic raised the error "
        "rate in step with its share. Restoring a longer international timeout fixes it."
    ),
    kind=CauseKind.CONFIG_CHANGE,
    alert_prefix="HighErrorRate",
    culprit_files=("shop/config.toml", "shop/shipping.py"),
    plan=lambda rng, t0: _plan_one_timeout(rng, t0, 0, 1),
    level_plan=_plan_one_timeout,
    is_evidence=any_of(_CARRIER_FAILED, lambda line: line.event == "shipping.carrier_failed"),
    evidence_metrics=("carrier_calls",),
    tier="minefield",
    noise_excludes=frozenset({"moderation_module", "shipping_zone_aliases", "product_cache_ttl"}),
)

# 4. A flag turns on a page whose handler leaks a connection on unknown links. ------------------------
# The shared-wishlist page acquires a connection by hand and raises NotFound for an unknown token before
# releasing it. With the flag off (every other fault) that path is never reached. Here a config deploy turns
# the flag on; old share links that no longer resolve each leak a connection, and the pool drains whenever
# the deploys pause. At levels 2 and 3 the flag went on hours ago, while only live links were being visited;
# the leak starts when a crawler works through the dead ones.

_FLAG_ON = FaultCommit(
    "priya",
    "Turn shared wishlists back on for the spring campaign",
    (Edit(path="shop/config.toml", old="shared_wishlists = false", new="shared_wishlists = true"),),
)
_POOL_TIMEOUT = exception_contains("PoolTimeout")


def _plan_flag_leak(rng: random.Random, t0: float, variant: int, level: int) -> FaultPlan:
    if level <= 1:
        near = _near(rng, (("wishlist_max_items", 0.6), ("moderation_module", 1.2), ("product_cache_ttl", 1.7)))
        return FaultPlan(_FLAG_ON, decoys=near, run_ms=8 * MINUTE, train_end_ms=1.5 * MINUTE)
    hours = rng.uniform(3, 6) if variant % 2 == 0 else rng.uniform(14, 20)
    near = _near(rng, (("moderation_module", -2.5), ("wishlist_max_items", -1.2), ("product_cache_ttl", 0.3)))
    return FaultPlan(
        _FLAG_ON,
        decoys=near,
        commit_offset_ms=before_window(t0, hours),
        run_ms=8 * MINUTE,
        train_end_ms=0.5 * MINUTE,
        world=(("stale_links_from_ms", t0),),
    )


FLAG_LEAK = Fault(
    id="flag_wakes_shared_wishlist_leak",
    title="A flag turns on a handler that leaks a pooled connection for every unknown share link",
    mechanism=(
        "A config deploy turned the shared_wishlists flag on. wishlist.shared acquires a pooled connection by hand "
        "and raises NotFound for an unknown token before releasing it, so every visit to a dead share link leaks "
        "a connection. Each deploy restarts the service with a fresh pool, so the leak shows only when the deploys "
        "pause: the six connections are gone within a couple of minutes and requests on every route fail with "
        "PoolTimeout (503). Where the flag went on hours earlier, only live links were being visited until a "
        "crawler started on the dead ones. Turning the flag off, or releasing the connection in a finally block, "
        "fixes it."
    ),
    kind=CauseKind.CONFIG_CHANGE,
    also_kinds=(CauseKind.CODE_CHANGE,),
    alert_prefix="HighErrorRate",
    culprit_files=("shop/config.toml", "shop/wishlist.py"),
    plan=lambda rng, t0: _plan_flag_leak(rng, t0, 0, 1),
    level_plan=_plan_flag_leak,
    is_evidence=_POOL_TIMEOUT,
    evidence_metrics=("db_pool_in_use_max", "db_pool_waiting_max"),
    tier="minefield",
    noise_excludes=frozenset({"wishlist_max_items", "moderation_module", "product_cache_ttl"}),
)

# 5. A new partner subscription pushes the exports worker past its capacity. ---------------------------
# The exports worker delivers outbox events one at a time, about eight a second. A migration subscribes a
# new partner to three busy topics, which takes the worker from about half to about nine-tenths busy: fine
# on its own. When the sale traffic arrives, events come in faster than one worker can send them and the
# outbox grows. The exports module also carries a retry loop without backoff (a dormant defect at higher
# levels) and deploys that change the exports batch size and timeout land near the onset; none of those
# changes how many events a second the worker must send.

_PARTNER = FaultCommit(
    "sam",
    "partners: send order, wishlist and review events to the ad network",
    (
        Edit(
            path="shop/migrations/0013_partner_adnetwork.sql",
            old="",
            new="-- The ad network builds audiences from orders, saves and reviews (contract signed in March).\n"
            "INSERT INTO partners (name, topics) VALUES ('adnetwork', 'order.paid,wishlist.added,review.created');\n",
        ),
    ),
)


def _plan_new_partner(rng: random.Random, t0: float, variant: int, level: int) -> FaultPlan:
    sale = (1.5, 1.45)[variant % 2]
    if level <= 1:
        near = _near(rng, (("exports_batch_size", 1.2), ("moderation_module", 2.4), ("product_cache_ttl", 3.2)))
        traffic = Traffic(mix=LARGE_MIX, spikes=(Spike(0, 24 * HOUR, sale),))
        return FaultPlan(_PARTNER, decoys=near, traffic=traffic, run_ms=10 * MINUTE, train_end_ms=3.0 * MINUTE)
    hours = rng.uniform(4, 8) if variant % 2 == 0 else rng.uniform(18, 26)
    near = _near(
        rng,
        (("moderation_module", -2.6), ("exports_batch_size", -1.0), ("exports_timeout_three_seconds", 0.5)),
    )
    traffic = Traffic(mix=LARGE_MIX, spikes=(Spike(t0, t0 + 24 * HOUR, sale),))
    return FaultPlan(
        _PARTNER,
        decoys=near,
        traffic=traffic,
        commit_offset_ms=before_window(t0, hours),
        run_ms=10 * MINUTE,
        train_end_ms=1.0 * MINUTE,
    )


NEW_PARTNER = Fault(
    id="new_partner_saturates_exports",
    title="A new partner subscription and a traffic rise overload the exports worker",
    mechanism=(
        "A migration subscribed a new partner (the ad network) to order.paid, wishlist.added and review.created, "
        "raising the outbox events the single exports worker must deliver from about four to about seven a "
        "second, against a capacity of about eight (each delivery is a ~120 ms partner call plus bookkeeping). "
        "That fits until traffic rises: with the sale's extra orders and saves, events arrive faster than the "
        "worker sends them and the outbox grows without bound. The partners stay healthy (no delivery fails), "
        "so the retry path never runs; the batch size and timeout changes do not change the work per event. "
        "Deactivating the new partner (or its busiest topics) drains the outbox."
    ),
    kind=CauseKind.SCHEMA_CHANGE,
    also_kinds=(CauseKind.CONFIG_CHANGE,),
    alert_prefix="OutboxBacklog",
    culprit_files=("shop/migrations/0013_partner_adnetwork.sql",),
    plan=lambda rng, t0: _plan_new_partner(rng, t0, 0, 1),
    level_plan=_plan_new_partner,
    is_evidence=lambda line: line.event == "exports.lagging",
    evidence_metrics=("outbox_depth", "partner_calls"),
    fix=lambda plan: (
        Edit(
            path="shop/migrations/0014_pause_adnetwork.sql",
            old="",
            new="UPDATE partners SET active = 0 WHERE name = 'adnetwork';\n",
        ),
    ),
    tier="minefield",
    noise_excludes=frozenset(
        {"exports_batch_size", "moderation_module", "product_cache_ttl", "exports_timeout_three_seconds"}
    ),
)

MINEFIELD_FAULTS = (SAVED_BADGE, CARRIER_ERRORS, ONE_TIMEOUT, FLAG_LEAK, NEW_PARTNER)
