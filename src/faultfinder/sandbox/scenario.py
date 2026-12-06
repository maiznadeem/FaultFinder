"""Build an incident from a case: history, deploys, a fault, distractors; run it; keep the ground truth apart."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any

from faultfinder.sandbox.changes import Edit, EditError, apply_edits, changed_files, commit_id, unified_diff
from faultfinder.sandbox.faults import CATALOGUE, CauseKind, Fault, FaultPlan
from faultfinder.sandbox.metrics import STEP_MS, Alert, Series, build_series, evaluate_alerts
from faultfinder.sandbox.platform import Outage
from faultfinder.sandbox.telemetry import LogLine, Telemetry
from faultfinder.sandbox.world import MINUTE, Deploy, WorldSpec, baseline_files, simulate

INCIDENT_TAIL_MS = 3 * MINUTE  # how long after the alert the agent's snapshot ends
FIX_SETTLE_MS = 2 * MINUTE  # time a fix gets to take effect before it is judged
FIX_WINDOW_MS = 8 * MINUTE  # how long a fix must keep the service healthy

# Harmless commits that land near the fault, so "the most recent deploy" is not always the answer.
DISTRACTORS: dict[str, tuple[str, str, Edit]] = {
    "document_cache_ttl": (
        "tom",
        "Document the product cache TTL",
        Edit(
            path="shop/config.toml",
            old="[cache]\n",
            new="[cache]\n# Product pages change rarely; a couple of minutes keeps stock counts fresh enough.\n",
        ),
    ),
    "receipt_wording": (
        "priya",
        "Friendlier receipt subject line",
        Edit(path="shop/worker.py", old='f"Receipt for order {', new='f"Thanks for your order! Receipt for order {'),
    ),
    "longer_product_cache": (
        "tom",
        "Cache product pages a little longer",
        Edit(path="shop/config.toml", old="product_ttl_s = 120", new="product_ttl_s = 180"),
    ),
    "pool_timeout_headroom": (
        "sam",
        "Give pool waits a little more headroom",
        Edit(path="shop/config.toml", old="pool_timeout_ms = 250", new="pool_timeout_ms = 300"),
    ),
    "log_charge_amount": (
        "priya",
        "Log the amount on failed charges",
        Edit(
            path="shop/payments.py",
            old="attempt=attempt, error=str(exc)",
            new="attempt=attempt, amount_cents=amount_cents, error=str(exc)",
        ),
    ),
    "orders_docstring": (
        "lena",
        "db: note that recent_orders is newest first",
        Edit(
            path="shop/db.py",
            old="def recent_orders(conn: Connection, customer_id: int, limit: int) -> list[Row]:\n",
            new=(
                "def recent_orders(conn: Connection, customer_id: int, limit: int) -> list[Row]:\n"
                '    """The customer\'s latest orders, newest first."""\n'
            ),
        ),
    ),
}


class ScenarioError(RuntimeError):
    """A case did not produce the incident it was built for (a bug in the case, not the agent)."""


@dataclass(frozen=True)
class Case:
    """The recipe for one benchmark item. Everything else follows from it deterministically."""

    id: str
    fault: str
    seed: int
    distractors: tuple[str, ...] = ()
    brownout: bool = False
    malformed_before: int = 1

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Case:
        """Rebuild a case from its JSON form (lists become tuples again)."""
        return cls(**{**data, "distractors": tuple(data.get("distractors", ()))})


@dataclass(frozen=True)
class Commit:
    id: str
    at_ms: float
    author: str
    message: str
    before: dict[str, str]
    after: dict[str, str]

    @cached_property
    def diff(self) -> str:
        return unified_diff(self.before, self.after)

    @cached_property
    def files_changed(self) -> list[str]:
        return changed_files(self.before, self.after)


@dataclass(frozen=True)
class GroundTruth:
    fault: Fault
    plan: FaultPlan
    fault_at_ms: float
    deploy_id: str | None
    evidence_log_ids: frozenset[int]

    @property
    def kind(self) -> CauseKind:
        return self.fault.kind


@dataclass(frozen=True)
class Incident:
    """Everything the agent may look at. Built from the telemetry up to ``now_ms`` only."""

    case_id: str
    alert: Alert
    now_ms: float
    logs: list[LogLine]
    series: list[Series]
    commits: list[Commit]

    @property
    def files(self) -> dict[str, str]:
        return self.commits[-1].after


@dataclass
class Scenario:
    case: Case
    spec: WorldSpec
    history: list[Commit]
    truth_partial: tuple[Fault, FaultPlan, float, str | None]

    def run(self) -> tuple[Incident, GroundTruth]:
        """Simulate the scenario and cut the snapshot three minutes after the fault's alert."""
        fault, plan, t0, deploy_id = self.truth_partial
        telemetry = simulate(self.spec)
        series = build_series(telemetry, self.spec.duration_ms)
        alerts = evaluate_alerts(series)
        early = [a for a in alerts if a.fired_ms <= t0]
        if early:
            raise ScenarioError(f"{self.case.id}: alert before the fault: {early[0]}")
        alert = next((a for a in alerts if a.name.startswith(fault.alert_prefix)), None)
        if alert is None:
            raise ScenarioError(f"{self.case.id}: fault never tripped {fault.alert_prefix!r}; alerts: {alerts}")
        now = alert.fired_ms + INCIDENT_TAIL_MS
        incident = Incident(
            case_id=self.case.id,
            alert=alert,
            now_ms=now,
            logs=_cut_logs(telemetry, now),
            series=build_series(telemetry, now),
            commits=[c for c in self.history if c.at_ms <= now],
        )
        evidence = frozenset(line.id for line in incident.logs if line.t_ms >= t0 and fault.is_evidence(line))
        return incident, GroundTruth(fault, plan, t0, deploy_id, evidence)


def _cut_logs(telemetry: Telemetry, now: float) -> list[LogLine]:
    return [line for line in telemetry.logs if line.t_ms <= now]


def build(case: Case) -> Scenario:
    """Lay out the commit history and the world for ``case``."""
    fault = CATALOGUE[case.fault]
    rng = random.Random(f"{case.seed}:{case.id}:layout")
    t0 = round(rng.uniform(8, 12) * MINUTE)
    plan = fault.plan(random.Random(f"{case.seed}:{case.id}:fault"), t0)

    events: list[tuple[float, str, str, tuple[Edit, ...]]] = []
    if plan.commit is not None:
        events.append((t0, plan.commit.author, plan.commit.message, plan.commit.edits))
    for i, name in enumerate(case.distractors):
        author, message, edit = DISTRACTORS[name]
        offset = rng.uniform(1.5, 6) * MINUTE * (-1 if i % 2 == 0 else 0.4)
        events.append((round(t0 + offset), author, message, (edit,)))
    events.sort(key=lambda e: e[0])

    base = baseline_files()
    root = Commit(
        commit_id("", "Initial import of the shop service", base),
        -2 * 24 * 60 * MINUTE,
        "tom",
        "Initial import of the shop service",
        {},
        base,
    )
    history = [root]
    deploys = [Deploy(root.id, 0, root.author, root.message, base)]
    fault_deploy: str | None = None
    for at, author, message, edits in events:
        parent = history[-1]
        try:
            files = apply_edits(parent.after, edits)
        except EditError as exc:
            raise ScenarioError(f"{case.id}: commit {message!r} does not apply: {exc}") from exc
        commit = Commit(commit_id(parent.id, message, files), at, author, message, parent.after, files)
        history.append(commit)
        deploys.append(Deploy(commit.id, at, author, message, files))
        if plan.commit is not None and message == plan.commit.message and at == t0:
            fault_deploy = commit.id

    outages = list(plan.outages)
    if case.brownout:
        start = rng.uniform(2, t0 / MINUTE - 3) * MINUTE
        outages.append(Outage(start, start + 90_000, latency_factor=2.0, error_rate=0.0))
    malformed = sorted(rng.uniform(1, t0 / MINUTE - 1) * MINUTE for _ in range(case.malformed_before))
    malformed += [t0 + dt for dt in plan.malformed_after_ms]

    spec = WorldSpec(
        seed=case.seed,
        duration_ms=t0 + 15 * MINUTE,
        deploys=tuple(deploys),
        outages=tuple(outages),
        malformed_feed_at_ms=tuple(malformed),
    )
    return Scenario(case, spec, history, (fault, plan, t0, fault_deploy))


@dataclass(frozen=True)
class FixVerdict:
    """What happened when a proposed fix was deployed into the incident and the traffic re-run."""

    applied: bool
    healthy: bool
    detail: str
    alerts_after: tuple[Alert, ...] = ()


def verify_fix(scenario: Scenario, incident: Incident, edits: Sequence[Edit]) -> FixVerdict:
    """Deploy ``edits`` on top of the incident's code at the snapshot time and re-run the traffic.

    The fix gets ``FIX_SETTLE_MS`` to take effect; then the service must stay free of every
    alert for ``FIX_WINDOW_MS``. Outside events (a provider outage) carry on as before, so a code
    change cannot "fix" them.
    """
    try:
        files = apply_edits(incident.files, edits)
    except EditError as exc:
        return FixVerdict(applied=False, healthy=False, detail=f"patch does not apply: {exc}")
    head = incident.commits[-1]
    fix = Deploy(commit_id(head.id, "Proposed fix", files), incident.now_ms, "agent", "Proposed fix", files)
    end = incident.now_ms + FIX_SETTLE_MS + FIX_WINDOW_MS
    spec = replace(
        scenario.spec,
        deploys=(*(d for d in scenario.spec.deploys if d.at_ms <= incident.now_ms), fix),
        duration_ms=end,
    )
    try:
        telemetry = simulate(spec)
    except Exception as exc:  # the patched code can fail to import or crash the platform
        return FixVerdict(applied=True, healthy=False, detail=f"service failed to run with the patch: {exc!r}")
    first = int((incident.now_ms + FIX_SETTLE_MS) // STEP_MS) + 1
    alerts = tuple(evaluate_alerts(build_series(telemetry, end), from_minute=first))
    if alerts:
        return FixVerdict(True, False, f"still alerting after the fix: {alerts[0].name}", alerts)
    return FixVerdict(True, True, "no alerts in the eight minutes after the fix settled")
