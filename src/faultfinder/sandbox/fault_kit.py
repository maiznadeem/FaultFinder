"""What a fault is made of. The catalogues (``faults``, ``faults_expert``, ``faults_heldout``) build on these.

A fault knows how to introduce itself into a scenario, which alert it should trip, what the right
diagnosis is, which log lines count as evidence for it, and a reference fix. The reference fix is
not shown to the agent; tests use it to prove each fault is real and fixable.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum

from faultfinder.sandbox.changes import Edit
from faultfinder.sandbox.platform import Outage
from faultfinder.sandbox.telemetry import LogLine
from faultfinder.sandbox.world import MINUTE, Traffic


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
class Partner:
    """A second change the incident needs as much as the first: either one undone ends it."""

    offset_ms: float  # from t0; far negative lands before the telemetry window
    kind: CauseKind
    commit: FaultCommit


@dataclass(frozen=True)
class FaultPlan:
    """How one variant of a fault enters a scenario, relative to the fault time ``t0``.

    The fields after ``decoys`` are used by the expert tier only; their defaults describe every core and
    hard fault, which always deploy their commit at ``t0`` into the shop's usual traffic and data.
    """

    commit: FaultCommit | None
    outages: tuple[Outage, ...] = ()
    malformed_after_ms: tuple[float, ...] = ()
    decoys: tuple[tuple[float, FaultCommit], ...] = ()  # innocent commits at an offset from t0, part of the trap
    commit_offset_ms: float = 0.0  # where the culprit lands relative to t0; far negative is before the window
    partner: Partner | None = None
    traffic: Traffic | None = None
    big_accounts: tuple[tuple[int, int], ...] = ()
    past_jobs: int = 0
    run_ms: float = 15 * MINUTE  # how long the world runs after t0
    train_end_ms: float = 6 * MINUTE  # the background deploy train runs until t0 plus this
    world: tuple[tuple[str, object], ...] = ()  # minefield only: WorldSpec fields to set, such as data sizes


PlanFn = Callable[[random.Random, float], FaultPlan]
VariantPlanFn = Callable[[random.Random, float, int], FaultPlan]


@dataclass(frozen=True)
class Fault:
    id: str
    title: str
    mechanism: str  # the reference explanation the judge compares the agent's against
    kind: CauseKind
    alert_prefix: str
    culprit_files: tuple[str, ...]
    plan: PlanFn
    is_evidence: Callable[[LogLine], bool]
    fix: Callable[[FaultPlan], tuple[Edit, ...]] | None = None
    tier: str = "core"  # "hard" faults remove the core shortcuts; "expert" and "heldout" need reasoning
    # Expert-tier fields. Defaults keep the core and hard faults exactly as they were.
    variant_plan: VariantPlanFn | None = None  # a plan that also takes the case's variant number
    also_kinds: tuple[CauseKind, ...] = ()  # other cause kinds that describe the same culprit change fairly
    mitigation_ok: bool = False  # an outside cause where a code change is also accepted, if it verifies
    noise_excludes: frozenset[str] = field(default_factory=frozenset)  # background commits that clash with it
    # Minefield only: metrics whose reading, at or after the fault time, is evidence as good as a log line
    # (a latency fault's latency and queries per request). Empty for every older fault.
    evidence_metrics: tuple[str, ...] = ()
    # Minefield only: a plan that also takes the case's level, for faults whose culprit moves with the level.
    level_plan: Callable[[random.Random, float, int, int], FaultPlan] | None = None

    def plan_at(self, rng: random.Random, t0: float, variant: int, level: int) -> FaultPlan:
        return self.level_plan(rng, t0, variant, level) if self.level_plan else self.plan_for(rng, t0, variant)

    def plan_for(self, rng: random.Random, t0: float, variant: int) -> FaultPlan:
        return self.variant_plan(rng, t0, variant) if self.variant_plan is not None else self.plan(rng, t0)

    def reference_fix(self, plan: FaultPlan) -> tuple[Edit, ...]:
        """A fix that resolves the incident. By default, the fault's own commit undone."""
        if self.fix is not None:
            return self.fix(plan)
        if plan.commit is None:
            return ()
        return undo(plan.commit)


def undo(commit: FaultCommit) -> tuple[Edit, ...]:
    """The edits that take a commit back out (they apply as long as nothing later touched the same text)."""
    return tuple(Edit(path=e.path, old=e.new, new=e.old) for e in reversed(commit.edits))


def exception_contains(*needles: str) -> Callable[[LogLine], bool]:
    def check(line: LogLine) -> bool:
        return line.exception is not None and any(n in line.exception for n in needles)

    return check


def event_is(*events: str) -> Callable[[LogLine], bool]:
    return lambda line: line.event in events


def slow_query_on(*tables: str) -> Callable[[LogLine], bool]:
    """A slow-query log line for a statement that reads one of ``tables``."""

    def check(line: LogLine) -> bool:
        statement = str(line.fields.get("statement", ""))
        return line.event == "db.slow_query" and any(f"FROM {t}" in statement for t in tables)

    return check
