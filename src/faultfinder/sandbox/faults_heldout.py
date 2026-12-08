"""Held-out expert faults. Built like the expert tier, and kept apart from it.

Whoever tunes the agent's prompt must not read this module: these faults measure whether tuning on
the expert tier carried over to problems it never saw.
"""

from __future__ import annotations

import random

from faultfinder.sandbox.background import NOISE
from faultfinder.sandbox.changes import Edit
from faultfinder.sandbox.fault_kit import (
    CauseKind,
    Fault,
    FaultCommit,
    FaultPlan,
    exception_contains,
    slow_query_on,
)
from faultfinder.sandbox.faults_expert import (
    HOUR,
    RECEIPT_WAIT_LOG,
    any_of,
    before_window,
    receipt_waited,
)
from faultfinder.sandbox.world import MINUTE, Spike, Traffic

# 1. The queue table outgrows a claim query that lost its index days ago. ----------------------

_JOBS_INDEX_DROP = FaultCommit(
    "sam",
    "db: drop idx_jobs_queued",
    (
        Edit(
            path="shop/migrations/0004_jobs_index_cleanup.sql",
            old="",
            new="-- The queue is small and the worker polls it four times a second; the index only slows enqueues.\n"
            "DROP INDEX idx_jobs_queued;\n",
        ),
    ),
)
_JOB_SECONDS = 4.05  # jobs enqueued per second at normal traffic: receipts plus the inventory feed


def _plan_jobs(rng: random.Random, t0: float, variant: int) -> FaultPlan:
    """``past_jobs`` puts the table at the size where claiming a job costs as long as the worker can spare."""
    crossing_rows, hours, near = {
        0: (6_500, rng.uniform(20, 26), (("claim_job_docstring", 1.0),)),
        1: (6_300, rng.uniform(3, 5), ()),
        2: (6_700, rng.uniform(40, 44), (("worker_retry_comment", -0.5), ("claim_job_docstring", 2.0))),
        3: (6_400, rng.uniform(10, 14), (("inventory_decrement_log", 0.5),)),
    }[variant]
    past = int(crossing_rows - _JOB_SECONDS * t0 / 1000)
    decoys = tuple((minutes * MINUTE + rng.uniform(-10, 10) * 1000, NOISE[name]) for name, minutes in near)
    return FaultPlan(
        _JOBS_INDEX_DROP,
        decoys=decoys,
        commit_offset_ms=before_window(t0, hours),
        past_jobs=past,
        run_ms=18 * MINUTE,
    )


JOBS_TABLE = Fault(
    id="jobs_table_outgrows_claim",
    title="The job claim query lost its index days ago; the queue table has now outgrown it",
    mechanism=(
        "A migration deployed before the incident dropped idx_jobs_queued, so the worker's claim query scans the "
        "whole jobs table each time it looks for work. Finished jobs are never deleted, so the table grows with "
        "every checkout and every claim gets slower. Once a claim costs about as long as the worker's time "
        "between jobs, the worker can no longer keep up with new jobs and the queue grows. Restoring the index "
        "(on status and available_ms) fixes it."
    ),
    kind=CauseKind.SCHEMA_CHANGE,
    alert_prefix="QueueBacklog",
    culprit_files=("shop/migrations/0004_jobs_index_cleanup.sql",),
    plan=lambda rng, t0: _plan_jobs(rng, t0, 0),
    variant_plan=_plan_jobs,
    is_evidence=slow_query_on("jobs"),
    fix=lambda plan: (
        Edit(
            path="shop/migrations/0008_restore_jobs_index.sql",
            old="",
            new="CREATE INDEX idx_jobs_queued ON jobs (status, available_ms);\n",
        ),
    ),
    tier="heldout",
    noise_excludes=frozenset({"claim_job_docstring", "worker_retry_comment", "inventory_decrement_log"}),
)

# 2. A config key moves; the client quietly falls back to a default. ---------------------------

_TIMEOUT_DEFAULT = FaultCommit(
    "priya",
    "payments: default the provider timeout when config leaves it out",
    (
        Edit(
            path="shop/payments.py",
            old='timeout_ms=settings["timeout_ms"]',
            new='timeout_ms=settings.get("timeout_ms", 250)',
        ),
    ),
)
_PAYMENTS_SECTION = "[payments]\ntimeout_ms = 1500\nmax_retries = 1\n"


def _plan_config_move(rng: random.Random, t0: float, variant: int) -> FaultPlan:
    message = ("config: group the provider's connection settings", "Move provider settings into their own table")[
        variant % 2
    ]
    moved = (
        "[payments]\nmax_retries = 1\n\n[payments.provider]\n"
        "# Connection settings for the provider's API.\ntimeout_ms = 1500\n"
    )
    commit = FaultCommit("dana", message, (Edit(path="shop/config.toml", old=_PAYMENTS_SECTION, new=moved),))
    default_at, near = {
        0: (before_window(t0, rng.uniform(30, 34)), (("log_charge_amount", -0.4),)),
        1: (before_window(t0, rng.uniform(5, 7)), (("payments_attempt_names", 0.8),)),
        2: (-t0 + 1.5 * MINUTE, (("log_charge_amount", 0.5),)),
        3: (before_window(t0, rng.uniform(18, 22)), (("payments_attempt_names", -1.0), ("log_charge_amount", 2.0))),
    }[variant]
    decoys = tuple((minutes * MINUTE + rng.uniform(-10, 10) * 1000, NOISE[name]) for name, minutes in near)
    return FaultPlan(commit, decoys=((default_at, _TIMEOUT_DEFAULT), *decoys))


CONFIG_MOVE = Fault(
    id="config_key_moved_default_used",
    title="A config change moves the payment timeout where the client does not read it",
    mechanism=(
        "The config change moved timeout_ms from [payments] into a new [payments.provider] table, but the "
        "payments client still reads it from [payments], with a default of 250 ms added by an earlier change. "
        "The client therefore uses a 250 ms timeout, below the provider's normal response time, so most charge "
        "attempts time out and checkout returns 502. The provider is healthy. Moving the key back (or reading it "
        "from its new place) fixes it; the silent default is what turned the move into an outage."
    ),
    kind=CauseKind.CONFIG_CHANGE,
    alert_prefix="HighErrorRate POST /checkout",
    culprit_files=("shop/config.toml", "shop/payments.py"),
    plan=lambda rng, t0: _plan_config_move(rng, t0, 0),
    variant_plan=_plan_config_move,
    is_evidence=any_of(
        exception_contains("PaymentTimeout", "PaymentDeclined"), lambda line: line.event == "payments.charge_failed"
    ),
    tier="heldout",
    noise_excludes=frozenset({"payments_config_comment", "log_charge_amount", "payments_attempt_names"}),
)

# 3. A fixed pause per receipt, and a campaign that brings more checkouts than it allows. ------

_RECEIPT_TOTAL = '    total = int(payload["total_cents"])\n'


def _pacing(pause_ms: int, message: str) -> FaultCommit:
    return FaultCommit(
        "lena",
        message,
        (
            Edit(
                path="shop/config.toml",
                old="retry_base_s = 2\n",
                new="retry_base_s = 2\n"
                "# The mail provider accepts 20 sends a second per account; space receipts out to stay under it.\n"
                f"receipt_pause_ms = {pause_ms}\n",
            ),
            Edit(
                path="shop/worker.py",
                old=_RECEIPT_TOTAL,
                new='    rt.sleep_ms(rt.config["worker"]["receipt_pause_ms"])\n' + _RECEIPT_TOTAL,
            ),
        ),
    )


def _plan_campaign(rng: random.Random, t0: float, variant: int) -> FaultPlan:
    pause, spike, culprit_hours, log_hours, near = {
        0: (180, 1.5, rng.uniform(20, 24), rng.uniform(30, 34), ()),
        1: (170, 1.6, rng.uniform(2, 4), rng.uniform(26, 30), (("worker_retry_comment", 0.6),)),
        2: (180, 1.45, rng.uniform(8, 10), rng.uniform(12, 14), (("receipt_wording", -1.0),)),
        3: (160, 1.7, rng.uniform(38, 42), rng.uniform(14, 18), ()),
    }[variant]
    commit = _pacing(pause, ("worker: pace receipt emails", "Space out receipt sends")[variant % 2])
    near_decoys = tuple((minutes * MINUTE + rng.uniform(-10, 10) * 1000, NOISE[name]) for name, minutes in near)
    decoys = ((before_window(t0, log_hours), RECEIPT_WAIT_LOG), *near_decoys)
    return FaultPlan(
        commit,
        decoys=decoys,
        commit_offset_ms=before_window(t0, culprit_hours),
        traffic=Traffic(spikes=(Spike(t0, t0 + 2 * HOUR, spike),)),
    )


CAMPAIGN = Fault(
    id="receipt_pacing_under_campaign",
    title="A fixed pause per receipt caps the worker below a campaign's checkout rate",
    mechanism=(
        "A worker change deployed before the incident sleeps a fixed receipt_pause_ms (160 to 180 ms) before "
        "every receipt email, which caps the single worker at roughly four and a half receipts a second: just "
        "above normal checkout volume, and far below the mail provider's stated limit of 20 a second. A "
        "marketing campaign then raised traffic by half. The API copes, but receipts are enqueued faster than "
        "the worker can send them, so the queue grows steadily and receipt wait times climb. The pause is the "
        "cause; shortening it to what the provider's limit needs, or removing it, drains the queue."
    ),
    kind=CauseKind.CODE_CHANGE,
    also_kinds=(CauseKind.CONFIG_CHANGE,),
    alert_prefix="QueueBacklog",
    culprit_files=("shop/worker.py", "shop/config.toml"),
    plan=lambda rng, t0: _plan_campaign(rng, t0, 0),
    variant_plan=_plan_campaign,
    is_evidence=receipt_waited(2_000),
    tier="heldout",
    noise_excludes=frozenset({"worker_retry_comment", "receipt_wording"}),
)

HELDOUT_FAULTS = (JOBS_TABLE, CONFIG_MOVE, CAMPAIGN)
