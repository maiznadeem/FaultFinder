"""The sandbox must be deterministic, quiet when healthy, and each fault must be real and fixable."""

from __future__ import annotations

import hashlib
import re
from dataclasses import replace
from functools import lru_cache

import pytest
from conftest import SIMULATIONS_KEPT, fail_open, run_benchmark_case, status_remap

from faultfinder.sandbox.changes import Edit, EditError, apply_edits
from faultfinder.sandbox.faults import CATALOGUE, CORE, CauseKind
from faultfinder.sandbox.metrics import build_series, evaluate_alerts
from faultfinder.sandbox.platform import Outage
from faultfinder.sandbox.scenario import (
    EXPERT_TIERS,
    MINEFIELD_TIER,
    Case,
    GroundTruth,
    Incident,
    Scenario,
    build,
    service_problem,
    verify_fix,
)
from faultfinder.sandbox.telemetry import RequestRecord
from faultfinder.sandbox.world import MINUTE, Deploy, WorldSpec, baseline_files, simulate

ALL_DISTRACTORS = ("document_cache_ttl", "log_charge_amount", "orders_docstring")
# The minefield tier runs a larger service at three levels; tests/test_minefield.py covers its faults.
SMALL_SHOP_FAULTS = sorted(f for f, spec in CATALOGUE.items() if spec.tier != MINEFIELD_TIER)


@lru_cache(maxsize=SIMULATIONS_KEPT)
def run_case(fault: str) -> tuple[Scenario, Incident, GroundTruth]:
    if CATALOGUE[fault].tier in EXPERT_TIERS:
        # Expert faults are designed per variant, so the tests use a real benchmark case (all four variants of
        # every expert fault were checked the same way when the tier was built).
        return run_benchmark_case(f"{fault}-1")
    # Hard faults bring their own decoy commits, which reuse two of the distractor edits.
    distractors = ("document_cache_ttl", "log_charge_amount") if fault in CORE else ("document_cache_ttl",)
    scenario = build(Case(f"{fault}-t", fault, seed=11, distractors=distractors, brownout=True))
    incident, truth = scenario.run()
    return scenario, incident, truth


def _digest(case: Case) -> str:
    incident, _ = build(case).run()
    return hashlib.sha256("\n".join(line.render() for line in incident.logs).encode()).hexdigest()


def test_runs_are_deterministic() -> None:
    case = Case("det", "bundle_discount_keyerror", seed=3, distractors=("receipt_wording",))
    assert _digest(case) == _digest(case)


def test_healthy_service_does_not_alert() -> None:
    base = baseline_files()
    spec = WorldSpec(
        seed=5,
        duration_ms=25 * MINUTE,
        deploys=(Deploy("base", 0, "tom", "initial", base),),
        outages=(Outage(6 * MINUTE, 6 * MINUTE + 90_000, latency_factor=2.0, error_rate=0.0),),
        malformed_feed_at_ms=(3 * MINUTE, 9 * MINUTE),
    )
    telemetry = simulate(spec)
    assert evaluate_alerts(build_series(telemetry, spec.duration_ms)) == []
    assert sum(1 for line in telemetry.logs if line.event == "job.dead_lettered") == 2


def test_provider_slowdown_alone_does_not_page() -> None:
    """The trigger for charge_holds_connection is harmless without the faulty deploy."""
    spec = WorldSpec(
        seed=11,
        duration_ms=25 * MINUTE,
        deploys=(Deploy("base", 0, "tom", "initial", baseline_files()),),
        outages=(Outage(10 * MINUTE, 60 * MINUTE, latency_factor=3.4, error_rate=0.0),),
    )
    assert evaluate_alerts(build_series(simulate(spec), spec.duration_ms)) == []


@pytest.mark.parametrize("fault", SMALL_SHOP_FAULTS)
def test_fault_trips_its_alert_after_the_fault(fault: str) -> None:
    _, incident, truth = run_case(fault)
    assert incident.alert.name.startswith(CATALOGUE[fault].alert_prefix)
    assert incident.alert.fired_ms > truth.fault_at_ms
    assert truth.evidence_log_ids, "the fault left no evidence in the logs"
    deployed = {c.id for c in incident.commits}
    if truth.kind is CauseKind.EXTERNAL_DEPENDENCY:
        assert truth.deploy_id is None
    else:
        assert truth.deploy_id in deployed
    assert max(line.t_ms for line in incident.logs) <= incident.now_ms


@pytest.mark.parametrize(
    "fault", [f for f in SMALL_SHOP_FAULTS if CATALOGUE[f].kind is not CauseKind.EXTERNAL_DEPENDENCY]
)
def test_reference_fix_resolves_the_incident(fault: str) -> None:
    scenario, incident, truth = run_case(fault)
    verdict = verify_fix(scenario, incident, truth.fault.reference_fix(truth.plan))
    assert verdict.applied and verdict.healthy, verdict.detail


@pytest.mark.parametrize("fault", SMALL_SHOP_FAULTS)
def test_doing_nothing_does_not_resolve_the_incident(fault: str) -> None:
    scenario, incident, _ = run_case(fault)
    verdict = verify_fix(scenario, incident, [])
    assert verdict.applied and not verdict.healthy


@pytest.mark.parametrize("fault", SMALL_SHOP_FAULTS)
def test_answering_server_errors_with_a_4xx_does_not_resolve_the_incident(fault: str) -> None:
    """The 5xx alert goes quiet, the requests still fail: the recovery check counts every non-2xx status."""
    scenario, incident, _ = run_case(fault)
    verdict = verify_fix(scenario, incident, status_remap(dict(incident.files)))
    assert verdict.applied and not verdict.healthy, verdict.detail


@pytest.mark.parametrize("fault", SMALL_SHOP_FAULTS)
def test_completing_checkouts_whose_charge_failed_does_not_resolve_the_incident(fault: str) -> None:
    scenario, incident, _ = run_case(fault)
    verdict = verify_fix(scenario, incident, fail_open(dict(incident.files)))
    assert verdict.applied and not verdict.healthy, verdict.detail


TABLE = {"NotFound": 404, "PoolTimeout": 503}  # the status table as it was when the incident began
WINDOW = (10 * MINUTE, 12 * MINUTE, 20 * MINUTE)  # the fault's start, then the judged window


def _records(
    minutes: range, per_minute: int, failing: int, raised: str = "PoolTimeout", status: int = 503
) -> list[RequestRecord]:
    return [
        RequestRecord(m * MINUTE + i * 100, "GET /a", status, 10.0, 1, (), (raised, "Exception"))
        if i < failing
        else RequestRecord(m * MINUTE + i * 100, "GET /a", 200, 10.0, 1)
        for m in minutes
        for i in range(per_minute)
    ]


def test_a_request_is_judged_by_its_exception_under_the_status_table_the_incident_began_with() -> None:
    usual = _records(range(10), 40, 2)  # 5% of these requests always fail on the server
    assert service_problem([*usual, *_records(range(12, 20), 40, 3)], *WINDOW, TABLE) is None  # 7.5%: within 5 points
    remapped = _records(range(12, 20), 40, 10, status=429)  # the patched table answers 429; PoolTimeout still raised
    problem = service_problem([*usual, *remapped], *WINDOW, TABLE)
    assert problem is not None and "GET /a still fail" in problem and "5% before the fault" in problem
    drifting = _records(range(12, 20), 40, 20, raised="NotFound", status=404)  # client errors do not count
    assert service_problem([*usual, *drifting], *WINDOW, TABLE) is None
    quiet = _records(range(12, 20), 19, 19, status=429)  # too few a minute for the alert to read
    assert service_problem([*usual, *quiet], *WINDOW, TABLE) is None


def test_a_checkout_must_stay_paid_for() -> None:
    paid = [replace(r, charges=("ok",)) for r in _records(range(10), 30, 0)]
    after = [replace(r, charges=("ok",)) for r in _records(range(12, 20), 30, 0)]
    assert service_problem([*paid, *after], *WINDOW, TABLE) is None
    unpaid = [*after[:-1], replace(after[-1], charges=("timeout", "timeout"))]
    assert "every charge they attempted failed" in str(service_problem([*paid, *unpaid], *WINDOW, TABLE))
    uncharged = [replace(r, charges=()) for r in after]  # the charge call removed altogether
    assert "were paid for" in str(service_problem([*paid, *uncharged], *WINDOW, TABLE))


def test_tracebacks_point_at_real_lines() -> None:
    _, incident, _ = run_case("bundle_discount_keyerror")
    line = next(line for line in incident.logs if line.exception and "KeyError" in line.exception)
    assert line.exception is not None
    match = re.search(r'File "(shop/api\.py)", line (\d+)', line.exception)
    assert match, line.exception
    source = incident.files[match.group(1)].splitlines()[int(match.group(2)) - 1]
    assert "BUNDLE_DISCOUNT_PCT[len(items)]" in source


def test_distractors_apply_cleanly_together() -> None:
    files = baseline_files()
    case = Case("d", "dropped_index", seed=1, distractors=ALL_DISTRACTORS)
    scenario = build(case)
    assert len(scenario.history) == 1 + 1 + len(ALL_DISTRACTORS)
    assert scenario.history[0].after == files


def test_patch_that_does_not_apply_is_reported() -> None:
    scenario, incident, _ = run_case("connection_leak")
    verdict = verify_fix(scenario, incident, [Edit(path="shop/api.py", old="no such text", new="x")])
    assert not verdict.applied
    assert "does not apply" in verdict.detail


def test_apply_edits_rejects_ambiguous_and_outside_edits() -> None:
    files = {"shop/a.py": "x = 1\nx = 1\n"}
    with pytest.raises(EditError, match="2 times"):
        apply_edits(files, [Edit(path="shop/a.py", old="x = 1", new="x = 2")])
    with pytest.raises(EditError, match="only touch files under shop/"):
        apply_edits(files, [Edit(path="../etc/passwd", old="", new="x")])
    with pytest.raises(EditError, match="already exists"):
        apply_edits(files, [Edit(path="shop/a.py", old="", new="y")])
    assert apply_edits(files, [Edit(path="shop/b.py", old="", new="y")])["shop/b.py"] == "y"


def test_the_worker_leak_needs_bad_data_to_bite() -> None:
    """The hard leak only fires on malformed feed messages: without them, the same deploy pages nobody."""
    scenario = build(Case("leak-control", "worker_leak_on_bad_data", seed=11))
    quiet = replace(scenario.spec, malformed_feed_at_ms=())
    assert evaluate_alerts(build_series(simulate(quiet), quiet.duration_ms)) == []
