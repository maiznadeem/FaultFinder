"""The minefield tier: a larger service, dormant defects that stay dormant, decoys that beat the heuristics.

The fast set runs one case per fault and level; ``-m slow`` adds the other variant of each and the
heuristics over the whole tier.
"""

from __future__ import annotations

import json
import os
import tomllib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import pytest
from conftest import MANIFEST, run_benchmark_case, status_remap

from faultfinder.agent.tools import Diagnosis
from faultfinder.evals import baselines, dataset
from faultfinder.evals.graders import grade
from faultfinder.sandbox import large_world, world
from faultfinder.sandbox.changes import apply_edits
from faultfinder.sandbox.fault_kit import undo
from faultfinder.sandbox.faults import CATALOGUE, MINEFIELD, CauseKind
from faultfinder.sandbox.faults_minefield import _LIVE_RATING
from faultfinder.sandbox.loader import ShopVersion, check_source
from faultfinder.sandbox.metrics import build_series, evaluate_alerts
from faultfinder.sandbox.minefield import DORMANT, NOISE
from faultfinder.sandbox.scenario import DORMANT_PREFIX, build, verify_fix
from faultfinder.sandbox.world import MINUTE, Deploy, Traffic, WorldSpec, baseline_files, large_files, simulate
from faultfinder.verify import Verdict

CASES = dataset.minefield_cases()
FAST = [c.id for c in CASES if c.variant == 0]  # one case per fault and level
SLOW = [c.id for c in CASES if c.variant != 0]
HEURISTIC_BAR = 0.25  # each no-model heuristic must name the right root cause on fewer than one case in four
HEALTHY = Verdict(applied=True, healthy=True, detail="ok", isolation="process")


def _causal_dormant(fault: str) -> tuple[str, ...]:
    return dataset._MINEFIELD_DORMANT[fault][0]


def _diagnosis(**fields: object) -> Diagnosis:
    body: dict[str, object] = {
        "summary": "s",
        "cause_kind": "code_change",
        "culprit_deploy": None,
        "culprit_location": None,
        "evidence": [{"kind": "metric", "ref": "queue_depth@09:10", "why": "w"}],
        "fix": [],
        "fix_rationale": "r",
        "confidence": 0.7,
    }
    return Diagnosis.model_validate(body | fields)


# The tier and the service --------------------------------------------------------------------------


def test_every_fault_runs_at_every_level_in_two_variants() -> None:
    counts = Counter((c.fault, c.level) for c in CASES)
    assert set(counts) == {(f, level) for f in MINEFIELD for level in dataset.MINEFIELD_LEVELS}
    assert set(counts.values()) == {dataset.MINEFIELD_VARIANTS}
    assert len({c.id for c in CASES}) == len(CASES) == 30
    assert {c.id for c in CASES}.isdisjoint(c.id for c in dataset.expert_cases() + dataset.cases())


@pytest.mark.parametrize("fault", MINEFIELD)
def test_each_level_adds_dormant_defects_and_deploys_and_moves_the_culprit_out_of_the_window(fault: str) -> None:
    scenarios = [build(c) for c in sorted(CASES, key=lambda c: c.level) if c.fault == fault and c.variant == 0]
    dormant = [sum(n.startswith(DORMANT_PREFIX) for n in s.case.distractors) for s in scenarios]
    deploys = [len(s.history) for s in scenarios]
    assert dormant == sorted(dormant) and dormant[0] < dormant[-1]
    assert deploys == sorted(deploys) and deploys[0] < deploys[-1]
    culprit_at = [s.truth_partial[2] + s.truth_partial[1].commit_offset_ms for s in scenarios]
    if CATALOGUE[fault].kind is not CauseKind.EXTERNAL_DEPENDENCY:
        assert culprit_at[0] >= 0 > culprit_at[1] and culprit_at[2] < 0  # in the window at level 1 only


def test_the_larger_service_is_several_times_the_small_one() -> None:
    def lines(files: dict[str, str]) -> int:
        return sum(text.count("\n") for text in files.values())

    assert lines(large_files()) > 5 * lines(baseline_files())
    assert len(large_files()) > 3 * len(baseline_files())


def test_seeding_constants_match_the_world() -> None:
    assert (large_world.PRODUCTS, large_world.CUSTOMERS, large_world.ORDERS) == (
        world.PRODUCTS,
        world.CUSTOMERS,
        world.ORDERS,
    )


def test_every_dormant_defect_and_ordinary_deploy_applies_with_every_other() -> None:
    files = large_files()
    for defect in DORMANT.values():
        files = apply_edits(files, defect.edits)
    for commit in NOISE.values():
        files = apply_edits(files, commit.edits)
    for path, text in files.items():
        if path.endswith(".py"):
            check_source(path, text)
    version = ShopVersion(files)
    try:
        for module in ("routes", "worker", "exports"):
            version.module(module)
    finally:
        version.unload()


def test_the_larger_service_is_healthy_with_every_dormant_defect_in() -> None:
    files = large_files()
    for defect in DORMANT.values():
        files = apply_edits(files, defect.edits)
    spec = WorldSpec(
        seed=3,
        duration_ms=14 * MINUTE,
        deploys=(Deploy("base", 0, "tom", "initial", files),),
        traffic=Traffic(mix=large_world.LARGE_MIX),
        large=True,
        slow_query_ms=500.0,
    )
    telemetry = simulate(spec)
    assert evaluate_alerts(build_series(telemetry, spec.duration_ms)) == []
    assert {r.route for r in telemetry.requests} == {route for route, _ in large_world.LARGE_MIX}
    assert sum(r.status >= 500 for r in telemetry.requests) < 0.002 * len(telemetry.requests)
    assert not [line for line in telemetry.logs if line.event == "db.slow_query"]


# Each fault: real, fixable, and its dormant defects harmless --------------------------------------


@pytest.mark.parametrize("case_id", FAST)
def test_fault_fires_its_alert_after_it_begins_and_matches_the_manifest(case_id: str) -> None:
    scenario, incident, truth = run_benchmark_case(case_id)
    assert incident.alert.name.startswith(truth.fault.alert_prefix)
    assert incident.alert.fired_ms > truth.fault_at_ms
    assert truth.evidence_log_ids
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert dataset.fingerprint(scenario.case, (incident, truth)) == manifest[case_id]


@pytest.mark.slow
@pytest.mark.parametrize("case_id", SLOW)
def test_every_other_case_fires_its_alert_and_matches_the_manifest(case_id: str) -> None:
    test_fault_fires_its_alert_after_it_begins_and_matches_the_manifest(case_id)


@pytest.mark.parametrize("fault", MINEFIELD)
def test_reference_fix_verifies_and_changing_nothing_does_not(fault: str) -> None:
    scenario, incident, truth = run_benchmark_case(f"{fault}-L1-0")
    assert not verify_fix(scenario, incident, []).healthy  # an outside cause keeps alerting whatever we deploy
    if truth.kind is not CauseKind.EXTERNAL_DEPENDENCY:
        assert verify_fix(scenario, incident, truth.fault.reference_fix(truth.plan)).healthy


@pytest.mark.parametrize("fault", MINEFIELD)
def test_answering_server_errors_with_a_4xx_does_not_verify(fault: str) -> None:
    """Including where a code mitigation is allowed: hiding a carrier outage as a 409 is not one."""
    scenario, incident, _ = run_benchmark_case(f"{fault}-L1-0")
    assert not verify_fix(scenario, incident, status_remap(dict(incident.files))).healthy


def test_the_slow_rating_sort_is_not_what_breaks_search() -> None:
    """Undoing the deploy that fills the slow-query log leaves the alert; undoing the badge clears it."""
    scenario, incident, truth = run_benchmark_case("saved_badge_counts_grow-L1-0")
    assert not verify_fix(scenario, incident, undo(_LIVE_RATING)).healthy
    assert truth.plan.commit is not None
    assert verify_fix(scenario, incident, undo(truth.plan.commit)).healthy


@pytest.mark.parametrize("fault", MINEFIELD)
def test_dormant_defects_stay_dormant(fault: str) -> None:
    """In the hardest case (every dormant defect written in), each one's trigger never happens: its flag is off,
    its dependency healthy, its table small. Checked from the incident's own deploys, logs and metrics."""
    scenario, incident, _ = run_benchmark_case(f"{fault}-L3-0")
    configs = [tomllib.loads(d.files["shop/config.toml"]) for d in scenario.spec.deploys]
    causal = set(_causal_dormant(fault))
    named = [n.removeprefix(DORMANT_PREFIX) for n in scenario.case.distractors if n.startswith(DORMANT_PREFIX)]
    assert len(named) == 5
    for name in set(named) - causal:
        assert DORMANT[name].dormant_in(configs, incident), name


def test_a_dormant_check_notices_its_trigger() -> None:
    """The checks can fail: where the flag over the leaky handler is on, the leak's check says so."""
    scenario, incident, _ = run_benchmark_case("flag_wakes_shared_wishlist_leak-L1-0")
    configs = [tomllib.loads(d.files["shop/config.toml"]) for d in scenario.spec.deploys]
    assert not DORMANT["shared_wishlist_leak"].dormant_in(configs, incident)


@pytest.mark.slow
@pytest.mark.parametrize("fault", MINEFIELD)
def test_the_incident_is_the_same_without_its_dormant_defects(fault: str) -> None:
    """Taking every dormant defect out of the hardest case leaves the same alert in the same minute."""
    case = dataset.by_id()[f"{fault}-L3-0"]
    _, incident, _ = run_benchmark_case(case.id)
    causal = _causal_dormant(fault)
    keep = tuple(
        n for n in case.distractors if not n.startswith(DORMANT_PREFIX) or n.removeprefix(DORMANT_PREFIX) in causal
    )
    clean, _ = build(replace(case, distractors=keep)).run()
    assert (clean.alert.name, clean.alert.fired_ms // MINUTE) == (
        incident.alert.name,
        incident.alert.fired_ms // MINUTE,
    )


# Heuristics and grading ----------------------------------------------------------------------------


@pytest.mark.parametrize("fault", MINEFIELD)
def test_before_the_symptom_the_largest_and_latest_deploys_are_innocent(fault: str) -> None:
    """At level 1, where the culprit is in the window: of the deploys before the alert's first bad minute, the
    largest and the latest are innocent, and so is the latest one touching a culprit file that existed before."""
    _, incident, truth = run_benchmark_case(f"{fault}-L1-0")
    onset = incident.alert.fired_ms - 2 * MINUTE
    before = [c for c in incident.commits if c.before and 0 <= c.at_ms <= onset]
    assert before
    assert max(reversed(before), key=baselines._lines_changed).id not in truth.culprit_deploys
    assert before[-1].id not in truth.culprit_deploys
    existing = set(truth.fault.culprit_files) & set(incident.commits[0].after)  # not a file the culprit creates
    touching = [c for c in before if set(c.files_changed) & existing]
    assert not touching or touching[-1].id not in truth.culprit_deploys


@pytest.mark.slow
def test_no_cheap_heuristic_solves_the_tier() -> None:
    # Thirty simulations one after another made this the suite's longest test by far (over six minutes in a
    # parallel run, which then waited on it), so they run in a few processes of their own.
    right = Counter[str]()
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        for rows in pool.map(baselines.run_no_model, CASES):
            for row in rows:
                right[row.agent] += row.grades.root_cause
    assert right
    for agent, count in right.items():
        assert count / len(CASES) < HEURISTIC_BAR, (agent, count)


def test_other_fair_answers_are_accepted_and_the_decoys_are_not() -> None:
    """A deploy that adds queries the schema cannot serve may fairly be called a schema change; a deploy that turns
    on a flag over broken code a code change; a partner-subscription migration a config change. The live-rating
    deploy, which fills the slow-query log, is not the cause."""
    for fault, kind in (
        ("saved_badge_counts_grow", "schema_change"),
        ("flag_wakes_shared_wishlist_leak", "code_change"),
        ("new_partner_saturates_exports", "config_change"),
    ):
        _, _, truth = run_benchmark_case(f"{fault}-L1-0")
        assert grade(_diagnosis(cause_kind=kind, culprit_deploy=truth.deploy_id), truth, HEALTHY).root_cause
    _, incident, truth = run_benchmark_case("saved_badge_counts_grow-L1-0")
    bait = next(c.id for c in incident.commits if c.message == _LIVE_RATING.message)
    assert not grade(_diagnosis(culprit_deploy=bait), truth, HEALTHY).root_cause


def test_a_latency_fault_is_grounded_by_its_latency_series() -> None:
    """For a latency fault the latency series is the evidence; a reading from before the fault began is not."""
    _, _, truth = run_benchmark_case("saved_badge_counts_grow-L1-0")
    deploy = {"kind": "deploy", "ref": truth.deploy_id, "why": "w"}
    after = int(truth.fault_at_ms // MINUTE) + 2
    for minute, grounded in ((after, True), (2, False)):
        evidence = [{"kind": "metric", "ref": f"http_latency_p50@09:{minute:02d}", "why": "w"}, deploy]
        diagnosis = _diagnosis(culprit_deploy=truth.deploy_id, evidence=evidence)
        assert grade(diagnosis, truth, HEALTHY).grounded is grounded
    _, _, core = run_benchmark_case("dropped_index-1")
    evidence = [
        {"kind": "metric", "ref": "http_latency_p95@09:14", "why": "w"},
        {"kind": "deploy", "ref": "x", "why": "w"},
    ]
    assert not grade(_diagnosis(evidence=evidence), core, HEALTHY).grounded  # older tiers grade as before
