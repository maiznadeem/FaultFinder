"""The expert tier: hard for the right reasons, fairly graded, and leaving every older case as it was."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import pytest
from conftest import run_benchmark_case

from faultfinder.agent.tools import Diagnosis, DiagnosisV2, Toolset
from faultfinder.evals import dataset
from faultfinder.evals.graders import grade
from faultfinder.sandbox.background import NOISE, PAST
from faultfinder.sandbox.changes import Edit, apply_edits
from faultfinder.sandbox.fault_kit import undo
from faultfinder.sandbox.faults import CATALOGUE, EXPERT, HELDOUT, CauseKind
from faultfinder.sandbox.scenario import GroundTruth, Incident, Scenario, build, verify_fix
from faultfinder.sandbox.world import MINUTE, baseline_files
from faultfinder.verify import Verdict

HEALTHY = Verdict(applied=True, healthy=True, detail="ok", isolation="process")
UNHEALTHY = Verdict(applied=True, healthy=False, detail="still alerting", isolation="process")
SRC = Path(__file__).parents[1] / "src" / "faultfinder"
Case3 = tuple[Scenario, Incident, GroundTruth]


def _diagnosis(model: type[Diagnosis] = Diagnosis, /, **fields: object) -> Diagnosis:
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
    return model.model_validate(body | fields)


def test_the_tiers_have_their_size_and_stay_apart() -> None:
    expert, heldout = dataset.expert_cases(), dataset.heldout_cases()
    assert (len(EXPERT), len(expert), len(HELDOUT), len(heldout)) == (6, 24, 3, 12)
    older = {c.id for c in dataset.cases() + dataset.injection_cases() + dataset.hard_cases()}
    ids = [c.id for c in expert + heldout]
    assert len(set(ids)) == len(ids) and not set(ids) & older
    assert {c.fault for c in heldout}.isdisjoint(c.fault for c in expert)


def test_held_out_faults_are_described_only_in_their_own_module() -> None:
    """A prompt author told not to open faults_heldout.py must not meet these faults anywhere else in the code."""
    needles = [*HELDOUT, *(CATALOGUE[fault].title for fault in HELDOUT)]
    for path in SRC.rglob("*.py"):
        if path.name != "faults_heldout.py":
            text = path.read_text(encoding="utf-8")
            assert not [n for n in needles if n in text], path


def test_every_expert_case_builds_inside_a_busy_deploy_train() -> None:
    for case in dataset.expert_cases() + dataset.heldout_cases():
        scenario = build(case)
        in_window = [c for c in scenario.history if c.at_ms >= 0]
        before = [c for c in scenario.history if c.at_ms < 0]
        assert len(in_window) >= 10, case.id
        assert len(before) >= 4, case.id  # the initial import plus at least three ordinary commits


def test_every_background_commit_applies_with_every_other() -> None:
    files = baseline_files()
    for commit in (*PAST.values(), *NOISE.values()):
        files = apply_edits(files, commit.edits)
    assert files != baseline_files()


@pytest.mark.parametrize("fault", EXPERT + HELDOUT)
def test_variants_differ_in_more_than_the_seed(fault: str) -> None:
    """Variants move the culprit, change the magnitude, or swap the decoys, not just the random seed."""
    signatures = set()
    for variant in range(dataset.EXPERT_VARIANTS):
        plan = CATALOGUE[fault].plan_for(random.Random(0), 10 * MINUTE, variant)
        signatures.add(
            (
                round(plan.commit_offset_ms / (60 * MINUTE)),
                tuple(sorted((d.message, offset < -10 * MINUTE) for offset, d in plan.decoys)),  # which, and when
                tuple((e.path, e.old, e.new) for e in plan.commit.edits) if plan.commit else None,
                tuple((round(o.latency_factor, 1), o.affected_share) for o in plan.outages),
                plan.traffic,
                plan.partner.offset_ms // MINUTE if plan.partner else None,
                plan.past_jobs // 100,
            )
        )
    assert len(signatures) == dataset.EXPERT_VARIANTS


def test_culprit_messages_describe_the_change_not_its_effect() -> None:
    """Hard-tier messages leaked the answer ("skip the context manager in the hot path"); these must not."""
    telling = re.compile(r"leak|context manager|hot path|scan|unindexed|slow|bug|pool|without (an )?index", re.I)
    for case in dataset.expert_cases() + dataset.heldout_cases():
        plan = build(case).truth_partial[1]
        for commit in (plan.commit, plan.partner.commit if plan.partner else None):
            if commit is not None:
                assert not telling.search(commit.message), (case.id, commit.message)


def test_expert_cases_match_the_manifest() -> None:
    manifest = json.loads(Path("evals/dataset_manifest.json").read_text(encoding="utf-8"))
    for fault in EXPERT + HELDOUT:
        scenario, incident, truth = run_benchmark_case(f"{fault}-1")
        assert dataset.fingerprint(scenario.case, (incident, truth)) == manifest[scenario.case.id], fault


def test_growth_pages_long_after_its_deploy_with_many_deploys_between() -> None:
    _, incident, truth = run_benchmark_case("product_views_table_growth-1")
    landed = next(c.at_ms for c in incident.commits if c.id == truth.deploy_id)
    later = [c for c in incident.commits if landed < c.at_ms < incident.alert.fired_ms]
    assert incident.alert.fired_ms - landed > 8 * MINUTE
    assert len(later) >= 5


def test_the_deploy_train_hides_the_leak_until_it_stops() -> None:
    _, incident, truth = run_benchmark_case("leak_hidden_by_deploy_train-1")
    landed = next(c.at_ms for c in incident.commits if c.id == truth.deploy_id)
    assert all(c.at_ms < incident.alert.fired_ms for c in incident.commits if c.at_ms > 0)
    assert len([c for c in incident.commits if c.at_ms > landed]) >= 5


def test_the_old_checkout_change_shipped_before_the_window() -> None:
    _, incident, truth = run_benchmark_case("latent_charge_holds_connection-1")
    culprit = next(c for c in incident.commits if c.id == truth.deploy_id)
    assert culprit.at_ms < 0
    assert "(before the window)" in next(
        row for row in Toolset(incident).call("list_deploys", {}).splitlines() if row.startswith(culprit.id)
    )


def test_either_change_alone_is_harmless_for_the_two_change_fault() -> None:
    """Undo the pacing deploy and the notices alone are fine; stop the notices and the pacing alone is fine."""
    scenario, incident, truth = run_benchmark_case("email_pacing_meets_second_email-1")
    assert truth.plan.commit is not None and truth.partner_deploy_id is not None
    assert verify_fix(scenario, incident, undo(truth.plan.commit)).healthy
    notice = next(line for line in incident.files["shop/api.py"].splitlines(True) if "send_shipping_notice" in line)
    assert verify_fix(scenario, incident, [Edit(path="shop/api.py", old=notice, new="")]).healthy


def test_a_code_mitigation_can_hold_up_against_the_partial_outage() -> None:
    """Allowing a verified mitigation is only meaningful if one exists: a short timeout with more retries."""
    scenario, incident, _ = run_benchmark_case("provider_partial_slowdown-1")
    config = incident.files["shop/config.toml"]
    timeout = re.search(r"timeout_ms = \d+", config)
    assert timeout is not None
    hedge = [
        Edit(path="shop/config.toml", old=timeout.group(0), new="timeout_ms = 700"),
        Edit(path="shop/config.toml", old="max_retries = 1", new="max_retries = 3"),
    ]
    assert verify_fix(scenario, incident, hedge).healthy


def test_a_culprit_fairly_called_by_two_kinds_accepts_both() -> None:
    _, _, truth = run_benchmark_case("product_views_table_growth-1")
    for kind in ("schema_change", "code_change"):
        assert grade(_diagnosis(cause_kind=kind, culprit_deploy=truth.deploy_id), truth, None).root_cause
    assert not grade(_diagnosis(cause_kind="config_change", culprit_deploy=truth.deploy_id), truth, None).root_cause


def test_two_change_faults_report_partial_credit() -> None:
    _, incident, truth = run_benchmark_case("email_pacing_meets_second_email-1")
    assert truth.deploy_id is not None and truth.partner_deploy_id is not None
    one = grade(_diagnosis(culprit_deploy=truth.partner_deploy_id), truth, None)
    assert one.root_cause and (one.causes_found, one.causes_total) == (1, 2)
    both = _diagnosis(DiagnosisV2, culprit_deploy=truth.deploy_id, contributing_deploys=[truth.partner_deploy_id])
    assert grade(both, truth, None).causes_found == 2
    other = next(c.id for c in incident.commits if c.id not in truth.culprit_deploys)
    none = grade(_diagnosis(culprit_deploy=other), truth, None)
    assert not none.root_cause and none.causes_found == 0
    citing_partner = [{"kind": "log", "ref": str(min(truth.evidence_log_ids)), "why": "w"},
                      {"kind": "deploy", "ref": truth.partner_deploy_id, "why": "w"}]  # fmt: skip
    assert grade(_diagnosis(culprit_deploy=truth.deploy_id, evidence=citing_partner), truth, None).grounded


def test_a_mitigation_for_an_outside_cause_counts_only_if_it_verifies() -> None:
    _, _, truth = run_benchmark_case("provider_partial_slowdown-1")
    external: dict[str, object] = {"cause_kind": "external_dependency", "culprit_deploy": None}
    fix = [{"path": "shop/config.toml", "old": "max_retries = 1", "new": "max_retries = 3"}]
    assert grade(_diagnosis(**external), truth, None).fix_ok
    assert grade(_diagnosis(**external, fix=fix), truth, HEALTHY).fix_ok
    assert not grade(_diagnosis(**external, fix=fix), truth, UNHEALTHY).fix_ok
    assert not grade(_diagnosis(**external, fix=fix), truth, None).fix_ok
    _, core = build(dataset.by_id()["payment_provider_outage-0"]).run()
    assert not grade(_diagnosis(**external, fix=fix), core, HEALTHY).fix_ok  # older outside causes: still no code


def test_the_v1_submit_tool_is_unchanged_and_v2_adds_two_fields() -> None:
    _, incident, _ = run_benchmark_case("product_views_table_growth-1")
    v1 = {s.name: s for s in Toolset(incident).specs()}["submit_diagnosis"]
    v2 = {s.name: s for s in Toolset(incident, diagnosis_schema="v2").specs()}["submit_diagnosis"]
    schema = Diagnosis.model_json_schema()
    schema.pop("title"), schema.pop("description")
    assert v1.input_schema == schema
    assert set(v2.input_schema["properties"]) - set(v1.input_schema["properties"]) == {
        "contributing_deploys",
        "trigger",
    }
    assert v1.description == v2.description


def test_only_commits_after_the_import_show_a_time_before_the_window(bundle_case: Case3) -> None:
    rows = Toolset(bundle_case[1]).call("list_deploys", {}).splitlines()
    assert "  2026-11-12 (before the window)  tom: Initial import of the shop service" in rows[0]
    assert all("before the window" not in row for row in rows[1:])


def test_the_expert_shop_keeps_a_slow_query_log_and_the_older_tiers_do_not(bundle_case: Case3) -> None:
    _, incident, _ = run_benchmark_case("product_views_table_growth-1")
    assert any(line.event == "db.slow_query" for line in incident.logs)
    assert not any(line.event == "db.slow_query" for line in bundle_case[1].logs)


def test_fault_kinds_match_their_ground_truth() -> None:
    for fault in EXPERT + HELDOUT:
        spec = CATALOGUE[fault]
        assert (spec.kind is CauseKind.EXTERNAL_DEPENDENCY) == (not spec.culprit_files), fault
        assert len(spec.mechanism) > 200, fault
