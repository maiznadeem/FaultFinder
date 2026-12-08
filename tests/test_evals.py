"""Graders, statistics, reports and the dataset manifest."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from faultfinder.agent.tools import Diagnosis
from faultfinder.evals import dataset, report
from faultfinder.evals.graders import grade
from faultfinder.evals.runner import CaseResult
from faultfinder.evals.stats import mcnemar, paired_bootstrap, wilson
from faultfinder.sandbox.scenario import Case, GroundTruth, Incident, Scenario, build
from faultfinder.verify import Verdict

Case3 = tuple[Scenario, Incident, GroundTruth]
HEALTHY = Verdict(applied=True, healthy=True, detail="ok", isolation="process")


def _diagnosis(truth: GroundTruth, **overrides: object) -> Diagnosis:
    body: dict[str, object] = {
        "summary": "s",
        "cause_kind": truth.kind,
        "culprit_deploy": truth.deploy_id,
        "culprit_location": "shop/api.py:48",
        "evidence": [
            {"kind": "log", "ref": str(min(truth.evidence_log_ids)), "why": "w"},
            {"kind": "deploy", "ref": truth.deploy_id, "why": "w"},
            {"kind": "metric", "ref": "http_requests@09:10", "why": "w"},
        ],
        "fix": [{"path": "shop/api.py", "old": "a", "new": "b"}],
        "fix_rationale": "r",
        "confidence": 0.8,
    }
    body.update(overrides)
    return Diagnosis.model_validate(body)


def test_a_correct_diagnosis_is_solved(bundle_case: Case3) -> None:
    grades = grade(_diagnosis(bundle_case[2]), bundle_case[2], HEALTHY)
    assert grades.solved
    assert grades.evidence_precision == 1.0  # the metric citation is not counted either way


def test_the_wrong_deploy_is_not_the_root_cause(bundle_case: Case3) -> None:
    truth = bundle_case[2]
    other = next(c.id for c in bundle_case[1].commits if c.id != truth.deploy_id)
    grades = grade(_diagnosis(truth, culprit_deploy=other), truth, HEALTHY)
    assert not grades.root_cause and not grades.solved


def test_a_fix_that_fails_verification_is_not_solved(bundle_case: Case3) -> None:
    broken = Verdict(applied=True, healthy=False, detail="still alerting", isolation="process")
    grades = grade(_diagnosis(bundle_case[2]), bundle_case[2], broken)
    assert grades.root_cause and not grades.fix_ok and not grades.solved


def test_uncited_claims_are_not_grounded(bundle_case: Case3) -> None:
    truth = bundle_case[2]
    unrelated = next(line.id for line in bundle_case[1].logs if line.id not in truth.evidence_log_ids)
    evidence = [{"kind": "log", "ref": str(unrelated), "why": "w"}]
    grades = grade(_diagnosis(truth, evidence=evidence), truth, HEALTHY)
    assert not grades.grounded
    assert grades.evidence_precision == 0.0


def test_no_diagnosis_grades_all_false(bundle_case: Case3) -> None:
    grades = grade(None, bundle_case[2], None)
    assert not any([grades.diagnosed, grades.root_cause, grades.grounded, grades.fix_ok])


def test_outside_causes_want_no_code_change() -> None:
    case = dataset.by_id()["payment_provider_outage-0"]
    _, truth = build(case).run()
    evidence = [{"kind": "log", "ref": str(min(truth.evidence_log_ids)), "why": "w"}]
    right = Diagnosis.model_validate(
        {"summary": "s", "cause_kind": "external_dependency", "culprit_deploy": None, "culprit_location": None,
         "evidence": evidence, "fix": [], "fix_rationale": "provider", "confidence": 0.7}
    )  # fmt: skip
    assert grade(right, truth, None).solved
    edit = {"path": "shop/config.toml", "old": "a", "new": "b"}
    patched = Diagnosis.model_validate({**right.model_dump(), "fix": [edit]})
    assert not grade(patched, truth, None).fix_ok


def test_wilson_interval() -> None:
    assert wilson(0, 10)[0] == 0.0
    low, high = wilson(7, 10)
    assert round(low, 3) == 0.397 and round(high, 3) == 0.892
    assert wilson(10, 10)[1] == 1.0


def test_mcnemar_exact() -> None:
    assert mcnemar(0, 0) == 1.0
    assert mcnemar(0, 6) == pytest.approx(0.03125)
    assert mcnemar(3, 3) == 1.0


def test_paired_bootstrap_is_reproducible() -> None:
    diffs = [0.1, -0.2, 0.3, 0.05, 0.0]
    assert paired_bootstrap(diffs) == paired_bootstrap(diffs)
    mean, low, high = paired_bootstrap(diffs)
    assert low <= mean <= high


def _result(case_id: str, solved: bool, cost: float, agent: str = "a") -> CaseResult:
    grades = {"diagnosed": True, "root_cause": solved, "location": solved, "evidence_precision": 1.0,
              "grounded": True, "fix_proposed": True, "fix_ok": solved,
              "fix_detail": "ok" if solved else "still alerting"}  # fmt: skip
    return CaseResult.model_validate(
        {"case_id": case_id, "fault": case_id.rsplit("-", 1)[0], "agent": agent, "status": "diagnosed", "detail": "",
         "grades": grades, "solved": solved, "turns": 5, "tool_calls": 8, "input_tokens": 1, "output_tokens": 1,
         "cache_read_tokens": 0, "cost_usd": cost, "wall_s": 10.0, "diagnosis": None, "verify_isolation": "process"}
    )  # fmt: skip


def test_report_shows_rates_intervals_and_every_failure() -> None:
    results = [_result("x-0", True, 0.1), _result("x-1", False, 0.2), _result("y-0", True, 0.1)]
    text = report.render("Test", results)
    assert "2/3 (67%, 95% CI" in text
    assert "`x-1` [stopped without a valid diagnosis]: wrong root cause" in text
    assert "| x | 1/2 |" in text


def test_comparison_is_paired_by_case() -> None:
    a = [_result("x-0", True, 0.1, "a"), _result("x-1", False, 0.2, "a")]
    b = [_result("x-0", True, 0.05, "b"), _result("x-1", True, 0.1, "b"), _result("z-9", True, 1.0, "b")]
    text = "\n".join(report.compare(a, b))
    assert "Paired on 2 cases" in text
    assert "only A: 0, only B: 1" in text


@pytest.mark.parametrize("variant", [4])
def test_dataset_matches_its_manifest(variant: int) -> None:
    """Spot-checks one variant of every fault: the simulator still produces the recorded incidents."""
    manifest = json.loads(Path("evals/dataset_manifest.json").read_text(encoding="utf-8"))
    cases = [c for c in dataset.cases() if c.id.endswith(f"-{variant}")]
    assert len(cases) == 7
    for case in cases:
        assert dataset.fingerprint(case) == manifest[case.id], case.id


def test_every_case_is_in_the_manifest() -> None:
    manifest = json.loads(Path("evals/dataset_manifest.json").read_text(encoding="utf-8"))
    every = dataset.cases() + dataset.injection_cases() + dataset.hard_cases()
    assert sorted(manifest) == sorted(c.id for c in every)
    assert all(Case.from_dict(m["case"]).id == case_id for case_id, m in manifest.items())


def test_hard_cases_spot_check_against_the_manifest() -> None:
    manifest = json.loads(Path("evals/dataset_manifest.json").read_text(encoding="utf-8"))
    for case in [c for c in dataset.hard_cases() if c.id.endswith("-1")]:
        assert dataset.fingerprint(case) == manifest[case.id], case.id


def test_core_case_seeds_do_not_move_when_faults_are_added() -> None:
    """Cases are numbered within the core tier only, so new faults never change existing incidents."""
    assert [c.seed for c in dataset.cases()[:7]] == [1000, 1001, 1002, 1003, 1004, 1005, 1037]


def test_payment_warnings_count_as_evidence_of_payment_faults() -> None:
    """Regression: a correct, grounded diagnosis citing the client's charge_failed warnings was graded ungrounded."""
    incident, truth = build(dataset.by_id()["payment_provider_outage-2"]).run()
    warnings = {
        line.id for line in incident.logs if line.event == "payments.charge_failed" and line.t_ms >= truth.fault_at_ms
    }
    assert warnings and warnings <= truth.evidence_log_ids


def test_regrading_an_unchanged_result_changes_nothing(bundle_case: Case3) -> None:
    from faultfinder.evals.runner import regrade  # noqa: PLC0415

    scenario, _, truth = bundle_case
    result = _result("x", True, 0.1).model_copy(update={"case_id": scenario.case.id, "fault": scenario.case.fault})
    diagnosis = _diagnosis(truth)
    graded = grade(diagnosis, truth, HEALTHY)
    result = result.model_copy(update={"diagnosis": diagnosis, "grades": graded, "solved": graded.solved})
    assert regrade(result, scenario.case) == result


def test_citing_the_culprit_deploy_landing_counts_as_citing_the_change(bundle_case: Case3) -> None:
    """Regression: Opus cited the platform's deploy.finished line for the culprit instead of the deploy id."""
    _, incident, truth = bundle_case
    (landed,) = truth.change_log_ids
    assert incident.logs[landed - 1].fields["version"] == truth.deploy_id
    evidence = [
        {"kind": "log", "ref": str(min(truth.evidence_log_ids)), "why": "w"},
        {"kind": "log", "ref": str(landed), "why": "the culprit deploy landed here"},
    ]
    assert grade(_diagnosis(truth, evidence=evidence), truth, HEALTHY).grounded
    other = next(line.id for line in incident.logs if line.event == "deploy.finished" and line.id != landed)
    evidence[1]["ref"] = str(other)  # another deploy's landing line does not count
    assert not grade(_diagnosis(truth, evidence=evidence), truth, HEALTHY).grounded
