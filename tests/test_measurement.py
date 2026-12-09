"""Cluster-aware statistics, repeat-run metrics, the failure taxonomy and the grader funnel."""

from __future__ import annotations

import json
import math
import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from faultfinder.evals import dataset, repeats, report, taxonomy
from faultfinder.evals.runner import CaseResult
from faultfinder.evals.stats import (
    EXACT_UP_TO,
    clopper_pearson,
    cluster_bootstrap,
    paired_bootstrap,
    sign_flip_p,
    wilson,
    wilson_rate,
)
from faultfinder.evals.taxonomy import FailureClass, classify
from faultfinder.sandbox.scenario import build

ROUNDS = 2_000

clusters_strategy = st.lists(st.lists(st.sampled_from([0.0, 1.0]), min_size=1, max_size=8), min_size=1, max_size=12)


def _row(case_id: str, solved: bool = True, sample: int = 0, **changes: object) -> CaseResult:
    """A run with the right cause, grounded; unless ``solved``, its fix did not resolve the incident."""
    grades: dict[str, object] = {
        "diagnosed": True,
        "root_cause": True,
        "location": True,
        "evidence_precision": 1.0,
        "grounded": True,
        "fix_proposed": True,
        "fix_ok": solved,
        "fix_detail": "ok" if solved else "still alerting after the fix: HighErrorRate",
    }
    grades.update(changes.pop("grades", {}))  # type: ignore[call-overload]
    body: dict[str, object] = {
        "case_id": case_id,
        "fault": case_id.rsplit("-", 1)[0],
        "agent": "m/default/v1",
        "status": "diagnosed",
        "detail": "",
        "grades": grades,
        "solved": solved,
        "turns": 3,
        "tool_calls": 9,
        "input_tokens": 1000,
        "output_tokens": 100,
        "cache_read_tokens": 400,
        "cost_usd": 0.5,
        "wall_s": 1.0,
        "diagnosis": None,
        "verify_isolation": None,
        "sample": sample,
    }
    body.update(changes)
    return CaseResult.model_validate(body)


# Cluster bootstrap ---------------------------------------------------------------------------


@settings(max_examples=60, deadline=None)
@given(clusters_strategy, st.integers(0, 10_000))
def test_a_cluster_bootstrap_interval_contains_its_point_estimate(clusters: list[list[float]], seed: int) -> None:
    point, low, high = cluster_bootstrap(clusters, rounds=ROUNDS, seed=seed)
    assert low <= point <= high


@settings(max_examples=40, deadline=None)
@given(st.lists(st.floats(-1, 1, allow_nan=False), min_size=1, max_size=30), st.integers(0, 10_000))
def test_one_case_per_cluster_is_the_ordinary_bootstrap(values: list[float], seed: int) -> None:
    assert cluster_bootstrap([[v] for v in values], rounds=ROUNDS, seed=seed) == paired_bootstrap(
        values, rounds=ROUNDS, seed=seed
    )


def test_cluster_bootstrap_is_seeded() -> None:
    clusters = [[1.0, 0.0], [1.0], [0.0, 0.0, 1.0]]
    assert cluster_bootstrap(clusters) == cluster_bootstrap(clusters)


def test_clustered_outcomes_widen_the_interval_past_the_case_bootstrap() -> None:
    """Four faults, six variants each, every variant sharing its fault's outcome: 18/24 solved.

    Treating the 24 cases as independent claims far more precision than four faults can give.
    """
    clusters = [[1.0] * 6, [1.0] * 6, [1.0] * 6, [0.0] * 6]
    _, c_low, c_high = cluster_bootstrap(clusters)
    _, i_low, i_high = paired_bootstrap([v for c in clusters for v in c])
    assert (c_low, c_high) == (0.25, 1.0)  # with 4 faults the interval spans most of the range
    assert c_high - c_low > 2 * (i_high - i_low)
    w_low, _ = wilson(18, 24)
    f_low, _ = wilson_rate(18 / 24, 4)
    assert f_low < c_low + 0.1 and w_low > 0.5 > f_low


def test_unanimous_outcomes_collapse_the_bootstrap_but_not_wilson() -> None:
    assert cluster_bootstrap([[1.0] * 6] * 7)[1:] == (1.0, 1.0)
    assert wilson_rate(1.0, 7)[0] < 0.7  # the worst-case Wilson still says seven faults are not many


def test_wilson_rate_agrees_with_wilson_on_whole_counts() -> None:
    assert wilson_rate(7 / 10, 10) == pytest.approx(wilson(7, 10))


def test_an_empty_cluster_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one"):
        cluster_bootstrap([[1.0], []])
    with pytest.raises(ValueError, match="at least one"):
        sign_flip_p([[1.0], []])


def test_the_sign_flip_test_cannot_go_below_two_patterns_in_two_to_the_k() -> None:
    assert sign_flip_p([[1.0]] * 5) == 2 / 2**5 == 0.0625
    assert sign_flip_p([[0.2], [0.9], [0.5], [0.1]]) == 2 / 2**4  # however the sizes differ, all one way is the floor
    assert sign_flip_p([[1.0]]) == 1.0  # one fault can show nothing
    assert sign_flip_p([]) == sign_flip_p([[0.0], [0.0]]) == 1.0


def test_the_sign_flip_test_counts_every_pattern_at_least_as_extreme() -> None:
    # Sums of +-1 over 5 faults; |sum| >= 3 needs 0, 1, 4 or 5 minus signs: 1 + 5 + 5 + 1 of 32 patterns.
    assert sign_flip_p([[1.0], [1.0], [1.0], [1.0], [-1.0]]) == 12 / 32
    # 3, 1, -1 total 3; of the eight totals +-5, +-3, +-3, +-1, six are at least 3 from zero.
    assert sign_flip_p([[3.0], [1.0], [-1.0]]) == 6 / 8


def test_the_sign_flip_test_weighs_each_fault_once_by_its_mean() -> None:
    # Five cases up and one down: by cases a clear lean, by faults one up and one down, which is no evidence.
    assert sign_flip_p([[1.0] * 5, [-1.0]]) == 1.0
    assert sign_flip_p([[1.0, 0.0], [0.5]]) == 0.5  # means 0.5 and 0.5: all one way, the floor for 2 faults


def test_above_the_exact_limit_the_sign_flip_test_samples_patterns_close_to_the_exact_answer() -> None:
    means = [1.0] * 12 + [-1.0] * (EXACT_UP_TO + 1 - 12)
    exact = sum(math.comb(len(means), j) for j in range(len(means) + 1) if abs(len(means) - 2 * j) >= 7) / 2 ** len(
        means
    )
    sampled = sign_flip_p([[m] for m in means], rounds=20_000)
    assert sampled == sign_flip_p([[m] for m in means], rounds=20_000)  # seeded
    assert sampled == pytest.approx(exact, abs=0.01)
    assert sign_flip_p([[1.0]] * 40) == 1 / 10_001  # never zero: the observed pattern counts


def test_clopper_pearson_is_exact_at_its_limits() -> None:
    assert clopper_pearson(0, 27) == pytest.approx((0.0, 1 - 0.025 ** (1 / 27)))  # about 13%, never 0%-0%
    assert clopper_pearson(27, 27) == pytest.approx((0.025 ** (1 / 27), 1.0))
    low, high = clopper_pearson(5, 10)
    assert (low, high) == pytest.approx((0.1871, 0.8129), abs=1e-4)

    def tail_at_least(k: int, n: int, p: float) -> float:
        return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))

    low, high = clopper_pearson(3, 20)
    assert tail_at_least(3, 20, low) == pytest.approx(0.025) and 1 - tail_at_least(4, 20, high) == pytest.approx(0.025)
    assert clopper_pearson(3, 20)[0] < wilson(3, 20)[0]  # exact is conservative


# Repeat runs -------------------------------------------------------------------------------------


@given(st.integers(1, 12).flatmap(lambda n: st.tuples(st.just(n), st.integers(0, n), st.integers(1, n))))
def test_pass_hat_k_never_exceeds_the_rate_and_pass_at_k_never_falls_below_it(nck: tuple[int, int, int]) -> None:
    n, c, k = nck
    assert repeats.pass_hat_k(n, c, k) <= c / n + 1e-12 <= repeats.pass_at_k(n, c, k) + 2e-12


def test_pass_k_at_k_equal_to_n_is_all_or_any() -> None:
    assert repeats.pass_hat_k(5, 5, 5) == 1.0 and repeats.pass_hat_k(5, 4, 5) == 0.0
    assert repeats.pass_at_k(5, 1, 5) == 1.0 and repeats.pass_at_k(5, 0, 5) == 0.0
    assert repeats.pass_hat_k(4, 2, 2) == pytest.approx(1 / 6)


outcome_table = st.lists(st.lists(st.booleans(), min_size=3, max_size=3), min_size=2, max_size=8)


@settings(max_examples=40, deadline=None)
@given(outcome_table, st.randoms(use_true_random=False))
def test_relabelling_samples_changes_no_repeat_metric(table: list[list[bool]], rnd: random.Random) -> None:
    rows = [_row(f"f{i % 3}-{i}", ok, s) for i, outcomes in enumerate(table) for s, ok in enumerate(outcomes)]
    relabelled = []
    for i, outcomes in enumerate(table):
        labels = rnd.sample(range(10, 20), len(outcomes))
        relabelled += [_row(f"f{i % 3}-{i}", ok, label) for label, ok in zip(labels, outcomes, strict=True)]
    rnd.shuffle(relabelled)
    a, b = repeats.summarize(rows), repeats.summarize(relabelled)
    assert (a.mean_rate, a.pass_hat, a.pass_at, a.flip_rate, a.flipping) == (
        b.mean_rate,
        b.pass_hat,
        b.pass_at,
        b.flip_rate,
        b.flipping,
    )


def test_repeat_summary_counts_flips_and_all_or_nothing_cases() -> None:
    rows = [
        *(_row("a-0", True, s) for s in range(3)),
        *(_row("a-1", ok, s) for s, ok in enumerate([True, False, True])),
        *(_row("b-0", False, s) for s in range(3)),
    ]
    s = repeats.summarize(rows)
    assert (s.cases, s.faults, s.runs, s.k) == (3, 2, 9, 3)
    assert s.mean_rate[0] == pytest.approx((1 + 2 / 3 + 0) / 3)
    assert s.pass_hat[3][0] == pytest.approx(1 / 3) and s.pass_at[3][0] == pytest.approx(2 / 3)
    assert s.flipping == ("a-1",) and s.flip_rate[0] == pytest.approx(1 / 3)
    assert "| `a-1` | 2/3 | SxS |" in repeats.stability_table(rows)


def test_a_row_without_a_sample_is_sample_zero() -> None:
    plain = CaseResult.model_validate(json.loads(_row("a-0").model_dump_json(exclude={"sample"})))
    assert plain.sample == 0
    assert not repeats.has_repeats([plain, _row("a-1")])
    with pytest.raises(ValueError, match="two rows for sample 0"):
        repeats.group_runs([plain, _row("a-0")])


def test_the_report_switches_to_repeat_metrics_only_when_a_case_ran_twice() -> None:
    single = [_row("a-0"), _row("a-1", False)]
    assert "## Repeat runs" not in report.render("T", single)
    assert "Solved, allowing for clustering (1 faults)" in report.render("T", single)
    repeated = [*single, _row("a-0", False, 1), _row("a-1", False, 1)]
    text = report.render("T", repeated)
    assert "## Repeat runs" in text and "pass^2 (all of 2 runs solved) | 0% (0%-0%)" in text
    assert "| **Solved** (right cause, grounded, working fix) | 1/4 runs |" in text
    assert "`a-0` (run 1) [fix did not resolve the incident]" in text


def test_comparing_repeated_runs_pairs_each_case_solve_rate() -> None:
    a = [_row("a-0", True, 0), _row("a-0", False, 1), _row("b-0", True, 0), _row("b-0", True, 1)]
    b = [_row("a-0", True, 0), _row("a-0", True, 1), _row("b-0", True, 0), _row("b-0", True, 1)]
    text = "\n".join(report.compare(a, b))
    assert "Paired on 2 cases (2 faults)" in text and "+25.0%" in text


# Taxonomy and funnel -----------------------------------------------------------------------------


def test_each_unsolved_run_gets_the_first_stage_it_failed() -> None:
    assert classify(_row("x-0")) is None
    assert classify(_row("x-0", False)) is FailureClass.FIX_FAILED
    assert classify(_row("x-0", False, status="budget_exhausted", grades={"diagnosed": False})) is (
        FailureClass.OUT_OF_BUDGET
    )
    assert classify(_row("x-0", False, status="refused", grades={"diagnosed": False})) is FailureClass.REFUSED
    not_applied = {"root_cause": True, "fix_detail": "patch does not apply: old text not found"}
    assert classify(_row("x-0", False, grades=not_applied)) is FailureClass.FIX_NOT_APPLIED
    ungrounded = {"root_cause": True, "grounded": False, "fix_ok": True}
    assert classify(_row("x-0", False, grades=ungrounded)) is FailureClass.UNGROUNDED


def _diagnosed(case_id: str, kind: str, deploy: str | None, **grades: object) -> CaseResult:
    diagnosis = {
        "summary": "s",
        "cause_kind": kind,
        "culprit_deploy": deploy,
        "culprit_location": None,
        "evidence": [{"kind": "log", "ref": "1", "why": "w"}],
        "fix": [],
        "fix_rationale": "r",
        "confidence": 0.5,
    }
    return _row(case_id, False, diagnosis=diagnosis, grades={"root_cause": False, **grades})


def test_a_wrong_root_cause_is_split_by_what_was_wrong() -> None:
    case = "bundle_discount_keyerror-0"
    culprit = build(dataset.by_id()[case]).truth_partial[3]
    assert culprit is not None
    assert classify(_diagnosed(case, "config_change", culprit)) is FailureClass.WRONG_KIND
    assert classify(_diagnosed(case, "code_change", "0000000")) is FailureClass.WRONG_DEPLOY
    assert classify(_diagnosed(case, "external_dependency", None)) is FailureClass.MISSED_CHANGE
    outage = "payment_provider_outage-1"
    assert classify(_diagnosed(outage, "code_change", "0000000")) is FailureClass.BLAMED_INNOCENT_CHANGE
    with_fix = _diagnosed(outage, "external_dependency", None, root_cause=True, fix_proposed=True)
    assert classify(with_fix) is FailureClass.FIX_FOR_OUTSIDE_CAUSE


def test_the_funnel_shows_where_runs_drop_out_and_what_the_later_graders_separate() -> None:
    rows = [
        _row("x-0"),
        _row("x-1", False),
        _row("x-2", False, grades={"root_cause": False}),
        _row("x-3", False, status="model_error", grades={"diagnosed": False, "root_cause": False}),
    ]
    lines = taxonomy.funnel({"m": rows})
    assert "| Submitted a diagnosis | 3/4 |" in lines
    assert "| Right root cause | 2/4 |" in lines
    assert "| Fix passed (= solved) | 1/4 |" in lines
    assert lines[-1].endswith("m 1 of 2.")
    table = "\n".join(taxonomy.table({"m": rows}))
    assert "| model or provider error | 1 |" in table and "| **Unsolved runs** | 3 |" in table
