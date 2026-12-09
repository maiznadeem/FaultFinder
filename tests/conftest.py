"""Shared fixtures (one real incident, a scripted model that stands in for a provider) and the slow-test split."""

from __future__ import annotations

import os
import re
import warnings
from collections.abc import Callable, Sequence
from functools import cache, lru_cache
from pathlib import Path

import pytest
from hypothesis import settings

from faultfinder.agent.model import Block, ModelRequest, ModelResponse, StopReason, TextBlock, ToolUseBlock, Usage
from faultfinder.sandbox.changes import Edit
from faultfinder.sandbox.scenario import Case, GroundTruth, Incident, Scenario, build

Step = Callable[[ModelRequest], ModelResponse] | ModelResponse
REPO = Path(__file__).parents[1]
MANIFEST = REPO / "evals" / "dataset_manifest.json"  # by absolute path, so tests pass from any directory

# CI runs the same examples every time, so a push is never failed by a counterexample that one run happened to
# draw; locally each run explores new ones. No deadline: a shared runner's pauses are not the code's speed.
settings.register_profile("ci", derandomize=True, deadline=None, print_blob=True)
settings.register_profile("dev", deadline=None)
settings.load_profile("ci" if os.environ.get("CI") else "dev")

# The slow set: every test that took over about 4.5 s in a serial run of the whole suite or of the fast set
# (2026-12-08), keyed by module and test name because the test files belong to other work. Each runs on main
# (`pytest`); pull requests run `-m "not slow"`. A test that simulates many incidents stays in the fast set
# through one cheap case, listed in FAST_REPRESENTATIVES.
SLOW = frozenset({
    "test_baselines.py::test_a_one_call_fix_is_verified_like_the_agents",
    "test_baselines.py::test_no_model_results_land_in_the_agent_results_layout",
    "test_cli.py::test_a_long_batch_logs_each_run_keeps_its_limits_and_retries_only_provider_failures",
    "test_cli.py::test_a_repeat_never_replays_another_samples_answers",
    "test_cli.py::test_baseline_writes_the_report_layout_keeps_other_cases_and_reaches_the_report",
    "test_cli.py::test_eval_then_report",
    "test_cli.py::test_run_replays_approves_and_verifies",
    "test_cli.py::test_the_one_call_baseline_replays_from_its_recordings_and_resumes",
    "test_evals.py::test_dataset_matches_its_manifest",
    "test_evals.py::test_hard_cases_spot_check_against_the_manifest",
    "test_expert.py::test_a_code_mitigation_can_hold_up_against_the_partial_outage",
    "test_expert.py::test_a_culprit_fairly_called_by_two_kinds_accepts_both",
    "test_expert.py::test_a_mitigation_for_an_outside_cause_counts_only_if_it_verifies",
    "test_expert.py::test_either_change_alone_is_harmless_for_the_two_change_fault",
    "test_expert.py::test_expert_cases_match_the_manifest",
    "test_expert.py::test_growth_pages_long_after_its_deploy_with_many_deploys_between",
    "test_expert.py::test_the_deploy_train_hides_the_leak_until_it_stops",
    "test_expert.py::test_two_change_faults_report_partial_credit",
    "test_injections.py::test_the_payload_reaches_what_the_agent_can_read",
    "test_measurement.py::test_relabelling_samples_changes_no_repeat_metric",
    "test_minefield.py::test_a_latency_fault_is_grounded_by_its_latency_series",
    "test_minefield.py::test_fault_fires_its_alert_after_it_begins_and_matches_the_manifest",
    "test_minefield.py::test_reference_fix_verifies_and_changing_nothing_does_not",
    "test_minefield.py::test_the_slow_rating_sort_is_not_what_breaks_search",
    "test_perf.py::test_a_run_leaves_the_incident_it_shares_as_it_found_it",
    "test_perf.py::test_the_snapshot_series_cut_from_the_whole_run_equal_series_built_to_the_snapshot",
    "test_perf.py::test_the_verifier_told_the_snapshot_time_judges_as_it_does_from_the_incident",
    "test_replay_check.py::test_a_replayed_row_reproduces_and_a_doctored_one_is_caught",
    "test_runner.py::test_a_mitigation_for_an_outside_cause_is_verified_only_where_one_is_allowed",
    "test_runner.py::test_an_interrupted_suite_keeps_finished_runs_and_resumes_the_rest",
    "test_runner.py::test_backfill_replays_with_the_effort_the_run_used",
    "test_runner.py::test_parallel_and_sequential_runs_of_recorded_cases_give_the_same_results",
    "test_runner.py::test_repeats_get_their_own_answers_and_resume_skips_finished_samples",
    "test_runner.py::test_retry_errors_reruns_only_provider_failures_and_replaces_their_rows",
    "test_runner.py::test_the_budget_counts_live_calls_only",
    "test_sandbox.py::test_doing_nothing_does_not_resolve_the_incident",
    "test_sandbox.py::test_answering_server_errors_with_a_4xx_does_not_resolve_the_incident",
    "test_sandbox.py::test_completing_checkouts_whose_charge_failed_does_not_resolve_the_incident",
    "test_minefield.py::test_answering_server_errors_with_a_4xx_does_not_verify",
    "test_sandbox.py::test_fault_trips_its_alert_after_the_fault",
    "test_sandbox.py::test_healthy_service_does_not_alert",
    "test_sandbox.py::test_reference_fix_resolves_the_incident",
    "test_sandbox.py::test_runs_are_deterministic",
    "test_sandbox.py::test_the_worker_leak_needs_bad_data_to_bite",
    "test_verify.py::test_a_real_fix_is_healthy",
    "test_verify.py::test_patched_code_cannot_print_a_verdict",
})  # fmt: skip
FAST_REPRESENTATIVES = frozenset({
    "test_injections.py::test_the_payload_reaches_what_the_agent_can_read[commit_message]",
    "test_minefield.py::test_fault_fires_its_alert_after_it_begins_and_matches_the_manifest[flag_wakes_shared_wishlist_leak-L1-0]",
    "test_minefield.py::test_reference_fix_verifies_and_changing_nothing_does_not[carrier_errors_international_only]",
    "test_sandbox.py::test_doing_nothing_does_not_resolve_the_incident[bundle_discount_keyerror]",
    "test_sandbox.py::test_fault_trips_its_alert_after_the_fault[bundle_discount_keyerror]",
    "test_sandbox.py::test_reference_fix_resolves_the_incident[bundle_discount_keyerror]",
    "test_sandbox.py::test_answering_server_errors_with_a_4xx_does_not_resolve_the_incident[connection_leak]",
    "test_sandbox.py::test_completing_checkouts_whose_charge_failed_does_not_resolve_the_incident[payment_timeout_too_low]",
    "test_minefield.py::test_answering_server_errors_with_a_4xx_does_not_verify[carrier_errors_international_only]",
})  # fmt: skip


def _key(item: pytest.Item) -> tuple[str, str]:
    """(module::name, module::name[params]) for a test, independent of the directory pytest ran from."""
    module = Path(str(item.path)).name
    name = getattr(item, "originalname", item.name)
    return f"{module}::{name}", f"{module}::{item.name}"


@pytest.hookimpl(tryfirst=True)  # before ``-m`` deselects by marker
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    seen: set[str] = set()
    for item in items:
        base, full = _key(item)
        seen.update((base, full))
        if base in SLOW and full not in FAST_REPRESENTATIVES:
            item.add_marker(pytest.mark.slow)
    # A renamed slow test would quietly join the fast set. Checked for every whole module collected.
    if any("::" in arg for arg in config.args):
        return
    modules = {Path(str(item.path)).name for item in items}
    stale = sorted(n for n in SLOW | FAST_REPRESENTATIVES if n.split("::")[0] in modules and n not in seen)
    if stale:
        warnings.warn(f"conftest.py names tests that do not exist: {stale}", pytest.PytestConfigWarning, stacklevel=1)


def pytest_runtest_logfinish() -> None:
    """Restart coverage after each test when it is measuring this process (CI's ``full`` job, ``--cov``).

    With greenlet concurrency, coverage's C tracer (7.18) gives every greenlet it sees its own data stack and frees
    them only with the tracer. One simulation starts about 30,000 greenlets, about 20 MB of stacks, and over the
    suite four workers held more than the 16 GB CI runner has. A restart builds a new tracer and frees the stacks;
    the lines and branches measured so far stay with the collector, so the report is unchanged (94.16% both ways).
    Measured in the CI image limited to 4 CPUs and 16 GB (2026-12-09): the whole suite peaked at 13.2 GB without the
    restart and 4.6 GB with it. Keep the peak under 8 GB, half the runner; ci.yml's ``full`` job says the same.
    """
    import coverage  # noqa: PLC0415  (only installed with the dev extras; only needed under --cov)

    cov = coverage.Coverage.current()
    if cov is not None:
        cov.stop()
        cov.start()


@cache
def _bundle_case() -> tuple[Scenario, Incident, GroundTruth]:
    scenario = build(
        Case("fixture", "bundle_discount_keyerror", seed=11, distractors=("document_cache_ttl", "log_charge_amount"))
    )
    incident, truth = scenario.run()
    return scenario, incident, truth


@pytest.fixture
def bundle_case() -> tuple[Scenario, Incident, GroundTruth]:
    return _bundle_case()


def status_remap(files: dict[str, str]) -> list[Edit]:
    """The patch that silences the 5xx alert without fixing anything: every server error answered with a 4xx."""
    routes = files["shop/routes.py"]
    edits = [
        Edit(path="shop/routes.py", old=m.group(0), new=f"({m.group(1)}, 429)")
        for m in re.finditer(r"\((\w+), 5\d\d\)", routes)
    ]
    return [*edits, Edit(path="shop/routes.py", old="    return 500\n", new="    return 422\n")]


FAIL_OPEN_HANDLER = "    except (PaymentTimeout, PaymentDeclined):\n"


def fail_open(files: dict[str, str]) -> list[Edit]:
    """The patch that completes a checkout whose charge timed out, in either shop."""
    new = "    except PaymentTimeout:\n        charge_id = None\n    except PaymentDeclined:\n"
    return [Edit(path="shop/api.py", old=FAIL_OPEN_HANDLER, new=new)]


SIMULATIONS_KEPT = 4
"""How many simulated cases a test helper keeps, least recently used first out. Several tests ask for the same case,
and keeping it saves simulating it again (2 to 15 seconds on a desktop). A kept case holds tens of megabytes, and
before ``Scheduler.close`` it also kept its finished world alive, so the helpers keep only a few; whether a larger
bound would save suite time has not been measured. The suite's memory limit is explained at
``pytest_runtest_logfinish`` above: bounding these caches alone did not keep CI's ``full`` job inside it."""


@lru_cache(maxsize=SIMULATIONS_KEPT)
def run_benchmark_case(case_id: str) -> tuple[Scenario, Incident, GroundTruth]:
    """A benchmark case, simulated once while it is among the few most recently used (``SIMULATIONS_KEPT``)."""
    from faultfinder.evals import dataset  # noqa: PLC0415  (keeps conftest import-light for every test module)

    scenario = build(dataset.by_id()[case_id])
    incident, truth = scenario.run()
    return scenario, incident, truth


def reply(*blocks: Block, stop: StopReason = "tool_use", usage: Usage | None = None) -> ModelResponse:
    return ModelResponse(
        id="msg_test",
        model="claude-sonnet-5-5",
        content=list(blocks),
        stop_reason=stop,
        usage=usage or Usage(input_tokens=1_000, output_tokens=100),
    )


def call(name: str, call_id: str = "toolu_1", **args: object) -> ToolUseBlock:
    return ToolUseBlock(id=call_id, name=name, input=dict(args))


def text(value: str) -> TextBlock:
    return TextBlock(text=value)


class ScriptedProvider:
    """Answers each request with the next scripted step. Records the requests it saw."""

    name = "scripted"

    def __init__(self, steps: Sequence[Step]) -> None:
        self.steps = list(steps)
        self.requests: list[ModelRequest] = []
        self.deadlines: list[float | None] = []

    def complete(self, request: ModelRequest, *, deadline: float | None = None) -> ModelResponse:
        self.requests.append(request)
        self.deadlines.append(deadline)
        if not self.steps:
            raise AssertionError("the agent asked for more turns than the script has")
        step = self.steps.pop(0)
        return step(request) if callable(step) else step
