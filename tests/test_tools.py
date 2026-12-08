"""The read-only tools, against a real incident."""

from __future__ import annotations

import pytest

from faultfinder.agent.tools import MAX_OUTPUT_CHARS, ToolInputError, Toolset, clock
from faultfinder.sandbox.scenario import GroundTruth, Incident, Scenario

Case3 = tuple[Scenario, Incident, GroundTruth]


def test_every_tool_has_an_object_schema(bundle_case: Case3) -> None:
    for spec in Toolset(bundle_case[1]).specs():
        assert spec.input_schema["type"] == "object"
        assert spec.description


def test_search_logs_filters_and_cites_ids(bundle_case: Case3) -> None:
    _, incident, truth = bundle_case
    out = Toolset(incident).call("search_logs", {"level": "ERROR", "query": "KeyError", "limit": 3})
    lines = out.splitlines()
    assert lines[0].startswith(f"{len(truth.evidence_log_ids)} lines match")
    ids = [int(line.split("]")[0].removeprefix("[log ")) for line in lines[1:]]
    assert len(ids) == 3
    assert set(ids) <= truth.evidence_log_ids
    assert ids == sorted(ids, reverse=True)


def test_count_logs_shows_when_errors_start(bundle_case: Case3) -> None:
    _, incident, truth = bundle_case
    out = Toolset(incident).call("count_logs", {"level": "ERROR", "group_by": "exception_type"})
    header, *rows, _footer = out.splitlines()
    column = header.split(" | ").index("KeyError")
    first = next(row.split(" | ")[0].strip() for row in rows if row.split(" | ")[column].strip() != "0")
    assert first == clock(truth.fault_at_ms)[:5]


def test_count_logs_by_status_counts_each_failed_request_once(bundle_case: Case3) -> None:
    _, incident, _ = bundle_case
    failed = Toolset(incident).call("count_logs", {"event": "request.failed", "group_by": "event"})
    failures = int(failed.splitlines()[-1].split()[0])

    def column_500(out: str) -> int:
        header, *rows, _footer = out.splitlines()
        column = header.split(" | ").index("500")
        return sum(int(row.split(" | ")[column]) for row in rows)

    now = Toolset(incident).call("count_logs", {"group_by": "status"})
    assert column_500(now) == failures
    assert "requests (one http.request line each)" in now
    before = Toolset(incident, requests_by_status=False).call("count_logs", {"group_by": "status"})
    assert column_500(before) == 2 * failures  # the version that recorded runs up to agent v1.2 saw


def test_older_toolset_keeps_its_exact_tool_descriptions(bundle_case: Case3) -> None:
    old = {s.name: s.description for s in Toolset(bundle_case[1], requests_by_status=False).specs()}
    new = {s.name: s.description for s in Toolset(bundle_case[1]).specs()}
    assert (
        old["count_logs"]
        == "Count matching log lines per minute, split by a field. Good for seeing when something started."
    )
    assert new["count_logs"].startswith(old["count_logs"]) and new["count_logs"] != old["count_logs"]
    assert {k: v for k, v in old.items() if k != "count_logs"} == {k: v for k, v in new.items() if k != "count_logs"}


def test_time_filters_reject_times_outside_the_window(bundle_case: Case3) -> None:
    with pytest.raises(ToolInputError, match="outside the incident window"):
        Toolset(bundle_case[1]).call("search_logs", {"since": "23:00"})
    with pytest.raises(ToolInputError, match="HH:MM"):
        Toolset(bundle_case[1]).call("search_logs", {"since": "yesterday"})


def test_query_metric_filters_by_label(bundle_case: Case3) -> None:
    out = Toolset(bundle_case[1]).call(
        "query_metric", {"name": "http_requests", "labels": {"route": "POST /checkout", "status": "5xx"}}
    )
    header = out.splitlines()[1]
    assert header == "minute | route=POST /checkout, status=5xx"


def test_show_deploy_returns_the_diff(bundle_case: Case3) -> None:
    _, incident, truth = bundle_case
    assert truth.deploy_id is not None
    out = Toolset(incident).call("show_deploy", {"id": truth.deploy_id})
    assert "+            total -= total * BUNDLE_DISCOUNT_PCT[len(items)] // 100" in out


def test_read_and_search_code(bundle_case: Case3) -> None:
    tools = Toolset(bundle_case[1])
    hit = tools.call("search_code", {"pattern": r"BUNDLE_DISCOUNT_PCT\["})
    path, line, _ = hit.split(":", 2)
    numbered = tools.call("read_file", {"path": path, "start_line": int(line), "end_line": int(line)})
    assert "BUNDLE_DISCOUNT_PCT[len(items)]" in numbered


@pytest.mark.parametrize(
    ("name", "args", "message"),
    [
        ("drop_table", {}, "no tool named"),
        ("search_logs", {"limit": 500}, "limit"),
        ("search_logs", {"unexpected": 1}, "unexpected"),
        ("show_deploy", {"id": "nope"}, "no deploy"),
        ("read_file", {"path": "/etc/passwd"}, "no file"),
        ("search_code", {"pattern": "("}, "bad regular expression"),
        ("query_metric", {"name": "cpu"}, "no metric"),
    ],
)
def test_bad_calls_explain_themselves(bundle_case: Case3, name: str, args: dict[str, object], message: str) -> None:
    with pytest.raises(ToolInputError, match=message):
        Toolset(bundle_case[1]).call(name, args)


def test_outputs_are_bounded(bundle_case: Case3) -> None:
    out = Toolset(bundle_case[1]).call("search_logs", {"limit": 50, "order": "oldest"})
    assert len(out) <= MAX_OUTPUT_CHARS + 100


@pytest.mark.parametrize("pattern", ["(a+)+$", "(\\w+\\s*)*x", "(x{2,})+", "a" * 301])
def test_search_code_refuses_patterns_that_can_backtrack_for_ever(pattern: str, bundle_case: Case3) -> None:
    with pytest.raises(ToolInputError, match="pattern refused"):
        Toolset(bundle_case[1]).call("search_code", {"pattern": pattern})
