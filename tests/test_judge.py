"""The explanation judge and its agreement statistics."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import ScriptedProvider, call, reply, text

from faultfinder.evals.judge import JudgeError, agreement, judge
from faultfinder.sandbox.faults import CATALOGUE


def test_judge_returns_the_submitted_verdict() -> None:
    provider = ScriptedProvider([reply(call("submit_verdict", "v1", passed=True, reason="rule 1-3 met"))])
    verdict = judge(provider, "claude-sonnet-5-5", CATALOGUE["dropped_index"].mechanism, "The index was dropped...")
    assert verdict.passed and verdict.reason == "rule 1-3 met"
    request = provider.requests[0]
    assert "Reference explanation:" in request.messages[0].content[0].text  # type: ignore[union-attr]
    assert [t.name for t in request.tools] == ["submit_verdict"]


def test_judge_without_a_verdict_is_an_error() -> None:
    with pytest.raises(JudgeError):
        judge(ScriptedProvider([reply(text("looks fine"), stop="end_turn")]), "m", "ref", "exp")


def test_agreement_statistics() -> None:
    human = [True, True, True, True, False, False, False, False, True, False]
    machine = [True, True, True, False, False, False, False, True, True, False]
    result = agreement(human, machine)
    assert result.raw == 0.8
    assert result.kappa == 0.6  # observed 0.8, chance 0.5
    assert (result.true_pass_rate, result.true_fail_rate) == (0.8, 0.8)


def test_perfect_and_chance_agreement() -> None:
    assert agreement([True, False], [True, False]).kappa == 1.0
    assert agreement([True, True, False, False], [True, False, True, False]).kappa == 0.0
    with pytest.raises(ValueError, match="same"):
        agreement([True], [])


def test_every_fault_has_a_reference_explanation() -> None:
    assert all(len(fault.mechanism) > 80 for fault in CATALOGUE.values())


def test_judge_and_agreement_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from faultfinder import cli  # noqa: PLC0415
    from faultfinder.evals.judge import JudgeRecord, Label  # noqa: PLC0415

    results = tmp_path / "results.jsonl"
    results.write_text(
        _result_line("dropped_index-0", "The migration dropped the index...")
        + _result_line("dropped_index-1", "It broke.")
        + "\n",
        encoding="utf-8",
    )
    script = ScriptedProvider(
        [
            reply(call("submit_verdict", "v", passed=True, reason="ok")),
            reply(call("submit_verdict", "v", passed=False, reason="rule 2")),
        ]
    )
    monkeypatch.setattr(cli, "_provider", lambda *args: script)
    verdicts = tmp_path / "verdicts.jsonl"
    assert cli.main(["judge", str(results), "--out", str(verdicts)]) == 0
    records = [JudgeRecord.model_validate_json(line) for line in verdicts.read_text(encoding="utf-8").splitlines()]
    assert [r.passed for r in records] == [True, False]

    labels = tmp_path / "labels.jsonl"
    labels.write_text(
        "".join(
            Label(case_id=c, agent="a", passed=p, labeled_by="owner").model_dump_json() + "\n"
            for c, p in [("dropped_index-0", True), ("dropped_index-1", True)]
        ),
        encoding="utf-8",
    )
    capsys.readouterr()
    assert cli.main(["agreement", str(verdicts), str(labels)]) == 0
    assert "2 explanations graded by both. Agreement 50%" in capsys.readouterr().out


def _result_line(case_id: str, summary: str) -> str:
    evidence = [{"kind": "log", "ref": "1", "why": "w"}]
    diagnosis = {"summary": summary, "cause_kind": "schema_change", "culprit_deploy": "abc", "culprit_location": None,
                 "evidence": evidence, "fix": [], "fix_rationale": "r", "confidence": 0.5}  # fmt: skip
    grades = {"diagnosed": True, "root_cause": True, "location": True, "evidence_precision": 1.0, "grounded": True,
              "fix_proposed": False, "fix_ok": False, "fix_detail": ""}  # fmt: skip
    return json.dumps(
        {"case_id": case_id, "fault": "dropped_index", "agent": "a", "status": "diagnosed", "detail": "",
         "grades": grades, "solved": False, "turns": 1, "tool_calls": 1, "input_tokens": 1, "output_tokens": 1,
         "cache_read_tokens": 0, "cost_usd": 0.0, "wall_s": 1.0, "diagnosis": diagnosis, "verify_isolation": None}
    ) + "\n"  # fmt: skip


def test_label_page_is_blind_and_puts_failures_first(tmp_path: Path) -> None:
    from faultfinder import cli  # noqa: PLC0415

    results = tmp_path / "results.jsonl"
    lines = [_result_line(f"dropped_index-{i}", f"Explanation number {i}.") for i in range(5)]
    solved = json.loads(lines[0])
    solved["solved"] = True
    lines[0] = json.dumps(solved) + "\n"
    results.write_text("".join(lines), encoding="utf-8")
    out = tmp_path / "label.html"
    assert cli.main(["label-page", str(results), "--out", str(out), "--size", "4"]) == 0
    page = out.read_text(encoding="utf-8")
    assert page.count('"explanation": ') == 4
    assert "Explanation number 0." not in page  # the solved run is the one left out: failures come first
    assert "solved" not in page and "claude-" not in page  # no grades or model names shown
    assert "Pass only if the engineer&#x27;s explanation" in page  # the rubric, HTML-escaped
