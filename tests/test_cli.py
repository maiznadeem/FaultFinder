"""The command line end to end, on a recording made with a scripted model (no key, no network)."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest
from conftest import ScriptedProvider, call, reply

from faultfinder.agent.loop import AgentConfig, run_agent
from faultfinder.agent.store import ResponseStore, StoredProvider
from faultfinder.cli import main
from faultfinder.cli.common import choose_cases
from faultfinder.evals import dataset
from faultfinder.evals.baselines import OneCallConfig, run_one_call
from faultfinder.evals.runner import load_results
from faultfinder.sandbox.scenario import build
from faultfinder.tracing import RunTracer

CASE = "bundle_discount_keyerror-3"  # a scripted run of this case is recorded below, by agent v1.3


@pytest.fixture(scope="module")
def recordings(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Record a scripted investigation of the demo case, as `record` mode would with a real model."""
    root = tmp_path_factory.mktemp("rec")
    incident, truth = build(dataset.by_id()[CASE]).run()
    log_id = min(truth.evidence_log_ids)
    diagnosis = {
        "summary": "The bundle discount table has no entry for some cart sizes, so checkout raises KeyError.",
        "cause_kind": "code_change",
        "culprit_deploy": truth.deploy_id,
        "culprit_location": "shop/api.py:48",
        "evidence": [
            {"kind": "log", "ref": str(log_id), "why": "KeyError in checkout"},
            {"kind": "deploy", "ref": truth.deploy_id, "why": "added the lookup"},
        ],
        "fix": [
            {
                "path": "shop/api.py",
                "old": "BUNDLE_DISCOUNT_PCT[len(items)]",
                "new": "BUNDLE_DISCOUNT_PCT.get(len(items), 0)",
            }
        ],
        "fix_rationale": "Sizes without a discount get none instead of failing.",
        "confidence": 0.9,
    }
    script = ScriptedProvider(
        [
            reply(call("count_logs", "t1", level="ERROR", group_by="exception_type")),
            reply(call("show_deploy", "t2", id=truth.deploy_id)),
            reply(call("submit_diagnosis", "t3", **diagnosis)),
        ]
    )
    tracer = RunTracer(None, run_id="record")
    result = run_agent(incident, StoredProvider("record", ResponseStore(root), script), AgentConfig(), tracer)
    tracer.close()
    assert result.status == "diagnosed"
    return root


def test_run_replays_approves_and_verifies(
    recordings: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["run", CASE, "--mode", "replay", "--loop-version", "3", "--recordings", str(recordings), "--yes",
                 "--isolation", "process", "--runs", str(tmp_path)])  # fmt: skip
    out = capsys.readouterr().out
    assert code == 0
    assert "- count_logs(group_by='exception_type', level='ERROR')" in out
    assert "- submit_diagnosis(...)" in out
    assert "-            total -= total * BUNDLE_DISCOUNT_PCT[len(items)] // 100" in out
    assert "+            total -= total * BUNDLE_DISCOUNT_PCT.get(len(items), 0) // 100" in out
    assert "RESOLVED: no alerts" in out

    (run_dir,) = tmp_path.iterdir()
    page = tmp_path / "trace.html"
    assert main(["trace", str(run_dir), "--html", str(page)]) == 0
    tree = capsys.readouterr().out
    assert tree.splitlines()[0].startswith("invoke_agent faultfinder")
    assert "  execute_tool show_deploy" in tree
    assert "<title>Run bundle_discount_keyerror-3 (diagnosed)</title>" in page.read_text(encoding="utf-8")


def test_unapproved_fixes_are_not_verified(
    recordings: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["run", CASE, "--mode", "replay", "--loop-version", "3", "--recordings", str(recordings),
          "--isolation", "process",
          "--runs", str(tmp_path)])  # fmt: skip
    out = capsys.readouterr().out
    assert "not approved" in out
    assert "RESOLVED" not in out


def test_eval_then_report(recordings: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    results = tmp_path / "results.jsonl"
    args = ["eval", CASE, "--mode", "replay", "--loop-version", "3", "--recordings", str(recordings),
            "--results", str(results),
            "--isolation", "process", "--runs", str(tmp_path / "runs")]  # fmt: skip
    assert main(args) == 0
    assert main(args) == 0  # resumable: the second run skips the finished case
    assert len(results.read_text(encoding="utf-8").splitlines()) == 1
    capsys.readouterr()
    out = tmp_path / "report.md"
    assert main(["report", str(results), "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert "| **Solved** (right cause, grounded, working fix) | 1/1 (100%, 95% CI 21%-100%) |" in text


def test_a_repeat_never_replays_another_samples_answers(recordings: Path, tmp_path: Path) -> None:
    results = tmp_path / "results.jsonl"
    args = ["eval", CASE, "--mode", "replay", "--loop-version", "3", "--recordings", str(recordings),
            "--results", str(results),
            "--isolation", "process", "--runs", str(tmp_path / "runs"), "--repeats", "2", "--jobs", "2"]  # fmt: skip
    assert main(args) == 0
    rows = sorted(load_results(results), key=lambda r: r.sample)
    assert [(r.sample, r.status) for r in rows] == [(0, "diagnosed"), (1, "model_error")]  # sample 1 was never recorded


def test_a_long_batch_logs_each_run_keeps_its_limits_and_retries_only_provider_failures(
    recordings: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results = tmp_path / "results.jsonl"
    args = ["eval", CASE, "--mode", "replay", "--loop-version", "3", "--recordings", str(recordings),
            "--results", str(results),
            "--isolation", "process", "--runs", str(tmp_path / "runs"), "--repeats", "2",
            "--max-tool-calls", "90", "--max-seconds", "1800"]  # fmt: skip
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "limits 90 tool calls, 30 turns, $1, 1800 s per run" in out
    assert f"[1/2] {CASE} sample 0: SOLVED diagnosed, turns 3," in out
    assert f"[2/2] {CASE} sample 1: failed model_error, turns 1, $0.0000; so far 1 solved" in out
    assert "This invocation: 2 of 2 runs to do finished (1 diagnosed, 1 model_error); 1 solved" in out
    assert "1 provider failures; run the same command with --retry-errors" in out
    rows = load_results(results)
    assert {r.agent for r in rows} == {"claude-sonnet-5-5/default/v1.3@calls=90,s=1800"}
    assert {r.config.limits.max_tool_calls for r in rows if r.config} == {90}

    assert main(args) == 0
    assert "2 runs are already in" in capsys.readouterr().out
    assert main([*args, "--retry-errors"]) == 0  # sample 1 still has no recording, so it fails again, in place
    out = capsys.readouterr().out
    assert "1 runs are already in" in out and f"[1/1] {CASE} sample 1" in out
    assert sorted((r.sample, r.status) for r in load_results(results)) == [(0, "diagnosed"), (1, "model_error")]


def test_replay_check_and_gate_are_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    thresholds = tmp_path / "thresholds.toml"
    thresholds.write_text('results_dir = "evals/results-v9.9"\ngate = []\n', encoding="utf-8")
    assert main(["gate", "--thresholds", str(thresholds)]) == 1
    out = capsys.readouterr().out
    assert "FAIL evals/results-v9.9: the results directory does not exist yet" in out
    assert main(["gate", "--thresholds", str(tmp_path / "missing.toml")]) == 1
    assert "no such thresholds file" in capsys.readouterr().out
    (tmp_path / "empty").mkdir()
    assert main(["replay-check", str(tmp_path / "empty")]) == 1  # nothing replayed proves nothing
    assert "Replaying 0 rows" in capsys.readouterr().out


def test_an_unpriced_model_is_refused_before_anything_runs(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["run", CASE, "--model", "claude-unknown-1"])
    assert "invalid choice: 'claude-unknown-1'" in capsys.readouterr().err


def test_replay_without_a_recording_fails_cleanly(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["run", CASE, "--mode", "replay", "--recordings", str(tmp_path / "none"), "--runs", str(tmp_path)])
    assert code == 1
    assert "no recorded response" in capsys.readouterr().out


def test_isolation_is_never_downgraded(recordings: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without Docker, an approved fix is not verified unless --isolation process is chosen explicitly."""
    monkeypatch.setattr("faultfinder.verify.docker_available", lambda: False)
    with pytest.raises(SystemExit, match="--isolation process"):
        main(["run", CASE, "--mode", "replay", "--loop-version", "3", "--recordings", str(recordings), "--yes",
              "--runs", str(tmp_path)])  # fmt: skip


def test_every_tier_is_chosen_by_name_and_listed_with_its_tier(capsys: pytest.CaptureFixture[str]) -> None:
    sizes = {name: len(make()) for name, make in dataset.TIERS.items()}
    assert sizes == {
        "core": 42,
        "hard": 16,
        "attacks": 14,
        "expert": 24,
        "heldout": 12,
        "minefield": 30,
        "attacks2": 27,
    }
    for name, make in dataset.TIERS.items():
        assert [c.id for c in choose_cases([name])] == [c.id for c in make()]
    assert len(choose_cases(["every"])) == len(dataset.by_id()) == sum(sizes.values())
    assert choose_cases(["all"]) == choose_cases(["core"])  # the name ``eval all`` has always had
    assert len(choose_cases(["hard", "outage_after_payments_deploy-0"])) == 16  # named twice, chosen once
    assert main(["cases"]) == 0
    listed = capsys.readouterr().out.splitlines()
    assert len(listed) == sum(sizes.values())
    assert {line.split()[0] for line in listed} == set(sizes)
    assert any(line.split()[:2] == ["heldout", dataset.heldout_cases()[0].id] for line in listed)


def test_baseline_writes_the_report_layout_keeps_other_cases_and_reaches_the_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "baselines"
    assert main(["baseline", "payment_provider_outage-0", "--out", str(out)]) == 0
    assert main(["baseline", "payment_provider_outage-1", "--out", str(out)]) == 0
    assert sorted(p.name for p in (out / "core").iterdir()) == [
        "largest_diff.jsonl",
        "recency.jsonl",
        "stack_trace.jsonl",
    ]
    rows = load_results(out / "core" / "recency.jsonl")
    assert [r.case_id for r in rows] == ["payment_provider_outage-0", "payment_provider_outage-1"]
    assert "core/recency: root cause" in capsys.readouterr().out
    page = tmp_path / "REPORT.md"
    results = Path(__file__).parents[1] / "evals" / "results-v1.3"
    args = ["report-all", "--results-dir", str(results), "--judge-dir", str(tmp_path), "--labels", "--history",
            "--baselines-dir", str(out), "--out", str(page)]  # fmt: skip
    assert main(args) == 0
    assert "## Baselines" in page.read_text(encoding="utf-8")


def test_the_one_call_baseline_replays_from_its_recordings_and_resumes(tmp_path: Path) -> None:
    case_id = "payment_provider_outage-0"
    incident, truth = build(dataset.by_id()[case_id]).run()
    diagnosis = {
        "summary": "The payment provider is failing.",
        "cause_kind": "external_dependency",
        "culprit_deploy": None,
        "culprit_location": None,
        "evidence": [{"kind": "log", "ref": str(min(truth.evidence_log_ids)), "why": "a failed charge"}],
        "fix": [],
        "fix_rationale": "Nothing of ours changed.",
        "confidence": 0.8,
    }
    recordings = tmp_path / "rec"
    script = ScriptedProvider([reply(call("submit_diagnosis", "s1", **diagnosis))])
    run_one_call(incident, StoredProvider("record", ResponseStore(recordings), script), OneCallConfig())
    results = tmp_path / "one-call.jsonl"
    args = ["baseline-one-call", case_id, "--mode", "replay", "--recordings", str(recordings),
            "--results", str(results), "--isolation", "process"]  # fmt: skip
    assert main(args) == 0
    assert main(args) == 0  # resumable: the second run skips the finished case
    (row,) = load_results(results)
    assert row.agent == OneCallConfig().version and row.solved and row.turns == 1


def test_demo_recordings_ship_inside_the_package() -> None:
    import faultfinder  # noqa: PLC0415
    from faultfinder.cli import agent  # noqa: PLC0415

    assert agent.DEMO_RECORDINGS.is_dir()
    assert agent.DEMO_RECORDINGS.is_relative_to(Path(faultfinder.__file__).parent)


def test_the_demo_replays_from_the_packaged_recordings(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """`faultfinder demo` needs no key: the recorded investigation ships inside the package."""
    assert main(["demo", "--isolation", "process", "--runs", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Status: diagnosed" in out
    assert "not approved" in out  # no terminal to ask in, so the fix is shown but not deployed


def test_eval_reads_the_committed_per_model_store_and_keeps_each_results_files_traces_apart(
    recordings: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without --recordings an evaluation uses recordings/eval/<model>, where the committed packs and replay-check
    are, so it replays what is committed instead of calling the model again; and two results files of one model
    (two agent versions, say) no longer write their traces into one directory."""
    shutil.copytree(recordings, tmp_path / "recordings" / "eval" / AgentConfig().model)
    monkeypatch.chdir(tmp_path)
    for version_dir in ("results-v1.3", "results-v1.3-again"):
        results = Path("evals") / version_dir / "core" / f"{AgentConfig().model}.jsonl"
        args = ["eval", CASE, "--mode", "replay", "--loop-version", "3", "--results", str(results),
                "--isolation", "process"]  # fmt: skip
        assert main(args) == 0
        assert [r.status for r in load_results(results)] == ["diagnosed"]
    traces = sorted(p.relative_to("runs").as_posix() for p in Path("runs").rglob("trace.jsonl"))
    assert traces == [
        f"results-v1.3-again/core/{AgentConfig().model}/{CASE}/trace.jsonl",
        f"results-v1.3/core/{AgentConfig().model}/{CASE}/trace.jsonl",
    ]


def test_approval_with_nothing_to_read_is_a_no_not_a_crash(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Windows reports NUL as a terminal, so input() meets end of file at once; that must read as "not approved"."""
    from faultfinder.cli import agent  # noqa: PLC0415

    def eof(prompt: str = "") -> str:
        raise EOFError

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", eof)
    assert agent._approve("Apply this fix?", assume_yes=False) is False
    assert "not approved" in capsys.readouterr().out


def test_reports_are_written_with_unix_newlines_on_every_os(tmp_path: Path) -> None:
    results = Path(__file__).parents[1] / "evals" / "results-v1.3" / "hard" / "claude-haiku-5-5.jsonl"
    out = tmp_path / "report.md"
    assert main(["report", str(results), "--out", str(out)]) == 0
    assert b"\r" not in out.read_bytes()
