"""The command line end to end, on a recording made with a scripted model (no key, no network)."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import ScriptedProvider, call, reply

from faultfinder.agent.loop import AgentConfig, run_agent
from faultfinder.agent.store import ResponseStore, StoredProvider
from faultfinder.cli import main
from faultfinder.evals import dataset
from faultfinder.evals.runner import load_results
from faultfinder.sandbox.scenario import build
from faultfinder.tracing import RunTracer

CASE = "bundle_discount_keyerror-3"  # a scripted run of this case is recorded below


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
    code = main(["run", CASE, "--mode", "replay", "--recordings", str(recordings), "--yes",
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
    main(["run", CASE, "--mode", "replay", "--recordings", str(recordings), "--isolation", "process",
          "--runs", str(tmp_path)])  # fmt: skip
    out = capsys.readouterr().out
    assert "not approved" in out
    assert "RESOLVED" not in out


def test_eval_then_report(recordings: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    results = tmp_path / "results.jsonl"
    args = ["eval", CASE, "--mode", "replay", "--recordings", str(recordings), "--results", str(results),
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
    args = ["eval", CASE, "--mode", "replay", "--recordings", str(recordings), "--results", str(results),
            "--isolation", "process", "--runs", str(tmp_path / "runs"), "--repeats", "2", "--jobs", "2"]  # fmt: skip
    assert main(args) == 0
    rows = sorted(load_results(results), key=lambda r: r.sample)
    assert [(r.sample, r.status) for r in rows] == [(0, "diagnosed"), (1, "model_error")]  # sample 1 was never recorded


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
        main(["run", CASE, "--mode", "replay", "--recordings", str(recordings), "--yes", "--runs", str(tmp_path)])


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
