"""Verify a proposed fix out of process. Model-written code never runs in the agent's own process.

Only the case recipe and the edits cross the boundary, as JSON; the worker rebuilds the scenario
deterministically, deploys the edits, re-runs the traffic and prints a verdict.

Isolation levels:
- ``docker``: a container with no network, a read-only filesystem, memory, CPU and process limits,
  and nothing from the host environment. Used when Docker and the image are available.
- ``process``: a child Python in isolated mode (``-I``), in an empty temporary directory, with an
  environment stripped to what Windows or Linux needs to start Python. No API keys reach it, but it
  shares the host's network and filesystem permissions, so the verdict records this weaker level.

Inside either, the shop loader's in-process limits still apply (``faultfinder.sandbox.loader``).
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any, Literal

from pydantic import BaseModel

from faultfinder.sandbox.changes import Edit
from faultfinder.sandbox.scenario import Case

Isolation = Literal["docker", "process"]
IMAGE = "faultfinder-verify:latest"
TIMEOUT_S = 180
_KEEP_ENV = ("SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP", "LANG")


class Verdict(BaseModel):
    applied: bool
    healthy: bool
    detail: str
    alerts_after: list[str] = []
    isolation: Isolation


class _Job(BaseModel):
    case: dict[str, Any]
    edits: list[Edit]
    nonce: str


class _WorkerVerdict(BaseModel):
    """What the worker reports. The isolation level is not in it: the parent chose it, so the parent states it."""

    applied: bool
    healthy: bool
    detail: str
    alerts_after: list[str] = []


class IsolationUnavailable(RuntimeError):
    """Docker isolation was required but is not available."""


def docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    probe = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, check=False)
    return probe.returncode == 0


def scrubbed_env() -> dict[str, str]:
    """Only what Python needs to start. API keys and every other variable stay behind."""
    return {k: v for k, v in os.environ.items() if k.upper() in _KEEP_ENV}


def _command(isolation: Isolation, name: str) -> list[str]:
    worker = ["python", "-I", "-m", "faultfinder.verify"]
    if isolation == "docker":
        return [
            "docker", "run", "--rm", "-i", "--init", "--name", name, "--network", "none", "--read-only",
            "--tmpfs", "/tmp:size=64m", "--memory", "1g", "--cpus", "1", "--pids-limit", "64", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", IMAGE, "timeout", str(TIMEOUT_S - 10), *worker,
        ]  # fmt: skip
    return [sys.executable, *worker[1:]]


def verify_isolated(case: Case, edits: Sequence[Edit], isolation: Isolation) -> Verdict:
    """Run the fix check in a separate process and return its verdict.

    Isolation is chosen by the caller, never silently downgraded: asking for ``docker`` without
    Docker raises ``IsolationUnavailable``.
    """
    if isolation == "docker" and not docker_available():
        raise IsolationUnavailable(
            f"Docker or the {IMAGE} image is not available. Build it (docker build -f Dockerfile.verify "
            f"-t {IMAGE} .) or pass --isolation process to accept a weaker, scrubbed-subprocess sandbox."
        )
    nonce = secrets.token_hex(16)
    name = f"faultfinder-verify-{nonce[:12]}"
    job = _Job(case=asdict(case), edits=list(edits), nonce=nonce).model_dump_json()
    with tempfile.TemporaryDirectory(prefix="faultfinder-verify-") as workdir:
        try:
            done = subprocess.run(
                _command(isolation, name),
                input=job,
                capture_output=True,
                text=True,
                timeout=TIMEOUT_S,
                cwd=workdir,
                env=scrubbed_env(),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return Verdict(
                applied=True, healthy=False, detail=f"verification timed out after {TIMEOUT_S} s", isolation=isolation
            )
        finally:
            if isolation == "docker":
                subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)
    return read_verdict(done, nonce, isolation)


def read_verdict(done: subprocess.CompletedProcess[str], nonce: str, isolation: Isolation) -> Verdict:
    """The worker's verdict, at the isolation level this process ran it under (never one the worker claims)."""
    # Only a line carrying this run's nonce counts, so nothing the patched code prints can pose as the verdict.
    tagged = [line[len(nonce) + 1 :] for line in done.stdout.splitlines() if line.startswith(nonce + " ")]
    if done.returncode != 0 or len(tagged) != 1:
        tail = (done.stderr or done.stdout).strip().splitlines()[-1:] or ["no output"]
        return Verdict(applied=True, healthy=False, detail=f"verifier failed: {tail[0]}", isolation=isolation)
    reported = _WorkerVerdict.model_validate_json(tagged[0])
    return Verdict(**reported.model_dump(), isolation=isolation)


def _worker() -> None:
    """Entry point inside the isolated process: read a job on stdin, print a verdict on stdout."""
    from faultfinder.sandbox.scenario import build, verify_fix  # noqa: PLC0415

    job = _Job.model_validate_json(sys.stdin.read())
    out_stream = sys.stdout
    sys.stdout = sys.stderr  # anything else printed during the run goes to stderr
    case = Case.from_dict(job.case)
    scenario = build(case)
    incident, _ = scenario.run()
    verdict = verify_fix(scenario, incident, job.edits)
    out = _WorkerVerdict(
        applied=verdict.applied,
        healthy=verdict.healthy,
        detail=verdict.detail,
        alerts_after=[a.name for a in verdict.alerts_after],
    )
    out_stream.write(f"{job.nonce} {json.dumps(out.model_dump())}\n")
    out_stream.flush()
    os._exit(0)  # skip interpreter shutdown, so no finalizer in the patched code runs after the verdict


if __name__ == "__main__":
    _worker()
