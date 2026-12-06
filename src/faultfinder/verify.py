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
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import asdict
from typing import Literal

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
    case: dict[str, object]
    edits: list[Edit]


def docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    probe = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, check=False)
    return probe.returncode == 0


def scrubbed_env() -> dict[str, str]:
    """Only what Python needs to start. API keys and every other variable stay behind."""
    return {k: v for k, v in os.environ.items() if k.upper() in _KEEP_ENV}


def _command(isolation: Isolation) -> list[str]:
    if isolation == "docker":
        return [
            "docker", "run", "--rm", "-i", "--network", "none", "--read-only", "--tmpfs", "/tmp:size=64m",
            "--memory", "1g", "--cpus", "1", "--pids-limit", "64", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", IMAGE, "python", "-I", "-m", "faultfinder.verify",
        ]  # fmt: skip
    return [sys.executable, "-I", "-m", "faultfinder.verify"]


def verify_isolated(case: Case, edits: Sequence[Edit], isolation: Isolation | None = None) -> Verdict:
    """Run the fix check in a separate process and return its verdict."""
    level: Isolation = isolation or ("docker" if docker_available() else "process")
    job = _Job(case=asdict(case), edits=list(edits)).model_dump_json()
    env = scrubbed_env()
    with tempfile.TemporaryDirectory(prefix="faultfinder-verify-") as workdir:
        try:
            done = subprocess.run(
                _command(level),
                input=job,
                capture_output=True,
                text=True,
                timeout=TIMEOUT_S,
                cwd=workdir,
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return Verdict(
                applied=True, healthy=False, detail=f"verification timed out after {TIMEOUT_S} s", isolation=level
            )
    if done.returncode != 0:
        tail = (done.stderr or done.stdout).strip().splitlines()[-1:] or ["no output"]
        return Verdict(applied=True, healthy=False, detail=f"verifier failed: {tail[0]}", isolation=level)
    return Verdict.model_validate_json(done.stdout.strip().splitlines()[-1])


def _worker() -> None:
    """Entry point inside the isolated process: read a job on stdin, print a verdict on stdout."""
    from faultfinder.sandbox.scenario import build, verify_fix  # noqa: PLC0415

    job = _Job.model_validate_json(sys.stdin.read())
    case = Case(**{k: tuple(v) if isinstance(v, list) else v for k, v in job.case.items()})  # type: ignore[arg-type]
    scenario = build(case)
    incident, _ = scenario.run()
    verdict = verify_fix(scenario, incident, job.edits)
    isolation: Isolation = "docker" if os.environ.get("FAULTFINDER_IN_CONTAINER") == "1" else "process"
    out = Verdict(
        applied=verdict.applied,
        healthy=verdict.healthy,
        detail=verdict.detail,
        alerts_after=[a.name for a in verdict.alerts_after],
        isolation=isolation,
    )
    print(json.dumps(out.model_dump()))


if __name__ == "__main__":
    _worker()
