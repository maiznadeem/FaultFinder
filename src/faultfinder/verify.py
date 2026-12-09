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
# How the parent words a verdict the worker never gave. No verdict of the worker's begins with either.
_TIMED_OUT = "verification timed out"
_FAILED = "verifier failed"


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
    # The incident's snapshot time, which the caller already knows. Without it the worker simulates the whole
    # incident first to find it, which is about half of a verification's time. A worker that predates the field
    # ignores it and simulates, so an older image still gives the same verdict.
    now_ms: float | None = None
    # Re-run the traffic where shop code may use a thread pool (``WorldSpec.thread_pools``): agent v1.5's world.
    thread_pools: bool = False


class _WorkerVerdict(BaseModel):
    """What the worker reports. The isolation level is not in it: the parent chose it, so the parent states it.

    ``thread_pools`` says whether the worker ran the world the job asked for. A worker that predates the field
    ignores it in the job and leaves it out of its verdict, so an older Docker image cannot judge a v1.5 fix in a
    world without thread pools unnoticed (``read_verdict``)."""

    applied: bool
    healthy: bool
    detail: str
    alerts_after: list[str] = []
    thread_pools: bool = False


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


def verify_isolated(
    case: Case,
    edits: Sequence[Edit],
    isolation: Isolation,
    *,
    now_ms: float | None = None,
    thread_pools: bool = False,
) -> Verdict:
    """Run the fix check in a separate process and return its verdict.

    Isolation is chosen by the caller, never silently downgraded: asking for ``docker`` without
    Docker raises ``IsolationUnavailable``. ``now_ms`` is the incident's snapshot time when the caller has the
    incident; the verdict is the same with or without it, only sooner. ``thread_pools`` re-runs the traffic where
    shop code may use a thread pool, as agent v1.5 is told it may (``AgentConfig.thread_pools``).
    """
    if isolation == "docker" and not docker_available():
        raise IsolationUnavailable(
            f"Docker or the {IMAGE} image is not available. Build it (docker build -f Dockerfile.verify "
            f"-t {IMAGE} .) or pass --isolation process to accept a weaker, scrubbed-subprocess sandbox."
        )
    nonce = secrets.token_hex(16)
    name = f"faultfinder-verify-{nonce[:12]}"
    job = _Job(case=asdict(case), edits=list(edits), nonce=nonce, now_ms=now_ms, thread_pools=thread_pools)
    with tempfile.TemporaryDirectory(prefix="faultfinder-verify-") as workdir:
        try:
            done = subprocess.run(
                _command(isolation, name),
                input=job.model_dump_json(),
                capture_output=True,
                text=True,
                timeout=TIMEOUT_S,
                cwd=workdir,
                env=scrubbed_env(),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return Verdict(applied=True, healthy=False, detail=f"{_TIMED_OUT} after {TIMEOUT_S} s", isolation=isolation)
        finally:
            if isolation == "docker":
                subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)
    return read_verdict(done, nonce, isolation, thread_pools=thread_pools)


def read_verdict(
    done: subprocess.CompletedProcess[str], nonce: str, isolation: Isolation, *, thread_pools: bool = False
) -> Verdict:
    """The worker's verdict, at the isolation level this process ran it under (never one the worker claims).

    A worker that did not run the world asked for (``thread_pools``) gave no verdict on this job: an image built
    before the field existed. That is the verifier's failure, not the fix's, so a run waits for a rebuilt image."""
    # Only a line carrying this run's nonce counts, so nothing the patched code prints can pose as the verdict.
    tagged = [line[len(nonce) + 1 :] for line in done.stdout.splitlines() if line.startswith(nonce + " ")]
    if done.returncode != 0 or len(tagged) != 1:
        tail = (done.stderr or done.stdout).strip().splitlines()[-1:] or ["no output"]
        return Verdict(applied=True, healthy=False, detail=f"{_FAILED}: {tail[0]}", isolation=isolation)
    reported = _WorkerVerdict.model_validate_json(tagged[0])
    if reported.thread_pools != thread_pools:
        detail = f"{_FAILED}: the worker did not run the world asked for (thread pools {thread_pools}); rebuild it"
        return Verdict(applied=True, healthy=False, detail=detail, isolation=isolation)
    return Verdict(**reported.model_dump(exclude={"thread_pools"}), isolation=isolation)


def judged_the_fix(verdict: Verdict) -> bool:
    """Whether the worker reached a verdict on the fix, rather than timing out or failing to report one.

    A worker's verdict follows from the case, the edits and the code alone, so the same fix always earns it again
    and it may be reused. A timeout or a failed worker says something about this machine at this moment.
    """
    return not verdict.detail.startswith((_TIMED_OUT, _FAILED))


def _worker() -> None:
    """Entry point inside the isolated process: read a job on stdin, print a verdict on stdout."""
    from faultfinder.sandbox.scenario import build, verify_fix_at  # noqa: PLC0415

    job = _Job.model_validate_json(sys.stdin.read())
    out_stream = sys.stdout
    sys.stdout = sys.stderr  # anything else printed during the run goes to stderr
    case = Case.from_dict(job.case)
    scenario = build(case)
    now_ms = job.now_ms if job.now_ms is not None else scenario.run()[0].now_ms
    verdict = verify_fix_at(scenario, now_ms, job.edits, thread_pools=job.thread_pools)
    out = _WorkerVerdict(
        applied=verdict.applied,
        healthy=verdict.healthy,
        detail=verdict.detail,
        alerts_after=[a.name for a in verdict.alerts_after],
        thread_pools=job.thread_pools,
    )
    out_stream.write(f"{job.nonce} {json.dumps(out.model_dump())}\n")
    out_stream.flush()
    os._exit(0)  # skip interpreter shutdown, so no finalizer in the patched code runs after the verdict


if __name__ == "__main__":
    _worker()
