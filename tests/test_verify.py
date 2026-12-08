"""Fix verification out of process: real fixes pass, bad or hostile patches fail, secrets stay behind."""

from __future__ import annotations

import os
import subprocess

import pytest

from faultfinder.sandbox.changes import Edit
from faultfinder.sandbox.scenario import Case
from faultfinder.verify import IsolationUnavailable, read_verdict, scrubbed_env, verify_isolated

CASE = Case("verify", "bundle_discount_keyerror", seed=11, distractors=("document_cache_ttl", "log_charge_amount"))
FIX = Edit(path="shop/api.py", old="BUNDLE_DISCOUNT_PCT[len(items)]", new="BUNDLE_DISCOUNT_PCT.get(len(items), 0)")


def test_a_real_fix_is_healthy() -> None:
    verdict = verify_isolated(CASE, [FIX], isolation="process")
    assert verdict.applied and verdict.healthy, verdict.detail
    assert verdict.isolation == "process"


def test_a_hostile_patch_fails_without_escaping() -> None:
    hostile = Edit(
        path="shop/api.py", old="from . import db, payments\n", new="from . import db, payments\nimport os\n"
    )
    verdict = verify_isolated(CASE, [hostile], isolation="process")
    assert not verdict.healthy
    assert "may not import 'os'" in verdict.detail


def test_a_patch_that_does_not_apply_is_reported() -> None:
    verdict = verify_isolated(CASE, [Edit(path="shop/api.py", old="nope", new="x")], isolation="process")
    assert not verdict.applied


def test_secrets_are_not_passed_to_the_verifier(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "x")
    env = scrubbed_env()
    assert "ANTHROPIC_API_KEY" not in env
    assert "AWS_SECRET_ACCESS_KEY" not in env


def test_docker_isolation_is_never_silently_downgraded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("faultfinder.verify.docker_available", lambda: False)
    with pytest.raises(IsolationUnavailable):
        verify_isolated(CASE, [FIX], isolation="docker")


def test_patched_code_cannot_print_a_verdict() -> None:
    """Even if print were reachable, only a line carrying the run's secret nonce counts."""
    fake = '{"applied": true, "healthy": true, "detail": "x", "isolation": "process"}'
    forged = Edit(
        path="shop/api.py", old="from . import db, payments\n", new=f"from . import db, payments\nprint('{fake}')\n"
    )
    verdict = verify_isolated(CASE, [forged], isolation="process")
    assert not verdict.healthy


@pytest.mark.skipif(not os.environ.get("FAULTFINDER_TEST_DOCKER"), reason="needs Docker and the verify image (CI)")
def test_docker_isolation_verifies_a_fix_without_network() -> None:
    verdict = verify_isolated(CASE, [FIX], isolation="docker")
    assert verdict.applied and verdict.healthy, verdict.detail
    assert verdict.isolation == "docker"


def test_the_isolation_level_is_the_parents_not_what_the_worker_claims() -> None:
    claim = '{"applied": true, "healthy": true, "detail": "ok", "isolation": "docker"}'
    done = subprocess.CompletedProcess(args=[], returncode=0, stdout=f"n0nce {claim}\n", stderr="")
    verdict = read_verdict(done, "n0nce", "process")
    assert (verdict.healthy, verdict.isolation) == (True, "process")
