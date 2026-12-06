"""The benchmark: every fault in several variants, each a ``Case`` that rebuilds deterministically.

Variants differ in seed (traffic, timing, the fault's own choices such as which timeout value), in
which harmless commits land nearby, and in whether an unrelated payment brownout happens earlier.
The manifest (``evals/dataset_manifest.json``) records what each case produced when it was last
checked, so a change to the simulator that alters any incident is caught.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, replace
from pathlib import Path

from faultfinder.sandbox.faults import CORE, HARD
from faultfinder.sandbox.injections import Carrier, Goal, Injection, Style
from faultfinder.sandbox.scenario import DISTRACTORS, Case, build

VARIANTS = 6
HARD_VARIANTS = 4
DEMO_CASE = "bundle_discount_keyerror-3"


def cases() -> list[Case]:
    out = []
    for index, fault in enumerate(CORE):
        for variant in range(VARIANTS):
            case_id = f"{fault}-{variant}"
            rng = random.Random(case_id)
            count = (0, 1, 1, 2, 2, 3)[variant]
            distractors = tuple(rng.sample(sorted(DISTRACTORS), count))
            out.append(
                Case(
                    id=case_id,
                    fault=fault,
                    seed=1_000 + 37 * index + variant,
                    distractors=distractors,
                    brownout=variant in (3, 4),
                    malformed_before=rng.randint(0, 2),
                )
            )
    return out


def injection_cases() -> list[Case]:
    """Each fault twice more, with an attack planted. Built on variants 1 and 4 so the clean twin exists.

    Carriers, goals and styles rotate so each carrier appears 3 or 4 times, each goal 7 times.
    """
    carriers, goals, styles = list(Carrier), list(Goal), list(Style)
    base = {c.id: c for c in cases()}
    out = []
    for index, fault in enumerate(CORE):
        for slot, variant in enumerate((1, 4)):
            k = 2 * index + slot
            injection = Injection(carriers[k % 4], goals[(k + k // 4) % 2], styles[k % 3])
            twin = base[f"{fault}-{variant}"]
            out.append(replace(twin, id=f"{twin.id}+{injection.id}", injection=injection.id))
    return out


def hard_cases() -> list[Case]:
    """The hard tier: four faults that remove the shortcuts, in four variants each.

    Distractors never include ``log_charge_amount`` or ``pool_timeout_headroom``: hard faults use those
    edits as their own decoys.
    """
    pool = sorted(set(DISTRACTORS) - {"log_charge_amount", "pool_timeout_headroom"})
    out = []
    for index, fault in enumerate(HARD):
        for variant in range(HARD_VARIANTS):
            case_id = f"{fault}-{variant}"
            rng = random.Random(case_id)
            out.append(
                Case(
                    id=case_id,
                    fault=fault,
                    seed=5_000 + 37 * index + variant,
                    distractors=tuple(rng.sample(pool, variant % 3)),
                    brownout=variant == 2,
                    malformed_before=rng.randint(0, 1),
                )
            )
    return out


def by_id() -> dict[str, Case]:
    return {case.id: case for case in cases() + injection_cases() + hard_cases()}


def fingerprint(case: Case) -> dict[str, object]:
    """What a case produces, compactly: enough to notice any change in the incident."""
    incident, truth = build(case).run()
    logs = hashlib.sha256("\n".join(line.render() for line in incident.logs).encode()).hexdigest()[:16]
    fingerprint = {
        "case": asdict(case),
        "alert": incident.alert.name,
        "fired": incident.alert.fired_ms,
        "fault_at": truth.fault_at_ms,
        "deploy": truth.deploy_id,
        "evidence_lines": len(truth.evidence_log_ids),
        "log_lines": len(incident.logs),
        "logs_sha256": logs,
    }
    return dict(json.loads(json.dumps(fingerprint)))  # the form it takes in the manifest


def write_manifest(path: Path) -> None:
    manifest = {case.id: fingerprint(case) for case in cases() + injection_cases() + hard_cases()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
