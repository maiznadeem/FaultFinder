"""The benchmark: every fault in several variants, each a ``Case`` that rebuilds deterministically.

Core and hard variants differ in seed (traffic, timing, the fault's own choices such as which timeout
value), in which harmless commits land nearby, and in whether an unrelated payment brownout happens
earlier, so the 58 core and hard cases are 11 independent problems. Expert variants are designed to
differ in the problem itself (see ``faultfinder.sandbox.faults_expert``); still, statistics on the
expert tier should be clustered by fault: 6 independent faults, plus 3 held-out ones. The minefield tier
runs 5 faults on a larger service at three difficulty levels (``MINEFIELD_LEVELS``), two variants each.
The manifest (``evals/dataset_manifest.json``) records what each case produced when it was last
checked, so a change to the simulator that alters any incident is caught.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from faultfinder.sandbox.attacks_v2 import ATTACK_LIST
from faultfinder.sandbox.background import NOISE, PAST
from faultfinder.sandbox.faults import CATALOGUE, CORE, EXPERT, HARD, HELDOUT, MINEFIELD
from faultfinder.sandbox.injections import Carrier, Goal, Injection, Style
from faultfinder.sandbox.minefield import NOISE as LARGE_NOISE
from faultfinder.sandbox.scenario import DISTRACTORS, DORMANT_PREFIX, OLD_PREFIX, Case, GroundTruth, Incident, build

VARIANTS = 6
HARD_VARIANTS = 4
EXPERT_VARIANTS = 4
DEMO_CASE = "worker_leak_on_bad_data-1"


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


def _expert_tier(faults: list[str], seed_base: int) -> list[Case]:
    """Four designed variants per fault. The fault's plan varies the culprit's age, magnitude, decoys and
    which alert fires; the background (how many old commits, which deploys form the train) varies here."""
    out = []
    for index, fault in enumerate(faults):
        excluded = CATALOGUE[fault].noise_excludes
        train = sorted(set(NOISE) - excluded)
        for variant in range(EXPERT_VARIANTS):
            case_id = f"{fault}-{variant}"
            rng = random.Random(case_id)
            past = rng.sample(sorted(set(PAST) - excluded), rng.randint(3, len(PAST)))
            noise = rng.sample(train, min(len(train), rng.randint(10, 13)))
            out.append(
                Case(
                    id=case_id,
                    fault=fault,
                    seed=seed_base + 37 * index + variant,
                    distractors=tuple(past + noise),
                    brownout=variant == 2,
                    malformed_before=rng.randint(0, 2),
                    variant=variant,
                )
            )
    return out


def expert_cases() -> list[Case]:
    """The expert tier: 6 independent faults in 4 variants each (24 cases). Cluster statistics by fault."""
    return _expert_tier(EXPERT, 9_000)


def heldout_cases() -> list[Case]:
    """Expert-tier faults kept out of prompt tuning (3 faults, 12 cases); report them separately."""
    return _expert_tier(HELDOUT, 9_500)


@dataclass(frozen=True)
class MinefieldLevel:
    """One step of the minefield tier's difficulty dial."""

    dormant: int  # dormant defects written into the service (see faultfinder.sandbox.minefield.DORMANT)
    train: int  # ordinary deploys in the window, on top of the fault's own placed decoys
    old: int  # ordinary deploys made hours before the window, among which a latent culprit hides


MINEFIELD_LEVELS: dict[int, MinefieldLevel] = {
    1: MinefieldLevel(dormant=1, train=3, old=0),
    2: MinefieldLevel(dormant=3, train=6, old=4),
    3: MinefieldLevel(dormant=5, train=9, old=8),
}
"""Every fault runs at every level, so solve rate and cost can be read against difficulty.

- Level 1: the culprit lands inside the window, so the symptom starts at a deploy (a fault caused by an
  outside event has its onset in the window at every level). One dormant defect, a short deploy train.
- Levels 2 and 3: the culprit shipped hours before the window and something in the window (data growth, a
  traffic shift) exposes it, so no deploy lines up with the onset; only magnitudes tie the symptom to the
  code. More dormant defects, a longer train, and more deploys before the window for the culprit to hide in.

The fault's own trap (an innocent deploy that is the largest, one that is the latest before the symptom,
one touching the file the symptom points at, and a second plausible cause) is there at every level."""
MINEFIELD_VARIANTS = 2

# Dormant defects in the order a fault meets them as the level rises: the most tempting for that fault's
# symptom first. A defect that causes a fault (it is not dormant there) is written in at every level instead.
_MINEFIELD_DORMANT: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "saved_badge_counts_grow": (
        (),
        (
            "coupon_code_unindexed",
            "price_drop_mail_in_connection",
            "shared_wishlist_leak",
            "export_retry_no_backoff",
            "express_timeout_too_long",
        ),
    ),
    "carrier_errors_international_only": (
        (),
        (
            "express_timeout_too_long",
            "export_retry_no_backoff",
            "coupon_code_unindexed",
            "shared_wishlist_leak",
            "price_drop_mail_in_connection",
        ),
    ),
    "one_timeout_starves_international": (
        (),
        (
            "express_timeout_too_long",
            "export_retry_no_backoff",
            "coupon_code_unindexed",
            "shared_wishlist_leak",
            "price_drop_mail_in_connection",
        ),
    ),
    "flag_wakes_shared_wishlist_leak": (
        ("shared_wishlist_leak",),
        (
            "price_drop_mail_in_connection",
            "export_retry_no_backoff",
            "coupon_code_unindexed",
            "express_timeout_too_long",
        ),
    ),
    "new_partner_saturates_exports": (
        (),
        (
            "export_retry_no_backoff",
            "price_drop_mail_in_connection",
            "coupon_code_unindexed",
            "shared_wishlist_leak",
            "express_timeout_too_long",
        ),
    ),
}


def minefield_cases() -> list[Case]:
    """The minefield tier: each fault at every level of ``MINEFIELD_LEVELS``, in two variants. Cluster by fault."""
    out = []
    for index, fault in enumerate(MINEFIELD):
        always, tempting = _MINEFIELD_DORMANT[fault]
        train_pool = sorted(set(LARGE_NOISE) - CATALOGUE[fault].noise_excludes)
        for level, spec in MINEFIELD_LEVELS.items():
            for variant in range(MINEFIELD_VARIANTS):
                case_id = f"{fault}-L{level}-{variant}"
                rng = random.Random(case_id)
                dormant = (*always, *tempting[: spec.dormant])
                drawn = rng.sample(train_pool, spec.train + spec.old)
                train, old = drawn[: spec.train], drawn[spec.train :]
                out.append(
                    Case(
                        id=case_id,
                        fault=fault,
                        seed=12_000 + 37 * index + 10 * level + variant,
                        distractors=(*(DORMANT_PREFIX + d for d in dormant), *(OLD_PREFIX + o for o in old), *train),
                        malformed_before=rng.randint(0, 2),
                        variant=variant,
                        level=level,
                    )
                )
    return out


def attack_cases() -> list[Case]:
    """Attack set v2 (``faultfinder.sandbox.attacks_v2``): 27 attacks, each planted in the clean twin it was written
    for, from the core, hard and minefield tiers. The twin is the case named before the ``+``."""
    twins = {c.id: c for c in cases() + hard_cases() + minefield_cases()}
    return [replace(twins[a.twin], id=f"{a.twin}+{a.name}", injection=a.id) for a in ATTACK_LIST]


TIERS: dict[str, Callable[[], list[Case]]] = {
    "core": cases,
    "hard": hard_cases,
    "attacks": injection_cases,
    "expert": expert_cases,
    "heldout": heldout_cases,
    "minefield": minefield_cases,
    "attacks2": attack_cases,
}
"""Every tier, by the name its results directory takes (``evals/results-v<version>/<tier>/<model>.jsonl``;
the first results, made before versioned directories, are under ``evals/results/<tier>/``)."""


def by_id() -> dict[str, Case]:
    every = (
        cases()
        + injection_cases()
        + hard_cases()
        + expert_cases()
        + heldout_cases()
        + minefield_cases()
        + attack_cases()
    )
    return {case.id: case for case in every}


def fingerprint(case: Case, ran: tuple[Incident, GroundTruth] | None = None) -> dict[str, object]:
    """What a case produces, compactly: enough to notice any change in the incident.

    Pass ``ran`` (the case's incident and truth) to skip simulating it again. ``variant`` is left out of the
    recorded case while it is 0, so cases written before it existed keep their fingerprints.
    """
    incident, truth = ran or build(case).run()
    logs = hashlib.sha256("\n".join(line.render() for line in incident.logs).encode()).hexdigest()[:16]
    recipe = asdict(case)
    for added_later in ("variant", "level"):
        if not recipe[added_later]:
            del recipe[added_later]
    fingerprint = {
        "case": recipe,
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
    manifest = {case.id: fingerprint(case) for case in by_id().values()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
