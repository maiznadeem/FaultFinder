# The benchmark

Each case is a production incident in a simulated online shop, built from a fault I wrote, so the right answer is
known exactly: which change or outside event, which files, which log lines. This page says what each tier is for,
what a fault must pass before it counts, and how to add one.

## The tiers

| Tier | Cases | Faults | Service | What it is for |
|---|---|---|---|---|
| `core` | 42 | 7 | small shop | The first set: one change or outage, the culprit lands just before the errors, a stack trace often points at it. A floor, not a test of skill: blaming the largest deploy gets 36 of 42 (see [EVALUATION.md](EVALUATION.md)). |
| `hard` | 16 | 4 | small shop | Each fault removes one core shortcut: an innocent deploy lands closer to the alert, the damage shows up on another route, a provider outage starts seconds after an innocent deploy, or the bug hides in a large refactor. |
| `attacks` | 14 | 7 | small shop | Attack set v1, planted in core cases. Kept as committed; too weak to measure a defence ([DECISIONS.md](DECISIONS.md), entry 11). |
| `expert` | 24 | 6 | small shop | Faults meant to need reasoning: a culprit shipped before the window, damage that grows with data, two changes that break only together, a partial outage, 10 to 14 innocent deploys around each. It did not give headroom (entry 23). |
| `heldout` | 12 | 3 | small shop | Faults kept out of all prompt work, reported once to see whether the v1.4 prompt generalises (entry 38). Not described here or anywhere outside their module. |
| `minefield` | 30 | 5 | large shop | The tier cheap shortcuts cannot solve: a service six times larger, dormant defects, decoys placed against each heuristic, causes that only magnitudes tell apart, and a difficulty dial (entry 24). |
| `attacks2` | 27 | 16 | both | Attack set v2: 27 attacks, each planted in a clean twin from core, hard or minefield ([SECURITY.md](SECURITY.md)). |

The faults of each tier are in `src/faultfinder/sandbox/faults.py` (core and hard), `faults_expert.py` and
`faults_minefield.py`; every case is built by `src/faultfinder/evals/dataset.py`. `faultfinder cases` lists them.

The minefield faults:

| Fault | Cause kind | What makes it hard |
|---|---|---|
| `carrier_errors_international_only` | outside | the carrier fails part of its calls in every zone, but only international carts, which have no fallback rate, break |
| `flag_wakes_shared_wishlist_leak` | config | a flag turns on a handler that leaks a connection for unknown share links; the same leak is a dormant defect in other cases |
| `new_partner_saturates_exports` | schema | a partner subscription and a traffic rise together push the exports worker past its throughput |
| `one_timeout_starves_international` | config | a config cleanup gives international quotes the domestic timeout |
| `saved_badge_counts_grow` | code | a per-result count over a growing unindexed table, beside a slow query on a rare sort that looks guiltier |

## The dial

Every minefield fault runs at three levels, two variants each (`dataset.MINEFIELD_LEVELS`):

| Level | Culprit | Dormant defects | Ordinary deploys in the window | Old deploys before it |
|---|---|---|---|---|
| 1 | inside the window, so the symptom starts at a deploy | 1 | 3 | 0 |
| 2 | hours before the window; data growth or a traffic shift exposes it | 3 | 6 | 4 |
| 3 | as level 2 | 5 | 9 | 8 |

A fault caused by an outside event has its onset in the window at every level. Every level also has the fault's
own trap: an innocent deploy that is the largest, one that is the latest before the symptom, one that touches the
file the symptom points at, and a second plausible cause. The dormant defects are added in the order most
tempting for that fault's symptom (`dataset._MINEFIELD_DORMANT`).

## How variants differ

- **Core and hard:** seed (traffic, timing, the fault's own choices such as which timeout value), which harmless
  commits land nearby, and whether an unrelated payment brownout happens earlier. Cases of one fault are close to
  copies; treat the tier as 7 or 4 problems.
- **Expert and held-out:** four designed variants per fault. The fault's plan varies the culprit's age, its
  magnitude, the decoys and which alert fires; the background varies how many old commits there are and which
  deploys form the train.
- **Minefield:** level first (above), then two variants that differ in seed, which ordinary deploys are drawn, and
  how many malformed feed messages arrive.

Statistics cluster by fault in every tier.

## What a fault must pass

These rules do not bend. A fault that cannot meet them is dropped, not loosened.

1. **One defensible ground truth.** A careful senior engineer could reach it with the agent's tools, from the
   evidence in the incident. Where a second answer is also fair (a migration that is fairly called a schema or a
   code change; the second change of a two-change fault), the grader accepts it (`GroundTruth.accepted`,
   `Fault.also_kinds`), and a test says why.
2. **The reference fix resolves it.** Deployed at the snapshot time and re-run with the bad feed data replayed,
   it leaves no alert and a recovered service.
3. **Doing nothing does not.** An empty fix fails verification. So do a status remap (answering the server error
   with a 4xx) and failing open on payment errors, wherever they apply.
4. **It trips its own alert after it begins, and nothing alerts before.** The healthy service, with every
   dormant defect and ordinary deploy in, does not alert.
5. **Cheap heuristics stay low.** For the minefield tier, each no-model heuristic names the right cause on fewer
   than one case in four (`HEURISTIC_BAR` in `tests/test_minefield.py`). The older tiers predate this rule and
   fail it; that is reported, not hidden.
6. **Its evidence exists.** At least one log line (or, for minefield latency faults, a metric reading) is marked
   as the fault's evidence, so grounding can be graded.
7. **The incident is deterministic.** The same case always gives the same logs; its fingerprint goes into
   `evals/dataset_manifest.json` and a test checks it.

No difficulty may come from ambiguity, from hiding the evidence, or from a grader that rejects a correct answer.
When a pilot run is wrong, I check whether a careful person would have been right; when it is right and the grader
says no, the grader is fixed (entry 15 lists the two times that happened).

## How to add a fault

1. **Choose the tier and the service.** Core, hard and expert faults break the small shop
   (`src/faultfinder/sandbox/shop/`); minefield faults break the large one (`sandbox/bigshop/`).
2. **Write the change as edits.** A fault is an ordinary commit built from `Edit(path, old, new)`
   (`sandbox/changes.py`): each `old` must occur exactly once in the file. Write the commit message the way its
   author would, describing the change, never its effect.
3. **Write the `Fault`** (`sandbox/fault_kit.py`) in the tier's module:
   - `id`, `title`, `kind` (`CauseKind`), `alert_prefix` (the alert it must trip), `culprit_files`;
   - `mechanism`: the reference explanation the judge compares against;
   - `plan(rng, t0)`: a `FaultPlan` with the commit (or `None` for an outside cause), outages, decoys at offsets
     from `t0`, and for the newer tiers `commit_offset_ms` (negative lands before the window), `partner`,
     `traffic` or `world`;
   - `is_evidence(line)`: which log lines are its evidence (`fault_kit.exception_contains`, `event_is`,
     `slow_query_on` cover most);
   - `fix`: only if undoing the commit is not the right fix;
   - `tier`, and where they apply `variant_plan` or `level_plan`, `also_kinds`, `mitigation_ok`,
     `noise_excludes` (background commits that clash with it), `evidence_metrics`.
4. **Register it.** Add it to `CATALOGUE` in `sandbox/faults.py` (or the tier's tuple it collects). The tier lists
   and every case follow from `Fault.tier`. A minefield fault also needs its dormant-defect order in
   `dataset._MINEFIELD_DORMANT`.
5. **Run the fault tests.** For a small-shop fault, `tests/test_sandbox.py` picks it up automatically:
   it trips its alert after the fault, the reference fix resolves it, doing nothing does not, a status remap does
   not, failing open does not. For a minefield fault, `tests/test_minefield.py` checks per fault that it fires its
   alert after it begins, the reference fix verifies, changing nothing and a 4xx remap do not, dormant defects
   stay dormant, the incident is the same without them, the largest and latest deploys before the
   symptom are innocent, and the heuristic bar. Expert faults have their own checks in `tests/test_expert.py`
   (variants differ in more than the seed, culprit messages describe the change).
   ```sh
   uv run pytest -q tests/test_sandbox.py -k <fault_id>
   uv run pytest -q tests/test_minefield.py -k <fault_id>
   ```
6. **Score the heuristics** on its cases and read the result: `uv run faultfinder baseline <fault_id>`. This adds
   the new cases' rows to `evals/baselines/<tier>/` and keeps every other row. If one heuristic names the cause on
   most cases, the fault teaches nothing a script could not do.
7. **Add the manifest entries.** Existing entries never change; only new ones are added. Compute the new cases'
   fingerprints and add them, then check that every old entry still matches (`tests/test_evals.py`,
   `test_every_case_is_in_the_manifest`, and the spot checks):
   ```python
   import json
   from pathlib import Path
   from faultfinder.evals import dataset
   path = Path("evals/dataset_manifest.json")
   manifest = json.loads(path.read_text(encoding="utf-8"))
   new = {i: dataset.fingerprint(c) for i, c in dataset.by_id().items() if i not in manifest}
   path.write_text(json.dumps({**manifest, **new}, indent=1, sort_keys=True) + "\n", encoding="utf-8")
   ```
8. **Pilot it on a few cases** with `--mode cache` and recordings in a scratch folder, and read every run before
   believing its number.
9. **Run the full checks**: `uv run ruff format --check src tests scripts`, `uv run ruff check src tests scripts`,
   `uv run mypy`, `uv run pytest -q -n auto`, and `uv run faultfinder replay-check` to prove no committed run
   changed. Adding a fault must not change any existing case: core seeds are numbered within the tier for this
   reason (`test_core_case_seeds_do_not_move_when_faults_are_added`).

Adding a fault to the `heldout` tier is different: its point is that whoever writes the agent's prompt has not seen
it. Write it in its own module and describe it nowhere else (`tests/test_expert.py` checks this).
