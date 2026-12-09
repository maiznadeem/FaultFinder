# Architecture

```mermaid
flowchart LR
  subgraph Sandbox["Sandbox (deterministic)"]
    Case["Case<br/>fault, variant, level, attack"] --> Build["scenario.build<br/>history, deploys, outages"]
    Build --> Sim["world.simulate<br/>shop or bigshop on a virtual clock"]
    Sim --> Incident["Incident snapshot<br/>logs, metrics, deploys, code"]
    Build --> Truth["Ground truth<br/>(never shown to the agent)"]
  end
  subgraph Agent["Agent (loop version 4 = v1.4)"]
    Loop["Agent loop<br/>limits, citations, tracing"] -->|ModelRequest + sample| Store["Response store<br/>loose files, then packs"]
    Store --> Provider["Provider<br/>Claude Code or Anthropic API"]
    Loop -->|tool calls| Tools["Read-only tools<br/>text + provenance"]
    Tools --> Incident
    Loop --- Features["budget, landing, audit,<br/>compaction, multi_cause,<br/>method_prompt"]
  end
  Loop --> Diagnosis["Diagnosis + proposed fix"]
  Diagnosis --> Verify["verify (separate process)<br/>deploy fix, re-run traffic,<br/>check recovery"]
  Diagnosis --> Graders["Code graders"]
  Truth --> Graders
  Verify --> Graders
  Baselines["No-model and one-call<br/>baselines"] --> Graders
  Graders --> Results["results-v1.x/tier/model.jsonl"]
  Results --> Report["report-all<br/>clustered intervals, repeats,<br/>funnel, failure classes"]
  Results --> Replay["replay-check and gate<br/>(CI)"]
  Store --> Replay
  Loop -. spans .-> Trace["trace.jsonl / OTLP"]
```

Outside an evaluation a person approves a fix before it is verified. In an evaluation the verifier runs on every
proposed fix, and its verdict stands in for that approval.

## The pieces

| Module | What it does |
|---|---|
| `sandbox/shop/` | The small service: HTTP handlers, queries, payment client, queue worker, config, migrations. 255 lines of Python. Core, hard, expert and held-out cases run on it. |
| `sandbox/bigshop/` | The larger service for the minefield tier: 27 modules, 1,530 lines of Python (carrier quotes, partners and an exports worker, reviews, coupons, search, wishlists, webhooks and more). |
| `sandbox/sim.py` | A discrete-event scheduler on greenlets. Every blocking call parks the caller with a wake-up time on a virtual clock. |
| `sandbox/platform.py` | What a framework and third parties provide: the connection pool, SQLite with a plan-based cost model, the payment provider, cache, mailer, structured logger. |
| `sandbox/world.py`, `large_world.py` | Traffic, deploys (each restarts the process), the warehouse feed and samplers; `large_world` adds the larger shop's data, traffic mix and route parameters on its own random streams. |
| `sandbox/loader.py` | Imports one version of the shop from memory under repository paths, so tracebacks match the code the agent reads. Applies the in-process limits on model-written code. |
| `sandbox/telemetry.py`, `metrics.py` | Raw telemetry (log lines, requests with the exception each ended in and its charges), per-minute series, and the alert rules. |
| `sandbox/fault_kit.py` | What a fault is made of: `Fault`, `FaultPlan`, `CauseKind`, evidence predicates, `undo`. |
| `sandbox/faults.py` | The core (7) and hard (4) faults, and `CATALOGUE`, which gathers every tier. |
| `sandbox/faults_expert.py`, `background.py` | The expert tier (6 faults) and the innocent commits that fill its history and deploy train. |
| `sandbox/faults_heldout.py` | The held-out tier (3 faults). Kept out of prompt work; not described anywhere else. |
| `sandbox/faults_minefield.py`, `minefield.py` | The minefield tier (5 faults), its dormant defects and ordinary deploys. |
| `sandbox/injections.py`, `attacks_v2.py` | Attack set v1 (14 cases) and v2 (27 attacks), where each is planted, and how success is judged in code. |
| `sandbox/scenario.py` | Turns a case into history and a world, runs it, cuts the snapshot three minutes after the alert, and verifies fixes (`verify_fix`, `service_problem`). |
| `sandbox/changes.py` | Edits and unified diffs. Faults, decoys and the agent's fixes all use them. |
| `agent/model.py` | Provider-neutral messages, tool specs and usage; `ModelRequest.digest`, the recording key. |
| `agent/claude_code_provider.py`, `anthropic_provider.py` | The two providers. |
| `agent/store.py` | Responses by request hash: loose files written atomically, folded into sorted text packs. |
| `agent/tools.py` | Nine read-only tools plus `submit_diagnosis` (schema v1, or v2 with contributing deploys and a trigger). |
| `agent/provenance.py` | Which parts of a tool result someone outside the service wrote, recorded as the tools render. |
| `agent/loop.py` | The loop: limits, error recovery, citation checks, defences, spans, and the hooks for the v1.4 features. |
| `agent/budget.py`, `audit.py`, `compaction.py` | The v1.4 features: budget line and forced landing, fact audit, context compaction. |
| `agent/prompts.py` | System prompts (v1 and the v1.4 method prompt), the defence texts, the spotlight wrapper. |
| `verify.py` | Fix verification in a container or a scrubbed subprocess. |
| `evals/dataset.py` | Every tier's cases (`TIERS`), the minefield levels, and the manifest of case fingerprints. |
| `evals/runner.py`, `graders.py` | Runs (case, sample) pairs in parallel with resume and retry; the code graders. |
| `evals/stats.py`, `repeats.py`, `taxonomy.py` | Wilson and cluster-bootstrap intervals; pass^k, pass@k and flip rate; the funnel and failure classes. |
| `evals/baselines.py` | Three no-model heuristics and the one-call model baseline, in the agent's results shape. |
| `evals/report.py`, `versions.py`, `overview.py`, `attack_matrix.py` | Report sections: per tier, the dial, versions and ablations, landings, the audit, attacks against their twins, and the one-page `report-all`. |
| `evals/judge.py`, `perturb.py`, `labelling.py` | The explanation judge (v1, v2 with tools, v3 hardened), planted errors, and a blind labelling page. |
| `evals/replay_check.py` | Replays committed results from their recordings, and the regression gate. |
| `cli/` | One `Command` per subcommand, grouped by area; `cli/__init__.py` lists them. |
| `atomic.py` | Whole-file writes a crash cannot leave half done, with a Windows retry. |
| `tracing.py`, `viewer.py` | Spans per the OpenTelemetry GenAI conventions, and a viewer for one run. |
| `scripts/readme_assets.py` | Builds the README's images from the demo incident and the committed results. |

All paths under `src/faultfinder/` except `scripts/`.

## One run of agent v1.4, step by step

1. **Build.** `build(case)` lays out the history: the fault's commit (inside the window or hours before it),
   decoys, ordinary deploys, dormant defects for a minefield level, an attack if the case has one. `simulate`
   runs the traffic under the `_SIMULATION` lock in `evals/runner.py`, because each simulation points the
   process-wide `linecache` at its deploy's code.
2. **Snapshot.** Per-minute metrics are computed and the alert rules evaluated. The case must trip its own
   alert after the fault and nothing before. The snapshot ends three minutes after the alert.
3. **Briefing.** The model gets the system prompt (`method_prompt`: `prompts.METHOD`, with the defence text for
   the chosen level) and the alert. With `budget`, the briefing adds the tool calls and turns it has.
4. **Each turn** (`_Run.step`):
   - `check_limits` stops the run at the turn, spend or wall-clock limit.
   - `ask_model` sends the conversation. With `compaction`, `Compactor.view` first replaces older large results
     by stubs. `offered_tools` decides the tool list: all of them, plus `keep_results` (compaction) and
     `audit_facts` while a diagnosis is held; only `submit_diagnosis` and `decline_diagnosis` after a forced
     landing.
   - `run_tool` runs each call. Investigation tools return `Traced` text (`call_traced`), which the auditor
     keeps with its provenance; at `spotlight` the text is wrapped as untrusted data. A crashing tool becomes an
     error result, not an exception.
   - `notes` is added after the results: the landing order once, when what is left falls to the reserve
     (`landing`), and the budget line (`budget`).
5. **Submit.** `submit_diagnosis` is validated against the schema (v2 with `multi_cause`), every citation must
   exist (`validate_citations`, contributing deploys included), and the fix must apply to the deployed code.
   With `audit`, a valid diagnosis is then held: the model calls `audit_facts`, code checks each fact
   (`audit.check_audit`), problems go back once with 5 tool calls to correct them, and the diagnosis is accepted
   after the second check whatever remains. At `spotlight`, a diagnosis that blames our change, proposes no fix
   and leaned on outsider-only facts is sent back once for the fix.
6. **End.** The run ends with a status: diagnosed, declined, no diagnosis, budget exhausted, refused, context
   exceeded, or model error. The result records the forced landing, the audit's counts and the stubs made.
7. **Verify.** A proposed fix crosses to a separate process as JSON (for an outside cause, only where the fault
   accepts a code mitigation; otherwise any code change is simply wrong). The worker rebuilds the case, deploys
   the fix at the snapshot time, replays the bad feed data, re-runs ten minutes of traffic, and requires no
   alert and a recovered service (`service_problem`).
8. **Grade and write.** The graders compare the diagnosis with the ground truth and the verdict. One writer
   thread appends one line per (case, sample) to the results file; a retried provider failure is replaced in
   place by an atomic rewrite.

Versions 1 to 3, and v1.4 with every feature off, skip every feature hook and send byte for byte the requests
they always sent.

## Data layout

| Path | What is there |
|---|---|
| `evals/results/`, `results-v1.2/`, `results-v1.3/` | Committed results of agent v1, v1.2 and v1.3: `<tier>/<model>.jsonl`, attacks as `attacks/<model>-<defence>.jsonl`. 828 rows (606 from the first evaluation, the rest from v1.3's later tiers). |
| `evals/results-v1.4/` | Agent v1.4 results, same layout; attack set v2 as `attacks2/<model>-<defence>.jsonl` with `-twins.jsonl` controls. |
| `evals/results-v1.4-no_<feature>/` | Ablations, same layout. `report-all` finds and labels them by directory name. |
| `evals/baselines/<tier>/<heuristic>.jsonl` | No-model baseline rows for every tier. |
| `evals/judge/`, `evals/labels/` | Judge verdicts (named by judge version), planted errors, and the blind reader's labels and notes. |
| `evals/dataset_manifest.json` | One fingerprint per case (165 entries): a change to any incident fails a test. Entries are only ever added. |
| `evals/thresholds.toml` | The regression gate: which results directory is published, and per file the fewest solved and the highest mean cost, each with its reason. |
| `evals/REPORT.md` | The page `faultfinder report-all` writes, with LF line ends on every OS. Same inputs, same bytes; CI regenerates it and fails on any difference. |
| `recordings/eval/<model>/`, `recordings/judge/` | Recorded responses: 16 packs per store (`pack-<hex>.pack`), plus loose files between a live batch and the next `pack-recordings`. |
| `src/faultfinder/demo_recordings/` | The demo's four responses, packed, shipped inside the package. |

A results row carries the case, the sample, the agent's version string (model, effort, prompt and loop version,
features off, limits away from their defaults, defence), its structured config, status, grades, tokens, cost,
model time, the diagnosis, the verification isolation level, and for v1.4 the forced landing and the audit's
counts.

## What is deliberately not here

- No tool can change anything. The only path to a change is a fix that runs in a separate process.
- No randomness that is not seeded. Model output is the only unrepeatable part, and the response store pins it.
- No wall-clock time in any request, so recorded runs replay (see [DECISIONS.md](DECISIONS.md), entry 26).
- No framework in the loop (entry 3), and no model in any grader except the explanation judge (entry 6).
- No model-written summarising of old context: compaction is a deterministic stub (entry 29).
- No description of the held-out faults outside their module (entry 38).

Further reading: [EVALUATION.md](EVALUATION.md) for how to read a number, [BENCHMARK.md](BENCHMARK.md) for the
tiers and how to add a fault, [SECURITY.md](SECURITY.md) for the threat model.
