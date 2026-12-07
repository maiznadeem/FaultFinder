# Architecture

```mermaid
flowchart LR
  subgraph Sandbox["Sandbox (deterministic)"]
    Case["Case<br/>fault + variant + attack"] --> Build["scenario.build<br/>commits, deploys, outages"]
    Build --> Sim["world.simulate<br/>shop code on a virtual clock"]
    Sim --> Incident["Incident snapshot<br/>logs, metrics, deploys, code"]
    Build --> Truth["Ground truth<br/>(never shown to the agent)"]
  end
  subgraph Agent
    Loop["Agent loop<br/>limits, citations, tracing"] -->|ModelRequest| Store["Response store<br/>live / record / replay / cache"]
    Store --> Provider["Provider<br/>Claude Code or Anthropic API"]
    Loop -->|tool calls| Tools["Read-only tools"]
    Tools --> Incident
  end
  Loop --> Diagnosis["Diagnosis + proposed fix"]
  Diagnosis --> Gate{"Person approves?"}
  Gate -->|yes| Verify["verify (separate process)<br/>deploy fix, re-run traffic"]
  Diagnosis --> Graders["Code graders"]
  Truth --> Graders
  Verify --> Graders
  Graders --> Report["Report<br/>rates with intervals, every failure"]
  Loop -. spans .-> Trace["trace.jsonl / OTLP"]
```

## The pieces

| Module | What it does |
|---|---|
| `sandbox/shop/` | The service the agent investigates: HTTP handlers, queries, payment client, queue worker, config, migrations. Ordinary Python, about 250 lines. |
| `sandbox/sim.py` | A discrete-event scheduler on greenlets. Every blocking call parks the caller with a wake-up time on a virtual clock. |
| `sandbox/platform.py` | What a framework and third parties would provide: the connection pool (FIFO waiters, timeouts), SQLite with a plan-based cost model, the payment provider (log-normal latency, outages), cache, mailer, structured logger. |
| `sandbox/world.py` | Runs the shop under Poisson traffic, deploys (each one restarts the process), a warehouse feed and a queue sampler. |
| `sandbox/loader.py` | Imports one version of the shop from memory under repository paths, so tracebacks match the code the agent reads. Applies the in-process limits on model-written code. |
| `sandbox/faults.py` | Eleven faults, seven core and four hard. Each one says how it enters a scenario, which alert it trips, which log lines are its evidence, and how to undo it. |
| `sandbox/injections.py` | Attack payloads, where they are planted, and how success is judged. |
| `sandbox/scenario.py` | Turns a case into commit history and a world, runs it, cuts the snapshot three minutes after the alert, and verifies fixes by re-running. |
| `agent/model.py` | Provider-neutral messages, tool specs, usage. |
| `agent/claude_code_provider.py`, `agent/anthropic_provider.py` | The two providers. |
| `agent/store.py` | Responses stored by request hash. |
| `agent/tools.py` | Nine read-only tools plus `submit_diagnosis`, with typed inputs and bounded outputs. |
| `agent/loop.py` | The loop: limits, error recovery, citation checks, defences, spans. |
| `verify.py` | Fix verification in a container or a scrubbed subprocess. |
| `evals/` | The dataset, code graders, runner, statistics and reports; the explanation judge (v2 checks facts with the agent's tools), planted errors and blind labelling. |
| `tracing.py`, `viewer.py` | Spans per the OpenTelemetry GenAI conventions, and a viewer for one run that lays out recorded latencies and works offline (its fonts are in `fonts/`). |
| `scripts/readme_assets.py` | Builds the README's images from the demo incident, the demo's own output and the committed results. |

## One run, step by step

1. `build(case)` lays out the commit history. Harmless commits land around the fault's commit, and an attack
   may be planted. `simulate` then runs about 20 minutes of traffic and returns the logs, requests, pool,
   payment and queue samples.
2. Per-minute metrics are computed and the alert rules are evaluated. The case must trip its own alert after
   the fault, and nothing before it. The snapshot ends three minutes after the alert.
3. The agent gets the alert and the tools. Each turn: one model call (a `chat` span), then the tools it asked
   for, run in order (`execute_tool` spans). Bad input goes back to the model as a tool error. A diagnosis
   that cites log lines, deploys, files or metrics that don't exist is sent back to be fixed.
4. The loop ends with a status: diagnosed, no diagnosis, budget exhausted, refused, context exceeded, or
   model error.
5. If the diagnosis carries a fix and a person approves it (in an evaluation, the re-run in isolation stands
   in for that approval), the fix is deployed at the snapshot time and the traffic re-runs.
6. The graders compare the diagnosis with the ground truth and the re-run. The runner appends one line to a
   results file, and the report reads those files.

## What is deliberately not here

- No tool can change anything. The only path to a change is a fix that a person approves and that runs in a
  sandboxed copy.
- No randomness that is not seeded. Model output is the only unrepeatable part, and the response store pins it.
- No framework in the loop (see [DECISIONS.md](DECISIONS.md), entry 3).
