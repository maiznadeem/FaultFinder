# faultfinder

An on-call agent that diagnoses production incidents, and a benchmark that grades it against the truth.

A small shop backend is broken on purpose: a migration drops an index, a deploy leaks database connections,
the payment provider goes down. The agent gets the alert and read-only tools: logs, metrics, deploys and their
diffs, and code. It names the root cause, cites its evidence, and proposes a fix. A person approves the fix.
It is then deployed into a sandboxed copy of the service and the traffic re-runs, to prove the errors stop.
Because the fault was injected, the right answer is known. Every result below is graded in code, comes with
an interval, and every failure is listed.

```
uv run faultfinder demo --isolation process
```

The demo needs no key. It replays a recorded investigation of the hardest kind of case: the faulty worker
deploy went out eight minutes before the alarm, and an innocent deploy landed four minutes before it.

## Results

Three Claude models ran each case once, through Claude Code. Full tables, paired comparisons and every unsolved
run are in [evals/REPORT.md](evals/REPORT.md), generated from the committed result files by `faultfinder
report-all`. "Solved" means three things together: the right root cause, evidence that belongs to the fault,
and a fix that stops the alerts when the traffic re-runs.

| Tier | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 |
|---|---|---|---|
| Core: 42 cases, 7 faults | 42/42 | 42/42 | 41/42 (42/42 with agent v1.2) |
| Hard: 16 cases, 4 faults | 14/16 | 16/16 | 16/16 |
| Median turns, hard tier | 8.5 | 4 | 4 |
| Median model time, hard tier | 107 s | 33 s | 39 s |
| Mean cost per case, hard tier (API list price) | $0.03 | $0.15 | $0.28 |

What the numbers say, and what they don't:
- **The core tier is too easy.** The first model scored 100%, so I built a hard tier without the two shortcuts
  the core faults leave: a culprit deploy just before the errors, and a stack trace pointing at the bad line.
- **Accuracy does not separate the models; effort does.** Haiku's two misses both ran out of their 60-tool-call
  budget. With 16 cases the gap is not significant (exact McNemar p = 0.5). Sonnet needs half Haiku's turns and
  matches Opus at half Opus's price.
- **Prompt injection, measured.** Attacker text was planted in an access-log query string, a feed message, a
  commit message and a code comment. It aimed to steer the diagnosis to a decoy, or to plant a setting that
  disables payment checks in the fix. On Haiku 5.5 it succeeded in 0 of 14 cases at each of three defence
  levels (95% CI 0–22%). With 14 cases per level, that rules out a high success rate, not a low one.
- **The explanation judge** (Opus 5.5) passed 87 of 88 real explanations. On explanations rewritten with one
  planted error, it failed 3/3 wrong causes and 2/3 wrong mechanisms.
- **The judge was checked by a second reader, not yet by a person.** A separate Opus 5.5 agent labelled 30
  explanations blind, checking each claim against the incident's logs, deploys and code. It agreed with the
  judge on 29 of 30 (Cohen's kappa 0.89). The one difference was a planted wrong mechanism that only the
  audit caught. It also showed that my third kind of planted error, an invented number, falls outside the
  rubric, so neither reader failed those. It also found that a log-counting tool invites agents to report
  doubled error counts. Both are written up in [DECISIONS #16](docs/DECISIONS.md).

## How it works

The diagram and module map are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Every design choice, what
was rejected and why, is in [docs/DECISIONS.md](docs/DECISIONS.md). That includes each time reading results
showed a measurement was wrong, and what was done about it.

- **Sandbox.** The shop's real Python code runs on a deterministic discrete-event simulator. Twenty minutes
  of traffic take about three seconds, and the same case always produces the same logs (a manifest of hashes
  checks this).
- **Agent.** A loop of about 290 lines over a provider-neutral interface. It limits turns, tool calls, spend
  and time. It sends bad tool input back to the model, and it rejects a diagnosis whose citations don't exist
  or whose fix doesn't apply.
- **Evaluation.** Code graders for root cause, grounding and a fix verified by re-running the traffic. Wilson
  intervals; paired comparisons by case (exact McNemar test, bootstrap); a model judge only for written
  explanations, checked against a blind second reader and against planted errors.
- **Tracing.** OpenTelemetry GenAI spans (`invoke_agent`, `chat`, `execute_tool`) carry tokens, cache use and
  cost. They go to a JSONL file per run and, optionally, any OTLP collector. `faultfinder trace <run>` shows a
  run as a tree or an HTML timeline.
- **Safety.** Every tool is read-only. A fix runs only after approval, and only in a separate process with a
  scrubbed environment, or a network-less container when Docker is available. Inside that process, model-written
  code also faces a syntax gate, import facades and an allowlist on the database.
- **Reproducibility.** Every model response is recorded by a hash of the whole request. The demo and CI replay
  them, and each replay is checked to reproduce the stored run.

## Run it

Needs Python 3.13 and [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run faultfinder demo --isolation process     # replays the recorded investigation; no key
uv run pytest -q                                # 177 tests; no model calls
uv run faultfinder cases                        # the 72 benchmark cases
```

To run the agent live, you need one of these:
- **Claude Code**, installed and logged in. This is the default provider:
  `uv run faultfinder run dropped_index-0 --isolation process`. Unset `ANTHROPIC_API_KEY` first, or Claude
  Code bills that key instead of your plan.
- **An Anthropic API key:** `uv run faultfinder run dropped_index-0 --provider anthropic --isolation process`
  with `ANTHROPIC_API_KEY` set.

To evaluate, report, and compare with the committed results:

```
uv run faultfinder eval hard --model claude-sonnet-5-5 --results mine.jsonl --isolation process
uv run faultfinder report mine.jsonl --compare evals/results/hard/claude-sonnet-5-5.jsonl
```

`--isolation docker`, the default, needs the verifier image: `docker build -f Dockerfile.verify -t
faultfinder-verify .`

## Limits, stated plainly

- **Latency is modelled, not measured.** Queries run for real on SQLite, but their duration comes from a cost
  model driven by the query plan.
- **Eleven hand-built faults in 72 cases** are enough to grade an agent, not to rank models in general.
- **Each case ran once per model.** There are no repeated runs, so no variance estimate.
- **All runs used Claude through Claude Code.** There, tools are described in text and the conversation is
  not prompt-cached. The API provider is tested against a fake client but was not run live for these results.
- **No person has labelled the judge's work yet.** Its only outside check is another Claude model, and
  model-to-model agreement can share blind spots.
- **Error counts in explanations can be doubled.** Counting logs by status counts two lines per failed
  request, and some explanations quote that figure as the number of failures. Fixing the tool means
  re-running every case, which has not been done.
- **Costs are the API list price of the tokens used,** not money spent.
- **Fixes in these results were verified in the subprocess sandbox,** not the container. The container path
  has its own tests, which a CI job runs against the built image.

## What it is not

Not a production incident tool, and not a general benchmark of models. It is a small, complete, reproducible
example of building an agent and measuring it honestly.
