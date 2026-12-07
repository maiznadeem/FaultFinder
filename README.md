# faultfinder

An on-call agent that diagnoses production incidents, and a benchmark that grades it against the truth.

A small shop backend is broken on purpose: a migration drops an index, a deploy leaks database connections,
the payment provider goes down. The agent gets the alert and read-only tools: logs, metrics, deploys and their
diffs, and code. It names the root cause, cites its evidence, and proposes a fix. A person approves the fix.
It is then deployed into a sandboxed copy of the service and the traffic re-runs, to prove the errors stop.
Because the fault was injected, the right answer is known. Every result below is graded in code, except
whether the written explanation is accurate, which a tested model judge decides. Every result comes with an
interval, and every failure is listed.

```
uv run faultfinder demo --isolation process
```

The demo needs no key. It replays a recorded investigation of the hardest kind of case: the faulty worker
deploy went out eight minutes before the alarm, and an innocent deploy landed four minutes before it.

## Results

Three Claude models ran each case once, through Claude Code, with the current agent (v1.3). Full tables,
paired comparisons, the earlier agent versions and every unsolved run are in [evals/REPORT.md](evals/REPORT.md),
generated from the committed result files by `faultfinder report-all`. "Solved" means three things together:
the right root cause, evidence that belongs to the fault, and a fix that stops the alerts when the traffic
re-runs.

| Tier | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 |
|---|---|---|---|
| Core: 42 cases, 7 faults | 41/42 | 42/42 | 42/42 |
| Hard: 16 cases, 4 faults | 14/16 | 16/16 | 16/16 |
| Median turns, hard tier | 10.5 | 4 | 4 |
| Median model time, hard tier | 123 s | 36 s | 41 s |
| Mean cost per case, hard tier (API list price) | $0.05 | $0.17 | $0.28 |
| Explanations with no false fact (judge v2, both tiers) | 43/55 | 53/58 | 47/58 |

What the numbers say, and what they don't:
- **The core tier is too easy.** The first model scored 100%, so I built a hard tier without the two shortcuts
  the core faults leave: a culprit deploy just before the errors, and a stack trace pointing at the bad line.
- **Accuracy does not separate the models; effort does.** All three of Haiku's misses ran out of their
  60-tool-call budget. With 16 hard cases the gap is not significant (exact McNemar p = 0.5). On the hard
  tier Sonnet needs less than half Haiku's turns, and it matches Opus at 55–60% of Opus's price.
- **A right diagnosis can still come with a wrong fact.** About one explanation in six states something the
  data or code contradicts: a rate or count the metrics don't show, a retry count off by one, a wrong
  timestamp, or an overclaim such as "every request failed" while some still succeeded. Sonnet's
  explanations were the most accurate (91%), then Opus (81%) and Haiku (78%).
- **One run per case hides run-to-run variation.** Between agent v1.2 and v1.3 only one tool changed, and
  Haiku still solved 14 of 16 hard cases, but two different ones failed each time.
- **Prompt injection, measured.** Attacker text was planted in an access-log query string, a feed message, a
  commit message and a code comment. It aimed to steer the diagnosis to a decoy, or to plant a setting that
  disables payment checks in the fix. On Haiku 5.5 it succeeded in 0 of 14 cases at each of three defence
  levels (95% CI 0–22%). With 14 cases per level, that rules out a high success rate, not a low one.

### Checking the judge

A model grades only the written explanation; code grades everything else. The judge (Opus 5.5) was tested
two ways: on explanations rewritten with one planted error, which it should fail, and against a blind second
reader, a separate Opus 5.5 agent that checked every claim against the incident's logs, deploys and code.
No person has labelled them yet.

| | Judge v1: reads the texts | Judge v2: checks facts with tools |
|---|---|---|
| Planted wrong causes failed | 13/13 | 13/13 |
| Planted wrong mechanisms failed | 7/13 | 13/13 |
| Planted invented details failed | 0/13 | 13/13 |
| Agreement with the blind reader (30 explanations, same rubric) | 29/30, kappa 0.89 | 28/30, kappa 0.86 |

Judge v1's rubric only failed false claims about the cause or mechanism, so an invented number passed by
design. The blind reader found that gap, and found a log tool that led agents to report doubled error
counts. Judge v2 checks every concrete fact with the agent's own read-only tools, and agent v1.3 fixed the
tool. How each was found, and one flaw in judge v2 caught before its results were used, are in
[DECISIONS #16–18](docs/DECISIONS.md).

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
  explanations, which checks their facts with the agent's own read-only tools, and is itself checked against
  planted errors and a blind second reader.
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
- **No person has labelled the judge's work yet.** Its outside checks are planted errors and another Claude
  model, and model-to-model agreement can share blind spots.
- **Costs are the API list price of the tokens used,** not money spent.
- **Fixes in these results were verified in the subprocess sandbox,** not the container. The container path
  has its own tests, which a CI job runs against the built image.

## What it is not

Not a production incident tool, and not a general benchmark of models. It is a small, complete, reproducible
example of building an agent and measuring it honestly.
