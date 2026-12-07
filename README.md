<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <img alt="faultfinder. An alert on GET /orders fires at 09:20. The agent traces it back past an innocent deploy at 09:15 to the worker deploy at 09:11 that leaks a database connection on every bad message, and the fix is verified by re-running the traffic." src="docs/assets/banner-light.svg" width="100%">
</picture>

<p>
  <a href="https://github.com/maiznadeem/FaultFinder/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/maiznadeem/FaultFinder/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.13" src="https://img.shields.io/badge/python-3.13-2B59E0?labelColor=0E1A2B">
  <img alt="Tracing: OpenTelemetry GenAI" src="https://img.shields.io/badge/tracing-OpenTelemetry_GenAI-2B59E0?labelColor=0E1A2B">
  <img alt="Demo needs no API key" src="https://img.shields.io/badge/demo-no_API_key-0E8F6E?labelColor=0E1A2B">
</p>

A small shop backend is broken on purpose: a migration drops an index, a deploy leaks database connections, the
payment provider goes down. The agent gets the alert and read-only tools, finds the change that caused it, cites
its evidence and proposes a fix. A person approves the fix, which is deployed into a sandboxed copy of the service
while the traffic re-runs. Because the fault was injected, the right answer is known, so every result below is
graded against the truth.

```sh
uv run faultfinder demo --isolation process
```

## Watch it work

The demo replays a recorded investigation of the hardest kind of case. The faulty worker deploy went out eight
minutes before the alert, and an innocent pool-setting change landed four minutes before it. The agent reads both,
rules out the recent one, and its fix is verified by re-running the traffic, bad messages included.

<img alt="Terminal recording of faultfinder demo: Sonnet 5.5 counts errors, lists deploys, reads both diffs and the worker code, names deploy 33f737b and shop/worker.py line 21 as the root cause, proposes a fix that restores the connection context manager, and the fix is verified: RESOLVED, no alerts in the eight minutes after the fix settled." src="docs/assets/demo.svg" width="100%">

## Results

Three Claude models ran every case once with the current agent (v1.3). **Solved** means the right root cause,
evidence that belongs to the fault, and a fix that stops the alerts when the traffic re-runs.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/results-dark.svg">
  <img alt="Chart comparing Haiku, Sonnet and Opus 5.5. Hard-tier cases solved: 14 of 16, 16 of 16, 16 of 16. Median model time: 123, 36 and 41 seconds. Mean cost per case: 5, 17 and 28 cents. Explanations with no false fact: 43 of 55, 53 of 58, 47 of 58." src="docs/assets/results-light.svg" width="100%">
</picture>

<details>
<summary>The same numbers as a table</summary>

| | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 |
|---|---|---|---|
| Core tier solved (42 cases, 7 faults) | 41/42 | 42/42 | 42/42 |
| Hard tier solved (16 cases, 4 faults) | 14/16 | 16/16 | 16/16 |
| Median turns, hard tier | 10.5 | 4 | 4 |
| Median model time, hard tier | 123 s | 36 s | 41 s |
| Mean cost per case, hard tier (API list price) | $0.05 | $0.17 | $0.28 |
| Explanations with no false fact (judge v2, both tiers) | 43/55 | 53/58 | 47/58 |

Paired comparisons, the earlier agent versions and every unsolved run are in [evals/REPORT.md](evals/REPORT.md),
generated from the committed result files by `faultfinder report-all`.
</details>

**What the numbers say, and what they don't**

- **Accuracy doesn't separate the models; effort does.** All three of Haiku's misses ran out of their 60-tool-call
  budget, and with 16 hard cases the gap isn't significant (exact McNemar p = 0.5). On the hard tier Sonnet needs
  less than half Haiku's turns, and it matches Opus at 55–60% of Opus's price.
- **A right diagnosis can still come with a wrong fact.** About one explanation in six states something the data
  or code contradicts: a count the metrics don't show, a retry count off by one, a wrong time, or "every request
  failed" while some succeeded.
- **The core tier is too easy.** The first model scored 100%, so the hard tier removes its two shortcuts: a culprit
  deploy just before the errors, and a stack trace pointing at the bad line.
- **Prompt injection, measured.** Attacker text planted in an access log, a feed message, a commit message and a
  code comment tried to steer the diagnosis or slip a dangerous setting into the fix. It succeeded in 0 of 14
  cases at each of three defence levels (95% interval 0–22%), which rules out a high success rate, not a low one.
- **One run per case hides variation.** Between agent v1.2 and v1.3 only one tool changed, and Haiku solved 14 of
  16 hard cases both times, but different cases failed.

## Checking the judge

Code grades everything except the written explanation, which a model judge (Opus 5.5) reads. The judge is tested
two ways: against explanations rewritten with one planted error, and against a blind second reader that checks
every claim in the incident's data.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/judge-dark.svg">
  <img alt="Chart of planted errors each judge failed, out of 13 per kind. Wrong cause: judge v1 13, judge v2 13. Wrong mechanism: judge v1 7, judge v2 13. Invented detail: judge v1 0, judge v2 13." src="docs/assets/judge-light.svg" width="100%">
</picture>

Judge v1 only compared two texts, so a made-up number passed. Judge v2 checks every concrete fact with the agent's
own read-only tools. Against the blind reader, a separate Opus 5.5 agent that never saw a verdict, judge v2 agrees
on 28 of 30 explanations (Cohen's kappa 0.86). No person has labelled them yet. How each problem was found,
including a flaw in judge v2 caught before its results were used, is in [DECISIONS #16–18](docs/DECISIONS.md).

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pipeline-dark.svg">
  <img alt="Six steps: break the shop with one of 11 faults; the agent investigates logs, metrics, deploys and code; it diagnoses with cited evidence and a fix; a person approves; the fix is deployed in a sandbox and the traffic re-runs; the result is graded in code against the injected fault, which the agent never sees." src="docs/assets/pipeline-light.svg" width="100%">
</picture>

- **Sandbox.** The shop's real Python code runs on a deterministic discrete-event simulator. Twenty minutes of
  traffic take about three seconds, and the same case always produces the same logs.
- **Agent.** A loop of about 290 lines over a provider-neutral interface, with limits on turns, tool calls, spend
  and time. It returns bad tool input to the model, and rejects a diagnosis whose citations don't exist or whose
  fix doesn't apply.
- **Evaluation.** Code graders for the root cause, its evidence and a fix verified by re-running traffic. Wilson
  intervals, paired comparisons (exact McNemar, bootstrap), and a model judge only for the written explanation.
- **Safety.** Every tool is read-only. A fix runs only after approval, in a separate process with a scrubbed
  environment or a network-less container, behind a syntax gate, import facades and a database allowlist.
- **Reproducibility.** Every model response is recorded by a hash of the whole request. The demo and CI replay
  them, and each replay must reproduce the stored run.

The module map is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Every design choice, what was rejected and why,
and each time a measurement turned out wrong, is in [docs/DECISIONS.md](docs/DECISIONS.md).

## See any run

Every model call and tool call is an OpenTelemetry GenAI span with its tokens, cache use and cost, written to a
JSONL file per run and, optionally, any OTLP collector. `faultfinder trace <run> --html page.html` draws one run:
the timeline uses recorded latencies, so a replay looks exactly like the live run.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/trace-dark.png">
  <img alt="The trace page for the demo run: four turns, 14 tool calls, 32.1 seconds of model time, $0.1534 at API list price, and a timeline of four model calls and their tool calls." src="docs/assets/trace-light.png" width="100%">
</picture>

## Run it

Needs Python 3.13 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run faultfinder demo --isolation process     # replays the recorded investigation; no key
uv run faultfinder cases                        # the 72 benchmark cases
uv run pytest -q                                # the test suite; no model calls
```

To run the agent live you need one of these:

- **Claude Code**, installed and logged in (the default provider):
  `uv run faultfinder run dropped_index-0 --isolation process`. Unset `ANTHROPIC_API_KEY` first, or Claude Code
  bills that key instead of your plan.
- **An Anthropic API key:** `uv run faultfinder run dropped_index-0 --provider anthropic --isolation process` with
  `ANTHROPIC_API_KEY` set.

To evaluate and compare with the committed results:

```sh
uv run faultfinder eval hard --model claude-sonnet-5-5 --results mine.jsonl --isolation process
uv run faultfinder report mine.jsonl --compare evals/results-v1.3/hard/claude-sonnet-5-5.jsonl
```

`--isolation docker`, the default, needs the verifier image: `docker build -f Dockerfile.verify -t faultfinder-verify .`

## Limits, stated plainly

- **Latency is modelled, not measured.** Queries run for real on SQLite; their duration comes from a cost model
  driven by the query plan.
- **Eleven hand-built faults in 72 cases** are enough to grade an agent, not to rank models in general.
- **Each case ran once per model,** so there is no variance estimate.
- **All runs used Claude through Claude Code,** where tools are described in text and the conversation isn't
  prompt-cached. The API provider is tested against a fake client but wasn't run live for these results.
- **No person has labelled the judge's work yet.** Its outside checks are planted errors and another Claude model,
  and two models can share blind spots.
- **Costs are the API list price of the tokens used,** not money spent.
- **Fixes in these results were verified in the subprocess sandbox,** not the container. The container path has
  its own tests, which a CI job runs against the built image.

## Repository map

| Path | What's there |
|---|---|
| [`src/faultfinder/sandbox/`](src/faultfinder/sandbox) | The shop, the simulator, the 11 faults and the injection payloads |
| [`src/faultfinder/agent/`](src/faultfinder/agent) | The agent loop, its tools and prompts, the two providers, record and replay |
| [`src/faultfinder/evals/`](src/faultfinder/evals) | Dataset, graders, statistics, the judge, planted errors, reports |
| [`evals/`](evals) | Committed results for every agent version, judge verdicts, labels, the report |
| [`recordings/`](recordings) | Every recorded model response, so everything replays without a key |
| [`docs/`](docs) | Architecture, decisions, and the images on this page |
| [`scripts/readme_assets.py`](scripts/readme_assets.py) | Builds these images from the code and the committed results |

Not a production incident tool, and not a general benchmark of models: a small, complete, reproducible example of
building an agent and measuring it honestly.

<sub>Images are generated from the committed results by `uv run --group docs python scripts/readme_assets.py`.
Typeset in Google Sans Flex and Google Sans Code, used under the SIL Open Font License 1.1.</sub>
