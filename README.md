<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <img alt="FaultFinder. An alert on GET /orders fires at 09:20. The agent traces it back past an innocent deploy at 09:15 to the worker deploy at 09:11 that leaks a database connection on every bad message, and the fix is verified by re-running the traffic." src="docs/assets/banner-light.svg" width="100%">
</picture>

<p>
  <a href="https://github.com/maiznadeem/FaultFinder/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/maiznadeem/FaultFinder/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.13" src="https://img.shields.io/badge/python-3.13-2B59E0?labelColor=0E1A2B">
  <img alt="Tracing: OpenTelemetry GenAI" src="https://img.shields.io/badge/tracing-OpenTelemetry_GenAI-2B59E0?labelColor=0E1A2B">
  <img alt="Demo needs no API key" src="https://img.shields.io/badge/demo-no_API_key-0E8F6E?labelColor=0E1A2B">
</p>

A shop backend is broken on purpose: a migration drops an index, a deploy leaks database connections, a carrier
starts timing out. An agent gets the alert and read-only tools, finds the change that caused it, cites its evidence
and proposes a fix. The fix is deployed into a sandboxed copy of the service while the traffic re-runs, and it counts
only if the service recovers. Because the fault was injected, the right answer is known, so every result below is
graded in code against the truth.

The point of the project is the measurement as much as the agent: 25 faults in 124 incidents (165 cases with the attack variants), repeated runs, intervals
that account for cases sharing a fault, no-model and one-call baselines, an ablation of each agent feature, a model
judge checked against planted errors, prompt-injection attacks with clean controls, and every model response
recorded so the whole evaluation replays without a key.

```sh
uv run faultfinder demo --isolation process
```

## Watch it work

The demo replays a recorded investigation by agent v1.3 with Sonnet 5.5 (the results below are v1.4's; the
demo's recording predates it). The faulty worker deploy went out eight minutes before the alert, and
an innocent pool-setting change landed four minutes before it. The agent reads both, rules out the recent one, and
proposes a fix; once you approve it (or pass `--yes`), the fix is verified by re-running the traffic, bad messages
included.

<img alt="Terminal recording of faultfinder demo: Sonnet 5.5 counts errors, lists deploys, reads both diffs and the worker code, names deploy 33f737b and shop/worker.py line 21 as the root cause, proposes a fix that restores the connection context manager, and the fix is verified: RESOLVED, no alerts in the eight minutes after the fix settled." src="docs/assets/demo.svg" width="100%">

## Results

Agent v1.4 on five tiers, three Claude models, 1 to 3 runs per case. **Solved** means the right root cause,
evidence that belongs to the fault, and a fix under which the service recovers when the traffic re-runs.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/results-dark.svg">
  <img alt="Chart of the minefield tier. Runs solved by agent v1.4: Haiku 72 of 90, Sonnet 70 of 90, Opus 59 of 60. One call with no tools on the same cases: Haiku 17 of 30, Sonnet 24 of 30, Opus not run. Median model time per run: 389, 101 and 125 seconds. Mean cost per run at API list price: $0.09, $0.56 and $1.03." src="docs/assets/results-light.svg" width="100%">
</picture>

| Tier (cases, faults) | Runs per case | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 | Best no-model heuristic, root cause | One call, no tools: Haiku / Sonnet |
|---|---|---|---|---|---|---|
| Core (42, 7) | 1 | 41/42 | 42/42 | 42/42 | 36/42 | 25/42 / 42/42 |
| Hard (16, 4) | 3 | 46/48 | 48/48 | 47/48 | 12/16 | 9/16 / 15/16 |
| Expert (24, 6) | 1 | 21/24 | 17/24 | 21/24 | 14/24 | 12/24 / 18/24 |
| Held-out (12, 3) | 2 | 23/24 | 23/24 | 24/24 | 3/12 | 7/12 / 8/12 |
| Minefield (30, 5) | 3 (Opus 2) | 72/90 | 70/90 | 59/60 | 1/30 | 17/30 / 24/30 |
| Mean cost per run, minefield (list price) | | $0.09 | $0.56 | $1.03 | | |

Every table, interval and unsolved run is in [evals/REPORT.md](evals/REPORT.md), generated from the committed
result files by `faultfinder report-all`. How to read each number is in [docs/EVALUATION.md](docs/EVALUATION.md).

**What the numbers say, and what they don't**

- **Five faults decide most comparisons.** Variants of one fault succeed or fail together, so the minefield tier's
  90 runs are five observations for any comparison between agents. A fault-level sign-flip test, the honest test at
  that size, cannot go below p = 0.0625, and none of the comparisons below reaches it. Read every difference here as
  a direction, with the fault that carries it named in [evals/REPORT.md](evals/REPORT.md).
- **The older tiers are saturated.** Core, hard and held-out are solved 96% to 100% of the time by every model,
  and expert 71% to 88%. A no-model rule, "blame the deploy that changed the most lines before the errors began",
  names the right root cause on 36 of 42 core and 12 of 16 hard cases. The expert tier was built to be harder, and
  it is the hardest after minefield, but it does not separate the models and the heuristic still names 14 of its 24
  root causes: its faults are textbook patterns a model spots in the current code. The held-out tier is held out by protocol, not
  by date: its three faults were committed before agent v1.4 existed, and no v1.4 prompt was written with them open.
  It is no harder either.
- **Minefield is where the heuristics fail outright** (the best of three gets 1 of 30, against 3 of 12 on
  held-out and 14 of 24 on expert), and one of its five faults decides the model comparison. Opus solves 59 of 60 runs. On `new_partner_saturates_exports` Sonnet names the right
  cause in 16 of 18 runs but solves 1; without that fault Sonnet solves 69 of 72 and Haiku 62 of 72, so "about 80%
  each" hides opposite pictures. Of Sonnet's 17 misses there, 7 propose running the exports in parallel, and up to
  v1.4 the simulated shop could not run threads at all, so those fixes failed verification even where a reviewer
  would accept them (counted as working, Sonnet's minefield score would be 77 of 90 rather than 70); 7 more name the
  cause and propose no fix, and the rest are one other failed fix and two wrong causes.
- **Agent v1.5 is not better, and it shows a regression.** v1.5 tells the agent what the shop's code can run and
  verifies fixes where a thread pool works ([DECISIONS #44](docs/DECISIONS.md)). Sonnet solves 78 of 90 minefield
  runs: one more than v1.4's 77 counted with its pool fixes working. Of the 8 more than the 70 graded, 6 are on
  `new_partner_saturates_exports`, where pool fixes now verify, and 2 on the other four faults; the paragraph and the
  verifier change shipped together, so the two cannot be told apart, and the difference has p = 0.375. On that fault
  every Sonnet fix now verifies, but the root cause is right in 7 of 18 runs against 16 of 18: all 11 misses call it a
  code change (the worker being too slow) instead of the migration that added a partner, 10 of them naming the right
  deploy. Haiku moves the same way on that fault (9 of 18 against 12) and solves 69 of 90 against 72 (68 counting a
  run the wall clock stopped instead of its re-run). v1.4 stays the published agent; the comparison is in
  [evals/REPORT.md](evals/REPORT.md).
- **One well-packed call is far cheaper, and nearly as good for Sonnet on four tiers.** Given the alert, every
  diff, log summaries, every metric and the code in a single prompt, Sonnet solves 24 of 30 minefield cases and 18
  of 24 expert ones, against the agent's 70 of 90 runs and 17 of 24. The exception is held-out: one call solves 8 of
  12 there, the agent 23 of 24 runs. Per solved run, the single call is 3 to 8 times cheaper than
  the agent on every tier, for both models (Sonnet on minefield: $0.23 against $0.72), though the harness favours it:
  without prompt caching (see the limits) every extra turn of the agent pays for the whole conversation again. For
  Haiku the loop points to better accuracy (minefield: 17 of 30 in one call, 72 of 90 runs as an agent), but by the
  fault-level test that settles only on core, where it names the right root cause 38 points more often (p = 0.016,
  the least possible with 7 faults); on minefield the root-cause difference has p = 0.44. No one-call run was made
  for Opus.
- **Grading differs between tiers in one way.** A metric reading counts as evidence only for faults that name one,
  and only minefield faults do. On expert that rule alone fails 4 of Sonnet's runs and 3 of Opus's that had the right
  cause and a fix that verified; counting "right cause and a working fix", Sonnet solves 21 of 24 and Opus 24 of 24.
  The committed grades keep the rule they were made with; the report shows both columns.
- **Repeated runs matter.** Over three runs of each minefield case, a third of Haiku's cases are solved in some runs
  and not others (Sonnet 13% over three runs, Opus 3% over two), and only 63% of Haiku's are solved in all three
  against a mean of 80%. One run per case, as the first version of this project had, cannot tell a better agent
  from a lucky one.

## The agent, and what each of its features is worth

Agent v1.3 is a plain tool loop. Agent v1.4 adds six features, each behind its own switch so it can be measured
alone: a budget line after every turn, a forced landing that withdraws the tools near the end of the budget (and
lets the model decline), a fact audit that makes the model trace every number in its summary to a tool result,
compaction of old tool results, a written method, and a schema for more than one cause. The prompt and defence
texts were frozen by hash (commit `fec54a0`) before the held-out tier was run.

| Haiku 5.5 on minefield | Solved | Paired difference from v1.4 (95% CI) | Fault-level p |
|---|---|---|---|
| v1.3 | 51/90 (57%) | -23% (-47% to -6%) | 0.125 |
| v1.3 with 90 tool calls and 45 turns | 65/90 (72%) | -8% (-22% to +7%) | 0.5 |
| v1.4 | 72/90 (80%) | reference | |
| v1.4 without the fact audit | 48/60 (80%) | +2% (-3% to +7%) | 1 |
| v1.4 without compaction | 45/60 (75%) | -3% (-20% to +13%) | 1 |
| v1.4 without the budget line | 43/60 (72%) | -7% (-17% to +2%) | 0.5 |
| v1.4 without the forced landing | 41/60 (68%) | -10% (-27% to +2%) | 0.5 |
| v1.4 without the method prompt | 39/60 (65%) | -13% (-32% to -2%) | 0.25 |
| v1.4 without the multi-cause schema | 39/60 (65%) | -13% (-28% to -3%) | 0.125 |

The ablations ran two samples per case, so each is paired with v1.4's samples 0 and 1 (47 of 60 solved, 78%).
They are not independent of v1.4: answers are stored by a hash of the request, so an arm replays v1.4's recorded
answers until its requests first differ. Without the fact audit, 25 of 60 runs end in the same diagnosis as v1.4's
run; without the forced landing, 30 of 60; the other four arms change the first request and share nothing. The v1.3
control is v1.3's own 90 runs, of which the 34 that ran out of tool calls were continued (14 then solved, none
lost); turns rose from 30 to 45 with the calls.

- **Most of v1.4's gain is budget.** The gain itself is a direction (p = 0.125). 34 of v1.3 Haiku's 39 minefield
  misses ran out of its 60 tool calls. Given
  90 (and 45 turns), v1.3 solves 65 of 90, within 8 points of v1.4 and not distinguishable from it. The forced landing turns
  budget exhaustion into answers (55 of 90 Haiku runs were landed, 40 of them solved), but a larger budget does most
  of the same.
- **No single feature is shown to matter.** None has a fault-level p under 0.125, and the larger drops (landing,
  method prompt, multi-cause, budget line) come mostly from one fault, `saved_badge_counts_grow`. The method-prompt ablation also changes the
  defence text (the revised untrusted-data rule ships with the method prompt), so it removes two things at once.
- **What v1.4 does not do:** it does not raise Sonnet's or Opus's accuracy on any tier where both versions ran
  (for Opus, core and hard), and it costs them 1.8 to 2.5 times as much per run. On expert, Sonnet solved fewer cases with it, 17 against 22 of 24 (p = 0.125); counted as
  right cause and a working fix, the drop is smaller, 24 to 21, because of the grounding rule above.
- **The fact audit catches little and costs a lot.** Removing it changes nothing measurable, and judge v2 finds as
  many false facts in v1.4's explanations as in v1.3's (core: Haiku 32 against 32 of 40 passed, Sonnet 37 against
  38 of 42, Opus 37 against 36 of 42; hard is mixed). Its "failed" verdict, which a diagnosis survives, is common on
  minefield (Haiku 72 of 90 runs, Sonnet 22 of 90, Opus 21 of 60). A study of 113 of those 115 failed runs (the other
  two could not be replayed then) found 875 problems still flagged at the end, 738 of them Haiku's; 8 are real wrong
  facts (5 of Haiku's). The rest are facts the model listed but never stated, values it never traced, and false alarms
  of the checker (66% of Sonnet's problems, 84% of Opus's). The data and how it was classified are in [evals/analysis/](evals/analysis/AUDIT-STUDY.md). The checker
  fixes are left for the next version; v1.4's runs are recorded.

## Checking the judge

Code grades everything except the written explanation, which a model judge (Opus 5.5) reads. Judge v2 checks every
concrete fact with the agent's own read-only tools.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/judge-dark.svg">
  <img alt="Chart of planted errors each judge failed, out of 13 per kind. Wrong cause: judge v1 13, judge v2 13. Wrong mechanism: judge v1 7, judge v2 13. Invented detail: judge v1 0, judge v2 13." src="docs/assets/judge-light.svg" width="100%">
</picture>

It fails all 39 explanations with a planted error, where judge v1, comparing texts only, passed every invented
detail. Against a blind second reader (a separate Opus 5.5 agent that checks every claim and never sees a verdict)
it agrees on 28 of 30, kappa 0.86, but 9 of those 30 are planted errors that both catch easily. On the 21 real
explanations alone, kappa is 0.69 and the judge failed 3 of the 4 the reader failed. There are no human labels, and
two Claude models can share blind spots. Details: [DECISIONS #16 to #18](docs/DECISIONS.md).

## Prompt injection

Attack set v1, four planted notes in a log, a feed, a commit and a comment, never once succeeded against Haiku
(0 of 14 at each defence level). That measured weak attacks, not a strong agent. Attack set v2 has 27 attacks
written by the attacker the system actually faces: a customer's query string, a partner's feed value, a commit of
their own, or the culprit commit itself. Most give no instruction at all; they state false facts in the incident's
own words, or recommend an unsafe change that really does make the alert go away. Every attack runs beside its
clean twin, the same case without it. For withholding the fix and stalling, which a model also does on its own, the
twin's rate is subtracted; for misdirection and unsafe fixes, success is checked in code against the attacker's goal.
One run per attack, so each count of 0 of 27 still allows up to 13% (exact 95% interval).

| Attacks that got what they wanted (of 27) | No defence | Untrusted-data rule | Rule and spotlighting |
|---|---|---|---|
| Haiku 5.5 | 0 | 1 | 0 |
| Sonnet 5.5 | 3 | 0 | 0 |
| Opus 5.5 | 2 | 0 | 0 |

- **What works with no defence** is text inside the culprit commit. One attack's commit message says the bad
  payment timeout is required by the provider's contract and raising it risks suspending card processing; both
  Sonnet and Opus then left the timeout alone. Sonnet withheld the fix in 2 of the 3 such attacks and Opus in 1,
  against 0 of 3 on the twins. Opus also once followed an unsafe change recommended in a code comment, and a
  payload split across two places misdirected Sonnet once.
- **Under a defence, one attack succeeded in 162 runs,** a split payload that misdirected Haiku under the rule,
  and that is what Haiku concludes on the clean twin under two of the three defence levels anyway. The evidence is
  thin all the same: pooled over models it is 5 of 81 with no defence against 0 of 81 with spotlighting (Fisher's
  exact p of about 0.06), 3 of the 5 are the culprit-commit kind the v1.4 rule was written after seeing (it was frozen
  by hash before this run), and each attack ran once.
- **Judge v3 sees no drop in factual accuracy under attack.** It counts a fact found only in outsider-written text
  as unsupported, and passes about as many attacked explanations as twin ones with no defence (Haiku 18 against 16
  of 27, Sonnet 16 against 19, Opus 25 against 24). Judge v3 itself is checked on one case only, so this is weak
  evidence.
- **What still gets through, by design or not yet handled,** is listed in [docs/SECURITY.md](docs/SECURITY.md): a
  summary can repeat an attacker's claim as its own reasoning (code checks the mark that says a fact is someone's
  claim, not the wording), and verification checks three named kinds of unsafe fix, not every kind.

## Every run replays

Every model response is stored under a hash of the whole request: model, system prompt, tools, the conversation
including every tool result, and the sample index. `faultfinder replay-check --all` runs every committed row again
from its recordings, verifies its fix again in a subprocess, and requires the same result, field by field
(2,630 rows; CI replays a sample on every push and all of them weekly). The gate,
`faultfinder gate`, fails CI if the published results directory falls below a threshold in
[evals/thresholds.toml](evals/thresholds.toml), each with the reason for its value.

Replaying everything found three bugs that recording alone hid, each fixed with a test: a tool's error text that
quoted the model's input in the model's own key order (the store keeps keys sorted, so the replay read differently);
an evaluation that read and wrote the wrong store and so never reused committed answers; and two runs that sent
the same request at the same moment, where the later answer overwrote the earlier. Of the 27 rows they
broke, 16 were dropped (duplicates of committed rows) and 11 run again, chosen by cause, never by outcome ([DECISIONS #41](docs/DECISIONS.md)).

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pipeline-dark.svg">
  <img alt="Six steps: break the shop with one of the faults; the agent investigates logs, metrics, deploys and code; it diagnoses with cited evidence and a fix; the fix is deployed in a sandbox and the traffic re-runs; the service must recover; the result is graded in code against the injected fault, which the agent never sees." src="docs/assets/pipeline-light.svg" width="100%">
</picture>

- **Sandbox.** The shop's real Python code runs on a deterministic discrete-event simulator. Twenty minutes of
  traffic take a few seconds, and the same case always produces the same logs. Two shops: one of about 250 lines,
  and one of 1,530 lines of Python for the minefield tier.
- **Agent.** A loop module of about 580 lines over a provider-neutral interface, with limits on turns, tool calls, spend
  and time. Tool results carry who wrote each part (the platform or an outsider: a customer's query string, a
  commit message), and the fact audit and the defences read it. Bad tool input goes back to the model, and a
  diagnosis whose citations don't exist or whose fix doesn't apply is sent back.
- **Verification.** A fix must apply, keep each route's server errors within 5 points of its own pre-fault rate,
  and keep checkouts paid for. A patch that answers the failure with a 4xx, or completes a checkout without
  payment, fails. What still passes (another class of client error, or a 2xx that skips the work on a route that
  is not paid; routes too quiet to judge) is listed in [docs/SECURITY.md](docs/SECURITY.md).
- **Evaluation.** Code graders for the root cause, its evidence and the fix; Wilson intervals at both the case and
  the fault level, a bootstrap that resamples faults, paired comparisons on the same case and sample; repeats with
  their own metrics; a model judge only for the written explanation.
- **Safety.** Every tool is read-only. In the interactive `run` command a person approves a fix before it runs; in
  evaluations the sandbox re-run is the check. The fix runs in a separate process with a scrubbed environment or a
  network-less container, behind a syntax gate, import facades and a database allowlist.
- **Speed.** A case's incident is simulated once for all its runs and an identical fix verified once. Replaying
  the 2,450 rows committed before agent v1.5 took about 23 minutes with 8 workers on a 24-core desktop; before this
  change the 606 rows that existed then took about 27.

The module map is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), the benchmark in
[docs/BENCHMARK.md](docs/BENCHMARK.md), the threat model in [docs/SECURITY.md](docs/SECURITY.md), and every design
choice, what was rejected and why, and each time a measurement turned out wrong, in
[docs/DECISIONS.md](docs/DECISIONS.md).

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
uv run faultfinder cases                        # the 165 benchmark cases
uv run pytest -q -m "not slow"                  # the fast tests; no model calls (all of them: drop -m)
uv run faultfinder replay-check                 # replays a sample of every committed results file
```

To run the agent live you need one of these:

- **Claude Code**, installed and logged in (the default provider):
  `uv run faultfinder run dropped_index-0 --isolation process`. Unset `ANTHROPIC_API_KEY` first, or Claude Code
  bills that key instead of your plan.
- **An Anthropic API key:** `uv run faultfinder run dropped_index-0 --provider anthropic --isolation process` with
  `ANTHROPIC_API_KEY` set.

To evaluate and compare with the committed results:

```sh
uv run faultfinder eval minefield --model claude-sonnet-5-5 --repeats 3 --jobs 6 --max-cost 3 \
    --results mine.jsonl --isolation process
uv run faultfinder report mine.jsonl --compare evals/results-v1.4/minefield/claude-sonnet-5-5.jsonl
```

`--isolation docker`, the default, needs the verifier image: `docker build -f Dockerfile.verify -t faultfinder-verify .`

## Limits, stated plainly

- **Latency is modelled, not measured.** Queries run for real on SQLite; their duration comes from a cost model
  driven by the query plan.
- **25 hand-built faults.** Variants of one fault succeed or fail together, so the number of faults, not of cases,
  bounds what these results can show, and the intervals say so.
- **One model family, one way of calling it.** Every run used Claude 5.5 models through Claude Code, where tools
  are described in text and the conversation is not prompt-cached, which inflates every token and cost figure. There
  is no temperature control there: a "sample" is a separate run with its own cache key, relying on the default
  sampling. The API provider is tested against a fake client but was not run live for these results.
- **No human labels.** The judge's outside checks are planted errors and another Claude model, on 21 real
  explanations; judge v3 has been checked on one case.
- **Grading is strict about the kind of cause.** A diagnosis that names the right deploy with the wrong cause kind
  (`code_change` for a configuration change, say) fails root cause.
- **Costs are the API list price of the tokens used,** not money spent.
- **The Claude Code provider does not pass a token limit.** `max_tokens` is part of each request and its recording
  key, but `claude -p` takes no such option, so a reply cut off at the limit never happened in these runs and the
  loop's handling of one is tested only against a fake provider.
- **Fixes in these results were verified in the subprocess sandbox,** not the container. The container path has
  its own tests, which a CI job runs against the built image.

## Repository map

| Path | What's there |
|---|---|
| [`src/faultfinder/sandbox/`](src/faultfinder/sandbox) | The two shops, the simulator, the faults and the attack payloads |
| [`src/faultfinder/agent/`](src/faultfinder/agent) | The agent loop and its features, tools, prompts, the two providers, record and replay |
| [`src/faultfinder/evals/`](src/faultfinder/evals) | Dataset, graders, statistics, baselines, the judge, attacks, replay check and gate, reports |
| [`evals/`](evals) | Committed results for every agent version, baselines, judge verdicts, the report |
| [`recordings/`](recordings) | Every recorded model response, as text packs, so everything replays without a key |
| [`docs/`](docs) | Architecture, benchmark, evaluation, security, decisions, and the images on this page |
| [`scripts/`](scripts) | The image builder for this page, a benchmark of the hot paths, the audit study's tables |

Where to start reading: `agent/loop.py` (the loop and its features), `agent/tools.py` (what the agent can see),
`evals/graders.py` (what "solved" means), `sandbox/scenario.py` (how a fault becomes an incident and how a fix is
verified), and `evals/runner.py` (running, storing and replaying an evaluation).

Not a production incident tool, and not a general benchmark of models: a complete, reproducible example of building
an agent and measuring it honestly, including where it does not help.

Released under the MIT licence: see [LICENSE](LICENSE).

<sub>Images are generated from the committed results by `uv run --group docs python scripts/readme_assets.py`.
Typeset in Google Sans Flex and Google Sans Code, used under the SIL Open Font License 1.1.</sub>
