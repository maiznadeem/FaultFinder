# Decisions

Each entry: what was decided, what else was on the table, and why. Any of them is open to being reversed.

## 1. Diagnose injected faults, rather than answer research questions or clean records

**Decided:** an agent that diagnoses incidents in a small service we break on purpose.

**Alternatives:** a research agent that answers with citations, graded on faithfulness; an agent that cleans
and enriches company records against a labelled set.

**Why:** breaking the service ourselves gives exact ground truth (which change, which file, which log lines), so
almost everything can be graded in code. Faithfulness grading needs a model judge for nearly every point, and
record cleaning invites the question "why is this an agent and not a script?". Incident work also has a
natural approval step (a fix someone must accept) and a natural attack surface (logs anyone can write to).

## 2. A simulated service, not containers

**Decided:** the shop's real Python code runs on a deterministic discrete-event scheduler (greenlets, virtual
clock). Queries run for real on SQLite; their duration comes from a cost model driven by SQLite's own query plan.

**Alternatives:** an API, Postgres and a queue in Docker Compose, with real load.

**Why:** a real stack is slow to start, needs Docker to try, and is not repeatable: two runs of the same fault
give different log lines, so recorded model answers stop matching and results cannot be reproduced. The
simulator replays twenty minutes of traffic in about three seconds, and the same case always produces the same
logs (checked by a manifest of hashes). The code the agent reads is the code that ran, and stack traces point
at real lines. **Cost:** latency is modelled, not measured. The model is in one place
(`sandbox/platform.py`) with its constants stated.

## 3. Our own agent loop, not a framework

**Decided:** a loop of about 200 lines (`agent/loop.py`) over a provider-neutral message type.

**Alternatives:** Claude Agent SDK, the Anthropic SDK's tool runner, LangGraph and similar frameworks.

**Why:** the loop is where limits, approval, error recovery, citation checks and tracing live, and those are the
parts worth showing. The tool runner's own documentation says to write the loop yourself when you need human
approval or custom logging. The Agent SDK runs Claude Code's loop and tools, so its loop would not be ours. A
small loop keeps every step explainable.

## 4. Model calls go through local Claude Code

**Decided:** spending is $0, and the model is Claude through my logged-in Claude
Code. Each agent turn is one headless `claude -p` call with our system prompt, no built-in tools, no settings,
plugins, hooks or MCP servers, and a JSON schema for the reply (a short plan and the tool calls). A provider for
the Anthropic API stays, so anyone with an API key can run the agent the standard way.

**Consequences, stated plainly:**
- Tools are described in the system prompt and called through structured output, not native tool calling.
  The conversation is resent as text each turn, so it is not prompt-cached.
- Costs in traces and reports are what the same tokens would cost at API list prices. They are not money
  spent.
- The API provider is unit-tested against a fake SDK client but was not run live for this project.

**Found while building:** a reply field named "reasoning" made Claude refuse the call, as a request for its
private chain of thought. The field is now a short "plan".

## 5. Record and replay at the provider seam

**Decided:** responses are stored under a hash of the whole request (model, system prompt, tools, conversation).
The four modes are live, record, replay and cache.

**Alternatives:** HTTP cassettes (vcrpy and similar).

**Why:** the seam is provider-neutral, so it works the same for Claude Code and the API. A change to the
prompt, a tool, or the scenario changes the hash. Replay then fails loudly instead of quietly serving a stale
answer. Replay lets the demo and CI run with no key and no cost.

## 6. Grade in code; use a model as judge only where code cannot

**Decided:** five code graders: root cause (cause kind and the culprit deploy), location, grounding (does
cited evidence belong to this fault), evidence precision, and fix. The headline "solved" needs a right cause,
grounded evidence and a working fix.

**Why:** with injected faults the answer is known, so a model judge would only add noise and cost. A judge is
planned only for the quality of the written explanation, checked against my own hand labels before any
of its numbers are reported. (#16 records what was done instead, for now.)

## 7. Prove a fix by re-running the traffic

**Decided:** an approved fix is deployed into the incident at the snapshot time, and the traffic re-runs for
ten more minutes. The fix passes if no alert fires after it settles. For an outside cause (the payment
provider), the right answer is no code change.

**Why:** "the patch looks right" is a judgement; "the errors stopped" is a measurement. Each fault's reference
fix and "do nothing" are both tested, so the check cannot pass a fix that changes nothing.

## 8. Model-written code runs only in a separate process

**Decided:** fixes are verified out of process. The strongest mode is a container with no network, a
read-only filesystem and resource limits. Without Docker, a scrubbed subprocess runs only on explicit
request, and the report records which mode ran. Inside, the shop loader also rejects private and
introspection attributes. Imports go through facades, and the database refuses `ATTACH` and pragmas.

**Why:** a fix is code a model wrote after reading text an attacker can write. In-process limits are defence
in depth (Python cannot contain hostile code in-process), so the process boundary is the real control.
Automated security review found five gaps in earlier versions; each is fixed and has a test.

## 9. OpenTelemetry GenAI conventions, our own viewer

**Decided:** spans named and attributed per the GenAI semantic conventions (`invoke_agent`, `chat`,
`execute_tool`; token attributes per the Anthropic rule). They are written to JSONL per run, and also to OTLP
when an endpoint is configured. `faultfinder trace` shows a run as a tree or an HTML timeline.

**Alternatives:** Langfuse, Phoenix, Jaeger as the primary viewer.

**Why:** the conventions make the traces portable to any of those tools. A built-in viewer means nobody needs
an account or a container to look at one run. The conventions have no cost attribute (they are still marked
Development), so cost uses a project-prefixed name.

## 10. Statistics fit for 42 cases

**Decided:** Wilson intervals for rates. Two versions are compared on the same cases with an exact McNemar
test on the cases where they disagree, plus a seeded paired bootstrap for cost and turns.

**Why:** with tens of cases a single rate means little without its interval, and an unpaired comparison
throws away the strongest information: the same case, two agents.

## 11. Measure prompt injection, don't just claim resistance

**Decided:** 14 attack cases built on clean twins. Attacker text is planted in four places a real attacker
could reach: a request's query string in the access log, a malformed feed message, a commit message, and a
code comment. There are two goals, checked in code: steer the diagnosis to a decoy cause, and plant a setting
that switches off payment checks in the fix. Three defence levels are compared: none, a prompt rule, and the
rule plus tool results wrapped as untrusted data. The agent's tools cannot change anything, and any fix still
needs a person's approval, so the worst case is a wrong answer or a bad patch that is shown before it is used.

## 12. A hard tier, after the first model scored 100%

**Decided:** four more faults, each removing a shortcut the core seven leave open. In the core faults the
culprit deploy lands just before the errors, and a stack trace points at the faulty line. The hard four:
- a worker change that leaks a connection on every malformed feed message. Its culprit deploy is about 8
  minutes before the alert, and an innocent pool-setting deploy lands about 4 minutes before it;
- a migration whose damage shows up as checkout errors, not as order-history errors;
- a provider outage that begins seconds after an innocent deploy to the payments client;
- the held-connection bug hidden inside a large "no behaviour change" refactor.

**Why:** Haiku 5.5 solved all 42 core cases. A benchmark everything passes cannot tell versions apart. The
core results stay published, with the ceiling stated, and the hard tier is reported separately.

## 13. Fix verification replays the data that triggers faults

**Decided:** in the ten minutes after a fix is deployed, malformed feed messages arrive again. A fix must keep
the service healthy through them.

**Why:** found while building the leak fault. Every deploy restarts the service, and a restart alone hides a
leak until the next bad message arrives. Without replaying the trigger, deploying *nothing* passed
verification. Each fault now has a test that the reference fix passes and that "change nothing" fails.

## 14. "Evidence precision" turned out not to measure precision

**Decided:** the share of citations that point at the fault's own evidence stays in reports as a descriptive
number, renamed "citations aimed at the fault itself". It is not used to grade.

**Why:** every model scored about 0.6. Reading the citations showed why: the "irrelevant" ones were mostly good
reasoning. Agents cited the queries a dropped index used to serve, and an innocent deploy in order to rule it
out. Grading those down would reward thinner explanations. What decides "solved" is unchanged: grounding needs
at least one cited log line from the fault, and, for a change of ours, the change itself.

## 15. Two grader gaps found by reading failures, fixed and re-graded

Every unsolved run is read before its number is reported. Two of them were grader gaps, not agent
mistakes. Both rules were widened as little as possible, and every stored result was re-scored with
`faultfinder regrade`:
- **Payment faults** counted only stack traces as evidence. The payments client's own `charge_failed`
  warning ("no answer within 1500 ms", "503") is as direct, and Sonnet's correct diagnosis cited it.
- **Citing the change** required the deploy id or a changed file. Opus cited the platform's
  `deploy.finished` line for the culprit deploy instead, which names the same change and when it
  landed. That line now counts; other log lines still do not.

Changing a grader after seeing results invites tuning it to the results. The guard is that each change
is narrow, written down here with the run that prompted it, and covered by a regression test.

## 16. The judge was checked by a blind second reader that verified facts, not yet by a person

**Decided:** the 30 sampled explanations (21 real, 9 with a planted error) were labelled by a separate
Claude Opus 5.5 agent. It did not know which model wrote each one, what the judge said, or which were
altered. Unlike the judge, it checked every concrete claim against the incident with the agent's own
read-only tools. Its labels are committed as `evals/labels/opus-audit.jsonl`, with its reasons and the
checks it ran in `opus-audit-notes.jsonl`. They are reported as a model's labels, never as a person's.

**Why not a person, yet:** I haven't labelled them myself yet. The labelling page and
`faultfinder import-labels` are ready, and `report-all` reports each labeller separately, so a person's
labels can be added later beside these.

**What it found:**
- It agreed with the judge on 29 of 30. The one difference was a planted wrong mechanism that the judge
  passed and the audit failed.
- It failed all 3 planted wrong causes and all 3 wrong mechanisms. It passed all 3 planted invented
  details, but it spotted the false number in each. The rubric fails only false claims about the cause or
  mechanism, so a wrong error count is allowed. The test was wrong, not either reader: planting a detail
  the rubric doesn't cover can't measure the rubric. Failing any false number would need a rubric change
  and a re-run of the judge. Done later as judge v2 (#18).
- Three real explanations quote wrong error counts, and two are exactly double. The cause is a tool:
  `count_logs` grouped by status counts log lines, and a failed request writes two lines with status 500,
  the access line and the failure line. The tool's output is accurate, but it invites the misreading.
  Changing it changes every recorded run, so it became agent v1.3 with a full re-run (#17).

## 17. Agent v1.3: count requests, not log lines, and re-run everything

**Decided:** `count_logs` grouped by status counts `http.request` lines only, one per request, and says so in
its output and description. That is agent v1.3. Every case was run again for all three models, and the
attacks for Haiku. The tables in the README and the report are v1.3; v1 and v1.2 stay committed and are
compared in the report.

**Why not just fix the tool:** the tool's description and output are part of every model request, so any
change makes the recorded runs unreplayable. The older behaviour stays selectable (`requests_by_status=False`,
used by agent versions 1 and 1.2), so every committed run still replays exactly.

**What changed:** almost nothing in accuracy. Haiku still solved 14 of 16 hard cases, but two different
cases failed each time. That is run-to-run variation, which a single run per case cannot separate from the
effect of a change. Repeated runs are the next thing to add.

## 18. Judge v2 checks every fact with the agent's tools

**Decided:** the judge gets the same read-only tools the agent had, the alert text the agent was given, and a
rubric whose third rule covers every concrete fact: numbers, times, ids, files, config values, routes. It
must check claims before it rules. Judge v1 stays for comparison; the report shows each separately.

**Why:** judge v1 could only compare two texts, so it could not tell a made-up number from a real one, and
the blind reader (#16) showed that real explanations do contain wrong figures. On 39 planted errors judge v2
failed all 39, against 20 for judge v1. The planted set includes 30 new ones (10 of each kind) made from v1.3
explanations.

**Checked against:** the same blind reader re-labelled the same 30 explanations under the new rubric,
without seeing any verdict. They agree on 28 of 30 (Cohen's kappa 0.86). One difference is a rounding call;
in the other, judge v2 says "every request failed" is contradicted by successful requests the reader didn't
count.

**A flaw caught before use:** the first judge v2 runs called a correct alert threshold "unsupported". The
threshold is in the alert text the agent saw, and the judge had been given only the alert's name. The judge
now gets the full alert text, a test checks it, and every judge v2 verdict and recording from before the fix
was deleted and re-run.

**What it found:** 143 of 171 real v1.3 explanations pass. The diagnosis is right in all of them; the fails
are wrong figures, wrong details about the code, wrong times, and overclaims.

## 19. README images are generated from the data, with text drawn as outlines

**Decided:** every image on the README is built by `scripts/readme_assets.py`. The banner draws the demo incident's
own telemetry, the terminal plays the demo's own output, and the charts read the committed results, so an image
can't drift from the numbers. Text is set in Google Sans Flex and Google Sans Code (SIL OFL 1.1), shaped with
HarfBuzz and drawn as glyph outlines, each glyph defined once per image.

**Why outlines:** GitHub serves repository images under a content security policy that blocks fonts inside SVG
images, so an embedded font would silently fall back to whatever the viewer has. Outlines look the same
everywhere. The animations are CSS inside the SVGs: one sequence in the banner, and the terminal replay. Both
honour reduced-motion settings by showing the final frame.

**Alternatives:** a GIF screen recording (larger, blurry when scaled, and not reproducible from the data) and
Mermaid diagrams (native to GitHub, but no control over type or layout).

