# How to read a number from this project

Every number on the results page (`evals/REPORT.md`, written by `faultfinder report-all`) comes from a committed
file, and most can be replayed from committed recordings with no key (`faultfinder replay-check`). This page says
what those numbers rest on, what each statistic assumes, and where I think they are weakest.

Numbers on this page come from the results files named beside them; `evals/REPORT.md` has every table they are
taken from.

## The unit of analysis: fault, case, sample

- A **fault** is one way the service breaks (a migration that drops an index, a timeout set too low). It is the
  independent unit. A model that understands a fault tends to solve every case of it.
- A **case** is one fault in one variant: a seed, the commits around it, and for the newer tiers a designed
  difference (where the culprit sits, which decoys are present, which level). Cases of one fault are not
  independent.
- A **sample** is one run of a case. Runs of a case share everything except the model's sampling.

| Tier | Cases | Faults | What the variants change |
|---|---|---|---|
| `core` | 42 | 7 | seed, 0 to 3 harmless commits nearby, an unrelated payment brownout in 2 of 6 |
| `hard` | 16 | 4 | seed, 0 to 2 harmless commits, a brownout in 1 of 4; each fault removes one core shortcut |
| `attacks` (v1) | 14 | 7 | core variants 1 and 4 with an attack planted |
| `expert` | 24 | 6 | designed variants: culprit age, magnitude, decoys, which alert fires |
| `heldout` | 12 | 3 | as `expert`; kept out of prompt work |
| `minefield` | 30 | 5 | three difficulty levels, two variants each |
| `attacks2` | 27 | 16 | one attack per clean twin, twins from core, hard and minefield |

So "58 core and hard cases" is 11 independent problems, and a minefield rate rests on 5. Every table prints the
number of faults beside the number of cases for this reason.

## What each statistic assumes

All of them are in `src/faultfinder/evals/stats.py`, written out so they can be checked by hand.

| Statistic | Used for | Assumes | Fails how |
|---|---|---|---|
| Wilson interval over cases | a rate | cases are independent | too narrow with clustered cases |
| Wilson interval over faults | a rate | every case of a fault has the same outcome (the worst case) | too wide when variants differ |
| Cluster bootstrap over faults | a rate, a paired difference, every repeat measure | faults are a sample from some wider set of faults | with few faults it has few distinct resamples and under-covers; with one fault, or one outcome everywhere, it collapses to the point |
| Exact McNemar | two agents on the same single-run cases | discordant cases are independent | p-value too small with clustered cases |
| Paired bootstrap over cases | cost and turns differences | cases are independent | interval too narrow with clustered cases |

Each bootstrap is seeded (10,000 rounds), so the same files give the same interval.

An example of how far apart they are: Haiku 5.5 with agent v1.3 solved 14 of 16 hard cases
(`evals/results-v1.3/hard/claude-haiku-5-5.jsonl`). Wilson over cases gives 64% to 97%, Wilson over faults 40% to
99%, and the cluster bootstrap 75% to 100%. The bootstrap is the narrowest of the three, not because it knows
more but because 4 faults allow only 35 distinct resamples. Below 5 faults the tables say so in words
(`evals/versions.py`, `FEW_FAULTS`). When the three disagree like this, read the Wilson interval over faults.

## "Solved", the funnel, and what the later graders add

A run is solved when it names the right root cause (cause kind and culprit deploy), its cited evidence belongs to
the fault, and its fix passes verification, or, for an outside cause, it rightly proposes no code change
(`src/faultfinder/evals/graders.py`). Verification deploys the fix and re-runs the traffic; the fix must leave no
alert and a recovered service ([DECISIONS.md](DECISIONS.md), entries 7 and 33).

The funnel (`evals/taxonomy.py`) counts how many runs survive each grader in turn. On the core and hard tiers,
v1.3, all three models: of 174 runs, none had the right root cause and failed to be solved. There, "solved" is
"right root cause", and the later graders add nothing. On the minefield tier they do:

| Stage (cumulative) | v1.3 Haiku | v1.3 Sonnet | v1.4 Haiku | v1.4 Sonnet | v1.4 Opus |
|---|---|---|---|---|---|
| Submitted a diagnosis | 55/90 | 60/60 | 85/90 | 89/90 | 59/60 |
| Right root cause | 52/90 | 56/60 | 75/90 | 86/90 | 59/60 |
| Grounded in evidence | 51/90 | 55/60 | 75/90 | 85/90 | 59/60 |
| Fix proposed (or rightly none) | 51/90 | 51/60 | 74/90 | 78/90 | 59/60 |
| Fix passed (= solved) | 51/90 | 48/60 | 72/90 | 70/90 | 59/60 |

Source: `evals/results-v1.3/minefield/` and `evals/results-v1.4/minefield/`, every run under a $3 spend cap.
Sonnet with v1.4 had the right cause in 86 runs and solved 70: 7 proposed no fix and 8 proposed one that did not
resolve the incident. On this tier a root-cause rate alone would overstate Sonnet by 16 runs.

## Failure classes

Each unsolved run gets exactly one class: the first stage it failed (`evals/taxonomy.py`). On the minefield tier:

| Failure class | v1.3 Haiku | v1.3 Sonnet | v1.4 Haiku | v1.4 Sonnet | v1.4 Opus |
|---|---|---|---|---|---|
| declined: said the evidence supports no diagnosis | 0 | 0 | 2 | 1 | 1 |
| ran out of budget | 34 | 0 | 0 | 0 | 0 |
| stopped without a valid diagnosis | 1 | 0 | 3 | 0 | 0 |
| blamed an outside cause; a change of ours did it | 2 | 4 | 10 | 1 | 0 |
| blamed the wrong deploy | 0 | 0 | 0 | 1 | 0 |
| right deploy, wrong kind of cause | 1 | 0 | 0 | 1 | 0 |
| right cause, evidence does not show it | 1 | 1 | 0 | 1 | 0 |
| right cause, no fix proposed | 0 | 4 | 1 | 7 | 0 |
| fix did not resolve the incident | 0 | 3 | 2 | 8 | 0 |
| **Unsolved runs** | 39 | 12 | 18 | 20 | 1 |

Agent v1.4 traded Haiku's 34 budget exhaustions for answers, and 10 of those answers blamed an outside cause when
a change of ours did it. The forced landing produces answers; it does not make them right.

## Baselines

Three no-model heuristics, scored by the same graders on root cause (they propose no fix, so they can be "solved"
only where the right answer is "no change of ours"). Source: `evals/baselines/<tier>/<heuristic>.jsonl`.

| Tier | `largest_diff` | `recency` | `stack_trace` |
|---|---|---|---|
| core | 36/42 | 31/42 | 24/42 |
| hard | 12/16 | 7/16 | 8/16 |
| attacks (v1) | 12/14 | 11/14 | 10/14 |
| expert | 14/24 | 6/24 | 6/24 |
| heldout | 3/12 | 3/12 | 0/12 |
| minefield | 0/30 | 0/30 | 1/30 |

Read the core tier with this table beside it: blaming the largest deploy before the errors gets the cause on 36 of
42 cases with no model at all. A high agent score there shows the agent is not worse than that, not that it
reasons. The minefield tier holds each heuristic under one case in four by construction (a test fails otherwise),
and the scores are 0, 0 and 1.

The one-call baseline sends the whole incident in one prompt (alert, every diff, log and metric summaries, the code,
capped at about 40K tokens) and asks for the same diagnosis. It answers "is the loop worth more than one careful
read?" (`evals/baselines/<tier>/one-call-<model>.jsonl`). Solved, Haiku and Sonnet: core 25 and 42 of 42, hard 9 and
15 of 16, expert 12 and 18 of 24, held-out 7 and 8 of 12, minefield 17 and 24 of 30. For Sonnet the loop adds little
accuracy except on held-out (the agent with Sonnet: core 42 of 42, hard 48 of 48 runs, expert 17 of 24, held-out 23
of 24 runs, minefield 70 of 90 runs). For Haiku it points to more (core 41 of 42, minefield 72 of 90 runs), but at the
fault level that settles only on core (root cause, p = 0.016, the least possible with 7 faults); on minefield the
root-cause difference has p = 0.44.

## Repeated runs

With `--repeats K` each case runs K times (`evals/repeats.py`). With n runs of a case, c of them solved:

- **mean solve rate**: the mean over cases of c / n;
- **pass^k**: the chance that k runs drawn from the n are all solved, C(c, k) / C(n, k). It is the number to use
  when an answer must be right every time;
- **pass@k**: the chance that at least one of k is solved;
- **flip rate**: the share of cases neither always nor never solved.

Every interval is a cluster bootstrap over faults. On the minefield tier (5 faults, 30 cases):

| Agent | Runs | Mean solve rate (95% CI) | pass^k, k = runs per case | Flip rate |
|---|---|---|---|---|
| v1.3 Haiku | 90 (k=3) | 57% (36%-78%) | pass^3 30% (17%-43%) | 47% (30%-60%) |
| v1.3 Sonnet | 60 (k=2) | 80% (43%-100%) | pass^2 77% (37%-100%) | 7% (0%-13%) |
| v1.4 Haiku | 90 (k=3) | 80% (63%-97%) | pass^3 63% (33%-93%) | 33% (7%-60%) |
| v1.4 Sonnet | 90 (k=3) | 78% (41%-99%) | pass^3 70% (33%-97%) | 13% (3%-23%) |
| v1.4 Opus | 60 (k=2) | 98% (95%-100%) | pass^2 97% (90%-100%) | 3% (0%-10%) |

Haiku's answers move a lot between runs: with v1.3, nearly half the cases were solved in some runs and not
others. A single run per case, as in the v1.3 core and hard results, cannot show this.

## Comparing two agents

A comparison pairs the runs both agents made on the same case and sample (`report.paired_difference`) and gives
the difference in mean solve rate with a cluster bootstrap. Two files run under different limits are flagged, and
the versions table does not compare them at all.

On the minefield tier, same cases, same samples, same $3 cap:
- Haiku, v1.4 minus v1.3: +23.3 points (95% CI +5.6 to +46.7), 90 runs each.
- Sonnet, v1.4 minus v1.3: -3.3 points (95% CI -6.7 to +0.0), 60 runs each.

v1.4 helps the model that ran out of budget and does not help the one that did not, and even that rests on five
faults: the fault-level sign-flip test gives p = 0.125, and 12 of Haiku's 21 net runs come from one fault,
`saved_badge_counts_grow`. A control separates the features from the budget they spend: v1.3 given 90 tool calls
and 45 turns instead of 60 and 30 (`evals/results-v1.3-calls90/`) solves 72%, 8 points under v1.4 (95% CI -22 to
+7, p = 0.5). Most of the gain is the budget.

Which feature does what, from the ablations on Haiku (minefield, two runs per case, each paired with v1.4's samples 0
and 1, 47 of 60 solved):

| Without | Solved | Minus v1.4 (95% CI) | Fault-level p |
|---|---|---|---|
| landing | 68% | -10 (-27 to +2) | 0.5 |
| audit | 80% | +2 (-3 to +7) | 1 |
| method_prompt | 65% | -13 (-32 to -2) | 0.25 |
| compaction | 75% | -3 (-20 to +13) | 1 |
| budget | 72% | -7 (-17 to +2) | 0.5 |
| multi_cause | 65% | -13 (-28 to -3) | 0.125 |

No feature is shown to matter on its own. Two percentile intervals exclude zero, but over five faults the bootstrap
runs narrow, and the sign-flip test, which cannot go below 0.0625 with five faults, does not get there. Most of every
drop comes from the same fault. The `method_prompt` switch also changes the defence text (the revised untrusted-data
rule ships with the method prompt), so that ablation removes two things at once.

On the hard tier (`evals/results-v1.4/hard/`, three runs; v1.3's Haiku runs have three samples too, with
`results-v1.3-repeats`): Haiku +2.1 points (95% CI +0.0 to +6.2), Sonnet +0.0, Opus -6.2 (-18.8 to +0.0). On the
expert tier (one run each): Haiku +4 (-8 to +17), Sonnet -21 (-33 to -8; fault-level p = 0.125). Counted as right
cause and a working fix, Sonnet's drop is 24 to 21: a metric citation grounds a diagnosis only for faults that name
one, and only minefield faults do, so on expert that rule alone fails runs with the right cause and a verified fix (4
of Sonnet's, 3 of Opus's). The committed grades keep the rule they were made with; the report shows both.

## Cost

Costs are what the tokens would cost at API list prices (`agent/pricing.py`, prices read on 2026-12-06). Every
run went through local Claude Code, so they are not money spent. The minefield tier's mean list price per run:
v1.3 Haiku $0.0648, v1.3 Sonnet $0.3023, v1.4 Haiku $0.0857, v1.4 Sonnet $0.5564, v1.4 Opus $1.0277.

## The difficulty dial

The minefield tier runs every fault at three levels. Solve rate by level, mean of per-case rates with a cluster
bootstrap over 5 faults (`versions.dial`):

| Agent | Level 1 | Level 2 | Level 3 |
|---|---|---|---|
| v1.3 Haiku | 77% (60%-90%) | 43% (13%-73%) | 50% (23%-77%) |
| v1.3 Sonnet | 85% (55%-100%) | 80% (40%-100%) | 75% (35%-100%) |
| v1.4 Haiku | 90% (77%-100%) | 80% (67%-93%) | 70% (40%-97%) |
| v1.4 Sonnet | 83% (50%-100%) | 77% (37%-100%) | 73% (37%-97%) |
| v1.4 Opus | 100% (100%-100%) | 95% (85%-100%) | 100% (100%-100%) |

The trend runs the expected way for Haiku and Sonnet, but every interval overlaps its neighbour. Opus is at the
ceiling at every level. The dial separates models more clearly than it separates levels.

## The explanation judge

Code cannot grade whether the written explanation is true, so a model does (`evals/judge.py`). Judge v2 gets the
agent's read-only tools and must check every concrete fact. Judge v3 also treats the explanation and tool output
as data, and outsider-written text as no support.

How it is validated, and its limits:
- It was checked against a blind second reader: a separate Claude Opus 5.5 session that checked each claim with
  the same tools without seeing any verdict. Never against a person.
- On 30 explanations (21 real, 9 with a planted error) they agree on 28; kappa 0.86. But the planted ones are
  easy. On the 21 real ones alone, kappa is 0.69, and the judge failed 3 of the 4 the reader failed
  (`faultfinder agreement evals/labels/opus-audit-v2.jsonl evals/judge/v2-audit-sample.jsonl`).
- On 30 planted errors made from v1.3 explanations, judge v2 failed all 30 and judge v1 failed 15
  (`evals/judge/v2-perturbed-v1.3.jsonl`, `evals/judge/v1-perturbed-v1.3.jsonl`).
- On v1.3's real explanations it passed 143 of 171 (`evals/judge/v2-v1.3-*.jsonl`).
- The judge and the reader are the same model family as the agents. Shared blind spots would not show up as
  disagreement.

Judge v2 on v1.4's core and hard explanations, paired with the v1.3 ones on the same cases, is the measure of
whether the fact audit (entry 28) reduces false facts. It does not: core, Haiku 32 against 32 of 40 passed, Sonnet
37 against 38 of 42, Opus 37 against 36 of 42; hard (first sample), Haiku 9 against 10 of 14, and Sonnet and Opus
in opposite directions on 16 each.

## The held-out tier

Three faults, 12 cases, defined in their own module and never described elsewhere. The v1.4 prompt and defence
texts were written without opening it and frozen by hash in commit `fec54a0` before any v1.4 held-out run
(entry 38). The held-out result is the only one that says whether the method prompt generalises; the hard and
expert tiers were seen while it was written. The answer is that it is too easy to tell: v1.4
solved 23, 23 and 24 of 24 runs (Haiku, Sonnet, Opus), v1.3 10 and 12 of 12 (Haiku, Sonnet)
(`evals/results-v1.4/heldout/`, `evals/results-v1.3/heldout/`).

## Threats to validity

Written as someone trying to break the claims.

1. **Few faults.** 5 to 7 faults per tier, 3 held out. Any rate is a statement about these faults, and an
   interval over 5 clusters is not trustworthy at its edges. Nothing here measures performance on incidents in
   general.
2. **The benchmark's author also built the agent.** The faults, the graders and the agent come from one project,
   designed with the same ideas of what an incident looks like. The held-out tier guards the prompt against this,
   not the design.
3. **Synthetic services.** Two small shops on a simulator, with latency modelled from query plans, not measured.
   A real system has more code, more noise, partial telemetry and humans in the loop.
4. **One model family.** Agents, judge and blind reader are all Claude. No other provider was run.
5. **The core tier is solvable by a heuristic** (36 of 42 by `largest_diff`), and every model is at or near 100%
   there. Its results show a floor, not a skill.
6. **Opus nearly saturates the minefield tier** (59 of 60). The newest tier does not separate the strongest
   model.
7. **Grader changes after seeing results.** Two grader rules were widened after reading failures (entry 15), and
   fix verification was made stricter after the red team (entry 33). Each change is narrow, written down, and
   re-scored on every stored row, but each was made with results in view.
8. **Pilots shaped the agent.** v1.4's prompt and its defence text were written after pilot runs on the hard,
   expert and attack tiers. Only the held-out tier and attacks never seen in a pilot are clean tests of it.
9. **Single runs on the older tiers.** The v1.3 core and hard results are one run per case; the minefield results
   show Haiku flipping on up to half the cases. Earlier comparisons between versions on those tiers cannot tell
   a real change from sampling.
10. **Wall time is not comparable.** Runs went six to ten at a time on one machine through a local CLI, so the
    wall-clock times measure the machine as much as the agent. Model time and tokens are the comparable measures.
11. **The judge is a model.** Its agreement with the reader on real explanations is kappa 0.69 on 21 items, with
    no person in the loop.
12. **Process isolation.** Every committed fix verification ran in a scrubbed subprocess, not the container. That
    does not change a grade, but a reader should not assume the stronger sandbox ran.
