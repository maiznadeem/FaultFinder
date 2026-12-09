# What the fact audit's "failed" verdict is made of

Agent v1.4's fact audit (`src/faultfinder/agent/audit.py`, DECISIONS #28) ends a run as `passed`, `corrected` or
`failed`, and a `failed` diagnosis is still accepted. On the minefield tier it failed in 72 of 90 Haiku runs, 22 of 90
Sonnet runs and 21 of 60 Opus runs. This study asked what those failures consist of: real wrong facts, or the
model's bookkeeping, or the checker being wrong.

## How the rows were made

1. Every `failed` run in `evals/results-v1.4/minefield/` was replayed in strict replay mode from the committed
   recordings (no model call), with the audit's checker observed, to capture the problems it reported at the end of
   the run. 113 of the 115 runs replayed at the time; the other two could not (DECISIONS #41) and were later run
   again, so the study does not cover them.
2. Each of the 875 problems was classified by rules written for this study (`cls` in the data): a value present in
   the data but never traced, a fact listed that the summary does not state, an identifier (log id, line number,
   HTTP status, migration number) read as a measurement, and so on.
3. The 51 problems the rules could not settle (formulas, outsider text, missing quotes, derived figures) were checked
   one by one against the incident's data. That reading was done with a model's help, under the same rules; no
   person labelled these rows.

Verdicts: **REAL**, the summary states something the data does not support or breaks the audit's own outsider rule;
**UNTRACED**, the value is right but the audit did not trace it; **UNDETERMINED**, an approximate or derived figure no
lookup can settle; **EXTRA**, a listed fact the summary does not state; **FALSE**, the checker rejected a true fact
that was adequately sourced.

## Result

`uv run python scripts/audit_study.py` prints the tables from `audit-problems.jsonl`. In short: the 875 problems
come from all three models (Haiku 738, Sonnet 70, Opus 67), and 8 of them are real wrong facts (Haiku 5, Sonnet 1,
Opus 2). Most of Haiku's problems are its own bookkeeping (EXTRA
38%, UNTRACED 21%); most of Sonnet's and Opus's are false alarms of the checker (66% and 84%). The largest false
alarm: after one correction, the model re-lists only the corrected fact and the checker forgets the facts that had
already passed.

## Limits

The classification is this project's own, made after the results were known, and its ambiguous cases were read
with a model's help. The data is committed so each verdict can be checked line by line. The checker fixes this
suggests are not applied to agent v1.4, whose runs are recorded; they belong to a next version.
