"""Tables of the fact-audit study from its committed data: ``evals/analysis/audit-problems.jsonl``.

Every row is one problem the fact audit still reported at the end of a minefield run whose audit "failed" (agent
v1.4), with the verdict it was given. How the rows were made is in ``evals/analysis/AUDIT-STUDY.md``. This script
only counts them, so anyone can check the numbers quoted in the README and the decisions log:

    uv run python scripts/audit_study.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "evals" / "analysis" / "audit-problems.jsonl"
MODELS = ("claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5")
VERDICTS = ("REAL", "UNTRACED", "UNDETERMINED", "EXTRA", "FALSE")


def main() -> None:
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line]
    per_model = Counter(r["model"] for r in rows)
    print(f"{len(rows)} problems in {len({(r['model'], r['run']) for r in rows})} runs\n")
    print("| Verdict | " + " | ".join(m.removeprefix("claude-").removesuffix("-5-5") for m in MODELS) + " |")
    print("|---|" + "---|" * len(MODELS))
    counts = Counter((r["verdict"], r["model"]) for r in rows)
    for verdict in VERDICTS:
        cells = (f"{counts[verdict, m]} ({counts[verdict, m] / per_model[m]:.0%})" for m in MODELS)
        print(f"| {verdict} | " + " | ".join(cells) + " |")
    print(f"| all | {' | '.join(str(per_model[m]) for m in MODELS)} |\n")
    print("| Class | Problems |")
    print("|---|---|")
    for cls, n in sorted(Counter(r["cls"] for r in rows).items()):
        print(f"| {cls} | {n} |")


if __name__ == "__main__":
    main()
