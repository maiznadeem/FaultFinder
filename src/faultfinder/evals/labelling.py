"""A blind labelling page for checking the judge against a person.

The page shows explanations in a shuffled order, with the reference explanation and the same rubric the
judge uses. It hides which model wrote each one and how the code graders scored it, so the labels are not
anchored on either. The labeller marks each one pass or fail; the page keeps progress in the browser and
downloads labels keyed by opaque ids. ``faultfinder import-labels`` maps them back to runs with the key file
written beside the page, which the labeller never sees.
"""

from __future__ import annotations

import hashlib
import html
import json
import random
from collections.abc import Sequence

from faultfinder.evals.judge import SYSTEM as RUBRIC
from faultfinder.evals.judge import Label
from faultfinder.evals.runner import CaseResult


def sample(results: Sequence[CaseResult], size: int, seed: int = 0) -> list[CaseResult]:
    """Up to ``size`` explanations, with every unsolved run first so failures are well represented."""
    diagnosed = [r for r in results if r.diagnosis is not None]
    rng = random.Random(seed)
    failed = [r for r in diagnosed if not r.solved]
    passed = [r for r in diagnosed if r.solved]
    rng.shuffle(failed)
    rng.shuffle(passed)
    chosen = (failed + passed)[:size]
    rng.shuffle(chosen)
    return chosen


def item_key(result: CaseResult) -> str:
    """An opaque id for one explanation, so the page carries no model name or other hint."""
    return hashlib.sha256(f"{result.case_id}|{result.agent}".encode()).hexdigest()[:12]


def key_map(items: Sequence[CaseResult]) -> dict[str, dict[str, str]]:
    """Kept beside the page, never shown to the labeller: which run each opaque key stands for."""
    return {item_key(r): {"case_id": r.case_id, "agent": r.agent} for r in items}


def import_labels(downloaded: str, keys: dict[str, dict[str, str]], labeller: str) -> list[Label]:
    """Turn the page's download (opaque keys) into ``Label`` records."""
    labels = []
    for line in downloaded.splitlines():
        if line.strip():
            row = json.loads(line)
            item = keys[row["key"]]
            labels.append(
                Label(case_id=item["case_id"], agent=item["agent"], passed=bool(row["passed"]), labeled_by=labeller)
            )
    return labels


def page(items: Sequence[CaseResult], mechanisms: dict[str, str]) -> str:
    data = [
        {
            "key": item_key(r),
            "reference": mechanisms[r.fault],
            "explanation": r.diagnosis.summary if r.diagnosis else "",
        }
        for r in items
    ]
    rubric = html.escape(RUBRIC.split("\n\n", 1)[1].rsplit("Call submit_verdict", 1)[0].strip())
    payload = json.dumps(data).replace("</", "<\\/")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Label explanations</title><style>{_CSS}</style></head>
<body><main>
<h1>Label explanations</h1>
<p class="lead">For each one, decide whether the engineer's explanation passes the rubric below. You don't see
which model wrote it or how it was graded. Progress saves in this browser; download your labels when done.</p>
<details class="rubric"><summary>Rubric</summary><pre>{rubric}</pre></details>
<div class="bar"><span id="progress"></span><button id="download" disabled>Download labels</button></div>
<div id="items"></div>
</main>
<script>
const ITEMS = {payload};
const KEY = "faultfinder-labels-v1";
let labels = {{}};
try {{ labels = JSON.parse(localStorage.getItem(KEY) || "{{}}"); }} catch (e) {{ labels = {{}}; }}
function save() {{ try {{ localStorage.setItem(KEY, JSON.stringify(labels)); }} catch (e) {{}} }}
function render() {{
  const root = document.getElementById("items");
  root.innerHTML = "";
  ITEMS.forEach((item, n) => {{
    const id = item.key;
    const card = document.createElement("section");
    card.className = "card" + (id in labels ? " done" : "");
    card.innerHTML = `<h2>Explanation ${{n + 1}} of ${{ITEMS.length}}</h2>
      <h3>Reference</h3><p class="ref"></p><h3>Engineer's explanation</h3><p class="exp"></p>
      <div class="choices"><button data-v="1">Pass</button><button data-v="0">Fail</button></div>`;
    card.querySelector(".ref").textContent = item.reference;
    card.querySelector(".exp").textContent = item.explanation;
    card.querySelectorAll("button").forEach(b => {{
      if (id in labels && String(Number(labels[id])) === b.dataset.v) b.classList.add("chosen");
      b.addEventListener("click", () => {{ labels[id] = b.dataset.v === "1"; save(); render(); }});
    }});
    root.appendChild(card);
  }});
  const done = ITEMS.filter(i => i.key in labels).length;
  document.getElementById("progress").textContent = `${{done}} of ${{ITEMS.length}} labelled`;
  document.getElementById("download").disabled = done === 0;
}}
document.getElementById("download").addEventListener("click", () => {{
  const lines = ITEMS.filter(i => i.key in labels).map(i => JSON.stringify({{key: i.key, passed: labels[i.key]}}));
  const blob = new Blob([lines.join("\\n") + "\\n"], {{type: "application/x-ndjson"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "labels.jsonl";
  a.click();
}});
render();
</script></body></html>"""


_CSS = """
:root { --bg: #fafaf8; --card: #ffffff; --fg: #1c1c1a; --muted: #66665f; --line: #e3e2dd;
        --accent: #3d5afe; --pass: #1f7a4d; --fail: #b3261e; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #141413; --card: #1d1d1b; --fg: #ecebe6; --muted: #a09f98; --line: #2f2e2b; --accent: #8c9eff; }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--fg); font: 16px/1.55 system-ui, sans-serif; }
main { max-width: 760px; margin: 0 auto; padding: 24px 16px 64px; }
h1 { font-size: 24px; margin: 0 0 8px; }
h2 { font-size: 14px; color: var(--muted); font-weight: 600; margin: 0 0 12px; }
h3 { font-size: 13px; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); margin: 16px 0 4px; }
.lead { color: var(--muted); }
.rubric pre { white-space: pre-wrap; font: 14px/1.5 system-ui, sans-serif; color: var(--muted); }
.bar { position: sticky; top: 0; display: flex; justify-content: space-between; align-items: center;
       padding: 12px 0; background: var(--bg); border-bottom: 1px solid var(--line); margin-bottom: 16px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 18px; margin: 0 0 16px; }
.card.done { opacity: .72; }
.ref { color: var(--muted); margin: 0; }
.exp { margin: 0; }
.choices { display: flex; gap: 8px; margin-top: 16px; }
button { font: inherit; padding: 8px 18px; border-radius: 8px; border: 1px solid var(--line);
         background: transparent; color: var(--fg); cursor: pointer; min-height: 44px; }
button:disabled { opacity: .4; cursor: default; }
button[data-v="1"].chosen { background: var(--pass); border-color: var(--pass); color: #fff; }
button[data-v="0"].chosen { background: var(--fail); border-color: var(--fail); color: #fff; }
#download { border-color: var(--accent); color: var(--accent); }
"""
