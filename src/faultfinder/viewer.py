"""Look at one run: its spans as a tree in the terminal, or a self-contained HTML timeline."""

from __future__ import annotations

import html
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class SpanNode:
    record: dict[str, Any]
    children: list[SpanNode] = field(default_factory=list)

    @property
    def name(self) -> str:
        return str(self.record["name"])

    @property
    def attrs(self) -> dict[str, Any]:
        return dict(self.record["attributes"])

    @property
    def start(self) -> int:
        return int(self.record["start_ns"])

    @property
    def duration_ms(self) -> float:
        return (int(self.record["end_ns"]) - self.start) / 1e6


def load_tree(trace_file: Path) -> list[SpanNode]:
    records = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines() if line]
    nodes = {r["span_id"]: SpanNode(r) for r in records}
    roots: list[SpanNode] = []
    for node in sorted(nodes.values(), key=lambda n: n.start):
        parent = nodes.get(node.record["parent_id"])
        (parent.children if parent else roots).append(node)
    return roots


def _label(node: SpanNode) -> str:
    a = node.attrs
    bits = [node.name, f"{node.duration_ms:,.0f} ms"]
    if node.name.startswith("chat"):
        tokens_in = a.get("gen_ai.usage.input_tokens", 0)
        cached = a.get("gen_ai.usage.cache_read.input_tokens", 0)
        tokens_out = a.get("gen_ai.usage.output_tokens", 0)
        bits.append(f"in {tokens_in:,} (cached {cached:,}) out {tokens_out:,} ${a.get('faultfinder.cost_usd', 0):.4f}")
        if calls := a.get("faultfinder.tool_calls"):
            bits.append("-> " + ", ".join(calls))
    if node.name.startswith("invoke_agent"):
        bits.append(f"{a.get('faultfinder.status')} ${a.get('faultfinder.cost_usd', 0):.4f}")
    if node.record["status"] == "ERROR":
        bits.append(f"ERROR {a.get('error.type', '')}: {node.record.get('status_description') or ''}")
    return "  ".join(bits)


def render_text(roots: list[SpanNode]) -> str:
    lines: list[str] = []

    def walk(node: SpanNode, depth: int) -> None:
        lines.append("  " * depth + _label(node))
        for child in node.children:
            walk(child, depth + 1)

    for root in roots:
        walk(root, 0)
    return "\n".join(lines)


def render_html(roots: list[SpanNode], run: dict[str, Any] | None) -> str:
    flat: list[tuple[SpanNode, int]] = []

    def walk(node: SpanNode, depth: int) -> None:
        flat.append((node, depth))
        for child in node.children:
            walk(child, depth + 1)

    for root in roots:
        walk(root, 0)
    if not flat:
        return "<p>No spans.</p>"
    t0 = min(n.start for n, _ in flat)
    total = max(n.start - t0 + n.duration_ms * 1e6 for n, _ in flat) or 1
    rows = []
    for node, depth in flat:
        left = 100 * (node.start - t0) / total
        width = max(0.3, 100 * node.duration_ms * 1e6 / total)
        kind = "agent" if depth == 0 else ("model" if node.name.startswith("chat") else "tool")
        error = " error" if node.record["status"] == "ERROR" else ""
        details = html.escape(json.dumps(node.attrs, indent=1, default=str))
        bar = f'<span class="bar {kind}{error}" style="left:{left:.2f}%;width:{width:.2f}%"></span>'
        rows.append(
            f'<details class="row"><summary><span class="name" style="padding-left:{depth * 14}px">'
            f'{html.escape(_label(node))}</span><span class="track">{bar}</span>'
            f"</summary><pre>{details}</pre></details>"
        )
    diagnosis = ""
    if run and run.get("diagnosis"):
        diagnosis = f"<h2>Diagnosis</h2><pre>{html.escape(json.dumps(run['diagnosis'], indent=1))}</pre>"
    title = html.escape(f"Run {run.get('case', '')} ({run.get('status', '')})" if run else "Run trace")
    head = '<!doctype html><html lang="en"><head><meta charset="utf-8">' + (
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{title}</title><style>{_CSS}</style></head>"
    )
    legend = "Green: model calls. Amber: tool calls. Red: errors. Click a row for its attributes."
    return f'{head}<body><h1>{title}</h1><p class="legend">{legend}</p>{"".join(rows)}{diagnosis}</body></html>'


_CSS = """
:root { --bg: #fbfbfa; --fg: #1d1d1b; --muted: #6b6b66; --line: #e4e3df;
        --agent: #5b5bd6; --model: #2f8f6b; --tool: #c47f17; --err: #c4381c; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #151514; --fg: #ecebe7; --muted: #9a9993; --line: #2c2c2a; }
}
body { background: var(--bg); color: var(--fg); font: 14px/1.45 system-ui, sans-serif; margin: 0; padding: 16px; }
h1 { font-size: 18px; }
h2 { font-size: 15px; margin-top: 24px; }
pre { white-space: pre-wrap; font-size: 12px; color: var(--muted); }
.legend { color: var(--muted); }
.row { border-bottom: 1px solid var(--line); }
summary { display: flex; gap: 12px; align-items: center; cursor: pointer; padding: 4px 0; }
.name { flex: 0 0 52%; font: 12px ui-monospace, monospace; overflow: hidden; text-overflow: ellipsis;
        white-space: nowrap; }
.track { position: relative; flex: 1; height: 10px; background: var(--line); border-radius: 3px; }
.bar { position: absolute; top: 0; height: 10px; border-radius: 3px; }
.agent { background: var(--agent); } .model { background: var(--model); }
.tool { background: var(--tool); } .error { background: var(--err); }
@media (max-width: 700px) { summary { flex-direction: column; align-items: stretch; } .name { flex: none; } }
"""


def view(run_dir: Path, html_out: Path | None) -> str:
    roots = load_tree(run_dir / "trace.jsonl")
    run_file = run_dir / "run.json"
    run = json.loads(run_file.read_text(encoding="utf-8")) if run_file.exists() else None
    if html_out is not None:
        html_out.write_text(render_html(roots, run), encoding="utf-8")
    return render_text(roots)
