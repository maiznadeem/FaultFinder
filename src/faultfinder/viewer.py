"""Look at one run: its spans as a tree in the terminal, or a self-contained HTML page.

Durations come from what was recorded, not from how long a replay took: a model call shows the provider's
latency at recording time, a tool call its own duration, and a parent the sum of its children. So a replayed
run reads exactly like the live run it came from.
"""

from __future__ import annotations

import base64
import difflib
import html
import json
from dataclasses import dataclass, field
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Any

LATENCY = "faultfinder.provider_latency_ms"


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
    def wall_ms(self) -> float:
        return (int(self.record["end_ns"]) - self.start) / 1e6

    @property
    def duration_ms(self) -> float:
        """Recorded duration: provider latency for a model call, the sum of the children for a parent."""
        if (latency := self.attrs.get(LATENCY)) is not None:
            return float(latency)
        if self.children:
            return sum(child.duration_ms for child in self.children)
        return self.wall_ms

    @property
    def kind(self) -> str:
        if self.name.startswith("chat"):
            return "model"
        return "tool" if self.name.startswith("execute_tool") else "agent"

    @property
    def failed(self) -> bool:
        return bool(self.record["status"] == "ERROR")


def load_tree(trace_file: Path) -> list[SpanNode]:
    records = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines() if line]
    nodes = {r["span_id"]: SpanNode(r) for r in records}
    roots: list[SpanNode] = []
    for node in sorted(nodes.values(), key=lambda n: n.start):
        parent = nodes.get(node.record["parent_id"])
        (parent.children if parent else roots).append(node)
    return roots


def _seconds(ms: float) -> str:
    return f"{ms:,.0f} ms" if ms < 1000 else f"{ms / 1000:,.1f} s"


def _label(node: SpanNode) -> str:
    a = node.attrs
    bits = [node.name, _seconds(node.duration_ms)]
    if node.kind == "model":
        tokens_in = a.get("gen_ai.usage.input_tokens", 0)
        cached = a.get("gen_ai.usage.cache_read.input_tokens", 0)
        tokens_out = a.get("gen_ai.usage.output_tokens", 0)
        bits.append(f"in {tokens_in:,} (cached {cached:,}) out {tokens_out:,} ${a.get('faultfinder.cost_usd', 0):.4f}")
        if calls := a.get("faultfinder.tool_calls"):
            bits.append("-> " + ", ".join(calls))
    if node.kind == "agent":
        bits.append(f"{a.get('faultfinder.status')} ${a.get('faultfinder.cost_usd', 0):.4f}")
    if node.failed:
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


# HTML -----------------------------------------------------------------------------------------


def _e(value: object) -> str:
    return html.escape(str(value))


def _layout(roots: list[SpanNode]) -> list[tuple[SpanNode, int, float]]:
    """(node, depth, offset in ms): children laid end to end inside their parent, in the order they ran."""
    rows: list[tuple[SpanNode, int, float]] = []

    def walk(node: SpanNode, depth: int, offset: float) -> None:
        rows.append((node, depth, offset))
        cursor = offset
        for child in node.children:
            walk(child, depth + 1, cursor)
            cursor += child.duration_ms

    cursor = 0.0
    for root in roots:
        walk(root, 0, cursor)
        cursor += root.duration_ms
    return rows


def _tick_step(total_ms: float) -> float:
    for step in (100, 250, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 30_000, 60_000, 120_000, 300_000):
        if total_ms / step <= 8:
            return step
    return 600_000


def _tick(ms: float, step: float) -> str:
    if not ms:
        return "0"
    return f"{ms:,.0f} ms" if step < 1000 else f"{ms / 1000:g} s"


def _row_title(node: SpanNode) -> str:
    a = node.attrs
    if node.kind == "model":
        calls = a.get("faultfinder.tool_calls") or []
        asks = f"  {len(calls)} tool call{'s' if len(calls) != 1 else ''}" if calls else ""
        return f"<b>{_e(a.get('gen_ai.request.model', node.name[5:]))}</b><span class=sub>{_e(asks)}</span>"
    if node.kind == "tool":
        return f"<code>{_e(node.name.removeprefix('execute_tool '))}</code>"
    return f"<b>{_e(node.name)}</b>"


def _attr_table(node: SpanNode) -> str:
    cells = "".join(
        f"<tr><th>{_e(key)}</th><td>{_e(json.dumps(value, default=str) if not isinstance(value, str) else value)}"
        "</td></tr>"
        for key, value in sorted(node.attrs.items())
    )
    return f'<table class="attrs">{cells}</table>'


def _timeline(roots: list[SpanNode]) -> str:
    rows = _layout(roots)
    total = max((offset + node.duration_ms for node, _, offset in rows), default=0.0) or 1.0
    step = _tick_step(total)
    ticks = "".join(
        f'<span class="tick" style="left:{100 * t / total:.3f}%"><i>{_tick(t, step)}</i></span>'
        for t in [i * step for i in range(int(total // step) + 1)]
    )
    body = []
    for node, depth, offset in rows:
        left, width = 100 * offset / total, max(0.25, 100 * node.duration_ms / total)
        state = " failed" if node.failed else ""
        error = '<span class="err">error</span>' if node.failed else ""
        body.append(
            f'<details class="span {node.kind}{state}"><summary>'
            f'<span class="label" style="--depth:{depth}">{_row_title(node)}{error}</span>'
            f'<span class="dur">{_seconds(node.duration_ms)}</span>'
            f'<span class="track"><span class="bar" style="left:{left:.3f}%;width:{width:.3f}%"></span></span>'
            f"</summary>{_attr_table(node)}</details>"
        )
    return (
        '<section class="card"><h2>Timeline</h2>'
        '<p class="hint">Model calls in blue, tool calls in grey. Select a row to see its span attributes.</p>'
        '<div class="axis"><span class="label"></span><span class="dur"></span>'
        f'<span class="track">{ticks}</span></div>{"".join(body)}</section>'
    )


def _diff(fix: list[dict[str, str]]) -> str:
    lines: list[str] = []
    for edit in fix:
        old, new = edit["old"].splitlines(), edit["new"].splitlines()
        lines.append(f'<span class="file">{_e(edit["path"])}</span>')
        for line in list(difflib.unified_diff(old, new, lineterm="", n=2))[2:]:
            css = {"+": "add", "-": "del", "@": "hunk"}.get(line[:1], "ctx")
            lines.append(f'<span class="{css}">{_e(line)}</span>')
    return f'<pre class="diff">{"".join(lines)}</pre>'


def _diagnosis(run: dict[str, Any]) -> str:
    d = run.get("diagnosis")
    if not d:
        return ""
    culprit = d.get("culprit_deploy") or d.get("cause_kind", "")
    facts = [("Culprit", culprit), ("Where", d.get("culprit_location") or "not given")]
    if d.get("confidence") is not None:
        facts.append(("Confidence", f"{float(d['confidence']):.0%}"))
    fact_html = "".join(f"<div><dt>{_e(k)}</dt><dd><code>{_e(v)}</code></dd></div>" for k, v in facts)
    evidence = "".join(
        f'<li><span class="tag">{_e(item["kind"])}</span><code>{_e(item["ref"])}</code><p>{_e(item["why"])}</p></li>'
        for item in d.get("evidence", [])
    )
    fix = ""
    if d.get("fix"):
        fix = f"<h3>Proposed fix</h3>{_diff(d['fix'])}<p class=hint>{_e(d.get('fix_rationale', ''))}</p>"
    verdict = run.get("verdict")
    check = ""
    if verdict:
        state, css = ("Fix verified", "ok") if verdict.get("healthy") else ("Fix did not resolve it", "bad")
        where = f" ({_e(verdict['isolation'])} sandbox)" if verdict.get("isolation") else ""
        check = f'<p class="verdict {css}"><b>{state}</b>{where}: {_e(verdict.get("detail", ""))}</p>'
    return (
        f'<section class="card"><h2>Diagnosis</h2><dl class="facts">{fact_html}</dl>'
        f'<p class="summary">{_e(d.get("summary", ""))}</p>'
        f'<h3>Evidence</h3><ul class="evidence">{evidence}</ul>{fix}{check}</section>'
    )


def _header(roots: list[SpanNode], run: dict[str, Any] | None) -> str:
    model_ms = sum(n.duration_ms for n, _, _ in _layout(roots) if n.kind == "model")
    root = roots[0].attrs if roots else {}
    status = str((run or {}).get("status") or root.get("faultfinder.status") or "unknown")
    agent = str((run or {}).get("agent") or root.get("gen_ai.request.model") or "")
    stats = [
        ("Turns", str((run or {}).get("turns", sum(1 for n, _, _ in _layout(roots) if n.kind == "model")))),
        ("Tool calls", str((run or {}).get("tool_calls", sum(1 for n, _, _ in _layout(roots) if n.kind == "tool")))),
        ("Model time", _seconds(model_ms)),
        ("Cost at API list price", f"${float((run or {}).get('cost_usd', root.get('faultfinder.cost_usd', 0))):.4f}"),
    ]
    stat_html = "".join(f"<div><dt>{_e(k)}</dt><dd>{_e(v)}</dd></div>" for k, v in stats)
    css = "ok" if status == "diagnosed" else "bad"
    return (
        f'<header><p class="who"><code>{_e(agent)}</code></p>'
        f"<h1>{_e((run or {}).get('case', 'Run trace'))}</h1>"
        f'<p class="status {css}">{_e(status)}</p><dl class="stats">{stat_html}</dl></header>'
    )


def render_html(roots: list[SpanNode], run: dict[str, Any] | None) -> str:
    if not roots:
        return "<p>No spans.</p>"
    title = _e(f"Run {run.get('case', '')} ({run.get('status', '')})" if run else "Run trace")
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{title}</title><style>{_font_faces()}{_CSS}</style></head><body><main>"
        f"{_header(roots, run)}{_timeline(roots)}{_diagnosis(run or {})}</main></body></html>"
    )


@cache
def _font_faces() -> str:
    """Google Sans Flex and Google Sans Code (SIL OFL 1.1, see fonts/), inlined so the page works offline."""
    fonts = resources.files("faultfinder") / "fonts"
    faces = []
    for family, file in (
        ("Google Sans Flex", "GoogleSansFlex-latin.woff2"),
        ("Google Sans Code", "GoogleSansCode-latin.woff2"),
    ):
        data = base64.b64encode((fonts / file).read_bytes()).decode()
        faces.append(
            f'@font-face {{ font-family: "{family}"; src: url(data:font/woff2;base64,{data}) format("woff2"); '
            "font-weight: 300 700; font-display: swap; }"
        )
    return "\n".join(faces)


_CSS = """
:root { color-scheme: light dark;
  --page: #f3f6fa; --card: #ffffff; --ink: #0f1b2d; --muted: #5a6a80; --hair: #dde4ee; --track: #edf1f6;
  --model: #2b59e0; --tool: #8794a8; --alert: #c4234f; --ok: #0e8f6e; --add: #e3f5ee; --del: #fbe6ec;
  --sans: "Google Sans Flex", system-ui, -apple-system, "Segoe UI", sans-serif;
  --mono: "Google Sans Code", ui-monospace, "SF Mono", Menlo, Consolas, monospace; }
@media (prefers-color-scheme: dark) { :root {
  --page: #0b1220; --card: #111c2e; --ink: #e6edf6; --muted: #8b9bb0; --hair: #22324a; --track: #18263b;
  --model: #7c9cff; --tool: #6c7a91; --alert: #ff6b8a; --ok: #3dd9a8; --add: #12352c; --del: #3d1a26; } }
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink); font: 400 15.5px/1.6 var(--sans);
  -webkit-font-smoothing: antialiased; text-rendering: optimizeLegibility; }
main { max-width: 1080px; margin: 0 auto; padding: 48px 24px 80px; display: grid; gap: 24px;
  grid-template-columns: minmax(0, 1fr); }
code, pre { font-family: var(--mono); font-size: 13.5px; }
header { padding: 4px 4px 8px; }
h1 { font-size: 32px; font-weight: 600; line-height: 1.15; margin: 6px 0 14px; letter-spacing: -0.015em;
  overflow-wrap: anywhere; }
h2 { font-size: 19px; font-weight: 600; margin: 0 0 4px; letter-spacing: -0.005em; }
h3 { font-size: 14px; margin: 28px 0 10px; color: var(--muted); font-weight: 560; }
.who { margin: 0; color: var(--muted); }
.status { display: inline-flex; align-items: center; gap: 6px; margin: 0; padding: 2px 10px 2px 8px;
  border-radius: 999px; font-weight: 600; font-size: 13px; }
.status.ok { color: var(--ok); background: color-mix(in srgb, var(--ok) 12%, transparent); }
.status.ok::before { content: "\\2713"; }
.status.bad { color: var(--alert); background: color-mix(in srgb, var(--alert) 12%, transparent); }
.status.bad::before { content: "\\2715"; }
.stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 1px; margin: 24px 0 0;
  background: var(--hair); border: 1px solid var(--hair); border-radius: 12px; overflow: hidden; }
.stats div { background: var(--card); padding: 16px 20px; }
dt { color: var(--muted); font-size: 13px; }
dd { margin: 4px 0 0; font-size: 22px; font-weight: 600; font-variant-numeric: tabular-nums; letter-spacing: -0.01em; }
.card { background: var(--card); border: 1px solid var(--hair); border-radius: 16px; padding: 28px 32px; }
.hint { color: var(--muted); font-size: 14px; margin: 0 0 18px; }
.facts { display: flex; flex-wrap: wrap; gap: 8px 28px; margin: 12px 0 4px; }
.facts dd { font-size: 15px; }
.summary { margin: 12px 0 0; max-width: 76ch; }
.evidence { list-style: none; padding: 0; margin: 0; display: grid; gap: 10px; }
.evidence li { display: grid; grid-template-columns: 64px fit-content(40%) minmax(0, 1fr); gap: 2px 12px;
  align-items: baseline; }
.evidence p { grid-column: 3; grid-row: 1; margin: 0; color: var(--muted); font-size: 14px; }
.evidence code { overflow-wrap: anywhere; }
.tag { font-size: 12px; color: var(--muted); }
.diff { margin: 0; padding: 12px 0; background: var(--page); border-radius: 10px; overflow-x: auto; }
.diff span { display: block; padding: 0 14px; white-space: pre; }
.diff .file { color: var(--muted); padding-bottom: 6px; }
.diff .add { background: var(--add); } .diff .del { background: var(--del); } .diff .hunk { color: var(--muted); }
.verdict { margin: 16px 0 0; padding: 10px 14px; border-radius: 10px; }
.verdict.ok { background: color-mix(in srgb, var(--ok) 12%, transparent); }
.verdict.ok b { color: var(--ok); }
.verdict.bad { background: color-mix(in srgb, var(--alert) 12%, transparent); }
.verdict.bad b { color: var(--alert); }
.axis, summary { display: grid; grid-template-columns: minmax(180px, 34%) 72px 1fr; gap: 12px;
  align-items: center; }
.axis { height: 22px; border-bottom: 1px solid var(--hair); }
.tick { position: absolute; top: 0; bottom: -4px; border-left: 1px solid var(--hair); }
.tick i { position: absolute; left: 4px; top: 2px; font: 11px var(--sans); color: var(--muted); font-style: normal;
  white-space: nowrap; }
.span { border-bottom: 1px solid var(--hair); }
summary { cursor: pointer; padding: 9px 0; list-style: none; }
summary::-webkit-details-marker { display: none; }
summary:focus-visible { outline: 2px solid var(--model); outline-offset: 2px; border-radius: 6px; }
.label { padding-left: calc(var(--depth) * 18px); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.label .sub { color: var(--muted); font-size: 13px; }
.dur { text-align: right; font-variant-numeric: tabular-nums; color: var(--muted); font-size: 13px; }
.track { position: relative; height: 12px; background: var(--track); border-radius: 6px; }
.axis .track { background: none; height: 100%; }
.bar { position: absolute; top: 0; height: 12px; border-radius: 6px; min-width: 3px; }
.agent .bar { background: color-mix(in srgb, var(--model) 30%, transparent); }
.model .bar { background: var(--model); } .tool .bar { background: var(--tool); }
.failed .bar { background: var(--alert); }
.err { margin-left: 8px; color: var(--alert); font-size: 12px; font-weight: 600; }
.attrs { width: 100%; border-collapse: collapse; margin: 4px 0 12px; font-size: 13px; }
.attrs th { text-align: left; font-weight: 500; color: var(--muted); padding: 3px 12px 3px 0; width: 38%;
  vertical-align: top; }
.attrs td { font-family: var(--mono); font-size: 12px; word-break: break-word; padding: 3px 0; }
@media (max-width: 720px) {
  .stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .axis, summary { grid-template-columns: 1fr 64px; }
  .track { grid-column: 1 / -1; }
  .axis .label, .axis .dur { display: none; }
  .evidence li { grid-template-columns: 1fr; } .evidence p { grid-column: 1; grid-row: auto; }
}
@media (prefers-reduced-motion: no-preference) { details[open] .attrs { animation: open .18s ease-out; } }
@keyframes open { from { opacity: 0; transform: translateY(-3px); } }
"""


def view(run_dir: Path, html_out: Path | None) -> str:
    roots = load_tree(run_dir / "trace.jsonl")
    run_file = run_dir / "run.json"
    run = json.loads(run_file.read_text(encoding="utf-8")) if run_file.exists() else None
    if html_out is not None:
        html_out.write_text(render_html(roots, run), encoding="utf-8")
    return render_text(roots)
