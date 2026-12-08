"""Build the README's images and the trace viewer's fonts from the code and the committed results.

    uv run --group docs python scripts/readme_assets.py

Every number in a chart is read from `evals/`. The banner's timeline is the demo incident's own telemetry, and
the terminal is the demo's own output, replayed. Text is drawn as glyph outlines shaped by HarfBuzz, because
GitHub does not load fonts inside SVG images. Typefaces: Google Sans Flex and Google Sans Code (SIL OFL 1.1),
downloaded once at pinned versions and checked against their SHA-256.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import math
import os
import re
import statistics
import tempfile
import textwrap
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import uharfbuzz as hb
from fontTools import subset
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

from faultfinder import cli
from faultfinder.evals.dataset import DEMO_CASE, by_id
from faultfinder.evals.judge import JudgeRecord
from faultfinder.evals.perturb import is_perturbed
from faultfinder.evals.report import by_fault
from faultfinder.evals.runner import CaseResult, load_results
from faultfinder.evals.stats import cluster_bootstrap
from faultfinder.sandbox.metrics import STEP_MS
from faultfinder.sandbox.scenario import Commit, build

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "docs" / "assets"
VIEWER_FONTS = ROOT / "src" / "faultfinder" / "fonts"
RESULTS = ROOT / "evals" / "results-v1.4"
BASELINES = ROOT / "evals" / "baselines"
CHART_TIER = "minefield"  # the one tier that separates the models (README, "Results")
JUDGE = ROOT / "evals" / "judge"
MODELS = (("claude-haiku-5-5", "Haiku 5.5"), ("claude-sonnet-5-5", "Sonnet 5.5"), ("claude-opus-5-5", "Opus 5.5"))

_FONTS = "https://raw.githubusercontent.com/google/fonts"
FONT_SOURCES = {
    "flex": (
        f"{_FONTS}/fa826bb2a3e26df8c1bee99351fc0d039aeed7d2/ofl/googlesansflex/"
        "GoogleSansFlex%5BROND,opsz,slnt,wdth,wght%5D.ttf",
        "a9ac770798857d5e8ac593ced42b22e40a7c08cec98319f92b0eccc2783a77ba",
    ),
    "code": (
        f"{_FONTS}/9e108e1439daa51f8dddeb8834e9617816b50c01/ofl/googlesanscode/GoogleSansCode%5Bwght%5D.ttf",
        "c9649573afcd966f61096b1e9c3c3115e7b54315ca2adf9839c6f8b17d5f8e1f",
    ),
    "flex-license": (
        f"{_FONTS}/fa826bb2a3e26df8c1bee99351fc0d039aeed7d2/ofl/googlesansflex/OFL.txt",
        "fc13d69f63e36d284b6e383d4d1463d8ad404f0aa065e57cf961252d51063137",
    ),
    "code-license": (
        f"{_FONTS}/9e108e1439daa51f8dddeb8834e9617816b50c01/ofl/googlesanscode/OFL.txt",
        "ff8f4fbc4f1a71c7d4c6481c48dc2b21c43f8dc15872536667fee45c15d20928",
    ),
}


def font_file(name: str) -> Path:
    url, digest = FONT_SOURCES[name]
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "faultfinder-fonts"
    path = cache / f"{name}-{digest[:12]}{Path(url.split('?')[0]).suffix or '.bin'}"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f"{url}: checksum mismatch")
        path.write_bytes(data)
    return path


# Design tokens ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Theme:
    name: str
    card: str  # the banner's own surface
    edge: str  # its outline
    ink: str  # primary text
    muted: str  # secondary text
    faint: str  # axis labels, gridlines' text
    hair: str  # gridlines and dividers
    track: str  # empty part of a bar
    signal: str  # the one data colour
    signal_soft: str  # the lighter step of it (an earlier version, a band)
    alert: str  # status: an alert or a failure, always with a label
    ok: str  # status: verified, always with a label
    culprit: str  # the root-cause marker, always with a label


LIGHT = Theme(
    name="light",
    card="#F4F7FB",
    edge="#DCE3EC",
    ink="#0E1A2B",
    muted="#4F5E73",
    faint="#7A879A",
    hair="#E1E7EF",
    track="#EAEFF5",
    signal="#2B59E0",
    signal_soft="#A9BCF2",
    alert="#C4234F",
    ok="#0E8F6E",
    culprit="#B8790A",
)
DARK = Theme(
    name="dark",
    card="#0F1A2B",
    edge="#1E2B40",
    ink="#E8EEF7",
    muted="#A3B1C4",
    faint="#7D8CA3",
    hair="#1F2C42",
    track="#172338",
    signal="#7C9CFF",
    signal_soft="#3A4E8C",
    alert="#FF6B8A",
    ok="#3DD9A8",
    culprit="#F2B53A",
)
TERMINAL = Theme(
    name="terminal",
    card="#0B1322",
    edge="#1E2B40",
    ink="#DCE4F0",
    muted="#8E9CB2",
    faint="#5F6E86",
    hair="#1A273B",
    track="#131F33",
    signal="#8AA6FF",
    signal_soft="#3A4E8C",
    alert="#FF7C96",
    ok="#45DDAE",
    culprit="#F5BE4F",
)


# Typesetting ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Style:
    family: Literal["flex", "code"]
    size: float
    weight: int = 400
    tracking: float = 0.0  # in thousandths of an em, as in CSS letter-spacing * 1000

    @property
    def axes(self) -> dict[str, float]:
        if self.family == "code":
            return {"wght": self.weight}
        return {"wght": self.weight, "opsz": max(8.0, min(144.0, self.size))}


@dataclass
class Typesetter:
    """Shapes text with HarfBuzz and draws it as <use> references to glyph outlines defined once per image."""

    fonts: dict[str, hb.Font] = field(default_factory=dict)
    upem: dict[str, int] = field(default_factory=dict)
    glyphs: dict[tuple[str, tuple[tuple[str, float], ...], int], str] = field(default_factory=dict)
    paths: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        for family in ("flex", "code"):
            face = hb.Face(hb.Blob.from_file_path(str(font_file(family))))
            self.fonts[family], self.upem[family] = hb.Font(face), face.upem

    def _shape(self, text: str, style: Style) -> tuple[list[tuple[int, float]], float]:
        font = self.fonts[style.family]
        font.set_variations(style.axes)
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(font, buf, {"kern": True, "liga": style.family == "flex", "tnum": True})
        upem, track = self.upem[style.family], style.tracking * self.upem[style.family] / 1000
        x, placed = 0.0, []
        for info, pos in zip(buf.glyph_infos, buf.glyph_positions, strict=True):
            placed.append((info.codepoint, x + pos.x_offset))
            x += pos.x_advance + track
        return placed, (x - track) * style.size / upem

    def _glyph(self, gid: int, style: Style) -> str:
        key = (style.family, tuple(sorted(style.axes.items())), gid)
        if key not in self.glyphs:
            font = self.fonts[style.family]
            font.set_variations(style.axes)
            pen = SVGPathPen(None, ntos=lambda v: f"{round(v)}")
            font.draw_glyph_with_pen(gid, pen)
            ref = f"g{len(self.glyphs)}"
            self.glyphs[key] = ref
            self.paths.append(f'<path id="{ref}" d="{pen.getCommands()}"/>')
        return self.glyphs[key]

    def width(self, text: str, style: Style) -> float:
        return self._shape(text, style)[1]

    def text(
        self, x: float, y: float, text: str, style: Style, fill: str, anchor: str = "start", attrs: str = ""
    ) -> str:
        """Text whose baseline starts at (x, y); anchor is start, middle or end, as in SVG."""
        placed, width = self._shape(text, style)
        x -= {"start": 0.0, "middle": width / 2, "end": width}[anchor]
        scale = style.size / self.upem[style.family]
        uses = "".join(
            f'<use href="#{self._glyph(gid, style)}" x="{round(gx)}"/>' for gid, gx in placed if text.strip()
        )
        label = text.replace("&", "&amp;").replace("<", "&lt;").replace('"', "&quot;")
        return (
            f'<g transform="translate({x:.1f} {y:.1f}) scale({scale:.5f} {-scale:.5f})" fill="{fill}" '
            f'aria-label="{label}"{attrs}>{uses}</g>'
        )

    def defs(self) -> str:
        return f"<defs>{''.join(self.paths)}</defs>"


def svg(width: float, height: float, title: str, body: str, ts: Typesetter, style: str = "") -> str:
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:g} {height:g}" width="{width:g}" '
        f'height="{height:g}" role="img" aria-label="{title}"><title>{title}</title>'
    )
    css = f"<style>{style}</style>" if style else ""
    return f"{head}{css}{ts.defs()}{body}</svg>\n"


REDUCED_MOTION = "@media (prefers-reduced-motion: reduce) { * { animation: none !important; } }"

# A type scale for images shown at about 84% of their size in a README column: nothing below 13 px there.
SANS = {
    "display": Style("flex", 60, 620, -18),
    "lead": Style("flex", 21, 400, -2),
    "title": Style("flex", 24, 600, -8),
    "sub": Style("flex", 16, 400),
    "label": Style("flex", 16, 560),
    "small": Style("flex", 14.5, 450, 2),
    "value": Style("flex", 16, 620),
    "tiny": Style("flex", 13.5, 500, 6),
}
CODE = {"chip": Style("code", 14, 560), "term": Style("code", 13.5, 420), "term_b": Style("code", 13.5, 620)}
TOOL_CALL = re.compile(r"^- [a-z_]+\(")


# Banner: the demo incident as a monitoring timeline ---------------------------------------------


@dataclass(frozen=True)
class DemoTimeline:
    """The demo incident's own telemetry: what the banner draws."""

    errors: list[float]  # share of GET /orders requests that failed, per minute
    pool: list[float]  # database connections in use (of 5), per minute
    culprit: Commit
    innocent: Commit  # the latest other deploy, the obvious wrong suspect
    alert_ms: float


def demo_timeline() -> DemoTimeline:
    incident, truth = build(by_id()[DEMO_CASE]).run()
    series = {(s.name, dict(s.labels).get("route"), dict(s.labels).get("status")): s.points for s in incident.series}
    ok = series[("http_requests", "GET /orders", "2xx")]
    bad = series[("http_requests", "GET /orders", "5xx")]
    deploys = [c for c in incident.commits if c.at_ms > 0]
    return DemoTimeline(
        errors=[(b or 0) / ((o or 0) + (b or 0)) if (o or 0) + (b or 0) else 0.0 for o, b in zip(ok, bad, strict=True)],
        pool=[v for v in series[("db_pool_in_use_max", None, None)] if v is not None],
        culprit=next(c for c in deploys if c.id == truth.deploy_id),
        innocent=max((c for c in deploys if c.id != truth.deploy_id), key=lambda c: c.at_ms),
        alert_ms=incident.alert.fired_ms,
    )


def _banner_css(cursor_path: list[float]) -> str:
    """One orchestrated sequence: the lines draw, the alert fires, a cursor walks back past the innocent deploy to
    the culprit, then the fix is verified. Plays once; with reduced motion the final frame shows at once."""
    return f"""
.draw {{ stroke-dasharray: 1; animation: draw 1.8s cubic-bezier(.4,0,.2,1) .2s both; }}
.alert {{ animation: pop .35s ease-out 2.0s both; }}
.cursor {{ animation: trace 2.4s cubic-bezier(.4,0,.2,1) 2.3s both; }}
.ruled {{ animation: fade .4s ease-out 3.05s both; }}
.found {{ animation: fade .45s ease-out 4.25s both; }}
.band {{ transform-box: fill-box; transform-origin: left; animation: grow .7s cubic-bezier(.4,0,.2,1) 4.3s both; }}
.verified {{ animation: fade .5s ease-out 5.1s both; }}
@keyframes draw {{ from {{ stroke-dashoffset: 1; }} to {{ stroke-dashoffset: 0; }} }}
@keyframes pop {{ from {{ opacity: 0; transform: translateY(4px); }} to {{ opacity: 1; transform: none; }} }}
@keyframes fade {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}
@keyframes grow {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}
@keyframes trace {{
  0% {{ opacity: 0; transform: translateX({cursor_path[0]:.1f}px); }}
  8% {{ opacity: 1; }}
  35% {{ transform: translateX({cursor_path[1]:.1f}px); }}
  55% {{ transform: translateX({cursor_path[2]:.1f}px); }}
  85% {{ opacity: 1; transform: translateX({cursor_path[3]:.1f}px); }}
  100% {{ opacity: 0; transform: translateX({cursor_path[3]:.1f}px); }}
}}
{REDUCED_MOTION}"""


def banner(theme: Theme) -> str:
    ts = Typesetter()
    data = demo_timeline()
    errors, pool, culprit, innocent = data.errors, data.pool, data.culprit, data.innocent
    minutes = len(errors)

    w, h, pad = 1000, 536, 56
    x0, x1 = 236.0, w - pad
    lanes = {"errors": (280.0, 338.0), "pool": (374.0, 432.0)}

    def x(ms: float) -> float:
        return x0 + (x1 - x0) * ms / (minutes * STEP_MS)

    def steps(values: list[float], top: float, bottom: float, vmax: float) -> str:
        pts = []
        for i, v in enumerate(values):
            y = bottom - (bottom - top) * v / vmax
            pts += [f"{x(i * STEP_MS):.1f},{y:.1f}", f"{x((i + 1) * STEP_MS):.1f},{y:.1f}"]
        return "M" + " L".join(pts)

    body = [
        f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="24" fill="{theme.card}" stroke="{theme.edge}"/>'
    ]
    body.append(ts.text(pad, 116, "FaultFinder", SANS["display"], theme.ink))
    body.append(
        ts.text(
            pad,
            162,
            "An on-call agent that traces an alert back to the change that caused it,",
            SANS["lead"],
            theme.ink,
        )
    )
    body.append(
        ts.text(pad, 192, "and a benchmark that checks every answer against the truth.", SANS["lead"], theme.muted)
    )

    for key, label, sub in (
        ("errors", "Errors on GET /orders", "share of requests"),
        ("pool", "Database connections", "in use, of 5"),
    ):
        top, bottom = lanes[key]
        body.append(ts.text(pad, top + 24, label, SANS["label"], theme.ink))
        body.append(ts.text(pad, top + 44, sub, SANS["small"], theme.faint))
        body.append(f'<line x1="{x0}" x2="{x1}" y1="{bottom}" y2="{bottom}" stroke="{theme.hair}" stroke-width="1"/>')
    p_top, p_bottom = lanes["pool"]
    body.append(f'<line x1="{x0}" x2="{x1}" y1="{p_top}" y2="{p_top}" stroke="{theme.hair}" stroke-dasharray="3 5"/>')
    band_x, band_end = x(culprit.at_ms), x(errors.index(next(e for e in errors if e > 0)) * STEP_MS)
    body.append(
        f'<rect class="band" x="{band_x:.1f}" y="{p_top - 6}" width="{band_end - band_x:.1f}" '
        f'height="{p_bottom - p_top + 6}" rx="6" fill="{theme.culprit}" fill-opacity="0.14"/>'
    )
    body.append(
        f'<g class="found">{ts.text(band_x + 10, p_top - 14, "pool filling up", SANS["small"], theme.muted)}</g>'
    )
    e_top, e_bottom = lanes["errors"]
    body.append(
        f'<path class="draw" pathLength="1" d="{steps(errors, e_top, e_bottom, 1.0)}" fill="none" '
        f'stroke="{theme.alert}" stroke-width="2.2" stroke-linejoin="round"/>'
    )
    body.append(
        f'<path class="draw" pathLength="1" d="{steps(pool, p_top, p_bottom, 5.0)}" fill="none" '
        f'stroke="{theme.signal}" stroke-width="2.2" stroke-linejoin="round"/>'
    )

    body += [
        ts.text(x(m * STEP_MS), 462, f"09:{m:02d}", SANS["small"], theme.faint, "middle")
        for m in range(0, minutes + 1, 5)
    ]

    def marker(at: float, color: str, dashed: bool) -> str:
        dash = ' stroke-dasharray="2 4"' if dashed else ""
        return (
            f'<line x1="{x(at):.1f}" x2="{x(at):.1f}" y1="{e_top - 30}" y2="{p_bottom}" stroke="{color}" '
            f'stroke-width="1.5"{dash}/>'
        )

    def note(cls: str, at: float, line1: str, line2: str, line1_style: Style) -> str:
        tx = x(at) - 10
        return (
            f'<g class="{cls}">{ts.text(tx, e_top - 36, line1, line1_style, theme.ink, "end")}'
            f"{ts.text(tx, e_top - 16, line2, SANS['small'], theme.muted, 'end')}</g>"
        )

    alert_at = data.alert_ms
    body.append(
        f'<g class="alert">{marker(alert_at, theme.alert, False)}'
        f'<circle cx="{x(alert_at):.1f}" cy="{e_top - 30}" r="4" fill="{theme.alert}"/></g>'
    )
    body.append(note("alert", alert_at, "Alert", f"fires at {_clock(alert_at)}", SANS["label"]))
    body.append(f'<g class="ruled">{marker(innocent.at_ms, theme.faint, True)}</g>')
    body.append(note("ruled", innocent.at_ms, innocent.id, "ruled out", CODE["chip"]))
    body.append(
        f'<g class="found">{marker(culprit.at_ms, theme.culprit, False)}'
        f'<circle cx="{x(culprit.at_ms):.1f}" cy="{e_top - 30}" r="4" fill="{theme.culprit}"/></g>'
    )
    body.append(note("found", culprit.at_ms, culprit.id, "root cause", CODE["chip"]))
    body.append(
        f'<rect class="cursor" x="-1.5" y="{e_top - 30}" width="3" height="{p_bottom - e_top + 30}" rx="1.5" '
        f'fill="{theme.signal}" transform="translate({x(alert_at):.1f} 0)" opacity="0"/>'
    )

    check = f'<circle cx="{pad + 8}" cy="{h - 37}" r="8" fill="{theme.ok}"/>' + (
        f'<path d="M{pad + 4} {h - 37} l3 3 l5 -6" fill="none" stroke="{theme.card}" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round"/>'
    )
    body.append(
        f'<g class="verified">{check}'
        f"{ts.text(pad + 26, h - 32, 'Fix verified: the traffic re-ran with no alerts', SANS['label'], theme.ink)}"
        "</g>"
    )
    body.append(ts.text(w - pad, h - 32, f"Demo case {DEMO_CASE}, real telemetry", SANS["small"], theme.faint, "end"))

    cursor_path = [x(alert_at), x(innocent.at_ms), x(innocent.at_ms), x(culprit.at_ms)]
    style = _banner_css(cursor_path)
    title = "FaultFinder: an alert traced back past an innocent deploy to the change that caused it"
    return svg(w, h, title, "".join(body), ts, style)


def _clock(ms: float) -> str:
    minutes = int(ms // STEP_MS)
    return f"09:{minutes:02d}"


# Terminal: the demo's own output, replayed --------------------------------------------------------


def demo_output() -> list[str]:
    out = io.StringIO()
    with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp), contextlib.redirect_stdout(out):
        code = cli.main(["demo", "--isolation", "process", "--yes"])
    if code != 0:
        raise SystemExit("the demo did not finish")
    lines = [line for line in out.getvalue().splitlines() if not line.startswith("Run saved to")]
    while lines and not lines[-1].strip():
        lines.pop()
    return ["$ uv run faultfinder demo --isolation process", *lines]


def _terminal_rows(lines: list[str], cols: int) -> list[tuple[str, str]]:
    """(kind, text) per screen row; long lines wrap with their indent kept."""
    rows: list[tuple[str, str]] = []
    in_diff = in_evidence = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("--- a/"):
            in_diff = True
        if stripped.startswith("Deploy this fix"):
            in_diff = False
        if line.startswith(("Evidence:", "Proposed fix")):
            in_evidence = line.startswith("Evidence:")
        kind = "text"
        if line.startswith("$ "):
            kind = "prompt"
        elif line.startswith("ALERT"):
            kind = "alert"
        elif stripped.startswith("> "):
            kind = "plan"
        elif TOOL_CALL.match(stripped) and not in_evidence:
            kind = "tool"
        elif line.startswith(("Status: diagnosed", "RESOLVED")):
            kind = "ok"
        elif line.startswith("Root cause"):
            kind = "culprit"
        elif in_diff and line.startswith("+") and not line.startswith("+++"):
            kind = "add"
        elif in_diff and line.startswith("-") and not line.startswith("---"):
            kind = "del"
        elif in_diff or line.startswith(("Evidence:", "Proposed fix")):
            kind = "dim" if in_diff else "head"
        indent = len(line) - len(line.lstrip())
        if line.lstrip().startswith(("- ", "> ")):
            indent += 2
        wrapped = textwrap.wrap(line, cols, subsequent_indent=" " * indent, drop_whitespace=False) or [""]
        rows += [(kind if n == 0 or kind != "tool" else "text", part.rstrip()) for n, part in enumerate(wrapped)]
    return rows


def _row_times(rows: list[tuple[str, str]]) -> tuple[list[float], float]:
    """When each row appears, in seconds: the command types, output streams, approval and verification pause."""
    times, t = [0.6], 2.2
    for kind, text in rows[1:]:
        t += {"plan": 0.55, "tool": 0.16, "alert": 0.5, "ok": 0.6, "culprit": 0.5}.get(kind, 0.06)
        if text.startswith("Deploy this fix"):
            t += 0.9
        if text.startswith(("Verifying", "RESOLVED")):
            t += 1.2
        times.append(t)
    return times, t + 5.0


def _terminal_row(ts: Typesetter, kind: str, text: str, y: float, w: float, pad: float, lh: float, font: Style) -> str:
    theme = TERMINAL
    colors = {
        "alert": theme.alert,
        "plan": theme.muted,
        "ok": theme.ok,
        "culprit": theme.culprit,
        "add": theme.ok,
        "del": theme.alert,
        "dim": theme.muted,
    }
    style = CODE["term_b"] if kind in {"ok", "culprit", "head", "alert"} else font
    indent_text = text[: len(text) - len(text.lstrip())]
    if kind == "prompt":
        body = ts.text(pad, y, "$", style, theme.signal) + ts.text(
            pad + ts.width("$ ", style), y, text[2:], style, theme.ink
        )
        # the command types itself: a mask grows over it
        return (
            f'<clipPath id="typed"><rect class="typing" x="{pad}" y="{y - 18}" height="{lh + 4}" '
            f'width="{ts.width(text, style) + 4:.0f}"/></clipPath><g clip-path="url(#typed)">{body}</g>'
        )
    if kind == "tool":
        name, _, rest = text.strip()[2:].partition("(")
        start = pad + ts.width(indent_text + "- ", style)
        return (
            ts.text(pad, y, indent_text + "-", style, theme.faint)
            + ts.text(start, y, name, style, theme.signal)
            + ts.text(start + ts.width(name, style), y, "(" + rest, style, theme.muted)
        )
    body = ts.text(pad, y, text, style, colors.get(kind, theme.ink)) if text.strip() else ""
    if kind in {"add", "del"}:
        tint = theme.ok if kind == "add" else theme.alert
        body = (
            f'<rect x="{pad - 8}" y="{y - 16}" width="{w - 2 * pad + 16}" height="{lh}" fill="{tint}" '
            f'fill-opacity=".10" rx="3"/>{body}'
        )
    return body


def _scroll_css(times: list[float], end: float, count: int, visible: int, lh: float) -> str:
    """Once the screen is full, each new row moves the text up by one line; the loop starts from the top."""
    frames = ["0% { transform: translateY(0); }"]
    for i, at in enumerate(times):
        if shift := max(0, i + 1 - visible) * lh:
            pct = 100 * at / end
            frames += [
                f"{max(0.0, pct - 0.6):.2f}% {{ transform: translateY(-{shift - lh}px); }}",
                f"{pct:.2f}% {{ transform: translateY(-{shift}px); }}",
            ]
    final = max(0, count - visible) * lh
    frames += [f"99.9% {{ transform: translateY(-{final}px); }}", "100% { transform: translateY(0); }"]
    return f"@keyframes scroll {{ {' '.join(frames)} }} .screen {{ animation: scroll {end:.2f}s linear infinite; }}"


def terminal() -> str:
    theme, ts = TERMINAL, Typesetter()
    lines = demo_output()
    font, cols = CODE["term"], 112
    rows = _terminal_rows(lines, cols)
    w, bar, pad, lh, visible = 1000, 46, 26, 23, 21
    h = bar + 2 * pad + visible * lh - 6
    times, end = _row_times(rows)
    out, style = [], [f".row {{ animation-duration: {end:.2f}s; animation-iteration-count: infinite; }}"]
    for i, ((kind, text), at) in enumerate(zip(rows, times, strict=True)):
        body = _terminal_row(ts, kind, text, bar + pad + 16 + i * lh, w, pad, lh, font)
        pct = 100 * at / end
        style.append(
            f"@keyframes r{i} {{ 0%, {pct:.2f}% {{ opacity: 0; }} {pct + 0.01:.2f}%, 97% {{ opacity: 1; }} "
            f"100% {{ opacity: 0; }} }} .r{i} {{ animation-name: r{i}; }}"
        )
        out.append(f'<g class="row r{i}">{body}</g>')
    style.append(_scroll_css(times, end, len(rows), visible, lh))
    type_pct = 100 * (times[0] + 1.2) / end
    prompt_w = ts.width(rows[0][1], font) + 4
    style.append(
        f".typing {{ animation: type {end:.2f}s steps(40, end) infinite; }} @keyframes type {{ 0%, "
        f"{100 * times[0] / end:.2f}% {{ width: 0; }} {type_pct:.2f}%, 100% {{ width: {prompt_w:.0f}px; }} }}"
    )
    style.append("@media (prefers-reduced-motion: reduce) { .row, .screen, .typing { animation: none !important; } }")

    chrome = [
        f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="16" fill="{theme.card}" stroke="{theme.edge}"/>',
        f'<line x1="0" x2="{w}" y1="{bar}" y2="{bar}" stroke="{theme.hair}"/>',
        *(f'<circle cx="{24 + i * 20}" cy="{bar / 2}" r="5.5" fill="none" stroke="{theme.faint}"/>' for i in range(3)),
        ts.text(
            w / 2,
            bar / 2 + 5,
            "faultfinder demo: a recorded investigation, replayed",
            SANS["small"],
            theme.muted,
            "middle",
        ),
        f'<clipPath id="screen"><rect x="0" y="{bar + 1}" width="{w}" height="{h - bar - 2}"/></clipPath>',
        f'<g clip-path="url(#screen)"><g class="screen">{"".join(out)}</g></g>',
    ]
    title = "Terminal recording: faultfinder demo replays Sonnet 5.5 diagnosing the slow-leak incident"
    return svg(w, h, title, "".join(chrome), ts, "\n".join(style))


# Charts ------------------------------------------------------------------------------------------


def _results(tier: str, model: str) -> list[CaseResult]:
    return load_results(RESULTS / tier / f"{model}.jsonl")


def _one_call(model: str) -> list[CaseResult]:
    return load_results(BASELINES / CHART_TIER / f"one-call-{model}.jsonl")


def _solved_share(rows: list[CaseResult]) -> tuple[float, float, float, str]:
    """Share solved with a 95% interval that resamples faults, since a fault's variants succeed or fail together."""
    mean, lo, hi = cluster_bootstrap(by_fault(rows, lambda r: float(r.solved)))
    return mean, lo, hi, f"{sum(r.solved for r in rows)}/{len(rows)}"


def results_chart(theme: Theme) -> str:
    ts = Typesetter()
    w, h, left, pad = 1000, 404, 168, 40
    panels = [
        ("Runs solved", "v1.4, 95% CI over faults", "share"),
        ("One call, no tools", "same cases, one prompt", "share"),
        ("Median model time", "per run", "seconds"),
        ("Mean cost per run", "API list price", "dollars"),
    ]
    data: dict[str, list[tuple[float, float, float, str] | None]] = {p[0]: [] for p in panels}
    for model, _ in MODELS:
        rows = _results(CHART_TIER, model)
        data["Runs solved"].append(_solved_share(rows))
        one = _one_call(model)
        data["One call, no tools"].append(_solved_share(one) if one else None)
        seconds = statistics.median(r.model_s for r in rows if r.model_s is not None)
        data["Median model time"].append((seconds, seconds, seconds, f"{seconds:.0f} s"))
        cost = statistics.mean(r.cost_usd for r in rows)
        data["Mean cost per run"].append((cost, cost, cost, f"${cost:.2f}"))

    gap, top, row_h = 28, 152, 64
    panel_w = (w - pad - left - gap * 3) / 4
    body = [
        ts.text(pad, 52, "The minefield tier: where the models separate", SANS["title"], theme.ink),
        ts.text(
            pad,
            80,
            "30 cases, 5 faults, 3 runs per case (Opus 2). Solved: right cause, grounded, a fix that works.",
            SANS["sub"],
            theme.muted,
        ),
    ]
    for i, (_, name) in enumerate(MODELS):
        y = top + i * row_h + row_h / 2
        body.append(ts.text(pad, y + 5, name, SANS["label"], theme.ink))
        if i:
            body.append(
                f'<line x1="{pad}" x2="{w - pad}" y1="{top + i * row_h}" y2="{top + i * row_h}" stroke="{theme.hair}"/>'
            )
    for p, (head, sub, unit) in enumerate(panels):
        px = left + p * (panel_w + gap)
        label_room = 52
        span = panel_w - label_room
        body.append(ts.text(px, 116, head, SANS["label"], theme.ink))
        body.append(ts.text(px, 136, sub, SANS["small"], theme.faint))
        values = data[head]
        shown = [v for v in values if v is not None]
        # Shares run from 0% to 100% here: the one-call baseline falls well below the agent for Haiku.
        vmin, vmax = (0.0, 1.0) if unit == "share" else (0.0, _nice_max(max(v[0] for v in shown)))

        def at(value: float, px: float = px, span: float = span, vmin: float = vmin, vmax: float = vmax) -> float:
            return px + span * (max(vmin, value) - vmin) / (vmax - vmin)

        for t in (0.0, 0.5, 1.0):
            gx = px + span * t
            body.append(
                f'<line x1="{gx:.1f}" x2="{gx:.1f}" y1="{top}" y2="{top + 3 * row_h}" stroke="{theme.hair}" '
                'stroke-dasharray="2 4"/>'
            )
            tick = f"{vmin + (vmax - vmin) * t:.0%}" if unit == "share" else _tick(vmax * t, unit)
            body.append(ts.text(gx, top + 3 * row_h + 22, tick, SANS["tiny"], theme.faint, "middle"))
        for i, point in enumerate(values):
            y = top + i * row_h + row_h / 2
            if point is None:
                body.append(ts.text(px, y + 5, "not run", SANS["small"], theme.faint))
                continue
            value, lo, hi, label = point
            vx = at(value)
            if unit == "share":
                body.append(
                    f'<line x1="{at(lo):.1f}" x2="{at(hi):.1f}" y1="{y}" y2="{y}" '
                    f'stroke="{theme.signal}" stroke-opacity=".3" stroke-width="8" stroke-linecap="round"/>'
                )
                body.append(f'<circle cx="{vx:.1f}" cy="{y}" r="7" fill="{theme.signal}"/>')
                end_x = px + span
            else:
                body.append(
                    f'<rect x="{px:.1f}" y="{y - 8}" width="{span:.1f}" height="16" rx="8" fill="{theme.track}"/>'
                )
                body.append(
                    f'<rect x="{px:.1f}" y="{y - 8}" width="{max(16.0, vx - px):.1f}" height="16" rx="8" '
                    f'fill="{theme.signal}"/>'
                )
                end_x = px + span
            body.append(ts.text(end_x + 12, y + 5, label, SANS["value"], theme.ink))
    return svg(w, h, "How Haiku, Sonnet and Opus 5.5 compare on the minefield tier", "".join(body), ts)


def _nice_max(value: float) -> float:
    """The smallest round number at least 8% above ``value``, so the longest bar never touches the end."""
    target = value * 1.08
    magnitude = 10.0 ** math.floor(math.log10(target))
    return next(m * magnitude for m in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if m * magnitude >= target)


def _tick(value: float, unit: str) -> str:
    return f"${value:.2f}" if unit == "dollars" else f"{value:.0f} s"


def judge_chart(theme: Theme) -> str:
    ts = Typesetter()
    records = [
        JudgeRecord.model_validate_json(line)
        for path in sorted(JUDGE.glob("*.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    kinds = (
        ("wrong_cause", "Wrong cause"),
        ("wrong_mechanism", "Wrong mechanism"),
        ("invented_detail", "Invented detail"),
    )
    judges = (
        ("judge-v1", "Judge v1 reads the two texts", theme.signal_soft),
        ("judge-v2", "Judge v2 checks facts with the agent's tools", theme.signal),
    )
    counts: dict[tuple[str, str], tuple[int, int]] = {}
    for version, _, _ in judges:
        for kind, _ in kinds:
            mine = [
                r
                for r in records
                if r.judge.startswith(version + "/") and is_perturbed(r.agent) and r.agent.split(":")[1] == kind
            ]
            counts[(version, kind)] = (sum(not r.passed for r in mine), len(mine))

    w, h, pad, left = 1000, 356, 40, 200
    top, group_h, bar_h = 150, 58, 18
    span = w - pad - left - 70
    body = [
        ts.text(pad, 52, "Planted errors each judge failed", SANS["title"], theme.ink),
        ts.text(
            pad,
            80,
            "Real explanations rewritten with one error each. A good judge fails all of them.",
            SANS["sub"],
            theme.muted,
        ),
    ]
    lx = float(pad)
    for _, label, color in judges:
        body.append(f'<rect x="{lx}" y="{106}" width="14" height="14" rx="4" fill="{color}"/>')
        body.append(ts.text(lx + 22, 118, label, SANS["small"], theme.muted))
        lx += 22 + ts.width(label, SANS["small"]) + 32
    for i, (kind, name) in enumerate(kinds):
        gy = top + i * group_h
        body.append(ts.text(pad, gy + bar_h + 6, name, SANS["label"], theme.ink))
        for j, (version, _, color) in enumerate(judges):
            failed, total = counts[(version, kind)]
            y = gy + j * (bar_h + 4)
            body.append(f'<rect x="{left}" y="{y}" width="{span}" height="{bar_h}" rx="6" fill="{theme.track}"/>')
            if failed:
                body.append(
                    f'<rect x="{left}" y="{y}" width="{max(12.0, span * failed / total):.1f}" '
                    f'height="{bar_h}" rx="6" fill="{color}"/>'
                )
            body.append(ts.text(left + span + 12, y + bar_h - 4, f"{failed}/{total}", SANS["value"], theme.ink))
    return svg(w, h, "Planted errors failed: judge v1 against judge v2", "".join(body), ts)


def pipeline(theme: Theme) -> str:
    ts = Typesetter()
    steps = [
        ("Break", "inject one of 11", "faults into a shop"),
        ("Investigate", "the agent reads logs,", "metrics, diffs, code"),
        ("Diagnose", "cause and evidence,", "plus a proposed fix"),
        ("Approve", "a person decides;", "nothing runs before"),
        ("Verify", "deploy the fix in a", "sandbox, re-run traffic"),
        ("Grade", "in code, against", "the injected fault"),
    ]
    w, h, pad = 1000, 316, 16
    col = (w - 2 * pad) / len(steps)
    line_y = 150
    body = [
        f'<line x1="{pad + col / 2}" x2="{w - pad - col / 2}" y1="{line_y}" y2="{line_y}" '
        f'stroke="{theme.hair}" stroke-width="2"/>'
    ]
    first, last = pad + col / 2, w - pad - col / 2
    body.append(
        f'<path d="M{first} {line_y - 22} C {first + 60} 66, {last - 60} 66, {last} {line_y - 22}" '
        f'fill="none" stroke="{theme.culprit}" stroke-width="1.6" stroke-dasharray="3 5"/>'
    )
    body.append(
        f'<path d="M{last - 5} {line_y - 30} l5 8 l5 -8" fill="none" stroke="{theme.culprit}" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>'
    )
    body.append(
        ts.text(
            w / 2,
            58,
            "The injected fault is the known answer. It goes straight to grading; the agent never sees it.",
            SANS["small"],
            theme.muted,
            "middle",
        )
    )
    for i, (name, l1, l2) in enumerate(steps):
        cx = pad + col * (i + 0.5)
        gate = name == "Approve"
        fill = theme.card if gate else theme.signal
        stroke = theme.signal
        body.append(f'<circle cx="{cx:.1f}" cy="{line_y}" r="18" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
        body.append(ts.text(cx, line_y + 6, str(i + 1), SANS["label"], theme.signal if gate else theme.card, "middle"))
        body.append(ts.text(cx, line_y + 52, name, SANS["label"], theme.ink, "middle"))
        body.append(ts.text(cx, line_y + 76, l1, SANS["small"], theme.muted, "middle"))
        body.append(ts.text(cx, line_y + 95, l2, SANS["small"], theme.muted, "middle"))
    bx1, bx2, by = pad + col * 1.5 - 40, pad + col * 4.5 + 40, h - 34
    body.append(f'<path d="M{bx1} {by - 8} v8 H{bx2} v-8" fill="none" stroke="{theme.faint}" stroke-width="1.2"/>')
    body.append(
        ts.text(
            (bx1 + bx2) / 2,
            by + 20,
            "Every model call and tool call is an OpenTelemetry span",
            SANS["small"],
            theme.faint,
            "middle",
        )
    )
    return svg(w, h + 4, "How faultfinder works, in six steps", "".join(body), ts)


# Fonts for the trace viewer ------------------------------------------------------------------------


def viewer_fonts() -> None:
    """Small Latin subsets, variable in weight only, inlined by the viewer so its pages work offline."""
    VIEWER_FONTS.mkdir(parents=True, exist_ok=True)
    punctuation = (0x2013, 0x2014, 0x2018, 0x2019, 0x201C, 0x201D, 0x2026, 0x2713, 0x2715, 0x00B7)
    text = "".join(chr(c) for c in (*range(0x20, 0x7F), *punctuation))
    for family, limits, out in (
        ("flex", {"opsz": 18, "wdth": 100, "ROND": 0, "slnt": 0, "wght": (300, 700)}, "GoogleSansFlex-latin.woff2"),
        ("code", {"wght": (300, 700)}, "GoogleSansCode-latin.woff2"),
    ):
        font = TTFont(font_file(family), lazy=False, recalcTimestamp=False)  # same bytes on every build
        options = subset.Options()
        options.layout_features = ["kern", "liga", "calt", "tnum"]
        subsetter = subset.Subsetter(options)
        subsetter.populate(text=text)
        subsetter.subset(font)
        font = instancer.instantiateVariableFont(font, limits)
        buffer = io.BytesIO()
        font.flavor = "woff2"
        font.save(buffer)
        (VIEWER_FONTS / out).write_bytes(buffer.getvalue())
    for family, name in (("flex", "GoogleSansFlex"), ("code", "GoogleSansCode")):
        (VIEWER_FONTS / f"OFL-{name}.txt").write_bytes(font_file(f"{family}-license").read_bytes())


def _write(name: str, content: str) -> None:
    (ASSETS / name).write_text(content, encoding="utf-8", newline="\n")
    print(f"{name}: {len(content.encode()) / 1024:.0f} KB")


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    for theme in (LIGHT, DARK):
        _write(f"banner-{theme.name}.svg", banner(theme))
        _write(f"results-{theme.name}.svg", results_chart(theme))
        _write(f"judge-{theme.name}.svg", judge_chart(theme))
        _write(f"pipeline-{theme.name}.svg", pipeline(theme))
    _write("demo.svg", terminal())
    viewer_fonts()


if __name__ == "__main__":
    main()
