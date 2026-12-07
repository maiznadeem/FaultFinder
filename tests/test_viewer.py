"""The trace viewer: recorded durations, and a page that needs nothing from the network."""

from __future__ import annotations

import json
from pathlib import Path

from faultfinder.viewer import load_tree, render_html, render_text


def _span(span_id: str, parent: str | None, name: str, start_ms: float, wall_ms: float, **attrs: object) -> str:
    return json.dumps(
        {
            "span_id": span_id,
            "parent_id": parent,
            "name": name,
            "start_ns": int(start_ms * 1e6),
            "end_ns": int((start_ms + wall_ms) * 1e6),
            "status": "OK",
            "attributes": attrs,
        }
    )


def _replayed_run(tmp_path: Path) -> Path:
    """A replay: the model call took 1 ms to replay, but 4.2 s when it was recorded."""
    trace = tmp_path / "trace.jsonl"
    trace.write_text(
        "\n".join(
            [
                _span("a", None, "invoke_agent faultfinder", 0, 5, **{"faultfinder.status": "diagnosed"}),
                _span("c", "a", "chat claude-sonnet-5-5", 0, 1, **{"faultfinder.provider_latency_ms": 4200.0,
                      "faultfinder.tool_calls": ["list_deploys"], "gen_ai.request.model": "claude-sonnet-5-5"}),
                _span("t", "a", "execute_tool list_deploys", 1, 3),
            ]
        ),
        encoding="utf-8",
    )  # fmt: skip
    return trace


def test_durations_are_the_recorded_ones(tmp_path: Path) -> None:
    roots = load_tree(_replayed_run(tmp_path))
    lines = render_text(roots).splitlines()
    assert lines[0].startswith("invoke_agent faultfinder  4.2 s")  # the sum of its children, not 5 ms of replay
    assert lines[1].startswith("  chat claude-sonnet-5-5  4.2 s")
    assert lines[2].startswith("  execute_tool list_deploys  3 ms")


def test_page_lays_out_recorded_time_and_embeds_its_fonts(tmp_path: Path) -> None:
    page = render_html(load_tree(_replayed_run(tmp_path)), {"case": "c-1", "status": "diagnosed", "cost_usd": 0.01})
    assert "<title>Run c-1 (diagnosed)</title>" in page
    assert '@font-face { font-family: "Google Sans Flex"; src: url(data:font/woff2;base64,' in page
    assert "http://" not in page and "https://" not in page  # works offline, sends nothing anywhere
    assert "<dd>4.2 s</dd>" in page  # model time in the header
    assert 'class="bar" style="left:99.929%' in page  # the tool call starts after the 4.2 s model call
