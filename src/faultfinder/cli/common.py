"""What several subcommands share: the ``Command`` record, choosing cases, model providers and their options."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from faultfinder.agent.loop import FEATURES, LOOP_VERSION, NEWEST_LOOP_VERSION, AgentConfig, Limits
from faultfinder.agent.model import Provider
from faultfinder.agent.pricing import PRICES
from faultfinder.agent.prompts import Defence
from faultfinder.agent.store import Mode, ResponseStore, StoredProvider
from faultfinder.evals import dataset
from faultfinder.sandbox.scenario import Case

MODES = ["live", "record", "replay", "cache"]
PROVIDERS = ["claude-code", "anthropic"]


@dataclass(frozen=True)
class Command:
    name: str
    help: str
    add_arguments: Callable[[argparse.ArgumentParser], None]
    run: Callable[[argparse.Namespace], int]


EVERY = "every"
OLD_NAMES = {"all": "core"}  # what ``eval all`` has always meant


def choose_cases(names: Sequence[str]) -> list[Case]:
    """Each name is a tier (``dataset.TIERS``), ``every`` for every case, or a case id or fault name.

    The cases come in the order named, each once.
    """
    every = dataset.by_id()
    chosen: dict[str, Case] = {}
    for name in names:
        tier = OLD_NAMES.get(name, name)
        if tier == EVERY:
            found = list(every.values())
        elif tier in dataset.TIERS:
            found = dataset.TIERS[tier]()
        else:
            found = [c for c in every.values() if name in (c.id, c.fault)]
        chosen.update((c.id, c) for c in found)
    return list(chosen.values())


def add_cases_argument(p: argparse.ArgumentParser) -> None:
    tiers = ", ".join(f"'{name}' ({len(make())} cases)" for name, make in dataset.TIERS.items())
    p.add_argument(
        "cases",
        nargs="+",
        help=f"tiers: {tiers}; '{EVERY}' for all {len(dataset.by_id())}; or fault names or case ids. "
        "'all' is an older name for 'core'.",
    )


def add_run_options(p: argparse.ArgumentParser, recordings: str | None) -> None:
    """Options shared by commands that call a model over many cases and append to a results file."""
    p.add_argument("--results", required=True, help="JSON Lines file to append to")
    p.add_argument(
        "--retry-errors",
        action="store_true",
        help="on resume, run again the runs whose row is a provider or verifier failure (model_error, verify_error) "
        "and replace that row; "
        "a decline, a refusal or a spent budget is a result and is kept",
    )
    p.add_argument("--mode", choices=MODES, default="cache")
    p.add_argument(
        "--recordings",
        default=recordings,
        help="response store" + (f" (default {recordings})" if recordings else " (default recordings/eval/<model>)"),
    )
    p.add_argument(
        "--budget",
        type=float,
        default=5.0,
        help="stop starting new runs once live model calls have cost this many USD at API list price "
        "(answers replayed from recordings cost nothing)",
    )


def provider(mode: Mode, recordings: Path | None, kind: str = "claude-code") -> StoredProvider:
    """The model, behind its recordings. The providers are imported here, when a model may be called: the
    Anthropic SDK alone takes most of a second or more to import, and most commands never call a model."""
    # The noqa: imports kept out of the CLI's start-up on purpose.
    from faultfinder.agent.anthropic_provider import AnthropicProvider  # noqa: PLC0415
    from faultfinder.agent.claude_code_provider import ClaudeCodeProvider, ClaudeCodeUnavailable  # noqa: PLC0415

    inner: Provider | None = None
    if mode != "replay":
        if kind == "anthropic":
            if not os.environ.get("ANTHROPIC_API_KEY"):
                sys.exit("Set ANTHROPIC_API_KEY to use the API provider (or use --provider claude-code).")
            inner = AnthropicProvider()
        else:
            try:
                inner = ClaudeCodeProvider()
            except ClaudeCodeUnavailable as exc:
                sys.exit(str(exc))
    store = ResponseStore(recordings) if recordings else None
    return StoredProvider(mode, store, inner)


def agent_config(args: argparse.Namespace) -> AgentConfig:
    """The agent the options describe. Without ``--loop-version`` (the demo), the recorded v1.3."""
    defence: Defence = getattr(args, "defence", "prompt")
    config = AgentConfig(
        model=args.model,
        effort=args.effort,
        limits=Limits(
            max_cost_usd=args.max_cost,
            max_tool_calls=args.max_tool_calls,
            max_turns=args.max_turns,
            max_wall_s=args.max_seconds,
        ),
        defence=defence,
        loop_version=getattr(args, "loop_version", 3),
    )
    without = [name.strip() for name in getattr(args, "without", "").split(",") if name.strip()]
    if not without:
        return config
    if config.loop_version < 4:
        sys.exit("--without needs --loop-version 4 or later: older agents have no features to switch off.")
    try:
        return config.without(without)
    except ValueError as exc:
        sys.exit(str(exc))


def add_version_options(p: argparse.ArgumentParser) -> None:
    """Which agent version runs, and which of its features (from v1.4) it runs without (for ablations)."""
    p.add_argument(
        "--loop-version",
        type=int,
        choices=range(1, NEWEST_LOOP_VERSION + 1),
        default=LOOP_VERSION,
        help=f"agent v1.N (default {LOOP_VERSION}, the published agent); 3 is what the v1.3 results used; 5 adds what "
        "shop code can run to the prompt and verifies fixes where shop code may use a thread pool",
    )
    p.add_argument(
        "--without",
        default="",
        metavar="FEATURE,...",
        help="switch off features of v1.4 and later: "
        + "; ".join(f"{name} ({text})" for name, text in FEATURES.items()),
    )


def add_agent_options(p: argparse.ArgumentParser) -> None:
    """Model options and the per-run limits. A limit set away from its default is written into the agent's
    version string (``Limits.tag``), so results run under other limits never pass for the same agent."""
    add_model_options(p)
    default = Limits()
    p.add_argument("--max-cost", type=float, default=default.max_cost_usd, help="stop a run after this many USD")
    p.add_argument("--max-tool-calls", type=int, default=default.max_tool_calls, help="tool calls per run")
    p.add_argument("--max-turns", type=int, default=default.max_turns, help="model turns per run")
    p.add_argument("--max-seconds", type=float, default=default.max_wall_s, help="wall-clock seconds per run")
    p.add_argument("--runs", default="runs", help="where run directories go")


def add_model_options(p: argparse.ArgumentParser) -> None:
    """Which model answers, through which provider, and where a proposed fix is verified."""
    p.add_argument(
        "--provider",
        choices=PROVIDERS,
        default="claude-code",
        help="claude-code: your logged-in Claude Code (no API key); anthropic: the API with ANTHROPIC_API_KEY",
    )
    # Only priced models: the agent's spend limit needs a price before the first call is made.
    p.add_argument("--model", choices=sorted(PRICES), default="claude-sonnet-5-5")
    p.add_argument("--effort", choices=["low", "medium", "high"], default=None)
    p.add_argument("--isolation", choices=["docker", "process"], default="docker")


def add_judge_model_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--mode", choices=MODES, default="cache")
    p.add_argument("--recordings", default="recordings/judge")
    p.add_argument("--provider", choices=PROVIDERS, default="claude-code")
    p.add_argument("--model", default="claude-opus-5-5")
