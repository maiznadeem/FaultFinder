"""What several subcommands share: the ``Command`` record, model providers and their options."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from faultfinder.agent.anthropic_provider import AnthropicProvider
from faultfinder.agent.claude_code_provider import ClaudeCodeProvider, ClaudeCodeUnavailable
from faultfinder.agent.loop import AgentConfig, Limits
from faultfinder.agent.model import Provider
from faultfinder.agent.pricing import PRICES
from faultfinder.agent.prompts import Defence
from faultfinder.agent.store import Mode, ResponseStore, StoredProvider

MODES = ["live", "record", "replay", "cache"]
PROVIDERS = ["claude-code", "anthropic"]


@dataclass(frozen=True)
class Command:
    name: str
    help: str
    add_arguments: Callable[[argparse.ArgumentParser], None]
    run: Callable[[argparse.Namespace], int]


def provider(mode: Mode, recordings: Path | None, kind: str = "claude-code") -> StoredProvider:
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
    defence: Defence = getattr(args, "defence", "prompt")
    return AgentConfig(model=args.model, effort=args.effort, limits=Limits(max_cost_usd=args.max_cost), defence=defence)


def add_agent_options(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--provider",
        choices=PROVIDERS,
        default="claude-code",
        help="claude-code: your logged-in Claude Code (no API key); anthropic: the API with ANTHROPIC_API_KEY",
    )
    # Only priced models: the agent's spend limit needs a price before the first call is made.
    p.add_argument("--model", choices=sorted(PRICES), default="claude-sonnet-5-5")
    p.add_argument("--effort", choices=["low", "medium", "high"], default=None)
    p.add_argument("--max-cost", type=float, default=1.0, help="stop a run after this many USD")
    p.add_argument("--runs", default="runs", help="where run directories go")
    p.add_argument("--isolation", choices=["docker", "process"], default="docker")


def add_judge_model_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--mode", choices=MODES, default="cache")
    p.add_argument("--recordings", default="recordings/judge")
    p.add_argument("--provider", choices=PROVIDERS, default="claude-code")
    p.add_argument("--model", default="claude-opus-5-5")
