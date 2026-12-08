"""Command line: run the agent on a case, replay the demo, run and report evaluations, view a trace.

This package only parses and dispatches. Each subcommand is a ``Command``: its name, its help line, a
function that adds its arguments, and a function that runs it. To add one, write a ``Command`` in the
module it belongs to (or a new module) and list it in ``COMMANDS`` below.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence

from faultfinder.cli import agent, baselines, judging, recordings, results
from faultfinder.cli.common import Command

COMMANDS: list[Command] = [*agent.COMMANDS, *baselines.COMMANDS, *results.COMMANDS, *judging.COMMANDS]
COMMANDS += recordings.COMMANDS


def build_parser(commands: Sequence[Command] = COMMANDS) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="faultfinder", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for command in commands:
        p = sub.add_parser(command.name, help=command.help)
        command.add_arguments(p)
        p.add_argument("-v", "--verbose", action="store_true", help="also log retries, skipped runs and other detail")
        p.set_defaults(run=command.run)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # Diagnostics (retries, budget stops, skipped runs, judge errors) go through logging, to stderr;
    # what a command reports goes to stdout with print.
    logging.basicConfig(format="%(levelname)s: %(message)s")
    logging.getLogger("faultfinder").setLevel(logging.INFO if args.verbose else logging.WARNING)
    code: int = args.run(args)
    return code
