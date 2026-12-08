"""``pack-recordings``: fold loose recorded responses into packs, or verify the packs (see ``agent.store``)."""

from __future__ import annotations

import argparse
from pathlib import Path

from faultfinder.agent import store
from faultfinder.cli.common import Command


def _arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("dirs", nargs="*", type=Path, default=[Path("recordings")], help="search these for stores")
    p.add_argument("--verify", action="store_true", help="check every pack instead; exit 1 on any damage")


def _run(args: argparse.Namespace) -> int:
    roots = sorted({root for top in args.dirs for root in store.find_stores(top)})
    if not roots:
        print(f"no recordings found under {', '.join(map(str, args.dirs))}")
        return 1
    bad = 0
    for root in roots:
        if args.verify:
            check = store.verify(root)
            bad += len(check.problems)
            state = "ok " if not check.problems else "BAD"
            print(f"{state} {root}: {check.records} responses in {check.packs} packs, {check.loose} loose")
            for problem in check.problems:
                print(f"    {problem}")
        else:
            report = store.pack(root)
            print(
                f"{root}: packed {report.packed} loose responses, rewrote {report.rewritten} packs, "
                f"{report.records} responses packed in all"
            )
            for path in report.kept:
                print(f"    kept loose (changed while packing): {path}")
    return 1 if bad else 0


COMMANDS = [Command("pack-recordings", "fold loose recorded responses into packs, or --verify them", _arguments, _run)]
