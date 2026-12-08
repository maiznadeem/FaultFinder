"""Edits to a source tree, and unified diffs between trees.

Faults are introduced as ordinary commits built from these edits, and the agent's proposed fix
uses the same format, so a fix can be applied and re-run exactly like a deploy.
"""

from __future__ import annotations

import difflib
import hashlib
from collections.abc import Iterable, Mapping

from pydantic import BaseModel, Field


class EditError(ValueError):
    """An edit could not be applied to the tree."""


class Edit(BaseModel):
    """Replace one exact, unique snippet in a file. An empty ``old`` with a new path creates the file."""

    path: str = Field(description="Repository path, for example shop/api.py")
    old: str = Field(description="Exact text to replace; must occur exactly once. Empty to create a new file.")
    new: str = Field(description="Replacement text")


def apply_edits(files: Mapping[str, str], edits: Iterable[Edit]) -> dict[str, str]:
    """Return a new tree with every edit applied, or raise ``EditError`` naming the first that fails."""
    out = dict(files)
    for edit in edits:
        if not edit.path.startswith("shop/") or ".." in edit.path:
            raise EditError(f"{edit.path}: edits may only touch files under shop/")
        if edit.old == "":
            if edit.path in out:
                raise EditError(f"{edit.path}: file already exists; give the exact text to replace")
            out[edit.path] = edit.new
            continue
        if edit.path not in out:
            raise EditError(f"{edit.path}: no such file")
        text = out[edit.path]
        count = text.count(edit.old)
        if count != 1:
            raise EditError(f"{edit.path}: the text to replace occurs {count} times, expected exactly once")
        first = text.index(edit.old)
        if (second := text.find(edit.old, first + 1)) != -1:
            # str.count skips overlapping matches: "aa" counts once in "aaa", though it starts at two places.
            raise EditError(
                f"{edit.path}: the text to replace overlaps itself, starting at characters {first} and {second}; "
                "give a longer snippet that occurs at exactly one place"
            )
        out[edit.path] = text[:first] + edit.new + text[first + len(edit.old) :]
    return dict(sorted(out.items()))


def unified_diff(before: Mapping[str, str], after: Mapping[str, str]) -> str:
    """A git-style unified diff of every changed file."""
    chunks: list[str] = []
    for path in sorted(set(before) | set(after)):
        old, new = before.get(path), after.get(path)
        if old == new:
            continue
        chunks.extend(
            difflib.unified_diff(
                (old or "").splitlines(keepends=True),
                (new or "").splitlines(keepends=True),
                fromfile=f"a/{path}" if old is not None else "/dev/null",
                tofile=f"b/{path}" if new is not None else "/dev/null",
            )
        )
    return "".join(line if line.endswith("\n") else line + "\n" for line in chunks)


def changed_files(before: Mapping[str, str], after: Mapping[str, str]) -> list[str]:
    return sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))


def commit_id(parent: str, message: str, files: Mapping[str, str]) -> str:
    """A short, stable, git-like id for a commit."""
    digest = hashlib.sha1(parent.encode())
    digest.update(message.encode())
    for path, text in sorted(files.items()):
        digest.update(path.encode())
        digest.update(text.encode())
    return digest.hexdigest()[:7]
