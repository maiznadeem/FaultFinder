"""Whole-file writes that a crash or Ctrl-C cannot leave half done."""

from __future__ import annotations

import os
import tempfile
import time
from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel

REPLACE_WAITS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8)
"""Seconds to wait before each retry of the final rename (about 1.6 s in all). On Windows a rename over a file that
another handle has open fails with ``PermissionError`` until that handle closes; readers here (the viewer, a report,
a second evaluation) hold a file only while they read it, so a short wait is enough. Past that, the error is real."""


def _replace(temp: Path, path: Path) -> None:
    for wait in REPLACE_WAITS:
        try:
            temp.replace(path)
        except PermissionError:
            time.sleep(wait)
        else:
            return
    temp.replace(path)


def write_text(path: Path, text: str) -> None:
    """Write ``text`` to a temporary file beside ``path``, then rename it over ``path`` in one step.

    The temporary file is in the same directory because a rename is only atomic within one filesystem.
    Readers see the old file or the new one, never a mix. If a reader holds ``path`` open on Windows, the rename
    is retried for a moment (``REPLACE_WAITS``) and then the ``PermissionError`` is raised.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as out:
            out.write(text)
            out.flush()
            os.fsync(out.fileno())
        _replace(Path(temp), path)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


def write_jsonl(path: Path, rows: Iterable[BaseModel]) -> None:
    write_text(path, "".join(row.model_dump_json() + "\n" for row in rows))
