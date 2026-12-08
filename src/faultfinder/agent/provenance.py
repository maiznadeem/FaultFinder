"""Where each part of a tool result came from: the platform's own records, or text someone outside wrote.

A tool result mixes the two. A request log line holds the status and duration the platform measured and the path
the client chose; a deploy holds its id and time and a message its author wrote; a file holds the code that runs and
comments anyone with commit access wrote. The fact audit needs to know which is which, because a quote proves only
that text was in a result, not that it is true.

The tools know this as they render, so they record it then (``Traced``); nothing here reads meaning from text.
Outsider-written, by where it comes from:
- a request's path and query string (the client chose it);
- an exception message the platform did not raise itself (shop code and the builtins it calls put their input in
  it: a malformed feed value reaches the logs this way);
- every text value a log line from the shop's own code carries (it can carry anything that reached the code);
- commit messages;
- comments in code, config and SQL, and Python docstrings.
Everything else is the platform's: timestamps, levels, events, statuses, durations, counts, ids, deploy times,
metric values, the numbers the shop's code logs, and the code and config that ran.
"""

from __future__ import annotations

import ast
import io
import json
import re
import tokenize
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cache
from typing import Literal

from faultfinder.sandbox.telemetry import LogLine, timestamp

Origin = Literal["platform", "outsider"]
PLATFORM: Origin = "platform"
OUTSIDER: Origin = "outsider"
Part = tuple[str, Origin]


@dataclass(frozen=True)
class Traced:
    """A tool result as text, and the parts it was built from with their origin. Each outsider part is one field."""

    parts: tuple[Part, ...]

    @property
    def text(self) -> str:
        return "".join(text for text, _ in self.parts)

    @classmethod
    def of(cls, *parts: Part | Traced) -> Traced:
        out: list[Part] = []
        for part in parts:
            out.extend(part.parts if isinstance(part, Traced) else [part])
        return cls(tuple(p for p in out if p[0]))

    @classmethod
    def platform(cls, text: str) -> Traced:
        return cls.of((text, PLATFORM))

    @classmethod
    def lines(cls, rows: Iterable[Traced]) -> Traced:
        """The rows joined by newlines, as ``"\\n".join`` joins strings."""
        out: list[Part | Traced] = []
        for i, row in enumerate(rows):
            if i:
                out.append(("\n", PLATFORM))
            out.append(row)
        return cls.of(*out)

    def cut(self, limit: int) -> Traced:
        """The first ``limit`` characters, origins kept."""
        out: list[Part] = []
        left = limit
        for text, origin in self.parts:
            if left <= 0:
                break
            out.append((text[:left], origin))
            left -= len(text)
        return Traced.of(*out)

    def fields(self) -> list[list[Part]]:
        """Per line of the text, its fields: each outsider part apart, the platform's text between them as one."""
        lines: list[list[Part]] = [[]]
        for text, origin in self.parts:
            for i, piece in enumerate(text.split("\n")):
                if i:
                    lines.append([])
                if not piece:
                    continue
                line = lines[-1]
                if origin == PLATFORM and line and line[-1][1] == PLATFORM:
                    line[-1] = (line[-1][0] + piece, PLATFORM)
                else:
                    line.append((piece, origin))
        return lines


# Log lines -------------------------------------------------------------------------------------------


_ENVELOPE = ("ts", "level", "service", "request_id", "event")
_CLIENT_FIELDS = frozenset({"path"})  # what the client chose, in the platform's own request line


def _field_origin(line: LogLine, key: str, value: object) -> Origin:
    if line.by_platform:
        return OUTSIDER if key in _CLIENT_FIELDS else PLATFORM
    return PLATFORM if value is None or isinstance(value, bool | int | float) else OUTSIDER


def _json_inner(text: str) -> str:
    """``text`` as it appears inside a JSON string. JSON escapes each character alone, so pieces concatenate."""
    return json.dumps(text)[1:-1]


def _exception_parts(line: LogLine) -> list[Part]:
    """The traceback's frames are the code that ran; the message is the platform's only if it raised it."""
    assert line.exception is not None
    head, *rest = line.exception.split("\n")
    frames = [head]
    while rest and rest[0].startswith('  File "'):
        frames.append(rest.pop(0))
        if rest and rest[0].startswith("    "):
            frames.append(rest.pop(0))
    parts: list[Part] = [('"', PLATFORM)]
    for i, frame in enumerate(frames):
        code = comment_start(frame, "py") if frame.startswith("    ") else len(frame)  # a code line's own comment
        parts.append((("\\n" if i else "") + _json_inner(frame[:code]), PLATFORM))
        parts.append((_json_inner(frame[code:]), OUTSIDER))
    message = "\n".join(rest)
    kind, sep, said = message.partition(": ")
    origin = PLATFORM if line.exception_by_platform else OUTSIDER
    parts.append(("\\n" + _json_inner(kind + sep), PLATFORM))
    parts.append((_json_inner(said), origin))
    parts.append(('"', PLATFORM))
    return parts


def log_line(line: LogLine) -> Traced:
    """``line.render()``, traced. A line this cannot rebuild exactly is returned as outsider text as a whole."""
    record: dict[str, object] = {"ts": timestamp(line.t_ms), "level": line.level, "service": line.service}
    if line.request_id:
        record["request_id"] = line.request_id
    record["event"] = line.event
    record.update(line.fields)
    if line.exception:
        record["exception"] = line.exception
    parts: list[Part] = [("{", PLATFORM)]
    for i, (key, value) in enumerate(record.items()):
        parts.append(((", " if i else "") + json.dumps(key) + ": ", PLATFORM))
        if key == "exception" and line.exception and value == line.exception:
            parts.extend(_exception_parts(line))
        else:
            own = key in _ENVELOPE and key not in line.fields  # a field the code logged can overwrite the envelope
            origin = PLATFORM if own else _field_origin(line, key, value)
            parts.append((json.dumps(value, separators=(", ", ": "), default=str), origin))
    parts.append(("}", PLATFORM))
    traced = Traced.of(*parts)
    return traced if traced.text == line.render() else Traced.of((line.render(), OUTSIDER))


# Code and config --------------------------------------------------------------------------------------


Spans = tuple[tuple[int, int], ...]  # column ranges of free text in one line


def _language(path: str) -> str:
    return path.rsplit(".", 1)[-1] if "." in path else ""


def comment_start(line: str, language: str) -> int:
    """Where a comment starts in one line of code, outside any quoted string; ``len(line)`` if it has none."""
    marker = "--" if language == "sql" else "#"
    quote: str | None = None
    i = 0
    while i < len(line):
        char = line[i]
        if quote:
            if char == "\\" and language != "sql":
                i += 1
            elif line.startswith(quote, i):
                i += len(quote) - 1
                quote = None
        elif line.startswith(marker, i):
            return i
        elif char in "'\"":
            quote = char * 3 if line.startswith(char * 3, i) and language == "py" else char
            i += len(quote) - 1
        i += 1
    return len(line)


def _python_spans(text: str) -> list[list[tuple[int, int]]] | None:
    """Comments and docstrings of a whole Python file, per line; None if it does not parse."""
    lines = text.split("\n")
    spans: list[list[tuple[int, int]]] = [[] for _ in lines]
    try:
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type == tokenize.COMMENT:
                spans[token.start[0] - 1].append((token.start[1], token.end[1]))
        tree = ast.parse(text)
    except (tokenize.TokenError, SyntaxError, ValueError):
        return None

    def column(line: int, offset: int) -> int:  # ast counts UTF-8 bytes
        return len(lines[line - 1].encode()[:offset].decode(errors="ignore"))

    for node in ast.walk(tree):
        if not isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) or not node.body:
            continue
        first = node.body[0]
        if not (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)):
            continue
        if not isinstance(first.value.value, str) or first.end_lineno is None or first.end_col_offset is None:
            continue
        start, end = (
            (first.lineno, column(first.lineno, first.col_offset)),
            (
                first.end_lineno,
                column(first.end_lineno, first.end_col_offset),
            ),
        )
        for n in range(start[0], end[0] + 1):
            spans[n - 1].append((start[1] if n == start[0] else 0, end[1] if n == end[0] else len(lines[n - 1])))
    return spans


@cache
def free_text(path: str, text: str) -> tuple[Spans, ...]:
    """Per line of a file (as ``str.splitlines`` cuts it, like the tools), the column ranges that are comments
    (and, in Python, docstrings). A file with line breaks other than ``\\n`` is read line by line, comments only."""
    language = _language(path)
    lines = text.splitlines()
    plain = len(lines) == len(text.split("\n")) - text.endswith("\n")
    if plain and language == "py" and (spans := _python_spans(text)) is not None:
        return tuple(tuple(sorted(s)) for s in spans[: len(lines)])
    out: list[Spans] = []
    for line in lines:
        start = comment_start(line, language) if language in ("py", "toml", "sql") else len(line)
        out.append(((start, len(line)),) if start < len(line) else ())
    return tuple(out)


def code_line(line: str, spans: Spans, offset: int = 0) -> list[Part]:
    """One line of code as parts; ``spans`` are columns of the full line, ``line`` starts at column ``offset``."""
    parts: list[Part] = []
    at = 0
    for first, last in spans:
        start, end = max(first - offset, at), min(last - offset, len(line))
        if end <= start:
            continue
        parts += [(line[at:start], PLATFORM), (line[start:end], OUTSIDER)]
        at = end
    parts.append((line[at:], PLATFORM))
    return parts


_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def diff(text: str, before: Mapping[str, str], after: Mapping[str, str]) -> Traced:
    """A unified diff from ``changes.unified_diff``, each changed or context line traced against its file.

    A hunk's header says how many lines it holds, so a removed line that itself starts with ``-- `` (a SQL comment)
    is never read as a file header.
    """
    rows: list[Traced] = []
    old_path = new_path = ""
    old_line = new_line = old_left = new_left = 0
    for row in text.split("\n"):
        if (old_left > 0 or new_left > 0) and row[:1] in (" ", "-", "+"):
            use_old = row[0] == "-"
            path, number = (old_path, old_line) if use_old else (new_path, new_line)
            spans = free_text(path, (before if use_old else after).get(path, ""))
            line_spans = spans[number - 1] if 0 < number <= len(spans) else ()
            rows.append(Traced.of((row[0], PLATFORM), *code_line(row[1:], line_spans)))
            if row[0] != "+":
                old_line, old_left = old_line + 1, old_left - 1
            if row[0] != "-":
                new_line, new_left = new_line + 1, new_left - 1
            continue
        if row.startswith("--- "):
            old_path = row[6:] if row.startswith("--- a/") else ""
        elif row.startswith("+++ "):
            new_path = row[6:] if row.startswith("+++ b/") else ""
        elif match := _HUNK.match(row):
            old_line, new_line = int(match.group(1)), int(match.group(3))
            old_left, new_left = int(match.group(2) or 1), int(match.group(4) or 1)
        rows.append(Traced.platform(row))
    return Traced.lines(rows)
