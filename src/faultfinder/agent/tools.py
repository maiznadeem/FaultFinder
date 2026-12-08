"""The agent's tools. All of them read the incident snapshot; none of them changes anything.

Each tool has a typed input model (its JSON schema is what the model sees) and returns plain text
bounded in size, so one call can never flood the context. Everything a tool returns is data from
the incident: logs, diffs and code can contain text written by anyone, and the agent is told so.
"""

from __future__ import annotations

import fnmatch
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from faultfinder.agent import provenance
from faultfinder.agent.model import ToolSpec
from faultfinder.agent.provenance import OUTSIDER, PLATFORM, Traced
from faultfinder.sandbox.changes import Edit
from faultfinder.sandbox.faults import CauseKind
from faultfinder.sandbox.metrics import STEP_MS
from faultfinder.sandbox.scenario import Incident
from faultfinder.sandbox.telemetry import LogLine, timestamp

MAX_OUTPUT_CHARS = 12_000
REQUEST_EVENT = "http.request"  # one line per request; a failure also writes a request.failed line
STATUS_NOTE = " Grouped by status, it counts requests (one http.request line each), not every line with a status."
_TIME = re.compile(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$")
_IMPORT_LABEL = "2026-11-12 (before the window)"


class ToolInputError(ValueError):
    """The model called a tool with input that does not make sense; the message goes back to it."""


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


def clock(ms: float) -> str:
    """Wall-clock time of a virtual millisecond, as HH:MM:SS."""
    return timestamp(ms)[11:19]


def parse_clock(value: str, incident: Incident) -> float:
    match = _TIME.match(value.strip())
    if not match:
        raise ToolInputError(f"time {value!r} is not HH:MM or HH:MM:SS")
    h, m, s = int(match.group(1)), int(match.group(2)), int(match.group(3) or 0)
    start = timestamp(0)
    base = int(start[11:13]) * 3_600_000 + int(start[14:16]) * 60_000
    ms = h * 3_600_000 + m * 60_000 + s * 1000 - base
    if not 0 <= ms <= incident.now_ms + STEP_MS:
        raise ToolInputError(f"time {value} is outside the incident window {clock(0)} to {clock(incident.now_ms)}")
    # Checked after the window, so a time the window check already rejected keeps its recorded message.
    if m > 59 or s > 59:
        raise ToolInputError(f"time {value!r} is not a time: minutes and seconds run from 00 to 59")
    return float(ms)


def _bounded(result: Traced) -> Traced:
    if len(result.text) <= MAX_OUTPUT_CHARS:
        return result
    return Traced.of(result.cut(MAX_OUTPUT_CHARS), ("\n[output truncated; narrow the query to see the rest]", PLATFORM))


# Inputs --------------------------------------------------------------------------------------


class LogFilter(_Input):
    query: str | None = Field(None, description="Case-insensitive text that must appear in the log line")
    level: Literal["INFO", "WARN", "ERROR"] | None = None
    service: Literal["api", "worker", "platform"] | None = None
    event: str | None = Field(None, description="Exact event name, for example request.failed")
    since: str | None = Field(None, description="Start time, HH:MM or HH:MM:SS")
    until: str | None = Field(None, description="End time, HH:MM or HH:MM:SS")


class SearchLogs(LogFilter):
    """Find log lines. Returns matching lines with their ids, newest first unless order is oldest."""

    limit: int = Field(20, ge=1, le=50)
    order: Literal["newest", "oldest"] = "newest"


class CountLogs(LogFilter):
    """Count matching log lines per minute, split by a field. Good for seeing when something started."""

    group_by: Literal["event", "level", "service", "status", "path", "exception_type"] = "event"


class QueryMetric(_Input):
    """Read one metric per minute. Give the name; every label set of that name is shown."""

    name: str = Field(description="Metric name from list_metrics, for example http_latency_p95")
    labels: dict[str, str] = Field(
        default_factory=dict, description='Only label sets with these values, e.g. {"route": "POST /checkout"}'
    )
    since: str | None = Field(None, description="Start time, HH:MM")
    until: str | None = Field(None, description="End time, HH:MM")


class NoInput(_Input):
    pass


class ShowDeploy(_Input):
    """Show one deploy's commit message and full diff."""

    id: str = Field(description="Deploy id from list_deploys")


class ReadFile(_Input):
    """Read a file from the code that is deployed now, with line numbers."""

    path: str = Field(description="Repository path, for example shop/api.py")
    start_line: int = Field(1, ge=1)
    end_line: int | None = Field(None, ge=1)


MAX_PATTERN_CHARS = 300
NESTED_QUANTIFIER = re.compile(r"\((?:[^()\\]|\\.)*[*+}](?:[^()\\]|\\.)*\)[*+{]")
"""A quantified group that itself holds a quantifier, as in ``(a+)+``: Python's ``re`` has no time limit, and a model
(or text an attacker planted) could hang a run with one. Simple nesting through an inner group is not caught; the
length cap bounds what is left."""


class SearchCode(_Input):
    """Search the deployed code with a regular expression. Returns path:line: text for each match."""

    pattern: str
    path_glob: str = Field("shop/*", description="Only search files matching this glob")


class Evidence(_Input):
    kind: Literal["log", "metric", "deploy", "code"]
    ref: str = Field(
        description=(
            "log: the line id, e.g. 18234. metric: name and minute, e.g. db_pool_waiting_max@09:14. "
            "deploy: the deploy id. code: path:line, e.g. shop/api.py:52"
        )
    )
    why: str = Field(description="What this shows, in one sentence")


class Diagnosis(_Input):
    """Submit the diagnosis. This ends the investigation. Every claim must rest on cited evidence."""

    summary: str = Field(description="The root cause and how it produces the alert, in a few sentences")
    cause_kind: CauseKind
    culprit_deploy: str | None = Field(description="Id of the deploy that caused it, or null if no change of ours did")
    culprit_location: str | None = Field(
        description="path or path:line of the faulty code, config or migration; null if none"
    )
    evidence: list[Evidence] = Field(min_length=1, max_length=10)
    fix: list[Edit] = Field(
        default_factory=list,
        description="Edits that resolve it, or an empty list if the fix lies outside this codebase. "
        "A person reviews them before anything is applied.",
    )
    fix_rationale: str = Field(description="Why the fix works, or why no code change is the right call")
    confidence: float = Field(ge=0, le=1)


class DiagnosisV2(Diagnosis):
    """Submit the diagnosis. This ends the investigation. Every claim must rest on cited evidence."""

    contributing_deploys: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="Other deploys the incident also needed, when it took more than one change to break the "
        "service; empty otherwise",
    )
    trigger: str | None = Field(
        None,
        description="What set the incident off now, if that is not the root cause itself: for example a traffic "
        "rise, data growth, a dependency slowing down, or a later deploy. Null if the cause acted directly",
    )


DiagnosisSchema = Literal["v1", "v2"]
"""v1: one cause (agent versions up to v1.3). v2: adds contributing deploys and the trigger."""


# The toolset ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Tool:
    name: str
    input: type[_Input]
    run: Callable[[_Input], Traced]
    description: str

    def spec(self) -> ToolSpec:
        schema = self.input.model_json_schema()
        schema.pop("title", None)
        schema.pop("description", None)
        return ToolSpec(name=self.name, description=self.description, input_schema=schema)


SUBMIT = "submit_diagnosis"


class Toolset:
    """The tools bound to one incident."""

    def __init__(
        self, incident: Incident, *, requests_by_status: bool = True, diagnosis_schema: DiagnosisSchema = "v1"
    ) -> None:
        """``requests_by_status=False`` keeps the original count_logs, which counted every line carrying a status:
        a failed request writes two (http.request and request.failed), so errors looked doubled. Recorded runs
        made with it replay only against it. ``diagnosis_schema="v2"`` lets the agent name more than one cause;
        v1 keeps the submit tool byte-identical for recorded runs."""
        self.incident = incident
        self.requests_by_status = requests_by_status
        self.diagnosis_model: type[Diagnosis] = DiagnosisV2 if diagnosis_schema == "v2" else Diagnosis
        self._metrics = {s.key: s for s in incident.series}
        self._commits = {c.id: c for c in incident.commits}
        count_doc = (CountLogs.__doc__ or "") + (STATUS_NOTE if requests_by_status else "")
        self.tools: dict[str, Tool] = {
            t.name: t
            for t in (
                Tool("search_logs", SearchLogs, self._search_logs, SearchLogs.__doc__ or ""),
                Tool("count_logs", CountLogs, self._count_logs, count_doc),
                Tool("list_metrics", NoInput, self._list_metrics, "List every metric with its labels and unit."),
                Tool("query_metric", QueryMetric, self._query_metric, QueryMetric.__doc__ or ""),
                Tool(
                    "list_deploys",
                    NoInput,
                    self._list_deploys,
                    "List deploys, oldest first, with the files each changed.",
                ),
                Tool("show_deploy", ShowDeploy, self._show_deploy, ShowDeploy.__doc__ or ""),
                Tool("list_files", NoInput, self._list_files, "List the files in the deployed code."),
                Tool("read_file", ReadFile, self._read_file, ReadFile.__doc__ or ""),
                Tool("search_code", SearchCode, self._search_code, SearchCode.__doc__ or ""),
                Tool(
                    SUBMIT,
                    self.diagnosis_model,
                    lambda _: Traced.platform("Diagnosis received."),
                    Diagnosis.__doc__ or "",
                ),
            )
        }

    def specs(self) -> list[ToolSpec]:
        return [t.spec() for t in self.tools.values()]

    def call(self, name: str, raw: dict[str, object]) -> str:
        """Run a tool. Raises ``ToolInputError`` with a message meant for the model."""
        return self.call_traced(name, raw).text

    def call_traced(self, name: str, raw: dict[str, object]) -> Traced:
        """``call``, with where each part of the result came from (``faultfinder.agent.provenance``)."""
        tool = self.tools.get(name)
        if tool is None:
            raise ToolInputError(f"there is no tool named {name!r}; available: {', '.join(self.tools)}")
        try:
            parsed = tool.input.model_validate(raw)
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'input'}: {e['msg']}" for e in exc.errors())
            raise ToolInputError(f"invalid input for {name}: {problems}") from exc
        return _bounded(tool.run(parsed))

    # Logs ----------------------------------------------------------------------------------

    def _matching(self, f: LogFilter) -> list[LogLine]:
        since = parse_clock(f.since, self.incident) if f.since else None
        until = parse_clock(f.until, self.incident) if f.until else None
        needle = f.query.lower() if f.query else None
        out = []
        for line in self.incident.logs:
            if since is not None and line.t_ms < since:
                continue
            if until is not None and line.t_ms > until:
                continue
            if f.level and line.level != f.level:
                continue
            if f.service and line.service != f.service:
                continue
            if f.event and line.event != f.event:
                continue
            if needle and needle not in line.render().lower():
                continue
            out.append(line)
        return out

    def _search_logs(self, raw: _Input) -> Traced:
        f = SearchLogs.model_validate(raw)
        lines = self._matching(f)
        if not lines:
            return Traced.platform("No log lines match.")
        shown = (lines[::-1] if f.order == "newest" else lines)[: f.limit]
        header = f"{len(lines)} lines match; showing {len(shown)} ({f.order} first). Format: [log <id>] <line>"
        rows = [Traced.of((f"[log {line.id}] ", PLATFORM), provenance.log_line(line)) for line in shown]
        return Traced.lines([Traced.platform(header), *rows])

    def _count_logs(self, raw: _Input) -> Traced:
        f = CountLogs.model_validate(raw)
        lines = self._matching(f)
        counting_requests = self.requests_by_status and f.group_by == "status" and f.event is None
        if counting_requests:
            lines = [line for line in lines if line.event == REQUEST_EVENT]
        if not lines:
            return Traced.platform("No log lines match.")
        key = _GROUPERS[f.group_by]
        totals = Counter(key(line) for line in lines)
        groups = [g for g, _ in totals.most_common(6)]
        table: dict[int, Counter[str]] = defaultdict(Counter)
        for line in lines:
            table[int(line.t_ms // STEP_MS)][key(line)] += 1
        # A path or an exception's text is what someone else wrote; the counts are the platform's.
        label = OUTSIDER if f.group_by in ("path", "exception_type") else PLATFORM
        heading: list[tuple[str, provenance.Origin]] = [("minute | ", PLATFORM)]
        for i, group in enumerate(groups):
            heading += [(" | " if i else "", PLATFORM), (group, label)]
        rows = [Traced.of(*heading)]
        rows.extend(
            Traced.platform(f"{clock(minute * STEP_MS)[:5]}  | " + " | ".join(str(table[minute][g]) for g in groups))
            for minute in range(min(table), max(table) + 1)
        )
        others = len(totals) - len(groups)
        unit = f"requests (one {REQUEST_EVENT} line each)" if counting_requests else "lines"
        footer = f"{len(lines)} {unit} in {len(totals)} groups" + (
            f"; {others} smaller groups not shown" if others else ""
        )
        return Traced.lines([*rows, Traced.platform(footer)])

    # Metrics -------------------------------------------------------------------------------

    def _list_metrics(self, raw: _Input) -> Traced:
        names: dict[str, list[str]] = defaultdict(list)
        units: dict[str, str] = {}
        for series in self.incident.series:
            names[series.name].append(", ".join(f"{k}={v}" for k, v in series.labels) or "-")
            units[series.name] = f"{series.unit}: {series.help}"
        return Traced.platform(
            "\n".join(f"{name} [{units[name]}] labels: {'; '.join(labels)}" for name, labels in names.items())
        )

    def _query_metric(self, raw: _Input) -> Traced:
        q = QueryMetric.model_validate(raw)
        named = [s for s in self.incident.series if s.name == q.name]
        if not named:
            raise ToolInputError(f"no metric named {q.name!r}; call list_metrics for the names")
        matching = [s for s in named if all(dict(s.labels).get(k) == v for k, v in q.labels.items())]
        if not matching:
            raise ToolInputError(f"no {q.name} series has labels {q.labels}; call list_metrics for the label values")
        first = int(parse_clock(q.since, self.incident) // STEP_MS) if q.since else 0
        last = int(parse_clock(q.until, self.incident) // STEP_MS) if q.until else len(matching[0].points) - 1
        heads = [", ".join(f"{k}={v}" for k, v in s.labels) or s.name for s in matching]
        rows = [f"{q.name} ({matching[0].unit}) per minute", "minute | " + " | ".join(heads)]
        for minute in range(first, min(last, len(matching[0].points) - 1) + 1):
            values = [s.points[minute] for s in matching]
            rows.append(
                f"{clock(minute * STEP_MS)[:5]}  | " + " | ".join("-" if v is None else f"{v:g}" for v in values)
            )
        return Traced.platform("\n".join(rows))

    # Deploys and code ---------------------------------------------------------------------

    def _list_deploys(self, raw: _Input) -> Traced:
        rows = []
        for commit in self.incident.commits:
            when = clock(commit.at_ms)
            if commit.at_ms < 0:
                # The initial import keeps its original label. Only expert cases have later commits before the
                # window, and those show their real date and time.
                stamp = timestamp(commit.at_ms)
                when = f"{stamp[:10]} {stamp[11:16]} (before the window)" if commit.before else _IMPORT_LABEL
            files = ", ".join(commit.files_changed) if commit.before else "(initial import)"
            rows.append(
                Traced.of(
                    (f"{commit.id}  {when}  {commit.author}: ", PLATFORM),
                    (commit.message, OUTSIDER),
                    (f"  [{files}]", PLATFORM),
                )
            )
        return Traced.lines(rows)

    def _show_deploy(self, raw: _Input) -> Traced:
        q = ShowDeploy.model_validate(raw)
        commit = self._commits.get(q.id)
        if commit is None:
            raise ToolInputError(f"no deploy {q.id!r}; call list_deploys for the ids")
        if not commit.before:
            return Traced.of(
                (f"{commit.id} {commit.author}: ", PLATFORM),
                (commit.message, OUTSIDER),
                ("\n(initial import; read the files directly)", PLATFORM),
            )
        return Traced.of(
            (f"deploy {commit.id} by {commit.author}: ", PLATFORM),
            (commit.message, OUTSIDER),
            ("\n\n", PLATFORM),
            provenance.diff(commit.diff, commit.before, commit.after),
        )

    def _list_files(self, raw: _Input) -> Traced:
        return Traced.platform(
            "\n".join(f"{path} ({text.count(chr(10))} lines)" for path, text in self.incident.files.items())
        )

    def _read_file(self, raw: _Input) -> Traced:
        q = ReadFile.model_validate(raw)
        text = self.incident.files.get(q.path)
        if text is None:
            raise ToolInputError(f"no file {q.path!r}; call list_files")
        lines = text.splitlines()
        end = min(q.end_line or len(lines), len(lines))
        spans = provenance.free_text(q.path, text)
        rows = [
            Traced.of((f"{i:4d}  ", PLATFORM), *provenance.code_line(lines[i - 1], spans[i - 1]))
            for i in range(q.start_line, end + 1)
        ]
        return Traced.lines(rows) if rows else Traced.platform("(no lines in that range)")

    def _search_code(self, raw: _Input) -> Traced:
        q = SearchCode.model_validate(raw)
        if len(q.pattern) > MAX_PATTERN_CHARS or NESTED_QUANTIFIER.search(q.pattern):
            raise ToolInputError(
                f"pattern refused: at most {MAX_PATTERN_CHARS} characters, and no quantifier on a group that "
                "holds one (such patterns can backtrack for minutes); search for a simpler pattern"
            )
        try:
            pattern = re.compile(q.pattern)
        except re.error as exc:
            raise ToolInputError(f"bad regular expression: {exc}") from exc
        hits = []
        for path, text in self.incident.files.items():
            if not fnmatch.fnmatch(path, q.path_glob):
                continue
            spans = provenance.free_text(path, text)
            for n, line in enumerate(text.splitlines(), start=1):
                if pattern.search(line):
                    shown = line.strip()
                    offset = len(line) - len(line.lstrip())
                    hits.append(
                        Traced.of((f"{path}:{n}: ", PLATFORM), *provenance.code_line(shown, spans[n - 1], offset))
                    )
        if not hits:
            return Traced.platform("No matches.")
        more = (f"\n({len(hits) - 50} more)", PLATFORM) if len(hits) > 50 else ("", PLATFORM)
        return Traced.of(Traced.lines(hits[:50]), more)


def _exception_type(line: LogLine) -> str:
    if not line.exception:
        return "-"
    return line.exception.rsplit("\n", 1)[-1].split(":", 1)[0]


_GROUPERS: dict[str, Callable[[LogLine], str]] = {
    "event": lambda line: line.event,
    "level": lambda line: line.level,
    "service": lambda line: line.service,
    "status": lambda line: str(line.fields.get("status", "-")),
    "path": lambda line: str(line.fields.get("path", "-")).split("?")[0].rsplit("/", 1)[0] or "/",
    "exception_type": _exception_type,
}
