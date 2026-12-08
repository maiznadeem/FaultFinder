"""Raw telemetry recorded during a simulation: log lines, requests, pool, payments, queue depth."""

from __future__ import annotations

import json
import traceback
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

# Every scenario's virtual clock starts at this wall-clock time, so logs read like a real incident.
EPOCH = datetime(2026, 11, 14, 9, 0, 0, tzinfo=UTC)


def timestamp(ms: float) -> str:
    """ISO-8601 time for a virtual millisecond, to the millisecond."""
    return (EPOCH + timedelta(milliseconds=round(ms))).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def format_exception(exc: BaseException) -> str:
    """A traceback limited to the shop's own frames, as an application log would show it."""
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename.startswith("shop/")]
    lines = ["Traceback (most recent call last):"]
    for frame in frames:
        lines.append(f'  File "{frame.filename}", line {frame.lineno}, in {frame.name}')
        if frame.line:
            lines.append(f"    {frame.line.strip()}")
    lines.append(f"{type(exc).__name__}: {exc}")
    return "\n".join(lines)


@dataclass(frozen=True)
class LogLine:
    id: int
    t_ms: float
    level: str
    service: str
    event: str
    request_id: str | None
    fields: dict[str, object]
    exception: str | None

    def render(self) -> str:
        """The line as JSON, the way it would sit in a log file."""
        record: dict[str, object] = {"ts": timestamp(self.t_ms), "level": self.level, "service": self.service}
        if self.request_id:
            record["request_id"] = self.request_id
        record["event"] = self.event
        record.update(self.fields)
        if self.exception:
            record["exception"] = self.exception
        return json.dumps(record, separators=(", ", ": "), default=str)


@dataclass(frozen=True)
class RequestRecord:
    t_ms: float
    route: str
    status: int
    duration_ms: float
    queries: int


@dataclass
class Telemetry:
    logs: list[LogLine] = field(default_factory=list)
    requests: list[RequestRecord] = field(default_factory=list)
    pool: list[tuple[float, int, int]] = field(default_factory=list)
    payments: list[tuple[float, float, str]] = field(default_factory=list)
    queue_depth: list[tuple[float, int]] = field(default_factory=list)
    # The larger shop only; empty for the small one, whose metrics therefore stay exactly as they were.
    carrier: list[tuple[float, float, str, str]] = field(default_factory=list)  # (time, latency, outcome, service)
    partners: list[tuple[float, float, str]] = field(default_factory=list)
    outbox_depth: list[tuple[float, int]] = field(default_factory=list)

    def log(
        self,
        t_ms: float,
        level: str,
        service: str,
        event: str,
        request_id: str | None,
        fields: dict[str, object],
        exc: BaseException | None,
    ) -> None:
        text = format_exception(exc) if exc is not None else None
        self.logs.append(LogLine(len(self.logs) + 1, t_ms, level, service, event, request_id, fields, text))

    def request(self, record: RequestRecord) -> None:
        self.requests.append(record)

    def pool_in_use(self, t_ms: float, in_use: int, waiting: int) -> None:
        self.pool.append((t_ms, in_use, waiting))

    def payment_call(self, t_ms: float, latency_ms: float, outcome: str) -> None:
        self.payments.append((t_ms, latency_ms, outcome))

    def queue_sample(self, t_ms: float, depth: int) -> None:
        self.queue_depth.append((t_ms, depth))

    def carrier_call(self, t_ms: float, latency_ms: float, outcome: str, service: str) -> None:
        self.carrier.append((t_ms, latency_ms, outcome, service))

    def partner_call(self, t_ms: float, latency_ms: float, outcome: str) -> None:
        self.partners.append((t_ms, latency_ms, outcome))

    def outbox_sample(self, t_ms: float, depth: int) -> None:
        self.outbox_depth.append((t_ms, depth))
