"""Tracing with OpenTelemetry, following the GenAI semantic conventions.

Spans (names and attributes from github.com/open-telemetry/semantic-conventions-genai v0.1.0, which
is still marked "Development"):

    invoke_agent faultfinder        INTERNAL   one per run
      chat <model>                  CLIENT     one per model call
      execute_tool <tool>           INTERNAL   one per tool call

Token counts follow the convention's Anthropic rule: ``gen_ai.usage.input_tokens`` includes cache
reads and writes, which are also reported on their own. The convention has no cost attribute, so
cost goes in ``faultfinder.cost_usd``.

Every run writes its spans to ``trace.jsonl`` in the run's directory (the ``faultfinder trace``
command reads it). If ``OTEL_EXPORTER_OTLP_ENDPOINT`` is set and the ``otlp`` extra is installed,
the same spans also go to that endpoint (Jaeger, Phoenix, any OTLP collector).

Message content stays off the spans unless ``OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT`` (or the
name the OTel Python GenAI packages read, ``..._CAPTURE_MESSAGE_CONTENT``) is ``SPAN_ONLY`` or
``SPAN_AND_EVENT``; then tool arguments and results are recorded as span attributes.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.trace import Span, SpanKind, Status, StatusCode

from faultfinder.agent.model import ModelRequest, ModelResponse

logger = logging.getLogger(__name__)
AGENT_NAME = "faultfinder"
_CONTENT_VARS = ("OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT", "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT")


def capture_content() -> bool:
    return any(os.environ.get(var, "").upper() in ("SPAN_ONLY", "SPAN_AND_EVENT") for var in _CONTENT_VARS)


class JsonlSpanExporter(SpanExporter):
    """Appends each finished span to a JSON Lines file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        with self.path.open("a", encoding="utf-8") as out:
            for span in spans:
                out.write(json.dumps(span_record(span), sort_keys=True) + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


def span_record(span: ReadableSpan) -> dict[str, object]:
    ctx = span.get_span_context()
    parent = span.parent
    return {
        "name": span.name,
        "kind": span.kind.name if span.kind else "INTERNAL",
        "trace_id": f"{ctx.trace_id:032x}" if ctx else "",
        "span_id": f"{ctx.span_id:016x}" if ctx else "",
        "parent_id": f"{parent.span_id:016x}" if parent else None,
        "start_ns": span.start_time,
        "end_ns": span.end_time,
        "status": span.status.status_code.name,
        "status_description": span.status.description,
        "attributes": dict(span.attributes or {}),
    }


def _otlp_processor() -> BatchSpanProcessor | None:
    if not os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return None
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (  # noqa: PLC0415
            OTLPSpanExporter,
        )
    except ImportError:  # the otlp extra is optional, but an endpoint set without it is a mistake worth saying
        logger.warning("OTEL_EXPORTER_OTLP_ENDPOINT is set but the otlp extra is not installed; spans are not exported")
        return None
    return BatchSpanProcessor(OTLPSpanExporter())


class RunTracer:
    """Spans for one agent run. Owns its tracer provider so runs never mix."""

    def __init__(self, trace_file: Path | None, *, run_id: str) -> None:
        self.run_id = run_id
        self.provider = TracerProvider(resource=Resource.create({"service.name": AGENT_NAME}))
        if trace_file is not None:
            self.provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter(trace_file)))
        if (otlp := _otlp_processor()) is not None:
            self.provider.add_span_processor(otlp)
        self.tracer = self.provider.get_tracer("faultfinder")
        self.content = capture_content()

    @contextmanager
    def agent(self, model: str, case_id: str) -> Iterator[Span]:
        with self.tracer.start_as_current_span(f"invoke_agent {AGENT_NAME}", kind=SpanKind.INTERNAL) as span:
            span.set_attributes(
                {
                    "gen_ai.operation.name": "invoke_agent",
                    "gen_ai.agent.name": AGENT_NAME,
                    "gen_ai.conversation.id": self.run_id,
                    "gen_ai.agent.invocation.root": True,
                    "gen_ai.request.model": model,
                    "faultfinder.case_id": case_id,
                }
            )
            yield span

    @contextmanager
    def chat(self, request: ModelRequest, provider: str) -> Iterator[Span]:
        with self.tracer.start_as_current_span(f"chat {request.model}", kind=SpanKind.CLIENT) as span:
            span.set_attributes(
                {
                    "gen_ai.operation.name": "chat",
                    "gen_ai.provider.name": provider,
                    "gen_ai.request.model": request.model,
                    "gen_ai.request.max_tokens": request.max_tokens,
                    "gen_ai.conversation.id": self.run_id,
                    "faultfinder.turn": len(request.messages),
                }
            )
            if request.effort:
                span.set_attribute("gen_ai.request.reasoning.level", request.effort)
            yield span

    def record_response(self, span: Span, response: ModelResponse, cost_usd: float) -> None:
        usage = response.usage
        span.set_attributes(
            {
                "gen_ai.response.id": response.id,
                "gen_ai.response.model": response.model,
                "gen_ai.response.finish_reasons": [response.stop_reason],
                "gen_ai.usage.input_tokens": usage.total_input,
                "gen_ai.usage.output_tokens": usage.output_tokens,
                "gen_ai.usage.cache_read.input_tokens": usage.cache_read_tokens,
                "gen_ai.usage.cache_write.input_tokens": usage.cache_write_tokens,
                "faultfinder.cost_usd": round(cost_usd, 6),
                "faultfinder.provider_latency_ms": response.latency_ms,
                "faultfinder.tool_calls": [use.name for use in response.tool_uses],
            }
        )

    @contextmanager
    def tool(self, name: str, call_id: str, arguments: dict[str, object]) -> Iterator[Span]:
        with self.tracer.start_as_current_span(f"execute_tool {name}", kind=SpanKind.INTERNAL) as span:
            span.set_attributes(
                {
                    "gen_ai.operation.name": "execute_tool",
                    "gen_ai.tool.name": name,
                    "gen_ai.tool.call.id": call_id,
                    "gen_ai.tool.type": "function",
                    "gen_ai.conversation.id": self.run_id,
                }
            )
            if self.content:
                span.set_attribute("gen_ai.tool.call.arguments", json.dumps(arguments))
            yield span

    def record_tool_result(self, span: Span, result: str, error: str | None) -> None:
        span.set_attribute("faultfinder.result_chars", len(result))
        if self.content:
            span.set_attribute("gen_ai.tool.call.result", result)
        if error is not None:
            span.set_attribute("error.type", error)
            span.set_status(Status(StatusCode.ERROR, result[:200]))

    def close(self) -> None:
        self.provider.shutdown()
