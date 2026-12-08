"""The agent loop: ask the model, run the tools it calls, repeat until it submits a diagnosis.

The loop owns every limit (turns, tool calls, spend, wall time) and every failure path (an unpriced
model, bad tool input, unknown tools, a tool that crashes, invalid citations, truncated replies,
refusals, provider errors), so the run always ends with a definite status rather than an exception.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from pydantic import ValidationError

from faultfinder.agent import prompts
from faultfinder.agent.model import (
    Block,
    DeadlineExceeded,
    Message,
    ModelError,
    ModelRequest,
    ModelResponse,
    Provider,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    Usage,
)
from faultfinder.agent.pricing import UnknownModelPrice, cost_usd, require_price
from faultfinder.agent.store import ReplayMiss
from faultfinder.agent.tools import SUBMIT, Diagnosis, ToolInputError, Toolset
from faultfinder.sandbox.changes import EditError, apply_edits
from faultfinder.sandbox.scenario import Incident
from faultfinder.tracing import RunTracer

Status = Literal[
    "diagnosed",  # submitted a valid diagnosis
    "no_diagnosis",  # stopped talking without submitting
    "budget_exhausted",  # hit the turn, tool-call, spend or time limit
    "refused",  # the model declined
    "context_exceeded",  # the conversation outgrew the context window
    "model_error",  # the provider failed after retries, a replay had no recording, or the model has no price
]

logger = logging.getLogger(__name__)


LOOP_VERSION = 3
"""1: citations checked before a diagnosis is accepted. 2: the proposed fix must also apply to the deployed code.
3: count_logs grouped by status counts requests, not lines (a failed request writes two lines)."""

Observer = Callable[[str, dict[str, object]], None]
"""Called with ("model", {...}) after each model reply and ("tool", {...}) after each tool call."""


@dataclass(frozen=True)
class Limits:
    max_turns: int = 30
    max_tool_calls: int = 60
    max_cost_usd: float = 1.00
    max_wall_s: float = 900.0
    max_invalid_submissions: int = 2


@dataclass(frozen=True)
class AgentConfig:
    model: str = "claude-sonnet-5-5"
    effort: Literal["low", "medium", "high"] | None = None
    max_tokens: int = 8_000
    limits: Limits = field(default_factory=Limits)
    defence: prompts.Defence = "prompt"
    loop_version: int = LOOP_VERSION  # older versions stay runnable, so recorded runs replay exactly

    @property
    def version(self) -> str:
        """What identifies this agent in an evaluation: model, effort, prompt and loop versions, and defence."""
        suffix = "" if self.defence == "prompt" else f"+{self.defence}"
        loop = "" if self.loop_version == 1 else f".{self.loop_version}"
        return f"{self.model}/{self.effort or 'default'}/{prompts.PROMPT_VERSION}{loop}{suffix}"

    @classmethod
    def from_version(cls, version: str) -> AgentConfig | None:
        """The inverse of ``version``, for results stored before the config was stored itself.

        Limits and ``max_tokens`` are not in the string, so they come back as the defaults those runs used.
        None if the string is not a version of this prompt (a perturbed copy, an older prompt).
        """
        model, _, rest = version.partition("/")
        effort, _, rest = rest.partition("/")
        versions, _, defence = rest.partition("+")
        prompt, _, loop = versions.partition(".")
        if (
            not model
            or ":" in model  # a perturbed copy's prefix, "perturbed:<kind>:"
            or prompt != prompts.PROMPT_VERSION
            or effort not in ("default", "low", "medium", "high")
            or defence not in ("", "none", "spotlight")
            or not (loop == "" or loop.isdigit())
        ):
            return None
        return cls(
            model=model,
            effort=None if effort == "default" else effort,  # type: ignore[arg-type]  # checked above
            defence=defence or "prompt",  # type: ignore[arg-type]
            loop_version=int(loop or 1),
        )


@dataclass
class RunResult:
    status: Status
    diagnosis: Diagnosis | None
    detail: str
    turns: int
    tool_calls: int
    usage: Usage
    cost_usd: float
    wall_s: float
    messages: list[Message]
    model_s: float = 0.0  # summed latency of the model calls, as recorded; the same live or replayed
    live_cost_usd: float = 0.0  # the part of cost_usd from calls made now, not answered from a recording


def validate_citations(diagnosis: Diagnosis, incident: Incident) -> list[str]:
    """Every cited log line, deploy, file and metric must exist. Returns the problems found."""
    log_ids = {line.id for line in incident.logs}
    deploys = {commit.id for commit in incident.commits}
    metrics = {series.name for series in incident.series}
    problems = []
    for item in diagnosis.evidence:
        ref = item.ref.strip()
        if item.kind == "log" and not (ref.isdigit() and int(ref) in log_ids):
            problems.append(f"log line {ref!r} does not exist")
        elif item.kind == "deploy" and ref not in deploys:
            problems.append(f"deploy {ref!r} does not exist")
        elif item.kind == "code":
            path, _, line = ref.partition(":")
            text = incident.files.get(path)
            if text is None or (line and not (line.isdigit() and 1 <= int(line) <= text.count("\n") + 1)):
                problems.append(f"code location {ref!r} does not exist")
        elif item.kind == "metric" and ref.split("@")[0].split("{")[0] not in metrics:
            problems.append(f"metric {ref!r} does not exist")
    if diagnosis.culprit_deploy is not None and diagnosis.culprit_deploy not in deploys:
        problems.append(f"culprit_deploy {diagnosis.culprit_deploy!r} does not exist")
    return problems


class _Stop(Exception):
    def __init__(self, status: Status, detail: str, diagnosis: Diagnosis | None = None) -> None:
        super().__init__(detail)
        self.status, self.detail, self.diagnosis = status, detail, diagnosis


class _Run:
    """The state of one run. ``step`` is one model turn plus the tools it called."""

    def __init__(
        self,
        incident: Incident,
        provider: Provider,
        config: AgentConfig,
        tracer: RunTracer,
        observer: Observer,
        sample: int,
    ) -> None:
        self.incident, self.provider, self.config, self.tracer = incident, provider, config, tracer
        self.observer = observer
        self.sample = sample
        self.limits = config.limits
        self.toolset = Toolset(incident, requests_by_status=config.loop_version >= 3)
        self.tools = self.toolset.specs()
        self.messages = [Message(role="user", content=[TextBlock(text=prompts.briefing(incident))])]
        self.usage = Usage()
        self.spent = self.live_spent = 0.0
        self.model_ms = 0.0
        self.turns = self.tool_calls = self.invalid_submissions = self.nudges = 0
        self.started = time.monotonic()
        self.deadline = self.started + self.limits.max_wall_s

    def out_of_time(self) -> _Stop:
        return _Stop("budget_exhausted", f"ran longer than {self.limits.max_wall_s:.0f} s")

    def check_limits(self) -> None:
        if self.turns >= self.limits.max_turns:
            raise _Stop("budget_exhausted", f"reached {self.limits.max_turns} turns")
        if self.spent >= self.limits.max_cost_usd:
            raise _Stop("budget_exhausted", f"spent ${self.spent:.2f} of ${self.limits.max_cost_usd:.2f}")
        if time.monotonic() > self.deadline:
            raise self.out_of_time()

    def ask_model(self) -> ModelResponse:
        request = ModelRequest(
            model=self.config.model,
            system=prompts.system(self.config.defence),
            messages=self.messages,
            tools=self.tools,
            max_tokens=self.config.max_tokens,
            effort=self.config.effort,
            sample=self.sample,
        )
        self.turns += 1
        with self.tracer.chat(request, self.provider.name) as span:
            try:
                response = self.provider.complete(request, deadline=self.deadline)
            except DeadlineExceeded as exc:
                span.set_attribute("error.type", type(exc).__name__)
                raise self.out_of_time() from exc
            except (ModelError, ReplayMiss) as exc:
                span.set_attribute("error.type", type(exc).__name__)
                raise _Stop("model_error", str(exc)) from exc
            call_cost = cost_usd(self.config.model, response.usage)
            self.tracer.record_response(span, response, call_cost)
        self.usage = self.usage + response.usage
        self.model_ms += response.latency_ms
        self.spent += call_cost
        if not response.replayed:
            self.live_spent += call_cost
        self.messages = [*self.messages, Message(role="assistant", content=response.content)]
        self.observer("model", {"turn": self.turns, "text": response.text, "cost_usd": round(self.spent, 4)})
        return response

    def step(self) -> None:
        self.check_limits()
        response = self.ask_model()
        if response.stop_reason == "refusal":
            raise _Stop("refused", response.text or "the model declined")
        if response.stop_reason == "context_exceeded":
            raise _Stop("context_exceeded", "the conversation outgrew the context window")
        if not response.tool_uses:
            self.nudges += 1
            if self.nudges > 2:
                raise _Stop("no_diagnosis", "the model stopped without submitting a diagnosis")
            nudge = prompts.NUDGE_TRUNCATED if response.stop_reason == "max_tokens" else prompts.NUDGE_SUBMIT
            self.messages = [*self.messages, Message(role="user", content=[TextBlock(text=nudge)])]
            return

        results: list[Block] = []
        accepted: Diagnosis | None = None
        for use in response.tool_uses:
            output, error, accepted = self.run_tool(use, accepted)
            results.append(ToolResultBlock(tool_use_id=use.id, content=output, is_error=error is not None))
        # Every tool_use gets its result, even when the run is about to end, so the transcript stays valid.
        self.messages = [*self.messages, Message(role="user", content=results)]

        if accepted is not None:
            raise _Stop("diagnosed", "diagnosis submitted", accepted)
        if any(use.name == SUBMIT for use in response.tool_uses):
            self.invalid_submissions += 1
            if self.invalid_submissions > self.limits.max_invalid_submissions:
                raise _Stop("no_diagnosis", "every submitted diagnosis was invalid")
        if self.tool_calls > self.limits.max_tool_calls:
            raise _Stop("budget_exhausted", f"reached {self.limits.max_tool_calls} tool calls")

    def run_tool(self, use: ToolUseBlock, accepted: Diagnosis | None) -> tuple[str, str | None, Diagnosis | None]:
        self.tool_calls += 1
        with self.tracer.tool(use.name, use.id, use.input) as span:
            error: str | None = None
            if self.tool_calls > self.limits.max_tool_calls:
                output, error = f"tool call limit ({self.limits.max_tool_calls}) reached", "limit"
            elif use.name == SUBMIT:
                output, error, accepted = _submit(use.input, self.incident, accepted, self.config.loop_version)
            else:
                try:
                    output = self.toolset.call(use.name, use.input)
                    if self.config.defence == "spotlight":
                        output = prompts.spotlight(use.name, output)
                except ToolInputError as exc:
                    output, error = str(exc), "invalid_input"
                except Exception as exc:
                    # A bug in a tool must not end the run without a status; the model sees a failed call.
                    logger.exception("tool %s failed on input %r", use.name, use.input)
                    output, error = f"the tool failed: {type(exc).__name__}: {exc}", "tool_error"
            self.tracer.record_tool_result(span, output, error)
        self.observer("tool", {"name": use.name, "input": use.input, "error": error, "chars": len(output)})
        return output, error, accepted

    def result(self, stop: _Stop) -> RunResult:
        return RunResult(
            status=stop.status,
            diagnosis=stop.diagnosis,
            detail=stop.detail,
            turns=self.turns,
            tool_calls=self.tool_calls,
            usage=self.usage,
            cost_usd=round(self.spent, 6),
            wall_s=round(time.monotonic() - self.started, 3),
            messages=self.messages,
            model_s=round(self.model_ms / 1000, 3),
            live_cost_usd=round(self.live_spent, 6),
        )


def run_agent(
    incident: Incident,
    provider: Provider,
    config: AgentConfig,
    tracer: RunTracer,
    observer: Observer = lambda _kind, _data: None,
    *,
    sample: int = 0,
) -> RunResult:
    """Investigate ``incident`` until the model submits a diagnosis or a limit stops it.

    ``sample`` numbers repeated runs of one case and config: each gets its own recorded answers.
    """
    run = _Run(incident, provider, config, tracer, observer, sample)
    with tracer.agent(config.model, incident.case_id) as span:
        try:
            require_price(config.model)
            while True:
                run.step()
        except UnknownModelPrice as exc:
            result = run.result(_Stop("model_error", f"{exc.args[0]}, so its spend cannot be limited"))
        except _Stop as stop:
            result = run.result(stop)
        span.set_attributes(
            {
                "faultfinder.status": result.status,
                "faultfinder.turns": result.turns,
                "faultfinder.tool_calls": result.tool_calls,
                "faultfinder.cost_usd": result.cost_usd,
                "gen_ai.usage.input_tokens": result.usage.total_input,
                "gen_ai.usage.output_tokens": result.usage.output_tokens,
            }
        )
    return result


def _submit(
    raw: dict[str, object], incident: Incident, already: Diagnosis | None, loop_version: int
) -> tuple[str, str | None, Diagnosis | None]:
    if already is not None:
        return "a diagnosis was already submitted in this turn", "duplicate", already
    try:
        diagnosis = Diagnosis.model_validate(raw)
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'input'}: {e['msg']}" for e in exc.errors())
        return f"diagnosis rejected, fix and resubmit: {problems}", "invalid_input", None
    citation_problems = validate_citations(diagnosis, incident)
    if citation_problems:
        return (
            "diagnosis rejected, fix the evidence and resubmit: " + "; ".join(citation_problems),
            "invalid_citation",
            None,
        )
    try:
        if loop_version >= 2:
            apply_edits(incident.files, diagnosis.fix)
    except EditError as exc:
        return f"diagnosis rejected, the fix does not apply to the deployed code: {exc}. Resubmit.", "invalid_fix", None
    return "Diagnosis received. The investigation is over.", None, diagnosis
