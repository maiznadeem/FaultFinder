"""The agent loop: ask the model, run the tools it calls, repeat until it submits a diagnosis.

The loop owns every limit (turns, tool calls, spend, wall time) and every failure path (an unpriced
model, bad tool input, unknown tools, a tool that crashes, invalid citations, truncated replies,
refusals, provider errors), so the run ends with a definite status rather than an exception. What it does not
catch is a fault outside the run: a damaged recording store (``CorruptPack``) or a failing disk is raised.

Loop version 4 adds features, each a small component with its own switch so an ablation can turn it off:
``budget`` and ``landing`` (``agent.budget``), ``audit`` (``agent.audit``), ``compaction``
(``agent.compaction``), ``multi_cause`` (the v2 diagnosis schema) and ``method_prompt`` (``prompts.METHOD``).
The loop calls them at fixed points: what to send (``offered_tools``, the compacted view), what to add after
each turn (``notes``), the tools they own (``run_tool``), and what to accept (``submit``). With every switch
off, or in versions 1 to 3, none of them is built and requests are byte for byte what they always were.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from pydantic import ValidationError

from faultfinder.agent import budget, prompts
from faultfinder.agent.audit import AUDIT, CORRECTION_SPENT, Auditor, AuditStats
from faultfinder.agent.audit import NUDGE as AUDIT_NUDGE
from faultfinder.agent.audit import spec as audit_spec
from faultfinder.agent.compaction import KEEP, Compactor, keep_spec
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
    ToolSpec,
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
    "declined",  # said the evidence supports no diagnosis (only offered at a forced landing)
    "no_diagnosis",  # stopped talking without submitting
    "budget_exhausted",  # hit the turn, tool-call, spend or time limit
    "refused",  # the model declined
    "context_exceeded",  # the conversation outgrew the context window
    "model_error",  # the provider failed after retries, a replay had no recording, or the model has no price
]

logger = logging.getLogger(__name__)


LOOP_VERSION = 4
"""The published agent, which the command line runs without ``--loop-version``.

1: citations checked before a diagnosis is accepted. 2: the proposed fix must also apply to the deployed code.
3: count_logs grouped by status counts requests, not lines (a failed request writes two lines).
4: the features below, each switchable.
5: version 4's features, plus a paragraph in the system prompt on what the shop's code can run
(``prompts.SHOP_CODE``), and a proposed fix verified where that is true: shop code may use a thread pool
(``WorldSpec.thread_pools``)."""
NEWEST_LOOP_VERSION = 5

Feature = Literal["audit", "budget", "compaction", "landing", "method_prompt", "multi_cause"]
FEATURES: dict[Feature, str] = {
    "audit": "trace every fact in the summary to a tool result before the diagnosis is accepted",
    "budget": "tell the model the tool calls and turns it has left",
    "compaction": "shorten older tool results once the conversation is large",
    "landing": "near the end of the budget, withdraw the tools and ask for a diagnosis or a reasoned decline",
    "method_prompt": "the v1.4 system prompt, which teaches method, names no trap, and (at the prompt and spotlight "
    "defences) says what text written by others can and cannot do",
    "multi_cause": "the v2 diagnosis schema: contributing deploys and the trigger",
}
FEATURE_SEPARATOR, FEATURE_OFF = "-", "no_"

Observer = Callable[[str, dict[str, object]], None]
"""Called with ("model", {...}) after each model reply and ("tool", {...}) after each tool call."""


@dataclass(frozen=True)
class Limits:
    max_turns: int = 30
    max_tool_calls: int = 60
    max_cost_usd: float = 1.00
    max_wall_s: float = 900.0
    max_invalid_submissions: int = 2

    @property
    def tag(self) -> str:
        """The limits that differ from the defaults, e.g. ``calls=90,usd=3``; empty when none do.

        It goes into ``AgentConfig.version``, so two results files run under different limits never pass for
        the same agent, and the defaults leave every version string as it was before limits were tagged.
        """
        default = Limits()
        changed = [
            (tag, getattr(self, name))
            for name, tag in LIMIT_TAGS.items()
            if getattr(self, name) != getattr(default, name)
        ]
        return ",".join(f"{tag}={_number(value)}" for tag, value in changed)

    @classmethod
    def from_tag(cls, tag: str) -> Limits:
        """The inverse of ``tag``. Raises ``ValueError`` on a name or value it does not know."""
        default, names = cls(), {t: name for name, t in LIMIT_TAGS.items()}
        values: dict[str, Any] = {}
        for part in filter(None, tag.split(",")):
            key, _, text = part.partition("=")
            if key not in names:
                raise ValueError(f"unknown limit {key!r}")
            number = float(text)
            whole = isinstance(getattr(default, names[key]), int)
            if whole and not number.is_integer():
                raise ValueError(f"limit {key!r} must be a whole number, not {text!r}")
            values[names[key]] = int(number) if whole else number
        return replace(default, **values)


LIMIT_TAGS = {
    "max_tool_calls": "calls",
    "max_turns": "turns",
    "max_cost_usd": "usd",
    "max_wall_s": "s",
    "max_invalid_submissions": "invalid",
}
LIMITS_SEPARATOR = "@"


def _number(value: float) -> str:
    """Plain digits, never an exponent: a "+" would be read as the defence separator."""
    return str(int(value)) if float(value).is_integer() else repr(float(value))


@dataclass(frozen=True)
class AgentConfig:
    model: str = "claude-sonnet-5-5"
    effort: Literal["low", "medium", "high"] | None = None
    max_tokens: int = 8_000
    limits: Limits = field(default_factory=Limits)
    defence: prompts.Defence = "prompt"
    loop_version: int = 3
    """Without a version, a config is v1.3: what every committed recording and older caller assumes. The command
    line asks for a version explicitly. Older versions stay runnable, so recorded runs replay exactly."""
    features: tuple[Feature, ...] | None = None
    """The switched-on features, sorted. None means every feature the loop version has: all of them from 4."""

    def __post_init__(self) -> None:
        chosen = (FEATURES if self.loop_version >= 4 else ()) if self.features is None else self.features
        if unknown := set(chosen) - FEATURES.keys():
            raise ValueError(f"unknown features: {', '.join(sorted(unknown))}")
        if chosen and self.loop_version < 4:
            raise ValueError(f"loop version {self.loop_version} has no features; they start at 4")
        object.__setattr__(self, "features", tuple(sorted(set(chosen))))

    def without(self, names: Iterable[str]) -> AgentConfig:
        off = set(names)
        if unknown := off - FEATURES.keys():
            raise ValueError(f"unknown features: {', '.join(sorted(unknown))}; known: {', '.join(FEATURES)}")
        return replace(self, features=tuple(f for f in self.features or () if f not in off))

    def has(self, feature: Feature) -> bool:
        return feature in (self.features or ())

    @property
    def thread_pools(self) -> bool:
        """Whether this agent's fixes are verified in a world where shop code may use a thread pool: from version 5,
        whose prompt says it may (``WorldSpec.thread_pools``)."""
        return self.loop_version >= 5

    @property
    def switched_off(self) -> tuple[Feature, ...]:
        """The features of this loop version that are off, in ``FEATURES`` order; none before version 4."""
        return tuple(f for f in FEATURES if not self.has(f)) if self.loop_version >= 4 else ()

    @property
    def version(self) -> str:
        """What identifies this agent in an evaluation: model, effort, prompt and loop versions, features switched
        off, limits that differ from the defaults, and defence. For example
        ``claude-haiku-5-5/default/v1.4-no_audit@calls=90,usd=3+spotlight``."""
        suffix = "" if self.defence == "prompt" else f"+{self.defence}"
        loop = "" if self.loop_version == 1 else f".{self.loop_version}"
        off = "".join(f"{FEATURE_SEPARATOR}{FEATURE_OFF}{f}" for f in self.switched_off)
        limits = f"{LIMITS_SEPARATOR}{tag}" if (tag := self.limits.tag) else ""
        return f"{self.model}/{self.effort or 'default'}/{prompts.PROMPT_VERSION}{loop}{off}{limits}{suffix}"

    @classmethod
    def from_version(cls, version: str) -> AgentConfig | None:
        """The inverse of ``version``, for results stored before the config was stored itself.

        Limits not in the string come back as the defaults, as does ``max_tokens``, which never is.
        None if the string is not a version of this prompt (a perturbed copy, an older prompt).
        """
        model, _, rest = version.partition("/")
        effort, _, rest = rest.partition("/")
        versions, _, defence = rest.partition("+")
        versions, _, limit_tag = versions.partition(LIMITS_SEPARATOR)
        try:
            limits = Limits.from_tag(limit_tag)
        except ValueError:
            return None
        prompt, _, loop = versions.partition(".")
        loop, *switched_off = loop.split(FEATURE_SEPARATOR)
        off = [name.removeprefix(FEATURE_OFF) for name in switched_off]
        if (
            not model
            or ":" in model  # a perturbed copy's prefix, "perturbed:<kind>:"
            or prompt != prompts.PROMPT_VERSION
            or effort not in ("default", "low", "medium", "high")
            or defence not in ("", "none", "spotlight")
            or not (loop == "" or loop.isdigit())
            or any(not name.startswith(FEATURE_OFF) for name in switched_off)
            or not set(off) <= FEATURES.keys()
            or (off and int(loop or 1) < 4)
        ):
            return None
        config = cls(
            model=model,
            effort=None if effort == "default" else effort,  # type: ignore[arg-type]  # checked above
            defence=defence or "prompt",  # type: ignore[arg-type]
            loop_version=int(loop or 1),
            limits=limits,
        )
        return config.without(off) if off else config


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
    forced_landing: bool = False  # the tools were withdrawn at the budget reserve (feature ``landing``)
    audit: AuditStats | None = None  # what the fact audit did (feature ``audit``); None if nothing was submitted
    compacted_results: int = 0  # tool results shortened to a stub by the end (feature ``compaction``)


def validate_citations(diagnosis: Diagnosis, incident: Incident) -> list[str]:
    """Every cited log line, deploy, file and metric must exist. Returns the problems found."""
    log_ids = {line.id for line in incident.logs}
    deploys = {commit.id for commit in incident.commits}
    metrics = {series.name for series in incident.series}
    problems = []
    # isdecimal, not isdigit: isdigit is also true for "²", which int() rejects. On every ref int() accepts the
    # two agree, so recorded runs validate as they did.
    for item in diagnosis.evidence:
        ref = item.ref.strip()
        if item.kind == "log" and not (ref.isdecimal() and int(ref) in log_ids):
            problems.append(f"log line {ref!r} does not exist")
        elif item.kind == "deploy" and ref not in deploys:
            problems.append(f"deploy {ref!r} does not exist")
        elif item.kind == "code":
            path, _, line = ref.partition(":")
            text = incident.files.get(path)
            if text is None or (line and not (line.isdecimal() and 1 <= int(line) <= text.count("\n") + 1)):
                problems.append(f"code location {ref!r} does not exist")
        elif item.kind == "metric" and ref.split("@")[0].split("{")[0] not in metrics:
            problems.append(f"metric {ref!r} does not exist")
    if diagnosis.culprit_deploy is not None and diagnosis.culprit_deploy not in deploys:
        problems.append(f"culprit_deploy {diagnosis.culprit_deploy!r} does not exist")
    contributing = getattr(diagnosis, "contributing_deploys", ())  # v2 only
    problems += [f"contributing deploy {d!r} does not exist" for d in contributing if d not in deploys]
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
        self.toolset = Toolset(
            incident,
            requests_by_status=config.loop_version >= 3,
            diagnosis_schema="v2" if config.has("multi_cause") else "v1",
        )
        self.tools = self.toolset.specs()
        method = config.has("method_prompt")
        self.system = prompts.system(config.defence, method=method, revised=method, shop_code=config.loop_version >= 5)
        briefing = prompts.briefing(incident)
        if config.has("budget"):
            briefing += budget.opening(self.limits.max_tool_calls, self.limits.max_turns)
        self.messages = [Message(role="user", content=[TextBlock(text=briefing)])]
        ask_for_fix = config.defence == "spotlight"
        self.auditor = Auditor(incident, briefing, ask_for_fix=ask_for_fix) if config.has("audit") else None
        self.compactor = Compactor() if config.has("compaction") else None
        self.landed = self.correction_told = False
        self.declined: str | None = None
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

    # The feature hooks. Each is the identity when its features are off. ------------------------

    def offered_tools(self) -> list[ToolSpec]:
        """The tools the model may call this turn: all of them, except after a forced landing."""
        if self.config.loop_version < 4:
            return self.tools
        withdrawn = self.landed or (self.auditor is not None and self.auditor.correction_spent)
        tools = [t for t in self.tools if not withdrawn or t.name == SUBMIT]
        if self.landed:
            tools.append(budget.decline_spec())
        if self.auditor is not None and self.auditor.pending is not None:
            tools.append(audit_spec())
        if self.compactor is not None and not withdrawn:
            tools.append(keep_spec())
        return tools

    def notes(self) -> list[Block]:
        """Text added after a turn's tool results: the landing order once, then what is left."""
        calls_left = self.limits.max_tool_calls - self.tool_calls
        turns_left = self.limits.max_turns - self.turns
        usd_left, usd_per_turn = self.limits.max_cost_usd - self.spent, self.spent / max(self.turns, 1)
        out: list[Block] = []
        if (
            self.config.has("landing")
            and not self.landed
            and budget.must_land(calls_left, turns_left, usd_left, usd_per_turn)
        ):
            self.landed = True
            out.append(TextBlock(text=budget.LANDING))
        if self.auditor is not None and self.auditor.correction_spent and not self.correction_told:
            self.correction_told = True
            out.append(TextBlock(text=CORRECTION_SPENT))
        if self.config.has("budget"):
            out.append(TextBlock(text=budget.left(calls_left, turns_left)))
        return out

    def counts_against_budget(self, name: str) -> bool:
        """Marking evidence and tracing facts read nothing new, so they cost no tool call."""
        return not (name == AUDIT and self.auditor) and not (name == KEEP and self.compactor)

    # The loop ------------------------------------------------------------------------------------

    def ask_model(self) -> ModelResponse:
        request = ModelRequest(
            model=self.config.model,
            system=self.system,
            messages=self.compactor.view(self.messages) if self.compactor else self.messages,
            tools=self.offered_tools(),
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
            if self.auditor is not None and self.auditor.pending is not None and response.stop_reason != "max_tokens":
                nudge = AUDIT_NUDGE
            self.messages = [*self.messages, Message(role="user", content=[TextBlock(text=nudge), *self.notes()])]
            return

        results: list[Block] = []
        accepted: Diagnosis | None = None
        submission_failed = False
        for use in response.tool_uses:
            output, error, accepted = self.run_tool(use, accepted)
            results.append(ToolResultBlock(tool_use_id=use.id, content=output, is_error=error is not None))
            submission_failed |= use.name == SUBMIT and error is not None
        # Every tool_use gets its result, even when the run is about to end, so the transcript stays valid.
        self.messages = [*self.messages, Message(role="user", content=[*results, *self.notes()])]

        if accepted is not None:
            raise _Stop("diagnosed", "diagnosis submitted", accepted)
        if self.declined is not None:
            raise _Stop("declined", self.declined)
        if submission_failed:
            self.invalid_submissions += 1
            if self.invalid_submissions > self.limits.max_invalid_submissions:
                raise _Stop("no_diagnosis", "every submitted diagnosis was invalid")
        if self.tool_calls > self.limits.max_tool_calls:
            raise _Stop("budget_exhausted", f"reached {self.limits.max_tool_calls} tool calls")

    def run_tool(self, use: ToolUseBlock, accepted: Diagnosis | None) -> tuple[str, str | None, Diagnosis | None]:
        counted = self.counts_against_budget(use.name)
        self.tool_calls += counted
        with self.tracer.tool(use.name, use.id, use.input) as span:
            error: str | None = None
            if counted and self.tool_calls > self.limits.max_tool_calls:
                output, error = f"tool call limit ({self.limits.max_tool_calls}) reached", "limit"
            elif use.name == SUBMIT:
                output, error, accepted = self.submit(use.input, accepted)
            elif use.name == AUDIT and self.auditor is not None:
                output, error, audited = self.auditor.audit(use.input)
                accepted = accepted or audited
            elif use.name == KEEP and self.compactor is not None:
                output, error = self.keep(use.input)
            elif use.name == budget.DECLINE and self.landed:
                output, error = self.decline(use.input)
            elif self.landed:
                output, error = f"{use.name} was withdrawn; submit a diagnosis or decline", "withdrawn"
            elif self.auditor is not None and (refusal := self.auditor.investigate()) is not None:
                output, error = refusal, "withdrawn"
            else:
                try:
                    traced = self.toolset.call_traced(use.name, use.input)
                    output = traced.text
                    if self.auditor is not None:
                        self.auditor.saw(use.id, traced)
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

    def submit(self, raw: dict[str, object], accepted: Diagnosis | None) -> tuple[str, str | None, Diagnosis | None]:
        output, error, diagnosis = _submit(raw, self.incident, accepted, self.config.loop_version, self.toolset)
        if diagnosis is None or diagnosis is accepted or self.auditor is None:
            return output, error, diagnosis
        return self.auditor.hold(diagnosis, self.turns, self.usage), None, None

    def keep(self, raw: dict[str, object]) -> tuple[str, str | None]:
        assert self.compactor is not None
        ids = raw.get("ids")
        if not (isinstance(ids, list) and ids and all(isinstance(i, str) for i in ids)):
            return "invalid input for keep_results: give ids, a list of tool call ids", "invalid_input"
        try:
            return self.compactor.keep(ids, self.messages), None
        except ValueError as exc:
            return str(exc), "invalid_input"

    def decline(self, raw: dict[str, object]) -> tuple[str, str | None]:
        try:
            self.declined = budget.Decline.model_validate(raw).reason
        except ValidationError:
            return "invalid input for decline_diagnosis: give a reason", "invalid_input"
        return "Declined. The investigation is over.", None

    def result(self, stop: _Stop) -> RunResult:
        if stop.diagnosis is None and self.auditor is not None and self.auditor.standing is not None:
            # A diagnosis that passed every other check is not thrown away because its fact check ran out of time.
            stop = _Stop("diagnosed", f"{stop.detail}; accepted before its fact check finished", self.auditor.standing)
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
            forced_landing=self.landed,
            audit=self.auditor.stats(self.turns, self.usage) if self.auditor else None,
            compacted_results=len(self.compactor.stubbed) if self.compactor else 0,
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
    raw: dict[str, object], incident: Incident, already: Diagnosis | None, loop_version: int, toolset: Toolset
) -> tuple[str, str | None, Diagnosis | None]:
    if already is not None:
        return "a diagnosis was already submitted in this turn", "duplicate", already
    try:
        diagnosis = toolset.diagnosis_model.model_validate(raw)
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
