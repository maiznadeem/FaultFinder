"""The fact audit: before a diagnosis is accepted, every concrete fact in its summary is traced to a tool result.

Agents tend to get the cause right and a detail wrong: a time off by a minute, a rate nobody measured. The
audit makes the model point each fact at the line it came from, and code checks what code can check:

- the fact is in the summary: written there, or a paraphrase whose every value is a value of the summary;
- the quote is copied from one line of a result the model really received (or from the alert briefing);
- every number and time in the fact appears in the quote, to the precision it is written with ("about" allows
  5%), or, for a figure the model calculated, the formula uses only numbers from the quotes and gives it;
- a deploy id in the fact exists.

A fact with no value in it (a route, a name, "only adds a log field") is checked for provenance only: it is in
the summary and its quote is real. Requiring such prose to appear in a quote would push the model to drop it.
When a diagnosis is held, the loop lists the values that need a source, so the model knows what to trace.

What it cannot check is meaning: a quote can hold the right number for the wrong reason. Requiring the value
to sit in one quoted line of a named result is what stops a fact being waved through by pointing at some
unrelated output. Coverage is checked too: every time, date, percentage, decimal, number with a unit and whole
number from 10 up in the summary must belong to some audited fact, so the audit cannot pass by leaving the
risky facts out. Small whole numbers ("3 items", "2 queries") are checked when listed but not required.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterator, Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from faultfinder.agent.model import ToolSpec, Usage
from faultfinder.agent.tools import Diagnosis
from faultfinder.sandbox.scenario import Incident

AUDIT = "audit_facts"
BRIEFING = "briefing"
UNIT_CONSTANTS = frozenset({60.0, 100.0, 1000.0, 3600.0})  # conversions a formula may use without quoting them
APPROXIMATE = re.compile(r"\b(about|around|roughly|approximately|nearly|almost|near)\s+$|~\s*$", re.IGNORECASE)
APPROXIMATE_TOLERANCE = 0.05
MAX_QUOTE_CHARS = 300

_DATE = re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)")
_TIME = re.compile(r"(?<![\d:])(\d{1,2}):(\d{2})(?::(\d{2})(?:\.\d+)?)?(?![\d:])")
_PATH = re.compile(r"[\w./-]+\.(?:py|toml|sql|json|ya?ml|cfg|ini|txt|md)(?::[\d/,-]+)?")
_HEX_ID = re.compile(r"(?<![\w-])[0-9a-f]{7}(?![\w-])")
_NUMBER = re.compile(r"(?<![\w.:/#])(\d+(?:\.(\d+))?)(\s?(?:%|ms|s)(?![\w]))?(?![\w%]|\.\d)")
_QUOTE_NUMBER = re.compile(r"(?<![A-Za-z_\d.])\d+(?:\.\d+)?")


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Quote(_Input):
    source: str = Field(description=f'Id of the tool call whose result holds the line, or "{BRIEFING}" for the alert')
    text: str = Field(max_length=MAX_QUOTE_CHARS, description="Words copied exactly from one line of that result")


class Fact(_Input):
    claim: str = Field(description='The fact exactly as your summary writes it, e.g. "93 per minute" or "at 09:11"')
    quotes: list[Quote] = Field(min_length=1, max_length=4)
    formula: str | None = Field(
        default=None,
        description="Only for a figure you calculated: the arithmetic over numbers in the quotes, "
        "e.g. 93 / (1182 + 93) * 100. For a range, one formula per end, separated by ;",
    )


class AuditFacts(_Input):
    """Tie every concrete fact in your diagnosis summary to the tool result it came from."""

    facts: list[Fact] = Field(max_length=40)


def spec() -> ToolSpec:
    schema = AuditFacts.model_json_schema()
    schema.pop("title", None)
    schema.pop("description", None)
    return ToolSpec(name=AUDIT, description=AuditFacts.__doc__ or "", input_schema=schema)


# Finding facts in text ------------------------------------------------------------------------


Token = tuple[Literal["date", "time", "number", "deploy"], str, int]  # kind, text as written, start offset


def tokens(text: str, deploy_ids: frozenset[str]) -> list[Token]:
    """The concrete values in a piece of prose: dates, times, deploy-like ids and numbers, in order.

    Paths (``shop/api.py:48``) and known ids are masked first, so their digits are not read as numbers.
    """

    def mask(match: re.Match[str]) -> str:
        return " " * len(match.group(0))

    def looks_like_deploy(word: str) -> bool:
        return word in deploy_ids or bool(re.search(r"\d", word) and re.search(r"[a-f]", word))

    found: list[Token] = [("date", m.group(0), m.start()) for m in _DATE.finditer(text)]
    masked = _PATH.sub(mask, _DATE.sub(mask, text))
    found += [("time", m.group(0), m.start()) for m in _TIME.finditer(masked)]
    masked = _TIME.sub(mask, masked)
    found += [("deploy", m.group(0), m.start()) for m in _HEX_ID.finditer(masked) if looks_like_deploy(m.group(0))]
    masked = _HEX_ID.sub(lambda m: mask(m) if looks_like_deploy(m.group(0)) else m.group(0), masked)
    found += [("number", m.group(0).strip(), m.start()) for m in _NUMBER.finditer(masked)]
    return sorted(found, key=lambda t: t[2])


def required(token: Token) -> bool:
    """Whether a summary value must be audited. Small whole numbers are often reasoning, not measurements."""
    kind, written, _ = token
    if kind != "number":
        return True
    value, decimals, unit = _parse_number(written)
    return bool(decimals or unit) or value >= 10


def _parse_number(written: str) -> tuple[float, int, str]:
    match = re.fullmatch(r"(\d+)(?:\.(\d+))?\s?(%|ms|s)?", written)
    if not match:
        raise ValueError(written)
    whole, frac, unit = match.groups()
    return float(f"{whole}.{frac}" if frac else whole), len(frac or ""), unit or ""


def _normalise(text: str) -> str:
    """Compare text as a reader sees it: JSON escapes undone, runs of whitespace collapsed."""
    return " ".join(text.replace('\\"', '"').replace("\\n", " ").split())


def _lines(text: str) -> Iterator[str]:
    """A log line keeps its escaped traceback on one line, as the model saw it."""
    for line in text.splitlines():
        yield _normalise(line)


# Checking -------------------------------------------------------------------------------------


def _quote_problem(quote: Quote, sources: Mapping[str, str]) -> str | None:
    source = sources.get(quote.source.strip())
    if source is None:
        return f"{quote.source!r} is not a tool result you received"
    wanted = _normalise(quote.text)
    if not wanted:
        return f"the quote from {quote.source} is empty"
    if not any(wanted in line for line in _lines(source)):
        return f"{quote.text!r} is not in one line of result {quote.source}"
    return None


def _quoted_numbers(quotes: list[Quote]) -> list[float]:
    return [float(n) for q in quotes for n in _QUOTE_NUMBER.findall(_normalise(q.text))]


def _quoted_times(quotes: list[Quote]) -> list[tuple[int, int, int | None]]:
    return [
        (int(h), int(m), int(s) if s else None)
        for q in quotes
        for h, m, s in re.findall(r"(?<!\d)(\d{1,2}):(\d{2})(?::(\d{2}))?", q.text)
    ]


def _tolerance(written: str, claim: str, start: int) -> float:
    value, decimals, _ = _parse_number(written)
    half_unit: float = 0.5 / float(10**decimals)
    if APPROXIMATE.search(claim[:start]):
        return max(half_unit, APPROXIMATE_TOLERANCE * abs(value))
    return half_unit


def _time_matches(written: str, quotes: list[Quote]) -> bool:
    match = _TIME.fullmatch(written)
    if not match:
        return False
    h, m, s = int(match.group(1)), int(match.group(2)), match.group(3)
    return any(h == qh and m == qm and (s is None or int(s) == qs) for qh, qm, qs in _quoted_times(quotes))


_OPERATORS: dict[type[ast.AST], Callable[[float, float], float]] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
}


def _evaluate(node: ast.AST, literals: list[float]) -> float:
    """Arithmetic only: numbers, + - * / and brackets. Anything else is refused."""
    if isinstance(node, ast.Expression):
        return _evaluate(node.body, literals)
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float) and not isinstance(node.value, bool):
        literals.append(float(node.value))
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate(node.left, literals), _evaluate(node.right, literals))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_evaluate(node.operand, literals)
    raise ValueError("only numbers, + - * / and brackets are allowed")


def _formula_problem(fact: Fact, values: list[Token]) -> str | None:
    """One formula per number the fact states, separated by ";", so a range can be derived end by end."""
    numbers = [t for t in values if t[0] == "number"]
    formulas = [f.split("=")[0] for f in (fact.formula or "").split(";")]  # "85 / 1198 = 7.1" is still a formula
    if len(numbers) != len(formulas):
        return f"{fact.claim!r} states {len(numbers)} numbers but gives {len(formulas)} formulas"
    # Digit runs too, so the milliseconds of "09:07:59.762" can be used as 762.
    quoted = set(_quoted_numbers(fact.quotes)) | {float(d) for q in fact.quotes for d in re.findall(r"\d+", q.text)}
    for (_, written, start), formula in zip(numbers, formulas, strict=True):
        literals: list[float] = []
        try:
            result = _evaluate(ast.parse(formula.strip(), mode="eval"), literals)
        except (SyntaxError, ValueError, ZeroDivisionError) as exc:
            return f"the formula {formula.strip()!r} cannot be evaluated: {exc}"
        for literal in literals:
            if literal not in quoted and literal not in UNIT_CONSTANTS and not _small_count(literal):
                return f"{literal:g} in the formula is not in the quotes"
        if abs(result - _parse_number(written)[0]) > _tolerance(written, fact.claim, start) + 1e-9:
            return f"the formula gives {result:.4g}, not {written}"
    return None


def _small_count(value: float) -> bool:
    """A factor such as "doubled" (2) comes from reasoning, not data; the same small numbers need no source."""
    return value.is_integer() and 0 <= value < 10


def check_fact(fact: Fact, summary: str, sources: Mapping[str, str], deploy_ids: frozenset[str]) -> str | None:
    """The first thing wrong with one audited fact, or None if code finds nothing wrong with it.

    A claim belongs to the summary if it is written there, or if every value in it is a value of the summary: a
    paraphrase still binds, because coverage makes each summary value answer to some quote.
    """
    values = tokens(fact.claim, deploy_ids)
    summary_values = {_key(t) for t in tokens(summary, deploy_ids)}
    verbatim = _normalise(fact.claim) in _normalise(summary)
    if not verbatim and not (values and all(_key(t) in summary_values for t in values)):
        return f"{fact.claim!r} is not in the summary"
    for quote in fact.quotes:
        if problem := _quote_problem(quote, sources):
            return problem
    if fact.formula:
        return _formula_problem(fact, values)
    quoted = _quoted_numbers(fact.quotes)
    for kind, written, start in values:
        if kind == "deploy":
            if written not in deploy_ids:
                return f"deploy {written} does not exist"
        elif kind == "time":
            if not _time_matches(written, fact.quotes):
                return f"the time {written} is not in the quotes"
        elif kind == "date":
            if not any(written in q.text for q in fact.quotes):
                return f"the date {written} is not in the quotes"
        else:
            claimed, tolerance = _parse_number(written)[0], _tolerance(written, fact.claim, start)
            if not any(abs(n - claimed) <= tolerance + 1e-9 for n in quoted):
                near = any(abs(n - claimed) <= APPROXIMATE_TOLERANCE * abs(claimed) for n in quoted)
                return f"{written} is not in the quotes" + (" (a rounded figure needs 'about')" if near else "")
    return None  # a fact with no value (a route, a name) is checked only for its provenance


def check(
    summary: str, facts: list[Fact], sources: Mapping[str, str], deploy_ids: frozenset[str]
) -> tuple[list[str], int]:
    """Every problem with an audit, and how many of the listed facts passed. Deterministic and model-free."""
    problems = []
    passed = 0
    for fact in facts:
        if problem := check_fact(fact, summary, sources, deploy_ids):
            problems.append(f"{fact.claim!r}: {problem}")
        else:
            passed += 1
    covered = {_key(t) for f in facts for t in tokens(f.claim, deploy_ids)}
    for token in tokens(summary, deploy_ids):
        kind, written, _ = token
        if kind == "deploy":
            if written not in deploy_ids:
                problems.append(f"{written!r}: deploy {written} does not exist")
        elif required(token) and _key(token) not in covered:
            problems.append(f"{written!r} in the summary is not in any audited fact")
    return problems, passed


def _key(token: Token) -> tuple[str, str]:
    """Two mentions of one value cover each other: "1500 ms" and "1500" are the same number."""
    kind, written, _ = token
    return (kind, f"{_parse_number(written)[0]:g}") if kind == "number" else (kind, written)


def needing_sources(summary: str, deploy_ids: frozenset[str]) -> list[str]:
    """The values in a summary the audit requires a source for, each once, in order."""
    seen: dict[tuple[str, str], str] = {}
    for token in tokens(summary, deploy_ids):
        if token[0] != "deploy" and required(token):
            seen.setdefault(_key(token), token[1])
    return list(seen.values())


# The audit as the loop runs it ----------------------------------------------------------------


def hold_message(values: list[str]) -> str:
    listed = f" These values in it need a source: {', '.join(values)}." if values else ""
    return (
        f"Diagnosis held for a fact check before it is accepted.{listed} Call {AUDIT}. For each concrete fact in your "
        "summary (every value above, and any id, config value, route or name you want checked), copy the phrase "
        "that states it word for word from the summary, for example '95 timeouts at 09:09', and quote one line of "
        "the tool result it came from, with that result's id. For a figure you calculated, also give the formula "
        "over numbers in the quotes. A rounded figure needs 'about' before it in the summary. You may re-read "
        "results with the tools first."
    )


ACCEPTED = "Diagnosis received. The investigation is over."
NUDGE = f"You did not call a tool. Call {AUDIT} to finish the fact check of your diagnosis."


CORRECTION_TOOL_CALLS = 5
"""Investigation tool calls allowed between a send-back and the final check: about one turn of re-reading. A pilot
run without a cap spent 10 turns and 284,000 tokens re-investigating while it corrected; the correction is meant
to fix a quote or drop a fact, not to reopen the case."""

CORRECTION_SPENT = (
    f"The {CORRECTION_TOOL_CALLS} tool calls for checking the facts are spent, so the investigation tools are "
    "withdrawn. Remove from the summary every fact you could not trace, call submit_diagnosis with the shorter "
    f"summary, then call {AUDIT}."
)


def _sent_back(problems: list[str]) -> str:
    listed = "\n".join(f"- {p}" for p in problems)
    return (
        f"These facts could not be traced to your tool results:\n{listed}\n"
        f"You may use up to {CORRECTION_TOOL_CALLS} tool calls to check them. Then call {AUDIT} again with "
        f"corrected quotes, or call submit_diagnosis again with each of these facts corrected or removed and then "
        f"{AUDIT}. A fact you cannot trace within those calls must be removed. That second check is the last: after "
        "it the diagnosis is accepted as it stands."
    )


Outcome = Literal["passed", "corrected", "failed", "unfinished"]


class AuditStats(BaseModel):
    """What the audit did in one run, so a report can show its effect and its cost."""

    outcome: Outcome  # passed first time, passed after one correction, still failing, or the run ended first
    facts_claimed: int  # facts listed in the first audit
    facts_failed: int  # problems the first audit found (failed facts and uncovered values)
    facts_final: int  # facts listed in the last audit; fewer than claimed means some were dropped
    facts_failed_final: int  # problems left after the last audit
    correction_tool_calls: int = 0  # investigation calls between the send-back and the end; at most the cap
    turns: int  # turns from the first hold to the end of the run
    input_tokens: int  # input tokens over those turns, cache reads and writes included
    output_tokens: int


class Auditor:
    """Holds a valid submission until its facts are traced; one send-back, then a final check."""

    def __init__(self, incident: Incident, briefing: str) -> None:
        self.incident = incident
        self.deploy_ids = frozenset(c.id for c in incident.commits)
        self.sources: dict[str, str] = {BRIEFING: briefing}
        self.pending: Diagnosis | None = None
        self.audits: list[tuple[int, int]] = []  # (facts listed, problems found) per audit
        self.outcome: Outcome | None = None
        self.started: tuple[int, Usage] | None = None
        self.correction_calls: int | None = None  # counted from the send-back on; None before it

    def saw(self, tool_use_id: str, output: str) -> None:
        self.sources[tool_use_id] = output

    @property
    def correction_spent(self) -> bool:
        """The correction has used its tool calls while the diagnosis is still held: only resubmitting is left."""
        return (
            self.pending is not None
            and self.correction_calls is not None
            and self.correction_calls >= CORRECTION_TOOL_CALLS
        )

    def investigate(self) -> str | None:
        """Called before each investigation tool call. Returns the refusal once the correction's calls are spent."""
        if self.correction_spent:
            return CORRECTION_SPENT
        if self.pending is not None and self.correction_calls is not None:
            self.correction_calls += 1
        return None

    def hold(self, diagnosis: Diagnosis, turns: int, usage: Usage) -> str:
        self.pending = diagnosis
        self.started = self.started or (turns, usage)
        return hold_message(needing_sources(diagnosis.summary, self.deploy_ids))

    def audit(self, raw: dict[str, object]) -> tuple[str, str | None, Diagnosis | None]:
        """Check an audit. Returns the reply, an error kind or None, and the diagnosis once it is accepted."""
        if self.pending is None:
            return "There is no diagnosis to check; call submit_diagnosis first.", "invalid_input", None
        try:
            facts = AuditFacts.model_validate(raw).facts
        except ValidationError as exc:
            invalid = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'input'}: {e['msg']}" for e in exc.errors())
            return f"invalid input for {AUDIT}: {invalid}", "invalid_input", None
        problems, _ = check(self.pending.summary, facts, self.sources, self.deploy_ids)
        self.audits.append((len(facts), len(problems)))
        if problems and len(self.audits) == 1:
            self.correction_calls = 0
            return _sent_back(problems), "facts_untraced", None
        self.outcome = "failed" if problems else "passed" if len(self.audits) == 1 else "corrected"
        accepted, self.pending = self.pending, None
        note = f" {len(problems)} facts remain untraced." if problems else ""
        return ACCEPTED + note, None, accepted

    def stats(self, turns: int, usage: Usage) -> AuditStats | None:
        if self.started is None:
            return None
        first = self.audits[0] if self.audits else (0, 0)
        last = self.audits[-1] if self.audits else (0, 0)
        start_turns, start_usage = self.started
        return AuditStats(
            outcome=self.outcome or "unfinished",
            facts_claimed=first[0],
            facts_failed=first[1],
            facts_final=last[0],
            facts_failed_final=last[1],
            correction_tool_calls=self.correction_calls or 0,
            turns=turns - start_turns,
            input_tokens=usage.total_input - start_usage.total_input,
            output_tokens=usage.output_tokens - start_usage.output_tokens,
        )
