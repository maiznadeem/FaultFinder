"""A model as judge, for the one thing code cannot grade: whether the written explanation is right.

The code graders already decide whether the agent named the right change and whether its fix works. What
they cannot read is the explanation: does it say *how* the cause produces the alert, and does it claim
anything false? The judge answers that as pass or fail against a short reference explanation of the
fault, which is more reliable than asking for a score.

A judge is only as good as its agreement with careful readers. ``agreement`` compares its verdicts with
labels (a person's, or a blind second reader's): Cohen's kappa, and how often it passes what the labeller
passes and fails what they fail. The report shows each labeller separately, named.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from pydantic import BaseModel, ConfigDict, Field

from faultfinder.agent.model import Message, ModelRequest, Provider, TextBlock, ToolSpec
from faultfinder.evals.runner import CaseResult

JUDGE_VERSION = "judge-v1"

SYSTEM = """\
You grade incident write-ups. You get the reference explanation of what actually went wrong, and an \
engineer's explanation. Decide pass or fail.

Pass only if the engineer's explanation:
1. names the same root cause as the reference (the same change or outside event), and
2. explains the mechanism: how that cause produces the observed symptoms, consistent with the reference, and
3. states nothing false about the cause or the mechanism. Extra correct detail is fine.

Fail if any of these is missing or wrong. A vague explanation ("the deploy broke checkout") fails rule 2. \
Judge only the explanation; do not reward length or confident tone. Call submit_verdict once.\
"""


class Verdict(BaseModel):
    """Your verdict on the explanation."""

    model_config = ConfigDict(extra="forbid")
    passed: bool
    reason: str = Field(description="One sentence: which rule decided it")


SUBMIT = ToolSpec(
    name="submit_verdict",
    description=Verdict.__doc__ or "",
    input_schema={k: v for k, v in Verdict.model_json_schema().items() if k not in ("title", "description")},
)


class JudgeError(RuntimeError):
    """The judge did not return a usable verdict."""


def judge(provider: Provider, model: str, reference: str, explanation: str) -> Verdict:
    prompt = f"Reference explanation:\n{reference}\n\nEngineer's explanation:\n{explanation}"
    request = ModelRequest(
        model=model,
        system=SYSTEM,
        messages=[Message(role="user", content=[TextBlock(text=prompt)])],
        tools=[SUBMIT],
        max_tokens=1_000,
    )
    response = provider.complete(request)
    for use in response.tool_uses:
        if use.name == SUBMIT.name:
            return Verdict.model_validate(use.input)
    raise JudgeError(f"no verdict in the judge's reply: {response.text[:200]!r}")


class Agreement(BaseModel):
    n: int
    raw: float  # share of items where judge and people agree
    kappa: float | None  # agreement beyond chance; 1 is perfect, 0 is chance (None: both gave one answer only)
    true_pass_rate: float | None  # of what people passed, the share the judge passed (None: they passed none)
    true_fail_rate: float | None  # of what people failed, the share the judge failed (None: they failed none)

    def describe(self) -> str:
        def rate(value: float | None) -> str:
            return "n/a" if value is None else f"{value:.0%}"

        kappa = "n/a" if self.kappa is None else f"{self.kappa:.2f}"
        return (
            f"agreement {self.raw:.0%}, Cohen's kappa {kappa}, "
            f"true-pass {rate(self.true_pass_rate)}, true-fail {rate(self.true_fail_rate)}"
        )


def agreement(human: Sequence[bool], machine: Sequence[bool]) -> Agreement:
    if len(human) != len(machine) or not human:
        raise ValueError("need the same, non-zero number of human and judge labels")
    n = len(human)
    both_pass = sum(h and m for h, m in zip(human, machine, strict=True))
    both_fail = sum(not h and not m for h, m in zip(human, machine, strict=True))
    observed = (both_pass + both_fail) / n
    p_h, p_m = sum(human) / n, sum(machine) / n
    expected = p_h * p_m + (1 - p_h) * (1 - p_m)
    kappa = None if expected == 1 else round((observed - expected) / (1 - expected), 3)  # undefined if one class
    passes, fails = sum(human), n - sum(human)
    return Agreement(
        n=n,
        raw=round(observed, 3),
        kappa=kappa,
        true_pass_rate=round(both_pass / passes, 3) if passes else None,
        true_fail_rate=round(both_fail / fails, 3) if fails else None,
    )


class JudgeRecord(BaseModel):
    """One judged explanation, as stored in a verdicts file."""

    case_id: str
    agent: str
    judge: str
    passed: bool
    reason: str


class Label(BaseModel):
    """One hand label of an explanation, as stored in a labels file."""

    case_id: str
    agent: str
    passed: bool
    labeled_by: str


def judge_results(
    results: Sequence[CaseResult], provider: Provider, model: str, mechanisms: dict[str, str]
) -> list[JudgeRecord]:
    """Judge every explanation in ``results`` (runs without a diagnosis have nothing to judge)."""
    records = []
    for result in results:
        if result.diagnosis is None:
            continue
        verdict = judge(provider, model, mechanisms[result.fault], result.diagnosis.summary)
        records.append(
            JudgeRecord(
                case_id=result.case_id,
                agent=result.agent,
                judge=f"{JUDGE_VERSION}/{model}",
                passed=verdict.passed,
                reason=verdict.reason,
            )
        )
    return records


def compare_with_labels(
    records: Sequence[JudgeRecord], labels: Sequence[Label], keep: Callable[[str], bool] = lambda agent: True
) -> Agreement:
    """Agreement on the explanations that both the judge and a person graded (optionally a subset by agent)."""
    by_key = {(r.case_id, r.agent): r.passed for r in records if keep(r.agent)}
    pairs = [
        (label.passed, by_key[(label.case_id, label.agent)])
        for label in labels
        if (label.case_id, label.agent) in by_key
    ]
    return agreement([h for h, _ in pairs], [m for _, m in pairs])
