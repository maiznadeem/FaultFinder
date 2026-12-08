"""Where runs fail: a named class for every unsolved run, and the funnel of graders a run passes through.

Each unsolved run gets exactly one class: the first stage of the funnel it failed, in the order the
graders apply (finished the run, named the right cause, grounded it, then the fix). So a run with a wrong
cause and a broken fix counts as a wrong cause; the fix is not the first thing that went wrong.

The classes use what a results row holds (status, grades, the diagnosis), plus two facts from the benchmark
that a row does not store: whether the true cause was outside our code (the fault catalogue) and which deploy
was the culprit (laid out from the case, without simulating it). For a case or fault the benchmark does not
know, the first falls back to the fix grader's own note and the second to the location grade.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum
from functools import cache

from faultfinder.evals import dataset
from faultfinder.evals.runner import CaseResult
from faultfinder.sandbox.faults import CATALOGUE, CauseKind
from faultfinder.sandbox.scenario import build


class FailureClass(StrEnum):
    MODEL_ERROR = "model or provider error"
    REFUSED = "refused"
    DECLINED = "declined: said the evidence supports no diagnosis"
    OUT_OF_BUDGET = "ran out of budget"
    NO_DIAGNOSIS = "stopped without a valid diagnosis"
    MISSED_CHANGE = "blamed an outside cause; a change of ours did it"
    BLAMED_INNOCENT_CHANGE = "blamed a change of ours; the cause was outside"
    WRONG_DEPLOY = "blamed the wrong deploy"
    WRONG_KIND = "right deploy, wrong kind of cause"
    UNGROUNDED = "right cause, evidence does not show it"
    NO_FIX = "right cause, no fix proposed"
    FIX_FOR_OUTSIDE_CAUSE = "right cause, proposed a code change for an outside cause"
    FIX_NOT_APPLIED = "fix did not apply"
    FIX_NOT_VERIFIED = "fix was not verified"
    FIX_FAILED = "fix did not resolve the incident"


def external(result: CaseResult) -> bool:
    """Whether the true cause lay outside our code."""
    fault = CATALOGUE.get(result.fault)
    if fault is not None:
        return fault.kind is CauseKind.EXTERNAL_DEPENDENCY
    return result.grades.fix_detail in (
        "correctly proposed no code change",
        "proposed a code change for an outside cause",
    )


def classify(result: CaseResult) -> FailureClass | None:
    """The first stage this run failed, or None if it was solved."""
    if result.solved:
        return None
    g, d = result.grades, result.diagnosis
    if not g.diagnosed:
        return {
            "model_error": FailureClass.MODEL_ERROR,
            "refused": FailureClass.REFUSED,
            "declined": FailureClass.DECLINED,  # agent v1.4, at a forced landing: kept apart from a wrong answer
            "budget_exhausted": FailureClass.OUT_OF_BUDGET,
            "context_exceeded": FailureClass.OUT_OF_BUDGET,
        }.get(result.status, FailureClass.NO_DIAGNOSIS)
    outside = external(result)
    if not g.root_cause:
        if d is None:
            return FailureClass.NO_DIAGNOSIS  # a row graded as diagnosed always carries its diagnosis
        if outside:
            return FailureClass.BLAMED_INNOCENT_CHANGE if d.culprit_deploy is not None else FailureClass.WRONG_KIND
        if d.cause_kind is CauseKind.EXTERNAL_DEPENDENCY or d.culprit_deploy is None:
            return FailureClass.MISSED_CHANGE
        return FailureClass.WRONG_KIND if _named_right_deploy(result) else FailureClass.WRONG_DEPLOY
    if not g.grounded:
        return FailureClass.UNGROUNDED
    if outside:
        return FailureClass.FIX_FOR_OUTSIDE_CAUSE
    if not g.fix_proposed:
        return FailureClass.NO_FIX
    if g.fix_detail.startswith("patch does not apply"):
        return FailureClass.FIX_NOT_APPLIED
    if g.fix_detail == "fix not verified":
        return FailureClass.FIX_NOT_VERIFIED
    return FailureClass.FIX_FAILED


@cache
def _culprit_deploys() -> dict[str, str | None]:
    """The true culprit deploy of every benchmark case. Laying out a case's history needs no simulation."""
    return {case_id: build(case).truth_partial[3] for case_id, case in dataset.by_id().items()}


def _named_right_deploy(result: CaseResult) -> bool:
    """The root cause is wrong; was it the deploy, or only the kind of cause?

    A results row does not store the true deploy, so it is looked up from the benchmark. For a case the
    benchmark no longer has, the location grade stands in: it passes only when the named file is one the
    fault changed.
    """
    named = result.diagnosis.culprit_deploy if result.diagnosis else None
    truth = _culprit_deploys()
    if result.case_id in truth:
        return named is not None and named == truth[result.case_id]
    return result.grades.location


def counts(results: Sequence[CaseResult]) -> Counter[FailureClass]:
    return Counter(c for r in results if (c := classify(r)) is not None)


def table(by_model: Mapping[str, Sequence[CaseResult]]) -> list[str]:
    """Markdown: unsolved runs per failure class (rows) and model (columns). Classes nobody hit are left out."""
    tallies = {model: counts(rs) for model, rs in by_model.items()}
    seen = [c for c in FailureClass if any(t[c] for t in tallies.values())]
    if not seen:
        return ["Every run was solved."]
    models = list(by_model)
    rows = [f"| Failure class | {' | '.join(models)} |", f"|---|{'---|' * len(models)}"]
    rows += [f"| {c} | {' | '.join(str(tallies[m][c]) for m in models)} |" for c in seen]
    rows.append(f"| **Unsolved runs** | {' | '.join(str(sum(tallies[m].values())) for m in models)} |")
    return rows


def _fix_stage(r: CaseResult) -> bool:
    """A fix was proposed for a change of ours, or rightly none for an outside cause."""
    return r.grades.fix_proposed != external(r)


FUNNEL: tuple[tuple[str, Callable[[CaseResult], bool]], ...] = (
    ("Submitted a diagnosis", lambda r: r.grades.diagnosed),
    ("Right root cause", lambda r: r.grades.root_cause),
    ("Grounded in evidence", lambda r: r.grades.grounded),
    ("Fix proposed (or rightly none)", _fix_stage),
    ("Fix passed (= solved)", lambda r: r.grades.fix_ok),
)
"""Each stage counts the runs that passed it and every stage before it. The last stage is "solved" by definition."""


def funnel(by_model: Mapping[str, Sequence[CaseResult]]) -> list[str]:
    """Markdown: how many runs survive each grader in turn, per model, and how many the later graders separate."""
    models = list(by_model)
    rows = [f"| Stage (cumulative) | {' | '.join(models)} |", f"|---|{'---|' * len(models)}"]
    alive = {m: list(rs) for m, rs in by_model.items()}
    for name, passes in FUNNEL:
        alive = {m: [r for r in rs if passes(r)] for m, rs in alive.items()}
        rows.append(f"| {name} | {' | '.join(f'{len(alive[m])}/{len(by_model[m])}' for m in models)} |")
    separated = {m: sum(r.grades.root_cause and not r.solved for r in rs) for m, rs in by_model.items()}
    right = {m: sum(r.grades.root_cause for r in rs) for m, rs in by_model.items()}
    rows += [
        "",
        "Right root cause but not solved (what grounding and the fix check add): "
        + "; ".join(f"{m} {separated[m]} of {right[m]}" for m in models)
        + ".",
    ]
    return rows
