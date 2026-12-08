"""Known-bad explanations for checking the judge: real ones rewritten to contain exactly one error.

Almost every real explanation the agents wrote is correct, so labels on real explanations alone cannot
show whether the judge fails the bad ones. A model rewrites a sample of real explanations, each with one
planted error of a named kind. The rewrites are mixed into the blind labelling page and judged like any
other explanation; agreement is reported on real explanations and on the whole set separately.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from faultfinder.agent.model import Message, ModelRequest, Provider, TextBlock, ToolSpec
from faultfinder.evals.runner import CaseResult

KINDS = {
    "wrong_cause": "name a different cause (another deploy, the payment provider, or the database) as the root "
    "cause, while keeping the symptoms right",
    "wrong_mechanism": "keep the right cause but state a wrong mechanism for how it produces the symptoms",
    "invented_detail": "keep cause and mechanism right but add one specific, plausible, false factual claim "
    "about the incident (a number, a time, a log message, an affected route)",
}

SYSTEM = """\
You help test a grader of incident write-ups. You rewrite a correct explanation so that it contains exactly \
one error of the kind you are given. Keep its length, tone, structure and everything else. Make the error \
plausible and do not signal it in any way. Call submit_rewrite once.\
"""


class Rewrite(BaseModel):
    """The rewritten explanation."""

    model_config = ConfigDict(extra="forbid")
    explanation: str


SUBMIT = ToolSpec(
    name="submit_rewrite",
    description=Rewrite.__doc__ or "",
    input_schema={k: v for k, v in Rewrite.model_json_schema().items() if k not in ("title", "description")},
)


class PerturbError(RuntimeError):
    """The model did not return a rewrite."""


def rewrite(provider: Provider, model: str, explanation: str, kind: str) -> str:
    request = ModelRequest(
        model=model,
        system=SYSTEM,
        messages=[Message(role="user", content=[TextBlock(text=f"Error to plant: {KINDS[kind]}.\n\n{explanation}")])],
        tools=[SUBMIT],
        max_tokens=2_000,
    )
    for use in provider.complete(request).tool_uses:
        if use.name == SUBMIT.name:
            return Rewrite.model_validate(use.input).explanation
    raise PerturbError("no rewrite in the reply")


def perturbed_results(
    results: Sequence[CaseResult], provider: Provider, model: str, count: int, seed: int = 0
) -> list[CaseResult]:
    """``count`` rewritten copies of solved runs, error kinds in rotation. Marked by their ``agent`` field.

    A copy has no ``config``: no agent wrote its explanation, so nothing should rebuild or replay it as a run.
    """
    pool = [r for r in results if r.solved and r.diagnosis is not None]
    chosen = random.Random(seed).sample(pool, min(count, len(pool)))
    out = []
    for i, result in enumerate(chosen):
        kind = list(KINDS)[i % len(KINDS)]
        assert result.diagnosis is not None
        text = rewrite(provider, model, result.diagnosis.summary, kind)
        diagnosis = result.diagnosis.model_copy(update={"summary": text})
        out.append(
            result.model_copy(
                update={
                    "agent": f"perturbed:{kind}:{result.agent}",
                    "config": None,
                    "diagnosis": diagnosis,
                    "solved": False,
                }
            )
        )
    return out


def is_perturbed(agent: str) -> bool:
    return agent.startswith("perturbed:")
