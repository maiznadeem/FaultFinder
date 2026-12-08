"""Budget awareness and the forced landing.

Every unsolved v1.3 run on the core and hard tiers spent its whole tool-call budget and ended with nothing
submitted, even when it had found the cause. Two separate switches address that:

- ``budget``: the model is told what it has left, in tool calls and turns, at the start and after every turn.
  Money and time are left out. Spend follows from the calls and turns; wall time differs from run to run, so
  putting it in a request would stop recorded runs from replaying.
- ``landing``: when what is left (tool calls, turns or spend) falls to a small reserve, every tool except the
  submission is withdrawn and the model is told to submit its best-supported diagnosis and say what it could not
  confirm, or to decline. A forced wrong answer is worse than none in production, so declining is a first-class
  outcome, counted apart from both.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from faultfinder.agent.model import ToolSpec

DECLINE = "decline_diagnosis"
RESERVE_TOOL_CALLS = 6  # one full turn of calls through the Claude Code provider, plus the submission
RESERVE_TURNS = 3  # the submission, its fact check, and one correction


class Decline(BaseModel):
    """Decline to name a root cause because the evidence does not support one. This ends the investigation."""

    model_config = ConfigDict(extra="forbid")
    reason: str = Field(description="What you found, and why it is not enough to name a cause")


def decline_spec() -> ToolSpec:
    schema = Decline.model_json_schema()
    schema.pop("title", None)
    schema.pop("description", None)
    return ToolSpec(name=DECLINE, description=Decline.__doc__ or "", input_schema=schema)


def opening(max_tool_calls: int, max_turns: int) -> str:
    return f"\n\nYou have {max_tool_calls} tool calls and {max_turns} turns for this investigation."


def left(tool_calls_left: int, turns_left: int) -> str:
    return f"Budget left: {max(tool_calls_left, 0)} tool calls, {max(turns_left, 0)} turns."


def must_land(tool_calls_left: int, turns_left: int, usd_left: float, usd_per_turn: float) -> bool:
    """Spend counts too: the reserve is three turns at this run's average cost. It is computed from recorded
    usage, so a replay lands at the same turn; it never appears in the text the model sees."""
    return (
        tool_calls_left <= RESERVE_TOOL_CALLS or turns_left <= RESERVE_TURNS or usd_left <= RESERVE_TURNS * usd_per_turn
    )


LANDING = (
    "You are nearly out of budget, so the investigation tools are withdrawn. Submit the diagnosis your evidence "
    "best supports now, and say in the summary what you could not confirm. If the evidence supports no "
    f"diagnosis, call {DECLINE} with the reason instead."
)
