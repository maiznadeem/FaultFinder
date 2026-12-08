"""Context compaction: older tool results are replaced by a short stub once the conversation grows past a size.

Without it every turn resends every result, and one Haiku case read 290,000 input tokens. The stub names the
tool, its exact input and the result's size, so the model can fetch it again. The most recent results stay in
full, and so do results the model marked with ``keep_results``. The full text is never lost to the loop: the
fact audit checks quotes against the original results, and the saved transcript keeps them.

Compaction happens in steps: once the results still in full pass ``max_chars``, every result that is neither
recent nor kept is stubbed at once. The prefix then stays the same until the next step, which is what the
API's prompt cache needs. Every decision depends only on the conversation, so the same run makes the same
stubs and still records and replays.
"""

from __future__ import annotations

import json

from pydantic import BaseModel, ConfigDict, Field

from faultfinder.agent.model import Message, ToolResultBlock, ToolSpec, ToolUseBlock

KEEP = "keep_results"
MAX_CHARS = 40_000  # of tool results still in full, about 10,000 tokens
KEEP_RECENT = 6
MAX_KEPT = 12
STUB_FROM_CHARS = 2_000  # shorter results (deploy lists, metric names) are the map; the pilot re-fetched them


class KeepResults(BaseModel):
    """Mark tool results as evidence, so they stay in full when older results are shortened to save context.
    Costs no tool call."""

    model_config = ConfigDict(extra="forbid")
    ids: list[str] = Field(min_length=1, max_length=MAX_KEPT, description="Ids of the tool calls whose results to keep")


def keep_spec() -> ToolSpec:
    schema = KeepResults.model_json_schema()
    schema.pop("title", None)
    schema.pop("description", None)
    return ToolSpec(name=KEEP, description=KeepResults.__doc__ or "", input_schema=schema)


def stub(use: ToolUseBlock, content: str) -> str:
    lines = content.count("\n") + 1
    return (
        f"[{use.name} {json.dumps(use.input, sort_keys=True)} returned {lines} lines ({len(content)} chars), "
        "shortened to save context. Call it again with the same input to see it.]"
    )


class Compactor:
    def __init__(self, max_chars: int = MAX_CHARS, keep_recent: int = KEEP_RECENT) -> None:
        self.max_chars, self.keep_recent = max_chars, keep_recent
        self.kept: set[str] = set()
        self.stubbed: set[str] = set()

    def keep(self, ids: list[str], messages: list[Message]) -> str:
        """Mark results as evidence. Raises ``ValueError`` with a message for the model."""
        known = {b.tool_use_id for m in messages for b in m.content if isinstance(b, ToolResultBlock)}
        if unknown := [i for i in ids if i not in known]:
            raise ValueError(f"no tool result with id {', '.join(unknown)}")
        if len(self.kept | set(ids)) > MAX_KEPT:
            raise ValueError(f"at most {MAX_KEPT} results can be kept; {len(self.kept)} already are")
        self.kept |= set(ids)
        back = sorted(set(ids) & self.stubbed)
        return "Kept." + (f" {', '.join(back)} were already shortened; call those tools again." if back else "")

    def view(self, messages: list[Message]) -> list[Message]:
        """The conversation as the model is sent it, after stubbing whatever this turn's step requires."""
        results = [b for m in messages for b in m.content if isinstance(b, ToolResultBlock)]
        if sum(len(b.content) for b in results if b.tool_use_id not in self.stubbed) > self.max_chars:
            recent = {b.tool_use_id for b in results[-self.keep_recent :]}
            self.stubbed |= {
                b.tool_use_id
                for b in results
                if b.tool_use_id not in recent | self.kept and not b.is_error and len(b.content) >= STUB_FROM_CHARS
            }
        if not self.stubbed:
            return messages
        calls = {b.id: b for m in messages for b in m.content if isinstance(b, ToolUseBlock)}
        return [
            Message(
                role=m.role,
                content=[
                    b.model_copy(update={"content": stub(calls[b.tool_use_id], b.content)})
                    if isinstance(b, ToolResultBlock) and b.tool_use_id in self.stubbed
                    else b
                    for b in m.content
                ],
            )
            for m in messages
        ]
