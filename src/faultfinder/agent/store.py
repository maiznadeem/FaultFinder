"""Record model responses to disk and replay them, keyed by a hash of the full request.

Modes:
- ``live``: call the provider, store nothing.
- ``record``: call the provider and store every response.
- ``replay``: answer only from the store; a request that was never recorded is an error. This is how
  the demo and CI run without a key, and how they prove the agent still asks exactly what it asked.
- ``cache``: answer from the store when possible, otherwise call and store. Re-running an evaluation
  of an unchanged agent costs nothing.

The key covers the model, the system prompt, the tools, the whole conversation and the sample index of
a repeated run, so any change to the agent, its prompts or its tools' outputs produces new keys rather
than stale answers, and each repeat of a run gets answers of its own.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from faultfinder import atomic
from faultfinder.agent.model import ModelRequest, ModelResponse, Provider

Mode = Literal["live", "record", "replay", "cache"]


class ReplayMiss(LookupError):
    """Replay mode met a request that is not in the store."""


class ResponseStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def path(self, request: ModelRequest) -> Path:
        digest = request.digest()
        return self.root / digest[:2] / f"{digest}.json"

    def get(self, request: ModelRequest) -> ModelResponse | None:
        path = self.path(request)
        if not path.exists():
            return None
        return ModelResponse.model_validate_json(path.read_text(encoding="utf-8")).model_copy(update={"replayed": True})

    def put(self, request: ModelRequest, response: ModelResponse) -> None:
        text = json.dumps(response.model_dump(mode="json"), indent=1, sort_keys=True) + "\n"
        atomic.write_text(self.path(request), text)


class StoredProvider:
    """Wraps a provider (or nothing, in replay mode) with a response store."""

    def __init__(self, mode: Mode, store: ResponseStore | None, inner: Provider | None) -> None:
        if mode != "live" and store is None:
            raise ValueError(f"mode {mode!r} needs a response store")
        if mode != "replay" and inner is None:
            raise ValueError(f"mode {mode!r} needs a provider to call")
        self.mode = mode
        self.store = store
        self.inner = inner
        self.name = f"{inner.name if inner else 'recording'}"

    def complete(self, request: ModelRequest, *, deadline: float | None = None) -> ModelResponse:
        if self.mode in ("replay", "cache") and self.store is not None:
            stored = self.store.get(request)
            if stored is not None:
                return stored
            if self.mode == "replay":
                raise ReplayMiss(
                    f"no recorded response for this request (turn {len(request.messages)}, model {request.model}); "
                    "the agent, its prompts or the scenario changed since the recording"
                )
        assert self.inner is not None
        response = self.inner.complete(request, deadline=deadline)
        if self.mode in ("record", "cache") and self.store is not None:
            self.store.put(request, response)
        return response
