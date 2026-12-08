"""Properties a bug could break, checked over generated inputs rather than a few hand-picked ones.

Covered: applying edits, the clock parser, citation validation, the simulator's scheduler, the response-store key
and atomic writes. Four of these properties found real bugs (overlapping edits, minutes and seconds past 59,
non-ASCII digits in citations, a rename over an open file on Windows); each keeps its failing example pinned.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, assume, example, given, settings
from hypothesis import strategies as st

from faultfinder import atomic
from faultfinder.agent.loop import validate_citations
from faultfinder.agent.model import Message, ModelRequest, TextBlock, ToolResultBlock, ToolSpec, ToolUseBlock
from faultfinder.agent.tools import Diagnosis, Evidence, ToolInputError, clock, parse_clock
from faultfinder.sandbox.changes import Edit, EditError, apply_edits
from faultfinder.sandbox.fault_kit import CauseKind
from faultfinder.sandbox.metrics import STEP_MS, Alert, Series
from faultfinder.sandbox.scenario import Commit, Incident
from faultfinder.sandbox.sim import Scheduler
from faultfinder.sandbox.telemetry import LogLine

# A two-letter alphabet makes repeated and overlapping snippets common, which is where edit bugs live.
SNIPPET = st.text(alphabet="ab\n", min_size=1, max_size=6)
TEXT = st.text(alphabet="ab\n", max_size=30)
PATH = "shop/api.py"


def overlapping_count(text: str, sub: str) -> int:
    return sum(text.startswith(sub, i) for i in range(len(text)))


# Applying edits ----------------------------------------------------------------------------------


@given(before=TEXT, old=SNIPPET, after=TEXT, new=SNIPPET)
def test_an_edit_and_its_inverse_restore_the_file(before: str, old: str, after: str, new: str) -> None:
    text = before + old + after
    assume(overlapping_count(text, old) == 1)
    edited = apply_edits({PATH: text}, [Edit(path=PATH, old=old, new=new)])[PATH]
    assert edited == before + new + after
    assume(overlapping_count(edited, new) == 1)
    assert apply_edits({PATH: edited}, [Edit(path=PATH, old=new, new=old)])[PATH] == text


@given(before=TEXT, good=SNIPPET, after=TEXT, bad=SNIPPET)
def test_a_list_with_one_unmatched_edit_is_rejected_whole_and_the_input_is_untouched(
    before: str, good: str, after: str, bad: str
) -> None:
    text = before + good + after
    assume(overlapping_count(text, good) == 1 and (before + "X" + after).count(bad) != 1)
    files = {PATH: text, "shop/db.py": "untouched"}
    with pytest.raises(EditError):
        apply_edits(files, [Edit(path=PATH, old=good, new="X"), Edit(path=PATH, old=bad, new="Y")])
    assert files == {PATH: text, "shop/db.py": "untouched"}


@given(before=TEXT, old=SNIPPET, after=TEXT, new=st.text(alphabet="ab\n", max_size=6))
def test_a_fix_is_not_applied_again_to_code_it_already_fixed(before: str, old: str, after: str, new: str) -> None:
    """Once ``old`` is gone from the file, the same edit is rejected rather than applied somewhere else."""
    text = before + old + after
    assume(overlapping_count(text, old) == 1)
    once = apply_edits({PATH: text}, [Edit(path=PATH, old=old, new=new)])
    assume(old not in once[PATH])
    with pytest.raises(EditError):
        apply_edits(once, [Edit(path=PATH, old=old, new=new)])


@given(path=st.text(alphabet="shop/.\\a", max_size=14))
def test_only_paths_inside_shop_are_accepted(path: str) -> None:
    try:
        tree = apply_edits({}, [Edit(path=path, old="", new="x")])
    except EditError:
        return
    assert path.startswith("shop/")
    assert ".." not in path
    assert list(tree) == [path]


@given(text=TEXT, old=SNIPPET)
@example(text="aaa", old="aa")
def test_an_edit_is_accepted_only_when_its_text_occurs_at_exactly_one_place(text: str, old: str) -> None:
    try:
        apply_edits({PATH: text}, [Edit(path=PATH, old=old, new="Z")])
    except EditError:
        assert overlapping_count(text, old) != 1
    else:
        assert overlapping_count(text, old) == 1


# The clock parser --------------------------------------------------------------------------------

WINDOW_MS = 45 * 60_000


def _incident(
    *,
    now_ms: float = WINDOW_MS,
    log_ids: tuple[int, ...] = (),
    deploys: tuple[str, ...] = ("abc1234",),
    files: dict[str, str] | None = None,
    metrics: tuple[str, ...] = (),
) -> Incident:
    commits = [Commit(id=d, at_ms=0.0, author="dev", message="m", before={}, after={}) for d in deploys]
    commits[-1] = Commit(id=deploys[-1], at_ms=0.0, author="dev", message="m", before={}, after=files or {})
    return Incident(
        case_id="property",
        alert=Alert(name="a", fired_ms=0.0, summary="s"),
        now_ms=now_ms,
        logs=[LogLine(i, 0.0, "INFO", "api", "e", None, {}, None) for i in log_ids],
        series=[Series(name=m, labels=(), unit="", help="", points=()) for m in metrics],
        commits=commits,
    )


CLOCK_INCIDENT = _incident()


@given(ms=st.integers(0, WINDOW_MS))
def test_a_printed_time_parses_back_to_its_second(ms: int) -> None:
    assert parse_clock(clock(ms), CLOCK_INCIDENT) == ms // 1000 * 1000
    assert parse_clock(clock(ms)[:5], CLOCK_INCIDENT) == ms // 60_000 * 60_000


@given(a=st.integers(0, WINDOW_MS // 1000), b=st.integers(0, WINDOW_MS // 1000))
def test_parsing_keeps_the_order_of_times(a: int, b: int) -> None:
    pa, pb = parse_clock(clock(a * 1000), CLOCK_INCIDENT), parse_clock(clock(b * 1000), CLOCK_INCIDENT)
    assert (pa < pb) == (a < b)


@given(value=st.from_regex(r"\A\s?\d{1,2}:\d{2}(:\d{2})?\s?\Z"))
def test_an_accepted_time_lies_in_the_window(value: str) -> None:
    try:
        ms = parse_clock(value, CLOCK_INCIDENT)
    except ToolInputError:
        return
    assert 0 <= ms <= WINDOW_MS + STEP_MS


@given(value=st.from_regex(r"\A09:[0-5]\d:\d{2}\Z"))
@example(value="09:05:75")
def test_a_time_with_seconds_past_59_is_rejected(value: str) -> None:
    seconds = int(value[-2:])
    try:
        parse_clock(value, CLOCK_INCIDENT)
    except ToolInputError:
        return
    assert seconds < 60


# Citation validation -----------------------------------------------------------------------------

CITED = _incident(
    log_ids=(3, 17, 18234),
    deploys=("a1b2c3d", "e4f5a6b"),
    files={"shop/api.py": "line 1\nline 2\nline 3\n", "shop/db.py": "x"},
    metrics=("db_pool_waiting_max", "http_errors"),
)


def _real_ref(kind: str, draw: st.DrawFn) -> str:
    if kind == "log":
        return str(draw(st.sampled_from([3, 17, 18234])))
    if kind == "deploy":
        return draw(st.sampled_from(["a1b2c3d", "e4f5a6b"]))
    if kind == "code":
        path = draw(st.sampled_from(["shop/api.py", "shop/db.py"]))
        lines = CITED.files[path].count("\n") + 1
        return draw(st.sampled_from([path, f"{path}:{draw(st.integers(1, lines))}"]))
    suffix = draw(st.sampled_from(["", "@09:14", '{status="500"}@09:20']))
    return draw(st.sampled_from(["db_pool_waiting_max", "http_errors"])) + suffix


@st.composite
def citations(draw: st.DrawFn) -> tuple[list[Evidence], int]:
    """Evidence items, some pointing at things that exist and some not, and how many do not."""
    items, wrong = [], 0
    for _ in range(draw(st.integers(1, 10))):
        kind = draw(st.sampled_from(["log", "deploy", "code", "metric"]))
        ref = _real_ref(kind, draw)
        if draw(st.booleans()):
            ref = {
                "log": str(draw(st.integers(0, 30_000).filter(lambda i: i not in (3, 17, 18234)))),
                "deploy": "f" + ref[1:],
                "code": ref.split(":")[0] + f":{draw(st.sampled_from([0, 5, 99]))}",
                "metric": "no_such_metric" + ref[len(ref.split("@")[0].split("{")[0]) :],
            }[kind]
            wrong += 1
        items.append(Evidence(kind=kind, ref=draw(st.sampled_from([ref, f" {ref} "])), why="w"))  # type: ignore[arg-type]
    return items, wrong


def _diagnosis(evidence: list[Evidence], culprit: str | None = None) -> Diagnosis:
    return Diagnosis(
        summary="s",
        cause_kind=next(iter(CauseKind)),
        culprit_deploy=culprit,
        culprit_location=None,
        evidence=evidence,
        fix_rationale="r",
        confidence=0.5,
    )


@given(cited=citations(), culprit=st.sampled_from([None, "a1b2c3d", "0000000"]))
def test_every_citation_of_something_missing_is_reported_once_and_nothing_else_is(
    cited: tuple[list[Evidence], int], culprit: str | None
) -> None:
    evidence, wrong = cited
    problems = validate_citations(_diagnosis(evidence, culprit), CITED)
    assert len(problems) == wrong + (culprit == "0000000")


@given(ref=st.text(max_size=8), kind=st.sampled_from(["log", "code"]))
@example(ref="²", kind="log")  # superscript two
def test_validation_reports_any_citation_text_instead_of_raising(ref: str, kind: str) -> None:
    ref = ref if kind == "log" else f"shop/api.py:{ref}"
    validate_citations(_diagnosis([Evidence(kind=kind, ref=ref, why="w")]), CITED)  # type: ignore[arg-type]


# The scheduler -----------------------------------------------------------------------------------

PROGRAMS = st.lists(
    st.tuples(st.integers(0, 50), st.lists(st.integers(0, 30), max_size=5)),  # start time, then each sleep
    min_size=1,
    max_size=8,
)


def _trace(program: list[tuple[int, list[int]]], until: float = 10_000) -> list[tuple[int, int, float, float]]:
    """(task, step, time it asked to resume, time it resumed) for every wake-up, in the order they happened."""
    sched = Scheduler()
    trace: list[tuple[int, int, float, float]] = []

    def task(n: int, start: int, naps: list[int]) -> None:
        trace.append((n, 0, float(start), sched.now))
        for step, nap in enumerate(naps, 1):
            due = sched.now + nap
            sched.sleep(nap)
            trace.append((n, step, due, sched.now))

    for n, (start, naps) in enumerate(program):
        sched.spawn(start, task, n, start, naps)
    sched.run(until)
    return trace


@given(program=PROGRAMS)
def test_the_same_program_runs_in_the_same_order(program: list[tuple[int, list[int]]]) -> None:
    assert _trace(program) == _trace(program)


@given(program=PROGRAMS)
def test_virtual_time_never_goes_backwards_and_no_task_wakes_early_or_late(
    program: list[tuple[int, list[int]]],
) -> None:
    trace = _trace(program)
    resumed = [at for *_, at in trace]
    assert resumed == sorted(resumed)
    assert all(due == at for _, _, due, at in trace)
    assert len(trace) == sum(1 + len(naps) for _, naps in program)  # every task ran to its end


@given(program=PROGRAMS, until=st.integers(0, 120))
def test_nothing_runs_past_the_horizon_and_the_rest_runs_later(
    program: list[tuple[int, list[int]]], until: int
) -> None:
    sched = Scheduler()
    seen: list[float] = []

    def task(naps: list[int]) -> None:
        seen.append(sched.now)
        for nap in naps:
            sched.sleep(nap)
            seen.append(sched.now)

    for start, naps in program:
        sched.spawn(start, task, naps)
    sched.run(until)
    assert all(at <= until for at in seen)
    assert sched.now == until
    sched.run(10_000)
    assert len(seen) == sum(1 + len(naps) for _, naps in program)


@given(delays=st.lists(st.integers(0, 100), min_size=1, max_size=6))
def test_a_parked_task_resumes_only_when_woken_and_at_the_wake_time(delays: list[int]) -> None:
    sched = Scheduler()
    handles: dict[int, Any] = {}
    resumed: dict[object, float] = {}

    def parked(n: int) -> None:
        handles[n] = sched.current()
        value = sched.park()
        resumed[value] = sched.now

    def waker() -> None:
        for n, delay in enumerate(delays):
            sched.wake(handles[n], n, delay=delay)

    for n in range(len(delays)):
        sched.spawn(0, parked, n)
    sched.spawn(0, parked, -1)  # parked and never woken
    sched.spawn(10, waker)
    sched.run(1_000)
    assert resumed == {n: 10.0 + delay for n, delay in enumerate(delays)}


# The response-store key --------------------------------------------------------------------------

KEYS = st.text(alphabet="abcdefgh", min_size=1, max_size=4)
INPUTS = st.dictionaries(KEYS, st.integers() | st.text(max_size=5) | st.booleans(), max_size=6)


@st.composite
def requests(draw: st.DrawFn) -> ModelRequest:
    call_input = draw(INPUTS)
    return ModelRequest(
        model=draw(st.sampled_from(["claude-haiku-5-5", "claude-sonnet-5-5"])),
        system=draw(st.text(max_size=20)),
        messages=[
            Message(role="user", content=[TextBlock(text=draw(st.text(max_size=20)))]),
            Message(role="assistant", content=[ToolUseBlock(id="toolu_1", name="search_logs", input=call_input)]),
            Message(role="user", content=[ToolResultBlock(tool_use_id="toolu_1", content=draw(st.text(max_size=20)))]),
        ],
        tools=[ToolSpec(name="search_logs", description=draw(st.text(max_size=10)), input_schema=draw(INPUTS))],
        max_tokens=draw(st.integers(1, 8192)),
        effort=draw(st.sampled_from([None, "low", "high"])),
    )


def _reordered(value: Any) -> Any:
    """The same JSON value with every object's keys in reverse order."""
    if isinstance(value, dict):
        return {k: _reordered(value[k]) for k in reversed(list(value))}
    if isinstance(value, list):
        return [_reordered(v) for v in value]
    return value


@given(request=requests())
def test_the_key_ignores_key_order(request: ModelRequest) -> None:
    reordered = ModelRequest.model_validate(_reordered(request.model_dump(mode="json")))
    assert reordered.digest() == request.digest()


MUTATIONS: dict[str, Callable[[dict[str, Any]], None]] = {
    "model": lambda r: r.update(model=r["model"] + "-x"),
    "system": lambda r: r.update(system=r["system"] + "."),
    "max_tokens": lambda r: r.update(max_tokens=r["max_tokens"] + 1),
    "effort": lambda r: r.update(effort="medium" if r["effort"] != "medium" else "low"),
    "briefing": lambda r: r["messages"][0]["content"][0].update(text=r["messages"][0]["content"][0]["text"] + "."),
    "tool call input": lambda r: r["messages"][1]["content"][0]["input"].update(zz=1),
    "tool output": lambda r: r["messages"][2]["content"][0].update(
        content=r["messages"][2]["content"][0]["content"] + "."
    ),
    "tool error flag": lambda r: r["messages"][2]["content"][0].update(is_error=True),
    "tool name": lambda r: r["tools"][0].update(name="count_logs"),
    "tool description": lambda r: r["tools"][0].update(description=r["tools"][0]["description"] + "."),
    "tool schema": lambda r: r["tools"][0]["input_schema"].update(zz=1),
}


@given(request=requests(), field=st.sampled_from(sorted(MUTATIONS)))
def test_the_key_changes_when_any_part_of_the_request_changes(request: ModelRequest, field: str) -> None:
    payload = request.model_dump(mode="json")
    MUTATIONS[field](payload)
    assert ModelRequest.model_validate(payload).digest() != request.digest()


@given(request=requests(), samples=st.sets(st.integers(1, 50), min_size=1, max_size=5))
def test_sample_zero_keeps_the_original_key_and_each_other_sample_gets_its_own(
    request: ModelRequest, samples: set[int]
) -> None:
    import hashlib  # noqa: PLC0415

    unsampled = hashlib.sha256(json.dumps(request.model_dump(mode="json"), sort_keys=True).encode()).hexdigest()
    assert request.model_copy(update={"sample": 0}).digest() == unsampled
    keys = {request.model_copy(update={"sample": s}).digest() for s in samples}
    assert len(keys) == len(samples) and unsampled not in keys


_DIGEST_CHILD = """
import json, sys
from faultfinder.agent.model import ModelRequest
for line in sys.stdin:
    print(ModelRequest.model_validate_json(line).digest())
"""


@settings(max_examples=1, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(batch=st.lists(requests(), min_size=30, max_size=30))
def test_the_key_is_the_same_in_another_process_with_another_hash_seed(batch: list[ModelRequest]) -> None:
    lines = "".join(r.model_dump_json() + "\n" for r in batch)
    for seed in ("0", "12345"):
        child = subprocess.run(
            [sys.executable, "-c", _DIGEST_CHILD],
            input=lines,
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "PYTHONHASHSEED": seed},
        )
        assert child.stdout.split() == [r.digest() for r in batch]


# Atomic writes -----------------------------------------------------------------------------------


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], max_examples=30, deadline=None)
@given(old=st.text(max_size=200), new=st.text(max_size=200), stage=st.sampled_from(["write", "fsync", "replace"]))
def test_an_interrupted_write_leaves_the_old_file_and_no_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, old: str, new: str, stage: str
) -> None:
    folder = tmp_path / stage / str(abs(hash((old, new))))
    path = folder / "results.jsonl"
    atomic.write_text(path, old)

    real_fdopen = os.fdopen

    class TornFile:
        """Writes half the text, then is interrupted, as Ctrl-C or a full disk would do mid-write."""

        def __init__(self, fd: int, *args: Any, **kwargs: Any) -> None:
            self.file = real_fdopen(fd, *args, **kwargs)

        def __enter__(self) -> TornFile:
            return self

        def __exit__(self, *_: object) -> None:
            self.file.close()

        def write(self, text: str) -> None:
            self.file.write(text[: len(text) // 2])
            self.file.flush()
            raise KeyboardInterrupt

    def crash(*_: object, **__: object) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        if stage == "write":
            patch.setattr(os, "fdopen", TornFile)
        else:
            patch.setattr(*{"fsync": (os, "fsync"), "replace": (Path, "replace")}[stage], crash)
        with pytest.raises(KeyboardInterrupt):
            atomic.write_text(path, new)
    assert path.read_bytes() == old.encode()
    assert [p.name for p in folder.iterdir()] == ["results.jsonl"]


def test_a_reader_never_sees_a_partial_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Large versions (so a torn write would be visible) written while a thread keeps reading.

    On Windows a read can collide with the rename and both sides may get ``PermissionError`` (see the next tests);
    those reads and writes are skipped here, since the property is about what a successful read returns. A reader
    that never pauses would make every write wait out its retries, so this test makes one attempt per write.
    """
    monkeypatch.setattr(atomic, "REPLACE_WAITS", ())
    path = tmp_path / "results.jsonl"
    versions = [chr(ord("a") + i) * 300_000 for i in range(4)]
    atomic.write_text(path, versions[0])
    seen: list[str] = []
    done = threading.Event()

    def read() -> None:
        while not done.is_set():
            try:
                seen.append(path.read_text(encoding="utf-8"))
            except PermissionError:
                continue

    reader = threading.Thread(target=read)
    reader.start()
    written = 0
    try:
        for i in range(200):
            try:
                atomic.write_text(path, versions[i % 4])
                written += 1
            except PermissionError:
                continue
    finally:
        done.set()
        reader.join()
    assert written and seen
    assert {len(s) for s in seen} == {300_000}
    assert all(s in versions for s in seen)


def test_a_write_waits_for_a_reader_that_holds_the_file_open_for_a_moment(tmp_path: Path) -> None:
    """On Windows a rename over an open file fails until the reader closes it; the write retries meanwhile."""
    path = tmp_path / "results.jsonl"
    atomic.write_text(path, "old\n")
    opened, release = threading.Event(), threading.Event()
    read: list[str] = []

    def reader() -> None:
        with path.open(encoding="utf-8") as held:
            opened.set()
            release.wait(0.3)
            read.append(held.read())

    thread = threading.Thread(target=reader)
    thread.start()
    opened.wait()
    try:
        atomic.write_text(path, "new\n")
    finally:
        release.set()
        thread.join()
    assert read == ["old\n"]
    assert path.read_text(encoding="utf-8") == "new\n"
    assert [p.name for p in tmp_path.iterdir()] == ["results.jsonl"]


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows refuses to rename over an open file")
def test_a_write_gives_up_with_permission_error_when_the_reader_never_lets_go(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(atomic, "REPLACE_WAITS", (0.01, 0.01))
    path = tmp_path / "results.jsonl"
    atomic.write_text(path, "old\n")
    with path.open(encoding="utf-8"), pytest.raises(PermissionError):
        atomic.write_text(path, "new\n")
    assert path.read_text(encoding="utf-8") == "old\n"
    assert [p.name for p in tmp_path.iterdir()] == ["results.jsonl"]
