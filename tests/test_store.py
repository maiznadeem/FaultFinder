"""The response store's two forms: loose files for writing, packs for committing (see ``agent.store``)."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from faultfinder.agent.model import ModelRequest, ModelResponse, TextBlock, Usage
from faultfinder.agent.store import (
    CorruptPack,
    PackBusy,
    ResponseStore,
    StoredProvider,
    find_packed,
    find_stores,
    loose_text,
    pack,
    read_pack,
    verify,
)
from faultfinder.cli import main

REPO = Path(__file__).parents[1]
COMMITTED = [REPO / "recordings", REPO / "src" / "faultfinder" / "demo_recordings"]


def response(text: str, latency: float = 1.5) -> ModelResponse:
    return ModelResponse(
        id="msg", model="m", content=[TextBlock(text=text)], stop_reason="end_turn", usage=Usage(), latency_ms=latency
    )


def request(n: int) -> ModelRequest:
    return ModelRequest(model="m", system=f"case {n}", messages=[], tools=[])


def put_loose(root: Path, key: str, resp: ModelResponse) -> bytes:
    path = root / key[:2] / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = loose_text(resp.model_dump(mode="json")).encode()
    path.write_bytes(data)
    return data


def pack_bytes(root: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(root.glob("pack-*.pack"))}


keys = st.integers(0, 2**64).map(lambda n: hashlib.sha256(str(n).encode()).hexdigest())
responses = st.builds(
    response, st.text(max_size=300), st.floats(0, 1e6, allow_nan=False, allow_infinity=False)
)  # fmt: skip


@settings(max_examples=40, deadline=None)
@given(st.dictionaries(keys, responses, max_size=60), st.lists(keys, max_size=5), st.sampled_from([1, 64, 4096]))
def test_packing_keeps_every_response_byte_for_byte(
    stored: dict[str, ModelResponse], absent: list[str], scan: int
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        files = {key: put_loose(root, key, resp) for key, resp in stored.items()}
        report = pack(root)
        assert (report.packed, report.records, report.kept) == (len(stored), len(stored), [])
        assert not list(root.glob("??"))  # every loose file and its directory is gone
        for key, original in files.items():
            payload = find_packed(root, key, scan=scan)
            assert payload is not None
            assert loose_text(json.loads(payload)).encode() == original
        for key in set(absent) - set(stored):
            assert find_packed(root, key, scan=scan) is None
        assert verify(root).problems == []


def test_the_same_responses_pack_to_the_same_bytes_in_any_order(tmp_path: Path) -> None:
    items = [(hashlib.sha256(bytes([i])).hexdigest(), response(f"answer {i}")) for i in range(50)]
    first, second = tmp_path / "a", tmp_path / "b"
    for key, resp in items:
        put_loose(first, key, resp)
    pack(first)
    for key, resp in reversed(items[:25]):  # half packed in one go, the rest in a second batch
        put_loose(second, key, resp)
    pack(second)
    for key, resp in reversed(items[25:]):
        put_loose(second, key, resp)
    pack(second)
    assert pack_bytes(first) == pack_bytes(second)

    before = {p: p.stat().st_mtime_ns for p in first.glob("pack-*.pack")}
    for key, resp in items:  # the same responses again: repacking changes nothing
        put_loose(first, key, resp)
    assert pack(first).rewritten == 0
    assert {p: p.stat().st_mtime_ns for p in first.glob("pack-*.pack")} == before
    assert not list(first.glob("??"))


def test_a_lookup_reads_loose_first_then_packs(tmp_path: Path) -> None:
    store = ResponseStore(tmp_path)
    store.put(request(1), response("packed"))
    pack(tmp_path)
    assert not store.path(request(1)).exists()
    assert store.get(request(1)) == response("packed").model_copy(update={"replayed": True})

    store.put(request(1), response("re-recorded"))  # a loose file wins over the pack
    got = store.get(request(1))
    assert got is not None and got.text == "re-recorded"
    pack(tmp_path)
    got = store.get(request(1))
    assert got is not None and got.text == "re-recorded"
    assert store.get(request(2)) is None


def test_a_cached_run_over_packs_writes_loose_and_finds_it(tmp_path: Path) -> None:
    class Once:
        name = "once"
        calls = 0

        def complete(self, req: ModelRequest, *, deadline: float | None = None) -> ModelResponse:
            self.calls += 1
            return response(req.system)

    store = ResponseStore(tmp_path)
    store.put(request(1), response("old"))
    pack(tmp_path)
    inner = Once()
    provider = StoredProvider("cache", store, inner)
    assert provider.complete(request(1)).text == "old"  # from the pack
    assert provider.complete(request(2)).text == "case 2"  # a miss: called and written loose
    assert store.path(request(2)).exists()
    assert provider.complete(request(2)).replayed and inner.calls == 1


def test_two_runs_that_ask_the_same_thing_at_once_both_act_on_the_answer_kept(tmp_path: Path) -> None:
    """Two cached runs can miss on one key together and both call the model. The store keeps one answer, so the
    run whose answer was not kept would miss on replay at its next turn, unless it acts on the kept one."""
    store = ResponseStore(tmp_path)

    class Raced:
        name = "raced"

        def complete(self, req: ModelRequest, *, deadline: float | None = None) -> ModelResponse:
            store.put(req, response("the other run's answer"))  # the other run finishes its call first
            return response("this run's answer")

    got = StoredProvider("cache", store, Raced()).complete(request(1))
    kept = store.get(request(1))
    assert kept is not None and kept.text == "the other run's answer"
    assert (got.text, got.replayed) == (kept.text, False)  # its own call was paid for


def test_a_truncated_or_corrupted_pack_is_reported_not_served(tmp_path: Path) -> None:
    store = ResponseStore(tmp_path)
    for n in range(40):
        store.put(request(n), response(f"answer {n}"))
    pack(tmp_path)
    key = request(7).digest()
    path = tmp_path / f"pack-{key[0]}.pack"
    good = path.read_bytes()

    path.write_bytes(good[:-10])
    with pytest.raises(CorruptPack, match="header promises"):
        store.get(request(7))
    path.write_bytes(good[: good.rindex(b"\n", 0, len(good) - 1) + 1])  # a whole record cut off
    with pytest.raises(CorruptPack, match="header promises"):
        store.get(request(7))

    at = good.index(b"answer 7")
    path.write_bytes(good[:at] + b"ANSWER 7" + good[at + 8 :])  # same length, so only the CRC can tell
    with pytest.raises(CorruptPack, match="CRC-32"):
        store.get(request(7))
    (problem,) = verify(tmp_path).problems
    assert "SHA-256" in problem
    assert main(["pack-recordings", str(tmp_path), "--verify"]) == 1
    store.put(request(7), response("again"))
    with pytest.raises(CorruptPack):  # nothing is packed on top of a damaged pack
        pack(tmp_path)
    assert store.path(request(7)).exists()


def test_packing_refuses_a_loose_file_it_could_not_give_back(tmp_path: Path) -> None:
    key = request(1).digest()
    put_loose(tmp_path, key, response("x"))
    path = tmp_path / key[:2] / f"{key}.json"
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    with pytest.raises(ValueError, match="canonical form"):
        pack(tmp_path)
    assert path.exists() and not list(tmp_path.glob("pack-*"))


def test_one_packer_at_a_time(tmp_path: Path) -> None:
    (tmp_path / ".pack.lock").write_text("1\n")
    with pytest.raises(PackBusy):
        pack(tmp_path)


def test_packing_while_another_thread_writes_loses_nothing(tmp_path: Path) -> None:
    store = ResponseStore(tmp_path)
    count = 300
    done = threading.Event()

    def write() -> None:
        for n in range(count):
            store.put(request(n), response(f"answer {n}"))
        done.set()

    writer = threading.Thread(target=write)
    writer.start()
    rounds = 0
    while not done.is_set():
        pack(tmp_path)
        rounds += 1
    writer.join()
    report = pack(tmp_path)
    assert rounds > 1 and report.records == count and report.kept == []
    for n in range(count):
        got = store.get(request(n))
        assert got is not None and got.text == f"answer {n}"
    assert verify(tmp_path).problems == []


def test_pack_recordings_packs_and_verifies_every_store_below_a_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for model in ("a", "b"):
        ResponseStore(tmp_path / model).put(request(1), response(model))
    assert find_stores(tmp_path) == [tmp_path / "a", tmp_path / "b"]
    assert main(["pack-recordings", str(tmp_path)]) == 0
    assert main(["pack-recordings", str(tmp_path), "--verify"]) == 0
    out = capsys.readouterr().out
    assert out.count("packed 1 loose responses") == 2 and out.count("ok ") == 2
    assert main(["pack-recordings", str(tmp_path / "nothing")]) == 1


def test_the_committed_recordings_are_packed_and_intact() -> None:
    roots = [root for top in COMMITTED for root in find_stores(top)]
    assert len(roots) == 6  # three eval models, the one-call baseline, the judge, the demo
    for root in roots:
        check = verify(root)
        assert check.problems == [] and check.records > 0, root
    if shutil.which("git") is None:
        pytest.skip("no git to list the committed files")
    tracked = subprocess.run(
        ["git", "ls-files", "--", *map(str, COMMITTED)], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.split()
    assert tracked and not [name for name in tracked if name.endswith(".json")]  # run pack-recordings before a commit


def test_read_pack_rejects_a_record_in_the_wrong_pack(tmp_path: Path) -> None:
    store = ResponseStore(tmp_path)
    store.put(request(1), response("x"))
    pack(tmp_path)
    (path,) = tmp_path.glob("pack-*.pack")
    wrong = tmp_path / ("pack-0.pack" if path.name != "pack-0.pack" else "pack-1.pack")
    path.rename(wrong)
    with pytest.raises(CorruptPack, match="wrong pack"):
        read_pack(wrong)
