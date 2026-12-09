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

**Loose files and packs.** As in git, a store has two forms. A new response is written as one loose file,
``<root>/<2 hex>/<key>.json``, by an atomic rename, exactly as before packs existed, so a running evaluation
(threads, or several processes) takes no new risk. ``pack()`` (``faultfinder pack-recordings``) later folds the
loose files into sixteen packs, ``<root>/pack-<first hex digit of the key>.pack``, and deletes the loose files it
packed. Packs are the committed form. A lookup reads the loose file first, then the pack.

A pack is text: a JSON header line, then one line per response, sorted by key::

    {"body_bytes":B,"body_sha256":"...","format":"faultfinder-pack","records":N,"version":1}
    <key> TAB <CRC-32 of key and payload, 8 hex> TAB <the response as compact, key-sorted, ASCII JSON>

Why this shape (sizes measured on the 3,687 responses committed when packs were introduced):

- **Uncompressed text.** The responses are 6.1 MB of JSON, 16 MB on disk as loose files. As text packs they are
  7.1 MB; deflated per record in a zip, 3.3 MB; gzipped whole, 1.4 MB. Compression loses where it matters: git
  already compresses and deltas text but cannot delta compressed bytes. Adding 500 responses to the Haiku store
  grew a gc'd repository by 191 KiB with text packs, 398 KiB as loose files and 466 KiB as a zip. Text also keeps
  diffs meaningful (a new response is an added line), keeps the bytes independent of the zlib build, and lets
  anyone read a pack with grep, cut and jq.
- **Sorted lines, bisected in place.** A lookup bisects the file by seeking, as look(1) does, and reads a few
  kilobytes of one pack. Nothing is loaded whole, no index is kept in memory and there is no cache to go stale when
  a pack is rewritten.
- **Sixteen shards by key prefix.** Keys are uniform, so any batch touches every shard; sorted text, not sharding,
  is what keeps git growth small. Shards bound each file far below GitHub's 50 MB warning as the store grows tenfold.
- **Deterministic.** Content alone decides the bytes: records sorted by key, one canonical JSON form, a header
  computed from the body. The same responses give the same bytes in any order, and a pack that gains nothing is
  not rewritten.
- **Verifiable.** The header holds the body's length, record count and SHA-256 (``tail -n +2 pack | sha256sum``).
  Every lookup checks the file length (truncation) and the record's CRC-32 (corruption) and raises ``CorruptPack``
  rather than serve damaged bytes. ``verify()`` checks everything, including order and the count.
- **Lossless.** A loose file is ``json.dumps(response, indent=1, sort_keys=True) + "\\n"``. Packing refuses a file
  in any other form, so every loose file can be rebuilt byte for byte from its pack.

Concurrency: writers only ever create loose files. One packer at a time holds a lock file in the store. It writes
each changed pack by an atomic rename and reads it back before it removes any loose file, and it removes a loose
file only if it still holds the bytes that were packed. So a reader that finds no loose file finds the response in
the pack it opens next, and a response re-recorded during packing stays loose and wins.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import tempfile
import time
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Final, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from faultfinder import atomic
from faultfinder.agent.model import ModelRequest, ModelResponse, Provider

Mode = Literal["live", "record", "replay", "cache"]

PACK_FORMAT: Final = "faultfinder-pack"
PACK_VERSION: Final = 1
_KEY = re.compile(rb"[0-9a-f]{64}")
_PACK_NAME = re.compile(r"pack-[0-9a-f]\.pack")
_LOCK = ".pack.lock"
_SCAN = 4096
"""Bisection stops when the candidate lines start within this many bytes, and reads them in order."""


class ReplayMiss(LookupError):
    """Replay mode met a request that is not in the store."""


class CorruptPack(Exception):
    """A pack failed an integrity check. Its contents are reported, never served."""


class PackBusy(RuntimeError):
    """Another packer holds the store's lock."""


class ResponseStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def path(self, request: ModelRequest) -> Path:
        """Where the response to ``request`` is written loose."""
        return _loose_path(self.root, request.digest())

    def get(self, request: ModelRequest) -> ModelResponse | None:
        key = request.digest()
        try:
            data: bytes | None = _retry(_loose_path(self.root, key).read_bytes)
        except FileNotFoundError:
            data = find_packed(self.root, key)
        if data is None:
            return None
        return ModelResponse.model_validate_json(data).model_copy(update={"replayed": True})

    def put(self, request: ModelRequest, response: ModelResponse) -> None:
        text = loose_text(response.model_dump(mode="json"))
        for attempt in range(3):
            try:
                atomic.write_text(self.path(request), text)
            except FileNotFoundError:  # a packer removed the emptied directory between mkdir and the write
                if attempt == 2:
                    raise
            else:
                return

    def add(self, request: ModelRequest, response: ModelResponse) -> None:
        """``put``, unless the store already holds a response for the request: then the first one stays.

        The file is linked into place, which fails if it exists, so of two runs writing one key at once exactly one
        wins, whatever the order of their writes.
        """
        if self.get(request) is not None:
            return
        path = self.path(request)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as out:
                out.write(loose_text(response.model_dump(mode="json")))
                out.flush()
                os.fsync(out.fileno())
            try:
                os.link(temp, path)
            except FileExistsError:
                pass  # another run stored an answer first; it stays
            except FileNotFoundError:  # a packer removed the emptied directory meanwhile, as in ``put``
                path.parent.mkdir(parents=True, exist_ok=True)
                with contextlib.suppress(FileExistsError):
                    os.link(temp, path)
            except OSError:  # a filesystem without hard links: keep the first answer by checking, then renaming
                if not path.exists():
                    Path(temp).replace(path)
        finally:
            Path(temp).unlink(missing_ok=True)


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
        if self.store is None or self.mode == "live":
            return response
        if self.mode == "cache":
            self.store.add(request, response)  # another run may have answered the same request meanwhile
        else:
            self.store.put(request, response)
        # The run acts on what its replay will read: the answer the store kept, keys sorted as stored. In the
        # model's own key order, text that shows a tool's input (a labels dict in an error) reads differently.
        stored = self.store.get(request)
        if stored is None:
            raise RuntimeError(f"the response just stored at {self.store.path(request)} cannot be read back")
        return stored.model_copy(update={"replayed": False})


# The two forms of a response ---------------------------------------------------------------------


def loose_text(data: object) -> str:
    """A response as a loose file holds it."""
    return json.dumps(data, indent=1, sort_keys=True) + "\n"


def _packed(data: object) -> bytes:
    """A response as a pack holds it: the same JSON on one line, pure ASCII, so it needs no escaping in the file."""
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("ascii")


def _loose_path(root: Path, key: str) -> Path:
    return root / key[:2] / f"{key}.json"


def _pack_path(root: Path, key: str) -> Path:
    return root / f"pack-{key[0]}.pack"


def _retry[T](action: Callable[[], T]) -> T:
    """Windows refuses to open or replace a file that another process has open or is renaming, for a moment."""
    for delay in (0.01, 0.05, 0.1, 0.25, 0.5, 1.0):
        try:
            return action()
        except PermissionError:
            time.sleep(delay)
    return action()


# Pack format -------------------------------------------------------------------------------------


class _Header(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    body_bytes: int
    body_sha256: str
    format: Literal["faultfinder-pack"]
    records: int
    version: Literal[1]


def _crc(key: bytes, payload: bytes) -> bytes:
    return b"%08x" % zlib.crc32(payload, zlib.crc32(key))


def render_pack(records: dict[str, bytes]) -> bytes:
    """The bytes of a pack holding ``records`` (key to packed payload). A function of the content alone."""
    lines = []
    for key in sorted(records):
        k, payload = key.encode(), records[key]
        lines.append(b"%s\t%s\t%s\n" % (k, _crc(k, payload), payload))
    body = b"".join(lines)
    header = _Header(
        body_bytes=len(body),
        body_sha256=hashlib.sha256(body).hexdigest(),
        format=PACK_FORMAT,
        records=len(records),
        version=PACK_VERSION,
    )
    return json.dumps(header.model_dump(), sort_keys=True, separators=(",", ":")).encode() + b"\n" + body


def _header(line: bytes, path: Path) -> _Header:
    try:
        return _Header.model_validate_json(line)
    except ValidationError as exc:
        raise CorruptPack(f"{path}: no readable {PACK_FORMAT} v{PACK_VERSION} header") from exc


def _payload(line: bytes, path: Path) -> bytes:
    """The payload of one record line, after checking its shape and CRC."""
    if len(line) < 76 or line[64:65] != b"\t" or line[73:74] != b"\t" or not line.endswith(b"\n"):
        raise CorruptPack(f"{path}: a malformed record near key {line[:64]!r}")
    payload = line[74:-1]
    if line[65:73] != _crc(line[:64], payload):
        raise CorruptPack(f"{path}: record {line[:64].decode(errors='replace')} fails its CRC-32")
    return payload


def _bisect(f: BinaryIO, lo: int, hi: int, key: bytes, scan: int) -> bytes | None:
    """The line for ``key`` among the sorted lines of ``f`` that start in [lo, hi), found as look(1) does.

    Invariant: ``lo`` is the start of a line, and the wanted line, if present, starts in [lo, hi).
    """
    while hi - lo > scan:
        mid = (lo + hi) // 2
        f.seek(mid - 1)
        f.readline()  # now at the first line that starts at or after mid
        pos = f.tell()
        if pos < hi and f.read(len(key)) <= key:
            lo = pos
        else:  # no line starts in [mid, pos), and the line at pos (if any) sorts after key
            hi = mid
    f.seek(lo)
    while f.tell() < hi:
        line = f.readline()
        if line[: len(key)] >= key:
            return line if line.startswith(key + b"\t") else None
    return None


def find_packed(root: Path, key: str, *, scan: int = _SCAN) -> bytes | None:
    """The packed response for ``key`` in the store at ``root``, or None. Raises ``CorruptPack`` on damage."""
    path = _pack_path(root, key)
    try:
        f = _retry(lambda: path.open("rb"))
    except FileNotFoundError:
        return None
    with f:
        first = f.readline(4096)
        header = _header(first, path)
        size = os.fstat(f.fileno()).st_size
        if size != len(first) + header.body_bytes:
            raise CorruptPack(f"{path}: {size} bytes where the header promises {len(first) + header.body_bytes}")
        line = _bisect(f, len(first), size, key.encode(), max(scan, 1))
    return None if line is None else _payload(line, path)


def read_pack(path: Path) -> dict[str, bytes]:
    """Every record of a pack, key to payload, after checking all of it. Raises ``CorruptPack`` on any damage."""
    data = _retry(path.read_bytes)
    first, _, body = data.partition(b"\n")
    header = _header(first, path)
    if len(body) != header.body_bytes:
        raise CorruptPack(f"{path}: a body of {len(body)} bytes where the header promises {header.body_bytes}")
    if hashlib.sha256(body).hexdigest() != header.body_sha256:
        raise CorruptPack(f"{path}: the body does not match the header's SHA-256")
    shard = path.name.removeprefix("pack-").removesuffix(".pack").encode()
    records: dict[str, bytes] = {}
    previous = b""
    for line in body.splitlines(keepends=True):
        key = line[:64]
        if not _KEY.fullmatch(key) or not key.startswith(shard) or key <= previous:
            raise CorruptPack(f"{path}: key {key!r} is malformed, out of order or in the wrong pack")
        records[key.decode()] = _payload(line, path)
        previous = key
    if len(records) != header.records:
        raise CorruptPack(f"{path}: {len(records)} records where the header promises {header.records}")
    return records


# Packing -----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PackReport:
    root: Path
    packed: int
    """Loose files folded into packs."""
    rewritten: int
    """Packs written; a pack that gained nothing new is left alone."""
    records: int
    """Responses in the store's packs afterwards."""
    kept: list[Path] = field(default_factory=list)
    """Loose files left in place: rewritten while packing, or held open too long to remove. Packing again takes them."""


@contextlib.contextmanager
def _lock(root: Path) -> Iterator[None]:
    lock = root / _LOCK
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise PackBusy(
            f"{lock} exists: another pack is running on this store, or one crashed (then delete it)"
        ) from None
    try:
        try:
            os.write(fd, f"{os.getpid()}\n".encode())
        finally:
            os.close(fd)
        yield
    finally:
        lock.unlink()


def _read_loose(root: Path) -> dict[str, tuple[Path, bytes, bytes]]:
    """Each loose response: key to (path, file bytes, packed payload). Refuses a file a pack could not give back."""
    loose: dict[str, tuple[Path, bytes, bytes]] = {}
    for path in sorted(root.glob("??/*.json")):
        key = path.stem
        if not _KEY.fullmatch(key.encode()) or path.parent.name != key[:2]:
            raise ValueError(f"{path}: not a response file of this store")
        raw = _retry(path.read_bytes)
        data = json.loads(raw)
        if loose_text(data).encode() != raw:
            raise ValueError(f"{path}: not in the store's canonical form, so no pack could give these bytes back")
        ModelResponse.model_validate(data)
        loose[key] = (path, raw, _packed(data))
    return loose


def _write(path: Path, data: bytes) -> None:
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        _retry(lambda: Path(temp).replace(path))
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


def _remove_packed(path: Path, packed: bytes) -> bool:
    """Delete a loose file if it still holds ``packed``, the bytes that were read and packed. False if it stays."""
    aside = path.with_name(f"{path.name}.{os.getpid()}.packed")
    try:
        _retry(lambda: path.replace(aside))
    except FileNotFoundError:
        return True
    except PermissionError:
        return False
    if aside.read_bytes() == packed:
        aside.unlink()
        return True
    with contextlib.suppress(
        FileExistsError
    ):  # rewritten while packing: the newer answer goes back, unless newer still
        os.link(aside, path)
    aside.unlink()
    return False


def pack(root: Path) -> PackReport:
    """Fold the loose responses under ``root`` into its packs, then delete the loose files that were packed."""
    with _lock(root):
        loose = _read_loose(root)
        shards: dict[str, dict[str, bytes]] = {}
        for key, (_, _, payload) in loose.items():
            shards.setdefault(key[0], {})[key] = payload
        rewritten = 0
        for prefix, new in sorted(shards.items()):
            path = root / f"pack-{prefix}.pack"
            old = read_pack(path) if path.exists() else {}
            merged = old | new  # a loose file is read before the pack, so it wins here too
            if merged != old:
                _write(path, render_pack(merged))
                if read_pack(path) != merged:
                    raise CorruptPack(f"{path}: reads back differently from what was written")
                rewritten += 1
        kept = [path for path, raw, _ in loose.values() if not _remove_packed(path, raw)]
        for directory in root.glob("??"):
            with contextlib.suppress(OSError):  # not empty: something was written since, or kept
                directory.rmdir()
        records = sum(len(read_pack(p)) for p in _packs(root))
    return PackReport(root, len(loose) - len(kept), rewritten, records, kept)


# Verifying ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class VerifyReport:
    root: Path
    packs: int
    records: int
    loose: int
    problems: list[str]


def _packs(root: Path) -> list[Path]:
    return sorted(p for p in root.glob("pack-*.pack") if _PACK_NAME.fullmatch(p.name))


def verify(root: Path) -> VerifyReport:
    """Check every pack of a store completely, and that every record is a response the store can serve."""
    problems = [
        f"{p}: not a pack name this store reads" for p in root.glob("pack-*") if not _PACK_NAME.fullmatch(p.name)
    ]
    records = 0
    for path in _packs(root):
        try:
            contents = read_pack(path)
        except CorruptPack as exc:
            problems.append(str(exc))
            continue
        for key, payload in contents.items():
            try:
                ModelResponse.model_validate_json(payload)
            except ValidationError:
                problems.append(f"{path}: record {key} is not a model response")
        records += len(contents)
    loose = sum(1 for _ in root.glob("??/*.json"))
    return VerifyReport(root, len(_packs(root)), records, loose, problems)


def find_stores(top: Path) -> list[Path]:
    """Every store under ``top`` (``top`` included): a directory holding packs or loose response files."""
    packed = {p.parent for p in top.rglob("pack-*.pack")}
    loose = {
        p.parent.parent for p in top.rglob("*.json") if _KEY.fullmatch(p.stem.encode()) and p.parent.name == p.stem[:2]
    }
    return sorted(packed | loose)
