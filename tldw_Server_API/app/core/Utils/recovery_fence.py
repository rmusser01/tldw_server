"""Local offline recovery interlock. Never authorizes a restore.

The controller owns a private directory outside all restored data. Workers can
only write their lifetime slots. A separate operator verifies evidence before
advancing. Strict mode requires an independent signature over each decision.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import stat
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from functools import wraps
from pathlib import Path
from typing import BinaryIO, ParamSpec, TypeVar

from tldw_Server_API.app.core.config_sections.server import recovery_directory_env

try:
    import fcntl
except ImportError:
    _FLOCK_AVAILABLE = False
else:
    _FLOCK_AVAILABLE = hasattr(fcntl, "flock")


class Refused(RuntimeError):
    """Recovery state is unavailable or the requested transition is unsafe."""


_PHASES = ("draining", "excluded", "replaced", "reconciled", "cold", "verified", "released")
_MAX_SLOTS = 128
_log = logging.getLogger(__name__)


def _check(condition: bool) -> None:
    if not condition:
        raise Refused("offline recovery fence closed")


def _open(path: Path, flags: int) -> int:
    fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise Refused("invalid recovery file")
    return fd


_fork_lock = threading.Lock()
_lock_fds: set[int] = set()


def _lock_fd(path: Path, flags: int) -> int:
    # Cover the interval between open and enrollment as well as temporary locks.
    with _fork_lock:
        try:
            if flags & os.O_DIRECTORY:
                fd = os.open(path, flags | os.O_NOFOLLOW)
            else:
                fd = _open(path, flags)
        except OSError as exc:
            raise Refused("missing or inaccessible recovery file") from exc
        _lock_fds.add(fd)
        return fd


def _close_lock(fd: int) -> None:
    with _fork_lock:
        if fd in _lock_fds:
            _lock_fds.remove(fd)
            os.close(fd)


@contextmanager
def _locked(root: Path, *, write: bool = False):
    _check(os.name == "posix" and _FLOCK_AVAILABLE and root.is_absolute())
    entered = False
    try:
        fd = _lock_fd(root, os.O_DIRECTORY | os.O_RDONLY)
        try:
            info = os.fstat(fd)
            _check(not info.st_mode & 0o022 and (not write or info.st_uid == os.geteuid()))
            mode = fcntl.LOCK_EX if write else fcntl.LOCK_SH
            fcntl.flock(fd, mode | fcntl.LOCK_NB)
            entered = True
            yield fd
        finally:
            _close_lock(fd)
    except OSError as exc:
        if entered:
            raise
        raise Refused("offline recovery fence unavailable") from exc


def _encode(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


@dataclass(frozen=True)
class ExternalPolicy:
    """Pinned independent verifier and inventory outside the rollback domain."""

    public_key: str
    inventory: str
    writers: tuple[str, ...]
    stores: tuple[str, ...]

    def checked(self) -> dict:
        _check(_digest(self.public_key) and _digest(self.inventory))
        for names in (self.writers, self.stores):
            _check(isinstance(names, tuple) and 0 < len(names) <= 128)
            _check(all(isinstance(n, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,64}", n) for n in names))
            _check(len(set(names)) == len(names))
        policy = asdict(self)
        _check(len(_encode(policy)) <= 4096)
        return policy


@dataclass(frozen=True)
class RecoverySources:
    """Local, read-only evidence paths supplied by the trusted operator."""

    artifact: Path
    history: dict[str, Path]


def _history_digest(stream: BinaryIO, store: str, span: tuple[int, int]) -> str:
    """Check canonical JSON Lines for every position in (snapshot, final]."""
    start, end = span
    _check(type(start) is int and type(end) is int and 0 <= start <= end < 2**63)
    digest = hashlib.sha256()
    position = start
    while line := stream.readline(1048577):
        _check(len(line) <= 1048576 and position < end)
        entry = json.loads(line)
        position += 1
        _check(isinstance(entry, dict) and set(entry) == {"store", "position", "event"})
        _check(entry["store"] == store and type(entry["position"]) is int and entry["position"] == position)
        _check(isinstance(entry["event"], dict) and bool(entry["event"]))
        canonical = json.dumps(entry, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
        _check(line == canonical + b"\n")
        digest.update(line)
    _check(position == end)
    return digest.hexdigest()


def _identity(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@dataclass(frozen=True)
class RecoveryRecord:
    """Independent attestation, not a caller-supplied permission flag."""

    artifact: str
    history: dict[str, str]
    excluded: tuple[str, ...]
    report: str
    expires: int
    signature: bytes = b""
    positions: dict[str, tuple[int, int]] | None = None
    sources: RecoverySources | None = None

    def message(self, state: dict, phase: str, roster: tuple[str, ...] = ()) -> bytes:
        """Sign the full prior state, including its generation and receipt chain."""
        return _encode({
            "domain": "tldw.offline-recovery.v2", "state": state,
            "positions": self.positions,
            "phase": phase, "roster": sorted(roster), "artifact": self.artifact,
            "history": self.history, "excluded": self.excluded,
            "report": self.report, "expires": self.expires,
        })


    def verify_sources(self) -> None:
        """Compare local bytes to approved evidence, without opening any restore target."""
        sources, positions = self.sources, self.positions
        if not isinstance(sources, RecoverySources) or not isinstance(positions, dict):
            raise Refused("missing recovery inputs")
        paths = dict(sources.history)
        _check(set(paths) == set(positions) == set(self.history))
        # Hold every file open until the entire set has been checked for drift.
        try:
            with ExitStack() as stack:
                opened = []
                for store, path in [(None, sources.artifact), *paths.items()]:
                    _check(isinstance(path, Path) and path.is_absolute() and path.resolve(strict=True) == path)
                    stream = stack.enter_context(os.fdopen(_open(path, os.O_RDONLY), "rb"))
                    before = _identity(os.fstat(stream.fileno()))
                    opened.append((path, stream, before))
                    if store is None:
                        _check(before[2] > 0)
                        _check(hashlib.file_digest(stream, "sha256").hexdigest() == self.artifact)
                    else:
                        _check(_history_digest(stream, store, positions[store]) == self.history[store])
                for path, stream, before in opened:
                    _check(before == _identity(os.fstat(stream.fileno())) == _identity(path.lstat()))
        except (OSError, ValueError, RecursionError, RuntimeError) as exc:
            raise Refused("recovery inputs unavailable or invalid") from exc


def _receipt(data: dict, phase: str, record: object, roster: list[str] | None = None) -> str:
    if "external" not in data or phase == "draining":
        # An emergency closure must never depend on an available signer.
        if not isinstance(record, str) or not _digest(record):
            raise Refused("missing recovery evidence")
        return record

    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    if not isinstance(record, RecoveryRecord):
        raise Refused("signed recovery evidence required")
    policy = data["external"]
    history = dict(record.history)
    _check(_digest(record.artifact) and _digest(record.report))
    _check(record.excluded == tuple(sorted(policy["writers"])))
    _check(set(history) == set(policy["stores"]) and all(map(_digest, history.values())))
    now = time.time()
    _check(type(record.expires) is int and now < record.expires <= now + 300)
    _check(isinstance(record.signature, bytes))
    # Snapshot the mutable history once for both verification and sealing.
    if not isinstance(record.positions, dict):
        raise Refused("missing history positions")
    positions = dict(record.positions)
    _check(set(positions) == set(history))
    _check(all(isinstance(span, tuple) and len(span) == 2 and all(type(n) is int for n in span)
               for span in positions.values()))
    # Do not dispatch signature serialization or file verification to a subclass.
    frozen = RecoveryRecord(record.artifact, history, record.excluded, record.report,
                            record.expires, positions=positions, sources=record.sources)
    message = frozen.message(data, phase, tuple(roster or ()))
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(policy["public_key"])).verify(record.signature, message)
    except (InvalidSignature, ValueError) as exc:
        raise Refused("invalid recovery signature") from exc
    frozen.verify_sources()
    _check(time.time() < frozen.expires)
    seal = hashlib.sha256(_encode([frozen.artifact, history, positions])).hexdigest()
    if phase == "excluded":
        data["seal"] = seal
    else:
        _check(data.get("seal") == seal)
    return hashlib.sha256(message).hexdigest()


def _read(root: Path) -> dict:
    try:
        return _decode(root)
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
        raise Refused("invalid recovery state") from exc


def _decode(root: Path) -> dict:
    with os.fdopen(_open(root / "state.json", os.O_RDONLY), "rb") as stream:
        raw = stream.read(16385)
    _check(len(raw) <= 16384)
    record = json.loads(raw)
    _check(isinstance(record, dict))
    data = record["state"]
    if not isinstance(data, dict) or hashlib.sha256(_encode(data)).hexdigest() != record["sha256"]:
        raise Refused("invalid recovery checksum")
    _check(data["phase"] in _PHASES and type(data["slots"]) is int and 0 < data["slots"] <= _MAX_SLOTS)
    _check(type(data["revision"]) is int and data["revision"] >= 0)
    _check(re.fullmatch("[0-9a-f]{32}", data["generation"]) is not None)
    _check(isinstance(data["roster"], list) and isinstance(data["evidence"], dict))
    if data["phase"] in ("verified", "released"):
        _check(len(set(data["roster"])) == data["slots"])
    return data


def _publish(root: Path, directory_fd: int, state: dict, expires: int | None = None) -> None:
    record = _encode({"state": state, "sha256": hashlib.sha256(_encode(state)).hexdigest()})
    _check(len(record) <= 16384)
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as output:
        output.write(record)
        os.fchmod(output.fileno(), 0o640)
        output.flush()
        os.fsync(output.fileno())
    if expires is not None and time.time() >= expires:
        os.unlink(output.name)
        raise Refused("recovery approval expired")
    os.replace(output.name, root / "state.json")
    os.fsync(directory_fd)


def _slot(root: Path, index: int) -> Path:
    return root / f"worker-{index}"


def _occupants(root: Path, slots: int) -> list[str]:
    """Probe all locks while new starts are excluded by the controller lock."""
    workers = []
    for index in range(slots):
        fd = _lock_fd(_slot(root, index), os.O_RDONLY)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                nonce = os.read(fd, 33).decode("ascii", errors="replace")
                _check(re.fullmatch("[0-9a-f]{32}", nonce) is not None)
                workers.append(nonce)
        finally:
            _close_lock(fd)
    return sorted(workers)


@contextmanager
def _writers(root: Path, *, exclusive: bool):
    fd = _lock_fd(root / "writers", os.O_RDONLY)
    try:
        try:
            mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
            fcntl.flock(fd, mode | fcntl.LOCK_NB)
        except OSError as exc:
            raise Refused("external writer exclusion unavailable") from exc
        yield
    finally:
        _close_lock(fd)


@dataclass(frozen=True)
class Controller:
    """Privileged, local operator API. Each advance compares the observed revision."""

    root: Path

    def initialize(self, slots: int, *, policy: ExternalPolicy | None = None) -> None:
        """Create a new closed control directory. Never reset an existing one."""
        _check(_FLOCK_AVAILABLE)
        _check(os.name == "posix" and self.root.is_absolute() and type(slots) is int and 0 < slots <= _MAX_SLOTS)
        settings = {} if policy is None else {"external": policy.checked()}
        self.root.mkdir(mode=0o750)
        with _locked(self.root, write=True) as fd:
            if policy is not None:
                writers = self.root / "writers"
                writers.touch(exist_ok=False)
                writers.chmod(0o640)
            for index in range(slots):
                slot = _slot(self.root, index)
                slot.touch(exist_ok=False)
                slot.chmod(0o660)
            _publish(self.root, fd, {
                "generation": uuid.uuid4().hex, "revision": 0, "phase": "draining",
                "slots": slots, "roster": [], "evidence": {},
                **settings,
            })

    def state(self) -> dict:
        """Return the last committed state, never cached."""
        with _locked(self.root):
            return _read(self.root)

    @contextmanager
    def external_writer(self, writer: str, generation: str):
        """Hold from before opening a target until commit and handle closure."""
        with ExitStack() as stack:
            with _locked(self.root):
                data = _read(self.root)
                _check("external" in data and writer in data["external"]["writers"])
                _check(data["phase"] == "released" and generation == data["generation"])
                _check(_occupants(self.root, data["slots"]) == data["roster"])
                # Drain can close admission while earlier commits retain this lock.
                stack.enter_context(_writers(self.root, exclusive=False))
            yield

    def quiesce(self, revision: int) -> dict:
        """Issue a signing challenge only after the last possible local commit."""
        with _locked(self.root, write=True) as fd:
            data = _read(self.root)
            _check("external" in data and data["phase"] == "draining")
            _check(type(revision) is int and revision == data["revision"])
            _check(not _occupants(self.root, data["slots"]))
            with _writers(self.root, exclusive=True):
                data.update(challenge=uuid.uuid4().hex, revision=revision + 1)
                _publish(self.root, fd, data)
            return data

    @contextmanager
    def replacement(self, revision: int, *, evidence: RecoveryRecord | None = None):
        """Serialize an existing restore; interruption leaves the generation closed."""
        _check(self.root == _root() and _process.participant is None)
        with _locked(self.root, write=True) as fd:
            data = _read(self.root)
            _check(type(revision) is int and revision == data["revision"] and data["phase"] == "excluded")
            _check(not _occupants(self.root, data["slots"]))
            if "external" in data:
                data["evidence"]["replacement"] = _receipt(data, "replacement", evidence)
                data["finished"] = False
            # Consume the controller's revision before mutation, not after a crash.
            data["revision"] += 1
            _publish(self.root, fd, data)
            if "external" in data:
                _check(evidence is not None and time.time() < evidence.expires)
            owner_pid = os.getpid()
            _replacement.owner = (owner_pid, self.root)
            try:
                yield
            finally:
                del _replacement.owner
            if "external" in data:
                _check(os.getpid() == owner_pid)
                data.update(finished=True, challenge=uuid.uuid4().hex, revision=data["revision"] + 1)
                _publish(self.root, fd, data)

    def advance(self, revision: int, phase: str, evidence: str | RecoveryRecord, *, roster: list[str] | None = None) -> dict:
        """Commit one approved step. Draining also aborts any incomplete handoff."""
        with _locked(self.root, write=True) as fd:
            data = _read(self.root)
            _check(type(revision) is int and revision == data["revision"])
            _check(phase in _PHASES and (phase == "draining" or _PHASES.index(phase) == _PHASES.index(data["phase"]) + 1))
            _check((phase == "verified") == (roster is not None))
            roster = list(roster) if roster is not None else None
            receipt = _receipt(data, phase, evidence, roster)
            if phase == "draining":
                data.pop("challenge", None)
            if "external" in data and phase == "replaced":
                _check(data.get("finished") is True)
            if phase == "excluded":
                if "external" in data:
                    # No new admissions between quiescence and this transition.
                    _check("challenge" in data)
                data.pop("finished", None)
                _check(not _occupants(self.root, data["slots"]))
                data.update(generation=uuid.uuid4().hex, roster=[], evidence={
                    name: digest for name, digest in data["evidence"].items() if name == "draining"
                })
            if phase in ("verified", "released"):
                workers = _occupants(self.root, data["slots"])
                _check(len(set(workers)) == data["slots"])
                _check(workers == (sorted(roster) if roster is not None else data["roster"]))
                data["roster"] = workers
            data["evidence"][phase] = receipt
            data.update(phase=phase, revision=revision + 1)
            _publish(self.root, fd, data, evidence.expires if isinstance(evidence, RecoveryRecord) else None)
            return data


@dataclass(frozen=True)
class _Participant:
    root: Path
    generation: str
    nonce: str
    pid: int
    fd: int


class _ProcessEnrollment:
    """Keep the process slot and startup lock together across fork boundaries."""

    def __init__(self) -> None:
        self.participant: _Participant | None = None
        self.start_lock = threading.Lock()


_process = _ProcessEnrollment()
_replacement = threading.local()


def require_replacement() -> None:
    """Only a synchronous operator holding the current exclusive lock can replace."""
    root = _root()
    if root is not None:
        _check(getattr(_replacement, "owner", None) == (os.getpid(), root))


def _after_fork() -> None:
    """A forked child cannot stand in for its parent or keep its slot live."""
    _process.start_lock = threading.Lock()
    _process.participant = None
    for fd in _lock_fds:
        os.close(fd)
    _lock_fds.clear()
    _fork_lock.release()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_fork_lock.acquire, after_in_parent=_fork_lock.release, after_in_child=_after_fork)


def configured() -> bool:
    """Never silently opt out an already enrolled process."""
    return _process.participant is not None or recovery_directory_env() is not None


def _root() -> Path | None:
    configured = recovery_directory_env()
    if configured is None and _process.participant is None:
        return None
    _check(bool(configured))
    return Path(configured or "")


def start_worker() -> str | None:
    """Enroll once per process, only during cold verification; hold until exit."""
    root = _root()
    if root is None:
        return None
    with _process.start_lock:
        if _process.participant is not None:
            require_connection()
            return _process.participant.nonce
        with _locked(root):
            data = _read(root)
            _check(data["phase"] == "cold")
            for index in range(data["slots"]):
                fd = _lock_fd(_slot(root, index), os.O_RDWR)
                try:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    nonce = uuid.uuid4().hex
                    os.ftruncate(fd, 0)
                    _check(os.write(fd, nonce.encode()) == 32)
                    _process.participant = _Participant(root, data["generation"], nonce, os.getpid(), fd)
                    _log.info("Cold recovery participant pid=%d incarnation=%s", os.getpid(), nonce)
                    return nonce
                finally:
                    if _process.participant is None:
                        _close_lock(fd)
    raise Refused("no free recovery slot")


def _require(*, connection: bool) -> None:
    root = _root()
    if root is None:
        return
    worker = _process.participant
    if worker is None or worker.pid != os.getpid() or worker.root != root:
        raise Refused("unverified recovery participant")
    with _locked(root):
        data = _read(root)
        _check(worker.generation == data["generation"])
        if connection and data["phase"] == "cold":
            return
        _check(worker.nonce in data["roster"])
        if connection and data["phase"] == "draining":
            return
        _check(data["phase"] == "released" or (connection and data["phase"] == "verified"))
        _check(_occupants(root, data["slots"]) == data["roster"])


def require_connection() -> None:
    """Allow startup checks and drain completion, but not new admissions."""
    _require(connection=True)


@contextmanager
def admission():
    """Keep drain serialized against a complete synchronous mutation."""
    if not configured():
        yield
        return
    root = _root()
    if root is None:
        raise Refused("missing control directory")
    with _locked(root):
        _require(connection=False)
        yield


_P = ParamSpec("_P")
_Result = TypeVar("_Result")


def claim(operation: Callable[_P, _Result | None]) -> Callable[_P, _Result | None]:
    """Polling returns no work on refusal. Never swallow operation errors."""
    @wraps(operation)
    def guarded(*args: _P.args, **kwargs: _P.kwargs) -> _Result | None:
        with ExitStack() as stack:
            try:
                stack.enter_context(admission())
            except Refused:
                return None
            return operation(*args, **kwargs)

    return guarded


def admitted() -> bool:
    """Non-throwing gate for traffic and worker polling."""
    try:
        _require(connection=False)
    except (OSError, Refused):
        return False
    return True
