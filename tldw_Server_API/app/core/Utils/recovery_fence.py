"""Local offline recovery interlock. Never authorizes a restore.

The controller owns a private directory outside all restored data. Workers can
only write their lifetime slots. A separate operator verifies evidence before
advancing; the recorded digests are audit references, not proof of their contents.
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
import uuid
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from types import ModuleType
from typing import ParamSpec, TypeVar

from tldw_Server_API.app.core.config_sections.server import recovery_directory_env


class Refused(RuntimeError):
    """Recovery state is unavailable or the requested transition is unsafe."""


_PHASES = ("draining", "excluded", "replaced", "reconciled", "cold", "verified", "released")
_MAX_SLOTS = 128
_log = logging.getLogger(__name__)


def _check(condition: bool) -> None:
    if not condition:
        raise Refused("offline recovery fence closed")


def _locking() -> ModuleType:
    """Require POSIX locks for recovery without making unrelated imports depend on them."""
    try:
        import fcntl
    except ImportError as exc:
        raise Refused("offline recovery requires POSIX file locking") from exc
    _check(callable(getattr(fcntl, "flock", None)))
    return fcntl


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
    _check(os.name == "posix" and root.is_absolute())
    fcntl = _locking()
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


def _publish(root: Path, directory_fd: int, state: dict) -> None:
    record = _encode({"state": state, "sha256": hashlib.sha256(_encode(state)).hexdigest()})
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as output:
        output.write(record)
        os.fchmod(output.fileno(), 0o640)
        output.flush()
        os.fsync(output.fileno())
    os.replace(output.name, root / "state.json")
    os.fsync(directory_fd)


def _slot(root: Path, index: int) -> Path:
    return root / f"worker-{index}"


def _occupants(root: Path, slots: int) -> list[str]:
    """Probe all locks while new starts are excluded by the controller lock."""
    fcntl = _locking()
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


@dataclass(frozen=True)
class Controller:
    """Privileged, local operator API. Each advance compares the observed revision."""

    root: Path

    def initialize(self, slots: int) -> None:
        """Create a new closed control directory. Never reset an existing one."""
        _check(os.name == "posix" and self.root.is_absolute() and type(slots) is int and 0 < slots <= _MAX_SLOTS)
        _locking()
        self.root.mkdir(mode=0o750)
        with _locked(self.root, write=True) as fd:
            for index in range(slots):
                slot = _slot(self.root, index)
                slot.touch(exist_ok=False)
                slot.chmod(0o660)
            _publish(self.root, fd, {
                "generation": uuid.uuid4().hex, "revision": 0, "phase": "draining",
                "slots": slots, "roster": [], "evidence": {},
            })

    def state(self) -> dict:
        """Return the last committed state, never cached."""
        with _locked(self.root):
            return _read(self.root)

    @contextmanager
    def replacement(self, revision: int):
        """Serialize an existing restore; interruption leaves the generation closed."""
        _check(self.root == _root() and _process.participant is None)
        with _locked(self.root, write=True) as fd:
            data = _read(self.root)
            _check(type(revision) is int and revision == data["revision"] and data["phase"] == "excluded")
            _check(not _occupants(self.root, data["slots"]))
            # Consume the controller's revision before mutation, not after a crash.
            data["revision"] += 1
            _publish(self.root, fd, data)
            _replacement.owner = (os.getpid(), self.root)
            try:
                yield
            finally:
                del _replacement.owner

    def advance(self, revision: int, phase: str, evidence: str, *, roster: list[str] | None = None) -> dict:
        """Commit one approved step. Draining also aborts any incomplete handoff."""
        with _locked(self.root, write=True) as fd:
            data = _read(self.root)
            _check(type(revision) is int and revision == data["revision"])
            _check(isinstance(evidence, str) and re.fullmatch("[0-9a-f]{64}", evidence) is not None)
            _check(phase in _PHASES and (phase == "draining" or _PHASES.index(phase) == _PHASES.index(data["phase"]) + 1))
            _check((phase == "verified") == (roster is not None))
            if phase == "excluded":
                _check(not _occupants(self.root, data["slots"]))
                data.update(generation=uuid.uuid4().hex, roster=[], evidence={
                    name: digest for name, digest in data["evidence"].items() if name == "draining"
                })
            if phase in ("verified", "released"):
                workers = _occupants(self.root, data["slots"])
                _check(len(set(workers)) == data["slots"])
                _check(workers == (sorted(roster) if roster is not None else data["roster"]))
                data["roster"] = workers
            data["evidence"][phase] = evidence
            data.update(phase=phase, revision=revision + 1)
            _publish(self.root, fd, data)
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
            fcntl = _locking()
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
