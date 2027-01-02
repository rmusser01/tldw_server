"""Ownership and shutdown of the OCR services launched by this interpreter."""

from __future__ import annotations

import atexit
import os
import subprocess  # nosec B404 - managed OCR servers use operator-configured argv
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from threading import Condition, RLock
from typing import Any

from loguru import logger

from ._process_cleanup import OwnedChild, stop_children


@dataclass(slots=True)
class ManagedProcessRecord:
    process: Any
    host: str | None = None
    port: int | None = None
    argv: tuple[str, ...] = field(default_factory=tuple)
    ready: bool = True
    isolated_session: bool = False
    child: OwnedChild = field(init=False)

    def __post_init__(self) -> None:
        self.child = OwnedChild(self.process, isolated_session=self.isolated_session)

    def is_running(self) -> bool:
        return self.ready and is_process_running(self.process)

    @property
    def base_url(self) -> str | None:
        if not self.host or self.port is None:
            return None
        return f"http://{self.host}:{self.port}"


class _ProcessRegistry:
    """Only this interpreter owns these handles. Inherited workers start empty."""

    def __init__(self) -> None:
        self.reset_after_fork()

    def reset_after_fork(self) -> None:
        """Start with a fresh lock and no handles owned by another process."""
        self.lock = RLock()
        self.drain_done = Condition(self.lock)
        self.records: dict[str, ManagedProcessRecord] = {}
        self.draining = False
        self.drain_owner: int | None = None
        self.last_drain_ok = True
        self.generation = 0


_registry = _ProcessRegistry()
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_registry.reset_after_fork)


def register_managed_process(
    backend_name: str,
    process: Any,
    *,
    host: str | None = None,
    port: int | None = None,
    argv: Sequence[str] | None = None,
) -> Any:
    """Take ownership of an already running local process, never a remote profile."""
    record = ManagedProcessRecord(process, host, port, tuple(str(item) for item in (argv or ())))
    with _registry.lock:
        previous = _registry.records.get(backend_name)
        if previous is not None and previous.process is process:
            return process
        generation = _registry.generation
    if previous is not None and not _cleanup_record(backend_name, previous, timeout=5.0):
        stop_children([record.child], 1.0)
        raise RuntimeError("previous managed OCR runtime failed to stop")
    _track_child(backend_name, record, generation)
    return process


def _track_child(backend_name: str, record: ManagedProcessRecord, generation: int) -> None:
    """Reject a late spawn if shutdown or another registration won the race."""
    with _registry.lock:
        if not _registry.draining and generation == _registry.generation and backend_name not in _registry.records:
            _registry.records[backend_name] = record
            return
    stop_children([record.child], 1.0)
    raise RuntimeError("managed OCR runtime replaced or shut down during startup")


def managed_process_generation() -> int:
    """Fence requests waiting on a backend lock or health probe across shutdown."""
    with _registry.lock:
        if _registry.draining:
            raise RuntimeError("managed OCR runtime shut down during startup")
        return _registry.generation


def start_managed_process(
    backend_name: str,
    command: list[str],
    *,
    host: str,
    port: int,
    ready: Callable[[], bool],
    generation: int,
) -> tuple[str, int]:
    """Track the child before probing. Shutdown must not wait for the healthcheck."""
    if not cleanup_managed_process(backend_name):
        raise RuntimeError("previous managed OCR runtime failed to stop")
    if generation != managed_process_generation():
        raise RuntimeError("managed OCR runtime shut down during startup")
    process = subprocess.Popen(  # nosec B603 - operator-defined argv, no shell
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    record = ManagedProcessRecord(
        process,
        host,
        port,
        tuple(command),
        ready=False,
        isolated_session=(os.name == "posix"),
    )
    _track_child(backend_name, record, generation)
    try:
        healthy = ready()
        with _registry.lock:
            if _registry.records.get(backend_name) is not record or generation != _registry.generation:
                raise RuntimeError("managed OCR runtime shut down during startup")
            if not healthy or not is_process_running(process):
                raise RuntimeError(f"managed OCR runtime did not become ready at {host}:{port}")
            record.ready = True
            return host, port
    finally:
        if not record.ready:
            _cleanup_record(backend_name, record, timeout=5.0)


def get_managed_process(backend_name: str) -> Any | None:
    record = get_managed_process_record(backend_name)
    return record.process if record else None


def get_managed_process_record(backend_name: str) -> ManagedProcessRecord | None:
    with _registry.lock:
        record = _registry.records.get(backend_name)
        # An exited leader may still have live descendants. Keep the handle until cleanup.
        return record if record is not None and record.is_running() else None


def clear_managed_process(backend_name: str) -> Any | None:
    with _registry.lock:
        record = _registry.records.pop(backend_name, None)
    return record.process if record else None


def reset_managed_process_registry() -> None:
    """Clear test handles without signalling synthetic processes."""
    with _registry.lock:
        _registry.records.clear()


def is_process_running(process: Any) -> bool:
    if process is None:
        return False
    try:
        poll = getattr(process, "poll", None)
        if callable(poll):
            return poll() is None
        return getattr(process, "returncode", None) is None
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return False


def managed_process_running(backend_name: str) -> bool:
    return get_managed_process_record(backend_name) is not None


def _cleanup_record(backend_name: str, record: ManagedProcessRecord, timeout: float) -> bool:
    with _registry.lock:
        if _registry.draining or _registry.records.get(backend_name) is not record:
            return False
        record.ready = False
    if stop_children([record.child], timeout):
        return False
    with _registry.lock:
        if _registry.records.get(backend_name) is record:
            del _registry.records[backend_name]
    return True


def cleanup_managed_process(backend_name: str, *, timeout: float = 5.0) -> bool:
    with _registry.lock:
        record = _registry.records.get(backend_name)
    return record is None or _cleanup_record(backend_name, record, timeout)


def terminate_process(process: Any, *, timeout: float = 5.0) -> bool:
    return process is None or not stop_children([OwnedChild(process)], timeout)


def shutdown_managed_processes(*, timeout: float = 5.0) -> bool:
    """Drain only this process's managed runtimes. Keep failed handles available for retry."""
    budget = max(0.0, timeout)
    deadline = time.monotonic() + budget
    current_thread = threading.get_ident()
    with _registry.drain_done:
        waited = False
        while _registry.draining:
            if _registry.drain_owner == current_thread:
                return False
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            waited = True
            _registry.drain_done.wait(timeout=remaining)
        if waited:
            if _registry.last_drain_ok and not _registry.records:
                return True
            budget = deadline - time.monotonic()
            if budget <= 0:
                return False
        _registry.draining = True
        _registry.drain_owner = current_thread
        _registry.generation += 1
        records = dict(_registry.records)
        for record in records.values():
            record.ready = False
    drain_ok = False
    try:
        owned = {id(record.process): record.child for record in records.values()}
        pending = {id(child.process) for child in stop_children(list(owned.values()), budget)}
        with _registry.lock:
            for name, record in records.items():
                if id(record.process) not in pending and _registry.records.get(name) is record:
                    del _registry.records[name]
        if pending:
            logger.warning("OCR shutdown timed out with {} owned runtime(s) remaining", len(pending))
        drain_ok = not pending
        return drain_ok
    finally:
        with _registry.drain_done:
            _registry.last_drain_ok = drain_ok
            _registry.draining = False
            _registry.drain_owner = None
            _registry.drain_done.notify_all()


atexit.register(shutdown_managed_processes)
