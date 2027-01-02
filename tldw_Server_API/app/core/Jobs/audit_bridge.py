from __future__ import annotations

import asyncio
import contextlib
import os
import threading
import time
from dataclasses import dataclass
from queue import Empty, Full, Queue
from sqlite3 import Error as SQLiteError
from typing import Any
from uuid import uuid4

from loguru import logger

from tldw_Server_API.app.core.testing import is_truthy

try:
    from tldw_Server_API.app.core.Audit.unified_audit_service import (
        AuditContext,
        AuditEventCategory,
        AuditEventType,
        AuditSeverity,
        UnifiedAuditService,
    )
except ImportError as e:  # pragma: no cover - audit optional
    UnifiedAuditService = None  # type: ignore
    AuditEventCategory = None  # type: ignore
    AuditEventType = None  # type: ignore
    AuditSeverity = None  # type: ignore
    AuditContext = None  # type: ignore
    logger.debug(f"Jobs audit integration unavailable: {e}")


_AUDIT_BRIDGE_NONCRITICAL_EXCEPTIONS = (
    ConnectionError,
    OSError,
    RuntimeError,
    SQLiteError,
    TimeoutError,
    TypeError,
    ValueError,
)

def _audit_enabled() -> bool:
    """Return whether jobs→audit bridge is enabled.

    Evaluated at call time so tests can toggle JOBS_AUDIT_ENABLED after the
    module is imported without requiring a process restart.
    """
    try:
        return (
            UnifiedAuditService is not None
            and is_truthy(os.getenv("JOBS_AUDIT_ENABLED"))
        )
    except (TypeError, ValueError):
        return False


def _parse_int_env(name: str, default: int, *, min_value: int | None = None, max_value: int | None = None) -> int:
    raw = os.getenv(name)
    if raw is None:
        value = default
    else:
        try:
            value = int(str(raw).strip())
        except (TypeError, ValueError):
            logger.warning(f"Invalid {name}={raw!r}; using default {default}")
            value = default
    if min_value is not None:
        value = max(min_value, value)
    if max_value is not None:
        value = min(max_value, value)
    return value


def _parse_float_env(name: str, default: float, *, min_value: float | None = None, max_value: float | None = None) -> float:
    raw = os.getenv(name)
    if raw is None:
        value = default
    else:
        try:
            value = float(str(raw).strip())
        except (TypeError, ValueError):
            logger.warning(f"Invalid {name}={raw!r}; using default {default}")
            value = default
    if min_value is not None:
        value = max(min_value, value)
    if max_value is not None:
        value = min(max_value, value)
    return value

@dataclass
class _InitBackoffState:
    consecutive_failures: int = 0
    next_start_at: float = 0.0
    cooldown_dropped: int = 0


_WORKER_THREAD: _AuditWorker | None = None
_WORKER_LOCK = threading.Lock()
_INIT_BACKOFF = _InitBackoffState()
_INIT_BACKOFF_BASE_SECONDS: float = 0.5
_INIT_BACKOFF_MAX_SECONDS: float = 30.0
_MAX_SNAPSHOT_STR_LEN: int = 2048

_JOB_FIELDS = (
    "id", "uuid", "owner_user_id", "request_id", "trace_id", "domain", "queue", "job_type",
    "worker_id", "lease_id", "status",
)
_ATTR_FIELDS = (
    "request_id", "trace_id", "worker_id", "owner_user_id", "retry_count", "seconds", "kind",
    "value", "threshold", "origin", "reason_code", "error_code", "reason", "terminal",
    "idempotent", "idempotency_key",
)

_AUDIT_EVENT_MAP: dict[str, tuple[AuditEventType, AuditEventCategory, AuditSeverity, str]] = {}
if UnifiedAuditService is not None:
    _AUDIT_EVENT_MAP = {
        "job.created": (AuditEventType.DATA_WRITE, AuditEventCategory.DATA_MODIFICATION, AuditSeverity.INFO, "created"),
        "job.acquired": (AuditEventType.DATA_UPDATE, AuditEventCategory.DATA_MODIFICATION, AuditSeverity.INFO, "acquired"),
        "job.lease_renewed": (AuditEventType.DATA_UPDATE, AuditEventCategory.DATA_MODIFICATION, AuditSeverity.DEBUG, "lease_renewed"),
        "job.completed": (AuditEventType.DATA_UPDATE, AuditEventCategory.DATA_MODIFICATION, AuditSeverity.INFO, "completed"),
        "job.failed": (AuditEventType.DATA_UPDATE, AuditEventCategory.DATA_MODIFICATION, AuditSeverity.WARNING, "failed"),
        "job.cancelled": (AuditEventType.DATA_UPDATE, AuditEventCategory.DATA_MODIFICATION, AuditSeverity.INFO, "cancelled"),
        "job.quarantined": (AuditEventType.SECURITY_VIOLATION, AuditEventCategory.SECURITY, AuditSeverity.WARNING, "quarantined"),
        "job.sla_breached": (AuditEventType.SECURITY_VIOLATION, AuditEventCategory.SECURITY, AuditSeverity.WARNING, "sla_breached"),
    }


def _snapshot(source: dict[str, Any] | None, fields: tuple[str, ...]) -> dict[str, Any]:
    """Copy only scalar lifecycle metadata, never nested payloads or results."""
    if not source:
        return {}
    result: dict[str, Any] = {}
    for key in fields:
        if key not in source:
            continue
        val = source[key]
        if isinstance(val, str):
            result[key] = val[:_MAX_SNAPSHOT_STR_LEN] if len(val) > _MAX_SNAPSHOT_STR_LEN else val
        elif isinstance(val, (int, float, bool, type(None))):
            result[key] = val
    return result


def _record_init_failure_locked() -> None:
    """Advance bounded exponential restart backoff after consecutive sink init/start failures."""
    _INIT_BACKOFF.consecutive_failures += 1
    if _INIT_BACKOFF.consecutive_failures < 2:
        # Allow one immediate retry for a single transient startup error;
        # throttle persistent sink failures to avoid thread-spawn storms.
        _INIT_BACKOFF.next_start_at = 0.0
        return
    exponent = min(_INIT_BACKOFF.consecutive_failures - 2, 10)
    delay = min(_INIT_BACKOFF_MAX_SECONDS, _INIT_BACKOFF_BASE_SECONDS * (2 ** exponent))
    _INIT_BACKOFF.next_start_at = time.monotonic() + delay


def _reset_init_backoff_locked() -> None:
    _INIT_BACKOFF.consecutive_failures = 0
    _INIT_BACKOFF.next_start_at = 0.0
    _INIT_BACKOFF.cooldown_dropped = 0


class _AuditWorker(threading.Thread):
    """Own one FIFO until shutdown finishes draining it, even if the queue is full."""

    def __init__(self) -> None:
        super().__init__(name="jobs-audit-worker", daemon=True)
        capacity = _parse_int_env("JOBS_AUDIT_BUFFER_SIZE", 100, min_value=1, max_value=100000)
        self.db_path = os.getenv("JOBS_AUDIT_DB_PATH", "Databases/jobs_audit.db")
        self.retention_days = _parse_int_env("JOBS_AUDIT_RETENTION_DAYS", 30, min_value=1, max_value=3650)
        self.flush_interval = _parse_float_env("JOBS_AUDIT_FLUSH_SECONDS", 10.0, min_value=0.1, max_value=3600.0)
        self.events: Queue[tuple[str, dict[str, Any], dict[str, Any]]] = Queue(maxsize=capacity)
        self.stopping = threading.Event()
        self.initialized = False
        self.dropped = 0

    def run(self) -> None:
        """Create and close an event loop in the consumer thread."""
        try:
            asyncio.run(self._consume())
        except _AUDIT_BRIDGE_NONCRITICAL_EXCEPTIONS as exc:
            logger.warning("Jobs audit worker stopped (error_type={})", type(exc).__name__)
        finally:
            with _WORKER_LOCK:
                self.stopping.set()
                abandoned = self.events.qsize()
                self.dropped += abandoned
                if not self.initialized and _WORKER_THREAD is self:
                    _record_init_failure_locked()
            # No producer can enqueue after admission closes. Release queued
            # snapshots even if initialization failed before the first read.
            for _ in range(abandoned):
                self.events.get_nowait()
            if self.dropped:
                logger.warning("Jobs audit worker stopped with dropped={}", self.dropped)

    async def _consume(self) -> None:
        """Initialize the sink off the producer path and flush accepted events in order."""
        service = UnifiedAuditService(
            db_path=self.db_path,
            retention_days=self.retention_days,
            enable_pii_detection=False,
            enable_risk_scoring=False,
            buffer_size=self.events.maxsize,
            flush_interval=self.flush_interval,
        )
        try:
            await service.initialize()
            self.initialized = True
            with _WORKER_LOCK:
                if _WORKER_THREAD is self:
                    _reset_init_backoff_locked()
            while not self.stopping.is_set() or not self.events.empty():
                try:
                    event, job, attrs = await asyncio.to_thread(self.events.get, timeout=0.1)
                except Empty:
                    continue
                try:
                    await _log_audit_event(service, event, job, attrs)
                except _AUDIT_BRIDGE_NONCRITICAL_EXCEPTIONS as exc:
                    logger.warning("Jobs audit delivery failed (event={}, error_type={})", event, type(exc).__name__)
        finally:
            with contextlib.suppress(_AUDIT_BRIDGE_NONCRITICAL_EXCEPTIONS):
                await service.flush()
            with contextlib.suppress(_AUDIT_BRIDGE_NONCRITICAL_EXCEPTIONS):
                await service.stop()


def submit_job_audit_event(event: str, *, job: dict[str, Any] | None, attrs: dict[str, Any] | None) -> None:
    """Offer one small snapshot without waiting for sink startup, space or shutdown."""
    global _WORKER_THREAD
    if event not in _AUDIT_EVENT_MAP or not _audit_enabled():
        return
    item = (event, _snapshot(job, _JOB_FIELDS), _snapshot(attrs, _ATTR_FIELDS))
    cooldown_dropped = 0
    dropped = 0
    with _WORKER_LOCK:
        worker = _WORKER_THREAD
        if worker is None or not worker.is_alive():
            if time.monotonic() < _INIT_BACKOFF.next_start_at:
                _INIT_BACKOFF.cooldown_dropped += 1
                cooldown_dropped = _INIT_BACKOFF.cooldown_dropped
            else:
                worker = _AuditWorker()
                worker.events.put_nowait(item)
                try:
                    worker.start()
                except _AUDIT_BRIDGE_NONCRITICAL_EXCEPTIONS as exc:
                    _record_init_failure_locked()
                    logger.warning("Jobs audit startup failed (error_type={})", type(exc).__name__)
                    return
                _WORKER_THREAD = worker
                return
        if cooldown_dropped == 0 and worker is not None:
            if not worker.stopping.is_set():
                try:
                    worker.events.put_nowait(item)
                    return
                except Full:
                    pass
            worker.dropped += 1
            dropped = worker.dropped
    if cooldown_dropped:
        if cooldown_dropped & (cooldown_dropped - 1) == 0:
            logger.warning("Jobs audit sink unavailable during restart cooldown, dropped={}", cooldown_dropped)
        return
    # Log powers of two so sustained overload does not create a second backlog.
    if dropped & (dropped - 1) == 0:
        logger.warning("Jobs audit queue unavailable, dropped={}", dropped)


def shutdown_jobs_audit_bridge() -> None:
    """Close admission, then drain outside the producer lock. Retain a slow worker until it exits."""
    global _WORKER_THREAD
    with _WORKER_LOCK:
        worker = _WORKER_THREAD
        _reset_init_backoff_locked()
        if worker is None:
            return
        worker.stopping.set()
    if worker is not threading.current_thread():
        worker.join(timeout=5)
    with _WORKER_LOCK:
        if _WORKER_THREAD is worker and not worker.is_alive():
            _WORKER_THREAD = None
        _reset_init_backoff_locked()


async def _log_audit_event(
    service: UnifiedAuditService,
    event: str,
    job: dict[str, Any],
    attrs: dict[str, Any],
) -> None:
    labels = _AUDIT_EVENT_MAP.get(event)
    if not labels:
        return
    event_type, category, severity, action = labels

    resource_id = None
    if "id" in job:
        resource_id = str(job["id"])
    elif "uuid" in job and job["uuid"]:
        resource_id = str(job["uuid"])

    owner = job.get("owner_user_id")
    request_id = job.get("request_id") or attrs.get("request_id") or str(uuid4())
    context = AuditContext(
        request_id=request_id,
        correlation_id=str(job.get("trace_id") or attrs.get("trace_id") or ""),
        user_id=str(owner) if owner else None,
    )

    # Normalize result to one of: success, failure, error
    result = "success"
    if event == "job.failed":
        result = "failure"
    elif event == "job.sla_breached":
        # Treat SLA breach as a failure for risk scoring and consistency
        result = "failure"

    await service.log_event(
        event_type=event_type,
        category=category,
        severity=severity,
        context=context,
        resource_type="job",
        resource_id=resource_id,
        action=action,
        result=result,
        metadata={
            "domain": job.get("domain"),
            "queue": job.get("queue"),
            "job_type": job.get("job_type"),
            "worker_id": job.get("worker_id"),
            "lease_id": job.get("lease_id"),
            "status": job.get("status"),
            "event": event,
            **{k: v for k, v in attrs.items() if k not in {"request_id", "trace_id"}},
        },
    )
    # Flush aggressively while the worker thread owns the loop to avoid leaving buffered events.
    await service.flush()


__all__ = ["submit_job_audit_event", "shutdown_jobs_audit_bridge"]
