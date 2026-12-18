"""Bounded audit delivery and independent Jobs observer controls."""

import gc
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest
from loguru import logger

from tldw_Server_API.app.core.Jobs import audit_bridge as bridge
from tldw_Server_API.app.core.Jobs import event_stream
from tldw_Server_API.app.core.Jobs.manager import JobManager


@pytest.mark.parametrize("logging", [False, True])
@pytest.mark.parametrize("outbox", [False, True])
def test_observers_are_independent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, logging: bool, outbox: bool,
) -> None:
    monkeypatch.setenv("JOBS_EVENTS_ENABLED", str(int(logging)))
    monkeypatch.setenv("JOBS_EVENTS_OUTBOX", str(int(outbox)))
    monkeypatch.setenv("JOBS_EVENTS_RATE_LIMIT_HZ", "0")
    monkeypatch.setenv("JOBS_DB_URL", "")
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    manager = JobManager()
    job = manager.create_job(domain="test", queue="default", job_type="observer", payload={}, owner_user_id="7")
    audit = Mock()
    monkeypatch.setattr(event_stream, "submit_job_audit_event", audit)
    messages = []
    sink = logger.add(messages.append, filter=lambda record: record["extra"].get("job_event", False))
    try:
        with monkeypatch.context() as patch:
            if not outbox:
                patch.setattr(JobManager, "_connect", lambda *_: pytest.fail("observer opened a database"))
            event_stream.emit_job_event("job.acquired", job=job)
    finally:
        logger.remove(sink)
    audit.assert_called_once_with("job.acquired", job=job, attrs=None)
    assert len(messages) == int(logging)
    events = manager.list_job_events_after(job_id=job["id"])
    assert [row["event_type"] for row in events] == ["job.created"] + ["job.acquired"] * int(outbox)


class _Payload:
    """Detect whether queueing retains application data."""


@pytest.fixture
def stalled(monkeypatch: pytest.MonkeyPatch):
    """Stall the consumer at a known point without holding any producer lock."""
    bridge.shutdown_jobs_audit_bridge()
    monkeypatch.setenv("JOBS_AUDIT_ENABLED", "1")
    monkeypatch.setenv("JOBS_AUDIT_BUFFER_SIZE", "2")
    entered, release = threading.Event(), threading.Event()
    records = []

    class Sink:
        def __init__(self, **kwargs):
            pass

        async def initialize(self):
            pass

        async def log_event(self, **kwargs):
            entered.set()
            if not release.wait(10):
                raise TimeoutError
            records.append(kwargs)

        async def flush(self):
            pass

        async def stop(self):
            pass

    monkeypatch.setattr(bridge, "UnifiedAuditService", Sink)
    try:
        yield entered, release, records, Sink
    finally:
        release.set()
        bridge.shutdown_jobs_audit_bridge()


def _submit(index: int, payload=None) -> None:
    job = {"id": index, "owner_user_id": 42, "payload": payload, "result": payload, "queue": "media"}
    attrs = {"request_id": f"request-{index}", "trace_id": "trace", "retry_count": index, "payload": payload}
    bridge.submit_job_audit_event("job.acquired", job=job, attrs=attrs)
    job["owner_user_id"] = 999
    attrs["retry_count"] = -1


def test_stalled_sink_bounds_queue_and_reports_overflow(stalled) -> None:
    entered, release, records, _ = stalled
    _submit(1)
    assert entered.wait(2)
    payload = _Payload()
    ref = weakref.ref(payload)
    messages = []
    sink = logger.add(messages.append, level="WARNING", format="{message}")
    try:
        for index in range(2, 6):
            _submit(index, payload)
        del payload
        gc.collect()
        assert ref() is None
    finally:
        logger.remove(sink)
        release.set()
    bridge.shutdown_jobs_audit_bridge()
    assert any("dropped=2" in entry for entry in messages)
    assert [r["resource_id"] for r in records] == ["1", "2", "3"]
    assert [r["metadata"]["retry_count"] for r in records] == [1, 2, 3]
    assert all(r["context"].user_id == "42" and "payload" not in r["metadata"] for r in records)
    assert records[-1]["context"].request_id == "request-3"
    assert records[-1]["context"].correlation_id == "trace"


def test_cold_start_does_not_wait_for_service(stalled, monkeypatch) -> None:
    entered, release, records, sink = stalled

    async def initialize(self):
        entered.set()
        release.wait(10)

    monkeypatch.setattr(sink, "initialize", initialize)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_submit, 1)
        try:
            assert entered.wait(2)
            future.result(timeout=1)
        finally:
            release.set()
    bridge.shutdown_jobs_audit_bridge()
    assert [r["resource_id"] for r in records] == ["1"]


def test_full_queue_drains_before_restart(stalled) -> None:
    entered, release, records, _ = stalled
    _submit(1)
    assert entered.wait(2)
    _submit(2)
    _submit(3)
    worker = bridge._WORKER_THREAD
    with ThreadPoolExecutor(max_workers=2) as pool:
        stopping = pool.submit(bridge.shutdown_jobs_audit_bridge)
        try:
            assert worker.stopping.wait(2)
            pool.submit(_submit, 4).result(timeout=1)
        finally:
            release.set()
        stopping.result(timeout=2)
    assert not worker.is_alive()
    _submit(5)
    bridge.shutdown_jobs_audit_bridge()
    assert [r["resource_id"] for r in records] == ["1", "2", "3", "5"]


def test_failed_start_releases_queue_and_can_restart(stalled, monkeypatch) -> None:
    entered, release, records, sink = stalled

    async def initialize(self):
        entered.set()
        release.wait(10)
        raise RuntimeError("initialization failed")

    with monkeypatch.context() as patch:
        patch.setattr(sink, "initialize", initialize)
        _submit(1)
        assert entered.wait(2)
        _submit(2)
        worker = bridge._WORKER_THREAD
        release.set()
        worker.join(timeout=2)
        assert not worker.is_alive()
        assert worker.events.empty()
        assert worker.dropped == 2
    _submit(3)
    bridge.shutdown_jobs_audit_bridge()
    assert [r["resource_id"] for r in records] == ["3"]


def test_slow_worker_keeps_ownership_after_shutdown_timeout(stalled, monkeypatch) -> None:
    entered, release, records, _ = stalled
    _submit(1)
    assert entered.wait(2)
    worker = bridge._WORKER_THREAD
    with monkeypatch.context() as patch:
        patch.setattr(worker, "join", lambda timeout: None)
        bridge.shutdown_jobs_audit_bridge()
        _submit(2)
        assert bridge._WORKER_THREAD is worker
    release.set()
    bridge.shutdown_jobs_audit_bridge()
    assert not worker.is_alive()
    assert [r["resource_id"] for r in records] == ["1"]
