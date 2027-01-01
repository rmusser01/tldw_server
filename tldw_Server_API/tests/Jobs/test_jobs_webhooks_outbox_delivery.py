"""Exercise ordered, signed Jobs webhook delivery through the lifecycle worker."""

import asyncio
import hashlib
import hmac
import json
import os
import threading
import time
from contextlib import closing
from pathlib import Path

import pytest

from tldw_Server_API.app.core.exceptions import EgressPolicyError, NetworkError
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.services import jobs_webhooks_service as service

pytestmark = [pytest.mark.jobs, pytest.mark.asyncio]
EVENT_IDS = [11, 13, 14]
SIGNING_KEY = b"outbox-delivery-fixture"


@pytest.fixture
def backend():
    return "sqlite"


@pytest.fixture
def cursor(monkeypatch, tmp_path, request, backend):
    for key, value in {
        "JOBS_EVENTS_OUTBOX": "true",
        "JOBS_WEBHOOKS_ENABLED": "true",
        "JOBS_WEBHOOKS_URL": "https://hooks.example.test/jobs",
        "WORKFLOWS_EGRESS_ALLOWLIST": "hooks.example.test",
        "JOBS_WEBHOOKS_SECRET_KEYS": SIGNING_KEY.decode(),
        "JOBS_WEBHOOKS_INTERVAL_SEC": "0.01",
        "JOBS_WEBHOOKS_CURSOR_PATH": str(tmp_path / "cursor.txt"),
        "JOBS_DB_PATH": str(tmp_path / "outbox.db"),
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("JOBS_WEBHOOKS_AFTER_ID", raising=False)
    if backend == "postgres":
        request.getfixturevalue("jobs_pg_dsn")
    else:
        monkeypatch.delenv("JOBS_DB_URL", raising=False)
    manager = JobManager()
    assert manager.backend == backend
    sql = """
        INSERT INTO job_events (id, job_id, domain, queue, job_type, event_type, attrs_json,
                                owner_user_id, request_id, trace_id, created_at)
        VALUES (?, 7, 'media', 'default', 'export', ?, ?, 'private-owner', 'private-request',
                'private-trace', '2026-01-02 03:04:05+00:00')
    """
    rows = [
        (event_id, event_type, '{"zzzz": 1, "b": {"last": 2, "a": 3}}')
        for event_id, event_type in (
            (10, "job.created"),
            (11, "job.completed"),
            (12, "job.acquired"),
            (13, "job.failed"),
            (14, "job.completed"),
        )
    ]
    with closing(manager._connect()) as conn:
        if backend == "postgres":
            with manager._pg_cursor(conn) as cur:
                cur.executemany(sql.replace("?", "%s"), rows)
        else:
            conn.executemany(sql, rows)
        conn.commit()
    path = tmp_path / "cursor.txt"
    path.write_text("9", encoding="utf-8")
    return path


class Response:
    def __init__(self, status):
        self.status_code = status
        self.text = ""
        self.closed = False

    async def aclose(self):
        self.closed = True


async def run(stop):
    await asyncio.wait_for(service.run_jobs_webhooks_worker(stop), timeout=3)


@pytest.mark.parametrize("backend", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
@pytest.mark.parametrize("failure_id", [11, 13])
async def test_failure_stops_at_unconfirmed_event_and_restart_replays_same_body(monkeypatch, cursor, failure_id):
    attempts = []
    responses = []
    stop = asyncio.Event()

    async def post(*, headers, data, **kwargs):
        event_id = int(headers["X-Jobs-Event-Id"])
        attempts.append((event_id, data))
        if event_id == failure_id:
            stop.set()
            if failure_id == 13:
                raise OSError("interrupted handoff")
            response = Response(503)
        else:
            response = Response(204)
        responses.append(response)
        return response

    monkeypatch.setattr(service, "afetch", post)
    await run(stop)
    assert [event_id for event_id, _ in attempts] == EVENT_IDS[: EVENT_IDS.index(failure_id) + 1]
    assert int(cursor.read_text()) == (9 if failure_id == 11 else 11)
    assert all(response.closed for response in responses)

    resumed = []
    stop = asyncio.Event()

    async def recovered(*, headers, data, **kwargs):
        event_id = int(headers["X-Jobs-Event-Id"])
        signature = hmac.digest(SIGNING_KEY, headers["X-Jobs-Timestamp"].encode() + b"." + data, hashlib.sha256)
        assert headers["X-Jobs-Signature"] == "v1=" + signature.hex()
        resumed.append((event_id, data))
        if event_id == EVENT_IDS[-1]:
            stop.set()
        return Response(200)

    monkeypatch.setattr(service, "afetch", recovered)
    await run(stop)
    assert [event_id for event_id, _ in resumed] == EVENT_IDS[EVENT_IDS.index(failure_id) :]
    assert resumed[0] == attempts[-1]
    assert int(cursor.read_text()) == 14


@pytest.mark.parametrize("backend", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
async def test_backend_wire_envelope_and_hmac_are_identical(monkeypatch, cursor):
    calls = []
    stop = asyncio.Event()
    monkeypatch.setattr(time, "time", lambda: 1800000000)

    async def post(*, method, url, headers, data, **kwargs):
        calls.append((method, headers, data))
        if len(calls) == 3:
            stop.set()
        return Response(201)

    monkeypatch.setattr(service, "afetch", post)
    await run(stop)
    expected = []
    for event_id, event in zip(EVENT_IDS, ("job.completed", "job.failed", "job.completed"), strict=True):
        body = json.dumps(
            {
                "event": event,
                "attrs": {"zzzz": 1, "b": {"last": 2, "a": 3}},
                "job": {"id": 7, "domain": "media", "queue": "default", "job_type": "export"},
                "created_at": "2026-01-02T03:04:05+00:00",
            },
            sort_keys=True,
        ).encode()
        signature = hmac.digest(SIGNING_KEY, b"1800000000." + body, "sha256").hex()
        expected.append(
            (
                "POST",
                {
                    "X-Jobs-Event-Id": str(event_id),
                    "X-Jobs-Event": event,
                    "X-Jobs-Timestamp": "1800000000",
                    "X-Jobs-Signature": "v1=" + signature,
                    "Content-Type": "application/json",
                },
                body,
            )
        )
    assert calls == expected
    assert cursor.read_text(encoding="utf-8") == "14"


async def test_transient_transport_and_http_failures_retry_in_order(monkeypatch, cursor):
    attempts = []
    responses = []
    stop = asyncio.Event()

    async def post(*, headers, data, **kwargs):
        event_id = int(headers["X-Jobs-Event-Id"])
        attempts.append((event_id, data))
        if len(attempts) == 1:
            raise NetworkError("outbox transport timed out", classification="timeout")
        response = Response(429 if len(attempts) == 2 else 202)
        responses.append(response)
        if event_id == 14:
            stop.set()
        return response

    monkeypatch.setattr(service, "afetch", post)
    await run(stop)
    assert [event_id for event_id, _ in attempts] == [11, 11, 11, 13, 14]
    assert attempts[0] == attempts[1] == attempts[2]
    assert all(response.closed for response in responses)
    assert int(cursor.read_text()) == 14


async def test_transport_egress_denial_stops_at_the_blocked_id(monkeypatch, cursor):
    attempts = []

    async def denied(*, headers, **kwargs):
        attempts.append(headers["X-Jobs-Event-Id"])
        raise EgressPolicyError("rejected by the transport")

    monkeypatch.setattr(service, "afetch", denied)
    with pytest.raises(RuntimeError, match=r"event 11"):
        await run(asyncio.Event())
    assert attempts == ["11"]
    assert cursor.read_text() == "9"


async def test_exponential_retry_wait_is_capped(monkeypatch, cursor):
    waits = []

    async def temporary_failure(**kwargs):
        return Response(503)

    async def record_wait(stop, seconds):
        waits.append(seconds)

    monkeypatch.setenv("JOBS_WEBHOOKS_INTERVAL_SEC", "12")
    monkeypatch.setattr(service, "afetch", temporary_failure)
    monkeypatch.setattr(service, "_wait", record_wait)
    with pytest.raises(RuntimeError, match=r"event 11"):
        await run(asyncio.Event())
    assert waits == [12.0, 24.0, 30.0]
    assert cursor.read_text() == "9"


@pytest.mark.parametrize(("status", "max_attempts"), [(302, 1), (403, 1), (503, 4)])
async def test_terminal_failure_preserves_cursor_and_reports_blocked_id(monkeypatch, cursor, status, max_attempts):
    ids = []
    stop = asyncio.Event()

    async def post(*, headers, **kwargs):
        ids.append(int(headers["X-Jobs-Event-Id"]))
        if ids[-1] != 11:
            stop.set()
        return Response(status)

    monkeypatch.setattr(service, "afetch", post)
    with pytest.raises(RuntimeError, match=r"event 11"):
        await run(stop)
    assert ids == [11] * max_attempts
    assert cursor.read_text() == "9"


async def test_failed_atomic_cursor_write_leaves_previous_file_and_blocks_later_events(monkeypatch, cursor):
    ids = []
    stop = asyncio.Event()
    original_replace = os.replace

    def reject_cursor(source, destination):
        if Path(destination) == cursor:
            assert Path(source).parent == cursor.parent
            assert Path(source).read_text() == "11"
            raise OSError("checkpoint unavailable")
        original_replace(source, destination)

    async def post(*, headers, **kwargs):
        ids.append(int(headers["X-Jobs-Event-Id"]))
        if len(ids) > 1:
            stop.set()
        return Response(200)

    monkeypatch.setattr(os, "replace", reject_cursor)
    monkeypatch.setattr(service, "afetch", post)
    with pytest.raises(OSError, match="checkpoint unavailable"):
        await run(stop)
    assert ids == [11]
    assert cursor.read_text() == "9"
    assert list(cursor.parent.glob(f".{cursor.name}.*")) == []


async def test_cancelled_http_call_leaves_confirmed_prefix_durable(monkeypatch, cursor):
    sending = asyncio.Event()

    async def post(*, headers, **kwargs):
        if headers["X-Jobs-Event-Id"] == "13":
            sending.set()
            await asyncio.Event().wait()
        return Response(200)

    monkeypatch.setattr(service, "afetch", post)
    task = asyncio.create_task(service.run_jobs_webhooks_worker())
    try:
        await asyncio.wait_for(sending.wait(), timeout=2)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert cursor.read_text() == "11"


async def test_cancellation_drains_atomic_checkpoint_before_worker_exit(monkeypatch, cursor):
    pending = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    original_replace = os.replace
    ids = []

    def delay_replace(source, destination):
        if Path(destination) == cursor:
            loop.call_soon_threadsafe(pending.set)
            if not release.wait(2):
                raise TimeoutError("test checkpoint wait expired")
        original_replace(source, destination)

    async def post(*, headers, **kwargs):
        ids.append(int(headers["X-Jobs-Event-Id"]))
        return Response(202)

    monkeypatch.setattr(os, "replace", delay_replace)
    monkeypatch.setattr(service, "afetch", post)
    task = asyncio.create_task(service.run_jobs_webhooks_worker())
    try:
        await asyncio.wait_for(pending.wait(), timeout=1)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0.01)
        assert not task.done()
        assert cursor.read_text() == "9"
    finally:
        release.set()
        if not task.cancelling():
            task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert cursor.read_text() == "11"
    assert ids == [11]


async def test_stop_interrupts_retry_backoff(monkeypatch, cursor):
    attempted = asyncio.Event()
    stop = asyncio.Event()
    ids = []

    async def post(*, headers, **kwargs):
        ids.append(int(headers["X-Jobs-Event-Id"]))
        attempted.set()
        return Response(503)

    monkeypatch.setenv("JOBS_WEBHOOKS_INTERVAL_SEC", "600")
    monkeypatch.setattr(service, "afetch", post)
    task = asyncio.create_task(service.run_jobs_webhooks_worker(stop))
    try:
        await asyncio.wait_for(attempted.wait(), timeout=1)
        stop.set()
        await asyncio.wait_for(task, timeout=0.5)
    finally:
        if not task.done():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    assert ids == [11]
    assert cursor.read_text() == "9"


@pytest.mark.parametrize("backend", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
@pytest.mark.parametrize("empty", [False, True])
async def test_database_connection_released_before_http_or_idle_and_poll_is_off_loop(monkeypatch, cursor, empty):
    if empty:
        cursor.write_text("14")
    stop = asyncio.Event()
    entered = asyncio.Event()
    loop = asyncio.get_running_loop()
    original_connect = JobManager._connect
    original_list = JobManager.list_job_events_after
    open_connections = set()
    read_calls = []
    observed = []

    class TrackedConnection:
        def __init__(self, manager):
            self.connection = original_connect(manager)
            open_connections.add(self)

        def __getattr__(self, name):
            return getattr(self.connection, name)

        def close(self):
            self.connection.close()
            open_connections.remove(self)
            loop.call_soon_threadsafe(entered.set)

    def read(manager, **kwargs):
        read_calls.append((threading.get_ident(), JobManager._RLS_IS_ADMIN.get(), kwargs))
        return original_list(manager, **kwargs)

    async def slow_post(**kwargs):
        observed.append(len(open_connections))
        entered.set()
        await stop.wait()
        return Response(200)

    monkeypatch.setattr(JobManager, "_connect", lambda manager: TrackedConnection(manager))
    monkeypatch.setattr(JobManager, "list_job_events_after", read)
    monkeypatch.setattr(service, "afetch", slow_post)
    monkeypatch.setenv("JOBS_WEBHOOKS_INTERVAL_SEC", "60")
    task = asyncio.create_task(service.run_jobs_webhooks_worker(stop))
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        if not empty:
            for _ in range(100):
                if observed:
                    break
                await asyncio.sleep(0.002)
        assert len(open_connections) == 0
        assert observed == ([] if empty else [0])
        ((read_thread, admin, filters),) = read_calls
        assert read_thread != threading.get_ident()
        assert admin
        assert filters == {
            "after_id": 14 if empty else 9,
            "limit": 200,
            "event_types": ("job.completed", "job.failed"),
        }
        stop.set()
        await asyncio.wait_for(task, timeout=0.5)
    finally:
        stop.set()
        if not task.done():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
