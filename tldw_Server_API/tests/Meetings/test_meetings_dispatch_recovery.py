from __future__ import annotations

import asyncio
import socket
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest
from loguru import logger

from tldw_Server_API.app.core.DB_Management.Meetings_DB import MeetingsDatabase

pytestmark = pytest.mark.unit

# The first owner check may load the configuration, which can stall on a busy runner. Stay
# under the worker's 15 s poll interval, so a dispatch missed by the first pass still fails.
_WAIT_S = 10


@pytest.fixture
def dispatch_worker(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Meetings import integration_service
    from tldw_Server_API.app.services import meetings_webhook_dlq_service as worker

    path = tmp_path / "Media_DB_v2.db"
    db = MeetingsDatabase(path, client_id="request", user_id="1")
    session = db.create_session(title="Dispatch recovery", meeting_type="standup")
    service = integration_service.MeetingIntegrationService(db)
    monkeypatch.setenv("MEETINGS_WEBHOOK_DLQ_ENABLED", "true")
    monkeypatch.setenv("MEETINGS_WEBHOOK_DLQ_BATCH", "3")
    monkeypatch.setenv("MEETINGS_WEBHOOK_DLQ_MAX_ATTEMPTS", "2")
    monkeypatch.setattr(worker, "discover_meetings_db_targets", lambda: [(path, "1")])
    allowed = SimpleNamespace(allowed=True, reason=None)
    monkeypatch.setattr(integration_service, "evaluate_url_policy", lambda _: allowed)
    monkeypatch.setattr(worker, "evaluate_url_policy", lambda _: allowed)

    def enqueue(kind="webhook", url="https://receiver.invalid/"):
        return service.queue_dispatch(session_id=session, integration_type=kind, webhook_url=url)

    try:
        yield worker, db, session, enqueue
    finally:
        db.close_connection()


@pytest.mark.asyncio
async def test_graceful_stop_leaves_unstarted_dispatches_queued(dispatch_worker, monkeypatch):
    worker, db, session, enqueue = dispatch_worker
    rows = [enqueue() for _ in range(3)]
    calls = []
    stop = asyncio.Event()
    stop_after = 1

    async def send(**request):
        calls.append(request)
        if len(calls) == stop_after:
            stop.set()
        return SimpleNamespace(status_code=200, text="ok")

    monkeypatch.setattr(worker, "afetch", send)
    await asyncio.wait_for(worker.run_meetings_webhook_dlq_worker(stop), timeout=_WAIT_S)
    state = [db.get_integration_dispatch(dispatch_id=row["id"]) for row in rows]
    assert [(row["status"], row["attempts"]) for row in state] == [("delivered", 1), ("queued", 0), ("queued", 0)]
    stop = asyncio.Event()
    stop_after = 3
    await asyncio.wait_for(worker.run_meetings_webhook_dlq_worker(stop), timeout=_WAIT_S)
    assert {row["status"] for row in db.list_integration_dispatches()} == {"delivered"}
    assert [event["payload_json"]["dispatch_id"] for event in db.list_events(session_id=session)] == [
        row["id"] for row in rows
    ]
    assert len({req["headers"]["Idempotency-Key"] for req in calls}) == 3


@pytest.mark.parametrize("kind", ["webhook", "slack"])
@pytest.mark.asyncio
async def test_cancelled_send_reuses_receiver_identity_after_expiry(dispatch_worker, monkeypatch, kind):
    worker, db, session, enqueue = dispatch_worker
    row = enqueue(kind)
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    monkeypatch.setattr(MeetingsDatabase, "_utcnow_iso", staticmethod(lambda: now.isoformat()))
    requests = []
    sent = asyncio.Event()
    stop = asyncio.Event()

    async def send(**request):
        requests.append(request)
        if len(requests) == 1:
            sent.set()
            await asyncio.Future()
        stop.set()
        return SimpleNamespace(status_code=200, text="ok")

    monkeypatch.setattr(worker, "afetch", send)
    interrupted = asyncio.create_task(worker.run_meetings_webhook_dlq_worker(stop))
    try:
        await asyncio.wait_for(sent.wait(), timeout=_WAIT_S)
    finally:
        interrupted.cancel()
        with pytest.raises(asyncio.CancelledError):
            await interrupted
    pending = db.get_integration_dispatch(dispatch_id=row["id"])
    assert (pending["status"], pending["attempts"]) == ("processing", 1)
    now += timedelta(days=1)
    await asyncio.wait_for(worker.run_meetings_webhook_dlq_worker(stop), timeout=_WAIT_S)
    assert len(requests) == 2
    key = requests[0]["headers"]["Idempotency-Key"]
    assert key and requests[1]["headers"]["Idempotency-Key"] == key
    assert requests[0]["json"] == requests[1]["json"] == row["payload_json"]["request_body"]
    delivered = db.get_integration_dispatch(dispatch_id=row["id"])
    assert (delivered["status"], delivered["attempts"]) == ("delivered", 2)
    assert [event["event_type"] for event in db.list_events(session_id=session)] == ["integration.delivered"]


@pytest.mark.asyncio
async def test_late_worker_failure_cannot_replace_acknowledged_delivery(dispatch_worker, monkeypatch):
    worker, db, session, enqueue = dispatch_worker
    row = enqueue()
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    monkeypatch.setattr(MeetingsDatabase, "_utcnow_iso", staticmethod(lambda: now.isoformat()))
    started, release = asyncio.Event(), asyncio.Event()
    first_stop, second_stop = asyncio.Event(), asyncio.Event()
    keys = []

    async def send(**request):
        keys.append(request["headers"]["Idempotency-Key"])
        if len(keys) == 1:
            started.set()
            await release.wait()
            return SimpleNamespace(status_code=503, text="late failure")
        second_stop.set()
        return SimpleNamespace(status_code=200, text="accepted")

    monkeypatch.setattr(worker, "afetch", send)
    first = asyncio.create_task(worker.run_meetings_webhook_dlq_worker(first_stop))
    try:
        await asyncio.wait_for(started.wait(), timeout=_WAIT_S)
        now += timedelta(days=1)
        await asyncio.wait_for(worker.run_meetings_webhook_dlq_worker(second_stop), timeout=_WAIT_S)
    finally:
        first_stop.set()
        release.set()
        await asyncio.wait_for(first, timeout=_WAIT_S)

    delivered = db.get_integration_dispatch(dispatch_id=row["id"])
    assert (delivered["status"], delivered["attempts"], delivered["last_error"]) == ("delivered", 2, None)
    assert delivered["response_json"]["status_code"] == 200
    assert len(keys) == 2 and keys[0] == keys[1]
    assert [event["event_type"] for event in db.list_events(session_id=session)] == ["integration.delivered"]


@pytest.mark.asyncio
async def test_timeout_retries_after_backoff_then_exhausts_budget(dispatch_worker, monkeypatch):
    worker, db, session, enqueue = dispatch_worker
    row = enqueue()
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    monkeypatch.setattr(MeetingsDatabase, "_utcnow_iso", staticmethod(lambda: now.isoformat()))
    monkeypatch.setenv("MEETINGS_WEBHOOK_DLQ_BASE_SEC", "4")
    monkeypatch.setattr(worker, "_next_attempt_iso", lambda delay: (now + timedelta(seconds=delay)).isoformat())
    keys = []
    stop = asyncio.Event()

    async def timed_out(**request):
        keys.append(request["headers"]["Idempotency-Key"])
        stop.set()
        raise TimeoutError("private receiver detail")

    monkeypatch.setattr(worker, "afetch", timed_out)
    await asyncio.wait_for(worker.run_meetings_webhook_dlq_worker(stop), timeout=_WAIT_S)
    retry = db.get_integration_dispatch(dispatch_id=row["id"])
    assert (retry["status"], retry["attempts"]) == ("retrying", 1)
    now += timedelta(seconds=3)
    assert db.claim_due_integration_dispatches(max_attempts=2) == []
    now += timedelta(seconds=1)
    assert retry["next_attempt_at"] == now.isoformat()
    stop.clear()
    await asyncio.wait_for(worker.run_meetings_webhook_dlq_worker(stop), timeout=_WAIT_S)
    failed = db.get_integration_dispatch(dispatch_id=row["id"])
    assert (failed["status"], failed["attempts"], failed["next_attempt_at"]) == ("failed", 2, None)
    assert failed["last_error"] == "Meeting webhook delivery timed out"
    assert len(keys) == 2 and keys[0] == keys[1]
    events = db.list_events(session_id=session)
    assert [event["event_type"] for event in events] == ["integration.retrying", "integration.failed"]
    assert all(event["payload_json"]["error"] == failed["last_error"] for event in events)
    assert db.claim_due_integration_dispatches(max_attempts=2) == []


@pytest.mark.asyncio
async def test_policy_denial_before_send_is_terminal(dispatch_worker, monkeypatch):
    worker, db, session, enqueue = dispatch_worker
    row = enqueue()
    stop = asyncio.Event()

    def deny(_url):
        stop.set()
        return SimpleNamespace(allowed=False, reason="denied")

    async def unexpected_send(**_kwargs):
        pytest.fail("worker sent to a denied destination")

    monkeypatch.setattr(worker, "evaluate_url_policy", deny)
    monkeypatch.setattr(worker, "afetch", unexpected_send)
    await asyncio.wait_for(worker.run_meetings_webhook_dlq_worker(stop), timeout=_WAIT_S)
    failed = db.get_integration_dispatch(dispatch_id=row["id"])
    assert (failed["status"], failed["attempts"], failed["last_error"]) == ("failed", 1, "denied_by_policy:denied")
    assert [event["event_type"] for event in db.list_events(session_id=session)] == ["integration.failed"]


@pytest.mark.parametrize("adapter", ["default", "httpx"])
@pytest.mark.parametrize(
    ("failure", "status", "error"),
    [
        ("timeout", "retrying", "Meeting webhook delivery timed out"),
        ("dns", "retrying", "Meeting webhook delivery failed"),
        ("policy", "failed", "denied_by_policy:denied"),
    ],
)
@pytest.mark.asyncio
async def test_shared_transport_failure_settles_and_next_dispatch_runs(
    dispatch_worker, monkeypatch, adapter, failure, status, error
):
    from tldw_Server_API.app.core import http_client
    from tldw_Server_API.app.core.Utils import egress

    worker, db, session, enqueue = dispatch_worker
    private_marker = "private-transport-fixture"
    first_url = f"https://receiver.invalid/{private_marker}"
    first = enqueue(url=first_url)
    following = enqueue(url="https://receiver.invalid/next")
    stop = asyncio.Event()
    sent_to = []

    def policy(url, **_kwargs):
        if failure == "policy" and url == first_url:
            return egress.URLPolicyResult(
                False, f"denied destination {private_marker}", reason_code="address_forbidden"
            )
        return egress.URLPolicyResult(True)

    async def send(*, method, url, **_kwargs):
        sent_to.append(url)
        if url == first_url:
            if failure == "timeout":
                raise TimeoutError(private_marker)
            if failure == "dns":
                raise socket.gaierror(socket.EAI_NONAME, private_marker)
            pytest.fail("the adapter sent a policy-denied dispatch")
        stop.set()
        return httpx.Response(200, request=httpx.Request(method, url), text="ok")

    if adapter == "httpx":
        monkeypatch.setattr(http_client, "resolve_afetch_transport", lambda *_args, **_kwargs: adapter)
    monkeypatch.setattr(egress, "evaluate_url_policy", policy)
    monkeypatch.setattr(http_client, "_aiohttp_request_io", send)
    monkeypatch.setattr(http_client, "_httpx_arequest_io", send)
    monkeypatch.setattr(http_client, "_get_aiohttp_session", lambda: object())
    monkeypatch.setattr(http_client, "_get_httpx_async_client", lambda **_kwargs: object())
    logs = []
    sink = logger.add(lambda message: logs.append(repr(message.record)))
    try:
        await asyncio.wait_for(worker.run_meetings_webhook_dlq_worker(stop), timeout=_WAIT_S)
    finally:
        logger.remove(sink)

    result = db.get_integration_dispatch(dispatch_id=first["id"])
    assert (result["status"], result["attempts"], result["last_error"]) == (status, 1, error)
    assert (result["next_attempt_at"] is not None) == (status == "retrying")
    assert result["response_json"] == ({"reason": "denied"} if failure == "policy" else None)
    assert db.get_integration_dispatch(dispatch_id=following["id"])["status"] == "delivered"
    assert [event["event_type"] for event in db.list_events(session_id=session)] == [
        f"integration.{status}",
        "integration.delivered",
    ]
    assert len(sent_to) == (1 if failure == "policy" else 2)
    assert all(private_marker not in record for record in logs)
