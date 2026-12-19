from __future__ import annotations

import asyncio
import contextlib
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints import notifications
from tldw_Server_API.app.api.v1.endpoints.notifications import router as notifications_router
from tldw_Server_API.app.core.AuthNZ.permissions import (
    NOTIFICATIONS_CONTROL,
    NOTIFICATIONS_READ,
    TASKS_CONTROL,
    TASKS_READ,
)
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase

pytestmark = pytest.mark.unit


class _TimeoutSSEStream:
    def __init__(self, **_kwargs):
        self._closed = False

    async def send_event(self, _event: str, _payload: dict, *, event_id: str | None = None) -> None:
        raise asyncio.TimeoutError("notifications timeout leaked /private/notifications-stream.log")

    async def done(self, *, force: bool = False) -> None:
        self._closed = True

    async def iter_sse(self):
        while not self._closed:
            await asyncio.sleep(0)
            yield "data: {}\n\n"


class _LoopErrorSSEStream:
    def __init__(self, **_kwargs):
        self._closed = False

    async def send_event(self, _event: str, _payload: dict, *, event_id: str | None = None) -> None:
        return None

    async def done(self, *, force: bool = False) -> None:
        self._closed = True

    async def iter_sse(self):
        while not self._closed:
            await asyncio.sleep(0)
            yield "data: {}\n\n"


async def _advance_stream(response, *, until) -> None:
    """Wait for the observed result even when a read runs on another thread."""
    iterator = response.body_iterator

    async def consume() -> None:
        async for _ in iterator:
            if until():
                return

    try:
        await asyncio.wait_for(consume(), timeout=5)
    finally:
        with contextlib.suppress(BaseException):
            await iterator.aclose()


def _collect_sse_events(response, *, max_events: int = 8) -> list[dict]:
    events: list[dict] = []
    current: dict = {}
    for raw_line in response.iter_lines():
        line = raw_line.decode() if isinstance(raw_line, (bytes, bytearray)) else str(raw_line)
        if line == "":
            if not current:
                continue
            data_lines = current.pop("data_lines", [])
            if data_lines:
                data_raw = "\n".join(data_lines)
                try:
                    current["data"] = json.loads(data_raw)
                except json.JSONDecodeError:
                    current["data_raw"] = data_raw
            events.append(current)
            current = {}
            if len(events) >= max_events:
                break
            continue
        if line.startswith("id: "):
            current["id"] = line[4:]
            continue
        if line.startswith("event: "):
            current["event"] = line[7:]
            continue
        if line.startswith("data: "):
            current.setdefault("data_lines", []).append(line[6:])
    return events


@pytest.mark.asyncio
async def test_notifications_stream_sanitizes_send_timeout_log(monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import notifications as notifications_endpoint

    fake_logger = MagicMock()
    monkeypatch.setattr(notifications_endpoint, "logger", fake_logger)
    monkeypatch.setattr("tldw_Server_API.app.core.Streaming.streams.SSEStream", _TimeoutSSEStream)

    response = await notifications_endpoint.stream_notifications(
        after=0,
        last_event_id=None,
        db=SimpleNamespace(user_id=882),
        _principal=object(),
    )

    await _advance_stream(response, until=lambda: fake_logger.warning.called)

    fake_logger.warning.assert_called_once_with("notifications stream send timeout")


@pytest.mark.asyncio
async def test_notifications_stream_sanitizes_loop_error_log(monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import notifications as notifications_endpoint

    fake_logger = MagicMock()
    monkeypatch.setattr(notifications_endpoint, "logger", fake_logger)
    monkeypatch.setattr("tldw_Server_API.app.core.Streaming.streams.SSEStream", _LoopErrorSSEStream)
    monkeypatch.setattr(
        notifications_endpoint.CollectionsDatabase,
        "for_user",
        staticmethod(
            lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("notifications db leaked /private/notifications.db"))
        ),
    )

    response = await notifications_endpoint.stream_notifications(
        after=0,
        last_event_id=None,
        db=SimpleNamespace(user_id=882),
        _principal=object(),
    )

    await _advance_stream(response, until=lambda: fake_logger.warning.called)

    fake_logger.warning.assert_called_once_with("notifications stream loop error")


@pytest.fixture()
def notifications_sse_app(monkeypatch, tmp_path):
    base_dir = tmp_path / "test_notifications_sse"
    base_dir.mkdir(parents=True, exist_ok=True)
    prev_base_dir = settings.get("USER_DB_BASE_DIR")
    settings.USER_DB_BASE_DIR = str(base_dir)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))
    monkeypatch.setenv("NOTIFICATIONS_STREAM_HEARTBEAT_SEC", "0.01")
    monkeypatch.setenv("NOTIFICATIONS_STREAM_POLL_SEC", "0.01")
    monkeypatch.setenv("NOTIFICATIONS_STREAM_MAX_DURATION_SEC", "0.3")

    app = FastAPI()
    app.include_router(notifications_router, prefix="/api/v1")

    async def override_user():
        return User(id=882, username="notifications-sse-user", email=None, is_active=True)

    async def override_principal():
        return AuthPrincipal(
            kind="user",
            user_id=882,
            roles=[],
            permissions=[TASKS_READ, TASKS_CONTROL, NOTIFICATIONS_READ, NOTIFICATIONS_CONTROL],
            is_admin=False,
        )

    app.dependency_overrides[get_request_user] = override_user
    app.dependency_overrides[get_auth_principal] = override_principal
    try:
        yield app
    finally:
        app.dependency_overrides.clear()
        if prev_base_dir is not None:
            settings.USER_DB_BASE_DIR = prev_base_dir
        else:
            try:
                del settings.USER_DB_BASE_DIR
            except AttributeError:
                pass


def test_notifications_stream_emits_required_notification_fields(notifications_sse_app):
    cdb = CollectionsDatabase.for_user(user_id=882)
    row = cdb.create_user_notification(
        kind="reminder_due",
        title="Reminder",
        message="Review item",
        severity="info",
        link_type="note",
        link_id="note-77",
        link_url="/notes?id=77#entry",
    )

    with TestClient(notifications_sse_app) as client:
        listed = client.get("/api/v1/notifications").json()["items"][0]
        with client.stream("GET", "/api/v1/notifications/stream?after=0") as response:
            assert response.status_code == 200
            assert "text/event-stream" in response.headers.get("content-type", "").lower()
            events = _collect_sse_events(response, max_events=8)

    notification_event = next((e for e in events if e.get("event") == "notification"), None)
    assert notification_event is not None
    assert notification_event.get("id") == str(row.id)

    payload = notification_event.get("data")
    assert isinstance(payload, dict)
    assert payload["event_id"] == row.id
    assert payload["notification_id"] == row.id
    assert payload["kind"] == row.kind
    assert payload.get("created_at")
    assert {key: payload.get(key) for key in ("link_type", "link_id", "link_url")} == {
        key: listed[key] for key in ("link_type", "link_id", "link_url")
    }


def test_notifications_stream_prefers_last_event_id_header(notifications_sse_app):
    cdb = CollectionsDatabase.for_user(user_id=882)
    first = cdb.create_user_notification(
        kind="reminder_due",
        title="First",
        message="first",
        severity="info",
    )
    second = cdb.create_user_notification(
        kind="job_completed",
        title="Second",
        message="second",
        severity="info",
    )

    with TestClient(notifications_sse_app) as client:
        with client.stream(
            "GET",
            "/api/v1/notifications/stream?after=0",
            headers={"Last-Event-ID": str(first.id)},
        ) as response:
            events = _collect_sse_events(response, max_events=8)

    notification_event = next((e for e in events if e.get("event") == "notification"), None)
    assert notification_event is not None
    assert notification_event.get("id") == str(second.id)


def test_notifications_stream_emits_reset_required_for_stale_cursor(notifications_sse_app, monkeypatch):
    monkeypatch.setenv("NOTIFICATIONS_STREAM_REPLAY_WINDOW", "2")
    cdb = CollectionsDatabase.for_user(user_id=882)
    rows = [
        cdb.create_user_notification(
            kind="reminder_due",
            title=f"Reminder {idx}",
            message=f"message {idx}",
            severity="info",
        )
        for idx in range(5)
    ]

    with TestClient(notifications_sse_app) as client:
        with client.stream(
            "GET",
            "/api/v1/notifications/stream",
            headers={"Last-Event-ID": str(rows[0].id)},
        ) as response:
            events = _collect_sse_events(response, max_events=8)

    reset_event = next((e for e in events if e.get("event") == "reset_required"), None)
    assert reset_event is not None
    payload = reset_event.get("data")
    assert isinstance(payload, dict)
    assert payload["latest_event_id"] >= rows[-1].id
    assert payload["min_event_id"] == rows[-2].id - 1


def test_notifications_stream_rejects_invalid_last_event_id(notifications_sse_app):
    with TestClient(notifications_sse_app) as client:
        response = client.get(
            "/api/v1/notifications/stream",
            headers={"Last-Event-ID": "not-an-integer"},
        )

    assert response.status_code == 400
    assert response.json().get("detail") == "invalid_last_event_id"


def test_browser_notification_reads_stay_off_event_loop(notifications_sse_app, monkeypatch):
    """Track the actual store calls from the HTTP dependency, inbox and live stream."""
    blocking = set()
    observed = set()

    def observe(name, method):
        def record(*args, **kwargs):
            observed.add(name)
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                pass  # A database worker has no running event loop.
            else:
                blocking.add(name)
            return method(*args, **kwargs)

        return record

    methods = {
        "__init__",
        "list_user_notifications",
        "count_user_notifications",
        "count_unread_user_notifications",
        "get_notification_preferences",
        "get_user_notifications_window_floor_id",
        "list_user_notifications_after_id",
    }
    for name in methods:
        monkeypatch.setattr(CollectionsDatabase, name, observe(name, getattr(CollectionsDatabase, name)))

    with TestClient(notifications_sse_app) as client:
        for path in ("", "/unread-count", "/preferences", "/stream?after=1"):
            assert client.get(f"/api/v1/notifications{path}").status_code == 200

    assert observed == methods
    assert not blocking


@pytest.mark.asyncio
@pytest.mark.parametrize("pause_at", ["open", "read"])
async def test_cancelled_notification_stream_closes_after_database_work(monkeypatch, pause_at):
    """A disconnect must drain a pending open or read before releasing the handle."""
    import threading

    from tldw_Server_API.app.api.v1.endpoints import notifications

    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    resume = threading.Event()
    lifecycle = []

    def pause(stage):
        if stage == pause_at:
            loop.call_soon_threadsafe(entered.set)
            if not resume.wait(timeout=5):
                raise TimeoutError("test did not release the database operation")
            lifecycle.append("finished")

    def read(**kwargs):
        pause("read")
        return []

    def open_db(**kwargs):
        pause("open")
        return SimpleNamespace(list_user_notifications_after_id=read, close=lambda: lifecycle.append("closed"))

    monkeypatch.setattr(CollectionsDatabase, "for_user", staticmethod(open_db))
    monkeypatch.setattr(notifications._streams, "SSEStream", _LoopErrorSSEStream)
    response = await notifications.stream_notifications(after=0, last_event_id=None, db=SimpleNamespace(user_id=882))
    iterator = response.body_iterator
    await iterator.__anext__()
    await asyncio.wait_for(entered.wait(), timeout=5)
    closing = asyncio.create_task(iterator.aclose())
    try:
        await asyncio.sleep(0)
        assert not lifecycle
    finally:
        resume.set()
        await asyncio.wait_for(closing, timeout=5)
    assert lifecycle == ["finished", "closed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["transient", "terminal", "cancel"])
async def test_stream_producer_owns_poll_context_and_ends_the_response(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    monkeypatch.setenv("NOTIFICATIONS_STREAM_POLL_SEC", "0.01")
    monkeypatch.setenv("NOTIFICATIONS_STREAM_HEARTBEAT_SEC", "0.05")
    monkeypatch.setenv("NOTIFICATIONS_STREAM_MAX_DURATION_SEC", "0")
    logger = MagicMock()
    monkeypatch.setattr(notifications, "logger", logger)
    loop = asyncio.get_running_loop()
    polled = asyncio.Event()
    producers = []
    closed = []
    cursors = []

    def poll(*, after_id: int, limit: int) -> list[SimpleNamespace]:
        cursors.append(after_id)
        loop.call_soon_threadsafe(polled.set)
        if failure == "terminal":
            raise ArithmeticError("internal diagnostic")
        if failure == "cancel":
            return []
        if len(cursors) == 1:
            raise DatabaseError("internal diagnostic")
        if after_id >= 81:
            return []
        return [
            SimpleNamespace(
                id=81,
                kind="job_completed",
                created_at="2026-06-02",
                title="Ready",
                message="Finished",
                severity="info",
                link_type=None,
                link_id=None,
                link_url=None,
                source_job_id=None,
                source_domain=None,
                source_job_type=None,
            )
        ]

    async def open_db(user_id: int) -> SimpleNamespace:
        producers.append(asyncio.current_task())
        return SimpleNamespace(list_user_notifications_after_id=poll, close=lambda: closed.append(user_id))

    monkeypatch.setattr(notifications, "open_collections_db", open_db)
    response = await notifications.stream_notifications(
        after=0, last_event_id=None, db=SimpleNamespace(user_id=882), _principal=object()
    )
    frames = []

    async def consume() -> None:
        async with contextlib.aclosing(response.body_iterator) as lines:
            async for line in lines:
                frames.append(line)
                if '"notification_id"' in line:
                    return

    consumer = asyncio.create_task(consume())
    await asyncio.wait_for(polled.wait(), timeout=2)
    if failure == "cancel":
        consumer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(consumer, timeout=2)
    else:
        await asyncio.wait_for(consumer, timeout=2)
    assert consumer.done() and all(task.done() for task in producers)  # nosec B101
    assert closed == [882] * len(producers)  # nosec B101
    assert "internal diagnostic" not in str(logger.mock_calls) + "".join(frames)  # nosec B101
    if failure == "transient":
        assert cursors[:2] == [0, 0] and len(producers) == 2  # nosec B101
        assert "id: 81" in "".join(frames)  # nosec B101
    elif failure == "terminal":
        assert cursors == [0] and "[DONE]" in "".join(frames)  # nosec B101
        assert producers[0].exception() is None  # nosec B101
