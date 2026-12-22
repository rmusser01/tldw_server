"""Delivery and lifecycle of the admin event stream."""

from __future__ import annotations

import asyncio
import json
import multiprocessing
from contextlib import aclosing, closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi import FastAPI, Request
from starlette.types import Message

from tldw_Server_API.app.api.v1.endpoints.admin import admin_events_stream as events


@pytest.fixture
async def bus() -> events.AdminEventBus:
    """Use the same process-local bus as the route and its producers."""
    return await events.get_admin_event_bus()


@pytest.mark.unit
def test_openapi_identifies_live_sources_and_process_scope() -> None:
    app = FastAPI()
    app.include_router(events.router, prefix="/api/v1/admin")
    operation = app.openapi()["paths"]["/api/v1/admin/events/stream"]["get"]
    description = operation["description"]
    assert "acp_session_created" in description and "acp_session_closed" in description
    assert "process" in description and "replay" in description
    assert operation["parameters"][0]["name"] == "categories"
    advertised = description + operation["parameters"][0]["description"]
    for unsupported in ("monitoring", "security", "budget", "jobs", "system", "token usage"):
        assert unsupported not in advertised.lower()
    assert "text/event-stream" in operation["responses"]["200"]["content"]


@pytest.fixture
def acp_runner(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Isolate the external process while enforcing session ownership and close."""
    from tldw_Server_API.app.core.Agent_Client_Protocol import runner_client

    owners: dict[str, int] = {}

    async def create_session(cwd: str, mcp_servers: object, *, user_id: int) -> str:
        session_id = str(uuid4())
        owners[session_id] = user_id
        return session_id

    async def verify_session_access(session_id: str, user_id: int) -> bool:
        return owners.get(session_id) == user_id

    async def close_session(session_id: str) -> None:
        del owners[session_id]

    runner = SimpleNamespace(
        is_running=True,
        create_session=create_session,
        verify_session_access=verify_session_access,
        close_session=close_session,
        agent_capabilities={},
    )
    monkeypatch.setenv("ACP_SANDBOX_ENABLED", "false")
    monkeypatch.setattr(runner_client, "_runner_client", runner)
    return owners


@pytest.mark.integration
@pytest.mark.asyncio
async def test_real_acp_session_handlers_publish_only_lifecycle_metadata(
    bus: events.AdminEventBus,
    acp_runner: dict[str, int],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fresh_services,
) -> None:
    from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as acp
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
    from tldw_Server_API.app.core.DB_Management import ACP_Audit_DB
    from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
    from tldw_Server_API.app.services import admin_acp_sessions_service

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'users.db'}")
    reset_settings()
    user = SimpleNamespace(id=701600)
    payload = acp.ACPSessionNewRequest(cwd="/private/work", agent_type="codex", name="Example", tags=["private"])
    response = await events.admin_events_stream(Request({"type": "http"}), categories=" AcP , ")
    async with aclosing(response.body_iterator) as frames:
        assert await frames.__anext__() == 'event: connected\ndata: {"subscriber_count": 1}\n\n'
        with (
            closing(ACP_Audit_DB.ACPAuditDB(str(tmp_path / "audit.db"))) as audit,
            closing(ACPSessionsDB(str(tmp_path / "sessions.db"))) as db,
        ):
            store = admin_acp_sessions_service.ACPSessionStore(db=db)
            monkeypatch.setattr(ACP_Audit_DB, "_audit_db", audit)
            monkeypatch.setattr(admin_acp_sessions_service, "_store", store)
            session = await acp.acp_session_new(payload, user)
            active = await store.get_session(session.session_id)
            assert active is not None and active.status == "active"
            assert active.user_id == acp_runner[session.session_id] == user.id
            await acp.acp_session_close(acp.ACPSessionCloseRequest(session_id=session.session_id), user)
            closed = await store.get_session(session.session_id)
            assert closed is not None and closed.status == "closed"
            assert session.session_id not in acp_runner
        common = {"session_id": session.session_id, "user_id": user.id}
        for name, expected in (
            ("acp_session_created", {**common, "agent_type": "codex", "name": "Example"}),
            ("acp_session_closed", common),
        ):
            frame = await asyncio.wait_for(frames.__anext__(), timeout=1)
            event, data = frame.strip().split("\ndata: ")
            assert event == f"event: {name}"
            body = json.loads(data)
            assert body.pop("timestamp")
            assert body == {"category": "acp", "event": name, "data": expected}
    assert bus.subscriber_count == 0


def _publish_in_worker() -> None:
    """Start a fresh interpreter with its own production bus."""

    async def publish() -> None:
        worker_bus = await events.get_admin_event_bus()
        assert worker_bus.subscriber_count == 0
        local = await worker_bus.subscribe()
        await events.emit_admin_event("worker", {}, category="acp")
        assert local.get_nowait()["event"] == "worker"

    asyncio.run(publish())


@pytest.mark.integration
@pytest.mark.asyncio
async def test_other_process_does_not_publish_to_local_subscriber(bus: events.AdminEventBus) -> None:
    queue = await bus.subscribe()
    worker = multiprocessing.get_context("spawn").Process(target=_publish_in_worker)
    worker.start()
    try:
        await asyncio.to_thread(worker.join, 45)
        assert worker.exitcode == 0
        await events.emit_admin_event("local", {}, category="acp")
        assert queue.get_nowait()["event"] == "local"
        assert queue.empty()
    finally:
        if worker.is_alive():
            worker.terminate()
            worker.join()
        worker.close()
        await bus.unsubscribe(queue)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_admission_precedes_eviction_and_unfiltered_queue_stays_bounded() -> None:
    bus = events.AdminEventBus()
    filtered = await bus.subscribe({"acp", "other"})
    everything = await bus.subscribe()
    await bus.publish({"event": "keep", "category": "acp"})
    for i in range(300):
        await bus.publish({"event": str(i), "category": "noise"})
    assert filtered.qsize() == 1
    assert filtered.get_nowait()["event"] == "keep"
    assert everything.qsize() == 256
    assert everything.get_nowait()["event"] == "44"
    await bus.publish({"event": "also_keep", "category": "other"})
    assert filtered.get_nowait()["event"] == "also_keep"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_elapsed_deadline_beats_ready_events_and_preserves_order() -> None:
    bus = events.AdminEventBus()
    clock = Mock(return_value=0.0)
    async with aclosing(bus.stream({"acp"}, clock=clock)) as frames:
        await frames.__anext__()
        for second in (1, 14, 15):
            clock.return_value = float(second)
            await bus.publish({"event": "ignored", "category": "noise"})
            await bus.publish({"event": str(second), "category": "acp"})
            if second == 15:
                assert await frames.__anext__() == ": heartbeat\n\n"
            assert (await frames.__anext__()).startswith(f"event: {second}\n")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_unrelated_traffic_does_not_reset_idle_heartbeat() -> None:
    bus = events.AdminEventBus()
    async with aclosing(bus.stream({"acp"}, heartbeat_seconds=0.03)) as frames:
        await frames.__anext__()

        async def publish_noise() -> None:
            while True:
                await bus.publish({"category": "noise"})
                await asyncio.sleep(0.001)

        noise = asyncio.create_task(publish_noise())
        try:
            for _ in range(2):
                assert await asyncio.wait_for(frames.__anext__(), timeout=1) == ": heartbeat\n\n"
        finally:
            noise.cancel()
            await asyncio.gather(noise, return_exceptions=True)
    assert bus.subscriber_count == 0


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["2.3", "2.4"])
@pytest.mark.parametrize("blocked_send", [False, True])
async def test_disconnect_releases_subscription_even_during_send(
    bus: events.AdminEventBus, blocked_send: bool, version: str
) -> None:
    connected = asyncio.Event()
    scope = {"type": "http", "asgi": {"spec_version": version}}

    async def receive() -> Message:
        await connected.wait()
        return {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        if message.get("body"):
            assert bus.subscriber_count == 1
            connected.set()
            if blocked_send:
                await asyncio.Event().wait()

    response = await events.admin_events_stream(Request(scope, receive), categories="acp")
    assert bus.subscriber_count == 0
    await asyncio.wait_for(response(scope, receive, send), timeout=1)
    assert connected.is_set() and bus.subscriber_count == 0


@pytest.mark.unit
@pytest.mark.asyncio
async def test_route_filters_before_queue_overflow(bus: events.AdminEventBus) -> None:
    response = await events.admin_events_stream(Request({"type": "http"}), categories=" ACP , other ")
    async with aclosing(response.body_iterator) as frames:
        await frames.__anext__()
        await bus.publish({"event": "keep", "category": "acp"})
        for _ in range(256):
            await bus.publish({"event": "irrelevant", "category": "noise"})
        await bus.publish({"event": "last", "category": "other"})
        assert (await frames.__anext__()).startswith("event: keep\n")
        assert (await frames.__anext__()).startswith("event: last\n")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cancelling_pending_read_propagates_and_unsubscribes(bus: events.AdminEventBus) -> None:
    response = await events.admin_events_stream(Request({"type": "http"}), categories=None)
    frames = response.body_iterator
    await frames.__anext__()
    await bus.publish({"event": "first", "category": "acp"})
    await bus.publish({"event": "second"})
    assert (await frames.__anext__()).startswith("event: first\n")
    assert (await frames.__anext__()).startswith("event: second\n")
    pending = asyncio.create_task(frames.__anext__())
    await asyncio.sleep(0)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(pending, timeout=1)
    assert bus.subscriber_count == 0


@pytest.mark.unit
@pytest.mark.asyncio
async def test_slow_heartbeat_send_does_not_starve_buffered_events() -> None:
    """A backpressured transport may take a whole interval to send each frame."""
    bus = events.AdminEventBus()
    clock = Mock(return_value=0.0)
    async with aclosing(bus.stream({"acp"}, clock=clock)) as frames:
        await frames.__anext__()
        await bus.publish({"event": "first", "category": "acp"})
        await bus.publish({"event": "second", "category": "acp"})
        for index, name in enumerate(("first", "second")):
            clock.return_value = 15.0 + index * 30
            assert await frames.__anext__() == ": heartbeat\n\n"
            clock.return_value += 15.0
            assert (await frames.__anext__()).startswith(f"event: {name}\n")
    assert bus.subscriber_count == 0
