"""Delivery and lifecycle of the admin event stream."""

from __future__ import annotations

import asyncio
import json
import multiprocessing
from contextlib import aclosing
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI, Request
from starlette.types import Message

from tldw_Server_API.app.api.v1.endpoints.admin import admin_events_stream as events


@pytest.fixture
def bus(monkeypatch: pytest.MonkeyPatch) -> events.AdminEventBus:
    """Isolate each stream from other in-process producers."""
    instance = events.AdminEventBus()
    monkeypatch.setattr(events, "_event_bus", instance)
    return instance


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


@pytest.mark.integration
@pytest.mark.asyncio
async def test_real_acp_session_handlers_publish_only_lifecycle_metadata(
    bus: events.AdminEventBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as acp

    runner = SimpleNamespace(
        create_session=AsyncMock(return_value="session-1"),
        verify_session_access=AsyncMock(return_value=True),
        close_session=AsyncMock(),
        agent_capabilities={},
    )
    store = AsyncMock()
    store.check_session_quota.return_value = None
    store.register_session.return_value = None
    monkeypatch.setattr(acp, "get_runner_client", AsyncMock(return_value=runner))
    monkeypatch.setattr(acp, "get_acp_session_store", AsyncMock(return_value=store))
    for name in ("_acp_record_audit_event", "_acp_mark_reconciliation", "_acp_enforce_control_rate_limit"):
        monkeypatch.setattr(acp, name, Mock())

    user = SimpleNamespace(id=7)
    payload = acp.ACPSessionNewRequest(cwd="/private/work", agent_type="codex", name="Example", tags=["private"])
    response = await events.admin_events_stream(Request({"type": "http"}), categories=" AcP , ")
    async with aclosing(response.body_iterator) as frames:
        assert await frames.__anext__() == 'event: connected\ndata: {"subscriber_count": 1}\n\n'
        session = await acp.acp_session_new(payload, user)
        await acp.acp_session_close(acp.ACPSessionCloseRequest(session_id=session.session_id), user)
        common = {"session_id": "session-1", "user_id": 7}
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
async def test_admission_precedes_eviction_and_unfiltered_queue_stays_bounded(bus: events.AdminEventBus) -> None:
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
async def test_elapsed_deadline_beats_ready_events_and_preserves_order(
    bus: events.AdminEventBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Mock(return_value=0.0)
    monkeypatch.setattr(events, "time", SimpleNamespace(monotonic=clock))
    response = await events.admin_events_stream(Request({"type": "http"}), categories="acp")
    async with aclosing(response.body_iterator) as frames:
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
async def test_unrelated_traffic_does_not_reset_idle_heartbeat(
    bus: events.AdminEventBus, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(events, "_HEARTBEAT_SECONDS", 0.03)
    response = await events.admin_events_stream(Request({"type": "http"}), categories="acp")
    async with aclosing(response.body_iterator) as frames:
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
