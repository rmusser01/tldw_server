"""Termination ordering for the public embeddings orchestrator SSE response."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from starlette.requests import ClientDisconnect

from tldw_Server_API.app.api.v1.endpoints import embeddings_v5_production_enhanced as endpoint
from tldw_Server_API.app.api.v1.utils import embeddings_requests
from tldw_Server_API.app.core.Infrastructure import redis_factory
from tldw_Server_API.app.core.Streaming import streams


@pytest.fixture
async def session(monkeypatch):
    monkeypatch.setenv("STREAMS_UNIFIED", "1")
    client = object()
    tasks = set()
    closes = []
    acquired = []
    started = asyncio.Event()

    async def acquire():
        acquired.append(client)
        return client

    async def snapshot(connection):
        assert connection is client
        tasks.add(asyncio.current_task())
        started.set()
        return await state.build()

    async def summary():
        return {"queues": {"embedding": 2}}

    async def release(connection):
        assert connection is client
        await asyncio.sleep(0)
        closes.append([task.done() for task in tasks])

    state = SimpleNamespace(build=summary, tasks=tasks, closes=closes, acquired=acquired, started=started)
    monkeypatch.setattr(embeddings_requests, "_get_redis_client", acquire)
    monkeypatch.setattr(embeddings_requests, "_build_orchestrator_snapshot", snapshot)
    monkeypatch.setattr(redis_factory, "ensure_async_client_closed", release)
    try:
        yield state
    finally:
        pending = [task for task in tasks if not task.done() and task is not asyncio.current_task()]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)


async def _response():
    return await endpoint.orchestrator_events(_current_user=SimpleNamespace(id=8))


@pytest.mark.asyncio
async def test_unstarted_response_releases_its_admitted_redis_client(session):
    response = await _response()
    assert len(session.acquired) == 1
    await response.body_iterator.aclose()
    await response.body_iterator.aclose()
    assert session.closes == [[]]


@pytest.mark.asyncio
async def test_failed_asgi_response_start_releases_redis_without_starting_a_producer(session):
    response = await _response()

    async def send(message):
        assert message["type"] == "http.response.start"
        raise OSError("local transport closed")

    async def receive():
        return {"type": "http.disconnect"}

    with pytest.raises(ClientDisconnect):
        await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
    assert session.closes == [[]]


@pytest.mark.asyncio
async def test_redis_acquisition_failure_precedes_response(monkeypatch, session):
    async def unavailable():
        raise OSError("fixture Redis unavailable")

    monkeypatch.setattr(embeddings_requests, "_get_redis_client", unavailable)
    with pytest.raises(OSError, match="fixture Redis unavailable"):
        await _response()
    assert not session.tasks and not session.closes


@pytest.mark.asyncio
async def test_legacy_frame_and_client_cleanup(session, monkeypatch):
    monkeypatch.setenv("STREAMS_UNIFIED", "0")
    response = await _response()
    chunk = await response.body_iterator.__anext__()
    assert chunk == 'event: summary\ndata: {"queues": {"embedding": 2}}\n\n'
    await response.body_iterator.aclose()
    assert len(session.closes) == 1


@pytest.mark.asyncio
async def test_explicit_close_after_summary_joins_producer_before_redis(session):
    response = await _response()
    assert response.media_type == "text/event-stream"
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    body = response.body_iterator
    assert (await body.__anext__()).startswith("event: summary")
    assert json.loads((await body.__anext__()).removeprefix("data: ")) == {"queues": {"embedding": 2}}
    await body.aclose()
    await body.aclose()
    assert session.closes == [[True]]
    assert all(task.cancelled() for task in session.tasks)


@pytest.mark.asyncio
@pytest.mark.parametrize("version,send_fails", [("2.3", False), ("2.4", False), ("2.4", True)])
async def test_asgi_disconnect_while_sending_closes_the_active_response(session, version, send_fails):
    response = await _response()
    delivered = asyncio.Event()

    async def receive():
        await delivered.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message.get("body", b"").startswith(b"data: "):
            delivered.set()
            if send_fails:
                raise OSError("local transport closed")
            await asyncio.Event().wait()

    call = response({"type": "http", "asgi": {"spec_version": version}}, receive, send)
    async with asyncio.timeout(2):
        if send_fails:
            with pytest.raises(ClientDisconnect):
                await call
        else:
            await call
    assert delivered.is_set()
    assert session.closes == [[True]]
    assert all(task.cancelled() for task in session.tasks)


@pytest.mark.asyncio
async def test_cancelled_consumer_awaits_snapshot_finalization(session):
    finalized = asyncio.Event()

    async def pending():
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            finalized.set()

    session.build = pending
    body = (await _response()).body_iterator
    consumer = asyncio.create_task(body.__anext__())
    await asyncio.wait_for(session.started.wait(), 2)
    consumer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await consumer
    assert finalized.is_set()
    assert session.closes == [[True]]


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["2.3", "2.4"])
async def test_asgi_disconnect_during_first_snapshot_awaits_redis_release(session, monkeypatch, version):
    for setting in ("STREAM_HEARTBEAT_INTERVAL_S", "STREAM_IDLE_TIMEOUT_S", "STREAM_MAX_DURATION_S"):
        monkeypatch.setenv(setting, "0")

    async def pending():
        await asyncio.Event().wait()

    session.build = pending
    response = await _response()

    async def receive():
        await session.started.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        assert message["type"] == "http.response.start"

    async with asyncio.timeout(2):
        await response({"type": "http", "asgi": {"spec_version": version}}, receive, send)
    assert session.closes == [[True]]


@pytest.mark.asyncio
async def test_terminal_producer_failure_finishes_stream_and_releases_redis(session):
    class SnapshotFailure(Exception):
        pass

    async def broken():
        raise SnapshotFailure("private fixture detail")

    session.build = broken
    body = (await _response()).body_iterator
    async with asyncio.timeout(2):
        frames = [line async for line in body]
    assert any("[DONE]" in frame for frame in frames)
    assert all("private fixture detail" not in frame for frame in frames)
    assert session.closes == [[True]]


@pytest.mark.asyncio
async def test_cancelled_producer_wakes_waiting_consumer(session):
    async def pending():
        await asyncio.Event().wait()

    session.build = pending
    body = (await _response()).body_iterator

    async def collect():
        return [line async for line in body]

    consumer = asyncio.create_task(collect())
    await asyncio.wait_for(session.started.wait(), 2)
    (producer,) = session.tasks
    producer.cancel()
    frames = await asyncio.wait_for(consumer, 2)
    assert producer.cancelled()
    assert any("[DONE]" in frame for frame in frames)
    assert session.closes == [[True]]


@pytest.fixture
def finite_stream(monkeypatch):
    class FiniteStream(streams.SSEStream):
        async def iter_sse(self):
            async for line in super().iter_sse():
                yield line
                if line.startswith("data: "):
                    return

    monkeypatch.setattr(streams, "SSEStream", FiniteStream)


@pytest.mark.asyncio
async def test_finite_iteration_after_first_snapshot_joins_its_producer(session, finite_stream):
    body = (await _response()).body_iterator
    async with asyncio.timeout(2):
        frames = [line async for line in body]
    assert any(line.startswith("event: summary") for line in frames)
    assert session.closes == [[True]]


@pytest.mark.asyncio
async def test_finite_asgi_response_joins_the_disconnect_listener(session, finite_stream):
    stopped = asyncio.Event()
    sent = []

    async def receive():
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    async def send(message):
        sent.append(message)

    response = await _response()
    async with asyncio.timeout(2):
        await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
    assert sent[-1] == {"type": "http.response.body", "body": b"", "more_body": False}
    assert stopped.is_set()
    assert session.closes == [[True]]


@pytest.mark.asyncio
async def test_transient_snapshot_error_remains_safe_and_nonterminal(session):
    async def unavailable():
        raise ValueError("private fixture detail")

    session.build = unavailable
    body = (await _response()).body_iterator
    frame = await body.__anext__()
    assert json.loads(frame.removeprefix("data: ")) == {
        "error": {"code": "provider_error", "message": "Temporary service error"}
    }
    assert all(not task.done() for task in session.tasks)
    await body.aclose()
    assert session.closes == [[True]]
