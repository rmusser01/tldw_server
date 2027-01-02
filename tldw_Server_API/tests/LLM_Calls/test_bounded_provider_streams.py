"""Bound producer lead and verify worker ownership on the provider streaming paths."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterator
from contextlib import aclosing
from typing import Any

import pytest
import requests

from tldw_Server_API.app.core.exceptions import ChatRateLimitError
from tldw_Server_API.app.core.LLM_Calls import chat_calls, streaming
from tldw_Server_API.app.core.LLM_Calls.providers.anthropic_adapter import AnthropicAdapter
from tldw_Server_API.app.core.LLM_Calls.providers.cohere_adapter import CohereAdapter
from tldw_Server_API.app.core.LLM_Calls.providers.openai_adapter import OpenAIAdapter
from tldw_Server_API.app.core.LLM_Calls.sse import sse_done

pytestmark = pytest.mark.unit


def _request() -> dict[str, Any]:
    return {
        "model": "command-r",
        "messages": [{"role": "user", "content": "test"}],
        "api_key": "test-key",
        "app_config": {"cohere_api": {"api_timeout": 12}},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("adapter_type", [None, OpenAIAdapter, AnthropicAdapter, CohereAdapter])
async def test_paused_consumer_bounds_reads_and_pending_callbacks_and_waits_for_close(monkeypatch, adapter_type):
    loop = asyncio.get_running_loop()
    schedule = loop.call_soon_threadsafe
    producer = None
    counter_lock = threading.Lock()
    pending = peak = generated = 0
    closed = threading.Event()
    full = threading.Event()
    capacity = streaming._DEFAULT_SYNC_STREAM_QUEUE_SIZE if adapter_type else 2

    def counted(callback, *args, **kwargs):
        nonlocal pending, peak
        if threading.get_ident() != producer:
            return schedule(callback, *args, **kwargs)
        with counter_lock:
            pending += 1
            peak = max(peak, pending)

        def run():
            nonlocal pending
            with counter_lock:
                pending -= 1
            callback(*args)

        return schedule(run, **kwargs)

    def fast_source(*args, **kwargs) -> Iterator[str]:
        nonlocal generated, producer
        producer = threading.get_ident()
        try:
            for index in range(10_000):
                generated += 1
                if generated == 1 + capacity:
                    full.set()
                yield str(index)
        finally:
            closed.set()

    monkeypatch.setattr(loop, "call_soon_threadsafe", counted)
    if adapter_type:
        adapter = adapter_type()
        monkeypatch.setattr(adapter, "stream", fast_source)
        stream = adapter.astream(_request())
    else:
        stream = streaming.wrap_sync_stream(fast_source(), max_queue_size=capacity)

    async with aclosing(stream):
        assert await stream.__anext__() == "0"
        assert await asyncio.to_thread(full.wait, 2)
        await asyncio.sleep(0.05)
        lead = generated - 1
    assert closed.is_set()
    assert lead == capacity
    assert 0 < peak <= capacity


@pytest.mark.asyncio
async def test_cancel_consumer_when_full_releases_producer_before_returning(monkeypatch):
    loop = asyncio.get_running_loop()
    schedule = loop.call_soon_threadsafe
    second_enqueued = asyncio.Event()
    closed = threading.Event()
    paused = asyncio.Event()

    def observe(callback, *args, **kwargs):
        if args and args[0] == "queued":
            def run():
                callback(*args)
                second_enqueued.set()

            return schedule(run, **kwargs)
        return schedule(callback, *args, **kwargs)

    def source() -> Iterator[str]:
        try:
            yield "head"
            yield "queued"
            for index in range(10_000):
                yield str(index)
        finally:
            closed.set()

    monkeypatch.setattr(loop, "call_soon_threadsafe", observe)

    async def consume():
        async with aclosing(streaming.wrap_sync_stream(source(), max_queue_size=1)) as stream:
            assert await stream.__anext__() == "head"
            paused.set()
            await asyncio.Event().wait()

    consumer = asyncio.create_task(consume())
    await asyncio.wait_for(paused.wait(), timeout=2)
    await asyncio.wait_for(second_enqueued.wait(), timeout=2)
    # Give the producer thread a moment to loop around and park on slots.acquire().
    await asyncio.sleep(0.02)
    consumer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(consumer, timeout=2)
    assert closed.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
async def test_bounded_stream_keeps_items_before_end_or_error(fail):
    def source() -> Iterator[str]:
        yield from ("first", "second", "last")
        if fail:
            raise ValueError("upstream failed")

    seen = []
    async with aclosing(streaming.wrap_sync_stream(source(), max_queue_size=1)) as stream:
        if fail:
            with pytest.raises(ValueError, match="upstream failed"):
                async for item in stream:
                    seen.append(item)
        else:
            seen = [item async for item in stream]
    assert seen == ["first", "second", "last"]


class _Response:
    def __init__(self):
        self.lines = [b'data: {"event_type":"text-generation","text":"hello"}'] * 100
        self.closes = 0

    def raise_for_status(self):
        pass

    def iter_lines(self):
        return iter(self.lines)

    def close(self):
        self.closes += 1


class _Session:
    def __init__(self):
        self.response = _Response()
        self.entered = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self.acquired_on = []
        self.closed_on = []
        self.released_by_loop = False

    def open(self, **kwargs):
        self.acquired_on.append(threading.get_ident())
        return self

    def post(self, *args, **kwargs):
        self.entered.set()
        self.released_by_loop = self.release.wait(timeout=2)
        return self.response

    def close(self):
        self.closed_on.append(threading.get_ident())


@pytest.fixture
def session(monkeypatch):
    owner = _Session()
    monkeypatch.setattr(chat_calls, "create_session_with_retries", owner.open)
    return owner


def test_cohere_untouched_stream_never_acquires_http_session(session):
    stream = CohereAdapter().stream(_request())
    stream.close()
    assert session.acquired_on == []
    assert not session.entered.is_set()


def test_cohere_partial_sync_close_never_yields_during_generator_exit(session):
    stream = CohereAdapter().stream(_request())
    assert "hello" in next(stream)
    stream.close()
    assert session.response.closes == 1
    assert session.closed_on == [threading.get_ident()]


@pytest.mark.parametrize("end", [[], [b'data: {"event_type":"stream-end"}'], [b"data: [DONE]"]])
def test_cohere_done_is_unique_and_resources_are_closed(session, end):
    session.response.lines = session.response.lines[:1] + end
    chunks = list(CohereAdapter().stream(_request()))
    assert "hello" in chunks[0]
    assert chunks[1:] == [sse_done()]
    assert session.response.closes == 1
    assert session.closed_on == [threading.get_ident()]


@pytest.mark.asyncio
async def test_cohere_handshake_leaves_loop_responsive_and_async_close_drains_owner(session):
    session.release.clear()

    async def heartbeat():
        assert await asyncio.to_thread(session.entered.wait, 3)
        session.release.set()

    task = asyncio.create_task(heartbeat())
    async with aclosing(CohereAdapter().astream(_request())) as stream:
        assert "hello" in await stream.__anext__()
        await task
    assert session.released_by_loop
    assert session.acquired_on != [threading.get_ident()]
    assert session.response.closes == 1
    assert session.closed_on == session.acquired_on


@pytest.mark.asyncio
async def test_cancellation_during_cohere_setup_waits_for_worker_owned_cleanup(session):
    session.release.clear()
    stream = CohereAdapter().astream(_request())
    read = asyncio.create_task(stream.__anext__())
    try:
        assert await asyncio.to_thread(session.entered.wait, 2)
        read.cancel()
        await asyncio.sleep(0)
        read.cancel()
        await asyncio.sleep(0)
        assert not read.done()
        assert not session.closed_on
    finally:
        session.release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(read, timeout=2)
    assert session.response.closes == 1
    assert session.closed_on == session.acquired_on


@pytest.mark.asyncio
async def test_bridge_closes_distinct_iterator_on_partial_read():
    closed = threading.Event()

    class IterableSource:
        def __iter__(self):
            try:
                yield from ("one", "two", "three", "four")
            finally:
                closed.set()

    async with aclosing(streaming.wrap_sync_stream(IterableSource(), max_queue_size=1)) as stream:
        assert await stream.__anext__() == "one"
    assert closed.is_set()


@pytest.mark.asyncio
async def test_cohere_astream_propagates_typed_http_status_error(session):
    response = requests.Response()
    response.status_code = 429
    response._content = b'{"message":"too many requests"}'

    def fail_status():
        raise requests.HTTPError("429 Too Many Requests", response=response)

    session.response.raise_for_status = fail_status
    async with aclosing(CohereAdapter().astream(_request())) as stream:
        with pytest.raises(ChatRateLimitError):
            await stream.__anext__()
    assert session.response.closes == 1
    assert session.closed_on == session.acquired_on
