"""Redis stream and key enumeration contracts used by the local fallback's callers."""
from __future__ import annotations

import asyncio
import contextlib
import inspect
from unittest.mock import patch

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Infrastructure.redis_factory import InMemoryAsyncRedis, InMemorySyncRedis


async def command(client, name, *args, **kwargs):
    result = getattr(client, name)(*args, **kwargs)
    return await result if inspect.isawaitable(result) else result


@pytest.mark.asyncio
@pytest.mark.parametrize("factory", [InMemoryAsyncRedis, InMemorySyncRedis])
async def test_stream_ranges_use_both_numeric_id_components(factory, monkeypatch):
    client = factory()
    milliseconds = [99] * 12 + [100]
    clock = iter(ms / 1000 for ms in milliseconds)
    monkeypatch.setattr(client._core, "_now", lambda: next(clock))
    ids = [await command(client, "xadd", "dlq", {"i": i}) for i in range(len(milliseconds))]

    async def select(reverse, low, high, count=None):
        name, bounds = ("xrevrange", (high, low)) if reverse else ("xrange", (low, high))
        return [key for key, _ in await command(client, name, "dlq", *bounds, count=count)]

    for low, high, expected in [
        (ids[1], ids[1], ids[1:2]),
        (ids[8], ids[-1], ids[8:]),
        ("(" + ids[8], "(" + ids[-1], ids[9:-1]),
        ("99", "99", ids[:-1]),
        ("-", "+", ids),
        (ids[1], ids[0], []),
    ]:
        for reverse in [False, True]:
            ordered = list(reversed(expected)) if reverse else expected
            assert await select(reverse, low, high) == ordered
            assert await select(reverse, low, high, 2) == ordered[:2]


@given(
    ticks=st.lists(st.integers(0, 1000), min_size=1, max_size=35),
    first=st.integers(0, 34),
    last=st.integers(0, 34),
)
def test_bounded_ranges_follow_insertion_order_across_arbitrary_clock_changes(ticks, first, last):
    client = InMemorySyncRedis()
    with patch.object(client._core, "_now", side_effect=[tick / 1000 for tick in ticks]):
        ids = [client.xadd("stream", {"n": i}) for i in range(len(ticks))]
    lo, hi = first % len(ids), last % len(ids)
    expected = ids[lo:hi + 1]
    assert [key for key, _ in client.xrange("stream", ids[lo], ids[hi])] == expected
    assert [key for key, _ in client.xrevrange("stream", ids[hi], ids[lo])] == list(reversed(expected))


@pytest.mark.asyncio
@pytest.mark.parametrize("factory", [InMemoryAsyncRedis, InMemorySyncRedis])
@pytest.mark.parametrize("delete_pages", [False, True])
async def test_scan_covers_matching_keys_even_when_pages_are_deleted(factory, delete_pages):
    client = factory()
    expected = {f"cache:{i}" for i in range(499)} | {"cache:hash", "cache:stream"}
    for i in range(499):
        await command(client, "set", f"cache:{i}", i)
    await command(client, "hset", "cache:hash", {"field": "value"})
    await command(client, "xadd", "cache:stream", {"field": "value"})
    await command(client, "set", "CACHE:untouched", "different case")
    await command(client, "set", "other", "untouched")
    cursor = 0
    seen = set()
    while True:
        cursor, page = await command(client, "scan", cursor, match="cache:*", count=500)
        seen.update(page)
        if delete_pages and page:
            await command(client, "delete", *page)
        if not cursor:
            break
    assert seen == expected
    assert await command(client, "scan", 0, match="missing:*", count=1000) == (0, [])
    assert await command(client, "scan", 0, match="other", count=1000) == (0, ["other"])
    assert await command(client, "scan", 0, match="", count=1000) == (0, [])
    if delete_pages:
        assert await command(client, "dbsize") == 2


def test_media_invalidation_removes_all_501_fallback_keys():
    from tldw_Server_API.app.api.v1.utils.cache import invalidate_media_cache

    client = InMemorySyncRedis()
    for i in range(501):
        client.set(f"cache:/api/v1/media/42:{i}", "stale")
    client.set("cache:/api/v1/media/420:keep", "current")
    invalidate_media_cache(42, client=client)
    assert client.keys("*") == ["cache:/api/v1/media/420:keep"]


@pytest.mark.asyncio
async def test_blocking_read_wakes_and_cancelled_reader_does_not_claim_messages():
    client = InMemoryAsyncRedis()
    await client.xgroup_create("stream", "group")
    await client.xgroup_create("other", "group")

    async def read():
        return await client.xreadgroup("group", "consumer", {"stream": ">", "other": ">"}, block=0)

    abandoned = asyncio.create_task(read())
    await asyncio.sleep(0)
    assert not abandoned.done()
    abandoned.cancel()
    with pytest.raises(asyncio.CancelledError):
        await abandoned
    reader = asyncio.create_task(read())
    await asyncio.sleep(0)
    assert not reader.done()
    await client.xadd("unrelated", {"x": 0})
    await asyncio.sleep(0)
    assert not reader.done()
    entry = await asyncio.to_thread(lambda: asyncio.run(client.xadd("other", {"x": 1})))
    assert await asyncio.wait_for(reader, 1) == [("other", [(entry, {"x": "1"})])]


@pytest.mark.asyncio
async def test_empty_blocking_read_times_out_and_pending_history_is_immediate():
    client = InMemoryAsyncRedis()
    await client.xgroup_create("stream", "group")
    loop = asyncio.get_running_loop()
    start = loop.time()
    assert await asyncio.wait_for(client.xreadgroup("group", "consumer", {"stream": ">"}, block=30), 1) == []
    assert loop.time() - start >= 0.025
    assert await asyncio.wait_for(client.xreadgroup("group", "consumer", {"stream": "0"}, block=0), 1) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("factory", [InMemoryAsyncRedis, InMemorySyncRedis])
async def test_ids_remain_ordered_after_last_entry_is_deleted_and_clock_moves_back(factory, monkeypatch):
    client = factory()
    clock = iter([0.2, 0.1])
    monkeypatch.setattr(client._core, "_now", lambda: next(clock))
    first = await command(client, "xadd", "stream", {"i": 1})
    await command(client, "xdel", "stream", first)
    later = await command(client, "xadd", "stream", {"i": 2})
    assert tuple(map(int, later.split("-"))) > tuple(map(int, first.split("-")))
    assert await command(client, "xrange", "stream", "(" + first, "+") == [(later, {"i": "2"})]


def test_cached_client_releases_cancelled_readers_before_their_loop_closes():
    client = InMemoryAsyncRedis()

    async def cancel_reader():
        await client.xgroup_create("stream", "group")
        read = asyncio.create_task(client.xreadgroup("group", "c", {"stream": ">"}, block=0))
        await asyncio.sleep(0)
        assert not read.done()
        read.cancel()
        with pytest.raises(asyncio.CancelledError):
            await read

    asyncio.run(cancel_reader())
    # Reusing the factory's same client from another loop must not signal a closed loop.
    asyncio.run(client.xadd("stream", {"new": "data"}))


@pytest.mark.asyncio
async def test_two_waiting_consumers_in_one_group_deliver_each_message_once():
    client = InMemoryAsyncRedis()
    await client.xgroup_create("stream", "group")
    reads = [
        asyncio.create_task(client.xreadgroup("group", who, {"stream": ">"}, count=1, block=0))
        for who in ("one", "two")
    ]
    try:
        await asyncio.sleep(0)
        first = await client.xadd("stream", {"n": 1})
        done, pending = await asyncio.wait(reads, timeout=1, return_when=asyncio.FIRST_COMPLETED)
        assert len(done) == len(pending) == 1
        second = await client.xadd("stream", {"n": 2})
        results = await asyncio.wait_for(asyncio.gather(*reads), 1)
        assert {response[0][1][0][0] for response in results} == {first, second}
    finally:
        for read in reads:
            read.cancel()
        await asyncio.gather(*reads, return_exceptions=True)


def test_xadd_discards_closed_loop_waiter_and_wakes_live_waiter():
    client = InMemoryAsyncRedis()

    stale_loop = asyncio.new_event_loop()
    try:
        stale_loop.run_until_complete(client.xgroup_create("stream", "group"))
        stale_task = stale_loop.create_task(client.xreadgroup("group", "stale", {"stream": ">"}, block=0))
        stale_loop.run_until_complete(asyncio.sleep(0))
        assert not stale_task.done()
        stale_task._log_destroy_pending = False
    finally:
        stale_loop.close()

    async def deliver_to_live_reader():
        live_reader = asyncio.create_task(client.xreadgroup("group", "live", {"stream": ">"}, block=0))
        try:
            await asyncio.sleep(0)
            assert not live_reader.done()
            assert len(client._stream_waiters) == 2
            entry_id = await client.xadd("stream", {"msg": "ok"})
            assert await asyncio.wait_for(live_reader, 1) == [("stream", [(entry_id, {"msg": "ok"})])]
            assert client._stream_waiters == {}
        finally:
            if not live_reader.done():
                live_reader.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await live_reader

    asyncio.run(deliver_to_live_reader())


@pytest.mark.asyncio
async def test_idle_stage_workers_allow_heartbeat_and_shutdown(monkeypatch):
    from collections import Counter

    from tldw_Server_API.app.core.Embeddings.services import redis_worker
    from tldw_Server_API.app.core.Infrastructure import redis_factory

    monkeypatch.setenv("EMBEDDINGS_REDIS_ALLOW_STUB", "true")
    monkeypatch.setattr(redis_factory, "aioredis", None)
    monkeypatch.setattr(redis_factory, "_ASYNC_STUB_CACHE", {})
    polls = Counter()
    intervals = []
    stop = asyncio.Event()
    original = redis_factory.InMemoryAsyncRedis.xreadgroup

    async def observe_read(client, group, worker_id, **kwargs):
        polls[worker_id] += 1
        intervals.append(kwargs["block"])
        # Bound the baseline busy loop so the regression reports a failure on old code.
        if polls[worker_id] > 8:
            stop.set()
            return []
        return await original(client, group, worker_id, **kwargs)

    monkeypatch.setattr(redis_factory.InMemoryAsyncRedis, "xreadgroup", observe_read)
    monkeypatch.setenv("EMBEDDINGS_REDIS_POLL_INTERVAL_MS", "25")
    tasks = [asyncio.create_task(redis_worker._worker_loop(stage, stage, stop)) for stage in ("chunking", "embedding")]
    try:
        await asyncio.sleep(0)
        assert set(polls) == {"chunking", "embedding"}
        assert not stop.is_set()
        await asyncio.sleep(0.055)
        stop.set()
        await asyncio.wait_for(asyncio.gather(*tasks), 1)
        assert all(1 <= n <= 6 for n in polls.values())
        assert set(intervals) == {25}
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
