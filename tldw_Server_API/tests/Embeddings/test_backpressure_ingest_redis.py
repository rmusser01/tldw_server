"""Ingest admission uses one lazy pool and only outstanding Redis Stream work."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, HTTPException, Request, Response
from redis.asyncio import Redis
from redis.asyncio.client import Pipeline

from tldw_Server_API.app.api.v1.API_Deps import backpressure as bp


@pytest.fixture
def admission(monkeypatch):
    app = FastAPI()
    request = Request({"type": "http", "app": app})
    user = SimpleNamespace(id=83)
    monkeypatch.setattr(bp, "is_single_user_profile_mode", lambda: False)
    monkeypatch.setattr(bp, "settings", {"INGEST_TENANT_RPS": 1})
    monkeypatch.setattr(bp, "time", SimpleNamespace(time=lambda: 1700000000))
    monkeypatch.setenv("EMBEDDINGS_PRIORITY_ENABLED", "false")

    async def check():
        response = Response()
        await bp.guard_backpressure_and_quota(request, response, user)
        return response.headers

    return app, check


@pytest.mark.asyncio
async def test_concurrent_first_use_and_restart(admission, monkeypatch):
    app, check = admission
    monkeypatch.setattr(bp, "settings", {"INGEST_TENANT_RPS": 0, "EMBEDDINGS_TENANT_RPS": 0})
    clients = []

    async def connect():
        await asyncio.sleep(0)
        client = Redis()
        clients.append(client)
        return client

    execute = AsyncMock(
        return_value=[
            [{"name": name + "-workers", "pending": 0, "lag": 0, "last-delivered-id": "0-0"}]
            for name in ("chunking", "embedding", "storage", "content")
        ]
    )
    close = AsyncMock()
    monkeypatch.setattr(bp, "_get_redis_client", connect)
    monkeypatch.setattr(bp, "ensure_async_client_closed", close)
    monkeypatch.setattr(Pipeline, "execute", execute)
    async with bp.ingest_redis_lifespan(app):
        assert not clients
        await asyncio.gather(check(), check())
        assert len(clients) == 1
        close.assert_not_awaited()
    close.assert_awaited_once_with(clients[0])
    async with bp.ingest_redis_lifespan(app):
        await check()
    assert len(clients) == close.await_count == 2
    assert execute.await_count == 3


def test_warm_ingest_batches_and_transactional_quota(admission, redis_client, monkeypatch):
    app, check = admission
    client = redis_client.client
    batches = []
    execute = Pipeline.execute

    async def trace(pipe, *args, **kwargs):
        batches.append((pipe.is_transaction, [command[0][0] for command in pipe.command_stack]))
        return await execute(pipe, *args, **kwargs)

    connect = AsyncMock(return_value=client)
    monkeypatch.setattr(bp, "_get_redis_client", connect)
    monkeypatch.setattr(Pipeline, "execute", trace)
    monkeypatch.setattr(bp, "ensure_async_client_closed", AsyncMock())

    async def exercise():
        async with bp.ingest_redis_lifespan(app):
            headers = await check()
            assert headers["X-RateLimit-Remaining"] == "0"
            with pytest.raises(HTTPException) as error:
                await check()
            assert error.value.status_code == 429
            assert error.value.headers == {"Retry-After": "1", "X-RateLimit-Limit": "1", "X-RateLimit-Remaining": "0"}
            key = "ingest:tenant:rps:83:1700000000"
            assert int(await client.get(key)) == 2
            assert 0 < await client.pttl(key) <= 2000

    redis_client.run(exercise())
    connect.assert_awaited_once()
    assert batches == [(False, ["XINFO GROUPS"] * 4), (True, ["INCRBY", "EXPIRE"])] * 2


@pytest.mark.parametrize("legacy", [True, False])
def test_pending_and_unread_block_until_ack_without_quota_charge(admission, redis_client, monkeypatch, legacy):
    _, check = admission
    client = redis_client.client
    run = redis_client.run
    monkeypatch.setattr(bp, "_get_redis_client", AsyncMock(return_value=client))
    monkeypatch.setattr(bp, "ensure_async_client_closed", AsyncMock())
    monkeypatch.setenv("EMBEDDINGS_PRIORITY_ENABLED", "true")
    monkeypatch.setenv("EMBEDDINGS_REDIS_STREAM_STORAGE", "items")
    monkeypatch.setenv("EMBEDDINGS_REDIS_GROUP_STORAGE", "writers")
    stream, group = "items:low", "writers"
    if legacy:
        execute = Pipeline.execute

        async def without_lag(pipe, *args, **kwargs):
            replies = await execute(pipe, *args, **kwargs)
            for rows in replies:
                if isinstance(rows, list):
                    for row in rows:
                        if isinstance(row, dict):
                            row.pop("lag", None)
            return replies

        monkeypatch.setattr(Pipeline, "execute", without_lag)

    def blocked():
        with pytest.raises(HTTPException) as error:
            run(check())
        assert error.value.status_code == 429
        assert error.value.headers == {"Retry-After": "60"}

    run(client.xadd(stream, {"v": "one"}, id="100-0"))
    blocked()
    run(client.xgroup_create(stream, group, id="0"))
    blocked()
    run(client.xreadgroup(group, "worker", {stream: ">"}))
    blocked()
    run(client.xack(stream, group, "100-0"))
    assert run(check())["X-RateLimit-Remaining"] == "0"
    assert run(client.xlen(stream)) == 1


@pytest.mark.asyncio
async def test_failed_connect_retries_and_quota_write_fails_closed(admission, monkeypatch):
    app, check = admission
    connect = AsyncMock(side_effect=[ConnectionError(), Redis()])
    monkeypatch.setattr(bp, "_get_redis_client", connect)
    monkeypatch.setattr(Pipeline, "execute", AsyncMock(side_effect=ConnectionError()))
    async with bp.ingest_redis_lifespan(app):
        monkeypatch.setattr(bp, "is_single_user_profile_mode", lambda: True)
        assert "X-RateLimit-Limit" not in await check()
        monkeypatch.setattr(bp, "is_single_user_profile_mode", lambda: False)
        with pytest.raises(HTTPException) as error:
            await check()
        assert error.value.status_code == 503
        assert error.value.headers == {"Retry-After": "1"}
        assert connect.await_count == 2


def test_depth_limit_follows_each_group_on_shared_stream(admission, redis_client, monkeypatch):
    _, check = admission
    client, run = redis_client.client, redis_client.run
    monkeypatch.setattr(bp, "_get_redis_client", AsyncMock(return_value=client))
    monkeypatch.setattr(bp, "ensure_async_client_closed", AsyncMock())
    monkeypatch.setattr(bp, "_bp_limits", lambda: (2, 300))
    for stage in ("STORAGE", "CONTENT"):
        monkeypatch.setenv(f"EMBEDDINGS_REDIS_STREAM_{stage}", "shared")
        monkeypatch.setenv(f"EMBEDDINGS_REDIS_GROUP_{stage}", stage)
        run(client.xgroup_create("shared", stage, id="0", mkstream=True))
    ids = [run(client.xadd("shared", {"i": i})) for i in range(2)]
    run(client.xreadgroup("STORAGE", "worker", {"shared": ">"}))
    run(client.xack("shared", "STORAGE", *ids))
    run(client.xreadgroup("CONTENT", "worker", {"shared": ">"}, count=1))
    with pytest.raises(HTTPException) as error:
        run(check())
    assert error.value.status_code == 429
    assert error.value.headers == {"Retry-After": "5"}
    run(client.xack("shared", "CONTENT", ids[0]))
    assert run(check())["X-RateLimit-Remaining"] == "0"


@pytest.mark.parametrize("identifier", [b"42-9", "42-9", None])
@pytest.mark.asyncio
async def test_legacy_stream_id_decoding(identifier):
    client = AsyncMock()
    client.xrevrange.return_value = [(identifier, {})]
    client.xrange.return_value = [(identifier, {})]
    if identifier is None:
        with pytest.raises(ValueError):
            await bp.ingest_pressure._legacy_suffix(client, "work", "0-0", 1)
    else:
        assert await bp.ingest_pressure._legacy_suffix(client, "work", "0-0", 1) == (1, "42-9")


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["pending", "age", "timeout", "legacy"])
async def test_partial_probe_preserves_admission_depth_without_charging_quota(admission, monkeypatch, failure):
    """A failed follow-up cannot erase work already counted by Redis."""
    from redis.exceptions import ResponseError
    from redis.exceptions import TimeoutError as RedisTimeout

    _, check = admission
    client = Redis()
    queues = SimpleNamespace(streams={"storage": "items"}, groups={"storage": "writers"})
    monkeypatch.setattr(bp.ingest_pressure, "load_queues", lambda: queues)
    monkeypatch.setattr(bp, "_get_redis_client", AsyncMock(return_value=client))
    monkeypatch.setattr(bp, "ensure_async_client_closed", AsyncMock())
    limit = 130 if failure == "legacy" else 3
    monkeypatch.setattr(bp, "_bp_limits", lambda: (limit, 300))
    state = {"name": "writers", "pending": 3, "lag": 0, "last-delivered-id": "1-0"}
    second = [ResponseError("pending unavailable")]
    if failure == "age":
        state.update(pending=0, lag=3)
        second = [ResponseError("age unavailable")]
    elif failure == "timeout":
        state.update(pending=1, lag=2)
        second = RedisTimeout()
    elif failure == "legacy":
        state.update(pending=1, lag=None)
        second = [{"pending": 1, "min": None}]
        monkeypatch.setattr(client, "xrevrange", AsyncMock(return_value=[("200-0", {})]))
        page = [(f"{index}-0", {}) for index in range(2, 130)]
        monkeypatch.setattr(client, "xrange", AsyncMock(side_effect=[page, RedisTimeout()]))
    execute = AsyncMock(side_effect=[[[state]], second, [1, True]])
    monkeypatch.setattr(Pipeline, "execute", execute)
    with pytest.raises(HTTPException) as error:
        await check()
    assert error.value.status_code == 429
    assert error.value.detail == "Backpressure: queue overload"
    assert execute.await_count == 2


@pytest.mark.asyncio
async def test_nested_lifespan_restores_previous_hook_and_cancels_inflight_connect(admission, monkeypatch):
    app, check = admission
    started = asyncio.Event()
    release = asyncio.Event()
    created: list[Redis] = []

    async def slow_connect():
        started.set()
        await release.wait()
        client = Redis()
        created.append(client)
        return client

    close = AsyncMock()
    monkeypatch.setattr(bp, "_get_redis_client", slow_connect)
    monkeypatch.setattr(bp, "ensure_async_client_closed", close)

    async def sentinel():
        return Redis()

    app.state.ingest_redis_client = sentinel
    async with bp.ingest_redis_lifespan(app):
        assert app.state.ingest_redis_client is not sentinel
        task = asyncio.create_task(check())
        await started.wait()
    assert app.state.ingest_redis_client is sentinel
    release.set()
    with pytest.raises(HTTPException) as error:
        await task
    assert error.value.status_code == 503
    if created:
        close.assert_awaited_once_with(created[0])


@pytest.mark.asyncio
async def test_malformed_group_row_is_isolated_and_string_lag_is_coerced(monkeypatch):
    client = Redis()
    queues = SimpleNamespace(
        streams={"chunking": "bad_stream", "storage": "good_stream"},
        groups={"chunking": "g1", "storage": "g2"},
    )
    monkeypatch.setattr(bp.ingest_pressure, "load_queues", lambda: queues)
    execute = AsyncMock(
        side_effect=[
            [
                [{"name": "g1", "pending": "not-an-int", "lag": 1, "last-delivered-id": "1-0"}],
                [{"name": "g2", "pending": 0, "lag": "4", "last-delivered-id": "1-0"}],
            ],
            [[("2000-0", {})]],
        ]
    )
    monkeypatch.setattr(Pipeline, "execute", execute)
    depth, age = await bp.ingest_pressure.orchestrator_depth_and_age(client, stop_at=10)
    assert depth == 4
    assert age > 0
