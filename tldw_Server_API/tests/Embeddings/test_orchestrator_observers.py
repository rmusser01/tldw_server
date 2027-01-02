"""Backend reads, isolation and teardown of concurrent orchestrator observers."""

import asyncio
import json
from contextlib import AsyncExitStack, aclosing
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.api.v1.endpoints import embeddings_v5_production_enhanced as endpoint
from tldw_Server_API.app.api.v1.utils import embeddings_requests
from tldw_Server_API.tests.Embeddings.fakes import FakeAsyncRedisSummary

pytestmark = pytest.mark.asyncio


class Backend(FakeAsyncRedisSummary):
    """Redis may return more keys than the SCAN count hint."""

    def __init__(self):
        super().__init__()
        self._metrics = [{"worker_type": "embedding", "jobs_processed": 2}] * 310
        self.scans = 0
        self.batches = []
        self.individual = 0
        self.started = asyncio.Event()
        self.ready = asyncio.Event()
        self.ready.set()
        self.unavailable = False

    async def scan(self, *args, **kwargs):
        self.scans += 1
        self.started.set()
        await self.ready.wait()
        await asyncio.sleep(0)
        return await super().scan(*args, **kwargs)

    async def mget(self, keys):
        self.batches.append(len(keys))
        return [await FakeAsyncRedisSummary.get(self, key) for key in keys]

    async def get(self, key):
        if key.startswith("worker:metrics:"):
            self.individual += 1
        elif self.unavailable:
            raise ValueError("private details")
        return await super().get(key)


@pytest.fixture
async def observers(monkeypatch):
    backend = Backend()
    monkeypatch.setenv("EMBEDDINGS_PRIORITY_ENABLED", "0")

    async def acquire():
        return backend

    monkeypatch.setattr(embeddings_requests, "_get_redis_client", acquire)
    async with AsyncExitStack() as resources:

        async def subscribe(user_id=1):
            response = await endpoint.orchestrator_events(SimpleNamespace(id=user_id))
            return await resources.enter_async_context(aclosing(response.body_iterator))

        yield backend, subscribe


async def _payload(body):
    async with asyncio.timeout(2):
        async for frame in body:
            for line in frame.splitlines():
                if line.startswith("data: "):
                    return json.loads(line[6:])
    raise AssertionError("missing summary or error")


@pytest.mark.parametrize("mode", ["0", "1"])
async def test_simultaneous_observers_and_late_joiner_share_until_last_close(observers, monkeypatch, mode):
    backend, subscribe = observers
    monkeypatch.setenv("STREAMS_UNIFIED", mode)
    bodies = [await subscribe() for _ in range(5)]
    samples = await asyncio.gather(*map(_payload, bodies))
    assert backend.scans == 1
    assert samples[0]["stages"]["embedding"]["processed"] == 620
    assert all(sample == samples[0] for sample in samples)
    await bodies.pop().aclose()
    late = await subscribe()
    assert await _payload(late) == samples[0]
    assert backend.scans == 1
    for body in [*bodies, late]:
        await body.aclose()
    backend._kv["embeddings:stage:embedding:paused"] = "1"
    assert (await _payload(await subscribe()))["flags"]["embedding"]["paused"]
    assert backend.scans == 2


async def test_oversized_scan_page_is_capped_and_metadata_is_batched(observers, monkeypatch):
    backend, _ = observers
    monkeypatch.setattr(embeddings_requests, "ORCH_SCAN_MAX_KEYS", 203)
    sample = await embeddings_requests._build_orchestrator_snapshot(backend)
    assert sample["stages"]["embedding"]["processed"] == 406
    assert backend.individual == 0
    assert sum(backend.batches) == 203
    assert max(backend.batches) <= 100


async def test_poll_owner_priority_and_backend_are_independent(observers, monkeypatch):
    backend, subscribe = observers
    first = await _payload(await subscribe())
    backend._kv["embeddings:stage:embedding:drain"] = "1"
    poll = await endpoint.orchestrator_summary(SimpleNamespace(id=1))
    assert poll["flags"]["embedding"]["drain"]
    assert (await _payload(await subscribe(2)))["flags"]["embedding"]["drain"]
    assert await _payload(await subscribe()) == first
    monkeypatch.setenv("EMBEDDINGS_PRIORITY_ENABLED", "1")
    backend._queues["embeddings:embedding:high"] = 9
    assert (await _payload(await subscribe()))["priority"]["embedding"]["high"] == 9

    async def other():
        return Backend()

    monkeypatch.setattr(embeddings_requests, "_get_redis_client", other)
    assert (await _payload(await subscribe()))["priority"]["embedding"]["high"] == 0


@pytest.mark.parametrize("mode", ["0", "1"])
async def test_transient_failure_is_shared_and_sanitized(observers, monkeypatch, mode):
    backend, subscribe = observers
    monkeypatch.setenv("STREAMS_UNIFIED", mode)
    backend.unavailable = True
    frames = await asyncio.gather(_payload(await subscribe()), _payload(await subscribe()))
    assert backend.scans == 1
    assert frames[0] == frames[1]
    assert "error" in frames[0] and "private details" not in str(frames[0])


async def test_cancelling_a_waiter_does_not_interrupt_a_pending_sample(observers, monkeypatch):
    backend, subscribe = observers
    monkeypatch.setenv("STREAMS_UNIFIED", "1")
    backend.ready.clear()
    owner = asyncio.create_task(_payload(await subscribe()))
    await asyncio.wait_for(backend.started.wait(), 2)
    waiter = asyncio.create_task(_payload(await subscribe()))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    backend.ready.set()
    assert (await owner)["stages"]["embedding"]["processed"] == 620
    assert backend.scans == 1


async def test_expiry_refreshes_once_and_replaces_failed_sample(observers, monkeypatch):
    backend, subscribe = observers
    monkeypatch.setenv("STREAMS_UNIFIED", "0")
    loop = asyncio.get_running_loop()
    clock = loop.time
    bodies = [await subscribe(), await subscribe()]
    first = await asyncio.gather(*map(_payload, bodies))
    assert first[0] == first[1]
    backend.unavailable = True
    monkeypatch.setattr(loop, "time", lambda: clock() + 6)
    failed = await asyncio.gather(*map(_payload, bodies))
    assert "error" in failed[0] and failed[0] == failed[1]
    backend.unavailable = False
    backend._kv["embeddings:stage:embedding:paused"] = "true"
    monkeypatch.setattr(loop, "time", lambda: clock() + 12)
    recovered = await asyncio.gather(*map(_payload, bodies))
    assert recovered[0] == recovered[1]
    assert recovered[0]["flags"]["embedding"]["paused"]
    assert recovered[0]["ts"] > first[0]["ts"]
    assert backend.scans == 3


async def test_distinct_redis_connections_share_only_within_one_tenant(redis_client, monkeypatch):
    monkeypatch.setenv("STREAMS_UNIFIED", "0")
    async with AsyncExitStack() as resources:

        async def observe(tenant):
            user = SimpleNamespace(id=2, tenant_id=tenant)
            response = await endpoint.orchestrator_events(user)
            body = await resources.enter_async_context(aclosing(response.body_iterator))
            return await _payload(body)

        first = await observe("a")
        assert await observe("a") == first
        assert (await observe("b"))["ts"] > first["ts"]


async def test_sparse_scans_have_a_finite_page_budget(observers, monkeypatch):
    backend, _ = observers
    monkeypatch.setattr(embeddings_requests, "ORCH_SCAN_MAX_KEYS", 3)

    async def sparse(cursor, **kwargs):
        backend.scans += 1
        return ((cursor + 1) % 20, [])

    monkeypatch.setattr(backend, "scan", sparse)
    sample = await embeddings_requests._build_orchestrator_snapshot(backend)
    assert sample["stages"]["embedding"]["processed"] == 0
    assert backend.scans == 3


@pytest.mark.parametrize("kind", ["pool", "connection", "provider", "no_host", "tcp"])
async def test_only_known_redis_backends_share_across_pools(kind, monkeypatch):
    from redis import asyncio as redis

    class CustomPool(redis.ConnectionPool):
        pass

    class CustomConnection(redis.Connection):
        pass

    async def acquire():
        options: dict[str, object] = {"host": "example.invalid"} if kind != "no_host" else {}
        if kind == "provider":
            options["credential_provider"] = object()
        if kind == "connection":
            options["connection_class"] = CustomConnection
        pool = CustomPool if kind == "pool" else redis.ConnectionPool
        return redis.Redis(connection_pool=pool(**options))

    async def snapshot(client):
        return {"backend": id(client.connection_pool)}

    monkeypatch.setenv("STREAMS_UNIFIED", "0")
    monkeypatch.setattr(embeddings_requests, "_get_redis_client", acquire)
    monkeypatch.setattr(embeddings_requests, "_build_orchestrator_snapshot", snapshot)
    user = SimpleNamespace(id=2)
    async with AsyncExitStack() as resources:

        async def observe():
            response = await endpoint.orchestrator_events(user)
            body = await resources.enter_async_context(aclosing(response.body_iterator))
            return await _payload(body)

        first, second = await observe(), await observe()
        assert (first == second) is (kind == "tcp")
