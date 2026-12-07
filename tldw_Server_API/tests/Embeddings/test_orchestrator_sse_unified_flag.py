"""
Integration test (function-level) for embeddings orchestrator SSE behind STREAMS_UNIFIED, using
direct endpoint invocation to avoid event-loop conflicts with the Redis harness.
"""

import asyncio
import os
import json
import pytest


def test_embeddings_orchestrator_events_unified_sse(redis_client, monkeypatch):


     # Enable unified streams
    os.environ["STREAMS_UNIFIED"] = "1"
    os.environ["STREAM_HEARTBEAT_MODE"] = "data"
    try:
        # Patch Redis factory to use the provided test redis instance
        import redis.asyncio as aioredis  # type: ignore

        async def fake_from_url(url, decode_responses=True):
            return redis_client.client

        monkeypatch.setattr(aioredis, "from_url", fake_from_url)

        # Seed one entry so snapshot has non-empty queues
        redis_client.run(redis_client.client.xadd("embeddings:embedding", {"seq": "0"}))

        # Call endpoint directly and consume one SSE chunk
        from tldw_Server_API.app.api.v1.endpoints.embeddings_v5_production_enhanced import orchestrator_events
        from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User

        admin = User(id=1, username="admin", email="a@x", is_active=True, is_admin=True)

        async def _collect_until_data():
            resp = await orchestrator_events(_current_user=admin)
            agen = resp.body_iterator
            acc = []
            saw_event = False
            obj = None
            try:
                for _ in range(10):
                    try:
                        ln = await agen.__anext__()
                    except StopAsyncIteration:
                        break
                    if not ln:
                        continue
                    acc.append(ln)
                    low = ln.lower()
                    if low.startswith("event: ") and "summary" in low:
                        saw_event = True
                    if ln.startswith("data: "):
                        try:
                            obj = json.loads(ln[6:])
                            break
                        except Exception:
                            continue
            finally:
                try:
                    await agen.aclose()
                except Exception:
                    _ = None
            return saw_event, obj, "".join(acc)

        saw_event, obj, dump = redis_client.run(_collect_until_data())
        assert saw_event is True, f"event line not observed in stream: {dump!r}"
        assert obj is not None, f"data line not observed/parsed in stream: {dump!r}"
        assert isinstance(obj, dict) and "queues" in obj and "stages" in obj
    finally:
        os.environ.pop("STREAMS_UNIFIED", None)
        os.environ.pop("STREAM_HEARTBEAT_MODE", None)


@pytest.mark.asyncio
async def test_embeddings_orchestrator_events_unified_normal_close_cancels_producer(monkeypatch) -> None:
    os.environ["STREAMS_UNIFIED"] = "1"

    try:
        from tldw_Server_API.app.api.v1.endpoints import embeddings_v5_production_enhanced as endpoint
        import tldw_Server_API.app.api.v1.utils.embeddings_requests as emb_requests
        from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User

        created_tasks: list[asyncio.Task] = []
        snapshots: list[int] = []
        snapshot_built = asyncio.Event()

        class _FakeSSEStream:
            def __init__(self, **_kwargs):
                pass

            async def send_event(self, _event, _payload):
                return None

            async def error(self, *_args, **_kwargs):
                return None

            async def iter_sse(self):
                # Close only after the producer has built a snapshot, so the stream ends because
                # the producer ran, not because nothing ever started.
                await asyncio.wait_for(snapshot_built.wait(), timeout=1.0)
                if False:
                    yield ""
                return

        async def _fake_get_redis_client():
            return object()

        async def _fake_build_snapshot(_client):
            snapshots.append(1)
            snapshot_built.set()
            return {"queues": {}, "stages": {}, "flags": {}, "ts": "now"}

        async def _fake_close(_client):
            return None

        real_create_task = asyncio.create_task

        def _tracked_create_task(coro):
            task = real_create_task(coro)
            created_tasks.append(task)
            return task

        monkeypatch.setattr("tldw_Server_API.app.core.Streaming.streams.SSEStream", _FakeSSEStream)
        monkeypatch.setattr(emb_requests, "_get_redis_client", _fake_get_redis_client)
        monkeypatch.setattr(emb_requests, "_build_orchestrator_snapshot", _fake_build_snapshot)
        monkeypatch.setattr("tldw_Server_API.app.core.Infrastructure.redis_factory.ensure_async_client_closed", _fake_close)
        monkeypatch.setattr(endpoint.asyncio, "create_task", _tracked_create_task)

        admin = User(id=1, username="admin", email="a@x", is_active=True, is_admin=True)
        response = await endpoint.orchestrator_events(_current_user=admin)
        iterator = response.body_iterator

        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(iterator.__anext__(), timeout=2.0)

        assert len(snapshots) == 1
        assert len(created_tasks) == 1
        assert created_tasks[0].cancelled()
    finally:
        os.environ.pop("STREAMS_UNIFIED", None)
