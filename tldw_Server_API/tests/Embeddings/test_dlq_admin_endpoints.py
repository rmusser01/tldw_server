import json

import pytest
from fastapi.testclient import TestClient
from loguru import logger

from tldw_Server_API.app.main import app


class FakeAsyncRedis:
    def __init__(self):
        self.streams = {}
        self.closed = False

    async def xrevrange(self, name, max, min, count=None):
        items = self.streams.get(name, [])
        # items stored as list[(id, fields)] oldest->newest
        res = list(reversed(items))
        if count is not None:
            res = res[:count]
        return res

    async def xrange(self, name, min, max, count=None):
        items = self.streams.get(name, [])
        filtered = [item for item in items if item[0] == min]
        if count is not None:
            filtered = filtered[:count]
        return filtered

    async def xadd(self, name, fields):
        arr = self.streams.setdefault(name, [])
        eid = f"{len(arr)+1}-0"
        arr.append((eid, dict(fields)))
        return eid

    async def xdel(self, name, *ids):
        arr = self.streams.get(name, [])
        keep = [(i, f) for (i, f) in arr if i not in ids]
        self.streams[name] = keep
        return len(arr) - len(keep)

    async def close(self):
        self.closed = True


class FailingListRedis:
    async def xrevrange(self, name, max, min, count=None):
        raise RuntimeError("redis password leaked")

    async def close(self):
        pass


class FailingRequeueRedis:
    async def xrange(self, name, min, max, count=None):
        raise RuntimeError("redis password leaked")

    async def close(self):
        pass


@pytest.mark.unit
def test_dlq_list_and_requeue(monkeypatch, admin_user):
    client = TestClient(app)
    client.cookies.set("csrf_token", "x")
    client.headers["X-CSRF-Token"] = "x"
    client.headers["Authorization"] = "Bearer key"

    # Patch redis client factory used by endpoints
    fake = FakeAsyncRedis()
    dlq_stream = "embeddings:embedding:dlq"
    entry_id = "1-0"
    fake.streams[dlq_stream] = [
        (entry_id, {
            "original_queue": "embeddings:embedding",
            "consumer_group": "embedding-group",
            "worker_id": "w1",
            "job_id": "job-123",
            "job_type": "embedding",
            "error": "boom",
            "retry_count": "3",
            "max_retries": "3",
            "failed_at": "2025-01-01T00:00:00Z",
            "payload": json.dumps({"job_id": "job-123"}),
        })
    ]

    import redis.asyncio as aioredis

    async def fake_from_url(url, decode_responses=True):
        return fake

    monkeypatch.setattr(aioredis, "from_url", fake_from_url)

    # List DLQ
    r1 = client.get("/api/v1/embeddings/dlq", params={"stage": "embedding", "count": 10})
    assert r1.status_code == 200
    data = r1.json()
    assert data["stream"] == dlq_stream
    assert data["count"] == 1
    assert data["items"][0]["job_id"] == "job-123"

    # Requeue the item
    r2 = client.post(
        "/api/v1/embeddings/dlq/requeue",
        json={"stage": "embedding", "entry_id": entry_id, "delete_from_dlq": True}
    )
    assert r2.status_code == 200
    # Verify it was moved to live stream
    live = fake.streams.get("embeddings:embedding", [])
    assert len(live) == 1
    # Verify DLQ deletion
    assert len(fake.streams.get(dlq_stream, [])) == 0

    # Cleanup handled by admin_user fixture


@pytest.mark.unit
def test_dlq_list_sanitizes_backend_failure(monkeypatch, admin_user):
    client = TestClient(app)
    client.cookies.set("csrf_token", "x")
    client.headers["X-CSRF-Token"] = "x"
    client.headers["Authorization"] = "Bearer key"

    import redis.asyncio as aioredis

    async def fake_from_url(url, decode_responses=True):
        return FailingListRedis()

    monkeypatch.setattr(aioredis, "from_url", fake_from_url)

    response = client.get("/api/v1/embeddings/dlq", params={"stage": "embedding"})

    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to list DLQ items"


@pytest.mark.unit
def test_dlq_requeue_sanitizes_backend_failure(monkeypatch, admin_user):
    client = TestClient(app)
    client.cookies.set("csrf_token", "x")
    client.headers["X-CSRF-Token"] = "x"
    client.headers["Authorization"] = "Bearer key"

    import redis.asyncio as aioredis

    async def fake_from_url(url, decode_responses=True):
        return FailingRequeueRedis()

    monkeypatch.setattr(aioredis, "from_url", fake_from_url)

    response = client.post(
        "/api/v1/embeddings/dlq/requeue",
        json={"stage": "embedding", "entry_id": "1-0", "delete_from_dlq": True},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to requeue DLQ item"


@pytest.mark.unit
@pytest.mark.parametrize("bulk", [False, True], ids=["single", "bulk"])
def test_dlq_requeue_sanitizes_schema_warning(
    monkeypatch: pytest.MonkeyPatch, admin_user: None, bulk: bool,
) -> None:
    """Keep safe retry context without leaking invalid input into logs or responses."""
    import redis.asyncio as aioredis

    client = TestClient(app)
    client.cookies.set("csrf_token", "x")
    client.headers["X-CSRF-Token"] = "x"
    client.headers["Authorization"] = "Bearer key"
    fake = FakeAsyncRedis()
    fake.streams["embeddings:embedding:dlq"] = [
        ("1-0", {"payload": json.dumps({
            "job_id": "job-123",
            "user_id": "42",
            "media_id": "secret-token-at-/private/config.json",
        })})
    ]

    async def fake_from_url(url, decode_responses=True):
        return fake

    monkeypatch.setattr(aioredis, "from_url", fake_from_url)
    request = {"stage": "embedding", "delete_from_dlq": True}
    request["entry_ids" if bulk else "entry_id"] = ["1-0"] if bulk else "1-0"
    messages = []
    sink_id = logger.add(messages.append, format="{message} {extra}")
    try:
        response = client.post(
            "/api/v1/embeddings/dlq/requeue" + ("/bulk" if bulk else ""),
            json=request,
        )
    finally:
        logger.remove(sink_id)

    assert response.status_code == 200
    result = response.json()["results"][0] if bulk else response.json()
    assert result["warning"] == "Payload schema validation failed"
    assert "secret-token" not in response.text
    assert len(fake.streams["embeddings:embedding"]) == 1
    assert fake.streams["embeddings:embedding:dlq"] == []
    assert fake.closed
    warnings = [
        message for message in messages
        if message.record["message"].startswith("DLQ payload schema validation failed:")
    ]
    assert len(warnings) == 1
    context = warnings[0].record["extra"]
    assert context["operation"] == ("dlq_requeue_bulk" if bulk else "dlq_requeue")
    assert context["stage"] == "embedding"
    assert context["stream"] == "embeddings:embedding:dlq"
    assert context["entry_id"] == "1-0"
    assert all("secret-token" not in message for message in messages)


@pytest.mark.asyncio
async def test_fallback_requeues_exact_entry(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.api.v1.API_Deps import Audit_DB_Deps
    from tldw_Server_API.app.api.v1.endpoints import embeddings_v5_production_enhanced as api
    from tldw_Server_API.app.api.v1.utils import embeddings_requests
    from tldw_Server_API.app.core.Infrastructure.redis_factory import InMemoryAsyncRedis

    cache = InMemoryAsyncRedis()
    monkeypatch.setattr(embeddings_requests, "_get_redis_client", AsyncMock(return_value=cache))
    monkeypatch.setattr(Audit_DB_Deps, "get_audit_service_for_user", AsyncMock(return_value=AsyncMock()))
    user = SimpleNamespace(id=1)
    stream = "embeddings:chunking:dlq"
    keep = await cache.xadd(stream, {"job_id": "stay"})
    move = await cache.xadd(stream, {"job_id": "move"})
    result = await api.requeue_dlq_item(api.DLQRequeueRequest(stage="chunking", entry_id=move), current_user=user)
    assert result["entry_id"] == move
    assert [entry for entry, _ in await cache.xrange(stream)] == [keep]
    assert [fields["job_id"] for _, fields in await cache.xrange("embeddings:chunking")] == ["move"]


@pytest.mark.asyncio
async def test_fallback_aggregates_all_worker_metrics(monkeypatch):
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.api.v1.endpoints import embeddings_v5_production_enhanced as api
    from tldw_Server_API.app.api.v1.utils import embeddings_requests
    from tldw_Server_API.app.core.Infrastructure.redis_factory import InMemoryAsyncRedis

    cache = InMemoryAsyncRedis()
    monkeypatch.setattr(embeddings_requests, "_get_redis_client", AsyncMock(return_value=cache))
    metrics = json.dumps({"worker_type": "chunking", "jobs_processed": 2, "jobs_failed": 1})
    for i in range(123):
        await cache.set(f"worker:metrics:{i}", metrics)
    stats = await api.get_dlq_stats(current_user=None)
    assert stats["stages"]["chunking"] == {"processed": 246, "failed": 123}
