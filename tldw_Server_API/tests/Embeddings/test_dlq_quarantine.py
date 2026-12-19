import json

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.Infrastructure.redis_factory import InMemoryAsyncRedis
from tldw_Server_API.app.main import app


class _FakeAsyncRedis(InMemoryAsyncRedis):
    """Exercise the application adapter with deterministic preloaded stream IDs."""

    def __init__(self) -> None:
        super().__init__()
        self.streams = self._core._streams
        self.closed = False

    async def close(self) -> None:
        self.closed = True
        await super().close()


@pytest.mark.unit
def test_dlq_quarantine_blocks_requeue_then_approve(monkeypatch, admin_user):
    client = TestClient(app)
    client.cookies.set("csrf_token", "x")
    client.headers["X-CSRF-Token"] = "x"
    client.headers["Authorization"] = "Bearer key"

    import redis.asyncio as aioredis
    fake = _FakeAsyncRedis()
    dlq_stream = "embeddings:embedding:dlq"
    entry_id = "1-0"
    # Add a DLQ entry with default fields (dlq_state optional)
    fake.streams[dlq_stream] = [
        (entry_id, {
            "original_queue": "embeddings:embedding",
            "consumer_group": "embedding-group",
            "worker_id": "w1",
            "job_id": "job-abc",
            "job_type": "embedding",
            "error": "boom",
            "retry_count": "3",
            "max_retries": "3",
            "failed_at": "2025-01-01T00:00:00Z",
            "payload": json.dumps({"job_id": "job-abc"}),
        })
    ]

    async def fake_from_url(url, decode_responses=True):
        return fake

    monkeypatch.setattr(aioredis, "from_url", fake_from_url)

    # Put state to quarantined via API
    r1 = client.post("/api/v1/embeddings/dlq/state", json={
        "stage": "embedding",
        "entry_id": entry_id,
        "state": "quarantined"
    })
    assert r1.status_code == 200

    # Requeue should be blocked
    r2 = client.post("/api/v1/embeddings/dlq/requeue", json={"stage": "embedding", "entry_id": entry_id, "delete_from_dlq": False})
    assert r2.status_code == 400

    # Approve with operator note
    r3 = client.post("/api/v1/embeddings/dlq/state", json={
        "stage": "embedding",
        "entry_id": entry_id,
        "state": "approved_for_requeue",
        "operator_note": "OK after fix"
    })
    assert r3.status_code == 200

    # Requeue should succeed now
    r4 = client.post("/api/v1/embeddings/dlq/requeue", json={"stage": "embedding", "entry_id": entry_id, "delete_from_dlq": True})
    assert r4.status_code == 200
    # Ensure moved to live stream
    live = fake.streams.get("embeddings:embedding", [])
    assert len(live) == 1

    # Cleanup handled by admin_user fixture
