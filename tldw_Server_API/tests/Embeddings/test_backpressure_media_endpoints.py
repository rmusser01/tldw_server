from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from redis.asyncio import Redis
from redis.asyncio.client import Pipeline

from tldw_Server_API.app.api.v1.API_Deps import backpressure
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import get_request_user
from tldw_Server_API.app.main import app


def _override_user():
    async def _f():
        from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User

        return User(id=1, username="admin", email="a@x", is_active=True, is_admin=True)

    return _f


@pytest.mark.unit
def test_backpressure_blocks_paper_arxiv_ingest(monkeypatch):
    """An old, unread delivery must block the route before the arXiv fetch."""
    monkeypatch.setitem(app.dependency_overrides, get_request_user, _override_user())
    monkeypatch.setenv("EMB_BACKPRESSURE_MAX_AGE_SECONDS", "0.1")
    monkeypatch.setenv("EMBEDDINGS_PRIORITY_ENABLED", "false")
    monkeypatch.setattr(backpressure, "_get_redis_client", AsyncMock(return_value=Redis()))
    queues = backpressure.ingest_pressure.load_queues()
    groups = [[{"name": group, "pending": 0, "lag": 1, "last-delivered-id": "0-0"}] for group in queues.groups.values()]
    oldest = [[("1000-0", {})] for _ in groups]
    execute = AsyncMock(side_effect=[groups, oldest])
    monkeypatch.setattr(Pipeline, "execute", execute)
    client = TestClient(app)
    response = client.post("/api/v1/paper-search/arxiv/ingest", params={"arxiv_id": "1706.03762"})
    assert response.status_code == 429
    assert response.headers["Retry-After"] == "60"
    assert execute.await_count == 2
