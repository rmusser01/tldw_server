"""Resource ownership through the public vector-store routes and adapter setup."""

import asyncio
import sys
import threading
from configparser import ConfigParser
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import vector_stores_openai as routes
from tldw_Server_API.app.core import config as app_config
from tldw_Server_API.app.core.Embeddings import vector_store_meta_db
from tldw_Server_API.app.core.RAG.rag_service.vector_stores import chromadb_adapter
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.base import VectorStoreConfig, VectorStoreType
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.pgvector_adapter import PGVectorAdapter

pytestmark = [pytest.mark.asyncio, pytest.mark.unit]


@pytest.fixture
def resources(monkeypatch):
    """Use real initialization and close methods with counted driver handles."""
    handles = []

    def opened(*args, **kwargs):
        handle = SimpleNamespace(options=kwargs, close=Mock())
        handles.append(handle)
        return handle

    monkeypatch.setitem(sys.modules, "psycopg", SimpleNamespace(connect=opened))
    monkeypatch.setitem(sys.modules, "psycopg_pool", SimpleNamespace(ConnectionPool=opened))
    monkeypatch.setattr(PGVectorAdapter, "_register_vector_support", AsyncMock())
    monkeypatch.setattr(PGVectorAdapter, "_exec", AsyncMock())
    monkeypatch.setitem(routes.settings, "RAG", {"vector_store_type": "pgvector", "pgvector": {"pool_size": 3}})
    return handles


@pytest.fixture
def app(monkeypatch):
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.get_request_user] = lambda: SimpleNamespace(id=42)
    monkeypatch.setattr(vector_store_meta_db, "init_meta_db", lambda uid: None)
    monkeypatch.setattr(
        vector_store_meta_db, "list_stores", lambda uid: [{"id": "existing", "name": "stored", "created_at": 1}]
    )
    monkeypatch.setattr(PGVectorAdapter, "get_collection_stats", AsyncMock(return_value={"count": 0}))
    monkeypatch.setattr(PGVectorAdapter, "list_collections", AsyncMock(return_value=["existing", "other"]))
    monkeypatch.setattr(PGVectorAdapter, "upsert_vectors", AsyncMock())
    return app


async def test_list_reuses_one_configured_pool_only_within_request(app, resources, monkeypatch):
    parser = ConfigParser(interpolation=None)
    parser["RAG"] = {"vector_store_type": "pgvector", "pgvector_pool_size": "3"}
    monkeypatch.setattr(app_config, "load_comprehensive_config", lambda: parser)
    monkeypatch.setitem(routes.settings, "RAG", app_config.load_and_log_configs()["RAG"])
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        for count in range(1, 5):
            response = await client.get("/vector_stores")
            assert [row["id"] for row in response.json()["data"]] == ["existing", "other"]
            assert len(resources) == count
            assert resources[-1].options["max_size"] == 3
            assert all(handle.close.call_count == 1 for handle in resources)


async def test_upsert_releases_both_dimensions_and_validation_errors(app, resources, monkeypatch):
    monkeypatch.setitem(routes._STORE_DIMENSIONS, "test_dim", 1536)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        for count in range(1, 4):
            response = await client.post("/vector_stores/test_dim/vectors", json={"records": [{"values": [0.2, 0.7]}]})
            assert response.status_code == 200, response.text
            assert len(resources) == count * 2
            assert all(handle.close.call_count == 1 for handle in resources)
        response = await client.post("/vector_stores/test_dim/vectors", json={"records": [{}]})
        assert response.status_code == 400
        assert len(resources) == 7
        resources[-1].close.assert_called_once_with()


async def test_upsert_cancelled_after_checkout(app, resources, monkeypatch):
    started = asyncio.Event()

    async def blocked(*args, **kwargs):
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(PGVectorAdapter, "upsert_vectors", blocked)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        request = asyncio.create_task(client.post("/vector_stores/store/vectors", json={"records": [{"values": [1]}]}))
        await asyncio.wait_for(started.wait(), 5)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
    assert len(resources) == 1
    resources[0].close.assert_called_once_with()


@pytest.mark.parametrize("pooled", [True, False])
@pytest.mark.parametrize("cancelled", [True, False])
async def test_failed_ddl_releases_handle_and_allows_retry(monkeypatch, resources, pooled, cancelled):
    if not pooled:
        monkeypatch.setitem(sys.modules, "psycopg_pool", None)
    adapter = PGVectorAdapter(VectorStoreConfig(VectorStoreType.PGVECTOR, {}, 2))
    ddl = AsyncMock(side_effect=asyncio.CancelledError if cancelled else RuntimeError)
    monkeypatch.setattr(adapter, "_exec", ddl)
    if cancelled:
        with pytest.raises(asyncio.CancelledError):
            await adapter.initialize()
    else:
        await adapter.initialize()
    resources[0].close.assert_called_once_with()
    ddl.side_effect = None
    await adapter.initialize()
    assert len(resources) == 2
    await adapter.close()
    assert all(handle.close.call_count == 1 for handle in resources)


async def test_cancelled_single_connect_disposes_late_handle(monkeypatch, resources):
    started, closed = asyncio.Event(), asyncio.Event()
    loop = asyncio.get_running_loop()
    resume = threading.Event()

    def connect(dsn):
        loop.call_soon_threadsafe(started.set)
        if not resume.wait(5):
            raise TimeoutError
        return SimpleNamespace(close=lambda: loop.call_soon_threadsafe(closed.set))

    monkeypatch.setitem(sys.modules, "psycopg_pool", None)
    monkeypatch.setitem(sys.modules, "psycopg", SimpleNamespace(connect=connect))
    adapter = PGVectorAdapter(VectorStoreConfig(VectorStoreType.PGVECTOR, {}, 2))
    task = asyncio.create_task(adapter.initialize())
    try:
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
        # Release the socket attempt only after its waiter has observed cancellation.
        done, _ = await asyncio.wait({task}, timeout=1)
        assert task in done
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        resume.set()
    await asyncio.wait_for(closed.wait(), 2)


async def test_chroma_close_releases_one_manager_reference(monkeypatch):
    manager = Mock()
    monkeypatch.setattr(chromadb_adapter, "ChromaDBManager", Mock(return_value=manager))
    adapter = chromadb_adapter.ChromaDBAdapter(VectorStoreConfig(VectorStoreType.CHROMADB, {}, 2))
    await adapter.initialize()
    await adapter.close()
    await adapter.close()
    manager.close.assert_called_once_with()


async def test_pool_honors_explicit_min_and_max(resources):
    config = VectorStoreConfig(VectorStoreType.PGVECTOR, {"pool_min_size": 2, "pool_max_size": 4, "pool_size": 9}, 8)
    adapter = PGVectorAdapter(config)
    try:
        await adapter.initialize()
        assert (resources[0].options["min_size"], resources[0].options["max_size"]) == (2, 4)
    finally:
        await adapter.close()


async def test_partial_adapter_failure_is_released_even_on_list_fallback(app, resources, monkeypatch):
    original = PGVectorAdapter.initialize

    async def setup(self):
        await original(self)
        if len(resources) == 1:
            raise RuntimeError("failed after setup")

    monkeypatch.setattr(PGVectorAdapter, "initialize", setup)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/vector_stores")
    assert [item["id"] for item in response.json()["data"]] == ["existing", "other"]
    assert len(resources) == 2
    assert all(handle.close.call_count == 1 for handle in resources)
