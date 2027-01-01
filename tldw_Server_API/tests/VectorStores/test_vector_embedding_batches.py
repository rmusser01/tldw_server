"""Contract tests for direct, batched and media vector writes."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import vector_stores_openai as vs
from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
from tldw_Server_API.app.core.Embeddings import provider_runtime, vector_store_batches_db
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.factory import VectorStoreFactory

pytestmark = pytest.mark.unit
VECTORS = "/vector_stores/store/vectors"
RECORDS = [
    {"id": "first", "content": "one"},
    {"id": "raw", "values": [4, 5], "content": "retained"},
    {"id": "last", "content": "two"},
]


@pytest.fixture
def store(monkeypatch, tmp_path):
    """Use the real routes and lazy resolver with deterministic external boundaries."""
    app = FastAPI()
    app.include_router(vs.router)
    app.dependency_overrides[vs.get_request_user] = lambda: SimpleNamespace(id=1)
    adapter = SimpleNamespace(
        _initialized=True,
        config=SimpleNamespace(embedding_dim=2),
        initialize=AsyncMock(),
        get_collection_stats=AsyncMock(return_value={"dimension": 2, "count": 1}),
        upsert_vectors=AsyncMock(),
        search=AsyncMock(return_value=[SimpleNamespace(id="hit", content="one", metadata={}, score=1.0)]),
    )
    provider = AsyncMock(return_value=[[1, 2], [6, 7]])
    factory = Mock(return_value=adapter)
    monkeypatch.setattr(VectorStoreFactory, "create_from_settings", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(VectorStoreFactory, "create_adapter", factory)
    monkeypatch.setitem(vs._STORE_DIMENSIONS, "store", 2)
    monkeypatch.setattr(vector_store_batches_db, "get_db_path", lambda _: tmp_path / "batches.db")
    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", provider)
    monkeypatch.setitem(vs.settings, "ALLOWED_EMBEDDING_PROVIDERS", [])
    monkeypatch.setitem(vs.settings, "ALLOWED_EMBEDDING_MODELS", [])
    monkeypatch.setitem(vs.settings, "EMBEDDING_MODEL_MAX_TOKENS", {"text-embedding-3-small": 5})
    monkeypatch.setitem(vs.settings, "EMBEDDING_CONFIG", {"embedding_provider": "openai"})
    initial_batches = set(vs._BATCH_STATUS)
    with TestClient(app) as client:
        yield SimpleNamespace(
            client=client,
            adapter=adapter,
            factory=factory,
            provider=provider,
            content="one two",
            db_path=tmp_path / "media.db",
        )
    for batch_id in vs._BATCH_STATUS.keys() - initial_batches:
        vs._BATCH_STATUS.pop(batch_id)


def _batch():
    (row,) = vector_store_batches_db.list_batches("1")
    return row


@pytest.mark.parametrize("text_first", [True, False])
def test_query_on_cold_worker_resolves_only_for_text(store, text_first):
    assert vs.create_embeddings_batch_async is None
    store.provider.return_value = [[1, 2]]
    queries = [{"query": "one"}, {"vector": [1, 2]}]
    if not text_first:
        queries.reverse()
    for payload in queries:
        before = store.provider.await_count
        response = store.client.post("/vector_stores/store/query", json=payload)
        assert response.status_code == 200, response.text
        assert response.json()["data"][0]["id"] == "hit"
        assert store.provider.await_count - before == int("query" in payload)
    store.provider.assert_awaited_once()
    assert [call.kwargs["query_vector"] for call in store.adapter.search.await_args_list] == [[1, 2], [1, 2]]


def _write(store, route):
    if route == "media":
        with managed_media_database(client_id="vector-batch-test", db_path=store.db_path) as db:
            mid, _, _ = db.add_media_with_keywords(
                title="Source", media_type="text", content=store.content, keywords=[], owner_user_id=1
            )
            store.media_id = mid
            store.client.app.dependency_overrides[vs.get_media_db_for_user] = lambda: db
            return store.client.post(
                "/vector_stores/create_from_media",
                json={
                    "store_name": "x",
                    "update_existing_store_id": "store",
                    "media_ids": [mid],
                    "dimensions": 2,
                    "chunk_size": 1,
                    "chunk_overlap": 0,
                },
            )
    return store.client.post(VECTORS + route, json={"records": RECORDS})


@pytest.mark.parametrize("route", ["", "/batches", "media"])
@pytest.mark.parametrize(
    ("reply", "status"),
    [
        ([], 502),
        ([[1, 2]], 502),
        ([[1, 2]] * 3, 502),
        ([[1, 2], []], 502),
        ([[1, 2], [3]], 502),
        ([[1, 2], [3, float("nan")]], 502),
        ([[1, 2], [float("inf"), 1]], 502),
        ([[1, 2], [3, "4"]], 502),
        ([[1, 2], [True, 1]], 502),
        ([[1], [2]], 422),
    ],
)
def test_invalid_provider_batch_never_reaches_storage(store, route, reply, status):
    store.provider.return_value = reply
    response = _write(store, route)
    assert response.status_code == status, response.text
    store.adapter.upsert_vectors.assert_not_awaited()
    if route:
        assert _batch()["status"] == "failed"


@pytest.mark.parametrize("route", ["", "/batches", "media"])
def test_success_writes_matching_rows_in_input_order(store, route):
    response = _write(store, route)
    assert response.status_code == 200, response.text
    assert store.provider.await_args.args[0] == ["one", "two"]
    store.adapter.upsert_vectors.assert_awaited_once()
    saved = store.adapter.upsert_vectors.await_args.kwargs
    if route == "media":
        assert saved["ids"] == [f"media_{store.media_id}_chunk_{i}" for i in range(2)]
        assert saved["vectors"] == [[1, 2], [6, 7]]
    else:
        assert saved["ids"] == ["first", "raw", "last"]
        assert saved["documents"] == ["one", "retained", "two"]
        assert saved["vectors"] == [[1, 2], [4, 5], [6, 7]]
    assert response.json()["upserted"] == len(saved["ids"])


def test_too_long_preserves_original_index_and_marks_batch_failed_before_vector_io(store):
    records = [*RECORDS, {"content": "one two three four five six seven"}]
    direct, batch = [store.client.post(VECTORS + suffix, json={"records": records}) for suffix in ("", "/batches")]
    assert direct.status_code == batch.status_code == 400
    assert direct.json() == batch.json()
    assert batch.json()["error"] == "input_too_long"
    assert batch.json()["details"] == [{"index": 3, "tokens": 7}]
    state = vs._BATCH_STATUS[_batch()["id"]]
    assert state["status"] == "failed"
    assert state["error"] == batch.json()
    update = _batch()
    assert update["status"] == "failed"
    assert "input_too_long" in update["error"]
    store.factory.assert_not_called()
    store.provider.assert_not_awaited()


@pytest.mark.parametrize("width", [3, 768, 1536])
@pytest.mark.parametrize("count", [0, 1])
@pytest.mark.parametrize("cold", [False, True])
def test_declared_width_applies_to_both_routes_and_input_kinds(store, width, count, cold):
    """A second worker obtains the same width from store metadata."""
    vs._STORE_DIMENSIONS.pop("store")
    if not cold:
        vs._STORE_DIMENSIONS["store"] = width
    store.adapter.get_collection_stats.return_value = {
        "metadata": {"embedding_dimension": width},
        "dimension": width,
        "count": count,
    }
    query = "/vector_stores/store/query"
    wrong = [0.1] * (width + 1)
    store.provider.return_value = [wrong]
    for payload, url, code in (
        ({"records": [{"values": wrong}]}, VECTORS, 400),
        ({"records": [{"content": "one"}]}, VECTORS, 422),
        ({"vector": wrong}, query, 400),
        ({"query": "one"}, query, 422),
    ):
        response = store.client.post(url, json=payload)
        assert response.status_code == code, response.text
        assert str(width) in response.json()["detail"]
    store.adapter.search.assert_not_awaited()
    store.adapter.upsert_vectors.assert_not_awaited()
    correct = [0.1] * width
    store.provider.return_value = [correct]
    for payload, url in (
        ({"records": [{"values": correct}, {"content": "one"}]}, VECTORS),
        ({"vector": correct}, query),
        ({"query": "one"}, query),
    ):
        response = store.client.post(url, json=payload)
        assert response.status_code == 200, response.text


def test_media_second_batch_failure_keeps_only_acknowledged_writes(store):
    store.content = " ".join(["one"] * 65)
    store.provider.side_effect = [[[1, 2]] * 64, []]
    response = _write(store, "media")
    assert response.status_code == 502
    store.adapter.upsert_vectors.assert_awaited_once()
    assert len(store.adapter.upsert_vectors.await_args.kwargs["ids"]) == 64
    assert _batch()["upserted"] == 64
    assert _batch()["status"] == "failed"


@pytest.mark.parametrize("declared", [None, 1536])
def test_previous_chroma_rows_override_fallback_but_conflict_with_bad_declaration(store, declared):
    from tldw_Server_API.app.core.RAG.rag_service.vector_stores.chromadb_adapter import ChromaDBAdapter

    vs._STORE_DIMENSIONS.pop("store")
    collection = Mock()
    collection.metadata = {} if declared is None else {"embedding_dimension": declared}
    collection.count.return_value = 1
    collection.get.return_value = {"embeddings": [[1, 2, 3]]}
    manager = Mock()
    manager.client.get_collection.return_value = collection
    adapter = ChromaDBAdapter.__new__(ChromaDBAdapter)
    adapter._initialized = True
    adapter.manager = manager
    adapter.config = SimpleNamespace(embedding_dim=1536, distance_metric="cosine")
    adapter.initialize = AsyncMock()
    adapter.search = store.adapter.search
    adapter.upsert_vectors = store.adapter.upsert_vectors
    store.factory.return_value = adapter
    for url, payload in (
        (VECTORS, {"records": [{"values": [1, 2, 3]}]}),
        ("/vector_stores/store/query", {"vector": [1, 2, 3]}),
    ):
        response = store.client.post(url, json=payload)
        assert response.status_code == (409 if declared else 200), response.text
        if declared:
            assert "disagree" in response.json()["detail"]
        else:
            assert response.json().get("upserted") == 1 or response.json()["data"][0]["id"] == "hit"
    if declared:
        adapter.search.assert_not_awaited()
        adapter.upsert_vectors.assert_not_awaited()
    collection.modify.assert_not_called()


@pytest.mark.parametrize("invalid", ["NaN", "Infinity", "-Infinity"])
def test_nonfinite_query_is_rejected_before_search(store, invalid):
    response = store.client.post("/vector_stores/store/query", json={"vector": [1, invalid]})
    assert response.status_code == 400, response.text
    store.adapter.search.assert_not_awaited()
    store.provider.assert_not_awaited()


@pytest.mark.parametrize("width", [True, 2.5, "not-a-width"])
def test_stats_only_adapter_rejects_inexact_width_before_io(store, width):
    """An invalid declaration cannot silently become an inferred or cached width."""
    store.adapter.get_collection_stats.return_value = {
        "metadata": {"embedding_dimension": width}, "count": 0
    }
    values = [1.0] if width is True else [1.0, 2.0]
    for path, payload in (
        (VECTORS + "/batches", {"records": [{"values": values}]}),
        ("/vector_stores/store/query", {"vector": values}),
        ("/vector_stores/store/query", {"query": "hello"}),
    ):
        response = store.client.post(path, json=payload)
        assert response.status_code == 409, response.text
    assert _batch()["status"] == "failed"
    store.provider.assert_not_awaited()
    store.adapter.search.assert_not_awaited()
    store.adapter.upsert_vectors.assert_not_awaited()


@pytest.mark.parametrize("error_kind", ["not_found", "chroma_error"])
def test_chroma_dimension_probe_errors_fail_batches_and_short_circuit_query(store, error_kind):
    from chromadb.errors import ChromaError, NotFoundError

    from tldw_Server_API.app.core.RAG.rag_service.vector_stores.chromadb_adapter import ChromaDBAdapter

    vs._STORE_DIMENSIONS.pop("store", None)
    manager = Mock()
    exc = NotFoundError("missing store") if error_kind == "not_found" else ChromaError("chroma unavailable")
    manager.client.get_collection.side_effect = exc
    adapter = ChromaDBAdapter.__new__(ChromaDBAdapter)
    adapter._initialized = True
    adapter.manager = manager
    adapter.config = SimpleNamespace(embedding_dim=1536, distance_metric="cosine")
    adapter.initialize = AsyncMock()
    adapter.search = store.adapter.search
    adapter.upsert_vectors = store.adapter.upsert_vectors
    store.factory.return_value = adapter

    batch_resp = store.client.post(VECTORS + "/batches", json={"records": [{"values": [1.0, 2.0]}]})
    assert batch_resp.status_code == 503, batch_resp.text
    assert _batch()["status"] == "failed"

    query_resp = store.client.post("/vector_stores/store/query", json={"query": "hello"})
    assert query_resp.status_code == 503, query_resp.text
    store.provider.assert_not_awaited()
    adapter.search.assert_not_awaited()
    adapter.upsert_vectors.assert_not_awaited()


@pytest.mark.asyncio
async def test_pgvector_dimension_probe_wraps_driver_errors():
    from tldw_Server_API.app.core.RAG.rag_service.vector_stores.pgvector_adapter import (
        PGVectorAdapter,
        PGVectorError,
    )

    class _FakeDriverError(Exception):
        pass

    adapter = PGVectorAdapter.__new__(PGVectorAdapter)
    adapter._sanitize_collection = lambda name: f"vs_{name}"
    adapter._query = AsyncMock(side_effect=_FakeDriverError("connection reset"))

    with pytest.raises(PGVectorError, match="Could not inspect collection dimensions"):
        await adapter.get_collection_dimensions("store")
