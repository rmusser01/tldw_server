"""Admission and allocation contracts for direct vector-store writes."""

import tracemalloc
import weakref
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import vector_stores_openai as vs
from tldw_Server_API.app.core.Embeddings import provider_runtime

pytestmark = pytest.mark.unit
STORE = "vs_test"
PATH = f"/vector_stores/{STORE}/vectors"
USER = SimpleNamespace(id=17)


@pytest.fixture
def backend(monkeypatch):
    adapter = SimpleNamespace(
        initialize=AsyncMock(),
        get_collection_stats=AsyncMock(return_value={"metadata": {}, "count": 0}),
        upsert_vectors=AsyncMock(),
    )
    monkeypatch.setattr(vs, "_STORE_DIMENSIONS", {STORE: 3})
    monkeypatch.setattr(vs, "_BATCH_STATUS", {})
    monkeypatch.setattr(vs, "settings", {})
    monkeypatch.setattr(vs.vector_store_deps, "get_adapter_for_user", AsyncMock(return_value=adapter))
    monkeypatch.setattr(vs, "_embed_texts", AsyncMock(return_value=[[0.0] * 3]))
    monkeypatch.setattr(vs, "_count_tokens", Mock(return_value=1))
    monkeypatch.setattr(vs._vector_store_batches_db, "init_db", Mock())
    monkeypatch.setattr(vs._vector_store_batches_db, "create_batch", Mock())
    monkeypatch.setattr(vs._vector_store_batches_db, "update_batch", Mock())
    monkeypatch.setattr(provider_runtime, "MAX_BATCH_SIZE", 2)
    for key in ("RECORDS", "DIMENSIONS", "VALUES", "TEXT_CHARS"):
        monkeypatch.delenv("VECTOR_STORE_MAX_" + key, raising=False)
    return adapter


@pytest.fixture
def client(backend):
    app = FastAPI()
    app.include_router(vs.router)
    app.dependency_overrides[vs.get_request_user] = lambda: USER
    with TestClient(app) as http:
        yield http


@pytest.mark.parametrize("suffix", ["", "/batches"])
@pytest.mark.parametrize(
    "limit,ceiling,records",
    [
        ("RECORDS", 1, [{"content": "a"}, {"content": "b"}]),
        ("DIMENSIONS", 2, [{"content": "a"}]),
        ("DIMENSIONS", 3, [{"values": [1, 2, 3, 4]}]),
        ("VALUES", 5, [{"values": [1, 2, 3]}, {"values": [4, 5, 6]}]),
        ("VALUES", 5, [{"content": "a"}, {"content": "b"}]),
        ("VALUES", 5, [{"values": [1, 2, 3]}, {"content": "b"}]),
        ("TEXT_CHARS", 3, [{"values": [1, 2, 3], "content": "αβ"}, {"content": "cd"}]),
    ],
)
def test_excess_rejected_before_side_effects(client, monkeypatch, suffix, limit, ceiling, records):
    monkeypatch.setenv("VECTOR_STORE_MAX_" + limit, str(ceiling))
    response = client.post(PATH + suffix, json={"records": records})
    assert response.status_code == 413, response.text
    vs._count_tokens.assert_not_called()
    vs.vector_store_deps.get_adapter_for_user.assert_not_called()
    vs._embed_texts.assert_not_called()
    vs._vector_store_batches_db.init_db.assert_not_called()
    assert not vs._BATCH_STATUS


def test_creation_rejects_excess_width_before_adapter(client, monkeypatch):
    monkeypatch.setenv("VECTOR_STORE_MAX_DIMENSIONS", "3")
    response = client.post("/vector_stores", json={"dimensions": 4})
    assert response.status_code == 413
    vs.vector_store_deps.get_adapter_for_user.assert_not_called()


def test_excess_width_is_rejected_before_converting_input_floats(client, monkeypatch):
    monkeypatch.setenv("VECTOR_STORE_MAX_DIMENSIONS", "3")
    response = client.post(PATH, json={"records": [{"values": [1, 2, 3, "not-a-number"]}]})
    assert response.status_code == 413
    vs.vector_store_deps.get_adapter_for_user.assert_not_called()


def test_stored_width_checked_after_lookup_before_embedding(client, backend, monkeypatch):
    vs._STORE_DIMENSIONS.clear()
    backend.get_collection_stats.return_value = {"metadata": {"embedding_dimension": 8}, "count": 0}
    monkeypatch.setenv("VECTOR_STORE_MAX_VALUES", "15")
    response = client.post(PATH, json={"records": [{"content": "a"}, {"content": "b"}]})
    assert response.status_code == 413
    vs._embed_texts.assert_not_called()
    backend.upsert_vectors.assert_not_called()


def test_at_limits_mixed_write_is_ordered_and_batches_are_released(client, backend, monkeypatch):
    for name, ceiling in {"RECORDS": 6, "DIMENSIONS": 3, "VALUES": 18, "TEXT_CHARS": 6}.items():
        monkeypatch.setenv("VECTOR_STORE_MAX_" + name, str(ceiling))

    class Batch(list):
        pass

    calls = []
    live = []

    async def embed(texts, provider, model, user):
        assert all(ref() is None for ref in live)
        calls.append(list(texts))
        result = Batch([[float(text)] * 3 for text in texts])
        live.append(weakref.ref(result))
        return result

    monkeypatch.setattr(vs, "_embed_texts", embed)
    records = [{"id": str(i), "content": str(i), "metadata": {"pos": i}} for i in range(6)]
    records[1]["values"] = [9, 8, 7]
    response = client.post(PATH, json={"records": records})
    assert response.status_code == 200, response.text
    assert calls == [["0", "2"], ["3", "4"], ["5"]]
    assert all(ref() is None for ref in live)
    ids = [str(i) for i in range(6)]
    assert response.json() == {"upserted": 6, "ids": ids}
    backend.upsert_vectors.assert_awaited_once_with(
        STORE,
        ids=ids,
        vectors=[[0] * 3, [9, 8, 7], [2] * 3, [3] * 3, [4] * 3, [5] * 3],
        documents=ids,
        metadatas=[row["metadata"] for row in records],
    )


def test_short_late_provider_batch_never_writes_a_partial_matrix(client, backend):
    vs._embed_texts.side_effect = [[[1] * 3, [2] * 3], []]
    response = client.post(PATH, json={"records": [{"content": str(i)} for i in range(3)]})
    assert response.status_code == 502
    backend.upsert_vectors.assert_not_called()


@pytest.mark.asyncio
async def test_token_rejection_never_allocates_a_placeholder_matrix(backend, monkeypatch):
    vs._STORE_DIMENSIONS[STORE] = 4096
    payload = vs.UpsertVectorsRequest(records=[vs.VectorRecord(content="x") for _ in range(32)])
    sizes = []

    def count(text, model):
        if not sizes:
            trace = tracemalloc.take_snapshot().filter_traces([tracemalloc.Filter(True, vs.__file__)])
            sizes.append(sum(stat.size for stat in trace.statistics("filename")) - baseline)
        return 100000

    monkeypatch.setattr(vs, "_count_tokens", count)
    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start()
    try:
        current = tracemalloc.take_snapshot().filter_traces([tracemalloc.Filter(True, vs.__file__)])
        baseline = sum(stat.size for stat in current.statistics("filename"))
        response = await vs.upsert_vectors(STORE, payload, USER)
    finally:
        if not already_tracing:
            tracemalloc.stop()
    assert response.status_code == 400
    assert sizes[0] < 128 * 1024  # 32 x 4096 placeholder slots would require at least 1 MiB.
    vs._embed_texts.assert_not_called()
    backend.upsert_vectors.assert_not_called()


@pytest.mark.parametrize("invalid", ["", "0", "-1", "not-an-int"])
def test_invalid_limit_still_enforces_default(client, monkeypatch, invalid):
    monkeypatch.setenv("VECTOR_STORE_MAX_RECORDS", invalid)
    response = client.post(PATH, json={"records": [{"content": "x"}] * 2049})
    assert response.status_code == 413
    vs.vector_store_deps.get_adapter_for_user.assert_not_called()


def test_nonpositive_provider_cap_rejects_text_but_raw_writes_still_work(client, backend, monkeypatch):
    monkeypatch.setattr(provider_runtime, "MAX_BATCH_SIZE", 0)
    response = client.post(PATH, json={"records": [{"content": "a"}]})
    assert response.status_code == 503
    vs._embed_texts.assert_not_called()
    backend.upsert_vectors.assert_not_called()
    rows = [{"id": "a", "values": [1, 2, 3]}, {"id": "b", "values": [4, 5, 6]}]
    response = client.post(PATH, json={"records": rows})
    assert response.status_code == 200
    assert response.json() == {"ids": ["a", "b"], "upserted": 2}
    assert backend.upsert_vectors.await_args.kwargs["vectors"] == [r["values"] for r in rows]


@pytest.mark.parametrize("suffix", ["", "/batches"])
def test_empty_generic_store_sizes_an_explicit_write_by_its_actual_width(client, backend, monkeypatch, suffix):
    vs._STORE_DIMENSIONS[STORE] = 1536
    monkeypatch.setenv("VECTOR_STORE_MAX_DIMENSIONS", "3")
    monkeypatch.setenv("VECTOR_STORE_MAX_VALUES", "6")
    records = [{"id": "a", "values": [1, 2, 3]}, {"id": "b", "content": "x"}]
    response = client.post(PATH + suffix, json={"records": records})
    assert response.status_code == 200, response.text
    assert backend.upsert_vectors.await_args.kwargs["vectors"] == [[1, 2, 3], [0, 0, 0]]
