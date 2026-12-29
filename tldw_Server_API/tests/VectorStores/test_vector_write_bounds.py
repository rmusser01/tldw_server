"""Admission and allocation contracts for direct vector-store writes."""

import tracemalloc
import weakref
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import tiktoken
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import vector_store_deps
from tldw_Server_API.app.api.v1.endpoints import vector_stores_openai as vs
from tldw_Server_API.app.core import config as core_config
from tldw_Server_API.app.core.Embeddings import provider_runtime, vector_store_batches_db

pytestmark = pytest.mark.unit
STORE = "vs_test"
PATH = f"/vector_stores/{STORE}/vectors"
USER = SimpleNamespace(id=17)


class _FakeEncoder:
    def __init__(self, counter: Mock) -> None:
        self._counter = counter

    def encode(self, text: str) -> list[int]:
        return [0] * int(self._counter(text))


@pytest.fixture
def backend(monkeypatch):
    manager = SimpleNamespace(
        get_or_create_collection=Mock(),
        get_collection=Mock(return_value=None),
    )
    adapter = SimpleNamespace(
        manager=manager,
        initialize=AsyncMock(),
        get_collection_stats=AsyncMock(return_value={"metadata": {}, "count": 0}),
        upsert_vectors=AsyncMock(),
    )
    get_adapter = AsyncMock(return_value=adapter)
    embed_mock = AsyncMock(return_value=[[0.0] * 3])
    token_counter = Mock(return_value=1)
    init_db = Mock()
    create_batch = Mock()
    update_batch = Mock()

    saved_dims = dict(vs._STORE_DIMENSIONS)
    saved_batches = dict(vs._BATCH_STATUS)
    vs._STORE_DIMENSIONS.clear()
    vs._STORE_DIMENSIONS[STORE] = 3
    vs._BATCH_STATUS.clear()

    monkeypatch.setattr(vector_store_deps, "get_adapter_for_user", get_adapter)
    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", embed_mock)
    monkeypatch.setattr(tiktoken, "encoding_for_model", lambda _model: _FakeEncoder(token_counter))
    monkeypatch.setattr(vector_store_batches_db, "init_db", init_db)
    monkeypatch.setattr(vector_store_batches_db, "create_batch", create_batch)
    monkeypatch.setattr(vector_store_batches_db, "update_batch", update_batch)
    monkeypatch.setattr(provider_runtime, "MAX_BATCH_SIZE", 2)
    monkeypatch.setitem(core_config.settings, "ALLOWED_EMBEDDING_PROVIDERS", [])
    monkeypatch.setitem(core_config.settings, "ALLOWED_EMBEDDING_MODELS", [])
    for key in ("RECORDS", "DIMENSIONS", "VALUES", "TEXT_CHARS"):
        name = "VECTOR_STORE_MAX_" + key
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delitem(core_config.settings, name, raising=False)

    harness = SimpleNamespace(
        adapter=adapter,
        get_adapter=get_adapter,
        embed_mock=embed_mock,
        token_counter=token_counter,
        init_db=init_db,
        create_batch=create_batch,
        update_batch=update_batch,
    )
    try:
        yield harness
    finally:
        vs._STORE_DIMENSIONS.clear()
        vs._STORE_DIMENSIONS.update(saved_dims)
        vs._BATCH_STATUS.clear()
        vs._BATCH_STATUS.update(saved_batches)


@pytest.fixture
def client(backend):
    app = FastAPI()
    app.include_router(vs.router)
    app.dependency_overrides[vs.get_request_user] = lambda: USER
    with TestClient(app) as http:
        yield http


@pytest.mark.parametrize("suffix", ["", "/batches"])
@pytest.mark.parametrize(
    "limit,ceiling,records,detail_fragment",
    [
        ("RECORDS", 1, [{"content": "a"}, {"content": "b"}], "too many vector records"),
        ("DIMENSIONS", 2, [{"content": "a"}], "dimension"),
        ("DIMENSIONS", 3, [{"values": [1, 2, 3, 4]}], "dimension"),
        ("VALUES", 5, [{"values": [1, 2, 3]}, {"values": [4, 5, 6]}], "value limit"),
        ("VALUES", 5, [{"content": "a"}, {"content": "b"}], "value limit"),
        ("VALUES", 5, [{"values": [1, 2, 3]}, {"content": "b"}], "value limit"),
        ("TEXT_CHARS", 3, [{"values": [1, 2, 3], "content": "αβ"}, {"content": "cd"}], "text limit"),
    ],
)
def test_excess_rejected_before_side_effects(
    client, backend, monkeypatch, suffix, limit, ceiling, records, detail_fragment
):
    monkeypatch.setenv("VECTOR_STORE_MAX_" + limit, str(ceiling))
    response = client.post(PATH + suffix, json={"records": records})
    assert response.status_code == 413, response.text
    assert detail_fragment in response.json()["detail"].lower()
    backend.token_counter.assert_not_called()
    backend.get_adapter.assert_not_called()
    backend.embed_mock.assert_not_called()
    backend.init_db.assert_not_called()
    assert not vs._BATCH_STATUS


def test_creation_rejects_excess_width_before_adapter(client, backend, monkeypatch):
    monkeypatch.setenv("VECTOR_STORE_MAX_DIMENSIONS", "3")
    response = client.post("/vector_stores", json={"dimensions": 4})
    assert response.status_code == 413
    assert "dimension" in response.json()["detail"].lower()
    backend.get_adapter.assert_not_called()


def test_excess_width_is_rejected_before_converting_input_floats(client, backend, monkeypatch):
    monkeypatch.setenv("VECTOR_STORE_MAX_DIMENSIONS", "3")
    response = client.post(PATH, json={"records": [{"values": [1, 2, 3, "not-a-number"]}]})
    assert response.status_code == 413
    assert "dimension" in response.json()["detail"].lower()
    backend.get_adapter.assert_not_called()


def test_stored_width_checked_after_lookup_before_embedding(client, backend, monkeypatch):
    vs._STORE_DIMENSIONS.clear()
    backend.adapter.get_collection_stats.return_value = {"metadata": {"embedding_dimension": 8}, "count": 0}
    monkeypatch.setenv("VECTOR_STORE_MAX_VALUES", "15")
    response = client.post(PATH, json={"records": [{"content": "a"}, {"content": "b"}]})
    assert response.status_code == 413
    assert "value limit" in response.json()["detail"].lower()
    backend.adapter.manager.get_or_create_collection.assert_not_called()
    backend.embed_mock.assert_not_called()
    backend.adapter.upsert_vectors.assert_not_called()


def test_at_limits_mixed_write_is_ordered_and_batches_are_released(client, backend, monkeypatch):
    for name, ceiling in {"RECORDS": 6, "DIMENSIONS": 3, "VALUES": 18, "TEXT_CHARS": 6}.items():
        monkeypatch.setenv("VECTOR_STORE_MAX_" + name, str(ceiling))

    class Batch(list):
        pass

    calls = []
    live = []

    async def embed(texts, provider, model_id, metadata=None):
        assert all(ref() is None for ref in live)
        calls.append(list(texts))
        result = Batch([[float(text)] * 3 for text in texts])
        live.append(weakref.ref(result))
        return result

    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", embed)
    records = [{"id": str(i), "content": str(i), "metadata": {"pos": i}} for i in range(6)]
    records[1]["values"] = [9, 8, 7]
    response = client.post(PATH, json={"records": records})
    assert response.status_code == 200, response.text
    assert calls == [["0", "2"], ["3", "4"], ["5"]]
    assert all(ref() is None for ref in live)
    ids = [str(i) for i in range(6)]
    assert response.json() == {"upserted": 6, "ids": ids}
    backend.adapter.upsert_vectors.assert_awaited_once_with(
        STORE,
        ids=ids,
        vectors=[[0] * 3, [9, 8, 7], [2] * 3, [3] * 3, [4] * 3, [5] * 3],
        documents=ids,
        metadatas=[row["metadata"] for row in records],
    )


@pytest.mark.parametrize(
    "bad_batches",
    [
        [[[1] * 3, [2] * 3], []],
        [[[1] * 3, None]],
        [["abc", [1] * 3]],
    ],
)
def test_short_or_malformed_provider_batch_never_writes_a_partial_matrix(client, backend, bad_batches):
    backend.embed_mock.side_effect = bad_batches
    response = client.post(PATH, json={"records": [{"content": str(i)} for i in range(3)]})
    assert response.status_code == 502
    assert "invalid vector batch" in response.json()["detail"].lower()
    backend.adapter.upsert_vectors.assert_not_called()


@pytest.mark.asyncio
async def test_token_rejection_never_allocates_a_placeholder_matrix(backend, monkeypatch):
    vs._STORE_DIMENSIONS[STORE] = 4096
    payload = vs.UpsertVectorsRequest(records=[vs.VectorRecord(content="x") for _ in range(32)])
    sizes = []

    def count(text):
        if not sizes:
            trace = tracemalloc.take_snapshot().filter_traces([tracemalloc.Filter(True, vs.__file__)])
            sizes.append(sum(stat.size for stat in trace.statistics("filename")) - baseline)
        return 100000

    backend.token_counter.side_effect = count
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
    backend.embed_mock.assert_not_called()
    backend.adapter.upsert_vectors.assert_not_called()


@pytest.mark.parametrize("invalid", ["", "0", "-1", "not-an-int"])
def test_invalid_limit_still_enforces_default(client, backend, monkeypatch, invalid):
    monkeypatch.setenv("VECTOR_STORE_MAX_RECORDS", invalid)
    response = client.post(PATH, json={"records": [{"content": "x"}] * 2049})
    assert response.status_code == 413
    assert response.json()["detail"] == "Too many vector records"
    backend.get_adapter.assert_not_called()


def test_nonpositive_provider_cap_rejects_text_but_raw_writes_still_work(client, backend, monkeypatch):
    monkeypatch.setattr(provider_runtime, "MAX_BATCH_SIZE", 0)
    response = client.post(PATH, json={"records": [{"content": "a"}]})
    assert response.status_code == 503
    assert "batch size" in response.json()["detail"].lower()
    backend.embed_mock.assert_not_called()
    backend.adapter.upsert_vectors.assert_not_called()
    rows = [{"id": "a", "values": [1, 2, 3]}, {"id": "b", "values": [4, 5, 6]}]
    response = client.post(PATH, json={"records": rows})
    assert response.status_code == 200
    assert response.json() == {"ids": ["a", "b"], "upserted": 2}
    assert backend.adapter.upsert_vectors.await_args.kwargs["vectors"] == [r["values"] for r in rows]


@pytest.mark.parametrize("suffix", ["", "/batches"])
def test_empty_generic_store_sizes_an_explicit_write_by_its_actual_width(client, backend, monkeypatch, suffix):
    vs._STORE_DIMENSIONS[STORE] = 1536
    monkeypatch.setenv("VECTOR_STORE_MAX_DIMENSIONS", "3")
    monkeypatch.setenv("VECTOR_STORE_MAX_VALUES", "6")
    records = [{"id": "a", "values": [1, 2, 3]}, {"id": "b", "content": "x"}]
    response = client.post(PATH + suffix, json={"records": records})
    assert response.status_code == 200, response.text
    assert backend.adapter.upsert_vectors.await_args.kwargs["vectors"] == [[1, 2, 3], [0, 0, 0]]
