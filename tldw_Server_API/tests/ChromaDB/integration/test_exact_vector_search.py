"""Small vector searches stay complete when Chroma's approximate index does not.

The index is built with very few links on purpose. Default settings lose passages the same way, but only
after some restarts, so a default index would make these tests pass by luck.
"""

import math
import random
from collections.abc import Iterator
from pathlib import Path
from threading import get_ident
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Embeddings import ChromaDB_Library as chroma
from tldw_Server_API.app.core.Embeddings import chroma_results
from tldw_Server_API.app.core.RAG.rag_service.vector_stores import chromadb_adapter
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.base import VectorStoreConfig, VectorStoreType
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.chromadb_adapter import ChromaDBAdapter

pytestmark = pytest.mark.integration
_random = random.Random(7)  # nosec B311 - repeatable test data
VECTORS = [[_random.gauss(0, 1) for _ in range(16)] for _ in range(300)]
QUERY = [0.9 * value + 0.05 for value in VECTORS[0]]
WHERE = {"media_id": "0"}
FIELDS = ["documents", "metadatas", "distances"]


def _distance(vector: list[float], space: str) -> float:
    if space == "l2":
        return math.dist(vector, QUERY) ** 2
    dot = sum(a * b for a, b in zip(vector, QUERY, strict=True))
    return 1 - (dot / (math.hypot(*vector) * math.hypot(*QUERY)) if space == "cosine" else dot)


def _nearest(space: str = "l2", filtered: bool = True, count: int = 10) -> list[str]:
    rows = range(0, 300, 3) if filtered else range(300)
    return [str(row) for row in sorted(rows, key=lambda row: _distance(VECTORS[row], space))[:count]]


@pytest.fixture
def manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[chroma.ChromaDBManager]:
    config = {
        "USER_DB_BASE_DIR": str(tmp_path),
        "embedding_config": {"default_model_id": "manual"},
        "chroma_client_settings": {"backend": "persistent", "storage_lock_timeout": 2},
    }
    monkeypatch.setattr(chroma, "create_embedding", lambda **_kwargs: list(QUERY))
    with chroma.ChromaDBManager("7", config) as opened:
        yield opened


def _weak_index(manager: chroma.ChromaDBManager, space: str = "l2"):
    collection = manager.client.create_collection(
        "passages",
        configuration={"hnsw": {"space": space, "max_neighbors": 2, "ef_construction": 2, "ef_search": 2}},
    )
    collection.add(
        ids=[str(row) for row in range(300)],
        embeddings=VECTORS,
        documents=[f"passage {row}" for row in range(300)],
        metadatas=[{"media_id": str(row % 3), "row": row} for row in range(300)],
    )
    approximate = collection.query(query_embeddings=[QUERY], n_results=10, where=WHERE)["ids"][0]
    assert approximate != _nearest(space), "the index must be weak enough to lose passages"
    return collection


@pytest.mark.parametrize("space", ["l2", "cosine", "ip"])
@pytest.mark.parametrize("filtered", [True, False])
def test_small_search_returns_the_nearest_passages_in_order(manager, space, filtered):
    collection = _weak_index(manager, space)
    found = chroma_results.query_nearest(collection, [QUERY], 10, WHERE if filtered else None, FIELDS)
    nearest = _nearest(space, filtered)
    assert found["ids"] == [nearest]
    assert found["documents"] == [[f"passage {row}" for row in nearest]]
    assert [item["row"] for item in found["metadatas"][0]] == [int(row) for row in nearest]
    assert found["distances"][0] == pytest.approx([_distance(VECTORS[int(row)], space) for row in nearest], abs=1e-4)


def test_every_match_is_returned_when_more_are_requested(manager):
    collection = _weak_index(manager)
    found = chroma_results.query_nearest(collection, [QUERY, QUERY], 500, WHERE, FIELDS)
    assert found["ids"] == [_nearest(count=100)] * 2


def test_large_searches_keep_using_the_index(manager, monkeypatch):
    collection = _weak_index(manager)
    monkeypatch.setattr(chroma_results, "EXACT_SEARCH_LIMIT", 99)
    with collection.session:  # the index can change each time the store is reopened
        found = chroma_results.query_nearest(collection, [QUERY], 10, WHERE, FIELDS)
        assert found["ids"] == collection.query(query_embeddings=[QUERY], n_results=10, where=WHERE)["ids"]


def test_one_search_opens_the_store_once(manager):
    collection = _weak_index(manager)
    opened = collection.session.epoch
    chroma_results.query_nearest(collection, [QUERY], 10, WHERE, FIELDS)
    assert collection.session.epoch == opened + 1


def test_result_shape_and_refusals_match_chroma(manager):
    collection = _weak_index(manager)
    native = collection.query(query_embeddings=[QUERY], n_results=3, where=WHERE, include=["distances"])
    found = chroma_results.query_nearest(collection, [QUERY], 3, WHERE, ["distances"])
    assert {key for key, value in found.items() if value is None} == {k for k, v in native.items() if v is None}
    assert type(found["distances"][0][0]) is float
    assert chroma_results.query_nearest(collection, [QUERY], 3, {"media_id": "9"}, FIELDS)["ids"] == [[]]
    with pytest.raises(Exception, match="dimension"):
        chroma_results.query_nearest(collection, [[1.0, 2.0]], 3, WHERE, FIELDS)
    with pytest.raises(TypeError, match="requested results"):
        chroma_results.query_nearest(collection, [QUERY], 0, WHERE, FIELDS)


def _record_threads(monkeypatch: pytest.MonkeyPatch, module: object) -> list[int]:
    threads: list[int] = []

    def recorded(*args: object) -> object:
        threads.append(get_ident())
        return chroma_results.query_nearest(*args)

    monkeypatch.setattr(module, "query_nearest", recorded)
    return threads


@pytest.mark.asyncio
async def test_rag_vector_store_search_is_complete_and_off_the_event_loop(manager, monkeypatch):
    _weak_index(manager)
    threads = _record_threads(monkeypatch, chromadb_adapter)
    adapter = ChromaDBAdapter(VectorStoreConfig(
        store_type=VectorStoreType.CHROMADB, connection_params={"use_default": True}, embedding_dim=16, user_id="7"))
    adapter.manager, adapter._initialized = manager, True
    found = await adapter.search("passages", QUERY, k=10, filter=WHERE)
    assert [item.id for item in found] == _nearest()
    assert threads and get_ident() not in threads


def test_library_searches_are_complete(manager):
    _weak_index(manager)
    assert [item["id"] for item in manager.vector_search("query", "passages", 10, where_filter=WHERE)] == _nearest()
    found = manager.query_collection_with_precomputed_embeddings([QUERY], 10, WHERE, "passages")
    assert found["ids"] == [_nearest()]


@pytest.mark.asyncio
async def test_media_search_endpoint_is_complete_and_off_the_event_loop(manager, monkeypatch):
    import tldw_Server_API.app.core.Embeddings.provider_runtime as runtime
    from tldw_Server_API.app.api.v1.endpoints import media_embeddings

    async def embed(**_kwargs: object) -> list[list[float]]:
        return [list(QUERY)]

    _weak_index(manager)
    core = media_embeddings._media_embeddings
    monkeypatch.setattr(core, "_user_embedding_config", lambda: {})
    monkeypatch.setattr(core, "_resolve_model_provider", lambda *_: ("model-a", "provider-a"))
    monkeypatch.setattr(media_embeddings, "_refuse_unimplemented_provider", lambda *_: None)
    monkeypatch.setattr(media_embeddings, "_refuse_admin_denied_provider", lambda *_: None)
    monkeypatch.setattr(chroma, "ChromaDBManager", lambda **_kwargs: manager)
    monkeypatch.setattr(runtime, "create_embeddings_batch_async", embed)
    threads = _record_threads(monkeypatch, media_embeddings)
    found = await media_embeddings.search_embeddings(
        request=media_embeddings.EmbeddingsSearchRequest(query="needle", top_k=10, collection="passages", filters=WHERE),
        current_user=SimpleNamespace(id=7),
    )
    assert [item.id for item in found.results] == _nearest()
    assert threads and get_ident() not in threads
