"""Small vector searches stay complete when Chroma's approximate index does not.

The index is built with very few links on purpose. Default settings lose passages the same way, but only
after some restarts, so a default index would make these tests pass by luck.
"""

import asyncio
import gc
import math
import random
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from threading import get_ident
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError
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


class _Reads:
    """Record what a search reads from a collection, and optionally add a row after its first read."""

    def __init__(self, collection, late_row=None):
        self.collection, self.late_row, self.calls = collection, late_row, []
        self.configuration, self.session = collection.configuration, None

    def get(self, **options):
        rows = self.collection.get(**options)
        self.calls.append(("get", options.get("include"), len(rows["ids"])))
        if self.late_row:
            self.collection.add(**self.late_row)
            self.late_row = None
        return rows

    def query(self, **options):
        self.calls.append(("query", options["include"], options["n_results"]))
        return self.collection.query(**options)


def test_only_the_returned_passages_are_read_in_full(manager):
    reads = _Reads(_weak_index(manager))
    found = chroma_results.query_nearest(reads, [QUERY], 10, WHERE, FIELDS)
    assert found["ids"] == [_nearest()]
    assert [size for _, include, size in reads.calls if "documents" in include] == [10]


def test_rows_added_during_a_search_cannot_exceed_the_limit(manager, monkeypatch):
    late = {"ids": ["late"], "embeddings": [VECTORS[0]], "documents": ["late"], "metadatas": [{"media_id": "0", "row": 0}]}
    reads = _Reads(_weak_index(manager), late)
    monkeypatch.setattr(chroma_results, "EXACT_SEARCH_LIMIT", 100)
    chroma_results.query_nearest(reads, [QUERY], 10, WHERE, FIELDS)
    assert reads.calls[-1][0] == "query"


def _adapter(manager: chroma.ChromaDBManager | None) -> ChromaDBAdapter:
    adapter = ChromaDBAdapter(VectorStoreConfig(
        store_type=VectorStoreType.CHROMADB, connection_params={"use_default": True}, embedding_dim=16, user_id="7"))
    adapter.manager, adapter._initialized = manager, manager is not None
    return adapter


def _slow_search(monkeypatch: pytest.MonkeyPatch, manager: chroma.ChromaDBManager, *seconds: float) -> None:
    """Hold the store for each search in turn; the last time repeats. Its lock gives up after 0.3 s."""
    manager.client.session.timeout = 0.3
    holds = list(seconds)

    def slow(collection, *args):
        with collection.session:
            time.sleep(holds.pop(0) if len(holds) > 1 else holds[0])
            return chroma_results.query_nearest(collection, *args)

    monkeypatch.setattr(chromadb_adapter, "query_nearest", slow)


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
    opened = manager.client.session.epoch
    found = await _adapter(manager).search("passages", QUERY, k=10, filter=WHERE)
    assert [item.id for item in found] == _nearest()
    assert threads and get_ident() not in threads
    assert manager.client.session.epoch == opened + 1  # the lookup and the metric need no opening of their own


@pytest.mark.asyncio
async def test_searches_of_one_store_queue_instead_of_giving_up_on_its_lock(manager, monkeypatch):
    """Each request opens the store with an adapter of its own, which must queue too."""
    _weak_index(manager)
    _slow_search(monkeypatch, manager, 0.1)
    threads = []

    def reopen(**_kwargs):
        threads.append(get_ident())
        return chroma.ChromaDBManager("7", manager.user_embedding_config)

    monkeypatch.setattr(chromadb_adapter, "ChromaDBManager", reopen)
    adapters = [_adapter(manager if number % 2 else None) for number in range(12)]
    found = await asyncio.gather(*(adapter.search("passages", QUERY, k=10, filter=WHERE) for adapter in adapters))
    assert [[item.id for item in results] for results in found] == [_nearest()] * 12
    assert len(threads) == 6 and get_ident() not in threads


@pytest.mark.asyncio
async def test_a_cancelled_search_keeps_its_place_until_it_leaves_the_store(manager, monkeypatch):
    _weak_index(manager)
    _slow_search(monkeypatch, manager, 1, 0)
    adapter = _adapter(manager)
    abandoned = asyncio.create_task(adapter.search("passages", QUERY, k=10, filter=WHERE))
    await asyncio.sleep(0.2)
    abandoned.cancel()
    with pytest.raises(asyncio.CancelledError):
        await abandoned
    assert [item.id for item in await adapter.search("passages", QUERY, k=10, filter=WHERE)] == _nearest()


@pytest.mark.asyncio
async def test_a_failure_after_cancelling_is_not_logged_by_the_event_loop():
    logged = []
    asyncio.get_running_loop().set_exception_handler(lambda _, context: logged.append(context["message"]))

    def fail():
        time.sleep(0.2)
        raise ValueError("private detail")

    abandoned = asyncio.create_task(chroma_results.queue_store_work("7", fail))
    await asyncio.sleep(0.1)
    abandoned.cancel()
    with pytest.raises(asyncio.CancelledError):
        await abandoned
    assert await chroma_results.queue_store_work("7", lambda: "next") == "next"
    gc.collect()
    assert logged == []


@pytest.mark.asyncio
async def test_waiting_for_a_stuck_store_ends(manager, monkeypatch):
    _weak_index(manager)
    _slow_search(monkeypatch, manager, 1, 0)
    monkeypatch.setattr(chroma_results, "STORE_QUEUE_TIMEOUT_S", 0.2, raising=False)
    adapter = _adapter(manager)
    stuck = asyncio.create_task(adapter.search("passages", QUERY, k=10, filter=WHERE))
    await asyncio.sleep(0.1)
    with pytest.raises(ChromaStorageError, match="vector_busy"):
        await adapter.search("passages", QUERY, k=10, filter=WHERE)
    assert [item.id for item in await stuck] == _nearest()


def test_a_discarded_handle_does_not_wait_for_a_search(manager):
    state = chroma._PERSISTENT_CLIENTS[manager._persistent_client_cache_key]
    other = chroma.ChromaDBManager("7", manager.user_embedding_config)
    assert state.ref_count == 2
    held, release = threading.Event(), threading.Event()

    def hold():
        with manager.client.session:
            held.set()
            release.wait(5)

    search = threading.Thread(target=hold)
    search.start()
    try:
        assert held.wait(5)
        started = time.monotonic()
        del other
        assert time.monotonic() - started < 1  # the store's lock gives up after 2 s
        assert state.ref_count == 1
    finally:
        release.set()
        search.join()
    assert manager.client.list_collections() == []


def test_garbage_collection_inside_the_client_lock_cannot_hang(manager):
    """A collection can start anywhere, so also where a thread already holds this lock."""
    for closed in (True, False):
        other = chroma.ChromaDBManager("7", manager.user_embedding_config)
        other.itself = other  # only a collection can free it
        if closed:
            other.close()
        del other

        def collect():
            with chroma._PERSISTENT_CLIENTS_LOCK:
                gc.collect()

        thread = threading.Thread(target=collect, daemon=True)
        thread.start()
        thread.join(10)
        hung = thread.is_alive()
        if hung:
            chroma._PERSISTENT_CLIENTS_LOCK.release()  # or the rest of the run would hang too
        assert not hung
    assert chroma._PERSISTENT_CLIENTS[manager._persistent_client_cache_key].ref_count == 1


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
    monkeypatch.setattr(runtime, "create_embeddings_batch_async", embed)
    threads = _record_threads(monkeypatch, media_embeddings)
    monkeypatch.setattr(chroma, "ChromaDBManager", lambda **_kwargs: threads.append(get_ident()) or manager)

    async def search(collection: str):
        return await media_embeddings.search_embeddings(
            request=media_embeddings.EmbeddingsSearchRequest(
                query="needle", top_k=10, collection=collection, filters=WHERE),
            current_user=SimpleNamespace(id=7),
        )

    opened = manager.client.session.epoch
    assert [item.id for item in (await search("passages")).results] == _nearest()
    assert len(threads) == 2 and get_ident() not in threads
    assert manager.client.session.epoch == opened + 1
    with pytest.raises(HTTPException) as missing:
        await search("absent")
    assert missing.value.status_code == 404
