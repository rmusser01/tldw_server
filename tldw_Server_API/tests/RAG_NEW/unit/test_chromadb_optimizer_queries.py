"""Query identity and batch contracts for the optional optimized Chroma store."""

import threading
from uuid import uuid4

import numpy as np
import pytest

from tldw_Server_API.app.core.RAG.rag_service import chromadb_optimizer as chroma


class RecordingCollection:
    name = "documents"
    tenant = "tenant"
    database = "database"

    def __init__(self):
        self.id = uuid4()
        self.queries = []
        self.add_threads = []
        self.fail_next = False
        self.rows = {}

    def query(self, **kwargs):
        self.queries.append(kwargs)
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("temporary backend failure")
        return {"ids": [[str(self.id)]], "included": kwargs["include"]}

    def count(self):
        return len(self.rows)

    def add(self, *, ids, embeddings, metadatas, documents):
        self.add_threads.append(threading.current_thread())
        self.rows.update(zip(ids, zip(embeddings, metadatas, documents, strict=True), strict=True))

    def get(self, **kwargs):
        return {"metadatas": []}


@pytest.fixture
def optimizer(monkeypatch):
    monkeypatch.setattr(chroma, "CHROMADB_AVAILABLE", True)
    instance = chroma.ChromaDBOptimizer(chroma.ChromaDBOptimizationConfig(prefetch_size=110))
    yield instance
    instance.executor.shutdown()


@pytest.fixture
def recording_store(optimizer):
    store = chroma.OptimizedChromaStore.__new__(chroma.OptimizedChromaStore)
    store.optimizer = optimizer
    store.config = optimizer.config
    store.collection = RecordingCollection()
    return store


@pytest.mark.asyncio
async def test_cache_matches_actual_vector_filters_projection_and_collection(optimizer):
    collection = RecordingCollection()
    other = RecordingCollection()
    filters = {"lang": "en"}
    first = await optimizer.search_with_cache(collection, query_embeddings=[1.0, 0.0], where=filters)
    await optimizer.search_with_cache(collection, query_embeddings=[0.0, 1.0], where=filters)
    projected = await optimizer.search_with_cache(
        collection, query_embeddings=[1.0, 0.0], where=filters, include=["documents"]
    )
    await optimizer.search_with_cache(collection, query_embeddings=[1.0, 0.0], where={"lang": "ja"})
    repeated = await optimizer.search_with_cache(
        collection, query_embeddings=[1.0, 0.0], where=filters, include=["metadatas", "documents", "distances"]
    )
    other_result = await optimizer.search_with_cache(other, query_embeddings=[1.0, 0.0], where=filters)
    assert [len(collection.queries), len(other.queries)] == [4, 1]
    assert repeated == first
    assert other_result["ids"] != first["ids"]
    assert projected["included"] == ["documents"]


@pytest.mark.asyncio
async def test_cache_uses_optimized_limit_and_retries_only_failures(optimizer):
    collection = RecordingCollection()
    collection.fail_next = True
    failed = await optimizer.search_with_cache(collection, "query", n_results=150)
    recovered = await optimizer.search_with_cache(collection, "query", n_results=150)
    repeated = await optimizer.search_with_cache(collection, "query", n_results=200)
    assert failed["ids"] == [[]]
    assert recovered["ids"] == [[str(collection.id)]]
    assert repeated == recovered
    assert [q["n_results"] for q in collection.queries] == [110, 110]


@pytest.mark.asyncio
async def test_failed_search_at_normal_limit_is_retried(optimizer):
    collection = RecordingCollection()
    collection.fail_next = True
    await optimizer.search_with_cache(collection, "query")
    assert (await optimizer.search_with_cache(collection, "query"))["ids"] == [[str(collection.id)]]
    assert len(collection.queries) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(("count", "batch_size"), [(7, 3), (10_001, 5_000)])
async def test_store_adds_corresponding_named_fields_across_batches(recording_store, count, batch_size):
    recording_store.config.batch_size = batch_size
    ids = [f"id-{i}" for i in range(count)]
    embeddings = [[float(i), 1.0] for i in range(count)]
    metadatas = [{"index": i} for i in range(count)]
    documents = [f"row {i}" for i in range(count)]
    assert await recording_store.add_documents(documents, embeddings, metadatas, ids)
    assert recording_store.collection.add_threads
    assert all(t is not threading.main_thread() for t in recording_store.collection.add_threads)
    assert recording_store.collection.rows == dict(
        zip(ids, zip(embeddings, metadatas, documents, strict=True), strict=True)
    )


@pytest.mark.asyncio
async def test_persistent_store_round_trips_batches_and_queries_distinct_neighbors(tmp_path):
    pytest.importorskip("chromadb")
    store = chroma.OptimizedChromaStore(
        str(tmp_path), "audit-documents", chroma.ChromaDBOptimizationConfig(batch_size=1)
    )
    try:
        ids = ["east", "north"]
        vectors = [[1.0, 0.0], [0.0, 1.0]]
        texts = ["East coast", "North pole"]
        metadata = [{"direction": "e"}, {"direction": "n"}]
        assert await store.add_documents(texts, vectors, metadata, ids)
        rows = store.collection.get(ids=ids, include=["embeddings", "documents", "metadatas"])
        assert dict(
            zip(
                rows["ids"],
                zip(rows["embeddings"].tolist(), rows["metadatas"], rows["documents"], strict=True),
                strict=True,
            )
        ) == dict(zip(ids, zip(vectors, metadata, texts, strict=True), strict=True))
        for query, expected in zip(vectors, ids, strict=True):
            result = await store.hybrid_search("", query, [], n_results=1)
            assert [row["id"] for row in result] == [expected]
    finally:
        store.optimizer.executor.shutdown()


@pytest.mark.asyncio
async def test_numpy_vector_and_literal_text_have_separate_cache_entries(optimizer):
    collection = RecordingCollection()
    for text, vector in [
        ("embedding_query", None),
        (None, np.array([0.1, 1.0], dtype=np.float32)),
        ("ignored when vector is set", np.array([0.1, 1.0], dtype=np.float32)),
    ]:
        await optimizer.search_with_cache(collection, query_text=text, query_embeddings=vector)
    assert len(collection.queries) == 2
    assert collection.queries[0]["query_texts"] == ["embedding_query"]
    assert collection.queries[1]["query_embeddings"][0].tolist() == pytest.approx([0.1, 1.0])


@pytest.mark.asyncio
async def test_cache_separates_tenants_and_caches_successful_empty_results(optimizer):
    collection = RecordingCollection()
    other = RecordingCollection()
    other.id = collection.id
    other.tenant = "another tenant"
    for item in (collection, other):
        await optimizer.search_with_cache(item, query_text="needle")
    assert len(other.queries) == 1

    class EmptyCollection(RecordingCollection):
        def query(self, **kwargs):
            self.queries.append(kwargs)
            return {"ids": [[]]}

    empty = EmptyCollection()
    assert await optimizer.search_with_cache(empty, query_text="needle") == {"ids": [[]]}
    assert await optimizer.search_with_cache(empty, query_text="needle") == {"ids": [[]]}
    assert len(empty.queries) == 1


@pytest.mark.asyncio
async def test_legacy_cache_get_and_set_still_match_named_arguments(optimizer):
    cache = optimizer.result_cache
    await cache.set("query", "collection", {"ids": [[]]}, n_results=4)
    assert await cache.get("query", "collection", n_results=4) == {"ids": [[]]}
    assert await cache.get("query", "collection", n_results=2) is None
