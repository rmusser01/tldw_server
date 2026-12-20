import asyncio
import sys
import threading
from types import ModuleType, SimpleNamespace

import pytest

from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager
from tldw_Server_API.app.core.RAG.rag_service import cache_invalidation
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.base import VectorStoreConfig, VectorStoreType
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.chromadb_adapter import (
    ChromaDBAdapter,
    ChromaDBVectorsNotFoundError,
)

OWNER = "71"
SHARED = journal.media_embedding_collection(OWNER)


@pytest.fixture
def owner_config(tmp_path, monkeypatch):
    """Isolate the native owner index and its publication journal."""
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    return {"USER_DB_BASE_DIR": str(tmp_path)}


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("store", ["absent", "other_collection", "shared"])
async def test_trash_fences_older_generation_without_provisioning(owner_config, monkeypatch, store):
    from tldw_Server_API.app.api.v1.utils import rag_cache
    from tldw_Server_API.app.core import config

    monkeypatch.setitem(config.settings, "RAG", {"vector_store_type": "chromadb"})
    monkeypatch.setitem(config.settings, "EMBEDDING_CONFIG", {})
    path = DatabasePaths.resolve_user_chroma_directory(OWNER, base_dir_override=owner_config["USER_DB_BASE_DIR"])
    if store != "absent":
        with ChromaDBManager(OWNER, owner_config) as manager:
            name = SHARED if store == "shared" else "other_collection"
            manager.store_in_chroma(
                name, ["old", "keep"], [[1.0, 0.0], [0.0, 1.0]], ["legacy", "sibling"],
                [{"media_id": "42"}, {"media_id": "43"}],
            )
    generation = journal.reserve_media_generation(OWNER, owner_config)
    invalidations = []

    def record_cache(user, *, namespaces, media_id):
        with journal.media_status_current(OWNER, owner_config, media_id, generation) as settled:
            invalidations.append((namespaces, media_id, bool(settled)))

    monkeypatch.setattr(cache_invalidation, "invalidate_rag_caches", record_cache)
    await rag_cache.delete_media_vectors(SimpleNamespace(id=71), media_id=42)
    assert invalidations == [([OWNER], 42, True)]

    if store == "absent":
        assert not path.exists()
    else:
        with ChromaDBManager(OWNER, owner_config) as manager:
            if store == "shared":
                assert manager.get_collection(SHARED).get()["ids"] == ["sibling"]
            else:
                with pytest.raises(KeyError):
                    manager.get_collection(SHARED)
    with journal.media_status_current(OWNER, owner_config, 42, generation) as superseded:
        assert superseded and superseded["embedding_count"] == 0
    with journal.media_status_current(OWNER, owner_config, 43, generation) as sibling:
        assert sibling is None


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("uncertain", [False, True])
async def test_exact_delete_runs_off_event_loop(owner_config, monkeypatch, uncertain):
    """A live manager must enter and leave the owner session in a worker."""
    adapter = ChromaDBAdapter(VectorStoreConfig(
        store_type=VectorStoreType.CHROMADB, connection_params={}, embedding_dim=2, user_id=OWNER,
    ))
    loop_thread = threading.get_ident()
    workers = []
    delete = journal.delete_media_generation

    def record_delete(manager, media_id):
        result = delete(manager, media_id)
        workers.append(("settled", threading.get_ident()))
        if uncertain:
            raise RuntimeError("lost acknowledgement")
        return result

    def record_cache(user, *, namespaces, media_id):
        workers.append(("cache", threading.get_ident(), namespaces, media_id))

    monkeypatch.setattr(journal, "delete_media_generation", record_delete)
    monkeypatch.setattr(cache_invalidation, "invalidate_rag_caches", record_cache)
    await adapter.initialize()
    with adapter.manager as manager:
        assert await adapter.delete_by_filter(SHARED, {"media_id": "42"}) == 0
        worker = workers[0][1]
        assert worker != loop_thread
        assert workers == [("settled", worker), ("cache", worker, [OWNER], 42)]
        with pytest.raises(KeyError):
            manager.get_collection(SHARED)


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["ids", "drop", "filter", "zero"])
async def test_raw_canonical_delete_requires_invalidation_before_write(owner_config, monkeypatch, mutation):
    adapter = ChromaDBAdapter(VectorStoreConfig(
        store_type=VectorStoreType.CHROMADB, connection_params={}, embedding_dim=2, user_id=OWNER,
    ))
    seen = []

    def unavailable(manager, media_ids=None):
        seen.append((manager.user_id, media_ids))
        raise RuntimeError("proof unavailable")

    await adapter.initialize()
    with adapter.manager as manager:
        key = "media_42_chunk_0"
        manager.store_in_chroma(SHARED, ["old"], [[1.0, 0.0]], [key], [{"media_id": "42"}])
        monkeypatch.setattr(journal, "invalidate_media_proofs", unavailable)
        if mutation == "filter":
            assert await adapter.delete_by_filter(SHARED, {"media_id": {"$eq": "42"}}) == 0
        elif mutation == "zero":
            assert await adapter.delete_by_filter(SHARED, {"media_id": "0"}) == 0
        else:
            with pytest.raises(ChromaDBVectorsNotFoundError):
                await adapter.delete_vectors(SHARED, [key, "missing"])
            with pytest.raises(RuntimeError, match="proof unavailable"):
                if mutation == "ids":
                    await adapter.delete_vectors(SHARED, [key])
                else:
                    await adapter.delete_collection(SHARED)
        assert seen == [(OWNER, {42} if mutation == "ids" else None)]
        assert manager.get_collection(SHARED).get()["ids"] == [key]


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["ids", "filter", "missing", "stalled"])
@pytest.mark.parametrize("native_limit", [256, 32])
async def test_canonical_delete_pages(owner_config, monkeypatch, mutation, native_limit):
    """Enforce native bounds, validation before mutation, and offset-zero progress."""
    adapter = ChromaDBAdapter(VectorStoreConfig(
        store_type=VectorStoreType.CHROMADB, connection_params={}, embedding_dim=2, user_id=OWNER,
    ))
    await adapter.initialize()
    with adapter.manager as manager:
        collection = manager.get_or_create_collection(SHARED)
        ids = [f"media_42_chunk_{i}" for i in range(129)]
        collection.upsert(
            ids=ids + ["sibling"], embeddings=[[1.0, 0.0]] * 130,
            metadatas=[{"kind": "remove"}] * 129 + [{"kind": "keep"}],
        )
        monkeypatch.setattr(manager.client, "get_collection", lambda name: collection)
        monkeypatch.setattr(manager.client, "get_max_batch_size", lambda: native_limit)
        get, delete = collection.get, collection.delete
        reads, writes, retired = [], [], []
        size = min(128, native_limit)

        def read_page(**kwargs):
            if "ids" in kwargs:
                reads.append(len(kwargs["ids"]))
            else:
                reads.append(kwargs.get("limit"))
                if kwargs.get("offset", 0) != 0 or len(reads) > 20:
                    pytest.fail("filter did not drain from offset zero")
            return get(**kwargs)

        def delete_page(**kwargs):
            writes.append(len(kwargs.get("ids", [])))
            if mutation != "stalled":
                return delete(**kwargs)

        monkeypatch.setattr(collection, "get", read_page)
        monkeypatch.setattr(collection, "delete", delete_page)
        monkeypatch.setattr(journal, "invalidate_media_proofs", lambda manager, affected: retired.append(affected))
        if mutation == "missing":
            with pytest.raises(ChromaDBVectorsNotFoundError) as exc:
                await adapter.delete_vectors(SHARED, ["first", *ids, "last"])
            assert exc.value.missing == ["first", "last"]
            assert not retired and not writes
        elif mutation == "ids":
            await adapter.delete_vectors(SHARED, ids)
        else:
            assert await adapter.delete_by_filter(SHARED, {"kind": "remove"}) == 0

        assert reads and all(0 < count <= size for count in reads)
        if mutation == "stalled":
            assert writes == [size]
        if mutation in ("ids", "filter"):
            assert retired == [{42} if mutation == "ids" else None]
            assert writes == [size] * (129 // size) + [1]
            assert get(include=[])["ids"] == ["sibling"]
        else:
            assert collection.count() == 130


def test_chromadb_delete_by_filter_stub(monkeypatch):


     # Force in-memory Chroma stub to avoid external dependencies
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "true")
    # Provide a dummy chromadb module so that ChromaDB_Library can import it
    chroma_mod = ModuleType("chromadb")
    chroma_cfg = ModuleType("chromadb.config")
    # Minimal Settings shim
    class _Settings:
        def __init__(self, **kwargs):
            self.kw = kwargs
    chroma_cfg.Settings = _Settings
    chroma_mod.config = chroma_cfg
    # Minimal Client shim (won't be used under FORCE_STUB)
    class _Client:
        def __init__(self, *a, **k):
            pass
    chroma_mod.Client = _Client
    chroma_mod.PersistentClient = _Client
    monkeypatch.setitem(sys.modules, "chromadb", chroma_mod)
    monkeypatch.setitem(sys.modules, "chromadb.config", chroma_cfg)

    # Build adapter
    cfg = VectorStoreConfig(
        store_type=VectorStoreType.CHROMADB,
        connection_params={"embedding_config": {}},
        embedding_dim=8,
        user_id="stubuser",
    )
    adapter = ChromaDBAdapter(cfg)

    async def _run():
        await adapter.initialize()
        coll = "stub_collection_delete"
        await adapter.create_collection(coll, metadata={"embedding_dimension": 8})

        # Insert 3 items
        ids = ["a", "b", "c"]
        vecs = [[0.0]*8, [0.1]*8, [0.2]*8]
        docs = ["", "", ""]
        metas = [
            {"media_id": "42", "kind": "chunk"},
            {"media_id": "42", "kind": "chunk"},
            {"media_id": "43", "kind": "chunk"},
        ]
        await adapter.upsert_vectors(coll, ids, vecs, docs, metas)

        # Delete by filter
        deleted = await adapter.delete_by_filter(coll, {"media_id": "42"})
        # Chroma adapter returns 0 (count unknown), but deletion should succeed
        assert isinstance(deleted, int)

        # Verify remaining id is 'c'
        page = await adapter.list_vectors_paginated(coll, limit=10, offset=0)  # type: ignore[attr-defined]
        items = (page or {}).get("items", [])
        remaining = {it.get("id") for it in items}
        assert remaining == {"c"}

    asyncio.run(_run())
