"""Compaction against managed Media tombstones and the staged Chroma layout."""

import asyncio
import json
from contextlib import closing, contextmanager
from functools import partial
from types import SimpleNamespace

import pytest
from loguru import logger

from tldw_Server_API.app.api.v1.endpoints import media_embeddings as routes
from tldw_Server_API.app.api.v1.utils import rag_cache
from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
from tldw_Server_API.app.core.DB_Management.scope_context import get_scope, scoped_context
from tldw_Server_API.app.core.Embeddings import media_embeddings, provider_runtime
from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager
from tldw_Server_API.app.core.Embeddings.services import jobs_worker
from tldw_Server_API.app.core.Embeddings.services import vector_compactor as vc

pytestmark = pytest.mark.asyncio
_OWNER = "71"
_SHARED = "user_71_media_embeddings"


@pytest.fixture(autouse=True)
def isolated_store(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "1")
    monkeypatch.delenv("MEDIA_DB_PATH", raising=False)
    monkeypatch.setitem(jobs_worker.settings, "USER_DB_BASE_DIR", str(tmp_path))


def _manager(owner=_OWNER):
    return ChromaDBManager(user_id=owner, user_embedding_config=jobs_worker._embedding_config_for_user())


@contextmanager
def _media():
    with managed_media_database(client_id=_OWNER, db_path=str(DatabasePaths.get_media_db_path(_OWNER))) as db:
        yield db


def _add(db, name, owner=71):
    mid, *_ = db.add_media_with_keywords(
        title=name,
        url=f"urn:compact:{name}",
        media_type="document",
        content=name,
        owner_user_id=owner,
    )
    return mid


def _seed(manager, name, ids):
    collection = manager.get_or_create_collection(name)
    collection.upsert(
        ids=[f"row-{mid}" for mid in ids],
        documents=[f"document-{mid}" for mid in ids],
        embeddings=[[1.0, 0.0] for _ in ids],
        metadatas=[{"media_id": str(mid)} for mid in ids],
    )
    return collection


def _tombstones(manager):
    with manager.storage_access(), manager.media_publication_database() as db:
        rows = db.execute("SELECT media FROM published_detail WHERE tombstone=1 ORDER BY media")
        return [mid for (mid,) in rows]


async def _store(mid):
    job = f"storage-{mid}"
    directory = jobs_worker._artifact_dir(_OWNER, None, mid, job)
    chunks = [{"text": f"chunk {mid}", "start": 0, "end": 7}]
    (directory / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")
    (directory / "embeddings.json").write_text("[[1.0, 0.0]]", encoding="utf-8")
    result = await jobs_worker._handle_storage_job(
        {"uuid": job},
        {"media_generation": 1},
        media_id=mid,
        user_id=_OWNER,
        embedding_model="fixture",
        embedding_provider="local",
        root_uuid=None,
    )
    assert result["embedding_count"] == 1


@pytest.mark.integration
@pytest.mark.parametrize("sweep", [False, True], ids=["explicit", "compactor"])
@pytest.mark.parametrize("existing", [True, False], ids=["existing", "absent"])
async def test_delete_fences_suspended_publication(monkeypatch, sweep, existing):
    """Finish a deletion between generation reservation and the provider response."""
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    with _media() as db:
        mid = _add(db, "suspended")
        sibling = _add(db, "kept")
    if existing:
        with closing(_manager()) as manager:
            assert manager.is_persistent
            _seed(manager, _SHARED, [mid, sibling])
    path = DatabasePaths.resolve_user_chroma_directory(_OWNER)
    config = media_embeddings._user_embedding_config()
    observed = []

    async def delayed_provider(texts, **kwargs):
        if sweep:
            with _media() as db:
                assert db.soft_delete_media(mid)
            observed.append(await vc.compact_once(_OWNER))
        else:
            await asyncio.to_thread(routes._delete_stored_embeddings, mid, _OWNER)
        observed.append(path.exists())
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", delayed_provider)
    monkeypatch.setattr(
        media_embeddings, "chunk_media_content",
        lambda *_: [{"text": "late", "index": 0, "start": 0, "end": 4}],
    )
    result = await media_embeddings.generate_embeddings_for_media(
        mid, {"media_item": {}, "content": "late"}, "fixture", "openai", 10, 0, _OWNER
    )
    assert observed == ([int(existing)] if sweep else []) + [existing]
    assert result.get("superseded") and result["embedding_count"] == 0
    if existing:
        with closing(_manager()) as manager:
            assert manager.get_collection(_SHARED).get()["ids"] == [f"row-{sibling}"]
    if sweep:
        later = journal.reserve_media_generation(_OWNER, config)
        assert await vc.compact_once(_OWNER) == 0
        with journal.media_status_current(_OWNER, config, mid, later) as superseded:
            assert superseded is None


@pytest.mark.integration
@pytest.mark.parametrize("entry", ["compactor", "endpoint", "trash"])
async def test_every_deletion_removes_a_large_item_without_copying_it(monkeypatch, entry):
    """The rollback budget of a workspace write must never keep a person's deleted text searchable."""
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    monkeypatch.setitem(jobs_worker.settings, "RAG", {"vector_store_type": "chromadb"})
    with _media() as db:
        mid, sibling = _add(db, "large"), _add(db, "kept")
        with closing(_manager()) as manager:
            shared = _seed(manager, _SHARED, [sibling])
            for start in range(0, 1100, 100):
                shared.upsert(
                    ids=[f"large-{i}" for i in range(start, start + 100)], documents=["large"] * 100,
                    embeddings=[[1.0, 0.0]] * 100, metadatas=[{"media_id": str(mid)}] * 100,
                )

        def copied(*args):
            raise AssertionError("copied old vectors")

        monkeypatch.setattr(journal, "_undo_rows", copied)
        user = SimpleNamespace(id=71)
        if entry == "compactor":
            assert db.soft_delete_media(mid)
            assert await vc.compact_once(_OWNER) == 1
        elif entry == "endpoint":
            assert (await routes.delete_embeddings(mid, db, user))["status"] == "success"
        else:
            await rag_cache.delete_media_vectors(user, media_id=mid)
    with closing(_manager()) as manager:
        assert manager.get_collection(_SHARED).get()["ids"] == [f"row-{sibling}"]
        assert _tombstones(manager) == [mid]


@pytest.mark.integration
async def test_trash_fences_late_work_even_if_its_first_delete_fails(monkeypatch):
    """Trash hides the error and no later pass visits the item, so this is the only chance to fence it."""
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    monkeypatch.setitem(jobs_worker.settings, "RAG", {"vector_store_type": "chromadb"})
    with _media() as db:
        mid, sibling = _add(db, "trashed"), _add(db, "kept")
    with closing(_manager()) as manager:
        _seed(manager, _SHARED, [mid, sibling])
    late = journal.reserve_media_generation(_OWNER, media_embeddings._user_embedding_config())
    delete, calls = journal.delete_media_vector_ids, []

    def fail_once(collection, ids):
        calls.append(ids)
        if len(calls) == 1:
            raise OSError("simulated native error")
        delete(collection, ids)

    monkeypatch.setattr(journal, "delete_media_vector_ids", fail_once)
    await rag_cache.delete_media_vectors(SimpleNamespace(id=71), media_id=mid)
    assert len(calls) == 2
    with closing(_manager()) as manager:
        with pytest.raises(journal.MediaGenerationSuperseded):
            manager.publish_media_vectors(
                mid, late, texts=["late"], embeddings=[[1.0, 0.0]],
                metadatas=[{"media_id": str(mid)}], model="fixture",
            )
        assert manager.get_collection(_SHARED).get()["ids"] == [f"row-{sibling}"]


@pytest.mark.integration
async def test_settled_tombstones_cost_one_query_per_page_until_rows_return(monkeypatch):
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    with _media() as db:
        ids = [_add(db, f"settled-{i}") for i in range(3)]
        for mid in ids:
            assert db.soft_delete_media(mid)
    with closing(_manager()) as manager:
        _seed(manager, _SHARED, ids)
    assert await vc.compact_once(_OWNER) == 1

    opened, deletions = [], []
    database, delete = ChromaDBManager.media_publication_database, journal._delete

    def count(manager):
        opened.append(manager)
        return database(manager)

    def record(db, owner, media_id, *args, **kwargs):
        deletions.append(media_id)
        return delete(db, owner, media_id, *args, **kwargs)

    monkeypatch.setattr(ChromaDBManager, "media_publication_database", count)
    monkeypatch.setattr(journal, "_delete", record)
    assert await vc.compact_once(_OWNER) == 0
    assert len(opened) == 1 and deletions == []

    # A writer that ignores the journal can still store a deleted item's rows.
    with closing(_manager()) as manager:
        _seed(manager, _SHARED, [ids[1]])
    assert await vc.compact_once(_OWNER) == 1
    assert ids[1] in deletions
    with closing(_manager()) as manager:
        assert manager.get_collection(_SHARED).count() == 0


@pytest.mark.integration
@pytest.mark.parametrize("postgres", [False, pytest.param(True, marks=pytest.mark.postgres)], ids=["sqlite", "pg"])
@pytest.mark.parametrize("existing", [True, False], ids=["existing", "absent"])
async def test_redelete_fences_work_reserved_after_restore(request, monkeypatch, postgres, existing):
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    config = media_embeddings._user_embedding_config()
    if postgres:
        backend = request.getfixturevalue("pg_restricted_backend")
        monkeypatch.setattr(vc, "managed_media_database", partial(managed_media_database, backend=backend))
    path = DatabasePaths.get_media_db_path(_OWNER)
    with scoped_context(user_id=71), vc.managed_media_database(client_id=_OWNER, db_path=str(path)) as db:
        mid = _add(db, "restored")
        if existing:
            with closing(_manager()) as manager:
                _seed(manager, _SHARED, [mid])
        assert db.soft_delete_media(mid)
        assert await vc.compact_once(_OWNER) == int(existing)
        # Simulate a restore of a soft-deleted row (not the separate trash flag).
        with scoped_context(user_id=71, is_admin=True):
            db.execute_query(
                "UPDATE Media SET deleted = ?, version = version + 1 WHERE id = ? AND owner_user_id = ?",
                (False, mid, 71), commit=True,
            )
        assert db.get_media_by_id(mid)
        delayed = journal.reserve_media_generation(_OWNER, config)
        assert db.soft_delete_media(mid)
        with scoped_context(user_id=71, is_admin=True):
            deleted = db.get_media_by_id(mid, include_deleted=True)
        assert vc.list_media_vector_tombstones(
            db, owner_id=71, after_id=0, limit=1, include_revisions=True
        ) == [(mid, f"{deleted['uuid']}:{deleted['version']}")]
        assert await vc.compact_once(_OWNER) == 0
        later = journal.reserve_media_generation(_OWNER, config)
        assert await vc.compact_once(_OWNER) == 0
        with journal.media_status_current(_OWNER, config, mid, later) as superseded:
            assert superseded is None
    if not existing:
        assert not DatabasePaths.resolve_user_chroma_directory(_OWNER).exists()
    with closing(_manager()) as manager, pytest.raises(journal.MediaGenerationSuperseded):
        assert manager.is_persistent
        manager.publish_media_vectors(
            mid, delayed, texts=["late"], embeddings=[[1.0, 0.0]], model="fixture",
            metadatas=[{"media_id": str(mid)}],
        )


@pytest.mark.unit
async def test_legacy_cleanup_respects_lower_native_limit(monkeypatch):
    with _media() as db:
        mid = _add(db, "legacy-pages")
        assert db.soft_delete_media(mid)
    with closing(_manager()) as manager:
        legacy = manager.get_or_create_collection(f"user_71_media_{mid}")
        legacy.upsert(
            ids=[f"row-{i}" for i in range(5)], documents=["legacy"] * 5,
            embeddings=[[1.0, 0.0]] * 5, metadatas=[{"media_id": str(mid)}] * 5,
        )
        monkeypatch.setattr(legacy, "max_batch_size", 2, raising=False)
        batches = []
        delete = legacy.delete

        def bounded_delete(*, ids):
            batches.append(len(ids))
            delete(ids=ids)

        monkeypatch.setattr(legacy, "delete", bounded_delete)
        assert await vc.compact_once(_OWNER) == 1
        assert batches == [2, 2, 1]
        assert legacy.count() == 0


@pytest.mark.integration
async def test_alternate_write_retires_only_affected_proof_and_cache_then_reset_clears_all(monkeypatch):
    from tldw_Server_API.app.core.DB_Management.media_vector_proof import VectorProvenance
    from tldw_Server_API.app.core.RAG.rag_service import cache_invalidation

    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    config = media_embeddings._user_embedding_config()
    with closing(_manager()) as manager:
        for mid in (1, 2):
            generation = journal.reserve_media_generation(_OWNER, config)
            manager.publish_media_vectors(
                mid, generation, texts=["old"], embeddings=[[1.0, 0.0]], model="fixture",
                metadatas=[{
                    "media_id": str(mid), "chunk_id": "42", "chunk_index": 0,
                    "embedding_model": "fixture", "embedding_provider": "local",
                }],
                provenance=VectorProvenance(f"stable-{mid}", "rev", "space", f"job-{mid}", 1, ("42",), "local"),
            )
    assert set(journal.read_proofs(_OWNER, [1, 2], config=config)) == {1, 2}
    invalidated = []

    def record(current_user, *, namespaces, media_id=None):
        invalidated.append((namespaces, media_id))

    async def embed(**kwargs):
        return [[0.0, 1.0]]

    monkeypatch.setattr(cache_invalidation, "invalidate_rag_caches", record)
    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", embed)
    monkeypatch.setattr(
        media_embeddings, "chunk_media_content",
        lambda *_: [{"text": "new", "index": 0, "start": 0, "end": 3}],
    )
    result = await media_embeddings.generate_embeddings_for_media(
        1, {"media_item": {}, "content": "new"}, "fixture", "openai", 10, 0, _OWNER, replace_media=False
    )
    assert result["status"] == "success"
    with closing(_manager()) as manager:
        assert manager.get_collection(_SHARED).get(ids=["media_1_chunk_0"])["documents"] == ["new"]
    assert set(journal.read_proofs(_OWNER, [1, 2], config=config)) == {2}
    assert invalidated == [([_OWNER], 1)]
    with closing(_manager()) as manager:
        manager.reset_chroma_collection(_SHARED)
    assert not journal.read_proofs(_OWNER, [1, 2], config=config)
    assert invalidated[-1] == ([_OWNER], None)


@pytest.mark.integration
@pytest.mark.parametrize("mutation", ["store", "delete_ids"])
def test_storage_failure_log_names_our_code_but_not_other_text(monkeypatch, mutation):
    from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaStorageError

    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    lines = []
    with closing(_manager()) as manager:
        key = "media_1_chunk_0"
        manager.store_in_chroma(_SHARED, ["prior"], [[1.0, 0.0]], [key], [{"media_id": "1"}])
        sink = logger.add(lambda message: lines.append(message.record["message"]), level="ERROR")
        try:
            for failure in (ChromaStorageError("vector_closed", retryable=True), RuntimeError("private text")):

                def refuse(manager, media_ids=None, failure=failure):
                    raise failure

                monkeypatch.setattr(journal, "invalidate_media_proofs", refuse)
                with pytest.raises(RuntimeError):
                    if mutation == "store":
                        manager.store_in_chroma(_SHARED, ["changed"], [[0.0, 1.0]], [key], [{"media_id": "2"}])
                    else:
                        manager.delete_from_collection([key], _SHARED)
        finally:
            logger.remove(sink)
    text = "\n".join(lines)
    assert "(ChromaStorageError: vector_closed)" in text
    assert "(RuntimeError)" in text
    assert "private text" not in text


@pytest.mark.integration
@pytest.mark.parametrize("mutation", ["store", "delete_ids", "reset", "drop"])
async def test_canonical_mutations_require_invalidation_before_writing(monkeypatch, mutation):
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    seen = []

    def unavailable(manager, media_ids=None):
        seen.append((manager.user_id, media_ids))
        raise RuntimeError("proof unavailable")

    with closing(_manager()) as manager:
        assert manager.is_persistent
        key = "media_1_chunk_0"
        manager.store_in_chroma(_SHARED, ["prior"], [[1.0, 0.0]], [key], [{"media_id": "1"}])
        monkeypatch.setattr(journal, "invalidate_media_proofs", unavailable, raising=False)
        with pytest.raises(RuntimeError) as failure:
            if mutation == "store":
                manager.store_in_chroma(_SHARED, ["changed"], [[0.0, 1.0]], [key], [{"media_id": "2"}])
            elif mutation == "delete_ids":
                manager.delete_from_collection([key], _SHARED)
            elif mutation == "reset":
                manager.reset_chroma_collection(_SHARED)
            else:
                manager.delete_collection(_SHARED)
        # Writes and ID deletes keep the reason out of their own message.
        refused = failure.value.__cause__ if mutation in {"store", "delete_ids"} else failure.value
        assert str(refused) == "proof unavailable"
        assert seen == [(_OWNER, {"store": {1, 2}, "delete_ids": {1}}.get(mutation))]
        assert manager.get_collection(_SHARED).get()["documents"] == ["prior"]


@pytest.mark.integration
@pytest.mark.parametrize("stub", ["0", "1"], ids=["native", "memory"])
async def test_compact_once_deletes_vectors(monkeypatch, stub):
    monkeypatch.setenv("CHROMADB_FORCE_STUB", stub)
    with _media() as db:
        deleted = _add(db, "deleted")
        active = _add(db, "active")
        await _store(deleted)
        await _store(active)
        with closing(_manager()) as manager:
            assert manager.is_persistent == (stub == "0")
            shared = manager.get_collection(_SHARED)
            assert shared.count() == 2
            before = shared.get(where={"media_id": str(active)})
        assert db.soft_delete_media(deleted)

    assert await vc.compact_once(_OWNER) == 1
    with closing(_manager()) as manager:
        assert manager.get_collection(_SHARED).get() == before
        assert [getattr(c, "name", c) for c in manager.list_collections()] == [_SHARED]
    assert await vc.compact_once(_OWNER) == 0


@pytest.mark.unit
async def test_existing_legacy_only_and_owner_isolation():
    with _media() as db:
        old, missing, active = [_add(db, name) for name in ("old", "missing", "active")]
        assert db.soft_delete_media(old)
        assert db.soft_delete_media(missing)
    with closing(_manager()) as manager, closing(_manager("72")) as other:
        name = f"user_71_media_{old}"
        legacy = _seed(manager, name, [old, active])
        neighbor = _seed(other, "user_72_media_embeddings", [old])
        assert await vc.compact_once(_OWNER) == 1
        assert legacy.get()["ids"] == [f"row-{active}"]
        assert neighbor.count() == 1
        assert [c.name for c in manager.list_collections()] == [name]
        assert await vc.compact_once(_OWNER) == 0


@pytest.mark.unit
@pytest.mark.parametrize("failure", ["exception", "incomplete"])
async def test_partial_failure_is_reported_finished_and_fenced(monkeypatch, failure):
    with _media() as db:
        ids = [_add(db, name) for name in ("one", "two")]
        for mid in ids:
            assert db.soft_delete_media(mid)
    with closing(_manager()) as manager:
        shared = _seed(manager, _SHARED, ids)
        legacy = _seed(manager, f"user_71_media_{ids[0]}", [ids[0]])
        original = shared.delete
        failed = set()

        def fail(**kwargs):
            # Fail only the forward delete for each generation, never its undo.
            keys = tuple(kwargs["ids"])
            if keys in failed:
                return original(**kwargs)
            failed.add(keys)
            if failure == "exception":
                raise RuntimeError("simulated failure")
            # Simulate a native delete returning without removing the requested ID.
            return None

        warnings = []
        sink = logger.add(warnings.append, level="WARNING")
        try:
            with monkeypatch.context() as patch:
                patch.setattr(shared, "delete", fail)
                assert await vc.compact_once(_OWNER) == 1
        finally:
            logger.remove(sink)
        assert any(_SHARED in line for line in warnings)
        # Undoing a failed deletion finishes it, and its fence was recorded before it began.
        assert shared.count() == 0 and legacy.count() == 0
        assert _tombstones(manager) == ids
        assert await vc.compact_once(_OWNER) == 0


@pytest.mark.unit
@pytest.mark.parametrize("stub", ["0", "1"])
async def test_absent_owner_store_is_not_provisioned(monkeypatch, stub):
    monkeypatch.setenv("CHROMADB_FORCE_STUB", stub)
    with _media() as db:
        assert db.soft_delete_media(_add(db, "absent"))
    path = DatabasePaths.resolve_user_chroma_directory(_OWNER)
    assert not path.exists()
    assert await vc.compact_once(_OWNER) == 0
    assert not path.exists()
    assert not journal.journal_path(path).exists()


@pytest.mark.postgres
async def test_postgres_tombstone_read_is_owner_scoped_and_restores_caller(pg_restricted_backend, monkeypatch):
    open_pg = partial(managed_media_database, backend=pg_restricted_backend)

    @contextmanager
    def check_worker_scope(**kwargs):
        previous = get_scope()
        with open_pg(**kwargs) as db:
            yield db
            assert get_scope() is previous

    monkeypatch.setattr(vc, "managed_media_database", check_worker_scope)
    ids = []
    for owner in (71, 72):
        with scoped_context(user_id=owner), open_pg(client_id=str(owner), db_path=":memory:") as db:
            mid = _add(db, f"page-{owner}", owner)
            assert db.soft_delete_media(mid)
            ids.append(mid)
    with scoped_context(user_id=71, is_admin=True):
        with open_pg(client_id="legacy", db_path=":memory:") as db:
            missing_owner = _add(db, "unassigned", None)
        with open_pg(client_id=_OWNER, db_path=":memory:") as db:
            assert db.soft_delete_media(missing_owner)
            tombstone = db.get_media_by_id(missing_owner, include_deleted=True)
            assert tombstone["owner_user_id"] is None and tombstone["client_id"] == _OWNER
            ids.append(missing_owner)
    with closing(_manager()) as manager, scoped_context(user_id=72):
        shared = _seed(manager, _SHARED, ids)
        caller = get_scope()
        assert await vc.compact_once(_OWNER) == 1
        assert get_scope() is caller
        assert sorted(shared.get()["ids"]) == sorted(f"row-{mid}" for mid in ids[1:])


@pytest.mark.unit
async def test_managed_pages_bound_work_and_count_shared_collection_once(monkeypatch):
    with _media() as db:
        ids = [_add(db, f"doc-{i}") for i in range(5)]
        for mid in ids:
            assert db.soft_delete_media(mid)

    closed = []
    deletions = []
    pages = []
    read = vc.list_media_vector_tombstones

    def tracked_page(*args, **kwargs):
        page = read(*args, **kwargs)
        if kwargs.get("include_revisions"):
            pages.append([mid for mid, _ in page])
        return page

    @contextmanager
    def tracked_database(**options):
        assert options["client_id"] == "embeddings_vector_compactor"
        assert options["initialize"] is False
        assert options["suppress_close_exceptions"]
        with managed_media_database(**options) as db:
            yield db
        closed.append(options["db_path"])

    monkeypatch.setattr(vc, "managed_media_database", tracked_database)
    monkeypatch.setattr(vc, "list_media_vector_tombstones", tracked_page)
    monkeypatch.setattr(vc, "_PAGE_SIZE", 2, raising=False)
    with closing(_manager()) as manager:
        shared = _seed(manager, _SHARED, ids)
        delete = shared.delete

        def remove(*, ids):
            deletions.append(list(ids))
            delete(ids=ids)

        monkeypatch.setattr(shared, "delete", remove)
        assert await vc.compact_once(_OWNER) == 1
        assert shared.count() == 0
        assert pages == [ids[:2], ids[2:4], ids[4:]]
        # Database reads are paged, but each Media item commits its own tombstone.
        assert deletions == [[f"row-{mid}"] for mid in ids]
        assert closed and set(closed) == {str(DatabasePaths.get_media_db_path(_OWNER))}


@pytest.mark.unit
async def test_ambiguous_write_invalidates_cache_even_if_count_is_zero(monkeypatch):
    from tldw_Server_API.app.core.RAG.rag_service import cache_invalidation

    with _media() as db:
        mid = _add(db, "ambiguous")
        assert db.soft_delete_media(mid)
    invalidated = []
    with closing(_manager()) as manager:
        shared = _seed(manager, _SHARED, [mid])
        original = shared.delete

        acknowledged = False

        def lost_ack(**kwargs):
            nonlocal acknowledged
            original(**kwargs)
            if not acknowledged:
                acknowledged = True
                raise RuntimeError("delete applied but acknowledgement lost")

        def record(current_user, namespaces, **kwargs):
            invalidated.extend(namespaces)

        monkeypatch.setattr(cache_invalidation, "invalidate_rag_caches", record)
        with monkeypatch.context() as patch:
            patch.setattr(shared, "delete", lost_ack)
            assert await vc.compact_once(_OWNER) == 0
        assert shared.count() == 0  # Deleted text is never put back.
        assert invalidated == [_OWNER]
        assert _tombstones(manager) == [mid]
        assert await vc.compact_once(_OWNER) == 0


@pytest.mark.unit
async def test_failed_legacy_discovery_does_not_block_shared_and_retries(monkeypatch):
    with _media() as db:
        mid = _add(db, "listing")
        assert db.soft_delete_media(mid)
    with closing(_manager()) as manager:
        shared = _seed(manager, _SHARED, [mid])
        legacy = _seed(manager, f"user_71_media_{mid}", [mid])

        def unavailable(self):
            raise RuntimeError("catalog unavailable")

        with monkeypatch.context() as patch:
            patch.setattr(ChromaDBManager, "list_collections", unavailable)
            assert await vc.compact_once(_OWNER) == 1
        assert shared.count() == 0 and legacy.count() == 1
        assert await vc.compact_once(_OWNER) == 1
        assert legacy.count() == 0


@pytest.mark.unit
async def test_recheck_tombstone_after_waiting_for_storage(monkeypatch):
    with _media() as db:
        mid = _add(db, "recovered")
        assert db.soft_delete_media(mid)
    with closing(_manager()) as manager:
        shared = _seed(manager, _SHARED, [mid])
        read = vc.list_media_vector_tombstones
        responses = []

        def restored_after_discovery(*args, **kwargs):
            current = read(*args, **kwargs) if not responses else []
            responses.append(current)
            return current

        monkeypatch.setattr(vc, "list_media_vector_tombstones", restored_after_discovery)
        assert await vc.compact_once(_OWNER) == 0
        assert responses == [[mid], []]
        assert shared.count() == 1


@pytest.mark.integration
@pytest.mark.parametrize("stub", ["0", "1"], ids=["native", "memory"])
async def test_shared_collection_intersects_membership_with_scope(monkeypatch, stub):
    """Keep a matching ID in a different scope and an unrelated ID out of the result."""
    monkeypatch.setenv("CHROMADB_FORCE_STUB", stub)
    with closing(_manager()) as manager:
        assert manager.is_persistent == (stub == "0")
        shared = manager.get_or_create_collection(_SHARED)
        shared.upsert(
            ids=["target", "other-scope", "other-id"],
            documents=["first", "second", "third"],
            embeddings=[[1.0, 0.0]] * 3,
            metadatas=[
                {"media_id": "1", "scope": "a"},
                {"media_id": "2", "scope": "b"},
                {"media_id": "3", "scope": "a"},
            ],
        )
        where = {"$and": [{"media_id": {"$in": ["1", "2"]}}, {"scope": "a"}]}
        assert shared.get(where=where)["ids"] == ["target"]
