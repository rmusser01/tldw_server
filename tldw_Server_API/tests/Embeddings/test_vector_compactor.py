"""Compaction against managed Media tombstones and the staged Chroma layout."""

import json
from contextlib import closing, contextmanager
from functools import partial

import pytest
from loguru import logger

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
from tldw_Server_API.app.core.DB_Management.scope_context import get_scope, scoped_context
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
async def test_partial_failure_is_reported_and_retried(monkeypatch, failure):
    with _media() as db:
        ids = [_add(db, name) for name in ("one", "two")]
        for mid in ids:
            assert db.soft_delete_media(mid)
    with closing(_manager()) as manager:
        shared = _seed(manager, _SHARED, ids)
        legacy = _seed(manager, f"user_71_media_{ids[0]}", [ids[0]])
        original = shared.delete

        def fail(**kwargs):
            if failure == "exception":
                raise RuntimeError("simulated failure")
            original(ids=[f"row-{ids[0]}"])

        warnings = []
        sink = logger.add(warnings.append, level="WARNING")
        try:
            with monkeypatch.context() as patch:
                patch.setattr(shared, "delete", fail)
                assert await vc.compact_once(_OWNER) == 1
        finally:
            logger.remove(sink)
        assert any(_SHARED in line for line in warnings)
        assert shared.count() > 0 and legacy.count() == 0
        assert await vc.compact_once(_OWNER) == 1
        assert shared.count() == 0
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

    @contextmanager
    def tracked_database(**options):
        assert options["client_id"] == "embeddings_vector_compactor"
        assert options["initialize"] is False
        assert options["suppress_close_exceptions"]
        with managed_media_database(**options) as db:
            yield db
        closed.append(options["db_path"])

    monkeypatch.setattr(vc, "managed_media_database", tracked_database)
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
        assert [len(batch) for batch in deletions] == [2, 2, 1]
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

        def lost_ack(**kwargs):
            original(**kwargs)
            raise RuntimeError("delete applied but acknowledgement lost")

        def record(current_user, namespaces, **kwargs):
            invalidated.extend(namespaces)

        monkeypatch.setattr(cache_invalidation, "invalidate_rag_caches", record)
        monkeypatch.setattr(shared, "delete", lost_ack)
        assert await vc.compact_once(_OWNER) == 0
        assert shared.count() == 0
        assert invalidated == [_OWNER]
        assert await vc.compact_once(_OWNER) == 0
        assert invalidated == [_OWNER]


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
