"""Regression tests for retroactive review Important findings (TASK-18043: #4952 #5128 #5144 #5206 #5215)."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Chatbooks.chatbook_models import (
    ChatbookVersion,
    ConflictResolution,
    ContentType,
    ImportJob,
    ImportStatus,
)
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.Chatbooks.services import jobs_worker
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, InputError
from tldw_Server_API.app.core.DB_Management.chacha.postgres_note_schema_contracts import (
    POSTGRES_CORE_INDEX_STATEMENTS,
)
from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations.media_module import MediaModule
from tldw_Server_API.app.core.RAG.rag_service.database_retrievers import (
    MediaDBRetriever,
    MultiDatabaseRetriever,
    NotesDBRetriever,
    RetrievalConfig,
)
from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# PR #4952 & #5144: MediaDBRetriever & MultiDatabaseRetriever vector-store close
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_media_and_multi_retriever_aclose_releases_vector_store_when_media_db_not_owned() -> None:
    closed_async = 0

    class _FakeAsyncVectorStore:
        async def close(self) -> None:
            nonlocal closed_async
            closed_async += 1

    fake_media_db = SimpleNamespace(close_connection=Mock())
    retr = MediaDBRetriever(
        db_path=None,
        config=RetrievalConfig(use_vector=False),
        user_id="7",
        media_db=fake_media_db,
    )
    assert retr._own_media_db is False
    retr.vector_store = _FakeAsyncVectorStore()  # type: ignore[assignment]  # fake async vector store

    mock_sync_retr = Mock()
    multi = MultiDatabaseRetriever({}, user_id="7")
    multi.retrievers[DataSource.MEDIA_DB] = retr
    multi.retrievers[DataSource.NOTES] = mock_sync_retr

    async with multi:
        pass

    assert closed_async == 1
    assert retr.vector_store is None
    fake_media_db.close_connection.assert_not_called()
    mock_sync_retr.close.assert_called_once()

    # Sync close() also closes an async vector store (schedules on running loop).
    retr2 = MediaDBRetriever(
        db_path=None,
        config=RetrievalConfig(use_vector=False),
        user_id="7",
        media_db=fake_media_db,
    )
    retr2.vector_store = _FakeAsyncVectorStore()  # type: ignore[assignment]  # fake async vector store
    retr2.close()
    await asyncio.sleep(0)
    assert closed_async == 2
    assert retr2.vector_store is None


# ---------------------------------------------------------------------------
# PR #5128: NotesDBRetriever allowed_note_ids bound, strict SQLite errors, RRF dedupe
# ---------------------------------------------------------------------------


def test_notes_retriever_bounds_allowed_note_ids_and_propagates_sqlite_batch_errors(tmp_path: Path) -> None:
    too_many = [f"n-{i}" for i in range(NotesDBRetriever.MAX_ALLOWED_NOTE_IDS + 1)]
    with pytest.raises(ValueError, match="exceeds maximum allowed size"):
        NotesDBRetriever._normalize_allowed_note_ids(too_many)

    # SQLite batch query failure must raise rather than silently returning [].
    db_path = tmp_path / "broken_notes.db"
    conn = sqlite3.connect(db_path)
    conn.close()

    retr = NotesDBRetriever(str(db_path), chacha_db=None)
    retr._production_mode = False
    with pytest.raises(sqlite3.OperationalError):
        retr._retrieve_allowed_notes(["note-1"], notebook_id=None, query="hello")

    # Legacy 2-arg _execute_query monkeypatches remain compatible.
    seen_calls: list[tuple[str, tuple[Any, ...]]] = []

    def _legacy_two_arg_execute(sql: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
        seen_calls.append((sql, params))
        return [{"id": "note-1", "title": "Hello", "content": "World", "notebook_id": None}]

    retr._execute_query = _legacy_two_arg_execute  # type: ignore[method-assign]  # legacy 2-arg mock compatibility test
    docs = retr._retrieve_allowed_notes(["note-1"], notebook_id=None, query="hello")
    assert len(docs) == 1
    assert len(seen_calls) == 1


def test_media_retriever_rrf_preserves_best_rank_and_payload_on_duplicate_doc_ids() -> None:
    retr = MediaDBRetriever(
        db_path=None,
        config=RetrievalConfig(use_vector=False, max_results=5),
        media_db=SimpleNamespace(),
    )
    doc_best = Document(id="m1", content="best-fts", metadata={}, source=DataSource.MEDIA_DB, score=1.0)
    doc_worse = Document(id="m1", content="worse-fts", metadata={}, source=DataSource.MEDIA_DB, score=0.1)
    doc_other = Document(id="m2", content="other", metadata={}, source=DataSource.MEDIA_DB, score=0.5)

    merged = retr._reciprocal_rank_fusion(
        fts_docs=[doc_best, doc_other, doc_worse],
        vector_docs=[
            Document(id="m1", content="best-vec", metadata={}, source=DataSource.MEDIA_DB, score=0.9),
            Document(id="m1", content="worse-vec", metadata={}, source=DataSource.MEDIA_DB, score=0.2),
        ],
        alpha=0.5,
        k=60,
    )
    assert [d.id for d in merged] == ["m1", "m2"]
    assert merged[0].content == "best-fts"
    # m1 rank 0 in both lists => 1/61, strictly greater than degraded rank 2 (1/63).
    assert merged[0].score == pytest.approx(1.0 / 61.0)


# ---------------------------------------------------------------------------
# PR #5144: MediaModule PG cache scope, cooldown on vector_store=None, shutdown safety
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_media_module_pg_cache_scope_and_partial_init_shutdown() -> None:
    cfg = ModuleConfig(name="media_retro", version="1.0.0", settings={"cache_max_size": None, "cache_ttl": None})
    mod = MediaModule(cfg)
    # on_shutdown must succeed cleanly even before on_initialize() runs.
    await mod.on_shutdown()

    # PG backend cache scope uses backend_target_key, so cross-user mutations invalidate shared entries.
    shared_backend = SimpleNamespace(
        backend_type=BackendType.POSTGRESQL,
        config=SimpleNamespace(
            pg_host="db.internal",
            pg_port=5432,
            pg_database="tldw_content",
            pg_user="app",
        ),
    )
    user1_db = SimpleNamespace(
        backend_type=BackendType.POSTGRESQL,
        backend=shared_backend,
        db_path_str="/tmp/users/1/Media_DB_v2.db",
    )
    admin_db = SimpleNamespace(
        backend_type=BackendType.POSTGRESQL,
        backend=shared_backend,
        db_path_str="/tmp/users/99/Media_DB_v2.db",
    )
    scope1 = mod._media_cache_db_scope(user1_db)  # type: ignore[arg-type]  # stub PG adapter
    scope_admin = mod._media_cache_db_scope(admin_db)  # type: ignore[arg-type]  # stub PG adapter
    assert scope1 is not None and scope1 == scope_admin

    mod._media_cache[(scope1, "k1")] = {"results": [{"id": 1}]}
    mod._clear_media_cache(1, dbi=admin_db)  # type: ignore[arg-type]  # stub PG adapter
    assert len(mod._media_cache) == 0


@pytest.mark.asyncio
async def test_media_module_treats_none_vector_store_as_cooldown_and_skips_degraded_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = ModuleConfig(name="media_retro_cd", version="1.0.0", settings={})
    mod = MediaModule(cfg)
    fake_db = SimpleNamespace(db_path_str="/tmp/u1.db", backend_type=BackendType.SQLITE)
    mod.db = fake_db  # type: ignore[assignment]  # stub DB

    closed = 0

    class _DegradedRetriever:
        def __init__(self, **_kwargs: Any) -> None:
            self.vector_store = None

        def close(self) -> None:
            nonlocal closed
            closed += 1

    monkeypatch.setattr(
        "tldw_Server_API.app.core.RAG.rag_service.database_retrievers.MediaDBRetriever",
        _DegradedRetriever,
    )

    got = mod._get_semantic_retriever(fake_db, SimpleNamespace(user_id="1"))  # type: ignore[arg-type]  # stub DB
    assert got is None
    assert closed == 1

    # Degraded semantic search must not populate _media_cache.
    res = await mod._search_media("hello", "semantic", context=SimpleNamespace(user_id="1"))
    assert res["count"] == 0
    assert len(mod._media_cache) == 0


# ---------------------------------------------------------------------------
# PR #5206: Chatbooks queued worker preserves item-level skipped_items & counts
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chatbooks_worker_and_async_import_preserve_skipped_items_on_completed_job(tmp_path: Path) -> None:
    source_db = CharactersRAGDB(tmp_path / "src.db", client_id="1")
    dest_db = CharactersRAGDB(tmp_path / "dst.db", client_id="2")
    try:
        n1 = source_db.add_note("Shared Title", "Source body 1")
        n2 = source_db.add_note("Unique Title", "Source body 2")
        src_svc = ChatbookService(user_id="1", user_id_int=1, db=source_db)
        ok, msg, archive_path = await src_svc.create_chatbook(
            name="Skip Count Backup",
            description="Test skip count preservation",
            content_selections={ContentType.NOTE: [n1, n2]},
            format_version=ChatbookVersion.V1_1,
            async_mode=False,
        )
        assert ok, msg

        # Pre-seed "Shared Title" in destination so 1 note is skipped and 1 note is imported.
        dest_db.add_note("Shared Title", "Existing body")
        dst_svc = ChatbookService(user_id="2", user_id_int=2, db=dest_db)
        archive_copy = dst_svc.import_dir / "skip_worker.chatbook"
        archive_copy.write_bytes(Path(archive_path).read_bytes())

        job = ImportJob(
            job_id="worker-skip-count",
            user_id="2",
            status=ImportStatus.PENDING,
            chatbook_path=str(archive_copy),
        )
        dst_svc._save_import_job(job)

        worker_result = await jobs_worker._handle_import(
            dst_svc,
            {"file_token": str(archive_copy), "conflict_resolution": "skip"},
            job.job_id,
        )
        saved = dst_svc._get_import_job(job.job_id)
        assert saved is not None
        assert saved.status is ImportStatus.COMPLETED
        assert saved.successful_items == 1
        assert saved.skipped_items == 1
        assert saved.processed_items == 2
        assert saved.total_items == 2
        assert worker_result["skipped_items"] == 1
        assert worker_result["total_items"] == 2

        # _import_chatbook_async also preserves skipped_items and account restore counts.
        archive_copy2 = dst_svc.import_dir / "skip_async.chatbook"
        archive_copy2.write_bytes(Path(archive_path).read_bytes())
        async_job = ImportJob(
            job_id="async-skip-count",
            user_id="2",
            status=ImportStatus.PENDING,
            chatbook_path=str(archive_copy2),
        )
        dst_svc._save_import_job(async_job)
        await dst_svc._import_chatbook_async(
            async_job.job_id,
            str(archive_copy2),
            None,
            ConflictResolution.SKIP,
            False,
            False,
            False,
        )
        saved_async = dst_svc._get_import_job(async_job.job_id)
        assert saved_async is not None
        assert saved_async.status is ImportStatus.COMPLETED
        assert saved_async.skipped_items == 2
        assert saved_async.processed_items == 2
        assert saved_async.total_items == 2

        # finalize_account_restore increments successful/processed/total counters alongside imported_items.
        from tldw_Server_API.app.core.Chatbooks.chatbook_service import _ACCOUNT_RESTORE_PAYLOAD_KEY

        async def _fake_restore(_payloads: dict[str, dict[str, Any]]) -> dict[str, int]:
            return {"account_profile": 1, "account_settings": 1}

        dst_svc._restore_account_state_payloads = _fake_restore  # type: ignore[method-assign]  # stub restore helper
        restored_ok, _, restored_res = await dst_svc.finalize_account_restore(
            True,
            "Imported",
            {
                "imported_items": {"note": 1},
                "successful_items": 1,
                "processed_items": 2,
                "total_items": 2,
                "skipped_items": 1,
                _ACCOUNT_RESTORE_PAYLOAD_KEY: {
                    "account_profile": {"profile": {}},
                    "account_settings": {"overrides": {}},
                },
            },
        )
        assert restored_ok is True
        assert restored_res is not None
        assert restored_res["successful_items"] == 3
        assert restored_res["processed_items"] == 4
        assert restored_res["total_items"] == 4
    finally:
        source_db.close_all_connections()
        dest_db.close_all_connections()


# ---------------------------------------------------------------------------
# PR #5215: Title partial indexes, NoteStore._owner_filter(), whitespace strip
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chacha_title_indexes_owner_filter_and_chatbook_note_whitespace_strip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. PG contract & SQLite schema include partial title indexes on notes & conversations.
    assert any("idx_notes_client_live_title" in stmt for stmt in POSTGRES_CORE_INDEX_STATEMENTS)
    assert any("idx_conversations_client_live_title" in stmt for stmt in POSTGRES_CORE_INDEX_STATEMENTS)

    db = CharactersRAGDB(tmp_path / "chacha_5215.db", client_id="1")
    try:
        rows = db.execute_query("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
        index_names = {row["name"] for row in rows}
        assert "idx_notes_live_title" in index_names
        assert "idx_conversations_client_live_title" in index_names

        # 2. find_live_title routes through _owner_filter() validation on PostgreSQL and uses FALSE even with NOT_APPLICABLE.
        from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import OwnerScope, OwnerScopeRequiredError

        with monkeypatch.context() as mp:
            mp.setattr(type(db.note_store._ctx), "backend_type", property(lambda _s: BackendType.POSTGRESQL))
            mp.setattr(db, "client_id", None)
            with pytest.raises(OwnerScopeRequiredError):
                db.note_store.find_live_title("Any")
            mp.setattr(db, "client_id", 123)
            with pytest.raises(InputError):
                db.note_store.find_live_title("Any")

            seen_pg_sql: list[tuple[str, tuple[Any, ...]]] = []

            def _capture_pg_query(sql: str, params: tuple[Any, ...] = (), **_kwargs: Any) -> Any:
                seen_pg_sql.append((sql, params))
                return SimpleNamespace(fetchone=lambda: None)

            mp.setattr(db, "client_id", OwnerScope.NOT_APPLICABLE)
            mp.setattr(db.note_store._ctx, "execute_query", _capture_pg_query)
            assert db.note_store.find_live_title("Any") is None
            assert len(seen_pg_sql) == 1
            assert "deleted = FALSE" in seen_pg_sql[0][0]
            assert "deleted = 0" not in seen_pg_sql[0][0]

        # 2b. EXPLAIN QUERY PLAN verifies SQLite uses both partial title indexes cleanly.
        note_plan = " ".join(
            str(row["detail"])
            for row in db.execute_query(
                "EXPLAIN QUERY PLAN SELECT id, title FROM notes WHERE title = ? AND deleted = 0 LIMIT 1",
                ("My Note",),
            ).fetchall()
        )
        assert "idx_notes_live_title" in note_plan

        conv_plan = " ".join(
            str(row["detail"])
            for row in db.execute_query(
                "EXPLAIN QUERY PLAN SELECT id, created_at FROM conversations "
                "WHERE title = ? AND client_id = ? AND deleted = 0 "
                "ORDER BY last_modified DESC, id DESC LIMIT ?",
                ("Chat", "1", 5),
            ).fetchall()
        )
        assert "idx_conversations_client_live_title" in conv_plan
        assert "TEMP B-TREE" not in conv_plan.upper()

        # 3. _import_notes strips surrounding whitespace before conflict lookup (SKIP & RENAME).
        db.add_note("My Note", "Existing note content")
        svc = ChatbookService(user_id="1", user_id_int=1, db=db)
        extract_dir = tmp_path / "extract"
        notes_dir = extract_dir / "notes"
        notes_dir.mkdir(parents=True)
        (notes_dir / "n1.md").write_text("---\ntitle: \"  My Note  \"\n---\nIncoming body\n", encoding="utf-8")

        from tldw_Server_API.app.core.Chatbooks.chatbook_models import ChatbookManifest, ContentItem

        manifest = ChatbookManifest(
            version=ChatbookVersion.V1_1,
            name="Whitespace Test",
            description="Test stripped title conflict check",
            content_items=[ContentItem(id="n1", type=ContentType.NOTE, title="  My Note  ", file_path="notes/n1.md")],
        )
        status_skip = ImportJob(job_id="ws-skip", user_id="1", status=ImportStatus.IN_PROGRESS, chatbook_path="")
        svc._import_notes(
            extract_dir,
            manifest,
            ["n1"],
            ConflictResolution.SKIP,
            False,
            status_skip,
        )
        assert status_skip.skipped_items == 1
        assert status_skip.successful_items == 0
        assert len(db.list_notes()) == 1

        status_rename = ImportJob(job_id="ws-rename", user_id="1", status=ImportStatus.IN_PROGRESS, chatbook_path="")
        svc._import_notes(
            extract_dir,
            manifest,
            ["n1"],
            ConflictResolution.RENAME,
            False,
            status_rename,
        )
        assert status_rename.successful_items == 1
        titles = sorted(note["title"] for note in db.list_notes())
        assert titles == ["My Note", "My Note (1)"]
    finally:
        db.close_all_connections()
