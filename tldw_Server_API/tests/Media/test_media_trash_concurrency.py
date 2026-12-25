from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.endpoints.media import item, listing
from tldw_Server_API.app.api.v1.utils import rag_cache
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.media_db import legacy_maintenance
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_db.repositories.media_lookup_repository import (
    MediaLookupRepository,
)
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def stores(request, tmp_path):
    path = str(tmp_path / "media.db")
    with ExitStack() as cleanup, scoped_context(user_id=101, is_admin=False):

        def open_handle():
            if request.param == "postgres":
                backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
            else:
                backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=path))
            cleanup.callback(backend.get_pool().close_all)
            db = MediaDatabase(db_path=path, client_id="101", backend=backend)
            cleanup.callback(db.close_connection)
            return db

        yield open_handle(), open_handle()


@pytest.fixture
def client(stores):
    app = FastAPI()
    app.include_router(item.router, prefix="/api/v1/media")
    app.include_router(listing.router, prefix="/api/v1/media")
    app.dependency_overrides[item.get_media_db_for_user] = lambda: stores[0]
    app.dependency_overrides[item.get_request_user] = lambda: SimpleNamespace(id=101)
    app.dependency_overrides[auth_deps.get_auth_principal] = lambda: AuthPrincipal(
        kind="user", user_id=101, permissions=["media.delete"]
    )
    app.dependency_overrides[auth_deps.get_db_pool] = lambda: None
    with TestClient(app) as http:
        yield http


def _trash(db, title):
    media_id, _, _ = db.add_media_with_keywords(
        title=title,
        media_type="text",
        content=title,
        keywords=["linked"],
        owner_user_id=101,
    )
    assert db.mark_as_trash(media_id)
    return int(media_id)


def _links(db, media_id):
    return db.execute_query("SELECT COUNT(*) AS n FROM MediaKeywords WHERE media_id = ?", (media_id,)).fetchone()["n"]


def test_single_trash_purge_after_restore_returns_conflict(stores, client, monkeypatch):
    db, other = stores
    restored = _trash(db, "survives")
    trashed = _trash(db, "purged")
    read = MediaLookupRepository.by_id
    candidate_reads = []

    def restore_after_read(repo, media_id, **kwargs):
        row = read(repo, media_id, **kwargs)
        if media_id == restored and not candidate_reads:
            assert row["is_trash"]
            candidate_reads.append(media_id)
            assert other.restore_from_trash(media_id)
        return row

    monkeypatch.setattr(MediaLookupRepository, "by_id", restore_after_read)
    vectors = []

    async def delete_vectors(_user, *, media_id):
        vectors.append(media_id)

    monkeypatch.setattr(rag_cache, "delete_media_vectors", delete_vectors)
    assert client.delete(f"/api/v1/media/{restored}/permanent").status_code == 409
    assert candidate_reads == [restored]
    assert db.get_media_by_id(restored) and _links(db, restored) == 1
    assert client.delete(f"/api/v1/media/{trashed}/permanent").status_code == 204
    assert _links(db, trashed) == 0 and vectors == [trashed]
    if db.backend_type == BackendType.SQLITE:
        hits = db.execute_query("SELECT rowid FROM media_fts WHERE media_fts MATCH ?", ("survives",)).fetchall()
    else:
        hits = db.execute_query(
            "SELECT id FROM Media WHERE media_fts_tsv @@ plainto_tsquery('english', ?)", ("survives",)
        ).fetchall()
    assert [row[0] for row in hits] == [restored]
    assert client.delete(f"/api/v1/media/{trashed}/permanent").status_code == 404


def test_bulk_trash_purge_reports_only_actual_deletions(stores, client, monkeypatch):
    db, other = stores
    restored = _trash(db, "restored during bulk")
    trashed = _trash(db, "deleted during bulk")
    purge = legacy_maintenance.permanently_delete_items

    def restore_before_purge(db_instance, media_ids, **kwargs):
        assert set(media_ids) == {restored, trashed}
        assert other.restore_from_trash(restored)
        return purge(db_instance, media_ids, **kwargs)

    monkeypatch.setattr(legacy_maintenance, "permanently_delete_items", restore_before_purge)
    response = client.post("/api/v1/media/trash/empty")
    assert response.status_code == 200
    assert response.json() == {"deleted_count": 1, "failed_count": 1, "failed_ids": [restored], "remaining_count": 0}
    assert db.get_media_by_id(restored) and _links(db, restored) == 1
    assert db.get_media_by_id(trashed, include_trash=True, include_deleted=True) is None and _links(db, trashed) == 0


def test_aged_trash_cleanup_rechecks_membership_and_inclusive_cutoff(stores, monkeypatch):
    db, other = stores

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 10, 15, 12, 0, 0, 500000, tzinfo=timezone.utc)

    monkeypatch.setattr(legacy_maintenance, "datetime", Clock)
    monkeypatch.setattr(other, "_get_current_utc_timestamp_str", lambda: "2026-10-15T12:00:00.500Z")
    restored, retrashed, at_cutoff, too_new, whole_second = [
        _trash(db, title) for title in ("restore old", "retrash old", "exact cutoff", "just too new", "whole second")
    ]
    for mid, fraction in [
        (restored, ".001"),
        (retrashed, ".001"),
        (at_cutoff, ".500"),
        (too_new, ".501"),
        (whole_second, ""),
    ]:
        db.execute_query(
            "UPDATE Media SET trash_date=?, version=version+1 WHERE id=?",
            (f"2026-10-08T12:00:00{fraction}Z", mid),
            commit=True,
        )
    soft_delete = db.soft_delete_media

    def restore_after_discovery(media_id, **kwargs):
        if media_id in (restored, retrashed):
            assert other.restore_from_trash(media_id)
            if media_id == retrashed:
                assert other.mark_as_trash(media_id)
        return soft_delete(media_id=media_id, **kwargs)

    monkeypatch.setattr(db, "soft_delete_media", restore_after_discovery)
    assert legacy_maintenance.empty_trash(db, 7) == (2, 2)
    assert db.get_media_by_id(restored) and _links(db, restored) == 1
    for mid in (too_new, retrashed):
        row = db.get_media_by_id(mid, include_trash=True)
        assert row and row["is_trash"] and _links(db, mid) == 1
    for mid in (at_cutoff, whole_second):
        row = db.get_media_by_id(mid, include_trash=True, include_deleted=True)
        assert row and row["deleted"] and _links(db, mid) == 0


def test_aged_trash_cleanup_preserves_submillisecond_cutoff(stores, monkeypatch):
    db, _ = stores

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 10, 15, 12, 0, 0, 500250, tzinfo=timezone.utc)

    monkeypatch.setattr(legacy_maintenance, "datetime", Clock)
    before = _trash(db, "older by one microsecond")
    offset_before = _trash(db, "same older instant with timezone offset")
    after = _trash(db, "newer by one microsecond")
    for media_id, trash_date in [
        (before, "2026-10-08T12:00:00.500249Z"),
        (offset_before, "2026-10-08T14:00:00.500249+02:00"),
        (after, "2026-10-08T12:00:00.500251Z"),
    ]:
        db.execute_query(
            "UPDATE Media SET trash_date=?, version=version+1 WHERE id=?",
            (trash_date, media_id),
            commit=True,
        )
    assert legacy_maintenance.empty_trash(db, 7) == (2, 1)
    for media_id in (before, offset_before):
        assert db.get_media_by_id(media_id, include_deleted=True, include_trash=True)["deleted"]
    assert db.get_media_by_id(after, include_trash=True)["is_trash"]


def test_retrash_excludes_pending_index_and_ignores_late_completion(stores):
    from tldw_Server_API.app.core.DB_Management.DB_Manager import get_unprocessed_media, mark_media_as_processed

    writer, other = stores
    media_id, _, _ = writer.add_media_with_keywords(
        title="Restore race", media_type="document", content="Restore race", owner_user_id=101
    )
    mark_media_as_processed(db_instance=writer, media_id=media_id)
    assert writer.mark_as_trash(media_id)
    assert writer.restore_from_trash(media_id)
    assert [row["id"] for row in get_unprocessed_media(db_instance=other)] == [media_id]
    assert other.mark_as_trash(media_id)
    mark_media_as_processed(db_instance=writer, media_id=media_id)
    assert get_unprocessed_media(db_instance=other) == []
    assert other.get_media_by_id(media_id, include_trash=True)["vector_processing"] == 0


@pytest.mark.parametrize("initial", [0, -1])
def test_restore_preserves_unindexed_and_failed_state_without_vector_store(stores, client, monkeypatch, initial):
    from tldw_Server_API.app.core.config import settings

    monkeypatch.setitem(settings, "RAG", {})
    db, other = stores
    media_id, _, _ = db.add_media_with_keywords(
        title="No index", media_type="document", content="No index", owner_user_id=101
    )
    if initial == -1:
        db.mark_embeddings_error(media_id, "provider unavailable")
    prior = other.get_media_by_id(media_id)
    assert db.mark_as_trash(media_id)
    assert client.post(f"/api/v1/media/{media_id}/restore").status_code == 200
    restored = other.get_media_by_id(media_id)
    assert restored["vector_processing"] == initial
    assert restored["chunking_status"] == prior["chunking_status"]
    assert restored["version"] == prior["version"] + 2
