"""Mounted retention must clear the owner's live speech history before retiring the output ID."""

import json
import sqlite3
from dataclasses import replace

import pytest

from tldw_Server_API.app.core.DB_Management.backends import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseError
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db import api as media_api
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.tests.Collections.test_output_purge_recovery import OWNER, purge, seed, stats
from tldw_Server_API.tests.Collections.test_output_purge_recovery import reopen as reopen


@pytest.fixture(params=["colocated", "separate"])
def stores(request, reopen, monkeypatch):
    db = reopen()
    backend = db.backend
    shared = request.param == "colocated"
    if backend.backend_type == BackendType.POSTGRESQL:
        if not shared:
            backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_secondary_database_config"))
            request.addfinalizer(backend.get_pool().close_all)
        settings = replace(
            media_api.build_media_runtime_config(), postgres_content_mode=True, backend_loader=lambda: backend
        )
        monkeypatch.setattr(media_api, "build_media_runtime_config", lambda: settings)
    elif shared:
        location = backend.config.sqlite_path
        monkeypatch.setattr(DatabasePaths, "get_media_db_path", lambda user: location)
    return db, backend, DatabasePaths.get_media_db_path(OWNER)


def history_id(media, backend, owner, output_id):
    if backend.backend_type == BackendType.POSTGRESQL:
        # TASK-15721.1151 covers the native writer's BOOLEAN binds. Use the durable public table.
        return backend.execute(
            "INSERT INTO tts_history(user_id,output_id,created_at,text_hash,favorite,artifact_ids) "
            "VALUES(?,?,CURRENT_TIMESTAMP,?,TRUE,?) RETURNING id",
            (str(owner), output_id, "retention", "[17]"),
        ).first["id"]
    return media.create_tts_history_entry(
        user_id=str(owner), output_id=output_id, text_hash="retention", favorite=True, artifact_ids=[17]
    )


@pytest.mark.parametrize("delete_files", [False, True])
@pytest.mark.parametrize("outage", [False, True])
def test_mounted_purge_clears_active_output_history_and_retries_outages(
    stores, reopen, monkeypatch, delete_files, outage
):
    db, backend, path = stores
    output_id, file = seed(db)
    with media_api.managed_media_database("history-write", db_path=str(path)) as media:
        assert media.backend_type == backend.backend_type  # nosec B101
        owned = history_id(media, backend, OWNER, output_id)
        foreign = history_id(media, backend, OWNER + 1, output_id)
    if outage:

        def unavailable(*args, **kwargs):
            raise DatabaseError("temporary history delivery outage")

        with monkeypatch.context() as faults:
            faults.setattr(MediaDatabase, "get_tts_history_output_watermark", unavailable)
            assert purge(db, delete_files=delete_files) == stats(0, int(delete_files))  # nosec B101
        assert db.get_output_artifact(output_id, include_deleted=True).id == output_id  # nosec B101
        with pytest.raises(KeyError):
            db.get_output_artifact(output_id)
        with media_api.managed_media_database("previous", db_path=str(path), existing_only=True) as media:
            assert media.get_tts_history_entry(user_id=str(OWNER), history_id=owned)["output_id"] == output_id  # nosec B101
        assert purge(reopen(), delete_files=not delete_files, include_retention=False) == stats(1)  # nosec B101
    else:
        assert purge(db, delete_files=delete_files) == stats(1, int(delete_files))  # nosec B101
    assert file.exists() is not delete_files  # nosec B101
    with media_api.managed_media_database("history-read", db_path=str(path), existing_only=True) as media:
        row = media.get_tts_history_entry(user_id=str(OWNER), history_id=owned)
        other = media.get_tts_history_entry(user_id=str(OWNER + 1), history_id=foreign)
    assert row["output_id"] is None and row["artifact_deleted_at"] and row["favorite"]  # nosec B101
    assert not row["artifact_ids"]  # nosec B101
    assert other["output_id"] == output_id and other["favorite"] and not other["artifact_deleted_at"]  # nosec B101
    assert purge(reopen()) == stats()  # nosec B101


def test_confirmed_absent_history_schema_removes_output_without_creating_a_table(stores):
    from pathlib import Path

    db, backend, location = stores
    output_id, file = seed(db)
    path = Path(location)
    if backend.backend_type == BackendType.SQLITE and not path.exists():
        with sqlite3.connect(path) as conn:
            conn.execute("CREATE TABLE unrelated(id INTEGER)")

    def has_history_table():
        if backend.backend_type == BackendType.POSTGRESQL:
            return backend.execute("SELECT to_regclass('public.tts_history') AS t").first["t"] is not None
        with sqlite3.connect(path) as conn:
            return bool(
                conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='tts_history'").fetchone()
            )

    assert not has_history_table()  # nosec B101
    assert purge(db, delete_files=False) == stats(1)  # nosec B101
    assert not has_history_table() and file.exists()  # nosec B101
    with pytest.raises(KeyError):
        db.get_output_artifact(output_id, include_deleted=True)


def test_missing_sqlite_history_file_is_not_created(reopen):
    db = reopen()
    _, file = seed(db)
    path = DatabasePaths.get_media_db_path(OWNER)
    assert not path.exists()  # nosec B101
    assert purge(db) == stats(1, 1)  # nosec B101
    assert not path.exists() and not file.exists()  # nosec B101


def test_preexisting_manual_intent_audits_real_history_before_final_deletion(stores):
    db, backend, path = stores
    output_id, file = seed(db)
    with media_api.managed_media_database("history-seed", db_path=str(path)) as media:
        old = history_id(media, backend, OWNER, output_id)
    # Earlier deployed cleanup intent stored the initiating caller's false history flag.
    state = json.dumps({"token": str(output_id), "file": None, "history": False}, separators=(",", ":"))
    db.backend.execute(
        "UPDATE outputs SET deleted=TRUE,retention_until=NULL,deleted_at=NULL,purge_state=? WHERE id=? AND user_id=?",
        (state, output_id, db.user_id),
    )
    assert purge(db, delete_files=True, include_retention=False) == stats(1)  # nosec B101
    assert file.exists()  # nosec B101
    with media_api.managed_media_database("history-read", db_path=str(path), existing_only=True) as media:
        row = media.get_tts_history_entry(user_id=str(OWNER), history_id=old)
    assert row["output_id"] is None and row["artifact_deleted_at"]  # nosec B101


@pytest.mark.parametrize("fault", ["catalog", "open_dependency", "driver_open"])
def test_store_failures_do_not_acknowledge_history(stores, reopen, monkeypatch, tmp_path, fault):
    db, backend, path = stores
    output_id, _ = seed(db)
    with media_api.managed_media_database("history", db_path=str(path)) as media:
        old = history_id(media, backend, OWNER, output_id)

    def failed(*args, **kwargs):
        if fault == "catalog":
            raise DatabaseError("catalog unavailable")
        name = path if fault == "driver_open" else tmp_path / "unrelated-file"
        raise FileNotFoundError(2, "transient driver failure", str(name))

    with monkeypatch.context() as faults:
        if fault == "catalog":
            faults.setattr(MediaDatabase, "has_tts_history_table", failed)
        else:
            faults.setattr(media_api, "create_media_database", failed)
        assert purge(db, delete_files=False) == stats()  # nosec B101
    assert db.get_output_artifact(output_id, include_deleted=True).id == output_id  # nosec B101
    assert purge(reopen(), include_retention=False) == stats(1)  # nosec B101
    with media_api.managed_media_database("read-history", db_path=str(path), existing_only=True) as media:
        assert media.get_tts_history_entry(user_id=str(OWNER), history_id=old)["output_id"] is None  # nosec B101


def test_verified_link_waits_for_the_original_history_table_to_return(stores, reopen, monkeypatch):
    db, backend, path = stores
    output_id, file = seed(db)
    with media_api.managed_media_database("history", db_path=str(path)) as media:
        old = history_id(media, backend, OWNER, output_id)

    def offline(*args, **kwargs):
        raise DatabaseError("history unavailable during update")

    with monkeypatch.context() as faults:
        faults.setattr(MediaDatabase, "mark_tts_history_artifacts_deleted_for_output", offline)
        assert purge(db, delete_files=False) == stats()  # nosec B101
    with media_api.managed_media_database("restore", db_path=str(path), existing_only=True) as media:
        media.execute_query("ALTER TABLE tts_history RENAME TO test_unavailable_tts_history", commit=True)
    try:
        assert purge(reopen(), include_retention=False) == stats()  # nosec B101
        assert db.get_output_artifact(output_id, include_deleted=True).id == output_id  # nosec B101
    finally:
        with media_api.managed_media_database("restore", db_path=str(path), existing_only=True) as media:
            media.execute_query("ALTER TABLE test_unavailable_tts_history RENAME TO tts_history", commit=True)
    assert purge(reopen(), include_retention=False) == stats(1)  # nosec B101
    assert file.exists()  # nosec B101
    with media_api.managed_media_database("history", db_path=str(path), existing_only=True) as media:
        assert media.get_tts_history_entry(user_id=str(OWNER), history_id=old)["output_id"] is None  # nosec B101
