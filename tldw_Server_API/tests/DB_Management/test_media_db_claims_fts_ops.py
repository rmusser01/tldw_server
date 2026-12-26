from __future__ import annotations

import importlib
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
from tldw_Server_API.app.core.DB_Management.media_db.media_database_impl import (
    MediaDatabase,
)
from tldw_Server_API.app.core.DB_Management.media_db.schema.backends.sqlite_helpers import (
    reset_schema_verification_cache,
)


pytestmark = pytest.mark.unit


_RUNTIME_MODULE_NAME = (
    "tldw_Server_API.app.core.DB_Management.media_db.runtime.claims_fts_ops"
)


def _load_runtime_module():
    try:
        return importlib.import_module(_RUNTIME_MODULE_NAME)
    except ModuleNotFoundError:
        return None


def _load_helper(name: str):
    module = _load_runtime_module()
    if module is None:
        return None
    return getattr(module, name, None)


def _make_db(tmp_path: Path, name: str) -> MediaDatabase:
    db = MediaDatabase(db_path=str(tmp_path / name), client_id="claims-fts-helper")
    db.initialize_db()
    return db


def _insert_claim_record(db: MediaDatabase) -> None:
    timestamp = db._get_current_utc_timestamp_str()
    media_uuid = str(uuid.uuid4())
    claim_uuid = str(uuid.uuid4())

    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO Media (uuid, title, type, content_hash, last_modified, version, client_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                media_uuid,
                "Test media",
                "text",
                f"media-hash-{media_uuid}",
                timestamp,
                1,
                db.client_id,
            ),
        )
        media_id = conn.execute(
            "SELECT id FROM Media WHERE uuid = ?",
            (media_uuid,),
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO Claims (media_id, chunk_index, claim_text, chunk_hash, extractor, extractor_version, created_at, uuid, last_modified, version, client_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                media_id,
                0,
                "Confidence in backend migrations",
                f"chunk-hash-{claim_uuid}",
                "pytest",
                "v1",
                timestamp,
                claim_uuid,
                timestamp,
                1,
                db.client_id,
            ),
        )


def test_rebuild_claims_fts_rebinds_and_recovers_missing_sqlite_table(
    tmp_path: Path,
) -> None:
    db = _make_db(tmp_path, "claims-fts-helper.sqlite")
    try:
        assert db.rebuild_claims_fts.__func__ is _load_helper("rebuild_claims_fts")

        _insert_claim_record(db)
        db.execute_query("DROP TABLE claims_fts", commit=True)

        indexed = db.rebuild_claims_fts()
        assert indexed == 1

        rows = db.execute_query("SELECT claim_text FROM claims_fts").fetchall()
        assert rows
        first = rows[0]
        if isinstance(first, tuple):
            claim_text = first[0]
        else:
            mapping = first if isinstance(first, dict) else dict(first)
            claim_text = mapping.get("claim_text")
        assert claim_text == "Confidence in backend migrations"
    finally:
        db.close_connection()


def test_rebuild_claims_fts_helper_preserves_postgres_backend_path() -> None:
    helper_rebuild_claims_fts = _load_helper("rebuild_claims_fts")
    assert helper_rebuild_claims_fts is not None

    fake_db = MediaDatabase.__new__(MediaDatabase)
    fake_db.backend_type = BackendType.POSTGRESQL
    fake_db.backend = MagicMock()
    executed: list[tuple[str, Any]] = []

    class _Conn:
        pass

    conn = _Conn()

    def fake_transaction():
        @contextmanager
        def _ctx():
            yield conn

        return _ctx()

    fake_db.transaction = fake_transaction  # type: ignore[assignment]

    def record(conn_arg: Any, query: str, params: Any = None):
        assert conn_arg is conn
        executed.append((query, params))
        return MagicMock()

    fake_db._execute_with_connection = MagicMock(side_effect=record)  # type: ignore[attr-defined]
    fake_db._fetchone_with_connection = MagicMock(return_value={"total": 4})  # type: ignore[attr-defined]

    result = helper_rebuild_claims_fts(fake_db)

    assert result == 4
    fake_db.backend.create_fts_table.assert_called_once_with(
        table_name="claims_fts",
        source_table="claims",
        columns=["claim_text"],
        connection=conn,
        rebuild=True,
    )
    assert not executed
    fake_db._fetchone_with_connection.assert_called_once_with(
        conn,
        "SELECT COUNT(*) AS total FROM claims WHERE deleted = 0",
    )


# What earlier versions installed and ran: the trigger removes a claim from the index,
# then soft_delete_claims_for_media removed every claim of the media item again.
_EARLIER_UPDATE_TRIGGER = """
DROP TRIGGER claims_au;
CREATE TRIGGER claims_au AFTER UPDATE ON Claims BEGIN
    -- Remove previous terms then re-index when not deleted
    INSERT INTO claims_fts(claims_fts, rowid, claim_text)
    SELECT 'delete', OLD.id, OLD.claim_text WHERE OLD.deleted = 0;
    INSERT INTO claims_fts(rowid, claim_text)
    SELECT NEW.id, NEW.claim_text WHERE NEW.deleted = 0;
END;
"""
_EARLIER_SECOND_DELETE = (
    "INSERT INTO claims_fts(claims_fts, rowid, claim_text) "
    "SELECT 'delete', id, claim_text FROM Claims WHERE media_id = ?"
)


def _add_media(db: MediaDatabase, word: str) -> int:
    media_id, _, _ = db.add_media_with_keywords(
        title=word, media_type="text", content=f"{word} content", keywords=None
    )
    return int(media_id)


def _add_claims(db: MediaDatabase, media_id: int, word: str, count: int) -> None:
    db.upsert_claims(
        [
            {"media_id": media_id, "claim_text": f"{word} claim number {i}", "chunk_hash": f"{word}-{i}"}
            for i in range(count)
        ]
    )


def _replace_claims(db: MediaDatabase, media_id: int, word: str, count: int) -> None:
    with db.transaction():
        db.soft_delete_claims_for_media(media_id)
        _add_claims(db, media_id, word, count)


def _indexed_ids(db: MediaDatabase) -> list[int]:
    # Read the index directly: search_claims hides deleted claims.
    rows = db.execute_query("SELECT rowid FROM claims_fts WHERE claims_fts MATCH 'claim' ORDER BY rowid")
    return [row[0] for row in rows.fetchall()]


def _active_ids(db: MediaDatabase) -> list[int]:
    return [row[0] for row in db.execute_query("SELECT id FROM Claims WHERE deleted = 0 ORDER BY id").fetchall()]


def _make_damaged_db(tmp_path: Path) -> tuple[MediaDatabase, int]:
    """Return a database an earlier version left unable to replace the returned item's claims."""
    db = _make_db(tmp_path, "claims-damaged.sqlite")
    small, large = _add_media(db, "small"), _add_media(db, "large")
    _add_claims(db, large, "large", 20)
    with db.transaction() as conn:
        conn.executescript(_EARLIER_UPDATE_TRIGGER)
    for _ in range(12):
        _replace_claims(db, small, "small", 5)
        try:
            db.execute_query(_EARLIER_SECOND_DELETE, (small,), commit=True)
        except DatabaseError as exc:
            assert "malformed" in str(exc)
            break
    with pytest.raises(DatabaseError, match="malformed"):
        _replace_claims(db, large, "large", 20)
    return db, large


def test_reprocessing_two_media_items_repeatedly_keeps_claims_and_index_in_step(tmp_path: Path) -> None:
    db = _make_db(tmp_path, "claims-reprocess.sqlite")
    try:
        small, large = _add_media(db, "small"), _add_media(db, "large")
        _add_claims(db, large, "old", 20)

        for _ in range(12):
            _replace_claims(db, small, "small", 5)
            _replace_claims(db, large, "large", 20)

        assert _indexed_ids(db) == _active_ids(db)
        found, total = db.search_claims("large", limit=100, include_total=True)
        assert total == 20
        assert {row["id"] for row in found} <= set(_active_ids(db))
        assert db.search_claims("old") == []
    finally:
        db.close_connection()


@pytest.mark.parametrize("repair", ["reopen", "rebuild"])
def test_index_damaged_by_an_earlier_version_recovers(tmp_path: Path, repair: str) -> None:
    db, large = _make_damaged_db(tmp_path)
    try:
        if repair == "reopen":
            db.close_connection()
            reset_schema_verification_cache()
            db = _make_db(tmp_path, "claims-damaged.sqlite")
        else:
            db.rebuild_claims_fts()

        assert _indexed_ids(db) == _active_ids(db)
        _replace_claims(db, large, "large", 20)
        assert _indexed_ids(db) == _active_ids(db)
    finally:
        db.close_connection()


def test_claims_index_repair_runs_only_once(tmp_path: Path) -> None:
    db, _ = _make_damaged_db(tmp_path)
    for indexed_by_hand in (False, True):
        db.close_connection()
        reset_schema_verification_cache()
        db = _make_db(tmp_path, "claims-damaged.sqlite")
        assert (999 in _indexed_ids(db)) is indexed_by_hand
        # A repair would drop this entry, since no claim backs it.
        db.execute_query(
            "INSERT INTO claims_fts(rowid, claim_text) VALUES (999, 'claim')", commit=True
        )
    db.close_connection()


def test_reopening_refills_a_missing_claims_index(tmp_path: Path) -> None:
    db = _make_db(tmp_path, "claims-missing-index.sqlite")
    try:
        media_id = _add_media(db, "missing")
        _add_claims(db, media_id, "missing", 3)
        db.execute_query("UPDATE Claims SET deleted = 1 WHERE id = 1", commit=True)
        db.execute_query("DROP TABLE claims_fts", commit=True)
        db.close_connection()
        reset_schema_verification_cache()
        db = _make_db(tmp_path, "claims-missing-index.sqlite")

        assert _indexed_ids(db) == _active_ids(db) == [2, 3]
        _replace_claims(db, media_id, "missing", 3)  # Fails if deleted claims were never indexed.
        assert _indexed_ids(db) == _active_ids(db)
    finally:
        db.close_connection()


def test_failed_claims_index_repair_is_rolled_back_and_retried(tmp_path: Path, monkeypatch) -> None:
    db, large = _make_damaged_db(tmp_path)
    db.close_connection()
    reset_schema_verification_cache()
    with monkeypatch.context() as patch:
        patch.setattr(
            MediaDatabase,
            "_CLAIMS_FTS_TRIGGERS_SQL",
            MediaDatabase._CLAIMS_FTS_TRIGGERS_SQL + "SELECT * FROM no_such_table;",
        )
        with pytest.raises(DatabaseError, match="no_such_table"):
            _make_db(tmp_path, "claims-damaged.sqlite")

    with sqlite3.connect(tmp_path / "claims-damaged.sqlite", timeout=1) as conn:
        conn.execute("BEGIN IMMEDIATE")  # Fails if the repair left its transaction open.
        stored = conn.execute("SELECT sql FROM sqlite_master WHERE name = 'claims_au'").fetchone()[0]
    conn.close()
    assert stored in _EARLIER_UPDATE_TRIGGER

    db = _make_db(tmp_path, "claims-damaged.sqlite")
    try:
        _replace_claims(db, large, "large", 20)
        assert _indexed_ids(db) == _active_ids(db)
    finally:
        db.close_connection()


def test_unrepairable_claims_index_does_not_block_the_media_database(tmp_path: Path) -> None:
    db, _ = _make_damaged_db(tmp_path)
    db.close_connection()
    reset_schema_verification_cache()
    path = tmp_path / "claims-damaged.sqlite"
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    page_size = conn.execute("PRAGMA page_size").fetchone()[0]
    root = conn.execute("SELECT rootpage FROM sqlite_master WHERE name = 'claims_fts_data'").fetchone()[0]
    conn.close()
    with path.open("r+b") as file:
        file.seek((root - 1) * page_size)
        file.write(b"\xff" * page_size)

    db = _make_db(tmp_path, "claims-damaged.sqlite")
    try:
        assert _add_media(db, "later") > 0
        stored = db.execute_query("SELECT sql FROM sqlite_master WHERE name = 'claims_au'").fetchone()[0]
        assert stored in _EARLIER_UPDATE_TRIGGER  # Not marked as repaired, so the next open retries.
    finally:
        db.close_connection()
