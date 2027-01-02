"""Wave 12c: add versioned outbox updates to the joined SQLite v104 / PostgreSQL v110 catalog."""

import sqlite3
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import ConstraintViolationError
from tldw_Server_API.app.core.DB_Management.chacha.migrations import postgres_steps, sqlite_steps
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.integration

_INSERT = """INSERT INTO sync_outbox
    (owner_id, object_domain, object_id, kind, tombstone_payload_json, created_at)
    VALUES ('930001', 'notes.note', ?, ?, ?, '2026-12-19') RETURNING seq"""
_STAMP = "SELECT version FROM db_schema_version WHERE schema_name='rag_char_chat_schema'"
_Factory = Callable[[], CharactersRAGDB]


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def open_db(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[_Factory]:
    """Reopen the same isolated catalog, with no RLS bypass on PostgreSQL."""
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    opened = []

    def create() -> CharactersRAGDB:
        db = CharactersRAGDB(tmp_path / "outbox.db", "930001", owner_user_id="930001", backend=backend)
        opened.append(db)
        return db

    try:
        yield create
    finally:
        for db in opened:
            if backend is None:
                db.close_all_connections()
            else:
                db.close_connection()


def _pin_previous(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(CharactersRAGDB, "_CURRENT_SCHEMA_VERSION", 104)
    patch.setattr(CharactersRAGDB, "_POSTGRES_SCHEMA_VERSION", 110)


def _rows(db: CharactersRAGDB) -> list[dict[str, Any]]:
    with db.transaction() as conn:
        return [dict(row) for row in conn.execute("SELECT * FROM sync_outbox ORDER BY seq").fetchall()]


@pytest.mark.parametrize("scenario", ["pending_and_failed", "drained", "interrupted"])
def test_widen_outbox_kind_preserves_queue_and_high_water(
    open_db: _Factory, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    with monkeypatch.context() as previous:
        _pin_previous(previous)
        old = open_db()
        postgres = old.backend_type.value == "postgresql"
        index_query = (
            "SELECT indexdef FROM pg_indexes WHERE schemaname=current_schema() "
            "AND tablename='message_metadata' AND indexname='idx_message_metadata_sync_stable'"
            if postgres else
            "SELECT sql FROM sqlite_master WHERE type='index' AND tbl_name='message_metadata' "
            "AND name='idx_message_metadata_sync_stable'"
        )
        constraint_error = ConstraintViolationError if postgres else sqlite3.IntegrityError
        with old.transaction() as conn:
            assert conn.execute(_STAMP).fetchone()["version"] == (110 if postgres else 104)
            index_before = conn.execute(index_query).fetchone()
            assert index_before is not None
            conn.execute(_INSERT, ("pending", "create", None)).fetchone()
            conn.execute(_INSERT, ("failed", "tombstone", '{"id":"failed"}')).fetchone()
            conn.execute(
                """UPDATE sync_outbox SET state='failed', attempts=10, last_error_code='blocked',
                   conversation_id='chat', last_attempt_at='2026-12-19', error_since='2026-12-18'
                   WHERE object_id='failed'"""
            )
            high = conn.execute(_INSERT, ("settled", "create", None)).fetchone()["seq"]
            conn.execute("DELETE FROM sync_outbox WHERE seq = ?", (high,))
            if scenario == "drained":
                conn.execute("DELETE FROM sync_outbox")
        before = _rows(old)
        assert len(before) == (0 if scenario == "drained" else 2)
        assert all("update_generation" not in row for row in before)
        old.close_connection()

    if scenario == "interrupted":
        module = postgres_steps if postgres else sqlite_steps
        name = "_migrate_from_v110_to_v111_postgres" if postgres else "_migrate_from_v104_to_v105_sqlite"
        step = getattr(module, name)

        def interrupt(ctx: Any, conn: Any) -> None:
            step(ctx, conn)
            raise RuntimeError("interrupted after widening kind")

        with monkeypatch.context() as failing:
            failing.setattr(module, name, interrupt)
            with pytest.raises(Exception, match="interrupted after widening kind"):
                open_db()
        with monkeypatch.context() as previous:
            _pin_previous(previous)
            probe = open_db()
            assert _rows(probe) == before
            with pytest.raises(constraint_error):
                with probe.transaction() as conn:
                    conn.execute(_INSERT, ("retry", "update", None))
            probe.close_connection()

    db = open_db()
    backfilled = [dict(row, update_generation=0) for row in before]
    assert _rows(db) == backfilled
    with db.transaction() as conn:
        assert conn.execute(_STAMP).fetchone()["version"] == (111 if postgres else 105)
        assert dict(conn.execute(index_query).fetchone()) == dict(index_before)
        seq = conn.execute(_INSERT, ("new", "update", None)).fetchone()["seq"]
        assert seq > high
        new = dict(conn.execute("SELECT * FROM sync_outbox WHERE seq=?", (seq,)).fetchone())
        assert list(new)[-1] == "update_generation"
        assert new["update_generation"] == 0
        conn.execute("UPDATE sync_outbox SET update_generation=? WHERE seq=?", (2**32, seq))
        if postgres:
            conn.execute("SELECT set_config('app.current_user_id', '930002', true)")
            assert conn.execute("SELECT COUNT(*) AS n FROM sync_outbox").fetchone()["n"] == 0
    for kind, payload in (("update", "{}"), ("tombstone", None), ("unknown", None)):
        with pytest.raises(constraint_error):
            with db.transaction() as conn:
                conn.execute(_INSERT, ("invalid", kind, payload))
    with pytest.raises(constraint_error):
        with db.transaction() as conn:
            conn.execute("UPDATE sync_outbox SET update_generation=NULL WHERE seq=?", (seq,))
    db.close_connection()
    rows = _rows(open_db())
    assert rows[:-1] == backfilled
    assert (rows[-1]["seq"], rows[-1]["kind"]) == (seq, "update")
    assert rows[-1]["update_generation"] == 2**32
