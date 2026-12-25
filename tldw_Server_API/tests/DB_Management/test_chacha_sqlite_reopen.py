"""Exercise SQLite maintenance through independent CharactersRAGDB constructors."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management.chacha import sqlite_schema
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError, SchemaError

pytestmark = pytest.mark.integration


@contextmanager
def _open(path: Path) -> Iterator[CharactersRAGDB]:
    """Close each connection before another constructor observes the file."""
    db = CharactersRAGDB(path, "alice")
    try:
        yield db
    finally:
        db.close_all_connections()


@pytest.fixture
def trace(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Capture actual connections, including the read-only preflight."""
    statements = []
    connect = sqlite3.connect

    def traced_connect(database, *args, **kwargs):
        conn = connect(database, *args, **kwargs)
        if str(database) != ":memory:":
            conn.set_trace_callback(lambda sql: statements.append(" ".join(sql.lower().split())))
        return conn

    monkeypatch.setattr(sqlite3, "connect", traced_connect)
    return statements


def _assert_read_only(statements: list[str]) -> None:
    """Healthy opens must not lock a writer, change schema or read the deck."""
    assert any("from db_schema_version" in sql for sql in statements)
    assert not [
        sql
        for sql in statements
        if sql.startswith(
            (
                "pragma wal_checkpoint",
                "begin immediate",
                "begin exclusive",
                "create ",
                "drop ",
                "alter ",
                "insert ",
                "update ",
                "delete ",
                "replace ",
            )
        )
    ]
    assert not [sql for sql in statements if " from flashcards " in f" {sql} " or "'rebuild'" in sql]


@pytest.mark.parametrize("size", [8, 2048])
def test_current_database_reopens_without_writes_or_deck_scans(tmp_path: Path, trace: list[str], size: int):
    path = tmp_path / "study.db"
    with _open(path) as db:
        ids = db.flashcard_store.add_flashcards_bulk(
            [{"front": f"platypus {i}", "back": "mammal"} for i in range(size)]
        )
        assert len(ids) == size
    for _ in range(2):
        trace.clear()
        with _open(path) as db:
            _assert_read_only(trace)
            assert db.flashcard_store.count_flashcards(q="platypus") == size


@pytest.mark.parametrize("damage", ["missing", "stale", "table"])
def test_repair_restores_live_search_after_drift_once(tmp_path: Path, trace: list[str], damage: str):
    path = tmp_path / "drift.db"
    with _open(path) as db:
        db.flashcard_store.add_flashcard({"front": "sparrow", "back": "live"})
        hidden = db.flashcard_store.add_flashcard({"front": "starling", "back": "gone"})
        assert db.flashcard_store.soft_delete_flashcard(hidden, expected_version=1)
        conn = db.get_connection()
        conn.execute("DROP TRIGGER flashcards_ai")
        if damage == "stale":
            conn.execute("CREATE TRIGGER flashcards_ai AFTER INSERT ON flashcards BEGIN SELECT 1; END")
        db.flashcard_store.add_flashcard({"front": "thrush", "back": "unindexed"})
        if damage == "table":
            conn.execute("DROP TABLE flashcards_fts")

    for attempt in range(2):
        trace.clear()
        with _open(path) as db:
            if attempt:
                _assert_read_only(trace)
            assert db.flashcard_store.count_flashcards(q="sparrow") == 1
            assert db.flashcard_store.count_flashcards(q="thrush") == 1
            assert (
                not db.get_connection()
                .execute("SELECT rowid FROM flashcards_fts WHERE flashcards_fts MATCH 'starling'")
                .fetchall()
            )
            if not attempt:
                db.flashcard_store.add_flashcard({"front": "warbler", "back": "after"})
            assert db.flashcard_store.count_flashcards(q="warbler") == 1


def test_interrupted_maintenance_is_retried_then_skipped(tmp_path: Path, trace: list[str]):
    path = tmp_path / "interrupted.db"
    with _open(path) as db:
        conn = db.get_connection()
        conn.execute("DROP INDEX idx_flashcards_created_at")
        conn.execute("CREATE TABLE fault(enabled INTEGER)")
        conn.execute("INSERT INTO fault VALUES (1)")
        conn.execute(
            "CREATE TRIGGER block_repair BEFORE INSERT ON db_schema_version "
            "WHEN NEW.schema_name='chacha_sqlite_repairs_v1' AND (SELECT enabled FROM fault)=1 "
            "BEGIN SELECT RAISE(ABORT,'interrupted'); END"
        )
    with pytest.raises(CharactersRAGDBError, match="interrupted"):
        with _open(path):
            pytest.fail("unexpected success")
    # Disable the fault without changing the schema cookie a second time.
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("UPDATE fault SET enabled=0")
        conn.commit()
    trace.clear()
    with _open(path) as db:
        assert any(sql.startswith("select id, queue_state,") for sql in trace)
        assert (
            db.get_connection().execute("SELECT 1 FROM sqlite_schema WHERE name='idx_flashcards_created_at'").fetchone()
        )
    trace.clear()
    with _open(path):
        _assert_read_only(trace)


def test_concurrent_initializers_repair_unmarked_current_file_once(tmp_path: Path, trace: list[str]):
    path = tmp_path / "unmarked.db"
    with _open(path) as db:
        db.flashcard_store.add_flashcard({"front": "firefly", "back": "insect"})
        db.get_connection().execute("DELETE FROM db_schema_version WHERE schema_name='chacha_sqlite_repairs_v1'")

    barrier = Barrier(3)

    def reopen() -> int:
        barrier.wait(timeout=20)
        with _open(path) as db:
            return db.flashcard_store.count_flashcards(q="firefly")

    trace.clear()
    with ThreadPoolExecutor(max_workers=3) as pool:
        assert list(pool.map(lambda _: reopen(), range(3))) == [1, 1, 1]
    assert sum(sql.startswith("select id, queue_state,") for sql in trace) == 1
    trace.clear()
    with _open(path):
        _assert_read_only(trace)


def test_marked_database_repairs_missing_character_fields_once(tmp_path: Path, trace: list[str]):
    """DML can change legacy rows without changing the catalog cookie."""
    path = tmp_path / "character.db"
    with _open(path) as db:
        character = db.add_character_card({"name": "Historical binding"})
        conversation = db.add_conversation({"character_id": character, "title": "Legacy"})
        with db.transaction() as conn:
            conn.execute("UPDATE conversations SET assistant_id = ' ' WHERE id = ?", (conversation,))
    trace.clear()
    with _open(path) as db:
        row = db.get_conversation_by_id(conversation)
        if row["assistant_id"] != str(character):
            pytest.fail("A current schema cookie hid a missing character binding")
        if any(sql.startswith(("alter ", "create ", "drop ")) for sql in trace):
            pytest.fail("Row repair should not rerun schema maintenance")
    trace.clear()
    with _open(path):
        _assert_read_only(trace)


def test_healthy_reopen_succeeds_while_a_writer_is_active(tmp_path: Path, trace: list[str]):
    path = tmp_path / "busy.db"
    with _open(path) as db:
        db.flashcard_store.add_flashcard({"front": "kingfisher", "back": "bird"})
    with closing(sqlite3.connect(path)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        trace.clear()
        with _open(path) as db:
            _assert_read_only(trace)
            writer.rollback()
            assert db.flashcard_store.count_flashcards(q="kingfisher") == 1


def test_unmarked_file_heals_missing_due_date_and_preserves_manual_suspension(tmp_path: Path, trace: list[str]):
    path = tmp_path / "legacy.db"
    with _open(path) as db:
        db.flashcard_store.add_flashcard({"front": "goldfinch", "back": "bird"})
        conn = db.get_connection()
        conn.execute("UPDATE flashcards SET queue_state='suspended', suspended_reason='manual', due_at=NULL")
        conn.execute("DELETE FROM db_schema_version WHERE schema_name='chacha_sqlite_repairs_v1'")

    for attempt in range(2):
        trace.clear()
        with _open(path) as db:
            if attempt:
                _assert_read_only(trace)
            row = (
                db.get_connection()
                .execute("SELECT queue_state,suspended_reason,due_at,created_at FROM flashcards")
                .fetchone()
            )
            assert (row["queue_state"], row["suspended_reason"]) == ("suspended", "manual")
            assert row["due_at"] == row["created_at"]
            assert db.flashcard_store.count_flashcards(q="goldfinch") == 1


def test_explicit_fts_rebuild_still_works_on_an_unchanged_catalog(tmp_path: Path, trace: list[str]):
    path = tmp_path / "rebuild.db"
    with _open(path) as db:
        db.flashcard_store.add_flashcard({"front": "otter", "back": "mammal"})
        db.get_connection().execute("INSERT INTO flashcards_fts(flashcards_fts) VALUES('delete-all')")
    trace.clear()
    with _open(path) as db:
        _assert_read_only(trace)
        assert db.flashcard_store.count_flashcards(q="otter") == 0
        db.rebuild_full_text_indexes()
        assert db.flashcard_store.count_flashcards(q="otter") == 1


def test_interrupted_fts_repair_rolls_back_without_committing_the_caller(tmp_path: Path):
    def interrupt(action, name, _arg, _database, _trigger):
        if action == sqlite3.SQLITE_CREATE_TRIGGER and name == "flashcards_ai":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    with _open(tmp_path / "fts-interrupted.db") as db:
        db.flashcard_store.add_flashcard({"front": "dolphin", "back": "mammal"})
        with db.transaction() as conn:
            conn.execute("DROP TRIGGER flashcards_ai")
            conn.set_authorizer(interrupt)
            try:
                with pytest.raises(SchemaError, match="flashcards FTS triggers"):
                    sqlite_schema._ensure_flashcard_fts_triggers_sqlite(db.ctx, conn)
            finally:
                conn.set_authorizer(None)
            assert conn.in_transaction
            assert conn.execute("SELECT rowid FROM flashcards_fts WHERE flashcards_fts MATCH 'dolphin'").fetchone()
            assert conn.execute("SELECT 1 FROM sqlite_schema WHERE name='flashcards_au'").fetchone()
