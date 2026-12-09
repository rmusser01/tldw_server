"""Reopen Meetings against the SQLite store currently occupying a media path."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management import Meetings_DB
from tldw_Server_API.app.core.DB_Management.Meetings_DB import MeetingsDatabase, SchemaError

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("reuse_client", [False, True])
def test_replacing_closed_store_initializes_new_file(tmp_path: Path, reuse_client: bool) -> None:
    """Rotation leaves the moved store intact and allows writes to the new store."""
    path = tmp_path / "media.db"
    moved = tmp_path / "moved.db"
    original = MeetingsDatabase(path, "test", 1)
    old_id = original.create_session(title="Original", meeting_type="sync")
    original.close_connection()
    path.rename(moved)

    reopened = original if reuse_client else MeetingsDatabase(path, "test", 1)
    try:
        new_id = reopened.create_session(title="Replacement", meeting_type="sync")
        assert [row["id"] for row in reopened.list_sessions()] == [new_id]
    finally:
        reopened.close_connection()
    with closing(sqlite3.connect(moved)) as archived:
        assert archived.execute("SELECT id FROM meeting_sessions").fetchall() == [(old_id,)]


def test_healthy_reopen_only_reads_meetings_schema(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A current store reopens without running DDL or the legacy migrations."""
    path = tmp_path / "media.db"
    original = MeetingsDatabase(path, "test", 1)
    session_id = original.create_session(title="Original", meeting_type="sync")
    original.close_connection()
    with closing(sqlite3.connect(path)) as media:
        media.execute("CREATE TABLE media_sidecar (id INTEGER PRIMARY KEY)")

    statements: list[str] = []
    configure = Meetings_DB.configure_sqlite_connection

    def trace_connection(conn: sqlite3.Connection) -> None:
        configure(conn)
        conn.set_trace_callback(lambda sql: statements.append(sql.lstrip().upper()))

    monkeypatch.setattr(Meetings_DB, "configure_sqlite_connection", trace_connection)
    reopened = MeetingsDatabase(path, "test", 1)
    try:
        assert reopened.get_session(session_id)["title"] == "Original"
    finally:
        reopened.close_connection()
    assert not any(sql.startswith(("CREATE ", "ALTER ", "DROP ", "BEGIN", "PRAGMA TABLE_INFO",
                                   "PRAGMA FOREIGN_KEY_LIST")) for sql in statements)


def test_restored_legacy_schema_migrates_on_same_inode_and_cookie(tmp_path: Path) -> None:
    """Restore legacy dispatch/event tables in place with the original schema cookie."""
    path = tmp_path / "media.db"
    original = MeetingsDatabase(path, "test", 1)
    sid = original.create_session(title="Restored session", meeting_type="sync")
    original.close_connection()
    with closing(sqlite3.connect(path)) as restored:
        cookie = restored.execute("PRAGMA schema_version").fetchone()[0]
        restored.executescript("""
            DROP TABLE meeting_integration_dispatch;
            CREATE TABLE meeting_integration_dispatch (
                id INTEGER PRIMARY KEY, user_id TEXT, session_id TEXT, integration_type TEXT,
                status TEXT, payload_json TEXT, response_json TEXT, attempts INTEGER,
                last_error TEXT, created_at TEXT, updated_at TEXT
            );
            DROP TABLE meeting_event_log;
            CREATE TABLE meeting_event_log (
                id INTEGER PRIMARY KEY, user_id TEXT, session_id TEXT, event_type TEXT,
                payload_json TEXT, created_at TEXT
            );
        """)
        restored.execute(
            "INSERT INTO meeting_integration_dispatch VALUES (1, '1', ?, 'webhook', 'queued', "
            "NULL, NULL, 0, NULL, '2020', '2020')", (sid,),
        )
        restored.execute("INSERT INTO meeting_event_log VALUES (1, '1', ?, 'created', NULL, '2020')", (sid,))
        restored.execute(f"PRAGMA schema_version = {int(cookie)}")
        restored.commit()

    migrated = MeetingsDatabase(path, "test", 1)
    try:
        conn = migrated.get_connection()
        assert conn.execute("SELECT next_attempt_at FROM meeting_integration_dispatch").fetchone()[0] is None
        assert [col["name"] for col in conn.execute("PRAGMA index_info(idx_meeting_dispatch_due)")] == [
            "user_id", "status", "next_attempt_at", "updated_at",
        ]
        assert conn.execute("SELECT session_id FROM meeting_event_log").fetchone()[0] == sid
        assert conn.execute("SELECT session_id FROM meeting_integration_dispatch").fetchone()[0] == sid
        conn.execute("DELETE FROM meeting_sessions WHERE id = ?", (sid,))
        assert conn.execute("SELECT count(*) FROM meeting_event_log").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM meeting_integration_dispatch").fetchone()[0] == 0
    finally:
        migrated.close_connection()


def test_schema_migration_failure_allows_clean_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Failed bootstrap publishes neither partial Meetings tables nor readiness."""
    path = tmp_path / "media.db"

    def fail_migration(self: MeetingsDatabase, conn: sqlite3.Connection) -> None:
        raise sqlite3.OperationalError("injected migration failure")

    with monkeypatch.context() as patch:
        patch.setattr(MeetingsDatabase, "_run_schema_migrations", fail_migration)
        with pytest.raises(SchemaError, match="injected migration failure"):
            MeetingsDatabase(path, "test", 1)
    with closing(sqlite3.connect(path)) as db:
        assert not db.execute("SELECT name FROM sqlite_schema WHERE name GLOB 'meeting_*'").fetchall()
    reopened = MeetingsDatabase(path, "test", 1)
    try:
        assert reopened.create_session(title="After retry", meeting_type="sync")
    finally:
        reopened.close_connection()
