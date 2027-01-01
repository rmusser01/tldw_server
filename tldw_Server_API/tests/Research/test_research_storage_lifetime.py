"""Operation-scoped research SQLite connections, schema upgrades and restored files."""

import gc
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.ResearchSessionsDB import ResearchSessionsDB
from tldw_Server_API.app.core.Research.service import ResearchService


def _session(db):
    return db.create_session(
        owner_user_id="1", query="study", source_policy="balanced", autonomy_mode="checkpointed", limits_json={}
    )


@pytest.fixture
def observed_sqlite(monkeypatch, tmp_path):
    path = tmp_path / "research.db"
    real_connect = sqlite3.connect
    opened = []
    sql = []

    class Connection(sqlite3.Connection):
        closed = False

        def close(self):
            super().close()
            self.closed = True

    def connect(database, *args, **kwargs):
        if Path(database) == path:
            connection = real_connect(database, *args, **kwargs, factory=Connection)
            opened.append(connection)
            connection.set_trace_callback(sql.append)
            return connection
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", connect)
    try:
        yield path, opened, sql
    finally:
        for conn in opened:
            if not conn.closed:
                conn.close()


def test_poll_closes_every_handle_without_gc_and_failed_operation_rolls_back(observed_sqlite):
    path, handles, _ = observed_sqlite
    db = ResearchSessionsDB(path)
    session = _session(db)
    fd_dir = next((p for p in (Path("/proc/self/fd"), Path("/dev/fd")) if p.is_dir()), None)
    descriptors_before = len(os.listdir(fd_dir)) if fd_dir else None
    collecting = gc.isenabled()
    gc.disable()
    try:
        for _ in range(75):
            db.list_run_events_after(owner_user_id="1", session_id=session.id, after_id=0)
        assert all(conn.closed for conn in handles)  # nosec B101 -- GC is disabled and references retained.
        if fd_dir is not None:
            assert len(os.listdir(fd_dir)) <= descriptors_before + 2  # nosec B101 -- no descriptors accumulate per poll.
        event = db.record_run_event(
            owner_user_id="1", session_id=session.id, event_type="status", event_payload={"status": "running"}
        )
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute(
                "CREATE TRIGGER protect_run BEFORE DELETE ON research_sessions "
                "BEGIN SELECT RAISE(ABORT, 'abort cascade'); END"
            )
        with pytest.raises(sqlite3.IntegrityError, match="abort cascade"):
            db.delete_session_cascade(session.id)
        persisted = db.list_run_events_after(owner_user_id="1", session_id=session.id, after_id=0)
        assert [row.id for row in persisted] == [event.id]  # nosec B101 -- the earlier child delete rolled back.
        assert db.get_session(session.id).query == "study"  # nosec B101
        assert all(conn.closed for conn in handles)  # nosec B101 -- a failing operation also closes.
    finally:
        if collecting:
            gc.enable()


def _schema_work(sql):
    return [s for s in sql if s.lstrip().upper().startswith(("CREATE ", "ALTER ", "PRAGMA TABLE_INFO"))]


def test_warm_separate_research_services_do_no_schema_ddl(observed_sqlite, tmp_path):
    path, _, sql = observed_sqlite
    session = _session(ResearchSessionsDB(path))
    sql.clear()
    for _ in range(4):
        service = ResearchService(research_db_path=path, outputs_dir=tmp_path, job_manager=None)
        assert service.list_run_events_after(owner_user_id="1", session_id=session.id, after_id=0) == []  # nosec B101
    assert not _schema_work(sql)  # nosec B101 -- no table, index or shape work during a warm poll.


def test_existing_adapter_migrates_restored_legacy_database(observed_sqlite, tmp_path):
    path, _, sql = observed_sqlite
    db = ResearchSessionsDB(path)
    displaced = _session(db)
    legacy = tmp_path / "restore.sqlite"
    conn = sqlite3.connect(legacy)
    try:
        with conn:
            conn.execute(
                "CREATE TABLE research_sessions (id TEXT PRIMARY KEY, owner_user_id TEXT NOT NULL, status TEXT, "
                "phase TEXT, query TEXT, source_policy TEXT, autonomy_mode TEXT, limits_json TEXT, active_job_id TEXT, "
                "latest_checkpoint_id TEXT, created_at TEXT, updated_at TEXT, completed_at TEXT)"
            )
            conn.execute(
                "INSERT INTO research_sessions (id, owner_user_id, query, status, phase, source_policy, autonomy_mode, "
                "limits_json, created_at, updated_at) VALUES ('restored', '1', 'old', 'queued', 'drafting_plan', "
                "'balanced', 'checkpointed', '{}', '2020-01-01', '2020-01-01')"
            )
    finally:
        conn.close()
    os.replace(legacy, path)
    recovered = db.get_session("restored")
    assert recovered is not None and recovered.phase_dispatch_json == {}  # nosec B101
    assert db.get_session(displaced.id) is None  # nosec B101
    assert db.list_run_events_after(owner_user_id="1", session_id="restored", after_id=0) == []  # nosec B101
    sql.clear()
    assert ResearchSessionsDB(path).get_session("restored").query == "old"  # nosec B101
    assert not _schema_work(sql)  # nosec B101 -- the restored content was migrated once.


def test_concurrent_first_operations_migrate_once_without_losing_rows(observed_sqlite):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    path, _, sql = observed_sqlite
    start = Barrier(4, timeout=5)

    def create(_):
        start.wait()
        return _session(ResearchSessionsDB.for_user("1", db_path=path)).id

    with ThreadPoolExecutor(4) as writers:
        created = set(writers.map(create, range(4)))
    assert len(created) == 4  # nosec B101 -- every simultaneous write was committed.
    assert sum("CREATE TABLE IF NOT EXISTS research_sessions (" in s for s in sql) == 1  # nosec B101
    assert {r.id for r in ResearchSessionsDB(path).list_sessions(owner_user_id="1")} == created  # nosec B101


def test_failed_initial_migration_rolls_back_and_retries(tmp_path, monkeypatch):
    path = tmp_path / "initial-retry.sqlite"
    original = sqlite3.connect
    reject = True

    def guarded(database, *args, **kwargs):
        conn = original(database, *args, **kwargs)
        if reject:

            def authorize(action, name, *_):
                if action == sqlite3.SQLITE_CREATE_INDEX and name == "idx_research_sessions_owner":
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK

            conn.set_authorizer(authorize)
        return conn

    monkeypatch.setattr(sqlite3, "connect", guarded)
    with pytest.raises(sqlite3.DatabaseError):
        ResearchSessionsDB(path)
    conn = original(path)
    try:
        assert conn.execute("SELECT name FROM sqlite_schema WHERE name LIKE 'research_%'").fetchall() == []  # nosec B101
    finally:
        conn.close()
    reject = False
    assert _session(ResearchSessionsDB(path)).owner_user_id == "1"  # nosec B101


def test_v1_research_sessions_db_upgrades_to_v2_and_closes_workspace_handles(observed_sqlite):
    import hashlib

    path, handles, sql = observed_sqlite
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            """
            CREATE TABLE research_sessions (
                id TEXT PRIMARY KEY,
                owner_user_id TEXT NOT NULL,
                status TEXT NOT NULL,
                phase TEXT NOT NULL,
                query TEXT NOT NULL,
                source_policy TEXT NOT NULL,
                autonomy_mode TEXT NOT NULL,
                limits_json TEXT NOT NULL DEFAULT '{}',
                provider_overrides_json TEXT NOT NULL DEFAULT '{}',
                phase_dispatch_json TEXT NOT NULL DEFAULT '{}',
                follow_up_json TEXT NOT NULL DEFAULT '{}',
                control_state TEXT NOT NULL DEFAULT 'running',
                progress_percent REAL,
                progress_message TEXT,
                active_job_id TEXT,
                latest_checkpoint_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                completed_at TEXT
            )
            """
        )
        conn.execute(
            "INSERT INTO research_sessions (id, owner_user_id, status, phase, query, source_policy, autonomy_mode, "
            "created_at, updated_at) VALUES ('rs_v1_existing', '1', 'queued', 'drafting_plan', 'v1 query', "
            "'balanced', 'checkpointed', '2026-01-01', '2026-01-01')"
        )
        conn.execute("CREATE TABLE research_schema_version (id INTEGER PRIMARY KEY, version INTEGER NOT NULL)")
        conn.execute("INSERT INTO research_schema_version (id, version) VALUES (1, 1)")

    db = ResearchSessionsDB(path)
    existing = db.get_session("rs_v1_existing")
    assert existing is not None and existing.query == "v1 query"  # nosec B101

    with closing(sqlite3.connect(path)) as conn:
        version_row = conn.execute("SELECT version FROM research_schema_version WHERE id = 1").fetchone()
        table_row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'research_workspace_launches'"
        ).fetchone()
    assert version_row is not None and version_row[0] == 2  # nosec B101
    assert table_row is not None and table_row[0] == "research_workspace_launches"  # nosec B101

    digest = hashlib.sha256(b"workspace-v2-upgrade").hexdigest()
    sql.clear()
    collecting = gc.isenabled()
    gc.disable()
    try:
        created = db.create_workspace_session(
            owner_user_id="1",
            launch_id="launch-v2-upgrade",
            query="upgraded workspace launch",
            request_digest=digest,
            workspace_context_json='{"workspace_id":"ws-1"}',
            phase_dispatch={"phase": "drafting_plan"},
        )
        found = db.find_workspace_launch("1", "launch-v2-upgrade", digest)
        context = db.get_workspace_launch("1", created.id)
        assert found is not None and found.id == created.id  # nosec B101
        assert context == {"workspace_id": "ws-1"}  # nosec B101
        assert all(conn.closed for conn in handles)  # nosec B101 -- all workspace methods close connections cleanly.
        assert not _schema_work(sql)  # nosec B101 -- warm v2 operations run zero schema DDL.
    finally:
        if collecting:
            gc.enable()

    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("UPDATE research_schema_version SET version = 3 WHERE id = 1")
    with pytest.raises(RuntimeError, match="Unsupported research schema version 3"):
        ResearchSessionsDB(path)
