"""Public agent store reads must respect the SQLite user_version contract."""
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event

import pytest

from tldw_Server_API.app.core.DB_Management import ACP_Sessions_DB, Orchestration_DB

# The session table from ACP v15, immediately before the sandbox link migration.
# Keep this independent of the latest bootstrap schema.
_SESSIONS_V15_SQL = """
CREATE TABLE sessions (
    session_id TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL,
    agent_type TEXT NOT NULL DEFAULT 'custom',
    name TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active',
    cwd TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    last_activity_at TEXT,
    message_count INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    bootstrap_ready INTEGER NOT NULL DEFAULT 1,
    needs_bootstrap INTEGER NOT NULL DEFAULT 0,
    forked_from TEXT,
    tags TEXT NOT NULL DEFAULT '[]',
    mcp_servers TEXT NOT NULL DEFAULT '[]',
    persona_id TEXT,
    workspace_id TEXT,
    workspace_group_id TEXT,
    scope_snapshot_id TEXT,
    policy_snapshot_version TEXT,
    policy_snapshot_fingerprint TEXT,
    policy_snapshot_refreshed_at TEXT,
    policy_summary TEXT,
    policy_provenance_summary TEXT,
    policy_refresh_error TEXT,
    model TEXT,
    token_budget INTEGER DEFAULT NULL,
    auto_terminate_at_budget INTEGER NOT NULL DEFAULT 0,
    budget_exhausted INTEGER NOT NULL DEFAULT 0,
    ancestry_chain_json TEXT
);
CREATE INDEX idx_sessions_user_status ON sessions(user_id, status);
CREATE INDEX idx_sessions_created ON sessions(created_at DESC);
CREATE INDEX idx_sessions_created_agent ON sessions(created_at DESC, agent_type);
CREATE INDEX idx_sessions_forked ON sessions(forked_from);
INSERT INTO sessions(session_id, user_id, created_at) VALUES ('keep', 9, '2026-01-01T00:00:00+00:00');
PRAGMA user_version=15;
"""


@pytest.fixture(params=["orchestration", "sessions"])
def store(request, tmp_path):
    if request.param == "orchestration":
        path = tmp_path / "orchestration.db"

        def read():
            with closing(Orchestration_DB.OrchestrationDB(9, tmp_path)) as db:
                return [row.name for row in db.list_projects()]

        def seed():
            with closing(Orchestration_DB.OrchestrationDB(9, tmp_path)) as db:
                db.create_project(name="keep")

        return path, Orchestration_DB._SCHEMA_VERSION, read, seed

    path = tmp_path / "acp.db"

    def read():
        with closing(ACP_Sessions_DB.ACPSessionsDB(str(path))) as db:
            return [row["session_id"] for row in db.list_sessions(user_id=9)[0]]

    def seed():
        with closing(ACP_Sessions_DB.ACPSessionsDB(str(path))) as db:
            db.register_session("keep", user_id=9, agent_type="custom")

    return path, ACP_Sessions_DB._SCHEMA_VERSION, read, seed


def test_future_schema_is_untouched_even_on_open(store):
    path, version, read, seed = store
    seed()
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("CREATE TABLE future_state (value TEXT)")
        conn.execute("INSERT INTO future_state VALUES ('owned by a newer release')")
        conn.execute(f"PRAGMA user_version={version + 1}")
        conn.commit()
    before = path.read_bytes()

    with pytest.raises(sqlite3.DatabaseError, match=rf"{version + 1}.*newer than supported.*{version}"):
        read()
    assert path.read_bytes() == before


def test_current_schema_read_does_not_write_or_wait_for_writer(store):
    path, _, read, seed = store
    seed()
    with closing(sqlite3.connect(path)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        assert read() == ["keep"]


@pytest.fixture
def previous_store(store):
    path, version, read, _ = store
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        if path.name == "orchestration.db":
            conn.row_factory = sqlite3.Row
            conn.executescript(Orchestration_DB._SCHEMA_V1_SQL)
            with closing(Orchestration_DB.OrchestrationDB(9, path.parent)) as db:
                db._migrate_v1_to_v2(conn)
                db._migrate_v2_to_v3(conn)
            conn.execute(
                "INSERT INTO projects(name, user_id, created_at) VALUES ('keep', 9, '2026-01-01T00:00:00+00:00')"
            )
            conn.execute("PRAGMA user_version=3")
        else:
            conn.executescript(_SESSIONS_V15_SQL)
        legacy_version = conn.execute("PRAGMA user_version").fetchone()[0]
        conn.commit()
    return path, version, read, legacy_version


def test_previous_version_is_upgraded_once_and_keeps_data(previous_store):
    path, version, read, _ = previous_store
    assert read() == ["keep"]
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == version
        if path.name == "orchestration.db":
            assert conn.execute("SELECT 1 FROM sqlite_master WHERE name='idx_runs_one_running_per_task'").fetchone()
            assert conn.execute("SELECT 1 FROM sqlite_master WHERE name='scratch_workspaces'").fetchone()
        else:
            columns = {row[1] for row in conn.execute("PRAGMA table_info(sessions)")}
            assert {"sandbox_session_id", "sandbox_run_id"} <= columns
            assert conn.execute("SELECT 1 FROM sqlite_master WHERE name='idx_sessions_workspace'").fetchone()
            assert conn.execute("SELECT 1 FROM sqlite_master WHERE name='session_attempts'").fetchone()
        conn.execute("BEGIN IMMEDIATE")
        assert read() == ["keep"]


def test_waiting_migrator_rechecks_version_after_other_binary_commits(previous_store, monkeypatch):
    path, version, read, _ = previous_store
    waiting = Event()
    connect = sqlite3.connect

    def observed_connect(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_trace_callback(lambda sql: waiting.set() if sql == "BEGIN IMMEDIATE" else None)
        return conn

    with closing(connect(path)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        writer.execute(f"PRAGMA user_version={version + 1}")
        monkeypatch.setattr(sqlite3, "connect", observed_connect)
        with ThreadPoolExecutor(max_workers=1) as executor:
            result = executor.submit(read)
            try:
                assert waiting.wait(5)
            finally:
                writer.commit()
            with pytest.raises(sqlite3.DatabaseError, match="newer than supported"):
                result.result(timeout=5)
        assert writer.execute("PRAGMA user_version").fetchone()[0] == version + 1


def test_failed_version_publication_rolls_back_schema_and_can_retry(previous_store, monkeypatch):
    path, _, read, legacy_version = previous_store
    schema_query = "SELECT type, name, sql FROM sqlite_master ORDER BY type, name"
    connect = sqlite3.connect
    with closing(connect(path)) as observer:
        before = observer.execute(schema_query).fetchall()

        def reject_version_write(action, pragma, value, _db, _source):
            if action == sqlite3.SQLITE_PRAGMA and pragma == "user_version" and value is not None:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        def guarded_connect(*args, **kwargs):
            conn = connect(*args, **kwargs)
            conn.set_authorizer(reject_version_write)
            return conn

        with monkeypatch.context() as failure:
            failure.setattr(sqlite3, "connect", guarded_connect)
            with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
                read()
        assert observer.execute(schema_query).fetchall() == before
        assert observer.execute("PRAGMA user_version").fetchone()[0] == legacy_version
    assert read() == ["keep"]
