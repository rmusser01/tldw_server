"""Public agent store reads must respect the SQLite user_version contract."""
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event

import pytest

from tldw_Server_API.app.core.DB_Management import ACP_Sessions_DB, Orchestration_DB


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
    path, version, _, seed = store
    seed()
    with closing(sqlite3.connect(path)) as conn:
        if path.name == "orchestration.db":
            conn.execute("DROP INDEX idx_runs_one_running_per_task")
        else:
            conn.execute("DROP INDEX idx_sessions_workspace")
            conn.execute("ALTER TABLE sessions DROP COLUMN sandbox_run_id")
        conn.execute(f"PRAGMA user_version={version - 1}")
        conn.commit()
    return store


def test_previous_version_is_upgraded_once_and_keeps_data(previous_store):
    path, version, read, _ = previous_store
    assert read() == ["keep"]
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == version
        if path.name == "orchestration.db":
            assert conn.execute("SELECT 1 FROM sqlite_master WHERE name='idx_runs_one_running_per_task'").fetchone()
        else:
            assert "sandbox_run_id" in {row[1] for row in conn.execute("PRAGMA table_info(sessions)")}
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
    path, version, read, _ = previous_store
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
        assert observer.execute("PRAGMA user_version").fetchone()[0] == version - 1
    assert read() == ["keep"]
