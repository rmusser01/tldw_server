"""Guardian constructors share successful schema setup, never owner data."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from multiprocessing import get_context
from pathlib import Path
from threading import Barrier

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.guardian_deps import get_guardian_db_for_user_id
from tldw_Server_API.app.api.v1.endpoints import guardian_controls
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.Guardian_DB import GuardianDB
from tldw_Server_API.app.core.DB_Management.guardian_db_resolver import resolve_existing_guardian_db_for_user_id
from tldw_Server_API.app.core.Moderation.supervised_policy import bootstrap_guardian_moderation_runtime


@pytest.fixture
def queries(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Trace Guardian SQL after normal per-connection configuration."""
    statements: list[str] = []
    connect = GuardianDB._connect

    def traced(db: GuardianDB) -> sqlite3.Connection:
        conn = connect(db)
        conn.set_trace_callback(lambda sql: statements.append(sql.strip()))
        return conn

    monkeypatch.setattr(GuardianDB, "_connect", traced)
    return statements


@pytest.mark.integration
def test_warm_endpoints_and_moderation_do_no_schema_work(tmp_path, monkeypatch, queries):
    """The request dependency and moderation bootstrap must use the same physical store."""
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    app = FastAPI()
    app.include_router(guardian_controls.router)
    app.dependency_overrides[get_request_user] = lambda: User(id="91", username="guardian", email="g@example.org")
    app.dependency_overrides[guardian_controls.get_request_user] = app.dependency_overrides[get_request_user]
    with TestClient(app) as client:
        response = client.get("/relationships")
        assert response.status_code == 200
        assert any(sql.startswith("CREATE TABLE") for sql in queries)
        queries.clear()
        for _ in range(5):
            assert client.get("/relationships").json()["total"] == 0
            assert client.get("/dependent/status").json()["supervised"] is False
            runtime = bootstrap_guardian_moderation_runtime(user_id=91, dependent_user_id="91")
            assert runtime.guardian_db.db_path == resolve_existing_guardian_db_for_user_id("91").db_path
    assert sum(sql.startswith("CREATE") for sql in queries) == 0
    assert sum(sql.startswith("PRAGMA") for sql in queries) == 0
    assert not any("sqlite_master" in sql for sql in queries)


def test_concurrent_first_resolution_runs_setup_once(tmp_path, queries):
    """Cold requests must coordinate even before the SQLite file exists."""
    path = str(tmp_path / "shared.db")
    barrier = Barrier(6)

    def open_database(_: int) -> list:
        barrier.wait(timeout=10)
        return GuardianDB(path).list_activation_runs("household")

    with ThreadPoolExecutor(max_workers=6) as pool:
        assert list(pool.map(open_database, range(6))) == [[]] * 6
    assert sum(sql.startswith("CREATE TABLE IF NOT EXISTS guardian_relationships") for sql in queries) == 1


def test_owner_and_replaced_file_cannot_reuse_success(tmp_path, monkeypatch, queries):
    """Switch owners, delete and replace the file, and preserve existing-only resolution."""
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    first = get_guardian_db_for_user_id(91)
    relationship = first.create_relationship("91", "92")
    other = get_guardian_db_for_user_id(93)
    assert other.get_relationship(relationship.id) is None
    queries.clear()
    assert get_guardian_db_for_user_id("91").get_relationship(relationship.id) == relationship
    assert not any(sql.startswith("CREATE") for sql in queries)
    path = Path(first.db_path)
    path.rename(path.with_suffix(".old"))
    with pytest.raises(FileNotFoundError):
        resolve_existing_guardian_db_for_user_id(91)
    assert not path.exists()
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE unrelated (id INTEGER)")
    assert resolve_existing_guardian_db_for_user_id(91).get_relationship(relationship.id) is None
    assert any(sql.startswith("CREATE TABLE") for sql in queries)


def test_wal_only_schema_change_repairs_before_serving(tmp_path):
    """A schema change may be visible in WAL while the main file stays unchanged."""
    path = str(tmp_path / "change.db")
    db = GuardianDB(path)
    with closing(db._connect()) as writer:
        writer.execute("PRAGMA wal_autocheckpoint = 0")
        writer.execute("DROP TABLE guardian_activation_runs")
        assert GuardianDB(path).list_activation_runs("home") == []


def test_failed_column_upgrade_is_retried(tmp_path, queries):
    """A logged, nonfatal ALTER failure must not mark the old database ready."""
    path = str(tmp_path / "retry.db")
    db = GuardianDB(path)
    with closing(db._connect()) as conn:
        conn.execute("ALTER TABLE self_monitoring_rules DROP COLUMN deactivation_requested_at")

    class DenyAlter(GuardianDB):
        def _connect(self) -> sqlite3.Connection:
            conn = super()._connect()
            conn.set_authorizer(
                lambda action, *_: sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_ALTER_TABLE else sqlite3.SQLITE_OK
            )
            return conn

    DenyAlter(path)
    with closing(db._connect()) as conn:
        with pytest.raises(sqlite3.OperationalError, match="no such column"):
            conn.execute("SELECT deactivation_requested_at FROM self_monitoring_rules")
    GuardianDB(path)
    with closing(db._connect()) as conn:
        assert conn.execute("SELECT deactivation_requested_at FROM self_monitoring_rules").fetchall() == []
    queries.clear()
    GuardianDB(path)
    assert queries == []


def _reopen_after_restart(path: str) -> None:
    """Run with a new process's empty readiness state."""
    db = GuardianDB(path)
    db.create_relationship("parent", "dependent")


def test_fresh_process_repairs_legacy_store(tmp_path):
    """A fresh interpreter must complete missing setup then preserve its writes."""
    path = str(tmp_path / "restart.db")
    db = GuardianDB(path)
    with closing(db._connect()) as conn:
        conn.execute("DROP TABLE guardian_relationships")
    process = get_context("spawn").Process(target=_reopen_after_restart, args=(path,))
    process.start()
    process.join(timeout=45)
    assert process.exitcode == 0
    assert db.get_relationships_for_guardian("parent")[0].dependent_user_id == "dependent"


def test_swap_before_readiness_publication_does_not_mark_replacement_ready(tmp_path):
    """A file replaced during setup must go through its own initialization."""
    path = tmp_path / "swapped.db"
    replacement = tmp_path / "empty.db"
    replacement.touch()

    class ReplaceAfterMigration(GuardianDB):
        def _migrate_schema(self) -> bytes | None:
            signature = super()._migrate_schema()
            replacement.replace(path)
            return signature

    with pytest.raises(sqlite3.OperationalError, match="changed during"):
        ReplaceAfterMigration(str(path))
    assert GuardianDB(str(path)).list_activation_runs("home") == []


def test_schema_change_after_migration_cannot_publish_stale_readiness(tmp_path):
    """The next opener must repair a table removed before stamps are cached."""
    path = str(tmp_path / "changed.db")

    class ChangeAfterMigration(GuardianDB):
        def _migrate_schema(self) -> bytes | None:
            signature = super()._migrate_schema()
            with closing(self._connect()) as writer:
                writer.execute("DROP TABLE guardian_relationships")
            return signature

    with pytest.raises(sqlite3.OperationalError, match="schema changed during"):
        ChangeAfterMigration(path)
    assert GuardianDB(path).get_relationships_for_guardian("parent") == []
