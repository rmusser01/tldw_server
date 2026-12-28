"""Exercise serving-time evaluations schema checks on real per-user SQLite files."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management import migrations_v7_synthetic_eval_workflow as synthetic, schema_once
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _sqlite_only(monkeypatch: pytest.MonkeyPatch):
    """Exercise SQLite directly, independently of server configuration and SQLAlchemy."""
    schema_once.reset("evaluations")
    monkeypatch.setattr(EvaluationsDatabase, "_resolve_backend", lambda self: (None, False))
    monkeypatch.setenv("EVALS_ABTEST_PERSISTENCE", "legacy")
    try:
        yield
    finally:
        schema_once.reset("evaluations")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "status", "table"),
    [
        ("recipe-runs/missing", 404, "evaluation_recipe_runs"),
        ("synthetic/queue", 200, "synthetic_eval_draft_samples"),
    ],
)
async def test_warm_requests_only_verify_schema_and_read_data(
    async_api_client,
    auth_headers,
    temp_db_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    status: int,
    table: str,
) -> None:
    """Record attempted SQL before execution so failed duplicate ALTERs also count."""
    EvaluationsDatabase(str(temp_db_path))
    connect = sqlite3.connect
    statements: list[str] = []
    connections = 0

    class RecordingCursor(sqlite3.Cursor):
        def execute(self, sql, parameters=()):
            statements.append(sql.strip().lower())
            return super().execute(sql, parameters)

    class RecordingConnection(sqlite3.Connection):
        def cursor(self, factory=RecordingCursor):
            return super().cursor(factory)

        def execute(self, sql, parameters=()):
            return self.cursor().execute(sql, parameters)

    def observed_connect(database, *args, **kwargs):
        nonlocal connections
        if str(database) == str(temp_db_path):
            connections += 1
            kwargs["factory"] = RecordingConnection
        return connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", observed_connect)
    response = await async_api_client.get(f"/api/v1/evaluations/{route}", headers=auth_headers)
    assert response.status_code == status
    assert all(sql.startswith(("select", "pragma foreign_keys")) for sql in statements), statements
    assert any("schema_version" in sql for sql in statements)
    assert any(table in sql and "limit 0" not in sql for sql in statements)
    assert connections <= 3
    assert len(statements) <= 8


def test_concurrent_initialization_is_once_per_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Parallel callers share bootstrap work only when they open the same file."""
    paths = [str(tmp_path / f"{owner}.db") for owner in ("first", "second")]
    migrate = synthetic.migrate_to_synthetic_eval_workflow
    calls: list[str] = []
    ready = Barrier(4)

    def observed(path: str) -> bool:
        calls.append(path)
        return migrate(path)

    def initialize(path: str) -> EvaluationsDatabase:
        ready.wait(timeout=10)
        return EvaluationsDatabase(path)

    monkeypatch.setattr(synthetic, "migrate_to_synthetic_eval_workflow", observed)
    with ThreadPoolExecutor(max_workers=4) as pool:
        databases = list(pool.map(initialize, paths * 2))
    assert sorted(calls) == paths
    for db in databases:
        with db.get_connection() as conn:
            assert conn.execute("SELECT * FROM synthetic_eval_draft_samples").fetchall() == []


def test_retry_incomplete_migration_even_when_tables_exist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The base schema creates synthetic tables even if its final migration fails."""
    path = str(tmp_path / "retry.db")
    migrate = synthetic.migrate_to_synthetic_eval_workflow
    calls = 0

    def fail_once(db_path: str) -> bool:
        nonlocal calls
        calls += 1
        return calls > 1 and migrate(db_path)

    monkeypatch.setattr(synthetic, "migrate_to_synthetic_eval_workflow", fail_once)
    for _ in range(3):
        EvaluationsDatabase(path)
    assert calls == 2


def test_upgrade_after_in_place_restore_and_recreation(tmp_path: Path) -> None:
    """An older backup can have a verified v5 marker and reuse the same inode."""
    path = tmp_path / "restore.db"
    EvaluationsDatabase(str(path))
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            DROP TABLE evaluation_recipe_runs;
            CREATE TABLE evaluation_recipe_runs (
                run_id TEXT PRIMARY KEY, recipe_id TEXT, recipe_version TEXT, status TEXT, created_at TEXT
            );
            INSERT INTO evaluation_recipe_runs(run_id) VALUES ('old');
            ALTER TABLE synthetic_eval_draft_samples DROP COLUMN source_kind;
            ALTER TABLE embedding_abtest_results DROP COLUMN ranked_documents;
        """)
    older = path.read_bytes()
    EvaluationsDatabase.initialize_sqlite_schema(str(path))
    path.write_bytes(older)
    with EvaluationsDatabase(str(path)).get_connection() as conn:
        row = conn.execute("SELECT review_state, updated_at FROM evaluation_recipe_runs WHERE run_id='old'").fetchone()
        assert row["review_state"] == "not_required"
        assert row["updated_at"] is not None
        assert conn.execute("SELECT source_kind FROM synthetic_eval_draft_samples").fetchall() == []
        assert conn.execute("SELECT ranked_documents FROM embedding_abtest_results").fetchall() == []

    path.unlink()
    with EvaluationsDatabase(str(path)).get_connection() as conn:
        assert conn.execute("SELECT run_id FROM evaluation_recipe_runs").fetchall() == []


def test_reconcile_old_version_marker_even_with_current_tables(tmp_path: Path) -> None:
    """A pre-verification v5 database needs its legacy rows reconciled."""
    path = str(tmp_path / "legacy.db")
    with EvaluationsDatabase(path).get_connection() as conn, conn:
        conn.execute("UPDATE schema_version SET description='old' WHERE version=5")
        conn.execute("INSERT INTO evaluations(id,name,eval_type,eval_spec) VALUES ('legacy','Saved','rag','{}')")
    with EvaluationsDatabase(path).get_connection() as conn:
        assert (
            conn.execute("SELECT name FROM evaluations_unified WHERE evaluation_id='legacy'").fetchone()[0] == "Saved"
        )


def test_blocked_recipe_backfill_retries_after_repair(tmp_path: Path) -> None:
    """A failed UPDATE must not make a legacy recipe schema eligible for the fast path."""
    path = tmp_path / "backfill.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript("""
            CREATE TABLE evaluation_recipe_runs (
                run_id TEXT PRIMARY KEY, recipe_id TEXT, recipe_version TEXT, status TEXT, created_at TEXT
            );
            INSERT INTO evaluation_recipe_runs(run_id) VALUES ('retry');
            CREATE TRIGGER reject_backfill BEFORE UPDATE ON evaluation_recipe_runs
            BEGIN SELECT RAISE(ABORT, 'injected failure'); END;
        """)
    with pytest.raises(RuntimeError, match="evaluation recipes"):
        EvaluationsDatabase.initialize_sqlite_schema(str(path))
    with EvaluationsDatabase(str(path)).get_connection() as conn, conn:
        conn.execute("DROP TRIGGER reject_backfill")
    with EvaluationsDatabase(str(path)).get_connection() as conn:
        assert conn.execute("SELECT updated_at FROM evaluation_recipe_runs").fetchone()[0] is not None


def test_warm_open_repairs_missing_score_input_evidence_table(tmp_path: Path) -> None:
    """A restored database can have scoring runs but predate input evidence."""
    path = tmp_path / "score_inputs.db"
    with EvaluationsDatabase(str(path)).get_connection() as conn, conn:
        conn.execute("DROP TABLE embedding_abtest_score_inputs")
    with EvaluationsDatabase(str(path)).get_connection() as conn:
        assert conn.execute("SELECT identity_json FROM embedding_abtest_score_inputs").fetchall() == []


def test_warm_open_repairs_older_catalog_even_with_same_version(tmp_path: Path) -> None:
    """A restored file can have the same version counter but lack an unrelated table."""
    path = tmp_path / "catalog.db"
    with EvaluationsDatabase(str(path)).get_connection() as conn, conn:
        cookie = int(conn.execute("PRAGMA schema_version").fetchone()[0])
        conn.execute("DROP TABLE datasets")
        conn.execute(f"PRAGMA schema_version = {cookie}")
        assert conn.execute("PRAGMA schema_version").fetchone()[0] == cookie
    with EvaluationsDatabase(str(path)).get_connection() as conn:
        assert conn.execute("SELECT * FROM datasets").fetchall() == []


def test_warm_open_under_default_sqlalchemy_abtest_persistence_executes_no_ddl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default SQLAlchemy A/B-test store setup must not invalidate the evaluations fingerprint."""
    monkeypatch.setenv("EVALS_ABTEST_PERSISTENCE", "sqlalchemy")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    path = tmp_path / "default_sqlalchemy.db"
    EvaluationsDatabase(str(path))

    connect = sqlite3.connect
    statements: list[str] = []

    class RecordingCursor(sqlite3.Cursor):
        def execute(self, sql, parameters=()):
            statements.append(sql.strip().lower())
            return super().execute(sql, parameters)

    class RecordingConnection(sqlite3.Connection):
        def cursor(self, factory=RecordingCursor):
            return super().cursor(factory)

        def execute(self, sql, parameters=()):
            return self.cursor().execute(sql, parameters)

    def observed_connect(database, *args, **kwargs):
        if str(database) == str(path):
            kwargs["factory"] = RecordingConnection
        return connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", observed_connect)
    EvaluationsDatabase(str(path))
    assert statements
    assert not any(sql.startswith(("create ", "alter ", "drop ")) for sql in statements), statements
