"""Recoverable v5 migration of legacy and partially populated SQLite evaluation stores."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.migrations import create_evaluations_migrations
from tldw_Server_API.app.core.DB_Management.migrations_v5_unified_evaluations import migrate_to_unified_evaluations


def _seed_v1(conn: sqlite3.Connection, *, create_table: bool = True) -> None:
    if create_table:
        conn.execute("""
            CREATE TABLE internal_evaluations (
                evaluation_id TEXT PRIMARY KEY, evaluation_type TEXT NOT NULL, created_at TEXT NOT NULL,
                input_data TEXT, results TEXT, metadata TEXT)
        """)
    conn.executemany(
        "INSERT INTO internal_evaluations(evaluation_id,evaluation_type,created_at,input_data,results,metadata) "
        "VALUES (?, 'rag', '2020-01-02', ?, ?, ?)",
        [("first", '{"q":1}', '{"score":1}', '{"m":1}'), ("second", "{}", "{}", None)],
    )


@pytest.mark.parametrize("use_v1_migration", [False, True], ids=["six-column", "v1-ddl"])
def test_v5_backfills_legacy_v1_without_owner_or_status(tmp_path: Path, use_v1_migration: bool) -> None:
    path = tmp_path / "legacy.db"
    if use_v1_migration:
        create_evaluations_migrations(path).migrate(target_version=1)
    with closing(sqlite3.connect(path)) as conn, conn:
        _seed_v1(conn, create_table=not use_v1_migration)
    assert migrate_to_unified_evaluations(str(path))  # nosec B101
    with closing(sqlite3.connect(path)) as conn:
        rows = conn.execute("""
            SELECT id, evaluation_id, name, evaluation_type, created_at, input_data, results, metadata,
                   eval_spec, user_id, status
            FROM evaluations_unified ORDER BY evaluation_id
        """).fetchall()
    assert rows == [  # nosec B101
        ("first", "first", "Internal rag - first", "rag", "2020-01-02", '{"q":1}', '{"score":1}', '{"m":1}',
         '{"m":1}', None, "completed"),
        ("second", "second", "Internal rag - second", "rag", "2020-01-02", "{}", "{}", None, "{}", None, "completed"),
    ]


def test_v5_reconciles_partial_destination_preserving_newer_unified_values(tmp_path: Path) -> None:
    path = tmp_path / "partial.db"
    assert migrate_to_unified_evaluations(str(path))  # nosec B101
    with closing(sqlite3.connect(path)) as conn, conn:
        _seed_v1(conn)
        conn.execute("""
            CREATE TABLE evaluations (id TEXT PRIMARY KEY, name TEXT, description TEXT, eval_type TEXT,
                eval_spec TEXT, created_at TEXT, updated_at TEXT, created_by TEXT, metadata TEXT,
                deleted_at TEXT, dataset_id TEXT)
        """)
        conn.executemany(
            "INSERT INTO evaluations(id, name, eval_type, eval_spec, created_at) VALUES (?, ?, 'qa', '{}', '2020-01-01')",
            [("second", "OpenAI definition"), ("third", "Only in definitions")],
        )
        conn.executemany(
            "INSERT INTO evaluations_unified(id, evaluation_id, name, evaluation_type, eval_spec, status, user_id) "
            "VALUES (?, ?, ?, 'custom', '{}', 'running', 'current owner')",
            [("historical-id", "first", "edited"), ("native", "native", "native evaluation")],
        )
        conn.execute("DROP INDEX idx_unified_status")
        conn.execute("DROP TABLE webhook_deliveries")

    for _ in range(2):
        assert migrate_to_unified_evaluations(str(path))  # nosec B101
        with closing(sqlite3.connect(path)) as conn:
            assert conn.execute(  # nosec B101
                "SELECT id, evaluation_id, name, status, user_id FROM evaluations_unified ORDER BY evaluation_id"
            ).fetchall() == [
                ("historical-id", "first", "edited", "running", "current owner"),
                ("native", "native", "native evaluation", "running", "current owner"),
                ("second", "second", "OpenAI definition", "completed", None),
                ("third", "third", "Only in definitions", "completed", None),
            ]
            assert conn.execute(  # nosec B101
                "SELECT name FROM sqlite_schema WHERE name IN ('idx_unified_status','webhook_deliveries') ORDER BY name"
            ).fetchall() == [("idx_unified_status",), ("webhook_deliveries",)]


@pytest.mark.parametrize("ignore_marker", [False, True], ids=["reject-marker", "ignore-marker"])
def test_v5_late_failure_rolls_back_ddl_and_backfill_then_retries(tmp_path: Path, ignore_marker: bool) -> None:
    path = tmp_path / "retry.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        _seed_v1(conn)
        conn.execute("ALTER TABLE internal_evaluations ADD COLUMN user_id TEXT")
        conn.execute("ALTER TABLE internal_evaluations ADD COLUMN status TEXT")
        conn.execute("UPDATE internal_evaluations SET user_id='original', status='failed'")
        conn.execute("CREATE TABLE audit_events(event_id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO audit_events VALUES ('existing')")
        if ignore_marker:
            conn.execute("CREATE TABLE schema_version(version INTEGER PRIMARY KEY, description TEXT)")
            conn.execute("CREATE TRIGGER ignore_version BEFORE INSERT ON schema_version BEGIN SELECT RAISE(IGNORE); END")
        else:
            conn.execute("CREATE TABLE schema_version(version INTEGER PRIMARY KEY CHECK(version != 5), description TEXT)")
        before = conn.execute("SELECT type,name,sql FROM sqlite_schema ORDER BY name").fetchall()
    assert not migrate_to_unified_evaluations(str(path))  # nosec B101
    with closing(sqlite3.connect(path)) as conn, conn:
        assert conn.execute("SELECT type,name,sql FROM sqlite_schema ORDER BY name").fetchall() == before  # nosec B101
        assert conn.execute("SELECT * FROM audit_events").fetchall() == [("existing",)]  # nosec B101
        conn.execute("DROP TABLE schema_version")
    assert migrate_to_unified_evaluations(str(path))  # nosec B101
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT user_id,status FROM evaluations_unified").fetchall() == [  # nosec B101
            ("original", "failed"), ("original", "failed"),
        ]
        assert conn.execute("SELECT version FROM schema_version").fetchall() == [(5,)]  # nosec B101


def test_v5_reports_an_unbackfilled_row_and_preserves_prior_destination(tmp_path: Path) -> None:
    path = tmp_path / "interrupted.db"
    assert migrate_to_unified_evaluations(str(path))  # nosec B101
    with closing(sqlite3.connect(path)) as conn, conn:
        _seed_v1(conn)
        conn.execute("""
            CREATE TRIGGER skip_one BEFORE INSERT ON evaluations_unified
            WHEN NEW.evaluation_id = 'second' BEGIN SELECT RAISE(IGNORE); END
        """)
    assert not migrate_to_unified_evaluations(str(path))  # nosec B101
    with closing(sqlite3.connect(path)) as conn, conn:
        assert conn.execute("SELECT COUNT(*) FROM evaluations_unified").fetchone()[0] == 0  # nosec B101
        conn.execute("DROP TRIGGER skip_one")
    assert migrate_to_unified_evaluations(str(path))  # nosec B101


def test_v5_rejects_index_name_owned_by_another_table(tmp_path: Path) -> None:
    path = tmp_path / "index-collision.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        _seed_v1(conn)
        conn.execute("CREATE INDEX idx_unified_status ON internal_evaluations(evaluation_type)")
    assert not migrate_to_unified_evaluations(str(path))  # nosec B101
    with closing(sqlite3.connect(path)) as conn, conn:
        assert conn.execute("SELECT name FROM sqlite_schema WHERE name='evaluations_unified'").fetchone() is None  # nosec B101
        conn.execute("DROP INDEX idx_unified_status")
    assert migrate_to_unified_evaluations(str(path))  # nosec B101


@pytest.mark.parametrize("invalid_id", ["", None])
def test_v5_rejects_unaddressable_legacy_rows_without_losing_valid_rows(tmp_path: Path, invalid_id) -> None:
    path = tmp_path / "invalid.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        _seed_v1(conn)
        conn.execute("UPDATE internal_evaluations SET evaluation_id=? WHERE evaluation_id='first'", (invalid_id,))
    assert not migrate_to_unified_evaluations(str(path))  # nosec B101
    with closing(sqlite3.connect(path)) as conn, conn:
        assert conn.execute("SELECT COUNT(*) FROM internal_evaluations").fetchone()[0] == 2  # nosec B101
        assert conn.execute("SELECT name FROM sqlite_schema WHERE name='evaluations_unified'").fetchone() is None  # nosec B101
        conn.execute("UPDATE internal_evaluations SET evaluation_id='repaired' WHERE evaluation_id IS ?", (invalid_id,))
    assert migrate_to_unified_evaluations(str(path))  # nosec B101


def test_serving_bootstrap_repairs_old_v5_marker_then_avoids_writes_and_history_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "warm.db"
    assert migrate_to_unified_evaluations(str(path))  # nosec B101
    with closing(sqlite3.connect(path)) as conn, conn:
        _seed_v1(conn)
        conn.execute(
            "UPDATE schema_version SET description='Unified evaluations with webhooks and per-user rate limiting' "
            "WHERE version=5"
        )
    assert migrate_to_unified_evaluations(str(path), verify_existing=False)  # nosec B101
    with closing(sqlite3.connect(path)) as writer:
        assert writer.execute("SELECT COUNT(*) FROM evaluations_unified").fetchone()[0] == 2  # nosec B101
        writer.execute("BEGIN IMMEDIATE")
        connect = sqlite3.connect
        reads = set()

        def record_read(action, table, column, db_name, trigger):
            if action == sqlite3.SQLITE_READ:
                reads.add(table)
            return sqlite3.SQLITE_OK

        def observed_connection(*args, **kwargs):
            conn = connect(*args, timeout=0.05, **kwargs)
            conn.set_authorizer(record_read)
            return conn

        monkeypatch.setattr(sqlite3, "connect", observed_connection)
        assert migrate_to_unified_evaluations(str(path), verify_existing=False)  # nosec B101
        assert "schema_version" in reads  # nosec B101
        assert not {"internal_evaluations", "evaluations", "evaluations_unified"}.intersection(reads)  # nosec B101
