"""Evaluation DB bootstrap and audit-history regression tests against real SQLite files."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from click.testing import CliRunner

from tldw_Server_API.app.core.DB_Management import migrations_v6_audit_logging as audit
from tldw_Server_API.cli.evals_cli import main

pytestmark = pytest.mark.integration


def _create_rate_limits(path: Path) -> None:
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE user_rate_limits (user_id TEXT PRIMARY KEY, tier TEXT, evaluations_per_day INTEGER)")


def _snapshot(path: Path) -> list[str]:
    with closing(sqlite3.connect(path)) as conn:
        return list(conn.iterdump())


def _record_existing_probe(conn: sqlite3.Connection) -> None:
    conn.execute(
        """INSERT INTO audit_events(event_id, timestamp, event_type, severity, action, outcome)
           VALUES ('retained', CURRENT_TIMESTAMP, 'test.migration_verify', 'low', 'existing event', 'success')"""
    )


def test_failed_fresh_audit_migration_can_be_retried(tmp_path: Path) -> None:
    path = tmp_path / "evaluations.db"
    before = _snapshot(path)
    assert not audit.migrate_audit_logging(str(path))  # nosec B101
    assert _snapshot(path) == before  # nosec B101

    _create_rate_limits(path)
    assert audit.migrate_audit_logging(str(path))  # nosec B101


def test_failed_verification_rolls_back_only_this_invocations_changes(tmp_path: Path) -> None:
    path = tmp_path / "evaluations.db"
    _create_rate_limits(path)
    assert audit.migrate_audit_logging(str(path))  # nosec B101
    with closing(sqlite3.connect(path)) as conn, conn:
        _record_existing_probe(conn)
        conn.execute("DROP TABLE audit_configuration")
        conn.execute("""CREATE TRIGGER reject_probe BEFORE INSERT ON audit_events
                        WHEN NEW.event_type = 'test.migration_verify'
                        BEGIN SELECT RAISE(ABORT, 'injected verification failure'); END""")
    before = _snapshot(path)
    assert not audit.migrate_audit_logging(str(path))  # nosec B101
    assert _snapshot(path) == before  # nosec B101

    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("DROP TRIGGER reject_probe")
    assert audit.migrate_audit_logging(str(path))  # nosec B101
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT event_id FROM audit_events").fetchall() == [("retained",)]  # nosec B101


def test_verification_and_rerun_leave_rows_markers_and_probe_side_effects_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "evaluations.db"
    _create_rate_limits(path)
    assert audit.migrate_audit_logging(str(path))  # nosec B101
    with closing(sqlite3.connect(path)) as conn, conn:
        _record_existing_probe(conn)
        conn.execute("UPDATE audit_configuration SET retention_days = 7")
        conn.execute("CREATE TABLE observed_inserts (event_id TEXT)")
        conn.execute("""CREATE TRIGGER observe_insert AFTER INSERT ON audit_events
                        BEGIN INSERT INTO observed_inserts VALUES (NEW.event_id); END""")
    before = _snapshot(path)
    assert audit.verify_audit_migration(str(path))  # nosec B101
    assert audit.migrate_audit_logging(str(path))  # nosec B101
    assert _snapshot(path) == before  # nosec B101


def test_unexpected_verification_failure_returns_false_and_keeps_history(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "evaluations.db"
    _create_rate_limits(path)
    assert audit.migrate_audit_logging(str(path))  # nosec B101
    with closing(sqlite3.connect(path)) as conn, conn:
        _record_existing_probe(conn)
        conn.execute("DROP TABLE audit_configuration")
    before = _snapshot(path)

    def fail_verification(conn: sqlite3.Connection) -> None:
        raise RuntimeError("injected verifier failure")

    monkeypatch.setattr(audit, "_verify_schema", fail_verification)
    assert not audit.migrate_audit_logging(str(path))  # nosec B101
    assert _snapshot(path) == before  # nosec B101


def test_repair_restores_required_index_and_rate_limit_trigger(tmp_path: Path) -> None:
    path = tmp_path / "evaluations.db"
    _create_rate_limits(path)
    assert audit.migrate_audit_logging(str(path))  # nosec B101
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("DROP INDEX idx_audit_timestamp")
        conn.execute("DROP TRIGGER audit_rate_limit_changes")
    assert not audit.verify_audit_migration(str(path))  # nosec B101
    assert audit.migrate_audit_logging(str(path))  # nosec B101
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("INSERT INTO user_rate_limits VALUES ('reader','free',5)")
        conn.execute("UPDATE user_rate_limits SET tier = 'premium' WHERE user_id = 'reader'")
        assert conn.execute("SELECT user_id, event_type FROM audit_events").fetchall() == [  # nosec B101
            ("reader", "config.tier_upgrade")
        ]


def test_registered_cli_initializes_configured_store_and_preserves_data(tmp_path: Path, monkeypatch) -> None:
    from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase

    def unexpected_shared_backend(self):
        pytest.fail("The SQLite CLI bootstrap resolved the server's shared content backend")

    monkeypatch.setattr(EvaluationsDatabase, "_resolve_backend", unexpected_shared_backend)
    path = tmp_path / "nested" / "evaluations.db"
    config = tmp_path / "evaluations.yaml"
    config.write_text(f"database:\n  path: {path}\n", encoding="utf-8")
    args = ["--config", str(config), "db", "init"]
    runner = CliRunner()
    first = runner.invoke(main, args)
    assert first.exit_code == 0, first.output  # nosec B101
    with closing(sqlite3.connect(path)) as conn, conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
        required_tables = {
            "evaluations",
            "evaluation_runs",
            "evaluation_recipe_runs",
            "evaluations_unified",
            "webhook_deliveries",
            "synthetic_eval_draft_samples",
            "user_rate_limits",
            "audit_events",
            "audit_configuration",
            "audit_cleanup_log",
        }
        assert required_tables <= tables  # nosec B101
        assert conn.execute("SELECT version FROM schema_version WHERE version = 5").fetchone() == (5,)  # nosec B101
        assert conn.execute("SELECT version FROM migrations WHERE version = 6").fetchone() == (6,)  # nosec B101
        _record_existing_probe(conn)
        conn.execute("INSERT INTO evaluations(id, name, eval_type, eval_spec) VALUES ('sample','name','geval','{}')")
    second = runner.invoke(main, args)
    assert second.exit_code == 0, second.output  # nosec B101
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT id FROM evaluations").fetchall() == [("sample",)]  # nosec B101
        assert conn.execute("SELECT event_id FROM audit_events").fetchall() == [("retained",)]  # nosec B101


@pytest.mark.parametrize("failed_step", ["core", "audit"])
def test_registered_init_reports_migration_failure(tmp_path: Path, monkeypatch, failed_step: str) -> None:
    from tldw_Server_API.app.core.DB_Management import migrations_v7_synthetic_eval_workflow as synthetic

    module, function = (
        (synthetic, "migrate_to_synthetic_eval_workflow") if failed_step == "core" else (audit, "migrate_audit_logging")
    )
    calls = []

    def fail(path):
        calls.append(str(path))
        return False

    monkeypatch.setattr(module, function, fail)
    path = tmp_path / "configured.db"
    result = CliRunner().invoke(main, ["--db-path", str(path), "db", "init"])
    assert calls == [str(path)]  # nosec B101
    assert result.exit_code == 1, result.output  # nosec B101
    assert "Database initialized at" not in result.output  # nosec B101


def test_serving_skips_verified_v5_but_registered_init_reconciles_legacy_rows(tmp_path: Path, monkeypatch) -> None:
    from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase

    monkeypatch.setattr(EvaluationsDatabase, "_resolve_backend", lambda self: (None, False))
    monkeypatch.setenv("EVALS_ABTEST_PERSISTENCE", "legacy")
    path = tmp_path / "verified.db"
    args = ["--db-path", str(path), "db", "init"]
    first = CliRunner().invoke(main, args)
    assert first.exit_code == 0, first.output  # nosec B101
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("INSERT INTO evaluations(id, name, eval_type, eval_spec) VALUES ('late', 'Late entry', 'rag', '{}')")

    EvaluationsDatabase(str(path))
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT name FROM evaluations_unified WHERE evaluation_id='late'").fetchall() == []  # nosec B101

    repair = CliRunner().invoke(main, args)
    assert repair.exit_code == 0, repair.output  # nosec B101
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT name FROM evaluations_unified WHERE evaluation_id='late'").fetchone() == (  # nosec B101
            "Late entry",
        )


@pytest.mark.parametrize("official_v1", [True, False], ids=["v1", "six-column"])
def test_registered_init_backfills_pre_owner_evaluation_stores(tmp_path: Path, official_v1: bool) -> None:
    from tldw_Server_API.app.core.DB_Management.migrations import create_evaluations_migrations

    path = tmp_path / "legacy.db"
    if official_v1:
        create_evaluations_migrations(path).migrate(target_version=1)
    with closing(sqlite3.connect(path)) as conn, conn:
        if not official_v1:
            conn.execute("""CREATE TABLE internal_evaluations (
                evaluation_id TEXT PRIMARY KEY, evaluation_type TEXT, created_at TEXT,
                input_data TEXT, results TEXT, metadata TEXT)""")
        conn.execute("""INSERT INTO internal_evaluations(evaluation_id, evaluation_type, created_at, input_data, results, metadata)
                        VALUES ('historic', 'rag', '2020-01-01', 'input', 'result', '{}')""")
    result = CliRunner().invoke(main, ["--db-path", str(path), "db", "init"])
    assert result.exit_code == 0, result.output  # nosec B101
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("""SELECT evaluation_id, results, user_id, status FROM evaluations_unified""").fetchall() == [  # nosec B101
            ("historic", "result", None, "completed")
        ]
        assert conn.execute("SELECT version FROM migrations WHERE version=6").fetchone() == (6,)  # nosec B101
