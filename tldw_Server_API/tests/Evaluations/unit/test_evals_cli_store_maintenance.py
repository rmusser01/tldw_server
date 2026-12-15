"""Exercise the database chosen by the registered evaluation maintenance commands."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from click.testing import CliRunner

from tldw_Server_API.cli.evals_cli import main


@pytest.fixture
def selected_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

    monkeypatch.setenv("COLUMNS", "320")
    selected = tmp_path / "selected #1.db"
    default = tmp_path / "default.db"
    for database in (selected, default):
        with closing(sqlite3.connect(database)) as conn, conn:
            conn.executescript("""
                CREATE TABLE evaluations (id TEXT PRIMARY KEY);
                CREATE TABLE evaluation_runs (id TEXT PRIMARY KEY);
                CREATE TABLE audit_events (
                    id INTEGER PRIMARY KEY, event_id TEXT, timestamp TEXT, action TEXT, outcome TEXT
                );
                INSERT INTO evaluations VALUES ('definition');
                INSERT INTO evaluation_runs VALUES ('run');
                INSERT INTO audit_events (event_id, timestamp) VALUES
                    ('old', '2000-02-01T14:00:00+02:00'), ('recent', CURRENT_TIMESTAMP);
            """)
    monkeypatch.setattr(DatabasePaths, "get_evaluations_db_path", staticmethod(lambda _owner: default))
    return selected


def invoke(path: Path, *args: str):
    return CliRunner().invoke(main, ["--quiet", "--db-path", str(path), "db", *args])


def audit_ids(path: Path) -> list[str]:
    with closing(sqlite3.connect(path)) as conn:
        return [row[0] for row in conn.execute("SELECT event_id FROM audit_events ORDER BY id")]


def test_cleanup_previews_and_deletes_only_selected_evaluation_audit_events(
    selected_store: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tldw_Server_API.app.core.Audit import unified_audit_service

    def unexpected_global_service(*_args, **_kwargs):
        pytest.fail("Evaluation cleanup reached the global audit service")

    monkeypatch.setattr(unified_audit_service, "UnifiedAuditService", unexpected_global_service)
    preview = invoke(selected_store, "cleanup", "--days", "30", "--dry-run")
    assert preview.exit_code == 0, preview.output
    assert "1 evaluation audit event" in preview.output and str(selected_store) in preview.output
    assert audit_ids(selected_store) == ["old", "recent"]

    applied = invoke(selected_store, "cleanup", "--days", "30")
    assert applied.exit_code == 0, applied.output
    assert "1 evaluation audit event" in applied.output and str(selected_store) in applied.output
    assert audit_ids(selected_store) == ["recent"]
    assert audit_ids(selected_store.with_name("default.db")) == ["old", "recent"]
    with closing(sqlite3.connect(selected_store)) as conn:
        assert conn.execute("SELECT id FROM evaluations").fetchall() == [("definition",)]
        assert conn.execute("SELECT id FROM evaluation_runs").fetchall() == [("run",)]


@pytest.mark.parametrize("days", ["-1", "0"])
def test_cleanup_rejects_invalid_retention(selected_store: Path, days: str) -> None:
    result = invoke(selected_store, "cleanup", "--dry-run", "--days", days)
    assert result.exit_code == 2 and "--days" in result.output
    assert audit_ids(selected_store) == ["old", "recent"]


@pytest.mark.parametrize("mode", [[], ["--dry-run"]], ids=["apply", "preview"])
def test_cleanup_refuses_an_unrelated_audit_schema(tmp_path: Path, mode: list[str], monkeypatch) -> None:
    from tldw_Server_API.app.core.Audit import unified_audit_service

    def unexpected_global_service(*_args, **_kwargs):
        pytest.fail("Evaluation cleanup reached the global service")

    monkeypatch.setattr(unified_audit_service, "UnifiedAuditService", unexpected_global_service)
    path = tmp_path / "unified.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE audit_events (event_id TEXT PRIMARY KEY, timestamp TEXT, category TEXT)")
        conn.execute("INSERT INTO audit_events VALUES ('keep', '2000-01-01', 'admin')")
    result = invoke(path, "cleanup", *mode)
    assert result.exit_code != 0
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT event_id FROM audit_events").fetchall() == [("keep",)]


def test_status_reports_current_cli_connection_in_json_and_table(selected_store: Path) -> None:
    result = invoke(selected_store, "status", "--format", "json")
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["database_path"] == str(selected_store)
    assert report["connection_health"] == "healthy"
    assert "cli" in report["metrics_source"].lower()
    assert (report["total_connections"], report["active_connections"], report["idle_connections"]) == (1, 1, 0)
    assert (report["checkout_count"], report["connection_errors"]) == (1, 0)

    table = invoke(selected_store, "status")
    assert table.exit_code == 0, table.output
    assert str(selected_store) in table.output and report["metrics_source"] in table.output


def test_retention_supports_legacy_evaluation_audit_only_files(selected_store: Path) -> None:
    with closing(sqlite3.connect(selected_store)) as conn, conn:
        conn.executescript("DROP TABLE evaluations; DROP TABLE evaluation_runs;")
    result = invoke(selected_store, "cleanup", "--days", "30")
    assert result.exit_code == 0, result.output
    assert audit_ids(selected_store) == ["recent"]


@pytest.mark.parametrize("missing", [False, True], ids=["healthy", "unhealthy"])
def test_json_status_is_machine_readable_at_narrow_terminal_width(selected_store: Path, monkeypatch, missing: bool) -> None:
    monkeypatch.setenv("COLUMNS", "40")
    path = selected_store.with_name("missing.db") if missing else selected_store
    result = invoke(path, "status", "--format", "json")
    assert result.exit_code == (1 if missing else 0), result.output
    assert json.loads(result.output)["database_path"] == str(path)


def test_cleanup_rolls_back_and_reports_delete_failure(selected_store: Path) -> None:
    with closing(sqlite3.connect(selected_store)) as conn, conn:
        conn.execute("""
            CREATE TRIGGER retain_audit BEFORE DELETE ON audit_events
            BEGIN SELECT RAISE(ABORT, 'retention held'); END
        """)
    result = invoke(selected_store, "cleanup", "--days", "30")
    assert result.exit_code != 0 and "retention held" in result.output
    assert audit_ids(selected_store) == ["old", "recent"]


@pytest.mark.parametrize("missing", [False, True], ids=["corrupt", "missing"])
def test_status_reports_unhealthy_selected_store_even_with_a_healthy_default(selected_store: Path, missing: bool) -> None:
    path = selected_store.with_name("broken.db")
    if not missing:
        path.write_bytes(b"this is not a SQLite file")
    result = invoke(path, "status", "--format", "json")
    assert result.exit_code != 0
    report = json.loads(result.output)
    assert report["connection_health"] == "unhealthy"
    assert report["database_path"] == str(path) and report["connection_errors"] == 1
    assert path.exists() is not missing
