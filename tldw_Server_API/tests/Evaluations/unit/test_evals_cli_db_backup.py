"""Restorability and failure semantics of tldw-evals db backup."""

import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from click.testing import CliRunner, Result

from tldw_Server_API.app.core.DB_Management.DB_Backups import restore_sqlite_database_file
from tldw_Server_API.app.core.DB_Management.db_migration import DatabaseMigrator, MigrationError
from tldw_Server_API.cli.evals_cli import main


def _backup(source: Path, destination: Path) -> Result:
    return CliRunner().invoke(main, ["--db-path", str(source), "db", "backup", str(destination)])


def _create_store(path: Path, value: str) -> None:
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE evaluation_runs(result TEXT)")
        db.execute("INSERT INTO evaluation_runs VALUES (?)", (value,))


def _results(path: Path) -> list[str]:
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
        return [row[0] for row in db.execute("SELECT result FROM evaluation_runs ORDER BY rowid")]


def test_live_wal_backup_restores_only_committed_evaluation_results(tmp_path: Path) -> None:
    source = tmp_path / "evaluations #1.db"
    _create_store(source, "checkpointed")
    destination = tmp_path / "backups" / "explicit #1.snapshot"
    with closing(sqlite3.connect(source)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        writer.execute("INSERT INTO evaluation_runs VALUES ('committed in WAL')")
        writer.commit()
        writer.execute("INSERT INTO evaluation_runs VALUES ('uncommitted')")
        result = _backup(source, destination)
        assert result.exit_code == 0, result.output  # nosec B101
        assert _results(destination) == ["checkpointed", "committed in WAL"]  # nosec B101
    assert list(destination.parent.iterdir()) == [destination]  # nosec B101
    with closing(sqlite3.connect(source)) as conn, conn:
        conn.execute("DELETE FROM evaluation_runs")
    # A standalone CLI snapshot carries no source sidecar. Migration rollback
    # must refuse it, while explicit file restore still checks the recovery fence.
    with pytest.raises(MigrationError, match="Cannot verify backup source"):
        DatabaseMigrator(str(source)).rollback_to_backup(str(destination))
    assert _results(source) == []  # nosec B101
    assert list(destination.parent.iterdir()) == [destination]  # nosec B101
    restore_sqlite_database_file(source_db_path=str(destination), target_db_path=str(source))
    assert _results(source) == ["checkpointed", "committed in WAL"]  # nosec B101


def test_existing_directory_and_existing_backup_can_be_reused(tmp_path: Path) -> None:
    source = tmp_path / "evaluations.db"
    _create_store(source, "new")
    output_directory = tmp_path / "elsewhere"
    output_directory.mkdir()
    destination = output_directory / source.name
    _create_store(destination, "old")
    result = _backup(source, output_directory)
    assert result.exit_code == 0, result.output  # nosec B101
    assert _results(destination) == ["new"]  # nosec B101


@pytest.mark.parametrize("failure", ["corrupt", "locked", "publish"])
@pytest.mark.timeout(10)
def test_backup_failure_preserves_existing_backup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    source = tmp_path / "source.db"
    destination = tmp_path / "saved.db"
    _create_store(destination, "prior")
    _create_store(source, "new")
    if failure == "corrupt":
        source.write_bytes(b"invalid sqlite database")
    if failure == "publish":
        real_replace = os.replace

        def fail_publication(src, dst, *args, **kwargs):
            if Path(dst) == destination:
                raise OSError("injected publication failure")
            return real_replace(src, dst, *args, **kwargs)

        monkeypatch.setattr(os, "replace", fail_publication)
    with closing(sqlite3.connect(source)) as blocker:
        if failure == "locked":
            blocker.execute("BEGIN EXCLUSIVE")
        result = _backup(source, destination)
    assert result.exit_code == 1, result.output  # nosec B101
    assert "Database backup failed" in result.output  # nosec B101
    assert "Database backed up to" not in result.output  # nosec B101
    assert _results(destination) == ["prior"]  # nosec B101
    assert set(tmp_path.iterdir()) == {source, destination}  # nosec B101


@pytest.mark.parametrize("alias", ["same", "hardlink", "symlink", "wal", "shm", "journal"])
def test_backup_rejects_source_and_sidecar_aliases(tmp_path: Path, alias: str) -> None:
    source = tmp_path / "source.db"
    _create_store(source, "original")
    if alias in {"wal", "shm", "journal"}:
        destination = Path(f"{source}-{alias}")
    elif alias == "same":
        destination = source
    else:
        destination = tmp_path / "alias.db"
        if alias == "symlink":
            destination.symlink_to(source)
        else:
            destination.hardlink_to(source)
    result = _backup(source, destination)
    assert result.exit_code == 1, result.output  # nosec B101
    assert _results(source) == ["original"]  # nosec B101
    if alias in {"wal", "shm", "journal"}:
        assert not destination.exists()  # nosec B101


def test_backup_preserves_active_wal_destination(tmp_path: Path) -> None:
    source = tmp_path / "source.db"
    target = tmp_path / "target.db"
    _create_store(source, "new")
    _create_store(target, "old")
    with closing(sqlite3.connect(target)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("INSERT INTO evaluation_runs VALUES ('live')")
        writer.commit()
        result = _backup(source, target)
        assert result.exit_code == 1, result.output  # nosec B101
        assert _results(target) == ["old", "live"]  # nosec B101
