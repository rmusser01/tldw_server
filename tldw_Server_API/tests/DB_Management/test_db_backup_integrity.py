import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management import db_migration
from tldw_Server_API.app.core.DB_Management.DB_Backups import (
    create_backup,
    create_incremental_backup,
    list_backups,
    restore_single_db_backup,
)
from tldw_Server_API.app.core.DB_Management.db_migration import DatabaseMigrator, MigrationError


@pytest.fixture
def backup_env(monkeypatch, tmp_path):
    monkeypatch.setenv("TLDW_DB_BACKUP_PATH", str(tmp_path))
    monkeypatch.setenv("TLDW_DB_ALLOWED_BASE_DIRS", str(tmp_path))
    return tmp_path


def test_create_backup_missing_source_returns_error(backup_env):

    db_path = backup_env / "missing.db"
    backup_dir = backup_env / "backups"

    result = create_backup(str(db_path), str(backup_dir), "testdb")

    assert "not found" in result.lower()
    assert not backup_dir.exists()


def test_incremental_backup_handles_quoted_paths(backup_env):

    quoted_dir = backup_env / "owner's"
    quoted_dir.mkdir()
    db_path = quoted_dir / "data.db"

    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE test (val TEXT)")
        conn.execute("INSERT INTO test (val) VALUES ('hello')")
        conn.commit()

    backup_dir = backup_env / "incremental_backups's"
    backup_dir.mkdir()
    message = create_incremental_backup(str(db_path), str(backup_dir), "data")

    assert message.lower().startswith("incremental backup created")
    backups = list(backup_dir.glob("data_incremental_*.sqlib"))
    assert len(backups) == 1

    with sqlite3.connect(backups[0]) as conn:
        rows = conn.execute("SELECT val FROM test").fetchall()
    assert rows == [("hello",)]


def test_incremental_backup_creates_directory_when_missing(backup_env):

    db_path = backup_env / "data.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE entries (val TEXT)")
        conn.execute("INSERT INTO entries (val) VALUES ('content')")
        conn.commit()

    target_dir = backup_env / "nested" / "backups"
    message = create_incremental_backup(str(db_path), str(target_dir), "data")

    assert target_dir.exists()
    assert message.lower().startswith("incremental backup created")
    backups = list(target_dir.glob("data_incremental_*.sqlib"))
    assert len(backups) == 1


def test_create_backup_accepts_sqlite_file_uri(backup_env):

    db_path = backup_env / "uri_source.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE t (val TEXT)")
        conn.execute("INSERT INTO t (val) VALUES ('hello')")
        conn.commit()

    db_uri = f"file:{db_path}?mode=rw"
    backup_dir = backup_env / "uri_backups"
    message = create_backup(db_uri, str(backup_dir), "uri")

    assert message.lower().startswith("backup created")
    backups = list(backup_dir.glob("uri_backup_*.db"))
    assert len(backups) == 1

    with sqlite3.connect(backups[0]) as conn:
        rows = conn.execute("SELECT val FROM t").fetchall()
    assert rows == [("hello",)]


def test_incremental_backup_accepts_sqlite_file_uri(backup_env):

    db_path = backup_env / "uri_incremental.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE t (val TEXT)")
        conn.execute("INSERT INTO t (val) VALUES ('hello')")
        conn.commit()

    db_uri = f"file:{db_path}?mode=rw"
    backup_dir = backup_env / "uri_incremental_backups"
    message = create_incremental_backup(db_uri, str(backup_dir), "uri")

    assert message.lower().startswith("incremental backup created")
    backups = list(backup_dir.glob("uri_incremental_*.sqlib"))
    assert len(backups) == 1

    with sqlite3.connect(backups[0]) as conn:
        rows = conn.execute("SELECT val FROM t").fetchall()
    assert rows == [("hello",)]


def test_rollback_to_backup_restores_data(backup_env):

    db_path = backup_env / "waltest.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE entries (val TEXT)")
        conn.execute("INSERT INTO entries (val) VALUES ('original')")
        conn.commit()

    migrator = DatabaseMigrator(str(db_path))
    backup_path = migrator.create_backup("baseline")

    with sqlite3.connect(db_path) as conn:
        conn.execute("INSERT INTO entries (val) VALUES ('mutated')")
        conn.commit()

    result = migrator.rollback_to_backup(backup_path)

    assert result["status"] == "success"

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT val FROM entries ORDER BY rowid").fetchall()
    assert rows == [("original",)]


def test_same_second_concurrent_migration_backups_restore_their_sources(backup_env, monkeypatch):
    class FixedTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 1, 10, tzinfo=timezone.utc)

    monkeypatch.setattr(db_migration, "datetime", FixedTime)
    first, second = (DatabaseMigrator(str(backup_env / f"{name}.db")) for name in ("alpha", "beta"))
    for migrator, label in ((first, "original"), (second, "beta")):
        with sqlite3.connect(migrator.db_path) as conn:
            conn.execute("CREATE TABLE entries (value TEXT)")
            conn.execute("INSERT INTO entries VALUES (?)", (label,))
    earliest = first.create_backup("snapshot")
    with sqlite3.connect(first.db_path) as conn:
        conn.execute("UPDATE entries SET value = 'newer'")
    sources = [first, second, first, second]
    with ThreadPoolExecutor(max_workers=len(sources)) as pool:
        paths = list(pool.map(lambda source: source.create_backup("snapshot"), sources))
    assert len({earliest, *paths}) == 1 + len(sources)
    for source, snapshot, expected in zip(sources, paths, ("newer", "beta", "newer", "beta"), strict=True):
        assert json.loads(Path(snapshot + ".json").read_text())["original_path"] == source.db_path
        with sqlite3.connect(snapshot) as conn:
            assert conn.execute("SELECT value FROM entries").fetchall() == [(expected,)]
    with pytest.raises(MigrationError, match="different source"):
        first.rollback_to_backup(paths[1])
    with sqlite3.connect(second.db_path) as conn:
        conn.execute("DELETE FROM entries")
    for source, snapshot, expected in ((first, earliest, "original"), (second, paths[1], "beta")):
        source.rollback_to_backup(snapshot)
        with sqlite3.connect(source.db_path) as conn:
            assert conn.execute("SELECT value FROM entries").fetchall() == [(expected,)]


@pytest.mark.parametrize("metadata", ["matching", "other", "missing", "invalid", "no_source"])
def test_historical_migration_restore_requires_matching_provenance(backup_env, metadata):
    live = backup_env / "current.db"
    migrator = DatabaseMigrator(str(live))
    snapshot = Path(migrator.backup_dir) / "backup_v0_20260110_000000_legacy.db"
    snapshot.parent.mkdir()
    for path, label in ((live, "live"), (snapshot, "historical")):
        with sqlite3.connect(path) as conn:
            conn.execute("CREATE TABLE entries (value TEXT)")
            conn.execute("INSERT INTO entries VALUES (?)", (label,))
    sidecar = Path(str(snapshot) + ".json")
    if metadata in {"matching", "other"}:
        original = live if metadata == "matching" else backup_env / "other.db"
        sidecar.write_text(json.dumps({"original_path": str(original), "backup_path": str(snapshot)}))
    elif metadata == "invalid":
        sidecar.write_text("broken sidecar")
    elif metadata == "no_source":
        sidecar.write_text("{}")

    if metadata == "matching":
        migrator.rollback_to_backup(str(snapshot))
        value = "historical"
    else:
        with pytest.raises(MigrationError):
            migrator.rollback_to_backup(str(snapshot))
        assert list(snapshot.parent.glob("*.db")) == [snapshot]
        value = "live"
    with sqlite3.connect(live) as conn:
        assert conn.execute("SELECT value FROM entries").fetchall() == [(value,)]


def test_metadata_write_failure_removes_unpublished_migration_backup(backup_env, monkeypatch):
    migrator = DatabaseMigrator(str(backup_env / "current.db"))
    migrator.initialize_migration_table()

    def full_volume(*args, **kwargs):
        raise OSError("backup volume full")

    monkeypatch.setattr(db_migration.json, "dump", full_volume)
    with pytest.raises(MigrationError, match="backup volume full"):
        migrator.create_backup()
    assert list(Path(migrator.backup_dir).iterdir()) == []


def test_historical_source_path_is_not_reinterpreted_through_a_new_symlink(backup_env):
    original = backup_env / "original.db"
    target = backup_env / "another.db"
    for path, label in ((original, "old"), (target, "live")):
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("CREATE TABLE entries (value TEXT)")
            conn.execute("INSERT INTO entries VALUES (?)", (label,))
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            conn.execute("SELECT 1")
    snapshot = DatabaseMigrator(str(original)).create_backup()
    original.unlink()
    original.symlink_to(target)
    with pytest.raises(MigrationError):
        DatabaseMigrator(str(target)).rollback_to_backup(snapshot)
    with closing(sqlite3.connect(target)) as conn:
        assert conn.execute("SELECT value FROM entries").fetchone() == ("live",)


def test_migration_backup_version_and_contents_use_the_same_wal_snapshot(backup_env, monkeypatch):
    db_path = backup_env / "versioned.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript("CREATE TABLE schema_version(version INTEGER); INSERT INTO schema_version VALUES (22);")
    migrator = DatabaseMigrator(str(db_path))
    reserve = db_migration.tempfile.mkstemp

    def advance_source(*args, **kwargs):
        with sqlite3.connect(db_path) as writer:
            writer.execute("UPDATE schema_version SET version=23")
        return reserve(*args, **kwargs)

    monkeypatch.setattr(db_migration.tempfile, "mkstemp", advance_source)
    path = migrator.create_backup()
    with sqlite3.connect(path) as snapshot:
        assert snapshot.execute("SELECT version FROM schema_version").fetchone()[0] == json.loads(
            Path(path + ".json").read_text()
        )["version"]


def test_restore_skips_snapshot_when_target_missing(backup_env):

    backup_dir = backup_env / "backups"
    backup_dir.mkdir()
    backup_name = "test_backup.db"
    backup_file = backup_dir / backup_name
    with sqlite3.connect(backup_file) as conn:
        conn.execute("CREATE TABLE entries (val TEXT)")
        conn.execute("INSERT INTO entries (val) VALUES ('restored content')")
        conn.commit()

    db_path = backup_env / "nested" / "restored.db"
    result = restore_single_db_backup(str(db_path), str(backup_dir), "testdb", backup_name)

    assert "restored" in result.lower()
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT val FROM entries").fetchall()
    assert rows == [("restored content",)]
    pre_restore = list(backup_dir.glob("testdb_pre_restore_*.db"))
    assert pre_restore == []


def test_restore_creates_snapshot_when_target_exists(backup_env):

    backup_dir = backup_env / "backups"
    backup_dir.mkdir()
    backup_name = "test_backup.db"
    backup_file = backup_dir / backup_name
    with sqlite3.connect(backup_file) as conn:
        conn.execute("CREATE TABLE entries (val TEXT)")
        conn.execute("INSERT INTO entries (val) VALUES ('new data')")
        conn.commit()

    db_path = backup_env / "existing.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE entries (val TEXT)")
        conn.execute("INSERT INTO entries (val) VALUES ('old data')")
        conn.commit()

    result = restore_single_db_backup(str(db_path), str(backup_dir), "testdb", backup_name)

    assert "restored" in result.lower()
    snapshot_files = list(backup_dir.glob("testdb_pre_restore_*.db"))
    assert len(snapshot_files) == 1
    with sqlite3.connect(snapshot_files[0]) as conn:
        snapshot_rows = conn.execute("SELECT val FROM entries").fetchall()
    assert snapshot_rows == [("old data",)]
    with sqlite3.connect(db_path) as conn:
        restored_rows = conn.execute("SELECT val FROM entries").fetchall()
    assert restored_rows == [("new data",)]


def test_restore_allows_target_db_outside_backup_root(monkeypatch, tmp_path):
    backup_root = tmp_path / "backups_root"
    db_root = tmp_path / "runtime_db_root"
    backup_root.mkdir()
    db_root.mkdir()

    monkeypatch.setenv("TLDW_DB_BACKUP_PATH", str(backup_root))
    monkeypatch.setenv("TLDW_DB_ALLOWED_BASE_DIRS", str(db_root))

    backup_dir = backup_root / "authnz"
    backup_dir.mkdir()
    backup_name = "authnz_backup.db"
    backup_file = backup_dir / backup_name
    with sqlite3.connect(backup_file) as conn:
        conn.execute("CREATE TABLE entries (val TEXT)")
        conn.execute("INSERT INTO entries (val) VALUES ('restored')")
        conn.commit()

    db_path = db_root / "users.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE entries (val TEXT)")
        conn.execute("INSERT INTO entries (val) VALUES ('live')")
        conn.commit()

    result = restore_single_db_backup(str(db_path), str(backup_dir), "authnz", backup_name)

    assert "restored" in result.lower()
    with sqlite3.connect(db_path) as conn:
        restored_rows = conn.execute("SELECT val FROM entries").fetchall()
    assert restored_rows == [("restored",)]

    snapshot_files = list(backup_dir.glob("authnz_pre_restore_*.db"))
    assert len(snapshot_files) == 1
    with sqlite3.connect(snapshot_files[0]) as conn:
        snapshot_rows = conn.execute("SELECT val FROM entries").fetchall()
    assert snapshot_rows == [("live",)]


def test_restore_busy_target_fails_without_overwrite(backup_env):
    db_path = backup_env / "busy.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE entries (val TEXT)")
        conn.execute("INSERT INTO entries (val) VALUES ('live')")
        conn.commit()

    backup_dir = backup_env / "backups"
    backup_dir.mkdir()
    backup_name = "busy_backup.db"
    backup_file = backup_dir / backup_name
    with sqlite3.connect(backup_file) as conn:
        conn.execute("CREATE TABLE entries (val TEXT)")
        conn.execute("INSERT INTO entries (val) VALUES ('backup')")
        conn.commit()

    blocker = sqlite3.connect(db_path, timeout=0.1)
    blocker.execute("BEGIN EXCLUSIVE")
    try:
        result = restore_single_db_backup(str(db_path), str(backup_dir), "busy", backup_name)
    finally:
        blocker.rollback()
        blocker.close()

    assert "busy/locked" in result.lower()
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT val FROM entries").fetchall()
    assert rows == [("live",)]


def test_restore_rejects_invalid_backup_name(backup_env):

    backup_dir = backup_env / "backups"
    backup_dir.mkdir()
    db_path = backup_env / "restore.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE entries (val TEXT)")
        conn.execute("INSERT INTO entries (val) VALUES ('existing data')")
        conn.commit()

    result = restore_single_db_backup(str(db_path), str(backup_dir), "data", "../evil.db")

    assert "invalid backup name" in result.lower()
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT val FROM entries").fetchall()
    assert rows == [("existing data",)]


def test_backup_round_trip_uses_flat_directory(backup_env):

    db_path = backup_env / "data.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE entries (val TEXT)")
        conn.execute("INSERT INTO entries (val) VALUES ('original')")
        conn.commit()

    backup_dir = backup_env / "backups"
    message = create_backup(str(db_path), str(backup_dir), "data")
    assert message.lower().startswith("backup created")

    backups = sorted(backup_dir.glob("*.db"))
    assert len(backups) == 1
    backup_file = backups[0]
    assert backup_file.parent == backup_dir
    assert backup_file.name.startswith("data_backup_")

    listing = list_backups(str(backup_dir))
    assert backup_file.name in listing.splitlines()

    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM entries")
        conn.commit()

    result = restore_single_db_backup(str(db_path), str(backup_dir), "data", backup_file.name)
    assert "restored" in result.lower()

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT val FROM entries").fetchall()
    assert rows == [("original",)]


def test_create_backup_rejects_absolute_db_path_outside_allowed_root(backup_env):
    outside_db = backup_env.parent / "outside.db"
    outside_db.write_text("data")
    backup_dir = backup_env / "backups"

    result = create_backup(str(outside_db), str(backup_dir), "testdb")

    assert "invalid database path" in result.lower()


def test_create_backup_rejects_traversal_backup_dir(backup_env):
    db_path = backup_env / "data.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE entries (val TEXT)")
        conn.execute("INSERT INTO entries (val) VALUES ('data')")
        conn.commit()
    backup_dir = "../escape"

    result = create_backup(str(db_path), backup_dir, "testdb")

    assert "invalid backup directory" in result.lower()
