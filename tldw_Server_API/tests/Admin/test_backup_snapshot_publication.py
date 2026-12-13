"""Exercise snapshot identity, inventory and retention at the service boundary."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.DB_Management import DB_Backups as backups
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.services import admin_data_ops_service as service

pytestmark = pytest.mark.unit


@pytest.fixture
def workspace(backup_workspace, monkeypatch):
    class FrozenTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 1, 2, 3, 4, 5, tzinfo=tz)

    source = backup_workspace / "live.db"
    with closing(sqlite3.connect(source)) as db:
        db.execute("CREATE TABLE marker (value TEXT)")
        db.execute("INSERT INTO marker VALUES ('first')")
        db.commit()
    monkeypatch.setitem(service.DATASET_DB_RESOLVERS, "prompts", lambda _: source)
    monkeypatch.setattr(backups, "datetime", FrozenTime)
    service._reset_backup_cache_for_tests()
    try:
        yield source
    finally:
        service._reset_backup_cache_for_tests()


def marker(path):
    with closing(sqlite3.connect(path)) as db:
        return db.execute("SELECT value FROM marker").fetchone()[0]


@pytest.mark.parametrize("backup_type", ["full", "incremental"])
def test_same_second_sqlite_snapshots_restore_each_version_and_legacy_id(workspace, backup_type):
    def create():
        return service.create_backup_snapshot(dataset="prompts", user_id=1, backup_type=backup_type, max_backups=None)

    first = create()
    with closing(sqlite3.connect(workspace)) as db:
        db.execute("UPDATE marker SET value = 'second'")
        db.commit()
    second = create()
    assert first.filename != second.filename
    directory = Path(first.path).parent
    legacy = directory / (
        "prompts_incremental_20200101_010101.sqlib"
        if backup_type == "incremental"
        else "prompts_backup_20200101_010101.db"
    )
    legacy.write_bytes(Path(first.path).read_bytes())

    for backup_id, expected in [(first.filename, "first"), (second.filename, "second"), (legacy.name, "first")]:
        service.restore_backup_snapshot(dataset="prompts", user_id=1, backup_id=backup_id)
        assert marker(workspace) == expected
    assert sorted(marker(path) for path in directory.glob("prompts_pre_restore_*.db")) == ["first", "second", "second"]


@pytest.mark.parametrize("kind", ["full", "incremental", "pre_restore", "pg_dump"])
def test_partial_writes_are_hidden_from_inventory_and_retention(workspace, monkeypatch, kind):
    dataset, user_id = ("authnz", None) if kind == "pg_dump" else ("prompts", 1)
    directory = Path(service._backup_dir_for_dataset(dataset, user_id))
    directory.mkdir(parents=True)
    previous = directory / (
        "authnz_pgdump_20200101_010101.dump" if kind == "pg_dump" else "prompts_backup_20200101_010101.db"
    )
    previous.write_bytes(b"old dump" if kind == "pg_dump" else workspace.read_bytes())
    observed = []

    def interrupt(staged):
        Path(staged).write_bytes(b"partial snapshot")
        items, total = service.list_backup_items(dataset=dataset, user_id=user_id, limit=10, offset=0)
        observed.append(([item.filename for item in items], total, service._prune_backups(str(directory), 1)))
        raise OSError("write interrupted")

    if kind == "pg_dump":
        backend = SimpleNamespace(backend_type=BackendType.POSTGRESQL, config=DatabaseConfig(BackendType.POSTGRESQL))
        monkeypatch.setattr(backups.shutil, "which", lambda tool: "/fixture/" + tool)

        def fail_dump(command, **kwargs):
            interrupt(command[command.index("-f") + 1])

        monkeypatch.setattr(backups.subprocess, "run", fail_dump)
        assert backups.create_postgres_backup(backend, str(directory), label=dataset) == "pg_dump error"
    elif kind == "incremental":
        real_connect = sqlite3.connect

        class InterruptedVacuum(sqlite3.Connection):
            def execute(self, sql, parameters=()):
                if sql == "VACUUM INTO ?":
                    interrupt(parameters[0])
                return super().execute(sql, parameters)

        monkeypatch.setattr(
            backups.sqlite3, "connect", lambda *a, **kw: real_connect(*a, factory=InterruptedVacuum, **kw)
        )
        assert backups.create_incremental_backup(str(workspace), str(directory), dataset).startswith("Failed")
    else:
        monkeypatch.setattr(backups, "_copy_sqlite_database_via_backup", lambda **kw: interrupt(kw["target_db_path"]))
        if kind == "pre_restore":
            result = backups.restore_single_db_backup(str(workspace), str(directory), dataset, previous.name)
        else:
            result = backups.create_backup(str(workspace), str(directory), dataset)
        assert result.startswith("Failed")
    assert observed == [([previous.name], 1, 0)]
    assert list(directory.iterdir()) == [previous]


def test_same_second_postgres_snapshots_keep_distinct_contents_and_legacy_lookup(workspace, monkeypatch):
    directory = Path(service._backup_dir_for_dataset("authnz", None))
    backend = SimpleNamespace(
        backend_type=BackendType.POSTGRESQL, config=DatabaseConfig(BackendType.POSTGRESQL, pg_database="authnz")
    )
    monkeypatch.setattr(backups.shutil, "which", lambda tool: "/fixture/" + tool)
    versions = iter([b"first", b"second"])
    restored = []

    def tool(command, **kwargs):
        if command[0].endswith("pg_dump"):
            Path(command[command.index("-f") + 1]).write_bytes(next(versions))
        elif "--list" in command:
            return SimpleNamespace(returncode=0, stdout="1; 1259 1 TABLE public marker owner\n")
        elif command[0].endswith("psql"):
            return SimpleNamespace(returncode=0, stdout="f\n")
        else:
            restored.append(Path(command[-1]).read_bytes())
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(backups, "_run_postgres_tool", tool)
    first = backups.create_postgres_backup(backend, str(directory), label="authnz")
    second = backups.create_postgres_backup(backend, str(directory), label="authnz")
    assert first != second
    legacy = directory / "authnz_pgdump_20200101_010101.dump"
    legacy.write_bytes(b"legacy")
    for name in [first, second, legacy.name]:
        assert backups.restore_postgres_backup(backend, name) == "ok"
    assert restored == [b"first", b"second", b"legacy"]
