"""Exercise Scheduler migration status without bootstrapping either database."""

import sqlite3
import sys
from contextlib import closing

import pytest

from tldw_Server_API.app.core.Scheduler.config import SchedulerConfig
from tldw_Server_API.app.core.Scheduler.migrations import migrate


@pytest.fixture
def messages():
    """Capture the CLI's existing Loguru output."""
    output = []
    sink = migrate.logger.add(output.append, format="{message}")
    try:
        yield output
    finally:
        migrate.logger.remove(sink)


def test_status_does_not_create_sqlite_database_or_scheduler_directories(tmp_path, monkeypatch, messages):
    missing = tmp_path / "absent" / "scheduler.db"
    base = tmp_path / "unused"
    monkeypatch.setenv("SCHEDULER_BASE_PATH", str(base))
    monkeypatch.setenv("SCHEDULER_DATABASE_URL", f"sqlite:///{missing}")
    monkeypatch.setattr(sys, "argv", ["migrate", "status"])
    migrate.main()
    assert not missing.parent.exists()
    assert not base.exists()
    assert "Schema does not exist\n" in messages


def test_sqlite_status_reports_real_count_and_leaves_existing_database_unchanged(tmp_path, monkeypatch, messages):
    path = tmp_path / "postgres #1?.db"
    monkeypatch.setattr(sys, "argv", ["migrate", "status", "--database-url", f"sqlite:///{path}"])
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE other (id INTEGER)")
        before = path.read_bytes()
        migrate.main()
        assert path.read_bytes() == before
        assert "Schema does not exist\n" in messages
        db.execute("CREATE TABLE tasks (id INTEGER)")
        migrate.main()
        assert "Schema exists with 0 tasks\n" in messages
        db.execute("PRAGMA journal_mode=WAL")
        db.executemany("INSERT INTO tasks VALUES (?)", [(1,), (2,), (3,)])
        db.commit()
        migrate.main()
        assert "Schema exists with 3 tasks\n" in messages
        assert db.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall() == [
            ("other",),
            ("tasks",),
        ]


def test_sqlite_status_failure_is_nonzero_and_does_not_leak_url(tmp_path, monkeypatch, messages):
    path = tmp_path / "private-location.db"
    path.write_bytes(b"not a database")
    monkeypatch.setattr(sys, "argv", ["migrate", "status", "--database-url", f"sqlite:///{path}"])
    with pytest.raises(SystemExit) as error:
        migrate.main()
    assert error.value.code == 1
    assert "Failed to check status" in "".join(messages)
    assert str(path) not in "".join(messages)
    assert path.read_bytes() == b"not a database"


@pytest.mark.asyncio
@pytest.mark.postgres
async def test_postgres_status_observes_only_visible_tasks_and_counts_rows(tmp_path, pg_temp_db, messages):
    asyncpg = pytest.importorskip("asyncpg")
    config = SchedulerConfig(database_url=pg_temp_db["dsn"], base_path=tmp_path)
    db = await asyncpg.connect(config.database_url)
    try:
        await db.execute("CREATE SCHEMA other")
        await db.execute("CREATE TABLE other.tasks (id integer)")
        await migrate.check_status(config)
        assert await db.fetchval("SELECT to_regclass('tasks')") is None
        assert "Schema does not exist\n" in messages
        await db.execute("CREATE TABLE tasks (id integer)")
        await migrate.check_status(config)
        assert "Schema exists with 0 tasks\n" in messages
        await db.execute("INSERT INTO tasks VALUES (1), (2), (3), (4)")
        await migrate.check_status(config)
        assert "Schema exists with 4 tasks\n" in messages
        assert await db.fetchval("SELECT to_regclass('schema_version')") is None
    finally:
        await db.close()


@pytest.mark.asyncio
@pytest.mark.postgres
async def test_missing_postgres_database_is_absent(tmp_path, pg_temp_db, messages):
    config = SchedulerConfig(database_url=pg_temp_db["dsn"] + "_absent", base_path=tmp_path)
    await migrate.check_status(config)
    assert "Schema does not exist\n" in messages


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
async def test_up_still_initializes_schema(backend, request, tmp_path, messages):
    url = f"sqlite:///{tmp_path / 'scheduler.db'}"
    if backend == "postgres":
        url = request.getfixturevalue("pg_temp_db")["dsn"]
    config = SchedulerConfig(database_url=url, base_path=tmp_path)
    await migrate.migrate_up(config)
    await migrate.check_status(config)
    assert "Schema initialized successfully\n" in messages
    assert "Schema exists with 1 tasks\n" in messages


def test_closed_wal_database_does_not_gain_sidecars(tmp_path, monkeypatch, messages):
    path = tmp_path / "closed.db"
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE other (id INTEGER)")
    monkeypatch.setattr(sys, "argv", ["migrate", "status", "--database-url", f"sqlite:///{path}"])
    before = set(tmp_path.iterdir())
    migrate.main()
    assert set(tmp_path.iterdir()) == before
    assert "Schema does not exist\n" in messages


@pytest.mark.postgres
def test_postgres_permission_failure_is_not_reported_as_absence(monkeypatch, messages):
    asyncpg = pytest.importorskip("asyncpg")

    async def denied(*args, **kwargs):
        raise asyncpg.InvalidPasswordError("private-marker")

    monkeypatch.setattr(asyncpg, "connect", denied)
    monkeypatch.setattr(sys, "argv", ["migrate", "status", "--database-url", "postgresql://private-marker"])
    with pytest.raises(SystemExit) as error:
        migrate.main()
    assert error.value.code == 1
    assert "Failed to check status" in "".join(messages)
    assert "private-marker" not in "".join(messages)


def test_status_does_not_rebuild_missing_wal_index(tmp_path, monkeypatch, messages):
    """An uncheckpointed WAL without its shared index requires recovery, not an empty count."""
    live = tmp_path / "live.db"
    snapshot = tmp_path / "snapshot.db"
    with closing(sqlite3.connect(live)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE tasks (id INTEGER)")
        db.execute("INSERT INTO tasks VALUES (1)")
        db.commit()
        snapshot.write_bytes(live.read_bytes())
        snapshot.with_suffix(".db-wal").write_bytes(live.with_suffix(".db-wal").read_bytes())
    monkeypatch.setattr(sys, "argv", ["migrate", "status", "--database-url", f"sqlite:///{snapshot}"])
    before = {p.name: p.read_bytes() for p in tmp_path.glob("snapshot.db*")}
    with pytest.raises(SystemExit) as error:
        migrate.main()
    assert error.value.code == 1
    assert "Failed to check status" in "".join(messages)
    assert before == {p.name: p.read_bytes() for p in tmp_path.glob("snapshot.db*")}
