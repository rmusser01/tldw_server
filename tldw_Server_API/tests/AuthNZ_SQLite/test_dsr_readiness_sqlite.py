"""Data subject request schema ownership and readiness on SQLite."""

import asyncio
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

import pytest

from tldw_Server_API.app.core.AuthNZ import migrations
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.repos.data_subject_requests_repo import AuthnzDataSubjectRequestsRepo
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.exceptions import SchemaReadinessError
from tldw_Server_API.tests.helpers.dsr_readiness import assert_warm_service_access

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


def make_pool(path: Path | str) -> DatabasePool:
    """Use a distinct pool for each test target."""
    return DatabasePool(Settings(AUTH_MODE="single_user", DATABASE_URL=f"sqlite:///{path}"))


@pytest.fixture
async def dsr_pool(tmp_path):
    pool = make_pool(tmp_path / "test.db")
    await pool.initialize()
    try:
        yield pool
    finally:
        await pool.close()


async def test_warm_dsr_service_requests(dsr_pool, monkeypatch):
    await assert_warm_service_access(dsr_pool, monkeypatch)


async def test_concurrent_cold_calls_yield_while_discovering_migrations(dsr_pool, monkeypatch):
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    paths = []
    original = migrations.ensure_authnz_tables

    def blocked(path: Path) -> None:
        paths.append(path)
        loop.call_soon_threadsafe(started.set)
        if not release.wait(timeout=3):
            raise TimeoutError("migration blocked the event loop")
        original(path)

    monkeypatch.setattr(migrations, "ensure_authnz_tables", blocked)
    pending = asyncio.gather(*(AuthnzDataSubjectRequestsRepo(dsr_pool).ensure_schema() for _ in range(6)))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        cancelled = asyncio.create_task(AuthnzDataSubjectRequestsRepo(dsr_pool).ensure_schema())
        await asyncio.sleep(0)
        assert not cancelled.done()
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        assert not pending.done()
    finally:
        release.set()
    await pending
    assert paths == [Path(dsr_pool.db_path)]
    assert await AuthnzDataSubjectRequestsRepo(dsr_pool).list_requests(limit=1, offset=0) == ([], 0)


async def test_sqlite_failure_retries_and_rechecks_replacement(dsr_pool, monkeypatch, tmp_path):
    original = migrations.ensure_authnz_tables
    seen = []

    def interrupt_once(path: Path) -> None:
        seen.append(path)
        if len(seen) == 1:
            raise RuntimeError("interrupted")
        original(path)

    monkeypatch.setattr(migrations, "ensure_authnz_tables", interrupt_once)
    repo = AuthnzDataSubjectRequestsRepo(dsr_pool)
    with pytest.raises(RuntimeError, match="interrupted"):
        await repo.ensure_schema()
    await repo.ensure_schema()
    await AuthnzDataSubjectRequestsRepo(dsr_pool).ensure_schema()
    await dsr_pool.close()
    replacement = tmp_path / "replacement.db"
    dsr_pool.settings = make_pool(replacement).settings
    await dsr_pool.initialize()
    await repo.ensure_schema()
    assert await repo.list_requests(limit=5, offset=0) == ([], 0)
    assert seen == [tmp_path / "test.db", tmp_path / "test.db", replacement]


async def test_damaged_current_schema_is_not_marked_ready(dsr_pool):
    with closing(sqlite3.connect(dsr_pool.db_path)) as conn:
        conn.execute("ALTER TABLE data_subject_requests RENAME COLUMN client_request_id TO legacy_id")
    repo = AuthnzDataSubjectRequestsRepo(dsr_pool)
    with pytest.raises(SchemaReadinessError, match="data_subject_requests"):
        await repo.ensure_schema()
    with closing(sqlite3.connect(dsr_pool.db_path)) as conn:
        conn.execute("ALTER TABLE data_subject_requests RENAME COLUMN legacy_id TO client_request_id")
    await repo.ensure_schema()
    assert await repo.list_requests(limit=5, offset=0) == ([], 0)


async def test_legacy_sqlite_upgrade(tmp_path):
    path = tmp_path / "legacy.db"
    await asyncio.to_thread(migrations.apply_authnz_migrations, path, target_version=58)
    with closing(sqlite3.connect(path)) as conn:
        assert not conn.execute("SELECT 1 FROM sqlite_master WHERE name='data_subject_requests'").fetchone()
    pool = make_pool(path)
    try:
        await pool.initialize()
        repo = AuthnzDataSubjectRequestsRepo(pool)
        await repo.ensure_schema()
        assert await repo.list_requests(limit=5, offset=0) == ([], 0)
    finally:
        await pool.close()


async def test_memory_readiness_uses_the_live_pool_target(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pool = make_pool(":memory:")
    try:
        for _ in range(2):
            await pool.initialize()
            repo = AuthnzDataSubjectRequestsRepo(pool)
            await repo.ensure_schema()
            assert await repo.list_requests(limit=5, offset=0) == ([], 0)
            await pool.close()
    finally:
        await pool.close()
    assert not list(tmp_path.glob("*.db"))


async def test_owner_bootstrap_runs_sqlite_discovery_off_loop(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.AuthNZ import initialize

    path = tmp_path / "owner.db"
    settings = make_pool(path).settings
    monkeypatch.setattr(initialize, "get_settings", lambda: settings)
    original = initialize.check_migration_status
    event_loop_thread = threading.get_ident()

    def discovery(target):
        if threading.get_ident() == event_loop_thread:
            raise AssertionError("owner bootstrap ran on the event loop")
        return original(target)

    monkeypatch.setattr(initialize, "check_migration_status", discovery)
    assert await initialize.setup_database()
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM data_subject_requests").fetchone() == (0,)
