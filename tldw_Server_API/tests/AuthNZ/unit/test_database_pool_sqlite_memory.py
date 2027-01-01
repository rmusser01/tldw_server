"""SQLite pool ownership and connection lifetime regressions."""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError
from tldw_Server_API.app.core.AuthNZ.settings import Settings


def make_pool(url: str) -> DatabasePool:
    return DatabasePool(Settings(AUTH_MODE="single_user", DATABASE_URL=url))


async def has_users(pool: DatabasePool) -> int:
    return await pool.fetchval("SELECT count(*) FROM sqlite_master WHERE name = 'users'")


@pytest.mark.asyncio
@pytest.mark.parametrize("url", ["sqlite:///:memory:", ":memory:", "file:private?mode=memory&cache=private"])
async def test_private_memory_lives_until_close_and_isolated_per_pool(url, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    first, second = make_pool(url), make_pool(url)
    try:
        await asyncio.gather(first.initialize(), second.initialize())
        assert await has_users(first) == 1
        async with first.transaction() as conn:
            await conn.execute("INSERT INTO organizations(name) VALUES (?)", ("private org",))
        assert await first.fetchval("SELECT name FROM organizations") == "private org"
        assert await first.fetchval("PRAGMA foreign_keys") == 1
        assert await second.fetchval("SELECT count(*) FROM organizations") == 0
        await first.close()
        await first.initialize()
        assert await has_users(first) == 1
        assert await first.fetchval("SELECT count(*) FROM organizations") == 0
    finally:
        await first.close()
        await second.close()
    assert not (tmp_path / "private").exists()
    assert not (tmp_path / "authnz_migration.lock").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    ["file:shared?mode=memory&cache=shared", "sqlite:///shared?mode=memory&cache=shared", "file::memory:?cache=shared"],
)
async def test_explicit_shared_memory_lives_until_last_owner_closes(url, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    first, second = make_pool(url), make_pool(url)
    try:
        await first.initialize()
        assert await has_users(first) == 1
        async with first.acquire_statement_autocommit() as conn:
            await conn.execute("CREATE TABLE visit (value INTEGER)")
            await conn.execute("INSERT INTO visit VALUES (42)")
        await second.initialize()
        await first.close()
        assert await second.fetchval("SELECT value FROM visit") == 42
        await second.close()
        await first.initialize()
        assert await first.fetchval("SELECT count(*) FROM sqlite_master WHERE name='visit'") == 0
    finally:
        await first.close()
        await second.close()
    assert not (tmp_path / "shared").exists()
    assert not (tmp_path / "authnz_migration.lock").exists()


@pytest.mark.asyncio
async def test_failed_setup_releases_named_memory_database(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    uri = "file:retry-init?mode=memory&cache=shared"
    pool = make_pool(uri)

    async def fail_after_write():
        with closing(sqlite3.connect(uri, uri=True)) as observer:
            observer.execute("CREATE TABLE partial (value INTEGER)")
        raise asyncio.CancelledError()

    with monkeypatch.context() as patch:
        patch.setattr(pool, "_create_sqlite_schema", fail_after_write)
        with pytest.raises(asyncio.CancelledError):
            await pool.initialize()
    try:
        await pool.initialize()
        assert await has_users(pool) == 1
        assert await pool.fetchval("SELECT count(*) FROM sqlite_master WHERE name='partial'") == 0
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_memory_setup_can_retry_after_packaged_schema_read_failure(monkeypatch):
    pool = make_pool("sqlite:///:memory:")
    read_text = Path.read_text

    def fail_schema_read(path, *args, **kwargs):
        if path.name == "sqlite_users.sql":
            raise OSError("schema unavailable")
        return read_text(path, *args, **kwargs)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(Path, "read_text", fail_schema_read)
            with pytest.raises(DatabaseError):
                await pool.initialize()
        await pool.initialize()
        assert await has_users(pool) == 1
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_file_database_persists_after_close(tmp_path: Path):
    pool = make_pool(f"sqlite:///{tmp_path / 'auth.db'}")
    try:
        await pool.initialize()
        await pool.execute("CREATE TABLE persistent (value INTEGER)")
        await pool.close()
        assert await pool.fetchval("SELECT count(*) FROM sqlite_master WHERE name='persistent'") == 1
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_migration_only_first_open_accounts_for_retained_media(tmp_path, monkeypatch):
    """A file-backed home without packaged SQL must accept originals on first use."""
    from tldw_Server_API.app.core.AuthNZ.profile_version import VersionedUserWriteGateway
    from tldw_Server_API.app.core.DB_Management.media_original_usage import original_usage, set_original_usage
    from tldw_Server_API.app.services.storage_quota_service import StorageQuotaService
    from tldw_Server_API.tests.UserProfile._storage_quota_helpers import new_quota_user

    exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda path: path.name != "sqlite_users.sql" and exists(path))
    pool = make_pool(f"sqlite:///{tmp_path / 'auth.db'}")
    try:
        await pool.initialize()
        user_id = await new_quota_user(pool)
        assert await original_usage(pool, user_id) == (0, 0)
        async with StorageQuotaService(pool)._accounting_transaction() as bound:
            await set_original_usage(
                bound.db_pool, user_id, gateway=VersionedUserWriteGateway("sqlite"), total_bytes=22, original_bytes=22,
            )
        await pool.close()
        await pool.initialize()
        assert await original_usage(pool, user_id) == (22, 22)
    finally:
        await pool.close()
