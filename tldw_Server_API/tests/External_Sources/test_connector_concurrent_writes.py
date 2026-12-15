"""Interleave source updates at the write boundary on two real connections."""

from __future__ import annotations

import asyncio

import aiosqlite
import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.External_Sources import connectors_service as svc

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]
pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


async def _overlap_writes(first, second, early, late) -> None:
    ready = asyncio.Event()
    resume = asyncio.Event()

    class DelayedWriter:
        """Pause before the state write so another connection can commit first."""

        _is_sqlite = isinstance(second, aiosqlite.Connection)

        def __getattr__(self, name):
            return getattr(second, name)

        async def write(self, sql, *args):
            if "INSERT INTO external_source_sync_state" in sql and "VALUES" in sql:
                ready.set()
                await resume.wait()
            method = second.execute if self._is_sqlite else second.fetchrow
            return await method(sql, *args)

        if _is_sqlite:
            execute = write
        else:
            fetchrow = write

    async def write_first():
        await asyncio.wait_for(ready.wait(), timeout=10)
        try:
            await svc.upsert_source_sync_state(first, source_id=72, **early)
            await svc.reserve_source_sync_job(first, source_id=72, job_id="job-7")
        finally:
            resume.set()

    await asyncio.gather(write_first(), svc.upsert_source_sync_state(DelayedWriter(), source_id=72, **late))


async def _check_disjoint_writes(first, second) -> None:
    await svc._ensure_tables(first)
    await first.execute("INSERT INTO external_accounts(id,user_id,provider) VALUES (71,42,'drive')")
    await first.execute(
        "INSERT INTO external_sources(id,account_id,provider,remote_id,type) VALUES (72,71,'drive','root','folder')"
    )
    checkpoint = {"cursor": "page-2", "cursor_kind": "delta"}
    webhook = {"webhook_subscription_id": "channel", "webhook_metadata": {"resourceId": "file"}}

    for early, late in ((checkpoint, webhook), (webhook, checkpoint)):
        await first.execute("DELETE FROM external_source_sync_state WHERE source_id=72")
        if early is webhook:
            defaults = await svc.upsert_source_sync_state(first, source_id=72)
            assert defaults["sync_mode"] == "manual" and defaults["retry_backoff_count"] == 0
        await _overlap_writes(first, second, early, late)
        state = await svc.get_source_sync_state(first, source_id=72)
        expected = {**checkpoint, **webhook, "active_job_id": "job-7", "sync_mode": "manual"}
        assert {key: state[key] for key in expected} == expected
        assert await svc.upsert_source_sync_state(first, source_id=72) == state
        cleared = await svc.upsert_source_sync_state(first, source_id=72, cursor=None, webhook_subscription_id=None)
        assert cleared["cursor"] is None and cleared["webhook_subscription_id"] is None
        assert cleared["webhook_metadata"] == webhook["webhook_metadata"]


async def test_sqlite_disjoint_sync_writes(tmp_path):
    path = tmp_path / "sources.db"
    async with aiosqlite.connect(path, isolation_level=None) as first, aiosqlite.connect(
        path, isolation_level=None
    ) as second:
        first.row_factory = second.row_factory = aiosqlite.Row
        await _check_disjoint_writes(first, second)


@pytest.mark.postgres
async def test_postgres_disjoint_sync_writes(isolated_test_environment):
    _, db_name = isolated_test_environment
    pool = DatabasePool()
    try:
        async with pool.acquire() as first, pool.acquire() as second:
            assert await first.fetchval("SELECT current_database()") == db_name
            await _check_disjoint_writes(first, second)
    finally:
        await pool.close()
