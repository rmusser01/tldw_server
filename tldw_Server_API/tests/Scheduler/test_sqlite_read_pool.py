"""Connection ownership tests for SQLite scheduler reads."""

import asyncio
import sqlite3
import threading
from pathlib import Path

import pytest

from tldw_Server_API.app.core.Scheduler.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.Scheduler.base import ConnectionError as SchedulerConnectionError
from tldw_Server_API.app.core.Scheduler.config import SchedulerConfig

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


def make_backend(root: Path, readers: int = 2) -> SQLiteBackend:
    """Use a shared database file with independent aiosqlite workers."""
    config = SchedulerConfig(database_url=f"sqlite:///{root / 'scheduler.db'}", base_path=root / "scheduler-data")
    config.sqlite_pool_size = readers
    return SQLiteBackend(config)


async def test_sql_reads_overlap_without_borrowing_the_writer(tmp_path):
    backend = make_backend(tmp_path)
    await backend.connect()
    loop = asyncio.get_running_loop()
    entered = [asyncio.Event(), asyncio.Event()]
    release = threading.Event()

    def barrier(index):
        loop.call_soon_threadsafe(entered[index].set)
        return int(release.wait(timeout=5))

    pending = []
    try:
        for reader in backend._read_pool:
            await reader.create_function("barrier", 1, barrier)
        async with backend.transaction():
            await backend._connection.execute("CREATE TABLE uncommitted (value INTEGER)")
            pending.append(asyncio.create_task(backend.fetchval("SELECT barrier(0)")))
            await asyncio.wait_for(entered[0].wait(), 1)
            pending.append(asyncio.create_task(backend.fetchrow("SELECT barrier(1) AS ok")))
            await asyncio.wait_for(entered[1].wait(), 1)
            third = asyncio.create_task(backend.fetch("SELECT name FROM sqlite_master WHERE name = 'uncommitted'"))
            pending.append(third)
            await asyncio.sleep(0)
            assert not third.done()
            release.set()
            assert await asyncio.wait_for(asyncio.gather(*pending), 2) == [1, {"ok": 1}, []]
    finally:
        release.set()
        await asyncio.gather(*pending, return_exceptions=True)
        await backend.disconnect()


@pytest.mark.parametrize("readers", [0, 1])
async def test_failed_and_cancelled_reads_restore_capacity(tmp_path, readers):
    backend = make_backend(tmp_path, readers)
    await backend.connect()
    entered = asyncio.Event()

    async def hold():
        async with backend._get_read_connection():
            entered.set()
            await asyncio.Event().wait()

    try:
        with pytest.raises(sqlite3.OperationalError):
            await backend.fetchval("SELECT * FROM non_existent")
        async with asyncio.timeout(2):
            active = asyncio.create_task(hold())
            await entered.wait()
            waiting = asyncio.create_task(backend.fetchval("SELECT 1"))
            await asyncio.sleep(0)
            assert not waiting.done()
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
            active.cancel()
            with pytest.raises(asyncio.CancelledError):
                await active
            assert await backend.fetchval("SELECT 2") == 2
            assert len(backend._read_pool) == readers
    finally:
        await backend.disconnect()


async def test_disconnect_drains_borrowed_readers_rejects_waiters_and_reopens(tmp_path):
    backend = make_backend(tmp_path, 1)
    await backend.connect()
    connections = [backend._connection, backend._write_conn, *backend._read_pool]
    pending = []
    try:
        async with backend._get_read_connection() as reader:
            waiting = asyncio.create_task(backend.fetchval("SELECT 2"))
            pending.append(waiting)
            await asyncio.sleep(0)
            closing = asyncio.create_task(backend.disconnect())
            pending.append(closing)
            with pytest.raises(SchedulerConnectionError):
                await asyncio.wait_for(waiting, 1)
            assert not closing.done()
            assert await reader.execute_fetchall("SELECT 1") == [(1,)]
            with pytest.raises(SchedulerConnectionError):
                await backend.fetchval("SELECT 3")
        await asyncio.wait_for(closing, 2)
        for conn in connections:
            with pytest.raises(ValueError):
                await conn.execute("SELECT 1")
        assert not backend._read_pool
        await backend.connect()
        assert await backend.fetchval("PRAGMA journal_mode") == "wal"
        assert await backend.fetchval("PRAGMA foreign_keys") == 1
    finally:
        await asyncio.gather(*pending, return_exceptions=True)
        await backend.disconnect()


async def test_partial_initialization_closes_all_connections_and_can_retry(tmp_path, monkeypatch):
    backend = make_backend(tmp_path)
    connections = []

    async def fail_schema():
        connections.extend([backend._connection, backend._write_conn, *backend._read_pool])
        raise sqlite3.OperationalError("schema unavailable")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(backend, "create_schema", fail_schema)
            with pytest.raises(SchedulerConnectionError):
                await backend.connect()
        assert not backend.get_status()["connected"]
        for conn in connections:
            with pytest.raises(ValueError):
                await conn.execute("SELECT 1")
        await backend.connect()
        assert await backend.fetchval("SELECT 1") == 1
    finally:
        await backend.disconnect()


async def test_cancelled_disconnect_finishes_cleanup_before_reconnect(tmp_path):
    backend = make_backend(tmp_path, 1)
    await backend.connect()
    try:
        async with backend._get_read_connection() as reader:
            waiting = asyncio.create_task(backend.fetchval("SELECT 1"))
            await asyncio.sleep(0)
            closing = asyncio.create_task(backend.disconnect())
            with pytest.raises(SchedulerConnectionError):
                await asyncio.wait_for(waiting, 1)
            closing.cancel()
            await asyncio.sleep(0)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(closing, 2)
        assert not backend.get_status()["connected"]
        with pytest.raises(ValueError):
            await reader.execute("SELECT 1")
        await backend.connect()
        assert len(backend._read_pool) == 1
    finally:
        await backend.disconnect()


async def test_repeatedly_cancelled_disconnect_still_drains_and_closes_before_reconnect(tmp_path):
    backend = make_backend(tmp_path, 2)
    await backend.connect()
    try:
        async with backend._get_read_connection() as reader:
            closing = asyncio.create_task(backend.disconnect())
            await asyncio.sleep(0)
            closing.cancel()
            await asyncio.sleep(0)
            closing.cancel()
            await asyncio.sleep(0)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(closing, 2)
        assert not backend.get_status()["connected"]
        with pytest.raises(ValueError):
            await reader.execute("SELECT 1")
        await backend.connect()
        assert len(backend._read_pool) == 2
    finally:
        await backend.disconnect()


async def test_cancelled_woken_reader_forwards_wakeup_to_next_queued_reader(tmp_path):
    backend = make_backend(tmp_path, 1)
    await backend.connect()
    try:
        async with backend._get_read_connection():
            first = asyncio.create_task(backend.fetchval("SELECT 1"))
            second = asyncio.create_task(backend.fetchval("SELECT 2"))
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert not first.done() and not second.done()
        # Holder just released and notified `first`; cancel `first` before it resumes.
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert await asyncio.wait_for(second, 2) == 2
    finally:
        await backend.disconnect()
