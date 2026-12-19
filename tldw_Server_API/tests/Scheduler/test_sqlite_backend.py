import importlib
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management import sqlite_policy
from tldw_Server_API.app.core.Scheduler.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.Scheduler.base import Task
from tldw_Server_API.app.core.Scheduler.config import SchedulerConfig


@pytest.mark.asyncio
async def test_sqlite_backend_enables_foreign_keys_on_all_connections(tmp_path: Path):
    db_path = tmp_path / "scheduler.db"
    config = SchedulerConfig(
        database_url=f"sqlite:///{db_path}",
        base_path=tmp_path / "scheduler-data",
    )
    config.sqlite_pool_size = 2

    backend = SQLiteBackend(config)
    await backend.connect()

    try:
        for conn in [backend._connection, backend._write_conn, *backend._read_pool]:
            cursor = await conn.execute("PRAGMA foreign_keys")
            row = await cursor.fetchone()
            assert row[0] == 1
    finally:
        await backend.disconnect()


@pytest.mark.asyncio
async def test_sqlite_backend_transaction_uses_begin_immediate():
    class _RecordingAsyncConnection:
        def __init__(self) -> None:
            self.statements: list[str] = []
            self.committed = False
            self.rolled_back = False

        async def execute(self, sql: str, *args):
            self.statements.append(sql)
            return None

        async def commit(self) -> None:
            self.committed = True

        async def rollback(self) -> None:
            self.rolled_back = True

    backend = SQLiteBackend.__new__(SQLiteBackend)
    backend._lock = __import__("asyncio").Lock()
    backend._connection = _RecordingAsyncConnection()

    async with backend.transaction():
        pass

    assert backend._connection.statements == ["BEGIN IMMEDIATE"]
    assert backend._connection.committed is True


@pytest.mark.asyncio
async def test_sqlite_backend_uses_shared_async_sqlite_policy_helper(tmp_path: Path):
    scheduler_module = importlib.import_module(
        "tldw_Server_API.app.core.Scheduler.backends.sqlite_backend"
    )
    calls: list[dict[str, object]] = []

    async def fake_configure(conn, **kwargs):
        calls.append(kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sqlite_policy, "configure_sqlite_connection_async", fake_configure)
        scheduler_module = importlib.reload(scheduler_module)

        config = SchedulerConfig(
            database_url=f"sqlite:///{tmp_path / 'scheduler.db'}",
            base_path=tmp_path / "scheduler-data",
        )
        config.sqlite_pool_size = 2

        backend = scheduler_module.SQLiteBackend(config)
        await backend.connect()
        await backend.disconnect()

    importlib.reload(scheduler_module)

    assert calls
    assert all(
        call == {
            "busy_timeout_ms": 5000,
            "cache_size": 10000,
            "temp_store": "MEMORY",
        }
        for call in calls
    )


@pytest.mark.asyncio
async def test_watchlist_delivery_waits_for_audio_in_another_queue(tmp_path: Path) -> None:
    """Only a completed audio dependency may release the delivery worker."""
    backend = SQLiteBackend(SchedulerConfig(database_url=f"sqlite:///{tmp_path / 'tasks.db'}", base_path=tmp_path))
    await backend.connect()
    try:
        audio_id = await backend.enqueue(Task(handler="workflow_run", queue_name="workflows"))
        delivery_id = await backend.enqueue(
            Task(handler="watchlists_deliver_briefing", queue_name="watchlists", depends_on=[audio_id])
        )
        assert await backend.dequeue_atomic("watchlists", "sender") is None  # nosec B101
        audio = await backend.dequeue_atomic("workflows", "speaker")
        assert audio is not None and audio.id == audio_id  # nosec B101
        assert await backend.dequeue_atomic("watchlists", "sender") is None  # nosec B101
        assert await backend.ack(audio_id, lease_id=audio.lease_id)  # nosec B101
        delivery = await backend.dequeue_atomic("watchlists", "sender")
        assert delivery is not None and delivery.id == delivery_id  # nosec B101
    finally:
        await backend.disconnect()
