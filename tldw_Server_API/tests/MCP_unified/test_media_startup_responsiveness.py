"""MCP initialization must not pin the event loop during media database work."""

from __future__ import annotations

import asyncio
import threading
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations import media_module as media

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.fixture
def module(tmp_path):
    """Keep the real module lifecycle but point it at a private database path."""
    return media.MediaModule(ModuleConfig(name="media", settings={"db_path": str(tmp_path / "content" / "media.db")}))


@pytest.mark.parametrize("cancel", [False, True])
async def test_creation_drains_before_cancellation_and_keeps_pool_on_loop(module, monkeypatch, cancel):
    loop = asyncio.get_running_loop()
    owner = threading.get_ident()
    entered = asyncio.Event()
    release = threading.Event()
    calls = []
    db = SimpleNamespace(close_connection=Mock(), release_context_connection=Mock())

    async def initialize_pool(*, pool_size):
        calls.append(("pool", threading.get_ident(), pool_size))

    db.initialize_pool = initialize_pool
    db.close_pool = AsyncMock()

    def create(*, client_id, db_path):
        calls.append(("create", threading.get_ident(), client_id, db_path))
        loop.call_soon_threadsafe(entered.set)
        if threading.get_ident() != owner and not release.wait(5):
            raise AssertionError("Startup loop did not resume during construction")
        return db

    monkeypatch.setattr(media, "create_media_database", create)
    task = asyncio.create_task(module.on_initialize())
    try:
        await asyncio.wait_for(entered.wait(), 5)
        assert calls[0][1] != owner  # nosec B101 -- Synchronous bootstrap must run in a worker.
        assert calls[0][2:] == ("mcp_media_media", module.config.settings["db_path"])  # nosec B101 -- Preserve routing.
        if cancel:
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()  # nosec B101 -- Do not abandon a pending database.
        release.set()
        if cancel:
            with pytest.raises(asyncio.CancelledError):
                await task
            db.close_connection.assert_called_once()
            assert getattr(module, "db", None) is not db  # nosec B101 -- Abandoned handles must not be published.
        else:
            await task
            assert calls[1:] == [("pool", owner, 10)]  # nosec B101 -- Loop owns asynchronous pool operations.
            assert module.db is module._module_db_owner is db  # nosec B101 -- Preserve ownership.
            await module.on_shutdown()
            db.close_pool.assert_awaited_once()
        db.release_context_connection.assert_called_once()
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


async def test_health_probe_uses_one_worker_and_releases_its_connection(module, monkeypatch):
    owner = threading.get_ident()
    events = []

    def mark(event):
        events.append((event, threading.get_ident()))

    @contextmanager
    def transaction():
        mark("begin")
        yield
        mark("commit")

    def execute(sql, *_args):
        mark(sql.split()[0])
        return SimpleNamespace(fetchone=lambda: (1,))

    module.db = SimpleNamespace(
        execute_query=execute,
        transaction=transaction,
        release_context_connection=lambda: mark("release"),
    )
    monkeypatch.setattr(media, "get_free_disk_space_gb", lambda path: mark("disk") or 2)
    checks = await module.check_health()

    assert all(checks.values())  # nosec B101 -- Preserve the successful probe.
    assert [name for name, _ in events] == [  # nosec B101 -- One transaction, including its cleanup.
        "SELECT",
        "begin",
        "CREATE",
        "INSERT",
        "DELETE",
        "commit",
        "disk",
        "release",
    ]
    threads = {thread for _, thread in events}
    assert len(threads) == 1 and owner not in threads  # nosec B101 -- Database and disk operations share one worker.


async def test_health_cancellation_drains_the_open_transaction(module, monkeypatch):
    """Caller cancellation must not race a probe transaction or strand a checkout."""
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    events = []

    @contextmanager
    def transaction():
        events.append("begin")
        try:
            yield
        finally:
            events.append("exit")

    def execute(sql, *_args):
        if sql.startswith("INSERT"):
            loop.call_soon_threadsafe(entered.set)
            if not release.wait(5):
                raise AssertionError("Probe was not released")
        if sql.startswith("DELETE"):
            events.append("delete")
        return SimpleNamespace(fetchone=lambda: (1,))

    module.db = SimpleNamespace(
        execute_query=execute,
        transaction=transaction,
        release_context_connection=lambda: events.append("release"),
    )
    monkeypatch.setattr(media, "get_free_disk_space_gb", lambda _path: 2)
    task = asyncio.create_task(module.check_health())
    try:
        await asyncio.wait_for(entered.wait(), 5)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()  # nosec B101 -- The caller still owns an outstanding write.
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert events == ["begin", "delete", "exit", "release"]  # nosec B101 -- Clean up before propagating cancellation.
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
