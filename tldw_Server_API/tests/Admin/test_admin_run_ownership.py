"""Check scoped history and delivery ownership on sqlite."""

import pytest

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.tests.helpers.admin_run_contract import check_attempts, check_history, check_replay, check_upgrade


@pytest.fixture
async def sqlite_pool(tmp_path, monkeypatch, fresh_services):
    """Isolate the SQLite runs from any configured auth database."""
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'auth.db'}")
    reset_settings()
    return await get_db_pool()


pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


async def test_exact_domain_history_sqlite(sqlite_pool) -> None:
    await check_history(sqlite_pool)


@pytest.mark.parametrize("kind", ["rotation", "validation"])
async def test_completed_run_replay_sqlite(sqlite_pool, kind, monkeypatch) -> None:
    await check_replay(sqlite_pool, kind, monkeypatch)


@pytest.mark.parametrize("kind", ["rotation", "validation"])
async def test_run_attempt_ownership_sqlite(sqlite_pool, kind, tmp_path, monkeypatch) -> None:
    await check_attempts(sqlite_pool, kind, tmp_path, monkeypatch)


async def test_ensure_upgrades_existing_runs_sqlite(sqlite_pool) -> None:
    await check_upgrade(sqlite_pool)


@pytest.mark.parametrize("during", ["entry", "exit"])
async def test_repeated_cancellation_waits_for_lease_cleanup(during: str) -> None:
    """A cancelled claim must release even a lease acquired after a second cancel."""
    import asyncio
    import threading
    from collections.abc import Iterator
    from contextlib import contextmanager
    from unittest.mock import AsyncMock, Mock

    from tldw_Server_API.app.services.admin_run_attempt import claim_run

    loop = asyncio.get_running_loop()
    blocked = asyncio.Event()
    release = threading.Event()
    exited = threading.Event()

    def pause() -> None:
        loop.call_soon_threadsafe(blocked.set)
        if not release.wait(timeout=10):
            raise TimeoutError("Lease gate did not open")

    @contextmanager
    def acquire() -> Iterator[bool]:
        if during == "entry":
            pause()
        try:
            yield True
        finally:
            if during == "exit":
                pause()
            exited.set()

    manager = Mock()
    manager.lock_live_lease.return_value = acquire()
    repo = AsyncMock()
    claim = asyncio.create_task(claim_run(repo, "run", {"id": 7, "lease_id": "lease"}, manager))
    try:
        await asyncio.wait_for(blocked.wait(), timeout=5)
        claim.cancel()
        await asyncio.sleep(0)
        claim.cancel()
        # Keep lease I/O blocked until the event loop has processed both cancels.
        finished, _ = await asyncio.wait({claim}, timeout=0.25)
    finally:
        release.set()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(claim, timeout=5)
    assert not finished, "Claim returned while a thread was still handling its lease"
    assert exited.is_set()
    if during == "entry":
        repo.mark_running.assert_not_awaited()
    else:
        repo.mark_running.assert_awaited_once()
