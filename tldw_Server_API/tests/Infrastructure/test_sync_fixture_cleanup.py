"""Test event loop ownership at the boundary between sync fixtures and async cleanup."""

import asyncio
import inspect
import warnings

import pytest

from tldw_Server_API.tests.conftest import _run_coro_sync_best_effort


@pytest.mark.unit
def test_sync_fixture_cleanup_owns_its_loop() -> None:
    """Cleanup outside a running loop must release the resources it starts."""

    async def current_loop() -> asyncio.AbstractEventLoop:
        return asyncio.get_running_loop()

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        loop = _run_coro_sync_best_effort(current_loop())
    assert loop is not None and loop.is_closed()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_sync_fixture_cleanup_closes_skipped_coroutine() -> None:
    """A synchronous hook cannot nest a running event loop or abandon its coroutine."""
    cleanup = asyncio.sleep(0)
    try:
        assert _run_coro_sync_best_effort(cleanup) is None
        assert inspect.getcoroutinestate(cleanup) == inspect.CORO_CLOSED
    finally:
        cleanup.close()
