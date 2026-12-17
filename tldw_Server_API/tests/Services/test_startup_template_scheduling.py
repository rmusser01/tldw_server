"""Slow startup prerequisites must not block the loop or outlive their owner."""

from __future__ import annotations

import asyncio
import threading
from unittest.mock import AsyncMock, Mock

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.mark.parametrize("phase", ["inline", "deferred", "specs"])
@pytest.mark.parametrize("cancel", [False, True])
async def test_slow_startup_prerequisite(monkeypatch: pytest.MonkeyPatch, phase: str, cancel: bool) -> None:
    """Keep setup ordered and wait for outstanding synchronous work on cancellation."""
    from tldw_Server_API.app.core.Chunking import template_initialization
    from tldw_Server_API.app.services import startup_heavy_init, startup_worker_bootstrap

    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    entered = asyncio.Event()
    release = threading.Event()
    finished = threading.Event()
    start_workers = AsyncMock()

    def slow_step(*_args):
        loop.call_soon_threadsafe(entered.set)
        if threading.get_ident() != loop_thread and not release.wait(5):
            raise AssertionError("Loop did not resume startup")
        finished.set()
        return () if phase == "specs" else True

    if phase == "specs":
        monkeypatch.setattr(startup_worker_bootstrap, "_load_app_settings", dict)
        monkeypatch.setattr(startup_worker_bootstrap, "_collect_startup_worker_specs", slow_step)
        monkeypatch.setattr(startup_worker_bootstrap, "_start_lifecycle_workers", start_workers)
        monkeypatch.setattr(startup_worker_bootstrap, "_run_startup_non_worker_tail", AsyncMock())
        operation = startup_worker_bootstrap.initialize_startup_worker_bootstrap(
            app=Mock(),
            test_mode=True,
            route_enabled=Mock(),
            run_pg_rls_auto_ensure=Mock(),
            register_owned_job_poller=Mock(),
            replace_owned_job_poller_inventory=Mock(),
            logger=Mock(),
            startup_api_key_log_value=None,
            shared_is_truthy=bool,
            startup_guard_exceptions=(RuntimeError,),
            import_exceptions=(ImportError,),
        )
    else:
        monkeypatch.setattr(template_initialization, "ensure_templates_initialized", slow_step)
        operation = startup_heavy_init._init_chunking_templates(deferred=phase == "deferred")

    task = asyncio.create_task(operation)
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        assert not finished.is_set()  # nosec B101 # The loop progressed during setup.
        if cancel:
            task.cancel()
            await asyncio.sleep(0)
        assert not task.done()  # nosec B101 # Outstanding work must be drained.
        start_workers.assert_not_awaited()
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
    assert finished.is_set()  # nosec B101 # No detached setup worker.
    if cancel:
        assert task.cancelled()  # nosec B101 # Preserve the original cancellation.
        start_workers.assert_not_awaited()
    else:
        task.result()
        if phase == "specs":
            start_workers.assert_awaited_once()
