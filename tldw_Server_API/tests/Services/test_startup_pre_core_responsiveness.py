"""Blocking startup I/O must finish before readiness or rollback, without stalling the loop."""

from __future__ import annotations

import asyncio
import threading
from functools import lru_cache
from unittest.mock import AsyncMock, Mock

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.fixture
def startup(monkeypatch):
    """Run the real pre-core sequence with unrelated startup side effects isolated."""
    from tldw_Server_API.app.services import startup_pre_core as pre

    for helper in (
        "_validate_startup_test_runtime",
        "_apply_startup_transition_gate",
        "_resolve_deferred_heavy_startup",
        "_prepare_startup_bg_tasks",
        "_start_prompts_close_worker",
        "_validate_startup_mcp_configuration",
        "_validate_startup_acp_configuration",
        "_validate_startup_content_backend",
        "_validate_startup_claims_prompt_validation",
        "_initialize_startup_telemetry",
        "_initialize_startup_sentry",
    ):
        monkeypatch.setattr(pre, helper, Mock())
    monkeypatch.setattr(pre, "_run_startup_preflight_checks", AsyncMock())

    async def run():
        return await pre.prepare_startup_pre_core(
            app=Mock(),
            logger=Mock(),
            readiness_state=Mock(),
            shared_is_truthy=bool,
            route_enabled=lambda route: route == "evaluations",
            get_mcp_config=Mock(),
            validate_mcp_config=Mock(),
            startup_guard_exceptions=(RuntimeError,),
            import_exceptions=(ImportError,),
            test_mode=False,
        )

    return run


@pytest.mark.parametrize("blocked", ["content", "pool", "webhook"])
async def test_database_setup_yields_until_ready(startup, monkeypatch, blocked):
    """A heartbeat can run during each blocking call without advancing startup."""
    from tldw_Server_API.app.services import startup_evaluations_warmup as warm
    from tldw_Server_API.app.services import startup_pre_core as pre

    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    entered = asyncio.Event()
    resume = threading.Event()
    calls = []
    finished = threading.Event()

    def initialize(name):
        calls.append(name)
        if name == blocked:
            loop.call_soon_threadsafe(entered.set)
            if threading.get_ident() != loop_thread and not resume.wait(5):
                raise AssertionError("Event loop could not resume initialization")
            finished.set()

    monkeypatch.setattr(pre, "_validate_startup_content_backend", lambda **kw: initialize("content"))
    monkeypatch.setattr(warm, "_warm_evaluations_connection_manager", lambda: initialize("pool"))
    monkeypatch.setattr(warm, "_warm_evaluations_webhook_manager", lambda: initialize("webhook"))
    task = asyncio.create_task(startup())
    try:
        await asyncio.wait_for(entered.wait(), 5)
        assert not finished.is_set()  # nosec B101 # The event loop ran while the call was blocked.
        assert calls[-1] == blocked  # nosec B101 # Later phases must wait.
        pre._initialize_startup_telemetry.assert_not_called()
    finally:
        resume.set()
        await task
    assert calls == ["content", "pool", "webhook"]  # nosec B101 # Preserve validation order.
    pre._initialize_startup_telemetry.assert_called_once()


async def test_failed_content_validation_aborts_before_warmup(startup, monkeypatch):
    """A failed validation must still prevent later resource acquisition."""
    from tldw_Server_API.app.services import startup_pre_core as pre

    pre._validate_startup_content_backend.side_effect = RuntimeError("schema rejected")
    warmup = Mock()
    monkeypatch.setattr(pre, "_warm_lazy_evaluations_managers", warmup)

    with pytest.raises(RuntimeError, match="schema rejected"):
        await startup()
    warmup.assert_not_called()
    pre._initialize_startup_telemetry.assert_not_called()


async def test_cancellation_drains_webhook_before_rollback(startup, monkeypatch):
    """A late webhook construction must register cleanup before the pool closes."""
    from tldw_Server_API.app.core.Evaluations import connection_pool, webhook_manager
    from tldw_Server_API.app.services.startup_rollback import rollback_failed_startup

    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    entered = asyncio.Event()
    resume = threading.Event()
    events = []

    @lru_cache(maxsize=1)
    def open_webhook():
        loop.call_soon_threadsafe(entered.set)
        if threading.get_ident() != loop_thread and not resume.wait(5):
            raise AssertionError("Webhook initialization never resumed")
        events.append("opened")
        return object()

    monkeypatch.setattr(connection_pool, "get_connection_manager", lru_cache(maxsize=1)(object))
    monkeypatch.setattr(webhook_manager, "get_webhook_manager", open_webhook)
    monkeypatch.setattr(connection_pool, "shutdown_evaluations_pool_if_initialized", lambda: events.append("pool"))
    monkeypatch.setattr(webhook_manager, "shutdown_webhook_manager_if_initialized", lambda: events.append("webhook"))

    async def start():
        async with rollback_failed_startup(lambda: events.append("drain")):
            await startup()

    task = asyncio.create_task(start())
    try:
        await asyncio.wait_for(entered.wait(), 5)
        task.cancel()
        await asyncio.sleep(0)
        assert not events  # nosec B101 # Rollback cannot race the worker.
        resume.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert events == ["opened", "drain", "webhook", "pool"]  # nosec B101 # Reverse acquisition order.
    finally:
        resume.set()
        await asyncio.gather(task, return_exceptions=True)
