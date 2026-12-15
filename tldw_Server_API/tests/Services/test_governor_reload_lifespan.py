"""The application owns its reload loop even if request code changes the reader."""

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI

from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.Resource_Governance import authnz_policy_store, policy_loader
from tldw_Server_API.app.services import shutdown_cleanup_timed_segments as tail
from tldw_Server_API.app.services.startup_resource_governor import init_resource_governor

pytestmark = [pytest.mark.asyncio, pytest.mark.unit]


@pytest.fixture
def store(monkeypatch):
    """Drive the real PolicyLoader with an observable database store."""
    backend = SimpleNamespace(get_latest_policy=AsyncMock(return_value=(1, {}, {}, 1.0)))
    monkeypatch.setattr(authnz_policy_store, "AuthNZPolicyStore", lambda: backend)
    monkeypatch.setattr(config, "rg_policy_store", lambda: "db")
    monkeypatch.setattr(config, "rg_policy_reload_interval_sec", lambda: 1)
    monkeypatch.setattr(config, "rg_policy_reload_enabled", lambda: True)
    monkeypatch.setattr(config, "rg_enabled", lambda *_: False)
    return backend


async def test_two_lifespans_stop_polling_before_pool_close(monkeypatch, store):
    from tldw_Server_API.app import main
    from tldw_Server_API.app.services import lifespan_shutdown_sequence, lifespan_startup_sequence

    app = FastAPI()
    loaders = []
    polled = asyncio.Event()

    async def snapshot():
        if asyncio.current_task().get_name() == "rg_policy_reload":
            polled.set()
        return 1, {}, {}, 1.0

    async def startup(**kwargs):
        await init_resource_governor(kwargs["app"])
        loaders.append(app.state.rg_policy_loader)
        return SimpleNamespace(heavy_startup_handles=None)

    async def close_pool(**kwargs):
        assert all(loader._reload_task.done() for loader in loaders)

    async def shutdown(**kwargs):
        await tail.shutdown_cleanup_timed_segments(
            app=kwargs["app"], db_pool=None, session_manager=None, heavy_startup_handles=None,
            in_pytest_for_db_pool_shutdown=False, in_pytest_for_tts_shutdown=True,
            startup_guard_exceptions=(RuntimeError,), import_exceptions=(ImportError,),
            timed_shutdown_segment=lambda *_: nullcontext(),
        )

    store.get_latest_policy.side_effect = snapshot
    monkeypatch.setattr(main, "_run_startup_config_validation", lambda: None)
    monkeypatch.setattr(lifespan_startup_sequence, "run_lifespan_startup_sequence", startup)
    monkeypatch.setattr(lifespan_shutdown_sequence, "run_lifespan_shutdown_sequence", shutdown)
    monkeypatch.setattr(tail, "_shutdown_auth_db_pool", close_pool)
    for name in ("resource_cleanup", "evaluations_resources", "unified_audit_services",
                 "executor_resources", "cpu_pools", "telemetry_services"):
        monkeypatch.setattr(tail, "_shutdown_" + name, AsyncMock())

    try:
        for replace_reader in (True, False):
            polled.clear()
            async with main.lifespan(app):
                await asyncio.wait_for(polled.wait(), timeout=5)
                if replace_reader:
                    app.state.rg_policy_loader = object()
            assert loaders[-1]._reload_task.done()
        reads = store.get_latest_policy.await_count
        await asyncio.sleep(1.1)
        assert store.get_latest_policy.await_count == reads
    finally:
        for loader in loaders:
            await loader.shutdown()


async def test_reinitialization_with_reload_disabled_retires_previous_loop(monkeypatch, store):
    app = FastAPI()
    await init_resource_governor(app)
    old = app.state.rg_policy_loader
    try:
        monkeypatch.setattr(config, "rg_policy_reload_enabled", lambda: False)
        await init_resource_governor(app)
        assert old._reload_task.done()
        assert app.state.rg_policy_loader._reload_task is None
    finally:
        await old.shutdown()


async def test_partial_start_cleans_up_even_when_startup_continues(monkeypatch, store):
    original = policy_loader.PolicyLoader.start_auto_reload

    async def fail_after_spawn(loader):
        await original(loader)
        raise RuntimeError("interrupted startup")

    monkeypatch.setattr(policy_loader.PolicyLoader, "start_auto_reload", fail_after_spawn)
    app = FastAPI()
    await init_resource_governor(app)
    loader = app.state.rg_policy_loader
    try:
        assert loader._reload_task.done()
    finally:
        await loader.shutdown()
