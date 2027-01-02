"""SQLite engine ownership across standalone gateway application lifetimes."""

from __future__ import annotations

import asyncio
import sqlite3
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from mcp_unified.gateway import bootstrap_profile_gateway_from_config, create_gateway_app, tool_use_reporting
from mcp_unified.storage.sqlite import SQLiteMCPStore
from mcp_unified.tool_use_reporting.models import ToolUseEventQuery
from sqlalchemy import Engine, MetaData, event

pytestmark = pytest.mark.asyncio


@pytest.fixture
def stores(tmp_path):
    return {
        "store": {"kind": "sqlite", "sqlite_path": str(tmp_path / "profiles.db")},
        "policy_grants": {"kind": "sqlite", "sqlite_path": str(tmp_path / "grants.db")},
        "tool_use_reporting": {
            "enabled": True,
            "store": {"kind": "sqlite", "sqlite_path": str(tmp_path / "events.db")},
        },
    }


@pytest.fixture
def engines(tmp_path):
    """Keep strong references so GC cannot masquerade as explicit disposal."""
    disposed = Counter()
    handles = {}

    def connected(connection):
        path = Path(connection.engine.url.database or "")
        if path.parent == tmp_path:
            handle = connection.connection.driver_connection
            handles[handle] = path.name

    def closed(engine):
        path = Path(engine.url.database or "")
        if path.parent == tmp_path:
            disposed[path.name] += 1

    event.listen(Engine, "engine_connect", connected)
    event.listen(Engine, "engine_disposed", closed)
    try:
        yield disposed, handles
    finally:
        event.remove(Engine, "engine_connect", connected)
        event.remove(Engine, "engine_disposed", closed)
        for handle in handles:
            handle.close()


def assert_closed(handles):
    for handle in handles:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            _ = handle.in_transaction


async def test_repeated_app_lifetimes_release_all_used_engines_once(stores, engines):
    disposed, handles = engines
    for iteration in (1, 2):
        bundle = await bootstrap_profile_gateway_from_config(SimpleNamespace(), stores)
        assert bundle.profile_store is bundle.assignment_store is bundle.audit_store
        assert bundle.external_registry_manager.external_registry_store is bundle.profile_store
        app = create_gateway_app(bundle.runtime, profile_bootstrap=bundle)
        async with app.router.lifespan_context(app):
            assert await bundle.profile_store.list_profiles() == []
            assert bundle.policy_grant_store.list_active_grants() == []
            assert await bundle.runtime.recorder._store.query_events(ToolUseEventQuery()) == []
            assert set(handles.values()) == {"profiles.db", "grants.db", "events.db"}
        assert_closed(handles)
        await bundle.aclose()
        assert disposed == {"profiles.db": iteration, "grants.db": iteration, "events.db": iteration}


async def test_explicit_close_keeps_injected_shared_store_usable(tmp_path, stores, engines):
    disposed, handles = engines
    caller = SQLiteMCPStore(tmp_path / "caller.db")
    try:
        bundle = await bootstrap_profile_gateway_from_config(SimpleNamespace(), stores, profile_store=caller)
        assert bundle.external_registry_manager.external_registry_store is caller
        await bundle.aclose()
        await bundle.aclose()
        assert disposed == {"events.db": 1, "grants.db": 1}
        assert await caller.list_profiles() == []
        assert any(not conn.in_transaction for conn, name in handles.items() if name == "caller.db")
    finally:
        await caller.aclose()


async def test_failed_seed_disposes_earlier_stores(stores, engines):
    disposed, handles = engines
    stores["default_preset_id"] = "no-such-preset"
    with pytest.raises(ValueError):
        await bootstrap_profile_gateway_from_config(SimpleNamespace(), stores)
    assert disposed == {"profiles.db": 1, "grants.db": 1}
    assert_closed(handles)


async def test_wrapper_failure_disposes_reporting_store_too(monkeypatch, stores, engines):
    disposed, handles = engines

    def fail_wrapper(*args, **kwargs):
        raise RuntimeError("reporting failed")

    monkeypatch.setattr(tool_use_reporting, "ToolUseReportingGatewayRuntime", fail_wrapper)
    with pytest.raises(RuntimeError, match="reporting failed"):
        await bootstrap_profile_gateway_from_config(SimpleNamespace(), stores)
    assert disposed == {"profiles.db": 1, "grants.db": 1, "events.db": 1}
    assert_closed(handles)


@pytest.mark.parametrize("database", ["profiles.db", "grants.db"])
async def test_constructor_failure_disposes_partial_engine(monkeypatch, stores, engines, database):
    disposed, handles = engines
    create = MetaData.create_all

    def fail_after_schema(self, bind, *args, **kwargs):
        create(self, bind, *args, **kwargs)
        bind_engine = getattr(bind, "engine", bind)
        if Path(bind_engine.url.database).name == database:
            raise RuntimeError("schema failed")

    monkeypatch.setattr(MetaData, "create_all", fail_after_schema)
    with pytest.raises(RuntimeError, match="schema failed"):
        await bootstrap_profile_gateway_from_config(SimpleNamespace(), stores)
    assert disposed["profiles.db"] == 1
    assert disposed[database] == 1
    assert_closed(handles)


async def test_app_assembly_failure_releases_owned_stores(stores, engines):
    disposed, handles = engines
    bundle = await bootstrap_profile_gateway_from_config(SimpleNamespace(), stores)
    with pytest.raises(ValueError, match="external runtime lifecycle"):
        create_gateway_app(
            bundle.runtime, profile_bootstrap=bundle, external_runtime_lifecycle={"stop_on_shutdown": True}
        )
    assert disposed == {"profiles.db": 1, "grants.db": 1, "events.db": 1}
    assert_closed(handles)


async def test_transport_shutdown_precedes_store_disposal_on_failure(stores, engines):
    disposed, handles = engines
    bundle = await bootstrap_profile_gateway_from_config(SimpleNamespace(), stores)
    during_shutdown = []

    async def stop():
        during_shutdown.append(disposed.copy())
        raise RuntimeError("failure during shutdown")

    manager = SimpleNamespace(stop_all=stop)
    app = create_gateway_app(
        bundle.runtime,
        profile_bootstrap=bundle,
        external_runtime_manager=manager,
        external_runtime_lifecycle={"stop_on_shutdown": True},
    )
    async with app.router.lifespan_context(app):
        pass
    assert during_shutdown == [{}]
    assert app.state.external_runtime_shutdown["ok"] is False
    assert disposed == {"profiles.db": 1, "grants.db": 1, "events.db": 1}
    assert_closed(handles)


async def test_cancelled_startup_releases_stores(stores, engines):
    disposed, handles = engines
    bundle = await bootstrap_profile_gateway_from_config(SimpleNamespace(), stores)
    manager = SimpleNamespace(reconcile=AsyncMock(side_effect=asyncio.CancelledError))
    app = create_gateway_app(
        bundle.runtime,
        profile_bootstrap=bundle,
        external_runtime_manager=manager,
        external_runtime_lifecycle={"reconcile_on_startup": True},
    )
    with pytest.raises(asyncio.CancelledError):
        async with app.router.lifespan_context(app):
            pytest.fail("startup should have been cancelled")
    assert disposed == {"profiles.db": 1, "grants.db": 1, "events.db": 1}
    assert_closed(handles)


async def test_unmanaged_app_keeps_default_fastapi_hooks():
    app = create_gateway_app(SimpleNamespace())
    callbacks = []
    app.router.on_startup.append(lambda: callbacks.append("startup"))
    app.router.on_shutdown.append(lambda: callbacks.append("shutdown"))
    async with app.router.lifespan_context(app):
        pass
    assert callbacks == ["startup", "shutdown"]


async def test_injected_assignment_and_audit_stores_survive_shutdown(tmp_path, stores, engines):
    disposed, _ = engines
    caller = SQLiteMCPStore(tmp_path / "caller.db")
    try:
        bundle = await bootstrap_profile_gateway_from_config(
            SimpleNamespace(), stores, assignment_store=caller, audit_store=caller
        )
        assert bundle.assignment_store is bundle.audit_store is caller
        app = create_gateway_app(bundle.runtime, profile_bootstrap=bundle)
        async with app.router.lifespan_context(app):
            pass
        assert disposed == {"profiles.db": 1, "grants.db": 1, "events.db": 1}
        assert await caller.list_profiles() == []
    finally:
        await caller.aclose()
