"""Event-driven regressions for concurrent host federation operations."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import pytest

from tldw_Server_API.app.core.MCP_unified.external_servers import manager as manager_mod
from tldw_Server_API.app.core.MCP_unified.external_servers.config_schema import (
    ExternalMCPServerConfig,
    parse_external_server_registry,
)
from tldw_Server_API.app.core.MCP_unified.external_servers.transports.base import (
    BrokeredExternalCredential,
    ExternalToolCallResult,
    ExternalToolDefinition,
)
from tldw_Server_API.app.core.MCP_unified.tests.test_external_server_manager import (
    _ensure,
    _FakeAdapter,
    _server_payload,
)

pytestmark = pytest.mark.asyncio


@dataclass
class _Gate:
    """Pause exactly one operation until the test permits it to resume."""

    entered: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)

    async def wait(self) -> None:
        self.entered.set()
        await self.release.wait()


class _Adapter(_FakeAdapter):
    """Record which adapter, credential and request reached the wire."""

    def __init__(self, config: ExternalMCPServerConfig) -> None:
        super().__init__(config.id, [ExternalToolDefinition(name="search", description=config.name)])
        self.name = config.name
        self.call_gate: _Gate | None = None
        self.discovery_gate: _Gate | None = None
        self.closed = asyncio.Event()

    async def list_tools(self) -> list[ExternalToolDefinition]:
        if self.discovery_gate:
            await self.discovery_gate.wait()
        return await super().list_tools()

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        context: Any = None,
        runtime_auth: BrokeredExternalCredential | None = None,
    ) -> ExternalToolCallResult:
        self.calls.append((tool_name, dict(arguments)))
        if self.call_gate:
            await self.call_gate.wait()
        if arguments.get("timeout"):
            raise TimeoutError
        return ExternalToolCallResult(content=(self.name, context, runtime_auth.headers if runtime_auth else {}))

    async def close(self) -> None:
        await super().close()
        self.closed.set()


@dataclass
class _Runtime:
    """Two independently replaceable servers sharing one manager."""

    manager: manager_mod.ExternalServerManager
    configs: list[ExternalMCPServerConfig]
    adapters: dict[str, _Adapter]
    gate: _Gate


@pytest.fixture
async def runtime(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_Runtime]:
    configs = list(parse_external_server_registry({"servers": [_server_payload("a"), _server_payload("b")]}).servers)
    adapters: dict[str, _Adapter] = {}

    def build(config: ExternalMCPServerConfig) -> _Adapter:
        adapters[config.id] = _Adapter(config)
        return adapters[config.id]

    monkeypatch.setattr(manager_mod, "build_transport_adapter", build)
    manager = manager_mod.ExternalServerManager().with_server_loader(lambda: configs)
    gate = _Gate()
    await manager.initialize()
    try:
        yield _Runtime(manager, configs, adapters, gate)
    finally:
        gate.release.set()
        await manager.shutdown()


@pytest.mark.parametrize("block", ["broker", "call"])
async def test_independent_calls_status_and_discovery_progress(runtime: _Runtime, block: str) -> None:
    """A slow server must not stall B or share call credentials or timeout counters."""
    manager, gate = runtime.manager, runtime.gate

    async def broker(*, server_id: str, context: str, **kwargs: Any) -> BrokeredExternalCredential:
        if server_id == "a" and block == "broker":
            await gate.wait()
        return BrokeredExternalCredential(headers={"X-Request": context})

    manager.with_credential_broker(broker)
    if block == "call":
        runtime.adapters["a"].call_gate = gate
    pending = asyncio.create_task(manager.execute_virtual_tool("ext.a.search", {}, "first"))
    try:
        await asyncio.wait_for(gate.entered.wait(), 2)
        async with asyncio.timeout(2):
            other = await manager.execute_virtual_tool("ext.b.search", {}, "second")
            _ensure(other["content"] == ("B", "second", {"X-Request": "second"}), "Wrong B credential")
            with pytest.raises(TimeoutError):
                await manager.execute_virtual_tool("ext.b.search", {"timeout": True}, "third")
            _ensure((await manager.refresh_discovery("b"))["refreshed_servers"] == 1, "B failed to refresh")
            _ensure(len(manager.list_virtual_tools()) == 2, "Missing live catalog")
            rows = await manager.list_servers()
            _ensure([row["telemetry"]["call_timeouts"] for row in rows] == [0, 1], "Wrong timeout owner")
    finally:
        gate.release.set()
        first = await pending
    _ensure(first["content"] == ("A", "first", {"X-Request": "first"}), "Wrong A credential")


@pytest.mark.parametrize("operation", ["refresh_discovery", "reconcile_servers"])
async def test_discovery_does_not_block_other_servers(runtime: _Runtime, operation: str) -> None:
    """A stuck listing must leave calls and management on B available."""
    manager, gate = runtime.manager, runtime.gate
    runtime.adapters["a"].discovery_gate = gate
    pending = asyncio.create_task(getattr(manager, operation)("a"))
    try:
        await asyncio.wait_for(gate.entered.wait(), 2)
        async with asyncio.timeout(2):
            result = await manager.execute_virtual_tool("ext.b.search", {})
            _ensure(result["server_id"] == "b", "Call misrouted during discovery")
            _ensure((await manager.reconcile_servers("b"))["refreshed_servers"] == 1, "B reconcile stalled")
    finally:
        gate.release.set()
        await pending


async def test_shutdown_stops_admission_and_drains_each_adapter_even_if_waiter_cancelled(runtime: _Runtime) -> None:
    """Detaching the catalog must leave the active call alive until it returns."""
    manager, gate = runtime.manager, runtime.gate
    original = runtime.adapters["a"]
    original.call_gate = gate
    pending = asyncio.create_task(manager.execute_virtual_tool("ext.a.search", {}))
    await asyncio.wait_for(gate.entered.wait(), 2)
    closing = asyncio.create_task(manager.shutdown())
    try:
        await asyncio.wait_for(runtime.adapters["b"].closed.wait(), 2)
        _ensure(not manager.list_virtual_tools() and not await manager.list_servers(), "Shutdown kept stale inventory")
        _ensure(original.close_count == 0, "Closed A before the active call returned")
        with pytest.raises(ValueError, match="Unknown external virtual tool"):
            await manager.execute_virtual_tool("ext.a.search", {})
        closing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await closing
    finally:
        gate.release.set()
        result = await pending
        await asyncio.gather(closing, return_exceptions=True)
    await asyncio.wait_for(original.closed.wait(), 2)
    await manager.shutdown()
    _ensure(result["content"][0] == "A" and original.close_count == 1, "Lost or double-closed A")


async def test_late_configuration_snapshot_cannot_revert_replacement(runtime: _Runtime) -> None:
    """Reconciliation that started earlier must never overwrite a later successful replacement."""
    manager, gate = runtime.manager, runtime.gate

    async def loader() -> list[ExternalMCPServerConfig]:
        snapshot = list(runtime.configs)
        if not gate.entered.is_set():
            await gate.wait()
        return snapshot

    manager.with_server_loader(loader)
    stale = asyncio.create_task(manager.reconcile_servers())
    try:
        await asyncio.wait_for(gate.entered.wait(), 2)
        runtime.configs[0] = runtime.configs[0].model_copy(update={"name": "New"})
        await asyncio.wait_for(manager.reconcile_servers("a"), 2)
        replacement = runtime.adapters["a"]
    finally:
        gate.release.set()
        await stale
    _ensure(replacement.close_count == 0, "Old snapshot displaced the replacement")
    _ensure(manager.list_virtual_tools()[0].description == "New", "Obsolete metadata published")


async def test_stopped_refresh_cannot_publish_a_successful_catalog(runtime: _Runtime) -> None:
    """A discovery finishing during drain must not report a successful publication."""
    manager, gate = runtime.manager, runtime.gate
    runtime.adapters["a"].discovery_gate = gate
    refresh = asyncio.create_task(manager.refresh_discovery("a"))
    await asyncio.wait_for(gate.entered.wait(), 2)
    stopping = asyncio.create_task(manager.shutdown())
    try:
        await asyncio.wait_for(runtime.adapters["b"].closed.wait(), 2)
    finally:
        gate.release.set()
        result = await refresh
        await stopping
    _ensure(result["refreshed_servers"] == 0 and result["virtual_tools"] == 0, "Published after stop")
    _ensure(not manager.list_virtual_tools(), "Stopped manager contains stale tools")


async def test_cancelled_removal_keeps_ownership_until_close(
    runtime: _Runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelling reconcile during close must not let shutdown lose the detached adapter."""
    manager, gate = runtime.manager, runtime.gate
    old = runtime.adapters["a"]
    close = old.close

    async def blocked_close() -> None:
        await gate.wait()
        await close()

    monkeypatch.setattr(old, "close", blocked_close)
    runtime.configs.pop(0)
    removal = asyncio.create_task(manager.reconcile_servers("a"))
    await asyncio.wait_for(gate.entered.wait(), 2)
    removal.cancel()
    stopping = asyncio.create_task(manager.shutdown())
    try:
        await asyncio.wait_for(runtime.adapters["b"].closed.wait(), 2)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(stopping), 0.1)
    finally:
        gate.release.set()
        await asyncio.gather(removal, return_exceptions=True)
        await stopping
    _ensure(removal.cancelled() and old.close_count == 1, "Removal lost adapter ownership")


async def test_late_health_failure_cannot_poison_replacement(
    runtime: _Runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A status probe may overlap replacement but only describe the current generation."""
    manager, gate = runtime.manager, runtime.gate
    old = runtime.adapters["a"]

    async def fail_probe() -> dict[str, bool]:
        await gate.wait()
        raise RuntimeError("old probe failed")

    monkeypatch.setattr(old, "health_check", fail_probe)
    listing = asyncio.create_task(manager.list_servers())
    await asyncio.wait_for(gate.entered.wait(), 2)
    runtime.configs[0] = runtime.configs[0].model_copy(update={"name": "New"})
    replacement = asyncio.create_task(manager.reconcile_servers("a"))
    try:
        async with asyncio.timeout(2):
            while manager.list_virtual_tools()[0].description != "New":
                await asyncio.sleep(0)
        _ensure(old.close_count == 0, "Adapter closed during probe")
    finally:
        gate.release.set()
        rows = await listing
        await replacement
    _ensure(rows[0]["name"] == "New" and rows[0]["status"] == "healthy", "Status did not reflect replacement")
    _ensure(old.close_count == 1, "Old adapter not retired")


async def test_full_reconcile_supersedes_delayed_addition(runtime: _Runtime) -> None:
    """A server removed before its first publication must not appear from a late load."""
    manager, gate = runtime.manager, runtime.gate
    extra = parse_external_server_registry({"servers": [_server_payload("c")]}).servers[0]

    async def loader() -> list[ExternalMCPServerConfig]:
        if not gate.entered.is_set():
            await gate.wait()
            return [*runtime.configs, extra]
        return runtime.configs

    manager.with_server_loader(loader)
    stale = asyncio.create_task(manager.reconcile_servers("c"))
    try:
        await asyncio.wait_for(gate.entered.wait(), 2)
        await asyncio.wait_for(manager.reconcile_servers(), 2)
    finally:
        gate.release.set()
        await stale
    _ensure("c" not in runtime.adapters, "Started a server removed from the current registry")


async def test_queued_call_never_switches_to_replacement(runtime: _Runtime, monkeypatch: pytest.MonkeyPatch) -> None:
    """A call submitted against the old catalog cannot cross a transport swap."""
    manager, gate = runtime.manager, runtime.gate
    original = runtime.adapters["a"]
    runtime.configs[0] = runtime.configs[0].model_copy(update={"name": "New"})
    candidate = _Adapter(runtime.configs[0])
    candidate.discovery_gate = gate
    monkeypatch.setattr(manager_mod, "build_transport_adapter", lambda _server: candidate)
    replacing = asyncio.create_task(manager.reconcile_servers("a"))
    await asyncio.wait_for(gate.entered.wait(), 2)
    queued = asyncio.create_task(manager.execute_virtual_tool("ext.a.search", {}))
    try:
        await asyncio.sleep(0)
        _ensure(not queued.done(), "Old transport admitted a call during replacement")
    finally:
        gate.release.set()
        await replacing
    with pytest.raises(ValueError, match="Unknown external virtual tool"):
        await queued
    _ensure(not original.calls and not candidate.calls, "Queued call crossed the swap")
    fresh = await manager.execute_virtual_tool("ext.a.search", {})
    _ensure(fresh["content"][0] == "New", "Fresh call missed the new transport")


async def test_stopped_reconcile_cannot_publish_after_restart(runtime: _Runtime) -> None:
    """Work arriving after shutdown belongs to the stopped generation."""
    manager, gate = runtime.manager, runtime.gate
    await manager.shutdown()

    async def loader() -> list[ExternalMCPServerConfig]:
        snapshot = list(runtime.configs)
        if not gate.entered.is_set():
            await gate.wait()
        return snapshot

    manager.with_server_loader(loader)
    stale = asyncio.create_task(manager.reconcile_servers("a"))
    try:
        await asyncio.wait_for(gate.entered.wait(), 2)
        runtime.configs[0] = runtime.configs[0].model_copy(update={"name": "Restarted"})
        await manager.initialize()
    finally:
        gate.release.set()
        await stale
    _ensure(manager.list_virtual_tools()[0].description == "Restarted", "Late work leaked into a restarted manager")
