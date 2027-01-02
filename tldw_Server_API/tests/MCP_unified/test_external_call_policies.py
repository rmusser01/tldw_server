"""External MCP adapter policies at the host manager boundary."""

from __future__ import annotations

import asyncio
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest
from mcp_unified.federation.models import ExternalToolCallResult, ExternalToolDefinition
from mcp_unified.federation.tool_discovery import IncompleteToolCatalog, discover_tools

from tldw_Server_API.app.core.Agent_Client_Protocol.rpc_client import ACPTransportError
from tldw_Server_API.app.core.MCP_unified.external_servers import manager as host
from tldw_Server_API.app.core.MCP_unified.external_servers.config_schema import parse_external_server_registry

pytestmark = [pytest.mark.asyncio, pytest.mark.unit]


def config(server_id="docs", *, attempts=1, threshold=2, pause=0.25):
    return parse_external_server_registry(
        {
            "servers": [
                {
                    "id": server_id,
                    "name": server_id,
                    "transport": "websocket",
                    "websocket": {"url": f"wss://{server_id}.example/ws"},
                    "policy": {"allow_writes": True},
                    "retries": {} if attempts is None else {"max_attempts": attempts, "backoff_seconds": pause},
                    "circuit_breaker": {"failure_threshold": threshold, "recovery_timeout_seconds": 7},
                }
            ]
        }
    ).servers[0]


def adapter():
    return SimpleNamespace(
        connect=AsyncMock(),
        close=AsyncMock(),
        list_tools=AsyncMock(return_value=[ExternalToolDefinition(name="put", metadata={"is_write": True})]),
        call_tool=AsyncMock(return_value=ExternalToolCallResult(content="ok")),
        health_check=AsyncMock(return_value={"connected": True}),
    )


def manager(monkeypatch, configs, adapters):
    monkeypatch.setattr(host, "build_transport_adapter", lambda cfg: adapters[cfg.id])
    return host.ExternalServerManager().with_server_loader(lambda: configs)


@pytest.fixture
def now(monkeypatch):
    clock = SimpleNamespace(seconds=100.0)
    circuit_breaker = import_module("tldw_Server_API.app.core.Infrastructure.circuit_breaker")
    monkeypatch.setattr(circuit_breaker, "time", SimpleNamespace(time=lambda: clock.seconds))
    return clock


@pytest.mark.parametrize("stage", ["connect", "list_tools"])
async def test_safe_stages_retry_only_the_failed_operation(monkeypatch, stage):
    upstream = adapter()
    attempts = getattr(upstream, stage)
    attempts.side_effect = [ConnectionError(), TimeoutError(), attempts.return_value]
    wait = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", wait)
    runtime = manager(monkeypatch, [config(attempts=3)], {"docs": upstream})
    await runtime.initialize()
    assert [t.virtual_name for t in runtime.list_virtual_tools()] == ["ext.docs.put"]
    assert wait.await_args_list == [call(0.25), call(0.25)]
    assert upstream.connect.await_count == (3 if stage == "connect" else 1)
    assert upstream.list_tools.await_count == (3 if stage == "list_tools" else 1)
    stats = (await runtime.list_servers())[0]["telemetry"]
    prefix = "connect" if stage == "connect" else "discovery"
    assert (stats[prefix + "_attempts"], stats[prefix + "_failures"], stats[prefix + "_successes"]) == (3, 2, 1)


@pytest.mark.parametrize(
    ("attempts", "failure"),
    [(None, TimeoutError()), (3, PermissionError()), (3, ValueError()), (3, IncompleteToolCatalog("bad page"))],
)
async def test_one_attempt_by_default_or_for_permanent_failure(monkeypatch, attempts, failure):
    upstream = adapter()
    upstream.list_tools.side_effect = failure
    wait = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", wait)
    runtime = manager(monkeypatch, [config(attempts=attempts)], {"docs": upstream})
    await runtime.initialize()
    assert upstream.list_tools.await_count == 1
    wait.assert_not_awaited()


async def test_repeated_reconcile_failures_trip_even_when_connect_succeeds(monkeypatch, now):
    upstream = adapter()
    upstream.list_tools.side_effect = TimeoutError()
    runtime = manager(monkeypatch, [config(attempts=2, pause=0)], {"docs": upstream})
    await runtime.initialize()
    await runtime.reconcile_servers("docs")
    assert upstream.list_tools.await_count == 4
    now.seconds += 6
    assert (await runtime.reconcile_servers("docs"))["errors"] == {"docs": "external_server_circuit_open"}
    assert upstream.connect.await_count == 2
    assert upstream.list_tools.await_count == 4
    now.seconds += 1
    upstream.list_tools.side_effect = None
    assert (await runtime.reconcile_servers("docs"))["refreshed_servers"] == 1
    assert upstream.list_tools.await_count == 5
    assert (await runtime.list_servers())[0]["telemetry"]["circuit_state"] == "closed"


async def test_call_timeout_never_replays_and_only_blocks_its_server(monkeypatch, now):
    docs, other = adapter(), adapter()
    runtime = manager(monkeypatch, [config(attempts=4, threshold=1), config("other")], {"docs": docs, "other": other})
    await runtime.initialize()
    broker = AsyncMock(return_value=None)
    runtime.with_credential_broker(broker)
    docs.call_tool.side_effect = TimeoutError("unknown outcome")
    args = {"__confirm_write": True}
    with pytest.raises(TimeoutError):
        await runtime.execute_virtual_tool("ext.docs.put", args)
    assert docs.call_tool.await_count == 1
    with pytest.raises(RuntimeError, match="external_server_circuit_open"):
        await runtime.execute_virtual_tool("ext.docs.put", args)
    assert broker.await_count == 1
    assert (await runtime.refresh_discovery("docs"))["errors"] == {"docs": "external_server_circuit_open"}
    assert docs.list_tools.await_count == 1
    assert {t.server_id for t in runtime.list_virtual_tools()} == {"docs", "other"}
    assert (await runtime.execute_virtual_tool("ext.other.put", args))["content"] == "ok"
    now.seconds += 7
    with pytest.raises(TimeoutError):
        await runtime.execute_virtual_tool("ext.docs.put", args)
    assert docs.call_tool.await_count == 2
    docs.call_tool.side_effect = None
    with pytest.raises(RuntimeError, match="external_server_circuit_open"):
        await runtime.execute_virtual_tool("ext.docs.put", args)
    now.seconds += 7
    assert (await runtime.execute_virtual_tool("ext.docs.put", args))["content"] == "ok"
    assert docs.call_tool.await_count == 3


async def test_backoff_does_not_block_another_server_and_cancellation_does_not_trip(monkeypatch):
    docs, other = adapter(), adapter()
    runtime = manager(monkeypatch, [config(attempts=3, threshold=1), config("other")], {"docs": docs, "other": other})
    await runtime.initialize()
    entered = asyncio.Event()

    async def pause(_delay):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(asyncio, "sleep", pause)
    docs.list_tools.side_effect = ConnectionResetError()
    retry = asyncio.create_task(runtime.refresh_discovery("docs"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        result = await asyncio.wait_for(
            runtime.execute_virtual_tool("ext.other.put", {"__confirm_write": True}), timeout=1
        )
        assert result["content"] == "ok"
    finally:
        retry.cancel()
        await asyncio.gather(retry, return_exceptions=True)
    assert retry.cancelled()
    docs.list_tools.side_effect = None
    assert (await runtime.refresh_discovery("docs"))["refreshed_servers"] == 1
    assert docs.list_tools.await_count == 3


async def test_replacement_uses_candidate_policy_and_removal_forgets_breaker(monkeypatch):
    initial, replacement = adapter(), adapter()
    servers = [config(threshold=1)]
    adapters = {"docs": initial}
    runtime = manager(monkeypatch, servers, adapters)
    await runtime.initialize()
    initial.call_tool.side_effect = TimeoutError()
    with pytest.raises(TimeoutError):
        await runtime.execute_virtual_tool("ext.docs.put", {"__confirm_write": True})
    servers[0] = config(attempts=2, threshold=1, pause=0)
    replacement.connect.side_effect = [ConnectionError(), None]
    adapters["docs"] = replacement
    assert (await runtime.reconcile_servers("docs"))["reconciled_servers"] == 1
    assert replacement.connect.await_count == 2
    initial.close.assert_awaited_once()
    replacement.list_tools.side_effect = TimeoutError()
    await runtime.refresh_discovery("docs")
    saved = servers.pop()
    await runtime.reconcile_servers("docs")
    servers.append(saved)
    adapters["docs"] = adapter()
    assert (await runtime.reconcile_servers("docs"))["reconciled_servers"] == 1
    assert len(runtime.list_virtual_tools()) == 1


async def test_failed_replacement_cools_down_independently_of_retained_adapter(monkeypatch, now):
    live, candidate = adapter(), adapter()
    old = config(threshold=1)
    configs = [old]
    adapters = {"docs": live}
    runtime = manager(monkeypatch, configs, adapters)
    await runtime.initialize()
    changed = config(threshold=1, attempts=2, pause=0)
    configs[0] = changed
    adapters["docs"] = candidate
    candidate.connect.side_effect = TimeoutError()
    assert (await runtime.reconcile_servers("docs"))["errors"] == {"docs": "external_server_discovery_failed"}
    candidate.close.assert_awaited_once()
    live.close.assert_not_awaited()
    assert (await runtime.refresh_discovery("docs"))["refreshed_servers"] == 1
    configs[0] = old
    assert (await runtime.execute_virtual_tool("ext.docs.put", {"__confirm_write": True}))["content"] == "ok"
    configs[0] = changed
    assert (await runtime.reconcile_servers("docs"))["errors"] == {"docs": "external_server_circuit_open"}
    assert candidate.connect.await_count == 2
    now.seconds += 7
    candidate.connect.side_effect = None
    assert (await runtime.reconcile_servers("docs"))["reconciled_servers"] == 1
    live.close.assert_awaited_once()


async def test_cancelled_recovery_probe_leaves_next_probe_available(monkeypatch, now):
    upstream = adapter()
    runtime = manager(monkeypatch, [config(threshold=1)], {"docs": upstream})
    await runtime.initialize()
    upstream.call_tool.side_effect = [TimeoutError(), asyncio.CancelledError(), ExternalToolCallResult(content="ok")]
    args = {"__confirm_write": True}
    with pytest.raises(TimeoutError):
        await runtime.execute_virtual_tool("ext.docs.put", args)
    status = (await runtime.list_servers())[0]
    assert (status["status"], status["telemetry"]["circuit_state"]) == ("unhealthy", "open")
    now.seconds += 7
    with pytest.raises(asyncio.CancelledError):
        await runtime.execute_virtual_tool("ext.docs.put", args)
    half_open_status = (await runtime.list_servers())[0]
    assert (half_open_status["status"], half_open_status["telemetry"]["circuit_state"]) == ("degraded", "half_open")
    assert (await runtime.execute_virtual_tool("ext.docs.put", args))["content"] == "ok"
    assert upstream.call_tool.await_count == 3


async def test_shutdown_during_registry_load_prevents_adapter_creation(monkeypatch):
    upstream = adapter()
    loading, release, stopping = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def load():
        loading.set()
        await release.wait()
        return [config()]

    async def stop():
        stopping.set()
        await runtime.shutdown()

    build = Mock(return_value=upstream)
    monkeypatch.setattr(host, "build_transport_adapter", build)
    runtime = host.ExternalServerManager().with_server_loader(load)
    init = asyncio.create_task(runtime.initialize())
    await asyncio.wait_for(loading.wait(), 1)
    shutdown = asyncio.create_task(stop())
    await asyncio.wait_for(stopping.wait(), 1)
    release.set()
    await asyncio.wait_for(asyncio.gather(init, shutdown), 2)
    assert not runtime.initialized
    assert not runtime.list_virtual_tools()
    build.assert_not_called()
    upstream.connect.assert_not_awaited()
    upstream.close.assert_not_awaited()


async def test_shutdown_during_initial_connect_disposes_owned_adapter_once(monkeypatch):
    upstream = adapter()
    connecting, release = asyncio.Event(), asyncio.Event()

    async def connect():
        connecting.set()
        await release.wait()

    upstream.connect.side_effect = connect
    runtime = manager(monkeypatch, [config()], {"docs": upstream})
    init = asyncio.create_task(runtime.initialize())
    await asyncio.wait_for(connecting.wait(), 2)
    shutdown = asyncio.create_task(runtime.shutdown())
    try:
        await asyncio.sleep(0)
        assert not shutdown.done()
        upstream.close.assert_not_awaited()
    finally:
        release.set()
        await asyncio.wait_for(asyncio.gather(init, shutdown), 2)
    assert not runtime.initialized
    assert not runtime.list_virtual_tools()
    upstream.close.assert_awaited_once()


async def test_transport_loss_during_pagination_restarts_from_first_page(monkeypatch):
    upstream = adapter()
    request = AsyncMock(
        side_effect=[
            {"result": {"tools": [{"name": "stale"}], "nextCursor": "next"}},
            ACPTransportError("connection lost"),
            {"result": {"tools": [{"name": "new"}]}},
        ]
    )

    async def list_tools():
        return await discover_tools(request)

    upstream.list_tools.side_effect = list_tools
    runtime = manager(monkeypatch, [config(attempts=2, pause=0)], {"docs": upstream})
    await runtime.initialize()
    assert [t.virtual_name for t in runtime.list_virtual_tools()] == ["ext.docs.new"]
    assert request.await_args_list == [
        call("tools/list", {}),
        call("tools/list", {"cursor": "next"}),
        call("tools/list", {}),
    ]


async def test_queued_call_does_not_switch_to_replacement_after_backoff(monkeypatch):
    live, candidate = adapter(), adapter()
    configs = [config()]
    adapters = {"docs": live}
    runtime = manager(monkeypatch, configs, adapters)
    await runtime.initialize()
    configs[0] = config(attempts=2)
    adapters["docs"] = candidate
    entered, release = asyncio.Event(), asyncio.Event()
    candidate.connect.side_effect = [ConnectionError(), None]
    original_sleep = asyncio.sleep

    async def pause(delay):
        entered.set()
        await release.wait()

    monkeypatch.setattr(asyncio, "sleep", pause)
    replacing = asyncio.create_task(runtime.reconcile_servers("docs"))
    await asyncio.wait_for(entered.wait(), 1)
    queued = asyncio.create_task(runtime.execute_virtual_tool("ext.docs.put", {"__confirm_write": True}))
    await original_sleep(0)
    release.set()
    assert (await replacing)["reconciled_servers"] == 1
    with pytest.raises(ValueError, match="Unknown external virtual tool"):
        await queued
    candidate.call_tool.assert_not_awaited()
    live.call_tool.assert_not_awaited()


async def test_shutdown_during_retry_backoff_aborts_immediately_and_disposes_once(monkeypatch):
    upstream = adapter()
    upstream.connect.side_effect = ConnectionError("down")
    entered = asyncio.Event()
    never = asyncio.Event()

    async def slow_pause(delay):
        entered.set()
        await never.wait()

    monkeypatch.setattr(asyncio, "sleep", slow_pause)
    runtime = manager(monkeypatch, [config(attempts=5, pause=30.0)], {"docs": upstream})
    init = asyncio.create_task(runtime.initialize())
    await asyncio.wait_for(entered.wait(), 1)
    shutdown = asyncio.create_task(runtime.shutdown())
    await asyncio.wait_for(asyncio.gather(init, shutdown), 2)
    assert not runtime.initialized
    assert upstream.connect.await_count == 1
    upstream.list_tools.assert_not_awaited()
    upstream.close.assert_awaited_once()


async def test_upstream_tool_error_policy_denial_and_credential_broker_breaker_invariants(monkeypatch, now):
    upstream = adapter()
    cfg = config(threshold=1)
    runtime = manager(monkeypatch, [cfg], {"docs": upstream})
    broker_should_fail = False

    def broker(**kwargs):
        if broker_should_fail:
            raise RuntimeError("vault unavailable")
        return None

    runtime.with_credential_broker(broker)
    await runtime.initialize()

    # Policy denial (unconfirmed write) must not trip the circuit breaker.
    with pytest.raises(PermissionError):
        await runtime.execute_virtual_tool("ext.docs.put", {})
    assert (await runtime.list_servers())[0]["telemetry"]["circuit_state"] == "closed"

    # Credential broker error must not trip the circuit breaker.
    broker_should_fail = True
    with pytest.raises(RuntimeError, match="vault unavailable"):
        await runtime.execute_virtual_tool("ext.docs.put", {"__confirm_write": True})
    assert (await runtime.list_servers())[0]["telemetry"]["circuit_state"] == "closed"
    broker_should_fail = False

    # Open the circuit via transport failure, advance past recovery timeout into half-open,
    # then verify a valid upstream tool error (is_error=True) closes the breaker cleanly.
    upstream.call_tool.side_effect = [
        TimeoutError(),
        ExternalToolCallResult(content="bad input", is_error=True),
    ]
    with pytest.raises(TimeoutError):
        await runtime.execute_virtual_tool("ext.docs.put", {"__confirm_write": True})
    assert (await runtime.list_servers())[0]["telemetry"]["circuit_state"] == "open"
    now.seconds += 7
    half_open = (await runtime.list_servers())[0]
    assert (half_open["status"], half_open["telemetry"]["circuit_state"]) == ("degraded", "half_open")
    result = await runtime.execute_virtual_tool("ext.docs.put", {"__confirm_write": True})
    assert result["is_error"] is True
    recovered = (await runtime.list_servers())[0]
    assert (recovered["status"], recovered["telemetry"]["circuit_state"]) == ("healthy", "closed")
