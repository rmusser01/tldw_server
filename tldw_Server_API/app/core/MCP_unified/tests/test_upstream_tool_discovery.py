"""Exercise tool catalogs and cancellation through real federation entry points."""

from __future__ import annotations

import asyncio
import sys
from unittest.mock import AsyncMock

import httpx
import pytest
from mcp_unified.federation.http_transport import SseExternalTransport, StreamableHttpExternalTransport
from mcp_unified.federation.stdio_transport import StdioExternalTransport
from mcp_unified.gateway.external_runtime import GatewayExternalRuntimeManager
from mcp_unified.smoke.client import McpSmokeClient
from mcp_unified.smoke.scenarios import _step_safe_tool_call, _step_tools_list

from tldw_Server_API.app.core.MCP_unified.external_servers import manager as host_manager
from tldw_Server_API.app.core.MCP_unified.external_servers.transports.stdio_adapter import StdioExternalMCPAdapter
from tldw_Server_API.app.core.MCP_unified.external_servers.transports.websocket_adapter import (
    WebSocketExternalMCPAdapter,
)
from tldw_Server_API.app.core.MCP_unified.tests.test_external_stdio_adapter import (
    _FakeStdioClient,
)
from tldw_Server_API.app.core.MCP_unified.tests.test_external_stdio_adapter import (
    _server_config as stdio_config,
)
from tldw_Server_API.app.core.MCP_unified.tests.test_external_websocket_adapter import (
    _FakeWebSocket,
)
from tldw_Server_API.app.core.MCP_unified.tests.test_external_websocket_adapter import (
    _server_config as ws_config,
)
from tldw_Server_API.app.core.MCP_unified.tests.test_gateway_external_runtime import (
    InMemoryExternalRegistryStore,
    RecordingExternalTransport,
    _server,
)


def descriptor(name: str) -> dict:
    return {"name": name, "description": name, "inputSchema": {"type": "object"}}


class Catalog:
    """Simulated JSON-RPC boundary; normal discovery and registration remain real."""

    def __init__(self):
        self.pages = [{"tools": [descriptor("one")], "nextCursor": "opaque"}, {"tools": [descriptor("two")]}]
        self.params = []

    async def request(self, method, params):
        assert method == "tools/list"
        self.params.append(params)
        page = self.pages[bool(params)]
        if isinstance(page, Exception):
            raise page
        return {"result": page}


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["stdio", "sse", "streamable_http", "host_stdio", "host_websocket"])
async def test_registry_publishes_page_two_and_preserves_snapshot_on_incomplete_refresh(kind, monkeypatch):
    catalog = Catalog()
    if kind.startswith("host_"):
        config = stdio_config() if kind == "host_stdio" else ws_config()
        adapter = StdioExternalMCPAdapter(config) if kind == "host_stdio" else WebSocketExternalMCPAdapter(config)
        monkeypatch.setattr(host_manager, "build_transport_adapter", lambda _: adapter)
        manager = host_manager.ExternalServerManager().with_server_loader(lambda: [config])
        start, refresh = manager.initialize, manager.refresh_discovery

        async def tool_names():
            return [tool.upstream_tool_name for tool in manager.list_virtual_tools()]
    else:
        if kind == "stdio":
            config = _server(command=[sys.executable])
            adapter = StdioExternalTransport(config)
        else:
            config = _server(transport=kind, url="https://example.test/mcp", command=[])
            adapter = (SseExternalTransport if kind == "sse" else StreamableHttpExternalTransport)(config)
        manager = GatewayExternalRuntimeManager(
            external_registry_store=InMemoryExternalRegistryStore([config]), transport_factory=lambda _: adapter
        )

        async def start():
            await manager.start_server(config.id)

        refresh = manager.refresh_server

        async def tool_names():
            return [tool.upstream_tool_name for tool in await manager.list_virtual_tools()]

    monkeypatch.setattr(adapter, "connect", AsyncMock())
    monkeypatch.setattr(adapter, "_ensure_connected", AsyncMock())
    monkeypatch.setattr(adapter, "_jsonrpc_request" if kind == "host_websocket" else "_request", catalog.request)
    await start()
    assert await tool_names() == ["one", "two"]
    assert catalog.params == [{}, {"cursor": "opaque"}]

    for second in (RuntimeError("offline"), {"tools": [], "nextCursor": "opaque"}, {"tools": "malformed"}):
        catalog.pages = [{"tools": [descriptor("incomplete")], "nextCursor": "opaque"}, second]
        assert (await refresh())["errors"]
        assert await tool_names() == ["one", "two"]
    catalog.pages = [[descriptor("legacy")]]
    assert not (await refresh())["errors"]
    assert await tool_names() == ["legacy"]
    catalog.pages = [{"tools": []}]
    assert not (await refresh())["errors"]
    assert await tool_names() == []


@pytest.mark.asyncio
async def test_smoke_can_call_explicit_safe_tool_on_second_page():
    catalog = Catalog()

    class Wire:
        async def request(self, payload):
            if payload["method"] == "tools/call":
                assert payload["params"]["name"] == "two"
                result = {"content": []}
            else:
                result = (await catalog.request(payload["method"], payload.get("params", {})))["result"]
            return {"jsonrpc": "2.0", "id": payload["id"], "result": result}

    client = McpSmokeClient(Wire())
    state = {"safe_tool_name": "two", "safe_tool_arguments": {}}
    await _step_tools_list(client, state)
    assert await _step_safe_tool_call(client, state, "strict") == {"content": []}
    assert catalog.params == [{}, {"cursor": "opaque"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["connect", "list_tools"])
async def test_cancelled_gateway_start_closes_candidate_then_restarts(boundary, monkeypatch):
    server = _server()
    transport = RecordingExternalTransport(server_id=server.id)
    manager = GatewayExternalRuntimeManager(
        external_registry_store=InMemoryExternalRegistryStore([server]), transport_factory=lambda _: transport
    )
    entered = asyncio.Event()
    original = getattr(transport, boundary)

    async def blocked():
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(transport, boundary, blocked)
    task = asyncio.create_task(manager.start_server(server.id))
    await asyncio.wait_for(entered.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert transport.close_count == 1
    assert await manager.list_virtual_tools() == []
    monkeypatch.setattr(transport, boundary, original)
    assert (await manager.start_server(server.id))["ok"]
    await manager.stop_server(server.id)


@pytest.mark.asyncio
async def test_cancelled_stdio_handshake_reaps_real_child_and_stderr(monkeypatch):
    server = _server(command=[sys.executable, "-u", "-c", "import sys; sys.stdin.read()"])
    transport = StdioExternalTransport(server)
    entered = asyncio.Event()

    async def handshake(*args, **kwargs):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(transport, "_request", handshake)
    task = asyncio.create_task(transport.connect())
    try:
        await asyncio.wait_for(entered.wait(), 5)
        child, drainer = transport._proc, transport._stderr_task
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert child.returncode is not None
        assert drainer.done()
        assert not (await transport.health_check())["connected"]
    finally:
        await transport.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["stdio", "websocket"])
async def test_cancelled_host_handshake_releases_client_and_reader(kind, monkeypatch):
    entered = asyncio.Event()

    async def handshake(*args, **kwargs):
        entered.set()
        await asyncio.Event().wait()

    if kind == "stdio":
        client = _FakeStdioClient()
        adapter = StdioExternalMCPAdapter(stdio_config(), client_factory=lambda _: client)
        rpc = "_request"
    else:
        socket = _FakeWebSocket()
        adapter = WebSocketExternalMCPAdapter(ws_config(), ws_connector=AsyncMock(return_value=socket))
        rpc = "_jsonrpc_request"
    monkeypatch.setattr(adapter, rpc, handshake)
    task = asyncio.create_task(adapter.connect())
    try:
        await asyncio.wait_for(entered.wait(), 2)
        reader = getattr(adapter, "_reader_task", None)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not (await adapter.health_check())["connected"]
        if kind == "stdio":
            assert client.close_calls == 1
        else:
            assert socket.closed and reader.done()
    finally:
        await adapter.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["streamable_http", "sse"])
async def test_cancelled_http_handshake_releases_client_stream_and_reader(kind, monkeypatch):
    entered = asyncio.Event()
    stream = None

    async def handshake(*args, **kwargs):
        entered.set()
        await asyncio.Event().wait()

    if kind == "streamable_http":
        config = _server(transport="streamable_http", url="https://example.test/mcp", command=[])
        transport = StreamableHttpExternalTransport(config)
    else:
        config = _server(transport="sse", url="https://example.test/sse", command=[])
        transport = SseExternalTransport(config)

        class _FakeStreamResponse:
            status_code = 200
            url = httpx.URL(config.url)
            closed = False

            async def aiter_lines(self):
                yield "event: endpoint"
                yield "data: /messages"
                yield ""
                await asyncio.Event().wait()

            async def aclose(self):
                self.closed = True

        stream = _FakeStreamResponse()
        monkeypatch.setattr(transport, "_open_sse_stream", AsyncMock(return_value=stream))

    monkeypatch.setattr(transport, "_request", handshake)
    task = asyncio.create_task(transport.connect())
    try:
        await asyncio.wait_for(entered.wait(), 2)
        client = transport._client
        reader = getattr(transport, "_reader_task", None)
        assert client is not None
        if kind == "sse":
            assert transport._stream_response is stream
            assert reader is not None and not reader.done()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert client.is_closed
        assert transport._client is None
        assert not (await transport.health_check())["connected"]
        if kind == "sse":
            assert stream.closed
            assert reader.done()
            assert transport._stream_response is None
            assert transport._reader_task is None
    finally:
        await transport.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("setting", ["MCP_EXTERNAL_TOOL_LIST_MAX_PAGES", "MCP_EXTERNAL_TOOL_LIST_MAX_TOOLS"])
async def test_discovery_limits_include_empty_pages_and_duplicate_names(monkeypatch, setting):
    from mcp_unified.federation.tool_discovery import IncompleteToolCatalog, discover_tools

    catalog = Catalog()
    catalog.pages = [
        {"tools": [descriptor("one")], "nextCursor": "opaque"},
        {"tools": [{**descriptor("one"), "description": "updated"}]},
    ]
    assert [tool.description for tool in await discover_tools(catalog.request)] == ["updated"]
    monkeypatch.setenv(setting, "1")
    catalog.params.clear()
    if setting.endswith("PAGES"):
        catalog.pages[0]["tools"] = []
    with pytest.raises(IncompleteToolCatalog, match="limit"):
        await discover_tools(catalog.request)
    assert len(catalog.params) == (1 if setting.endswith("PAGES") else 2)


@pytest.mark.asyncio
async def test_cancelled_host_registry_discovery_releases_candidate_and_can_restart(monkeypatch):
    cfg = stdio_config()
    entered = asyncio.Event()
    candidate = StdioExternalMCPAdapter(cfg, client_factory=lambda _: _FakeStdioClient())

    async def blocked():
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(candidate, "list_tools", blocked)
    following = StdioExternalMCPAdapter(
        cfg, client_factory=lambda _: _FakeStdioClient(responses={"tools/list": {"tools": [descriptor("fresh")]}})
    )
    adapters = iter([candidate, following])
    monkeypatch.setattr(host_manager, "build_transport_adapter", lambda _: next(adapters))
    manager = host_manager.ExternalServerManager().with_server_loader(lambda: [cfg])
    task = asyncio.create_task(manager.initialize())
    try:
        await asyncio.wait_for(entered.wait(), 2)
        client = candidate._client
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert client.close_calls == 1
        assert manager.list_virtual_tools() == []
        await manager.initialize()
        assert [tool.upstream_tool_name for tool in manager.list_virtual_tools()] == ["fresh"]
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_cancelled_gateway_publication_releases_discovered_transport(monkeypatch):
    server = _server()
    transport = RecordingExternalTransport(server_id=server.id)
    manager = GatewayExternalRuntimeManager(
        external_registry_store=InMemoryExternalRegistryStore([server]), transport_factory=lambda _: transport
    )
    reached = asyncio.Event()
    original = transport.list_tools

    async def hold_publication():
        await manager._lock.acquire()
        reached.set()
        return await original()

    monkeypatch.setattr(transport, "list_tools", hold_publication)
    task = asyncio.create_task(manager.start_server(server.id))
    try:
        await asyncio.wait_for(reached.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        manager._lock.release()
    assert transport.close_count == 1
    assert await manager.list_virtual_tools() == []


@pytest.mark.asyncio
async def test_reader_failure_during_initialize_finishes_socket_shutdown():
    """The handshake and reader can observe the same failure while close is still draining."""
    started = asyncio.Event()
    release = asyncio.Event()
    closed = asyncio.Event()

    class Socket(_FakeWebSocket):
        async def recv(self):
            await started.wait()
            raise OSError("upstream disconnected")

        async def send(self, data):
            started.set()

        async def close(self):
            await release.wait()
            closed.set()

    socket = Socket()
    adapter = WebSocketExternalMCPAdapter(ws_config(), ws_connector=AsyncMock(return_value=socket))
    # Wait until the handshake observes the reader error and invokes public close.
    cleanup = asyncio.Event()
    original = adapter.close

    async def close_adapter():
        cleanup.set()
        await original()

    adapter.close = close_adapter
    task = asyncio.create_task(adapter.connect())
    try:
        await asyncio.wait_for(cleanup.wait(), 2)
    finally:
        release.set()
    with pytest.raises(OSError, match="upstream disconnected"):
        await task
    assert closed.is_set()


@pytest.mark.asyncio
async def test_reconnect_while_old_socket_is_closing_keeps_new_session(monkeypatch):
    started = asyncio.Event()
    release = asyncio.Event()

    class SlowSocket(_FakeWebSocket):
        async def close(self):
            started.set()
            await release.wait()

    new = _FakeWebSocket()
    adapter = WebSocketExternalMCPAdapter(ws_config(), ws_connector=AsyncMock(side_effect=[SlowSocket(), new]))
    monkeypatch.setattr(adapter, "_jsonrpc_request", AsyncMock(return_value={"result": {}}))
    await adapter.connect()
    old_close = asyncio.create_task(adapter.close())
    try:
        await asyncio.wait_for(started.wait(), 2)
        await adapter.connect()
        release.set()
        await old_close
        assert (await adapter.health_check())["initialized"]
    finally:
        release.set()
        await old_close
        await adapter.close()


@pytest.mark.asyncio
async def test_cancelled_restart_finishes_disposing_detached_transport(monkeypatch):
    server = _server()
    active = RecordingExternalTransport(server_id=server.id)
    manager = GatewayExternalRuntimeManager(
        external_registry_store=InMemoryExternalRegistryStore([server]), transport_factory=lambda _: active
    )
    await manager.start_server(server.id)
    entered = asyncio.Event()
    release = asyncio.Event()
    closed = asyncio.Event()

    async def close():
        entered.set()
        await release.wait()
        closed.set()

    monkeypatch.setattr(active, "close", close)
    task = asyncio.create_task(manager.start_server(server.id))
    await asyncio.wait_for(entered.wait(), 2)
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed.is_set()
