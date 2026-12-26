"""Tests for MCPSSETransport — SSE-based MCP transport."""

from __future__ import annotations

import asyncio
import json
from contextlib import aclosing
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from tldw_Server_API.app.core.Agent_Client_Protocol.adapters.mcp_transports.sse import (
    MCPSSETransport,
)
from tldw_Server_API.app.core.exceptions import EgressPolicyError, NetworkError
from tldw_Server_API.app.core.http_client import create_async_client

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SSE_URL = "http://93.184.216.34/sse"
_POST_URL = "http://93.184.216.34/messages"


def _make_transport(
    sse_url: str = _SSE_URL,
    post_url: str | None = _POST_URL,
    **kwargs,
) -> MCPSSETransport:
    return MCPSSETransport(sse_url=sse_url, post_url=post_url, **kwargs)


def _mock_client(handler):
    """A core.http_client client whose socket layer is an httpx.MockTransport."""
    return create_async_client(transport=httpx.MockTransport(handler))


def _sse_response(request: httpx.Request, body: bytes) -> httpx.Response:
    return httpx.Response(200, request=request, headers={"content-type": "text/event-stream"}, content=body)


def _accepting(seen: list[httpx.Request]):
    """Handler that records each request and answers 202 Accepted."""

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(202, request=request)

    return handler


class _ReplyStream(httpx.AsyncByteStream):
    """An SSE body that sends ``first`` and then whatever the server queues."""

    def __init__(self, first: bytes) -> None:
        self._first = first
        self.replies: asyncio.Queue[bytes | None] = asyncio.Queue()
        self.closed = False

    async def __aiter__(self):
        yield self._first
        while (reply := await self.replies.get()) is not None:
            yield reply

    async def aclose(self) -> None:
        self.closed = True

    def reply(self, body: dict, result: dict) -> None:
        """Send one multi-line JSON-RPC reply on this stream only."""
        message = json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": result}, indent=1)
        data = "data: " + message.replace("\n", "\ndata: ")
        self.replies.put_nowait(f"event: message\n{data}\n\n".encode())


class _MCPSSEServer:
    """Allocate a distinct POST endpoint and independent reply stream for each GET."""

    def __init__(self, tools: list[dict], *, advertise: bool = True) -> None:
        self.requests: list[httpx.Request] = []
        self.streams: dict[str, _ReplyStream] = {}
        self.opened = asyncio.Event()
        self.held: asyncio.Queue[dict] = asyncio.Queue()
        self.hold_method: str | None = None
        self._tools = tools
        self._advertise = advertise

    async def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.method == "GET":
            path = f"/messages?session={len(self.streams) + 1}" if self._advertise else "/messages"
            endpoint = f"event: endpoint\ndata: {path}\n\n".encode() if self._advertise else b": hello\n\n"
            stream = _ReplyStream(endpoint)
            self.streams[path] = stream
            self.opened.set()
            return httpx.Response(
                200,
                request=request,
                headers={"content-type": "text/event-stream"},
                stream=stream,
            )
        target = self.streams.get(request.url.raw_path.decode())
        if target is None or target.closed:
            return httpx.Response(410, request=request)
        body = json.loads(request.content)
        if body["method"] == self.hold_method:
            self.held.put_nowait(body)
        elif "id" in body:
            result: dict = {"tools": self._tools} if body["method"] == "tools/list" else {"capabilities": {}}
            target.reply(body, result)
        return httpx.Response(202, request=request)


async def _discover_url(transport: MCPSSETransport) -> str:
    """Exercise discovery without performing a handshake in the HTTP policy tests."""
    async with aclosing(transport._sse_events()) as events:
        return await transport._discover_post_url(events)


async def _resolve_pending(transport: MCPSSETransport, req_id: str, result: dict):
    """Simulate an SSE response arriving for a pending request."""
    # Give the call a moment to register the pending future
    for _ in range(50):
        if req_id in transport._pending:
            break
        await asyncio.sleep(0.01)
    future = transport._pending.get(req_id)
    if future and not future.done():
        future.set_result(result)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_sse_transport_not_connected_initially():
    """A freshly created transport should not be connected."""
    t = _make_transport()
    assert t.is_connected is False


@pytest.mark.asyncio
async def test_sse_transport_connect_with_explicit_post_url(mcp_http_egress):
    """Explicit POST URLs work even when the stream sends no endpoint event."""
    server = _MCPSSEServer([], advertise=False)
    t = _make_transport(timeout_sec=1)
    client = _mock_client(server.handler)
    with patch.object(t, "_create_http_client", return_value=client):
        try:
            await t.connect()
            assert t.is_connected
            assert await t.list_tools() == []
        finally:
            await t.close()

    assert [r.method for r in server.requests] == ["GET", "POST", "POST", "POST"]
    initialize, initialized, listing = [json.loads(r.content) for r in server.requests[1:]]
    assert initialize["method"] == "initialize"
    assert initialize["params"]["protocolVersion"] == "2024-11-05"
    assert initialize["params"]["clientInfo"]["name"] == "tldw_acp_harness"
    assert initialized == {"jsonrpc": "2.0", "method": "initialized", "params": {}}
    assert listing["method"] == "tools/list"
    assert t._post_url == _POST_URL
    assert client.is_closed and server.streams["/messages"].closed
    assert not t._pending and t._reader_task is None


@pytest.mark.asyncio
async def test_sse_transport_connect_cleans_up_on_handshake_failure(mcp_http_egress):
    """Failed connect handshakes should close the client and clear partial state."""
    server = _MCPSSEServer([])
    t = _make_transport(post_url=None)
    client = _mock_client(server.handler)
    with (
        patch.object(t, "_create_http_client", return_value=client),
        patch.object(t, "_json_rpc_call", side_effect=RuntimeError("initialize failed")),
    ):
        with pytest.raises(RuntimeError, match="initialize failed"):
            await t.connect()

    assert client.is_closed and server.streams["/messages?session=1"].closed
    assert not t.is_connected
    assert t._http_client is None and t._post_url is None
    assert t._reader_task is None and not t._pending


@pytest.mark.asyncio
async def test_sse_transport_list_tools():
    """list_tools() should call tools/list and return the tools array."""
    t = _make_transport()
    t._connected = True

    tools = [
        {"name": "echo", "description": "echoes input"},
        {"name": "add", "description": "adds numbers"},
    ]
    with patch.object(t, "_json_rpc_call", new_callable=AsyncMock) as mock_call:
        mock_call.return_value = {"tools": tools}
        result = await t.list_tools()

    assert result == tools
    mock_call.assert_awaited_once_with("tools/list", {})


@pytest.mark.asyncio
async def test_sse_transport_call_tool():
    """call_tool() should forward name and arguments correctly."""
    t = _make_transport()
    t._connected = True

    expected = {"content": [{"type": "text", "text": "hello"}]}
    with patch.object(t, "_json_rpc_call", new_callable=AsyncMock) as mock_call:
        mock_call.return_value = expected
        result = await t.call_tool("echo", {"message": "hello"})

    assert result == expected
    mock_call.assert_awaited_once_with("tools/call", {"name": "echo", "arguments": {"message": "hello"}})


@pytest.mark.asyncio
async def test_sse_transport_close():
    """close() should cancel reader task, close HTTP client, mark disconnected."""
    t = _make_transport()
    t._connected = True

    mock_task = MagicMock()
    t._reader_task = mock_task

    mock_http = AsyncMock()
    t._http_client = mock_http

    await t.close()

    mock_task.cancel.assert_called_once()
    mock_http.aclose.assert_awaited_once()
    assert t.is_connected is False


@pytest.mark.asyncio
async def test_sse_transport_health_check():
    """health_check() returns connection status."""
    t = _make_transport()
    assert await t.health_check() is False

    t._connected = True
    assert await t.health_check() is True


@pytest.mark.asyncio
async def test_sse_transport_list_tools_not_connected():
    """list_tools() raises RuntimeError when not connected."""
    t = _make_transport()
    with pytest.raises(RuntimeError, match="Not connected"):
        await t.list_tools()


@pytest.mark.asyncio
async def test_sse_transport_call_tool_not_connected():
    """call_tool() raises RuntimeError when not connected."""
    t = _make_transport()
    with pytest.raises(RuntimeError, match="Not connected"):
        await t.call_tool("echo", {})


@pytest.mark.asyncio
async def test_sse_transport_json_rpc_call(mcp_http_egress):
    """_json_rpc_call posts JSON-RPC and resolves from pending future."""
    t = _make_transport()
    seen: list[httpx.Request] = []
    t._http_client = _mock_client(_accepting(seen))

    expected_result = {"tools": []}

    async def resolve_soon():
        await _resolve_pending(t, "1", expected_result)

    # Run the call and the resolver concurrently
    resolve_task = asyncio.create_task(resolve_soon())
    result = await t._json_rpc_call("tools/list", {})
    await resolve_task

    assert result == expected_result
    # Verify the POST was made with correct JSON-RPC payload
    assert [str(request.url) for request in seen] == [_POST_URL]
    posted_json = json.loads(seen[0].content)
    assert posted_json["jsonrpc"] == "2.0"
    assert posted_json["id"] == "1"
    assert posted_json["method"] == "tools/list"
    assert posted_json["params"] == {}
    assert "1" not in t._pending
    await t.close()


@pytest.mark.asyncio
async def test_sse_transport_json_rpc_call_requires_post_url():
    """_json_rpc_call should require that post_url has been initialized."""
    t = _make_transport(post_url=None)
    mock_http = AsyncMock()
    mock_http.post = AsyncMock(return_value=MagicMock(status_code=200))
    t._http_client = mock_http

    with pytest.raises(RuntimeError, match="post_url must be set"):
        await t._json_rpc_call("tools/list", {})
    assert not t._pending
    await t.close()


@pytest.mark.asyncio
async def test_sse_transport_json_rpc_call_cleans_pending_on_timeout(mcp_http_egress):
    """Timed-out JSON-RPC calls should not leak pending futures."""
    t = _make_transport(timeout_sec=0)
    t._http_client = _mock_client(_accepting([]))

    with pytest.raises(asyncio.TimeoutError):
        await t._json_rpc_call("tools/list", {})

    assert t._pending == {}


@pytest.mark.asyncio
async def test_sse_transport_json_rpc_call_cleans_pending_on_post_error(mcp_http_egress):
    """POST failures should remove any pending future for the request."""
    t = _make_transport()
    t._http_client = _mock_client(lambda request: httpx.Response(500, request=request))

    with pytest.raises(httpx.HTTPStatusError):
        await t._json_rpc_call("tools/list", {})

    assert t._pending == {}


@pytest.mark.asyncio
async def test_sse_transport_json_rpc_notify(mcp_http_egress):
    """_json_rpc_notify posts JSON-RPC notification (no id field)."""
    t = _make_transport()
    seen: list[httpx.Request] = []
    t._http_client = _mock_client(_accepting(seen))

    await t._json_rpc_notify("initialized", {})

    assert [str(request.url) for request in seen] == [_POST_URL]
    posted_json = json.loads(seen[0].content)
    assert posted_json["jsonrpc"] == "2.0"
    assert posted_json["method"] == "initialized"
    assert posted_json["params"] == {}
    assert "id" not in posted_json
    await t.close()


@pytest.mark.asyncio
async def test_sse_transport_json_rpc_notify_requires_post_url():
    """_json_rpc_notify should require that post_url has been initialized."""
    t = _make_transport(post_url=None)
    mock_http = AsyncMock()
    mock_http.post = AsyncMock(return_value=MagicMock(status_code=200))
    t._http_client = mock_http

    with pytest.raises(RuntimeError, match="post_url must be set"):
        await t._json_rpc_notify("initialized", {})


@pytest.mark.asyncio
async def test_sse_transport_reader_routes_message_events(mcp_http_egress):
    """Message events (including data-only frames) resolve pending RPCs; other events are ignored."""
    t = _make_transport()
    t._connected = True
    loop = asyncio.get_running_loop()
    first, second = loop.create_future(), loop.create_future()
    t._pending.update({"1": first, "2": second})
    body = (
        b"event: endpoint\ndata: /messages\n\n"
        b'data: {"jsonrpc": "2.0", "id": "1",\ndata: "result": {"ok": true}}\n\n'
        b"event: message\n"
        b'data: {"jsonrpc": "2.0", "id": "2", "result": {"n": 2}}\n\n'
    )
    t._http_client = _mock_client(lambda request: _sse_response(request, body))

    await t._sse_reader_loop()

    assert first.result() == {"ok": True}
    assert second.result() == {"n": 2}


@pytest.mark.asyncio
async def test_sse_transport_reader_loop_tears_down_on_stream_end(mcp_http_egress):
    """Reader loop should mark the transport disconnected and fail pending RPCs on EOF."""
    t = _make_transport()
    t._connected = True
    pending = asyncio.get_running_loop().create_future()
    t._pending["1"] = pending
    t._http_client = _mock_client(lambda request: _sse_response(request, b""))

    await t._sse_reader_loop()

    assert t.is_connected is False
    assert t._pending == {}
    assert pending.done() is True
    assert isinstance(pending.exception(), RuntimeError)


@pytest.mark.asyncio
async def test_sse_transport_discover_post_url(mcp_http_egress):
    """_discover_post_url resolves relative URL against sse_url base."""
    t = MCPSSETransport(sse_url=_SSE_URL)
    t._http_client = _mock_client(lambda request: _sse_response(request, b"event: endpoint\ndata: /messages\n\n"))

    url = await _discover_url(t)
    assert url == _POST_URL
    await t.close()


@pytest.mark.asyncio
async def test_sse_transport_rejects_loopback_endpoint_before_client_creation():
    t = MCPSSETransport(
        sse_url="http://127.0.0.1:8080/sse",
        post_url="http://127.0.0.1:8080/messages",
    )

    with patch.object(t, "_create_http_client") as create_client:
        with pytest.raises(ValueError):
            await t.connect()

    create_client.assert_not_called()


@pytest.mark.asyncio
async def test_sse_transport_rejects_cross_origin_discovered_post_url(mcp_http_egress):
    t = MCPSSETransport(sse_url=_SSE_URL)
    t._http_client = _mock_client(
        lambda request: _sse_response(request, b"event: endpoint\ndata: http://93.184.216.35/messages\n\n")
    )

    with pytest.raises(ValueError, match="same origin"):
        await _discover_url(t)
    await t.close()


@pytest.mark.asyncio
async def test_sse_transport_close_idempotent():
    """close() should be safe to call even when nothing is initialized."""
    t = _make_transport()
    await t.close()  # Should not raise
    assert t.is_connected is False


# ---------------------------------------------------------------------------
# Egress: every request goes through core.http_client (TASK-13950.11)
# ---------------------------------------------------------------------------


def _recording_server(requested: list[str]):
    """A server that records each URL and would hand out an endpoint if reached."""

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        if request.method == "GET":
            return _sse_response(request, b"event: endpoint\ndata: /messages\n\n")
        return httpx.Response(202, request=request)

    return handler


@pytest.mark.asyncio
async def test_sse_transport_end_to_end_over_http_client(mcp_http_egress):
    """Discovery, handshake and an RPC round-trip work against a public server."""
    server = _MCPSSEServer(tools=[{"name": "echo"}])
    t = MCPSSETransport(sse_url=_SSE_URL, headers={"Authorization": "Bearer tok"}, timeout_sec=1)

    with patch.object(t, "_create_http_client", return_value=_mock_client(server.handler)):
        await t.connect()
    try:
        assert t.is_connected is True
        assert t._post_url == f"{_POST_URL}?session=1"
        assert await t.list_tools() == [{"name": "echo"}]
    finally:
        await t.close()

    gets = [request for request in server.requests if request.method == "GET"]
    posts = [request for request in server.requests if request.method == "POST"]
    assert [str(request.url) for request in gets] == [_SSE_URL]
    assert all(request.headers["accept"] == "text/event-stream" for request in gets)
    assert all(str(request.url) == f"{_POST_URL}?session=1" for request in posts)
    assert t._post_url is None
    assert [json.loads(request.content)["method"] for request in posts] == ["initialize", "initialized", "tools/list"]
    assert all(request.headers["authorization"] == "Bearer tok" for request in server.requests)


def test_sse_transport_client_ignores_env_proxies():
    """The HTTP client comes from core.http_client, which does not read HTTP(S)_PROXY."""
    client = MCPSSETransport(sse_url=_SSE_URL)._create_http_client()

    assert client.trust_env is False


@pytest.mark.asyncio
async def test_sse_transport_refuses_dns_rebinding_to_loopback(mcp_dns_rebinding):
    """validate_mcp_http_url saw a public address; the connect-time answer is loopback."""
    t = MCPSSETransport(sse_url="http://mcp.rebind.test/sse", timeout_sec=1)
    requested: list[str] = []

    with patch.object(t, "_create_http_client", return_value=_mock_client(_recording_server(requested))):
        with pytest.raises(EgressPolicyError):
            await t.connect()

    assert requested == []
    assert t.is_connected is False


@pytest.mark.asyncio
async def test_sse_transport_private_opt_in_still_refuses_metadata(mcp_http_egress):
    """allow_private_network admits the configured private origin, never cloud metadata."""
    t = MCPSSETransport(
        sse_url="http://169.254.169.254/sse",
        allow_private_network=True,
        timeout_sec=1,
    )
    requested: list[str] = []

    with patch.object(t, "_create_http_client", return_value=_mock_client(_recording_server(requested))):
        with pytest.raises(EgressPolicyError):
            await t.connect()

    assert requested == []


@pytest.mark.asyncio
async def test_sse_transport_private_opt_in_reaches_loopback_server(mcp_http_egress):
    """A local MCP server on a non-standard port still works under the opt-in."""
    t = MCPSSETransport(sse_url="http://127.0.0.1:3001/sse", allow_private_network=True)
    requested: list[str] = []
    t._http_client = _mock_client(_recording_server(requested))

    t._post_url = await _discover_url(t)
    await t._json_rpc_notify("initialized", {})

    assert t._post_url == "http://127.0.0.1:3001/messages"
    assert requested == ["http://127.0.0.1:3001/sse", "http://127.0.0.1:3001/messages"]
    await t.close()


@pytest.mark.asyncio
async def test_sse_transport_refuses_redirect_to_private_address_at_the_hop(mcp_http_egress, monkeypatch):
    """A redirect from the SSE URL into link-local metadata is refused before it is requested."""
    # Reach address validation rather than an unrelated CI host allowlist denial.
    monkeypatch.delenv("WORKFLOWS_EGRESS_ALLOWLIST", raising=False)
    monkeypatch.delenv("EGRESS_ALLOWLIST", raising=False)
    t = MCPSSETransport(sse_url=_SSE_URL)
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        return httpx.Response(302, request=request, headers={"Location": "http://169.254.169.254/sse"})

    t._http_client = _mock_client(handler)

    with pytest.raises(EgressPolicyError) as refused:
        await _discover_url(t)

    assert refused.value.reason_code == "address_forbidden"
    assert requested == [_SSE_URL]
    await t.close()


@pytest.mark.asyncio
async def test_sse_transport_stream_timeout_bounds_a_silent_server(mcp_http_egress):
    """timeout_sec bounds the wait for SSE bytes, enforced by http_client's stream timeouts."""

    class _SilentStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            await asyncio.Event().wait()
            yield b""

    t = MCPSSETransport(sse_url=_SSE_URL, timeout_sec=1)
    t._http_client = _mock_client(lambda request: httpx.Response(200, request=request, stream=_SilentStream()))

    with pytest.raises(NetworkError, match="StreamTimeout"):
        await asyncio.wait_for(_discover_url(t), timeout=5)
    await t.close()


@pytest.mark.asyncio
async def test_sse_transport_refuses_cross_origin_redirect_so_headers_stay_home(mcp_http_egress):
    """A redirect off the configured SSE origin is refused; the custom header never reaches the other origin."""
    t = MCPSSETransport(sse_url=_SSE_URL, headers={"X-MCP-Token": "secret"})
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.host == "93.184.216.34":
            return httpx.Response(302, request=request, headers={"Location": "http://93.184.216.35/sse"})
        return _sse_response(request, b"event: endpoint\ndata: /messages\n\n")

    t._http_client = _mock_client(handler)

    with pytest.raises(EgressPolicyError):
        await _discover_url(t)

    assert [str(request.url) for request in seen] == [_SSE_URL]
    assert seen[0].headers["x-mcp-token"] == "secret"
    await t.close()


@pytest.mark.asyncio
async def test_sse_transport_follows_same_origin_redirect(mcp_http_egress):
    """A redirect within the configured SSE origin is still followed, headers included."""
    t = MCPSSETransport(sse_url=_SSE_URL, headers={"X-MCP-Token": "secret"})
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/sse":
            return httpx.Response(307, request=request, headers={"Location": "/sse/"})
        return _sse_response(request, b"event: endpoint\ndata: /messages\n\n")

    t._http_client = _mock_client(handler)

    assert await _discover_url(t) == _POST_URL
    assert [str(request.url) for request in seen] == [_SSE_URL, f"{_SSE_URL}/"]
    assert all(request.headers["x-mcp-token"] == "secret" for request in seen)
    await t.close()


@pytest.mark.parametrize(
    ("post_url", "refused"),
    [("http://10.0.0.9:3001/messages", True), ("http://93.184.216.34/messages", False)],
    ids=["private-other-origin", "public-other-origin"],
)
@pytest.mark.asyncio
async def test_sse_transport_private_scope_stays_on_the_configured_origin(mcp_http_egress, post_url, refused):
    """With both opt-ins, a POST URL on another origin gets the default policy, not the private scope."""
    t = MCPSSETransport(
        sse_url="http://127.0.0.1:3001/sse",
        post_url=post_url,
        allow_private_network=True,
        allow_cross_origin_post_url=True,
    )
    requested: list[str] = []
    t._http_client = _mock_client(_recording_server(requested))

    if refused:
        with pytest.raises(EgressPolicyError):
            await t._json_rpc_notify("initialized", {})
        assert requested == []
    else:
        await t._json_rpc_notify("initialized", {})
        assert requested == [post_url]
    await t.close()


@pytest.mark.asyncio
async def test_sse_reconnect_discovers_fresh_endpoint(mcp_http_egress):
    server = _MCPSSEServer([{"name": "next"}])
    t = _make_transport(post_url=None, timeout_sec=1)
    for session in (1, 2):
        client = _mock_client(server.handler)
        with patch.object(t, "_create_http_client", return_value=client):
            try:
                await t.connect()
                assert t._post_url == f"{_POST_URL}?session={session}"
                assert await t.list_tools() == [{"name": "next"}]
            finally:
                await t.close()

        assert client.is_closed and server.streams[f"/messages?session={session}"].closed
        assert not t.is_connected and t._post_url is None
        assert t._reader_task is None and not t._pending
    assert len(server.streams) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["discovery", "initialize", "explicit", "close"])
async def test_sse_cancel_startup_releases_stream(mcp_http_egress, phase):
    server = _MCPSSEServer([], advertise=phase == "initialize")
    server.hold_method = "initialize"
    post_url = _POST_URL if phase == "explicit" else None
    t = _make_transport(post_url=post_url)
    client = _mock_client(server.handler)
    with patch.object(t, "_create_http_client", return_value=client):
        startup = asyncio.create_task(t.connect())
        try:
            if phase in ("discovery", "close"):
                await asyncio.wait_for(server.opened.wait(), 1)
            else:
                await asyncio.wait_for(server.held.get(), 1)
            if phase == "close":
                await t.close()
            else:
                startup.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(startup, 1)
            assert client.is_closed and all(s.closed for s in server.streams.values())
            assert not t.is_connected and t._post_url == post_url
            assert t._reader_task is None and not t._pending
        finally:
            await t.close()
            await asyncio.gather(startup, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("first", [b": hello\n\n", b"event: endpoint\ndata: /messages\n\n"])
async def test_sse_startup_eof_never_connects(mcp_http_egress, first):
    t = _make_transport(post_url=None, timeout_sec=1)
    client = _mock_client(lambda request: _sse_response(request, first))
    with patch.object(t, "_create_http_client", return_value=client):
        with pytest.raises(RuntimeError, match="closed"):
            await t.connect()
    assert client.is_closed and not t.is_connected
    assert t._post_url is None and t._reader_task is None and not t._pending


@pytest.mark.asyncio
async def test_sse_initialize_timeout_closes_reader(mcp_http_egress):
    server = _MCPSSEServer([])
    server.hold_method = "initialize"
    t = _make_transport(post_url=None)

    async def expire_reply_deadline(request: httpx.Request) -> httpx.Response:
        response = await server.handler(request)
        if request.method == "POST":
            # Expire just the reply deadline, independent of the SSE idle timeout.
            t._timeout_sec = 0
        return response

    client = _mock_client(expire_reply_deadline)
    with patch.object(t, "_create_http_client", return_value=client):
        with pytest.raises(asyncio.TimeoutError):
            await t.connect()
    assert server.held.qsize() == 1
    assert client.is_closed and server.streams["/messages?session=1"].closed
    assert not t.is_connected and t._reader_task is None
    assert t._post_url is None and not t._pending


@pytest.mark.asyncio
async def test_sse_concurrent_calls_match_ids_and_close_releases_pending(mcp_http_egress):
    server = _MCPSSEServer([])
    server.hold_method = "tools/call"
    t = _make_transport(post_url=None, timeout_sec=2)
    client = _mock_client(server.handler)
    with patch.object(t, "_create_http_client", return_value=client):
        await t.connect()
    stream = server.streams["/messages?session=1"]
    calls = [asyncio.create_task(t.call_tool(name, {})) for name in ("alpha", "beta", "gamma")]
    try:
        requests = [await asyncio.wait_for(server.held.get(), 1) for _ in calls]
        for body in reversed(requests):
            if body["params"]["name"] != "gamma":
                stream.reply(body, {"called": body["params"]["name"]})
        assert await calls[0] == {"called": "alpha"}
        assert await calls[1] == {"called": "beta"}
        assert not calls[2].done()
    finally:
        await t.close()
        await asyncio.gather(*calls, return_exceptions=True)

    assert calls[2].cancelled()
    assert not t._pending and t._reader_task is None
    assert client.is_closed and stream.closed


@pytest.mark.asyncio
async def test_sse_stream_ends_during_initialized_never_reports_connected(mcp_http_egress):
    server = _MCPSSEServer([])
    t = _make_transport(post_url=None, timeout_sec=1)

    async def end_stream(request: httpx.Request) -> httpx.Response:
        response = await server.handler(request)
        if request.method == "POST" and json.loads(request.content)["method"] == "initialized":
            reader = t._reader_task
            server.streams["/messages?session=1"].replies.put_nowait(None)
            await asyncio.wait_for(reader, 1)
        return response

    client = _mock_client(end_stream)
    with patch.object(t, "_create_http_client", return_value=client):
        with pytest.raises(RuntimeError, match="closed"):
            await t.connect()

    assert client.is_closed and not t.is_connected
    assert t._post_url is None and t._reader_task is None and not t._pending


@pytest.mark.asyncio
async def test_sse_cancel_reader_during_request_disconnects(mcp_http_egress):
    server = _MCPSSEServer([])
    server.hold_method = "tools/list"
    client = _mock_client(server.handler)
    t = _make_transport(post_url=None)
    with patch.object(t, "_create_http_client", return_value=client):
        await t.connect()
    listing = asyncio.create_task(t.list_tools())
    try:
        await asyncio.wait_for(server.held.get(), 1)
        reader = t._reader_task
        assert reader is not None
        reader.cancel()
        await reader
        assert not t.is_connected and client.is_closed
        assert t._reader_task is None and not t._pending
        with pytest.raises(asyncio.CancelledError):
            await listing
    finally:
        await t.close()
        await asyncio.gather(listing, return_exceptions=True)


@pytest.mark.asyncio
async def test_sse_startup_failure_completes_yielding_aclose_before_connect_raises(mcp_http_egress):
    t = _make_transport(post_url=None, timeout_sec=1)
    client = _mock_client(lambda request: _sse_response(request, b""))
    aclose_finished = False
    original_aclose = client.aclose

    async def yielding_aclose() -> None:
        nonlocal aclose_finished
        await asyncio.sleep(0)
        await original_aclose()
        aclose_finished = True

    client.aclose = yielding_aclose  # type: ignore[method-assign]  # stub async client.aclose for teardown race test
    with patch.object(t, "_create_http_client", return_value=client):
        with pytest.raises(RuntimeError):
            await t.connect()

    assert aclose_finished is True
    assert client.is_closed is True
    assert t._reader_task is None
    assert not t.is_connected
