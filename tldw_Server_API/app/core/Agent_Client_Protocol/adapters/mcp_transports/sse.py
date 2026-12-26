"""MCPSSETransport — SSE-based MCP transport."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing, suppress
from typing import Any
from urllib.parse import urljoin

import httpx
from loguru import logger

from tldw_Server_API.app.core.Agent_Client_Protocol.adapters.mcp_transport import (
    MCPTransport,
)
from tldw_Server_API.app.core.Agent_Client_Protocol.hardening import (
    mcp_http_egress_scope,
    validate_mcp_http_url,
    validate_sse_post_url,
)
from tldw_Server_API.app.core.http_client import (
    RetryPolicy,
    SSEEvent,
    afetch,
    astream_sse,
    create_async_client,
)


class MCPSSETransport(MCPTransport):
    """MCP transport over Server-Sent Events.

    Uses two channels:
    - **Server -> Client:** SSE stream at ``sse_url`` for JSON-RPC responses/notifications
    - **Client -> Server:** HTTP POST to ``post_url`` for JSON-RPC requests

    Connection flow:
    1. Start one background reader for ``sse_url``
    2. If ``post_url`` is not provided, discover it from the first SSE ``endpoint`` event
    3. Keep reading replies from that same stream
    4. Perform MCP ``initialize`` / ``initialized`` handshake

    Both channels go through ``core.http_client``: the egress policy is checked
    on the address each connection uses and on every SSE redirect hop, and env
    proxies are not read. The SSE stream follows same-origin redirects only;
    POSTs do not follow redirects.
    """

    def __init__(
        self,
        sse_url: str,
        post_url: str | None = None,
        headers: dict[str, str] | None = None,
        timeout_sec: int = 30,
        allow_private_network: bool | None = None,
        allow_cross_origin_post_url: bool | None = None,
    ) -> None:
        self._sse_url = sse_url
        self._configured_post_url = post_url
        self._post_url = post_url
        self._startup: asyncio.Future[None] | None = None
        self._headers = headers
        self._timeout_sec = timeout_sec
        self._allow_private_network = allow_private_network
        self._allow_cross_origin_post_url = allow_cross_origin_post_url
        self._http_client: httpx.AsyncClient | None = None
        self._pending: dict[str, asyncio.Future] = {}
        self._next_id = 1
        self._reader_task: asyncio.Task | None = None
        self._connected = False

    # ------------------------------------------------------------------
    # MCPTransport interface
    # ------------------------------------------------------------------

    @property
    def is_connected(self) -> bool:
        return self._connected

    async def connect(self) -> None:
        """Open the SSE stream, discover post_url if needed, and perform MCP handshake."""
        if self._connected:
            return
        if self._http_client is not None:
            raise RuntimeError("SSE transport already connecting")
        validate_mcp_http_url(
            self._sse_url,
            allow_private_network=self._allow_private_network,
            label="MCP SSE URL",
        )
        if self._post_url:
            validate_sse_post_url(
                self._sse_url,
                self._post_url,
                allow_private_network=self._allow_private_network,
                allow_cross_origin=self._allow_cross_origin_post_url,
            )
        client = self._http_client = self._create_http_client()
        startup: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._startup = startup

        async def stream_opened(response: httpx.Response) -> None:
            # Explicit endpoints may send no SSE events until the first POST.
            if response.request.method == "GET" and response.is_success and not startup.done():
                startup.set_result(None)

        def check_stream() -> None:
            # close() or EOF can end this connection during any handshake await.
            if self._http_client is not client:
                raise RuntimeError("SSE stream closed during initialization")

        try:
            if self._configured_post_url:
                client.event_hooks["response"].append(stream_opened)
            self._reader_task = asyncio.create_task(self._sse_reader_loop())
            await asyncio.wait_for(startup, timeout=self._timeout_sec)
            check_stream()

            init_result = await self._json_rpc_call(
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "clientInfo": {"name": "tldw_acp_harness", "version": "0.1.0"},
                    "capabilities": {},
                },
            )
            logger.debug("MCP initialize response: {}", init_result)

            check_stream()
            await self._json_rpc_notify("initialized", {})
            check_stream()
            self._connected = True
            logger.info("SSE transport connected to {}", self._sse_url)
        except (Exception, asyncio.CancelledError):
            if self._http_client is client:
                await self._teardown()
            raise
        finally:
            if self._startup is startup:
                self._startup = None
            if self._configured_post_url:
                client.event_hooks["response"].remove(stream_opened)

    async def close(self) -> None:
        """Cancel reader task, close HTTP client, mark disconnected."""
        await self._teardown()

    async def list_tools(self) -> list[dict[str, Any]]:
        """Request the tool list from the MCP server."""
        if not self._connected:
            raise RuntimeError("Not connected")
        result = await self._json_rpc_call("tools/list", {})
        return result.get("tools", [])

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        """Invoke a tool on the MCP server and return the result."""
        if not self._connected:
            raise RuntimeError("Not connected")
        return await self._json_rpc_call(
            "tools/call",
            {"name": tool_name, "arguments": arguments},
        )

    async def health_check(self) -> bool:
        """Return True if the transport is connected."""
        return self._connected

    # ------------------------------------------------------------------
    # HTTP client factory (patchable in tests)
    # ------------------------------------------------------------------

    def _create_http_client(self) -> httpx.AsyncClient:
        """Create the async HTTP client. Extracted for test patching."""
        return create_async_client()

    def _sse_events(self) -> AsyncGenerator[SSEEvent, None]:
        """Open the SSE stream at ``sse_url``; close it with ``aclosing``."""
        if self._http_client is None:
            raise RuntimeError("HTTP client not initialized")
        return astream_sse(
            url=self._sse_url,
            client=self._http_client,
            headers=self._headers,
            timeout=httpx.Timeout(self._timeout_sec),
            retry=RetryPolicy(attempts=1),
            configured_endpoint=mcp_http_egress_scope(
                self._sse_url,
                allow_private_network=self._allow_private_network,
            ),
            # Configured headers (tokens) must not follow a redirect to another origin.
            allow_cross_origin_redirects=False,
        )

    async def _post(self, message: dict[str, Any]) -> None:
        """POST one JSON-RPC message to ``post_url`` and raise on a non-2xx status."""
        if self._http_client is None:
            raise RuntimeError("HTTP client not initialized")
        if self._post_url is None:
            raise RuntimeError("post_url must be set before making calls")
        # The private-network scope belongs to the operator-configured SSE origin. A
        # server-supplied POST URL on another origin gets the default policy instead.
        scope = mcp_http_egress_scope(self._sse_url, allow_private_network=self._allow_private_network)
        if scope is not None and not scope.matches(self._post_url):
            scope = None
        response = await afetch(
            method="POST",
            url=self._post_url,
            client=self._http_client,
            headers=self._headers,
            json=message,
            timeout=httpx.Timeout(self._timeout_sec),
            allow_redirects=False,
            retry=RetryPolicy(attempts=1),
            configured_endpoint=scope,
        )
        response.raise_for_status()

    # ------------------------------------------------------------------
    # SSE discovery
    # ------------------------------------------------------------------

    async def _discover_post_url(self, events: AsyncIterator[SSEEvent]) -> str:
        """Read the open SSE stream through the first ``endpoint`` event.

        The MCP spec says the first event has ``event: endpoint`` with
        ``data: <relative_url>``.  We resolve this against the ``sse_url``
        base to get the absolute POST URL.
        """
        async for event in events:
            if event.event == "endpoint" and event.data.strip():
                # Resolve relative URL against sse_url base
                post_url = urljoin(self._sse_url, event.data.strip())
                return validate_sse_post_url(
                    self._sse_url,
                    post_url,
                    allow_private_network=self._allow_private_network,
                    allow_cross_origin=self._allow_cross_origin_post_url,
                )

        raise RuntimeError(f"SSE stream at {self._sse_url} closed without sending an endpoint event")

    # ------------------------------------------------------------------
    # SSE reader loop
    # ------------------------------------------------------------------

    async def _sse_reader_loop(self) -> None:
        """Long-running task: read SSE stream, parse events, route responses."""
        startup = self._startup
        client = self._http_client
        try:
            async with aclosing(self._sse_events()) as events:
                if not self._configured_post_url:
                    self._post_url = await self._discover_post_url(events)
                    if startup is not None and not startup.done():
                        startup.set_result(None)
                async for event in events:
                    if event.event == "message" and event.data:
                        self._route_sse_message(event.data)
            raise RuntimeError("SSE stream closed")
        except asyncio.CancelledError:
            # close() detaches its client before cancelling us. If the reader
            # itself was cancelled, it still owns cleanup of the connection.
            if self._http_client is client:
                await self._teardown()
        except Exception as exc:
            if self._http_client is not client:
                return
            if self._startup is startup:
                self._startup = None
            if startup is None or startup.done():
                logger.warning("SSE reader stopped: {}", type(exc).__name__)
            try:
                await self._teardown(reason=exc)
            finally:
                if startup is not None and not startup.done():
                    startup.set_exception(exc)

    def _route_sse_message(self, data: str) -> None:
        """Parse a JSON-RPC message from SSE data and resolve the pending future."""
        try:
            msg = json.loads(data)
        except json.JSONDecodeError:
            logger.warning("SSE: ignoring non-JSON message: {}", data[:200])
            return

        msg_id = msg.get("id")
        if msg_id is not None:
            msg_id = str(msg_id)
            future = self._pending.pop(msg_id, None)
            if future is not None and not future.done():
                if "error" in msg:
                    future.set_exception(RuntimeError(f"JSON-RPC error: {msg['error']}"))
                else:
                    future.set_result(msg.get("result", {}))
            elif future is None:
                logger.warning("SSE: no pending future for id={}", msg_id)
        else:
            # Notification from server (no id) — log for now
            logger.debug("SSE server notification: {}", msg.get("method", "unknown"))

    # ------------------------------------------------------------------
    # JSON-RPC helpers
    # ------------------------------------------------------------------

    async def _json_rpc_call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """Send a JSON-RPC request and await the response via the SSE stream.

        Assigns an incrementing id, creates a Future in ``_pending``, POSTs
        the request, and waits for the SSE reader to resolve the Future.
        """
        client = self._http_client
        if client is None:
            raise RuntimeError("HTTP client not initialized")
        if self._post_url is None:
            raise RuntimeError("post_url must be set before making calls")

        req_id = str(self._next_id)
        self._next_id += 1

        loop = asyncio.get_running_loop()
        future: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[req_id] = future

        try:
            await self._post(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": method,
                    "params": params,
                }
            )
            return await asyncio.wait_for(future, timeout=self._timeout_sec)
        except (Exception, asyncio.CancelledError) as exc:
            # A POST may fail or be cancelled while the reader is also failing.
            # No one else awaits this future, even if it already has an error.
            if not future.cancel() and not future.cancelled():
                future.exception()
            if isinstance(exc, Exception) and self._http_client is client:
                await self._teardown(reason=exc)
            raise
        finally:
            self._pending.pop(req_id, None)

    async def _json_rpc_notify(self, method: str, params: dict[str, Any]) -> None:
        """Send a JSON-RPC notification (no id, no response expected)."""
        await self._post(
            {
                "jsonrpc": "2.0",
                "method": method,
                "params": params,
            }
        )

    async def _teardown(self, reason: Exception | None = None) -> None:
        """Return the transport to a disconnected state and unblock pending RPCs."""
        # Detach this connection before awaiting anything. A subsequent connect
        # owns a different reader, client, endpoint and set of pending requests.
        self._connected = False
        self._post_url = self._configured_post_url
        startup, self._startup = self._startup, None
        reader_task, self._reader_task = self._reader_task, None
        client, self._http_client = self._http_client, None

        error_message = str(reason) if reason is not None else "SSE transport disconnected"
        pending_futures = list(self._pending.values())
        self._pending.clear()

        try:
            if reader_task is not None and reader_task is not asyncio.current_task():
                reader_task.cancel()
                if isinstance(reader_task, asyncio.Task):
                    with suppress(asyncio.CancelledError):
                        await reader_task
            if client is not None:
                await client.aclose()
        finally:
            if startup is not None and not startup.done():
                startup.cancel()
            for future in pending_futures:
                if future.done():
                    continue
                if reason is None:
                    future.cancel()
                else:
                    future.set_exception(RuntimeError(error_message))
