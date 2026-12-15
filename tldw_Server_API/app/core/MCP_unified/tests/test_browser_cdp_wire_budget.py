"""Screenshot limits through the real CDP module and WebSocket client."""

from __future__ import annotations

import json
from base64 import b64encode
from typing import Any

import pytest
import websockets
from websockets.exceptions import PayloadTooBig

from tldw_Server_API.app.core.MCP_unified.browser_cdp.client import (
    CDPBrowserClient,
    CDPClientConfig,
    CDPClientError,
    CDPPageTarget,
)
from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations.browser_cdp_module import (
    BrowserCDPModule,
)


def page(port: int = 9222) -> CDPPageTarget:
    """Use one synthetic target without contacting a browser."""
    return CDPPageTarget("p", "Test", "about:blank", "page", f"ws://127.0.0.1:{port}/devtools/page/p")


def module_for(target: CDPPageTarget, limit: int) -> BrowserCDPModule:
    """Stub only discovery so screenshot calls use the configured wire transport."""

    class Client(CDPBrowserClient):
        async def list_pages(self) -> list[CDPPageTarget]:
            return [target]

    return BrowserCDPModule(
        ModuleConfig(
            name="browser_cdp",
            settings={"debugger_url": "http://127.0.0.1:9222", "screenshot_max_bytes": limit},
        ),
        client_factory=Client,
    )


def screenshot(size: int) -> str:
    return json.dumps({"id": 1, "result": {"data": b64encode(b"p" * size).decode("ascii")}})


@pytest.mark.parametrize(
    "size, limit",
    [
        (1_000_000, 2_000_000),
        (2_000_000, 2_000_000),
        (2_000_001, 2_000_000),
        (2_100_000, 2_000_000),
        (4, 4),
        (5, 4),
        (1_100_000, 4),
    ],
)
async def test_screenshot_wire_budget(monkeypatch: pytest.MonkeyPatch, size: int, limit: int) -> None:
    budgets: list[int] = []

    class Socket:
        async def __aenter__(self) -> Socket:
            return self

        async def __aexit__(self, *args: object) -> None:
            pass

        async def send(self, request: str) -> None:
            assert json.loads(request)["method"] == "Page.captureScreenshot"

        async def recv(self) -> str:
            raw = screenshot(size)
            if len(raw) > budgets[-1]:
                raise PayloadTooBig(len(raw), budgets[-1])
            return raw

    def connect(url: str, **kwargs: Any) -> Socket:
        budgets.append(kwargs.get("max_size", 1 << 20))
        return Socket()

    monkeypatch.setattr(websockets, "connect", connect)
    module = module_for(page(), limit)
    if size <= limit:
        result = await module.execute_tool("browser.screenshot", {})
        assert result["byte_estimate"] == size
    else:
        with pytest.raises(CDPClientError) as caught:
            await module.execute_tool("browser.screenshot", {})
        assert caught.value.reason_code == "payload_too_large"
    encoded = 4 * ((limit + 2) // 3)
    assert encoded < budgets[0] <= encoded + 4096


async def test_other_connections_keep_default_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    budgets: list[int] = []

    def connect(url: str, **kwargs: Any) -> None:
        budgets.append(kwargs.get("max_size", 1 << 20))
        raise OSError("not connected")

    monkeypatch.setattr(websockets, "connect", connect)
    client = CDPBrowserClient(CDPClientConfig(debugger_url=None))
    with pytest.raises(CDPClientError):
        await client.send_command(page(), "Browser.getVersion")
    with pytest.raises(CDPClientError):
        await client.observe_events(page(), enable_methods=[], event_names=set(), window_ms=20, max_events=1)
    assert budgets == [1 << 20, 1 << 20]


@pytest.mark.integration
@pytest.mark.parametrize("size", [1_000_000, 2_100_000])
async def test_screenshot_over_local_websocket(size: int) -> None:
    """Exercise WebSocket close 1009 as delivered by the installed transport."""

    async def peer(socket: Any) -> None:
        await socket.recv()
        await socket.send(screenshot(size))

    async with websockets.serve(peer, "127.0.0.1", 0) as server:
        target = page(server.sockets[0].getsockname()[1])
        module = module_for(target, 2_000_000)
        if size <= 2_000_000:
            result = await module.execute_tool("browser.screenshot", {})
            assert result["byte_estimate"] == size
        else:
            with pytest.raises(CDPClientError) as caught:
                await module.execute_tool("browser.screenshot", {})
            assert caught.value.reason_code == "payload_too_large"
