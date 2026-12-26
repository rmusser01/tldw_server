"""Check current policy against the complete cached fetch path."""

from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations import web_fetch_module as wfm
from tldw_Server_API.app.core.MCP_unified.modules.implementations.web_cache import ResponseCache, make_cache_key
from tldw_Server_API.app.core.MCP_unified.modules.implementations.web_fetch_module import (
    WebFetchModule,
    WebFetchResponse,
)
from tldw_Server_API.app.core.MCP_unified.protocol import RequestContext


class _FetchClient:
    def __init__(self, urls: list[str]) -> None:
        self.redirects = dict(zip(urls[:-1], urls[1:], strict=True))
        self.calls: list[str] = []

    async def fetch(self, url: str, **kwargs: Any) -> WebFetchResponse:
        self.calls.append(url)
        target = self.redirects.get(url)
        return WebFetchResponse(
            final_url=url,
            status_code=302 if target else 200,
            content_type="text/plain",
            body=b"" if target else b"fresh result",
            truncated=False,
            location=target,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("denied_hop", [0, 1, 2])
async def test_cached_redirect_rechecks_every_hop(monkeypatch: pytest.MonkeyPatch, denied_hop: int) -> None:
    urls = ["https://example.com/start", "https://example.org/middle", "https://example.net/end"]
    client = _FetchClient(urls)
    denied: str | None = None
    checked: list[tuple[str, bool]] = []

    async def decide(url: str, **kwargs: Any) -> Any:
        checked.append((url, kwargs["respect_robots"]))
        return SimpleNamespace(allowed=url != denied, reason="robots")

    monkeypatch.setattr(wfm, "decide_web_outbound_policy", decide)
    module = WebFetchModule(ModuleConfig(name="WebFetch"), client=client, response_cache=ResponseCache())
    args = {"url": urls[0], "respect_robots": True}
    first = await module.execute_tool("web.fetch", args)
    assert first["ok"] is True
    checked.clear()
    context = RequestContext(request_id="r2", metadata={"profile_id": "current"})
    hit = await module.execute_tool("web.fetch", args, context)
    assert hit["cached"] is True
    assert hit["eval"]["profile_id"] == "current"
    assert hit.keys() == first.keys()
    assert checked == [(url, True) for url in urls]

    denied = urls[denied_hop]
    checked.clear()
    blocked = await module.execute_tool("web.fetch", args)
    assert blocked["reason_code"] == "outbound_policy_denied"
    assert "content" not in blocked
    assert checked == [(url, True) for url in urls[: denied_hop + 1]]
    assert client.calls == urls


@pytest.mark.asyncio
async def test_legacy_cache_without_redirect_history_is_refetched(monkeypatch: pytest.MonkeyPatch) -> None:
    url = "https://example.com/start"
    cache = ResponseCache()
    cache.put(make_cache_key(url, "text", 1024, False), {"content": "old", "final_url": "https://example.org/end"})

    async def allow(url: str, **kwargs: Any) -> Any:
        return SimpleNamespace(allowed=True)

    monkeypatch.setattr(wfm, "decide_web_outbound_policy", allow)
    client = _FetchClient([url])
    module = WebFetchModule(ModuleConfig(name="WebFetch"), client=client, response_cache=cache)
    result = await module.execute_tool("web.fetch", {"url": url, "format": "text", "max_bytes": 1024})
    assert result["cached"] is False
    assert result["content"] == "fresh result"
