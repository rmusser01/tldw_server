"""Exercise manual redirects through the shared HTTP adapters without network I/O."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import aiohttp
import httpx
import pytest

from tldw_Server_API.app.core import http_client as hc
from tldw_Server_API.app.core.Security import egress

pytestmark = pytest.mark.unit
ORIGIN = "http://one.example"
START = ORIGIN + "/start"
OTHER = "http://two.example"
ADAPTERS = ["sync", "async", "sse", "aiohttp", "aio-sse", "json", "aio-json"]


class Redirects:
    """Record HTTPX requests and equivalent aiohttp request options."""

    def __init__(self) -> None:
        self.locations: list[tuple[int, str]] = []
        self.seen: list[httpx.Request] = []
        self.denied: str | None = None
        self.pins: dict[str, set[str]] = {}

    def policy(self, url: str, **kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(allowed=url != self.denied, reason="denied", reason_code="blocked", resolved_ips=())

    def respond(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        if self.locations:
            status, location = self.locations.pop(0)
            return httpx.Response(status, headers={"Location": location})
        if request.headers.get("accept") == "text/event-stream":
            return httpx.Response(200, text="data: ok\n\n")
        return httpx.Response(200, json={"ok": True})


async def run_redirect(hops: Redirects, adapter: str, method: str = "POST", **kwargs: Any) -> None:
    options = dict(method=method, url=START, retry=hc.RetryPolicy(attempts=1), **kwargs)
    defaults = {"X-Api-Key": "client-key"}
    cookies = {"ambient": "shared-cookie"}
    if adapter == "sync":
        with httpx.Client(
            transport=httpx.MockTransport(hops.respond),
            headers=defaults,
            cookies=cookies,
            params={"default": "old"},
        ) as client:
            assert hc.fetch(client=client, **options).status_code == 200
            assert client.cookies["ambient"] == "shared-cookie"
        return
    if adapter.startswith("aio"):
        transport = aiohttp.ClientSession(headers=defaults, cookies=cookies)
        transport._tldw_cert_pinning = hops.pins
    else:
        transport = httpx.AsyncClient(
            transport=httpx.MockTransport(hops.respond),
            headers=defaults,
            cookies=cookies,
            params={"default": "old"},
        )
    async with transport as client:
        if adapter.endswith("sse"):
            events = [event.data async for event in hc.astream_sse(client=client, **options)]
            assert events == ["ok"]
        elif adapter.endswith("json"):
            assert await hc.afetch_json(client=client, max_bytes=100, **options) == {"ok": True}
        else:
            assert (await hc.afetch(client=client, **options)).status_code == 200
        if adapter.startswith("aio"):
            assert len(client.cookie_jar) == 1
        else:
            assert client.cookies["ambient"] == "shared-cookie"


@pytest.fixture
def hops(monkeypatch: pytest.MonkeyPatch) -> Redirects:
    redirects = Redirects()
    monkeypatch.setattr(egress, "evaluate_url_policy", redirects.policy)
    monkeypatch.delenv("HTTP_ALLOW_SCHEME_DOWNGRADE", raising=False)

    def request(session: aiohttp.ClientSession, method: str, url: str, **kwargs: Any) -> httpx.Response:
        headers = httpx.Headers(session.headers)
        headers.update(kwargs["headers"])
        if len(session.cookie_jar) or kwargs.get("cookies"):
            headers["cookie"] = "ambient=yes"
        req = httpx.Request(method, url, headers=headers, params=kwargs["params"], json=kwargs.get("json"))
        return redirects.respond(req)

    async def request_io(**kwargs: Any) -> hc._AiohttpResponse:
        response = request(**kwargs)
        raw = SimpleNamespace(status=response.status_code, url=kwargs["url"], headers=response.headers)
        return hc._AiohttpResponse(raw, response.content)

    @asynccontextmanager
    async def stream_io(**kwargs: Any) -> AsyncIterator[Any]:
        response = request(**kwargs)
        raw = SimpleNamespace(status=response.status_code, url=kwargs["url"], headers=response.headers)
        yield raw, response.aiter_bytes()

    monkeypatch.setattr(hc, "_aiohttp_request_io", request_io)
    monkeypatch.setattr(hc, "_aiohttp_stream_io", stream_io)
    return redirects


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize("origin", [OTHER, ORIGIN + ":8080", "https://one.example"])
async def test_crossing_and_return_do_not_restore_origin_state(
    hops: Redirects, adapter: str, origin: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HTTP_ALLOW_SCHEME_DOWNGRADE", "true")
    hops.locations = [(303, origin + "/next?new=1"), (307, ORIGIN + "/return")]
    await run_redirect(
        hops,
        adapter,
        params={"q": "private"},
        headers={
            "Authorization": "Bearer secret",
            "Cookie": "session=value",
            "Content-Type": "application/json",
            "X-Goog-Api-Key": "key",
            "Referer": START + "?secret",
            "Host": "one.example",
        },
        json={"private": True},
    )
    first, second, third = hops.seen
    assert first.content and first.headers["authorization"]
    assert str(second.url) == origin + "/next?new=1"
    assert str(third.url) == ORIGIN + "/return"
    for request in (second, third):
        assert request.method == "GET"
        assert request.content == b""
        assert request.headers["host"] == request.url.netloc.decode()
        assert not {"authorization", "cookie", "x-api-key", "content-type", "x-goog-api-key", "referer"} & set(
            request.headers
        )


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize(
    "status,method,expected",
    [
        (301, "POST", "GET"),
        (302, "POST", "GET"),
        (303, "PUT", "GET"),
        (307, "POST", "POST"),
        (308, "PUT", "PUT"),
    ],
)
async def test_same_origin_preserves_credentials_and_obeys_method(
    hops: Redirects, adapter: str, status: int, method: str, expected: str
) -> None:
    hops.locations = [(status, "/next")]
    await run_redirect(hops, adapter, method, headers={"Authorization": "token"}, json={"a": 1})
    first, second = hops.seen
    assert second.method == expected
    assert second.content == (first.content if expected == method else b"")
    assert second.headers["authorization"] == "token"
    assert "cookie" in second.headers


@pytest.mark.parametrize("adapter", ["sync", "async"])
async def test_refuse_cross_origin_raw_content_replay(hops: Redirects, adapter: str) -> None:
    hops.locations = [(307, OTHER + "/next")]
    with pytest.raises(hc.EgressPolicyError):
        await run_redirect(hops, adapter, "GET", content=b"private")
    assert len(hops.seen) == 1


@pytest.mark.parametrize("adapter", ADAPTERS)
async def test_refuse_cross_origin_body_replay(hops: Redirects, adapter: str) -> None:
    hops.locations = [(307, OTHER + "/next")]
    with pytest.raises(hc.EgressPolicyError):
        await run_redirect(hops, adapter, json={"private": True})
    assert len(hops.seen) == 1


@pytest.mark.parametrize("adapter", ADAPTERS)
async def test_denied_destination_not_requested(hops: Redirects, adapter: str) -> None:
    hops.denied = OTHER + "/denied"
    hops.locations = [(302, hops.denied)]
    with pytest.raises(hc.EgressPolicyError):
        await run_redirect(hops, adapter, "GET")
    assert len(hops.seen) == 1


@pytest.mark.parametrize("adapter", ADAPTERS)
async def test_hop_cap(hops: Redirects, adapter: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hc, "DEFAULT_MAX_REDIRECTS", 1)
    hops.locations = [(302, "/next"), (302, START)]
    with pytest.raises(hc.NetworkError, match="Too many redirects"):
        await run_redirect(hops, adapter, "GET")
    assert len(hops.seen) == 2


@pytest.mark.parametrize("adapter", ADAPTERS)
async def test_https_downgrade_blocked_by_default(hops: Redirects, adapter: str) -> None:
    hops.locations = [(302, "https://one.example/next"), (302, START)]
    with pytest.raises(hc.EgressPolicyError):
        await run_redirect(hops, adapter, "GET")
    assert len(hops.seen) == 2


@pytest.mark.parametrize("adapter", ["sync", "async", "sse", "json"])
async def test_client_defaults_do_not_reappear_after_redirect(hops: Redirects, adapter: str) -> None:
    hops.locations = [(302, OTHER + "/next?new=1")]
    await run_redirect(hops, adapter, "GET", headers={"X-Provider-Token": "value"})
    first, second = hops.seen
    assert first.url.params["default"] == "old"
    assert second.url.query == b"new=1"
    assert "x-provider-token" not in second.headers


@pytest.mark.parametrize("adapter", ["aiohttp", "aio-sse", "aio-json"])
async def test_isolating_ambient_headers_preserves_certificate_pins(
    hops: Redirects, adapter: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    checked: list[str] = []

    def check(host: str, *args: Any, **kwargs: Any) -> None:
        checked.append(host)

    monkeypatch.setattr(hc, "_check_cert_pinning", check)
    hops.pins = {"two.example": {"hash"}}
    hops.locations = [(302, "https://two.example/next")]
    await run_redirect(hops, adapter, "GET")
    assert "two.example" in checked


@pytest.mark.parametrize("adapter", ADAPTERS)
async def test_invalid_location_stops_before_second_request(hops: Redirects, adapter: str) -> None:
    hops.locations = [(302, "http://two.example:bad/next")]
    # HTTPX checks Location while constructing its next_request. Its SSE
    # adapter preserves the original protocol error for provider callers.
    expected = httpx.RemoteProtocolError if adapter == "sse" else hc.NetworkError
    with pytest.raises(expected):
        await run_redirect(hops, adapter, "GET")
    assert len(hops.seen) == 1


@pytest.mark.parametrize("adapter", ["sync", "async"])
@pytest.mark.parametrize(
    "payload", [{"content": b"private"}, {"files": {"file": ("sample", b"private")}}, {"data": {"q": "private"}}]
)
async def test_rewriting_to_get_discards_all_body_inputs_and_explicit_cookies(
    hops: Redirects, adapter: str, payload: dict[str, Any]
) -> None:
    hops.locations = [(302, OTHER + "/next")]
    await run_redirect(hops, adapter, cookies={"request": "value"}, **payload)
    first, second = hops.seen
    assert first.content and "request=value" in first.headers["cookie"]
    assert second.method == "GET"
    assert second.content == b""
    assert "cookie" not in second.headers


@pytest.mark.parametrize("adapter", ["sync", "async"])
async def test_cross_origin_307_get_with_content_refused(hops: Redirects, adapter: str) -> None:
    """Cross-origin 307/308 with raw content= body must be refused on both sync and async."""
    hops.locations = [(307, OTHER + "/target")]
    with pytest.raises(hc.EgressPolicyError):
        await run_redirect(hops, adapter, method="GET", content=b"secret-body")
    assert len(hops.seen) == 1


@pytest.mark.parametrize("adapter", ADAPTERS)
async def test_same_origin_redirect_clears_request_params_per_rfc9110(hops: Redirects, adapter: str) -> None:
    """Query-less same-origin Location must not replay original params= (RFC 9110) or loop on canonicalization."""
    hops.locations = [(301, "/start"), (302, "/dashboard")]
    await run_redirect(hops, adapter, method="GET", params={"code": "one-time", "utm": "1"})
    assert len(hops.seen) == 3
    assert "code=one-time" in str(hops.seen[0].url)
    assert "code=" not in str(hops.seen[1].url)
    assert "utm=" not in str(hops.seen[1].url)
    assert "code=" not in str(hops.seen[2].url)
    assert "utm=" not in str(hops.seen[2].url)
    assert hops.seen[2].url.path == "/dashboard"


@pytest.mark.parametrize("adapter", ADAPTERS)
async def test_see_other_keeps_head(hops: Redirects, adapter: str) -> None:
    hops.locations = [(303, "/next")]
    await run_redirect(hops, adapter, "HEAD")
    assert [request.method for request in hops.seen] == ["HEAD", "HEAD"]
