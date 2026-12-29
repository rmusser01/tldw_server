"""HTTPX phase budgets must survive streaming, downloads and address fallback."""

import asyncio
import contextlib

import httpx
import pytest

from tldw_Server_API.app.core import http_client as hc
from tldw_Server_API.app.core.exceptions import NetworkError

pytestmark = pytest.mark.unit
_URL = "http://93.184.216.34/file"
_CLIENT = httpx.Timeout(connect=13, read=14, write=15, pool=16)
_OVERRIDE = httpx.Timeout(connect=1, read=2, write=None, pool=4)
_RETRY = hc.RetryPolicy(attempts=1)


@pytest.fixture(params=[None, _CLIENT], ids=["defaults", "custom"])
def client_options(request):
    return {} if request.param is None else {"timeout": request.param}


@pytest.fixture(params=[None, 3.0, _OVERRIDE], ids=["inherit", "numeric", "phases"])
def options(request):
    return {} if request.param is None else {"timeout": request.param}


@pytest.fixture
def recording():
    seen = []

    def respond(request):
        seen.append(request.extensions["timeout"])
        return httpx.Response(200, content=b"data: hello\n\n")

    return seen, httpx.MockTransport(respond)


def _expected(client_options, options):
    defaults = httpx.Timeout(
        connect=hc.DEFAULT_CONNECT_TIMEOUT,
        read=hc.DEFAULT_READ_TIMEOUT,
        write=hc.DEFAULT_WRITE_TIMEOUT,
        pool=hc.DEFAULT_POOL_TIMEOUT,
    )
    return httpx.Timeout(options.get("timeout", client_options.get("timeout", defaults))).as_dict()


def test_sync_request_limits(tmp_path, recording, client_options, options):
    seen, transport = recording
    expected = _expected(client_options, options)
    with hc.create_client(transport=transport, **client_options) as client:
        for method in ("GET", "POST"):
            hc.fetch(method=method, url=_URL, client=client, retry=_RETRY, **options)
            with hc.stream_response(method=method, url=_URL, client=client, **options) as response:
                assert response.read() == b"data: hello\n\n"
        with hc.stream_response(method="GET", url=_URL, client=client, timeout=options.get("timeout")) as response:
            assert response.status_code == 200
        target = hc.download(url=_URL, dest=tmp_path / "sync", client=client, retry=_RETRY, **options)
        assert target.read_bytes() == b"data: hello\n\n"
    assert seen == [expected] * 6


@pytest.mark.asyncio
async def test_async_request_limits(recording, client_options, options):
    seen, transport = recording
    async with hc.create_async_client(transport=transport, **client_options) as client:
        args = dict(url=_URL, client=client, retry=_RETRY, **options)
        for method in ("GET", "POST"):
            await hc.afetch(method=method, **args)
            assert b"".join([chunk async for chunk in hc.astream_bytes(method=method, **args)]) == b"data: hello\n\n"
        assert [item.data async for item in hc.astream_sse(**args)] == ["hello"]
    assert seen == [_expected(client_options, options)] * 5


@pytest.mark.asyncio
async def test_async_download_preserves_borrowed_limits(monkeypatch, tmp_path, recording, options):
    seen, transport = recording
    with httpx.Client(transport=transport, timeout=8.0) as worker:
        monkeypatch.setattr(hc, "_get_httpx_client", lambda **kwargs: worker)
        async with httpx.AsyncClient(timeout=_CLIENT) as borrowed:
            path = await hc.adownload(url=_URL, dest=tmp_path / "async", client=borrowed, retry=_RETRY, **options)
            assert not borrowed.is_closed
    assert path.read_bytes() == b"data: hello\n\n"
    assert seen == [_expected({"timeout": _CLIENT}, options)]


@pytest.mark.asyncio
async def test_stream_fallback_caps_only_connect():
    seen = []

    def respond(request):
        seen.append(request.extensions["timeout"])
        if len(seen) == 1:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, content=b"ok")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), timeout=_CLIENT) as client:
        async with hc._httpx_stream_io(
            client=client,
            method="GET",
            url="https://dual.example/file",
            accepted_resolved_ips=("93.184.216.34", "93.184.216.35"),
        ) as (_, body):
            assert [chunk async for chunk in body] == [b"ok"]
    limits = _CLIENT.as_dict()
    assert seen == [dict(limits, connect=min(hc.DEFAULT_CONNECT_TIMEOUT, _CLIENT.connect)), limits]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [httpx.PoolTimeout, httpx.ReadTimeout])
async def test_stream_timeout_before_headers_obeys_retry_limit(failure):
    seen = []

    def respond(request):
        seen.append(request.extensions["timeout"])
        raise failure("unavailable", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), timeout=_CLIENT) as client:
        async with asyncio.timeout(3):
            retry = hc.RetryPolicy(attempts=2, backoff_base_ms=1)
            with pytest.raises(NetworkError, match=failure.__name__) as caught:
                async for _ in hc.astream_bytes(url=_URL, method="GET", client=client, retry=retry):
                    pytest.fail("no body was available")
    assert isinstance(caught.value.__cause__, failure)
    assert seen == [_CLIENT.as_dict()] * 2


@pytest.mark.asyncio
@pytest.mark.parametrize("saturated", [False, True], ids=["response_headers", "pool"])
async def test_inherited_limits_bound_real_waits(saturated):
    """One loopback peer withholds headers or the remaining body of a held slot."""
    finished = asyncio.Event()

    async def peer(reader, writer):
        try:
            await reader.readuntil(b"\r\n\r\n")
            if saturated:
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\n")
                await writer.drain()
            await reader.read()
        finally:
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()
            finished.set()

    async with asyncio.timeout(3), await asyncio.start_server(peer, "127.0.0.1", 0) as server:
        url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/"
        limits = httpx.Limits(max_connections=1)
        timeout = httpx.Timeout(1, read=1 if saturated else 0.07, pool=0.07)
        async with httpx.AsyncClient(limits=limits, timeout=timeout, trust_env=False) as client:

            async def attempt():
                async with hc._httpx_stream_io(client=client, method="GET", url=url):
                    pytest.fail("unexpected stream")

            if saturated:
                async with client.stream("GET", url):
                    with pytest.raises(httpx.PoolTimeout):
                        await attempt()
            else:
                with pytest.raises(httpx.ReadTimeout):
                    await attempt()
        await finished.wait()


@pytest.mark.asyncio
async def test_cancel_before_stream_headers_releases_transport_without_retry():
    entered = asyncio.Event()
    released = asyncio.Event()
    attempts = []

    async def pending(request):
        attempts.append(request.extensions["timeout"])
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            released.set()

    async with httpx.AsyncClient(transport=httpx.MockTransport(pending), timeout=_CLIENT) as client:
        async with asyncio.timeout(3):
            stream = hc.astream_bytes(method="GET", url=_URL, client=client, retry=hc.RetryPolicy(attempts=2))
            first = asyncio.create_task(stream.__anext__())
            await entered.wait()
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            assert released.is_set()
            assert not client.is_closed
    assert attempts == [_CLIENT.as_dict()]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["bytes", "sse"])
@pytest.mark.parametrize(
    ("client_timeout", "request_timeout"),
    [
        (httpx.Timeout(0.03), None),
        (httpx.Timeout(10.0), httpx.Timeout(0.03)),
    ],
    ids=["inherited_client_timeout", "explicit_request_override"],
)
async def test_async_stream_body_inherits_client_timeout(mode, client_timeout, request_timeout):
    """Post-header body iteration honors client.timeout when request timeout is omitted."""

    class StalledBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            await asyncio.Event().wait()
            yield b""

    def respond(_request):
        return httpx.Response(200, stream=StalledBody())

    async with hc.create_async_client(transport=httpx.MockTransport(respond), timeout=client_timeout) as client:
        args = dict(url=_URL, client=client, retry=_RETRY)
        if request_timeout is not None:
            args["timeout"] = request_timeout
        async with asyncio.timeout(2):
            with pytest.raises(NetworkError, match="StreamTimeout:first_byte"):
                if mode == "bytes":
                    async for _ in hc.astream_bytes(method="GET", **args):
                        pytest.fail("stalled stream should time out")
                else:
                    async for _ in hc.astream_sse(**args):
                        pytest.fail("stalled SSE stream should time out")
