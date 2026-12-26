"""Bound HTTPX diagnostics before callers handle status or retry a download."""

import asyncio
import gzip
import sys
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import httpx
import pytest

from tldw_Server_API.app.core import http_client as hc

pytestmark = pytest.mark.unit
URL = "http://93.184.216.34/file"


class Body(httpx.SyncByteStream, httpx.AsyncByteStream):
    """Count transport reads and releases independently of HTTPX's content cache."""

    def __init__(self, *chunks: bytes) -> None:
        self.chunks = chunks
        self.reads = 0
        self.closes = 0

    def __iter__(self) -> Iterator[bytes]:
        for chunk in self.chunks:
            self.reads += 1
            yield chunk

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self:
            yield chunk

    def close(self) -> None:
        self.closes += 1

    async def aclose(self) -> None:
        self.close()


@pytest.mark.parametrize("factory", [hc.create_client, hc.create_async_client])
@pytest.mark.parametrize("invalid", [-1, True, 1.5, "64", None, sys.maxsize + 1])
def test_invalid_error_body_cap_fails_during_construction(factory, invalid) -> None:
    with pytest.raises(ValueError, match="error_body_max_bytes"):
        factory(error_body_max_bytes=invalid)


@pytest.mark.asyncio
async def test_default_and_custom_error_caps_are_client_local() -> None:
    body = b"x" * 4096

    def respond(_: httpx.Request) -> httpx.Response:
        return httpx.Response(502, stream=Body(body))

    with hc.create_client(transport=httpx.MockTransport(respond)) as default_client:
        async with hc.create_async_client(
            transport=httpx.MockTransport(respond), error_body_max_bytes=11
        ) as custom_client:
            assert (await custom_client.get(URL)).content == body[:11]
            assert default_client.get(URL).content == body[:2048]


@pytest.mark.parametrize("second", [b"def", b"defghijkl"])
def test_stream_error_prefix_then_lazy_success(second: bytes) -> None:
    error = Body(b"abc", second, b"unread")
    success = Body(b"first", b"second")
    responses = iter([httpx.Response(503, stream=error), httpx.Response(200, stream=success)])
    with hc.create_client(transport=httpx.MockTransport(lambda _: next(responses)), error_body_max_bytes=6) as client:
        with client.stream("GET", URL) as response:
            assert (error.reads, error.closes) == (2, 1)
            with pytest.raises(httpx.HTTPStatusError) as exc:
                response.raise_for_status()
            assert exc.value.response.text == "abcdef"
        with client.stream("GET", URL) as response:
            assert success.reads == 0
            assert b"".join(response.iter_bytes()) == b"firstsecond"
    assert error.closes == success.closes == 1


@pytest.mark.asyncio
async def test_async_stream_error_prefix_then_lazy_success() -> None:
    error = Body(b"abc", b"defghi", b"unread")
    success = Body(b"first", b"second")
    responses = iter([httpx.Response(429, stream=error), httpx.Response(200, stream=success)])
    async with hc.create_async_client(
        transport=httpx.MockTransport(lambda _: next(responses)), error_body_max_bytes=6
    ) as client:
        async with client.stream("GET", URL) as response:
            assert (error.reads, error.closes) == (2, 1)
            assert response.status_code == 429
            assert await response.aread() == b"abcdef"
        async with client.stream("GET", URL) as response:
            assert success.reads == 0
            assert await response.aread() == b"firstsecond"
    assert error.closes == success.closes == 1


def test_download_retries_without_draining_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    error = Body(b"abc", b"def", b"unread")
    responses = iter([httpx.Response(503, stream=error), httpx.Response(200, stream=Body(b"ok"))])
    monkeypatch.setattr(hc, "_decorrelated_jitter_sleep", lambda *_: 0.0)
    with hc.create_client(transport=httpx.MockTransport(lambda _: next(responses)), error_body_max_bytes=6) as client:
        out = hc.download(
            url=URL, dest=tmp_path / "file", client=client, max_bytes_total=2, retry=hc.RetryPolicy(attempts=2)
        )
        assert out.read_bytes() == b"ok"
    assert (error.reads, error.closes) == (0, 1)


def test_unsupported_encoding_is_not_expanded_by_hook() -> None:
    error = Body(b"encoded")
    transport = httpx.MockTransport(lambda _: httpx.Response(400, headers={"Content-Encoding": "zstd"}, stream=error))
    with hc.create_client(transport=transport) as client:
        response = client.get(URL)
        assert response.status_code == 400
        assert response.content == b""
    assert (error.reads, error.closes) == (0, 1)


@pytest.mark.asyncio
async def test_cancelled_error_capture_closes_stream() -> None:
    class Cancelled(Body):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"a"
            raise asyncio.CancelledError

    error = Cancelled()
    transport = httpx.MockTransport(lambda _: httpx.Response(500, stream=error))
    async with hc.create_async_client(transport=transport) as client:
        with pytest.raises(asyncio.CancelledError):
            await client.get(URL)
    assert error.closes == 1


@pytest.mark.parametrize("cached", [False, True])
def test_regular_get_retains_only_bounded_diagnostic(cached: bool) -> None:
    """The automatic read after a response hook must never fetch the remainder."""
    body = b"abcdefghijk"
    response = httpx.Response(400, content=body) if cached else httpx.Response(400, stream=Body(body))
    if cached:
        assert response.text == "abcdefghijk"
    with hc.create_client(transport=httpx.MockTransport(lambda _: response), error_body_max_bytes=6) as client:
        assert client.get(URL).content == b"abcdef"
        assert response.text == "abcdef"


@pytest.mark.asyncio
async def test_gzip_diagnostics_bound_both_wire_and_decoded_bytes() -> None:
    error = Body(gzip.compress(b"x" * 100_000), b"unread")
    transport = httpx.MockTransport(lambda _: httpx.Response(400, headers={"Content-Encoding": "gzip"}, stream=error))
    async with hc.create_async_client(transport=transport, error_body_max_bytes=64) as client:
        response = await client.get(URL)
        assert response.content == b"x" * 64
    assert (error.reads, error.closes) == (1, 1)


def test_status_survives_broken_error_stream() -> None:
    class Broken(Body):
        def __iter__(self) -> Iterator[bytes]:
            yield b"bad"
            raise httpx.ReadError("stream disconnected")

    error = Broken()
    transport = httpx.MockTransport(lambda _: httpx.Response(403, stream=error))
    with hc.create_client(transport=transport) as client:
        response = client.get(URL)
        assert response.status_code == 403
        assert response.text == "bad"
    assert error.closes == 1


def test_download_keeps_terminal_status_if_close_fails(tmp_path: Path) -> None:
    class BrokenClose(Body):
        def close(self) -> None:
            super().close()
            raise httpx.CloseError("disconnect")

    error = BrokenClose(b"unread")
    transport = httpx.MockTransport(lambda _: httpx.Response(404, stream=error))
    with hc.create_client(transport=transport) as client, pytest.raises(hc.DownloadError, match="status 404"):
        hc.download(url=URL, dest=tmp_path / "file", client=client, retry=hc.RetryPolicy(attempts=1))
    assert (error.reads, error.closes) == (0, 1)


def test_zero_cap_skips_body_and_preserves_status() -> None:
    error = Body(b"unread")
    transport = httpx.MockTransport(lambda _: httpx.Response(401, stream=error))
    with hc.create_client(transport=transport, error_body_max_bytes=0) as client:
        response = client.get(URL)
        assert response.status_code == 401
        assert response.content == b""
    assert (error.reads, error.closes) == (0, 1)


def test_small_json_error_remains_readable() -> None:
    error = Body(b"[", b"1]")
    transport = httpx.MockTransport(lambda _: httpx.Response(400, stream=error))
    with hc.create_client(transport=transport) as client, client.stream("GET", URL) as response:
        assert response.json() == [1]
    assert error.closes == 1
