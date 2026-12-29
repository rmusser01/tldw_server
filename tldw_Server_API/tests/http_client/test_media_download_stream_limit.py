"""Media byte limits and cleanup through the shared HTTPX transport."""

import asyncio
import gzip
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.Ingestion_Media_Processing import download_utils as downloads

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]
_URL = "https://example.com/resource"
_CHUNK = 64 * 1024


class Body(httpx.AsyncByteStream):
    """An upstream response that exposes reads and transport ownership."""

    def __init__(self, chunk: bytes, count: int = 1) -> None:
        self.chunk = chunk
        self.count = count
        self.reads = 0
        self.closes = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for _ in range(self.count):
            self.reads += 1
            yield self.chunk

    async def aclose(self) -> None:
        self.closes += 1


@pytest.fixture(autouse=True)
def production_download(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use mock HTTPX I/O with the real downloader, including its policy checks."""
    monkeypatch.setenv("EGRESS_ALLOWLIST", "example.com")
    monkeypatch.setattr(downloads, "is_test_mode", lambda: False)


@pytest.mark.parametrize(("length", "expected_reads"), [("999999", 0), (None, 2), ("1", 2), ("bogus", 2)])
async def test_transfer_stops_at_header_or_first_overflow(
    tmp_path: Path,
    length: str | None,
    expected_reads: int,
) -> None:
    body = Body(b"x" * _CHUNK, count=16)
    headers = {"Content-Type": "application/pdf"}
    if length is not None:
        headers["Content-Length"] = length

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.extensions["timeout"]["read"] == 60.0
        return httpx.Response(200, headers=headers, stream=body)

    async with http_client.create_async_client(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(ValueError, match="exceeds maximum allowed size"):
            await downloads.download_url_async(client, _URL, tmp_path, {".pdf"}, max_bytes=_CHUNK)
        assert not client.is_closed
    assert body.reads == expected_reads
    assert body.closes == 1
    assert not list(tmp_path.iterdir())


async def test_media_limit_is_inferred_before_opening_response_body(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(downloads.DEFAULT_MEDIA_TYPE_CONFIG, "pdf", {"max_size_mb": 1})
    body = Body(b"ignored")
    headers = {"Content-Disposition": 'attachment; filename="book.pdf"', "Content-Length": "1048577"}
    transport = httpx.MockTransport(lambda _: httpx.Response(200, headers=headers, stream=body))
    async with http_client.create_async_client(transport=transport) as client:
        with pytest.raises(ValueError, match="1048576 bytes"):
            await downloads.download_url_async(client, _URL, tmp_path, {".pdf"}, max_bytes=2 * 1024 * 1024)
    assert (body.reads, body.closes) == (0, 1)
    assert not list(tmp_path.iterdir())


async def test_decoded_limit_and_owned_client_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    compressed = gzip.compress(b"x" * 4096)
    body = Body(compressed)
    headers = {"Content-Encoding": "gzip", "Content-Length": str(len(compressed))}
    transport = httpx.MockTransport(lambda _: httpx.Response(200, headers=headers, stream=body))
    owned = http_client.create_async_client(transport=transport)
    monkeypatch.setattr(downloads, "_create_async_client", lambda **_kwargs: owned)
    with pytest.raises(ValueError, match="exceeds maximum allowed size"):
        await downloads.download_url_async(None, _URL, tmp_path, max_bytes=128)
    assert owned.is_closed
    assert body.closes == 1
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("headers", "name"),
    [
        ({"Content-Type": "application/json; charset=utf-8"}, "resource.json"),
        ({"Content-Disposition": 'attachment; filename="my notes.txt"'}, "my_notes.txt"),
        ({}, "resource.pdf"),
    ],
)
async def test_retry_then_redirect_preserves_inference_and_does_not_drain_other_bodies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    headers: dict[str, str],
    name: str,
) -> None:
    monkeypatch.setattr(http_client, "_decorrelated_jitter_sleep", lambda *_args: 0.0)
    bodies = [Body(b"try again"), Body(b"redirect"), Body(b"ok", count=4)]
    seen = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if len(seen) == 1:
            return httpx.Response(503, stream=bodies[0])
        if len(seen) == 2:
            return httpx.Response(302, headers={"Location": "/final.pdf"}, stream=bodies[1])
        return httpx.Response(200, headers=headers, stream=bodies[2])

    async with http_client.create_async_client(transport=httpx.MockTransport(handle)) as client:
        path = await downloads.download_url_async(client, _URL, tmp_path, {Path(name).suffix}, max_bytes=8)
    assert seen == ["/resource", "/resource", "/final.pdf"]
    assert path.name == name
    assert path.read_bytes() == b"ok" * 4
    assert [(body.reads, body.closes) for body in bodies] == [(0, 1), (0, 1), (4, 1)]


async def test_redirect_disabled_rejects_status_without_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    body = Body(b"redirect")
    transport = httpx.MockTransport(lambda _: httpx.Response(302, headers={"Location": "/elsewhere"}, stream=body))
    async with http_client.create_async_client(transport=transport) as client:
        with pytest.raises(httpx.HTTPStatusError) as raised:
            await downloads.download_url_async(client, _URL, tmp_path, allow_redirects=False)
    assert raised.value.response.status_code == 302
    assert (body.reads, body.closes) == (0, 1)
    assert not list(tmp_path.iterdir())


async def test_cancellation_closes_stream_and_removes_only_the_partial_file(tmp_path: Path) -> None:
    started = asyncio.Event()

    class PausedBody(Body):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield self.chunk
            started.set()
            await asyncio.Event().wait()

    body = PausedBody(b"x" * _CHUNK)
    existing = tmp_path / "resource"
    existing.write_bytes(b"earlier")
    transport = httpx.MockTransport(lambda _: httpx.Response(200, stream=body))
    async with http_client.create_async_client(transport=transport) as client:
        task = asyncio.create_task(downloads.download_url_async(client, _URL, tmp_path))
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            assert (tmp_path / "resource_1").exists()
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    assert body.closes == 1
    assert list(tmp_path.iterdir()) == [existing]
    assert existing.read_bytes() == b"earlier"


async def test_failed_transfer_removes_only_partial_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)

    class FailingBody(Body):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield self.chunk
            raise httpx.ReadTimeout("fixture interrupted")

    attempts = []

    def handle(request: httpx.Request) -> httpx.Response:
        body = FailingBody(b"x" * _CHUNK)
        attempts.append(body)
        return httpx.Response(200, stream=body)

    monkeypatch.setattr(http_client, "_decorrelated_jitter_sleep", lambda *_args: 0.0)
    transport = httpx.MockTransport(handle)
    async with http_client.create_async_client(transport=transport) as client:
        with pytest.raises(http_client.NetworkError) as failure:
            await downloads.download_url_async(client, _URL, tmp_path)
    assert failure.value.classification == "timeout"
    assert len(attempts) == http_client.RetryPolicy().attempts
    assert all(body.closes == 1 for body in attempts)
    assert not list(tmp_path.iterdir())


async def test_tiny_cap_does_not_wait_for_a_full_io_buffer(tmp_path: Path) -> None:
    body = Body(b"abc", count=200)
    transport = httpx.MockTransport(lambda _: httpx.Response(200, stream=body))
    async with http_client.create_async_client(transport=transport) as client:
        with pytest.raises(ValueError, match="5 bytes"):
            await downloads.download_url_async(client, _URL, tmp_path, max_bytes=5)
    assert (body.reads, body.closes) == (2, 1)
    assert not list(tmp_path.iterdir())


async def test_retry_restarts_from_a_clean_file_after_interrupted_stream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(http_client, "_decorrelated_jitter_sleep", lambda *_args: 0.0)

    class Interrupted(Body):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield self.chunk
            raise httpx.ReadTimeout("interrupted")

    first, second = Interrupted(b"x" * _CHUNK), Body(b"recovered")
    calls = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        assert not list(tmp_path.iterdir())
        return httpx.Response(200, stream=first if len(calls) == 1 else second)

    async with http_client.create_async_client(transport=httpx.MockTransport(handle)) as client:
        path = await downloads.download_url_async(client, _URL, tmp_path)
    assert calls == ["/resource", "/resource"]
    assert path.name == "resource"
    assert path.read_bytes() == b"recovered"
    assert (first.closes, second.closes) == (1, 1)


async def test_response_consumer_rejects_incompatible_controls() -> None:
    async def consume(response: http_client.AsyncResponseLike) -> None:
        pytest.fail("No HTTP I/O expected")

    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: pytest.fail("No network expected"))) as client:
        with pytest.raises(ValueError, match="consume_response"):
            await http_client.afetch(method="POST", url=_URL, client=client, consume_response=consume)
        with pytest.raises(ValueError, match="consume_response"):
            await http_client.afetch(
                method="GET", url=_URL, client=client, max_response_bytes=128, consume_response=consume
            )


@pytest.mark.parametrize(("declared", "reads", "valid"), [("50", 0, False), ("2", 2, False), ("3", 1, True)])
async def test_explicit_aiohttp_session_preserves_streaming_limits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    declared: str,
    reads: int,
    valid: bool,
) -> None:
    pytest.importorskip("aiohttp")
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    received = []
    closed = []

    async def chunks(size: int) -> AsyncIterator[bytes]:
        assert 0 < size <= 6
        for _ in range(1 if valid else 8):
            received.append(b"abc")
            yield b"abc"

    @asynccontextmanager
    async def request(method, url, **kwargs):
        assert method == "GET"
        assert kwargs["allow_redirects"] is False
        try:
            yield SimpleNamespace(
                url=url,
                status=200,
                headers={"content-length": declared, "content-type": "text/plain"},
                content=SimpleNamespace(iter_chunked=chunks),
                release=lambda: None,
            )
        finally:
            closed.append(url)

    client = SimpleNamespace(request=request)
    monkeypatch.setattr(http_client, "_is_aiohttp_client", lambda candidate: candidate is client)
    if valid:
        path = await downloads.download_url_async(client, _URL, tmp_path, {".txt"}, max_bytes=5)
        assert path.read_bytes() == b"abc"
    else:
        with pytest.raises(ValueError, match="exceeds maximum allowed size"):
            await downloads.download_url_async(client, _URL, tmp_path, {".txt"}, max_bytes=5)
        assert not list(tmp_path.iterdir())
    assert len(received) == reads
    assert len(closed) == 1


async def test_streamed_redirect_is_checked_before_following(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.Security import egress

    monkeypatch.setenv("WORKFLOWS_EGRESS_BLOCK_PRIVATE", "true")
    monkeypatch.setenv("WORKFLOWS_EGRESS_ALLOWLIST", "example.com,127.0.0.1")
    monkeypatch.setattr(egress, "_resolve_host_ips", lambda _host: ["93.184.216.34"])
    body = Body(b"never read")
    seen = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.host, request.headers["host"], request.extensions["sni_hostname"]))
        return httpx.Response(302, headers={"Location": "http://127.0.0.1/private"}, stream=body)

    async with http_client.create_async_client(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(http_client.EgressPolicyError):
            await downloads.download_url_async(client, _URL, tmp_path)
    assert seen == [("93.184.216.34", "example.com", "example.com")]
    assert (body.reads, body.closes) == (0, 1)
    assert not list(tmp_path.iterdir())


async def test_unset_stream_hooks_are_omitted_for_legacy_transports() -> None:
    """Adapters without optional stream controls still receive the explicit body limit."""
    assert http_client._response_options(128, None, None) == {"max_response_bytes": 128}

    async def consume(response: http_client.AsyncResponseLike) -> None:
        pass

    assert http_client._response_options(None, None, consume) == {
        "max_response_bytes": None,
        "consume_response": consume,
    }


async def test_aiohttp_mid_stream_timeout_is_retried_and_classified(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("aiohttp")
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(http_client, "_decorrelated_jitter_sleep", lambda *_args: 0.0)
    attempts = 0

    async def timeout_chunks(size: int) -> AsyncIterator[bytes]:
        yield b"part"
        raise TimeoutError("aiohttp total timeout")

    @asynccontextmanager
    async def request(method, url, **kwargs):
        nonlocal attempts
        attempts += 1
        yield SimpleNamespace(
            url=url,
            status=200,
            headers={"content-type": "text/plain"},
            content=SimpleNamespace(iter_chunked=timeout_chunks),
            release=lambda: None,
        )

    client = SimpleNamespace(request=request)
    monkeypatch.setattr(http_client, "_is_aiohttp_client", lambda candidate: candidate is client)
    with pytest.raises(http_client.NetworkError) as failure:
        await downloads.download_url_async(client, _URL, tmp_path, {".txt"})
    assert failure.value.classification == "timeout"
    assert attempts == http_client.RetryPolicy().attempts
    assert not list(tmp_path.iterdir())


async def test_aiohttp_redirect_with_allow_redirects_false_does_not_read_released_response(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("aiohttp")
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    iter_called = False

    async def should_not_iterate(size: int) -> AsyncIterator[bytes]:
        nonlocal iter_called
        iter_called = True
        yield b"redirect body"

    @asynccontextmanager
    async def request(method, url, **kwargs):
        yield SimpleNamespace(
            url=url,
            status=302,
            headers={"Location": "https://example.com/other"},
            content=SimpleNamespace(iter_chunked=should_not_iterate),
            release=lambda: None,
        )

    client = SimpleNamespace(request=request)
    monkeypatch.setattr(http_client, "_is_aiohttp_client", lambda candidate: candidate is client)
    with pytest.raises(downloads.DownloadError, match="302"):
        await downloads.download_url_async(client, _URL, tmp_path, allow_redirects=False)
    assert not iter_called
    assert not list(tmp_path.iterdir())


async def test_gzip_compression_bomb_stops_with_bounded_decompression(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 2 MiB gzip bomb in a single <64 KiB wire read must stop after <= max_bytes+1 decoded bytes."""
    import tracemalloc

    bomb = gzip.compress(b"\x00" * (2 * 1024 * 1024))
    assert len(bomb) < 65536
    body = Body(bomb)
    headers = {"Content-Encoding": "gzip", "Content-Length": str(len(bomb))}
    transport = httpx.MockTransport(lambda _: httpx.Response(200, headers=headers, stream=body))
    tracemalloc.start()
    try:
        async with http_client.create_async_client(transport=transport) as client:
            with pytest.raises(ValueError, match="exceeds maximum allowed size"):
                await downloads.download_url_async(client, _URL, tmp_path, max_bytes=128)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # Peak allocation stays far below the 2 MiB uncompressed payload.
    assert peak < 512 * 1024
    assert body.closes == 1
    assert not list(tmp_path.iterdir())


async def test_response_consumer_preserves_explicit_exception_cause() -> None:
    """Non-retryable consume_response errors must retain their explicit __cause__ chain."""
    root = OSError("disk full")

    async def consume(_response: http_client.AsyncResponseLike) -> None:
        raise ValueError("consumer failed") from root

    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=b"ok"))
    async with http_client.create_async_client(transport=transport) as client:
        with pytest.raises(ValueError, match="consumer failed") as exc_info:
            await http_client.afetch(method="GET", url=_URL, client=client, consume_response=consume)
    assert exc_info.value.__cause__ is root


async def test_aiohttp_teardown_error_after_consume_does_not_orphan_partial_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transport teardown failure after consume_response commits must unlink the file before retry/exit."""
    pytest.importorskip("aiohttp")
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(http_client, "_decorrelated_jitter_sleep", lambda *_args: 0.0)
    attempts = 0

    async def one_chunk(size: int) -> AsyncIterator[bytes]:
        yield b"payload"

    @asynccontextmanager
    async def request(method, url, **kwargs):
        nonlocal attempts
        attempts += 1
        assert kwargs.get("auto_decompress") is False
        yield SimpleNamespace(
            url=url,
            status=200,
            headers={"content-type": "text/plain"},
            content=SimpleNamespace(iter_chunked=one_chunk),
            release=lambda: None,
        )
        if attempts == 1:
            raise TimeoutError("teardown failed on attempt 1")

    client = SimpleNamespace(request=request)
    monkeypatch.setattr(http_client, "_is_aiohttp_client", lambda candidate: candidate is client)
    path = await downloads.download_url_async(client, _URL, tmp_path, {".txt"})
    assert attempts == 2
    assert path.name == "resource.txt"
    assert [p.name for p in tmp_path.iterdir()] == ["resource.txt"]
    assert path.read_bytes() == b"payload"
