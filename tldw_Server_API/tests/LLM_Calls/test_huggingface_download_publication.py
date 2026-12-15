"""Exercise model downloads using real HTTPX streams and temporary model directories."""
import asyncio
import gzip
from pathlib import Path

import httpx
import pytest

from tldw_Server_API.app.core.LLM_Calls import huggingface_api as hf


class ResponseBody(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks

    def __aiter__(self):
        return self.chunks


def use_transport(monkeypatch, handler):
    monkeypatch.setattr(
        hf, "create_async_client", lambda **kwargs: httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("head_status", "head_length", "get_length", "payload", "success"),
    [
        (404, 3, 5, b"model", True),   # Error page is the same length as the old model.
        (200, 9, None, b"short", False),
        (200, None, 9, b"short", False),
        (200, None, 2, b"oversize", False),
        (200, None, None, b"unknown", True),
        (200, 8, 5, b"newer", True),  # GET selects a newer representation.
        (200, None, 0, b"unexpected", False),
    ],
)
async def test_model_publication_checks_selected_length(
    tmp_path, monkeypatch, head_status, head_length, get_length, payload, success
):
    destination = tmp_path / "model.gguf"
    destination.write_bytes(b"old")
    progress = []

    async def chunks():
        yield payload

    def handler(request):
        if request.method == "HEAD":
            headers = {} if head_length is None else {"Content-Length": str(head_length)}
            return httpx.Response(head_status, headers=headers)
        headers = {} if get_length is None else {"Content-Length": str(get_length)}
        return httpx.Response(200, headers=headers, stream=ResponseBody(chunks()))

    use_transport(monkeypatch, handler)
    result = await hf.HuggingFaceAPI().download_file(
        "test/models", "model.gguf", destination,
        progress_callback=lambda done, total: progress.append((done, total, destination.read_bytes())),
    )
    assert result == success  # nosec B101
    assert destination.read_bytes() == (payload if success else b"old")  # nosec B101
    assert list(tmp_path.iterdir()) == [destination]  # nosec B101
    for done, total, current in progress:
        if done == total:
            assert success and current == payload  # nosec B101


@pytest.mark.asyncio
async def test_compressed_response_keeps_decoded_model(tmp_path, monkeypatch):
    payload = b"test model weights" * 10
    wire = gzip.compress(payload)
    headers = {"Content-Length": str(len(wire)), "Content-Encoding": "gzip"}
    destination = tmp_path / "model.gguf"
    destination.write_bytes(b"x" * len(wire))

    async def chunks():
        yield wire

    def handler(request):
        if request.method == "HEAD":
            return httpx.Response(200, headers=headers)
        return httpx.Response(200, headers=headers, stream=ResponseBody(chunks()))

    use_transport(monkeypatch, handler)
    assert await hf.download_gguf_model("test/models", destination.name, tmp_path)  # nosec B101
    assert destination.read_bytes() == payload  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [206, 503])
async def test_partial_or_error_response_preserves_the_old_file(tmp_path, monkeypatch, status):
    destination = tmp_path / "model.gguf"
    destination.write_bytes(b"old")

    def handler(request):
        return httpx.Response(405) if request.method == "HEAD" else httpx.Response(status, content=b"new")

    use_transport(monkeypatch, handler)
    assert not await hf.download_gguf_model("test/models", destination.name, tmp_path)  # nosec B101
    assert destination.read_bytes() == b"old"  # nosec B101
    assert list(tmp_path.iterdir()) == [destination]  # nosec B101


@pytest.mark.asyncio
async def test_matching_successful_head_skips_the_transfer(tmp_path, monkeypatch):
    destination = tmp_path / "model.gguf"
    destination.write_bytes(b"cached")
    methods = []

    def handler(request):
        methods.append(request.method)
        return httpx.Response(200, headers={"Content-Length": "6"})

    use_transport(monkeypatch, handler)
    assert await hf.download_gguf_model("test/models", destination.name, tmp_path)  # nosec B101
    assert methods == ["HEAD"]  # nosec B101


@pytest.mark.asyncio
async def test_downloaded_model_retains_default_directory_file_permissions(tmp_path, monkeypatch):
    reference = tmp_path / "reference.gguf"
    reference.write_bytes(b"reference")

    def handler(request):
        return httpx.Response(405) if request.method == "HEAD" else httpx.Response(200, content=b"model")

    use_transport(monkeypatch, handler)
    assert await hf.download_gguf_model("test/models", "new.gguf", tmp_path)  # nosec B101
    assert (tmp_path / "new.gguf").stat().st_mode == reference.stat().st_mode  # nosec B101


@pytest.mark.asyncio
async def test_short_gguf_never_logs_rounded_completion(tmp_path, monkeypatch):
    messages = []
    payload = b"x" * 8192

    async def chunks():
        yield payload

    def handler(request):
        headers = {"Content-Length": str(len(payload) + 1)}
        if request.method == "HEAD":
            return httpx.Response(200, headers=headers)
        return httpx.Response(200, headers=headers, stream=ResponseBody(chunks()))

    use_transport(monkeypatch, handler)
    monkeypatch.setattr(hf.logger, "info", messages.append)
    assert not await hf.download_gguf_model("test/models", "model.gguf", tmp_path)  # nosec B101
    assert any("Downloading model.gguf" in message for message in messages)  # nosec B101
    assert all("100%" not in message for message in messages)  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("other", ["same-stem", "failing-writer", "cancelled-writer"])
async def test_overlapping_transfers_own_their_staging_file(tmp_path, monkeypatch, other):
    first_started = asyncio.Event()
    second_started = asyncio.Event()
    resume_first = asyncio.Event()
    resume_second = asyncio.Event()

    async def body(first):
        yield b"one" if first else b"two"
        (first_started if first else second_started).set()
        await (resume_first if first else resume_second).wait()
        if first and other == "failing-writer":
            raise httpx.ReadError("connection lost during model transfer")
        yield b"-complete"

    def handler(request):
        if request.method == "HEAD":
            return httpx.Response(200)
        first = request.url.path.endswith("/first.gguf")
        return httpx.Response(200, stream=ResponseBody(body(first)))

    use_transport(monkeypatch, handler)
    api = hf.HuggingFaceAPI()
    destination = tmp_path / "model.gguf"
    second_path = destination.with_suffix(".bin") if other == "same-stem" else destination
    destination.write_bytes(b"old")

    async def transfer(source: str, path: Path):
        return await api.download_file("test/models", source, path, chunk_size=3)

    async with asyncio.timeout(10):
        first = asyncio.create_task(transfer("first.gguf", destination))
        await first_started.wait()
        second = asyncio.create_task(transfer("second.gguf", second_path))
        await second_started.wait()
        if other == "cancelled-writer":
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
        else:
            resume_first.set()
            assert await first == (other == "same-stem")  # nosec B101
        assert destination.read_bytes() == (b"one-complete" if other == "same-stem" else b"old")  # nosec B101
        resume_second.set()
        assert await second  # nosec B101
    assert second_path.read_bytes() == b"two-complete"  # nosec B101
    assert set(tmp_path.iterdir()) == {destination, second_path}  # nosec B101
