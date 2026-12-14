"""Storage limits and worker lifetime for large inline images in Chat."""

import asyncio
import base64
import io
import threading

import pytest
from PIL import Image

from tldw_Server_API.app.core.Chat import persistence_service
from tldw_Server_API.app.core.Utils import chunked_image_processor as cip

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


def _image(fmt: str = "PNG", *, compress_level: int = 0) -> bytes:
    """Produce an ordinary RGB fixture, large enough uncompressed for the chat save path."""
    with Image.new("RGB", (200, 200), "red") as image, io.BytesIO() as buf:
        image.save(buf, format=fmt, compress_level=compress_level)
        return buf.getvalue()


def _url(data: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


@pytest.mark.parametrize("pillow", [True, False])
async def test_decode_stops_at_the_first_excess_quartet(monkeypatch, pillow):
    data = _image()
    limit = 100
    processor = cip.StreamingImageProcessor()
    monkeypatch.setattr(cip, "PIL_AVAILABLE", pillow)
    decoded = 0
    decode = base64.b64decode

    def counted(*args, **kwargs):
        nonlocal decoded
        block = decode(*args, **kwargs)
        decoded += len(block)
        return block

    monkeypatch.setattr(base64, "b64decode", counted)
    ok, result, _, error = await processor.process_image_url(_url(data), limit)
    assert not ok and result is None and "too large" in error
    assert decoded <= limit + 3
    assert processor.current_memory == 0


async def test_output_limit_rejects_first_excess_write(monkeypatch):
    """A compressed input can grow when re-encoded for storage."""
    data = _image(compress_level=9)
    processor = cip.StreamingImageProcessor()
    writes = []

    def encode(_image, out, **_kwargs):
        out.write(data)
        writes.append("at limit")
        out.write(b"x")
        writes.append("past limit")

    monkeypatch.setattr(Image.Image, "save", encode)
    ok, result, _, error = await processor.process_image_url(_url(data), len(data))
    assert not ok and result is None and "too large" in error
    assert writes == ["at limit"]
    assert processor.current_memory == 0


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
async def test_exact_input_limit_and_supported_mime(fmt):
    data = _image(fmt)
    mime = f"image/{fmt.lower()}"
    processor = cip.StreamingImageProcessor()
    ok, result, actual, error = await processor.process_image_url(_url(data, mime), len(data))
    assert ok and result and actual == mime, error
    with Image.open(io.BytesIO(result)) as saved:
        assert saved.format == fmt
    assert processor.current_memory == 0


async def test_chat_saves_keep_worker_reservations_through_cancellation(monkeypatch):
    """A paused raster transform cannot delay the next save or the event-loop heartbeat."""
    data = _image()
    content = [{"type": "image_url", "image_url": {"url": _url(data)}}]
    processor = cip.StreamingImageProcessor(max_memory_mb=1)
    monkeypatch.setattr(cip, "get_image_processor", lambda: processor)
    monkeypatch.setattr(persistence_service, "get_max_base64_bytes", lambda: len(data))
    loop = asyncio.get_running_loop()
    entered = asyncio.Queue()
    resume = threading.Event()
    save = Image.Image.save
    timeouts = []

    def paused(*args, **kwargs):
        loop.call_soon_threadsafe(entered.put_nowait, threading.get_ident())
        if not resume.wait(2):
            timeouts.append(True)
        return save(*args, **kwargs)

    monkeypatch.setattr(Image.Image, "save", paused)
    first, second = [
        asyncio.create_task(persistence_service._process_content_for_db_sync(content, str(n))) for n in range(2)
    ]
    try:
        for _ in range(2):
            assert await asyncio.wait_for(entered.get(), 4) != threading.get_ident()
        first.cancel()
        await asyncio.sleep(0)
        first.cancel()
        await asyncio.sleep(0)
        assert not timeouts and processor.current_memory == 2 * len(data)
    finally:
        resume.set()
        cancelled, completed = await asyncio.gather(first, second, return_exceptions=True)
    assert isinstance(cancelled, asyncio.CancelledError)
    assert completed[0] == [] and completed[1][0][1] == "image/png"
    for _ in range(200):
        if processor.current_memory == 0:
            break
        await asyncio.sleep(0.01)
    assert processor.current_memory == 0


async def test_exact_output_limit_and_one_byte_over():
    """A monochrome PNG expands when converted to RGB."""
    with Image.new("1", (200, 200)) as image, io.BytesIO() as buf:
        image.save(buf, format="PNG")
        data = buf.getvalue()
    processor = cip.StreamingImageProcessor()
    _, output, _, _ = await processor.process_image_url(_url(data), 4096)
    assert len(output) > len(data)
    assert (await processor.process_image_url(_url(data), len(output)))[1] == output
    assert (await processor.process_image_url(_url(data), len(output) - 1))[0] is False
    assert processor.current_memory == 0


async def test_import_without_pillow_keeps_only_bounded_passthrough(monkeypatch):
    """Import fresh module copies with the optional raster dependency unavailable."""
    import importlib.util
    import sys

    from tldw_Server_API.app.core.Utils import image_validation

    data = _image()
    monkeypatch.setitem(sys.modules, "PIL", None)
    for module in (image_validation, cip):
        spec = importlib.util.spec_from_file_location(module.__name__, module.__file__)
        fresh = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, module.__name__, fresh)
        spec.loader.exec_module(fresh)
    processor = fresh.StreamingImageProcessor()
    assert (await processor.process_image_url(_url(data), len(data)))[1] == data
    assert (await processor.process_image_url(_url(data), len(data) - 1))[0] is False
    assert processor.current_memory == 0


async def test_submit_failure_releases_reservation(monkeypatch):
    data = _image()

    def unavailable():
        raise RuntimeError("executor unavailable")

    monkeypatch.setattr(cip, "get_cpu_thread_pool", unavailable)
    processor = cip.StreamingImageProcessor()
    assert (await processor.process_image_url(_url(data), len(data)))[0] is False
    assert processor.current_memory == 0


async def test_pixel_limit_failure_releases_reservation(monkeypatch):
    """The same processor can save the source once its exact pixel count is allowed."""
    data = _image()
    processor = cip.StreamingImageProcessor()
    monkeypatch.setattr(cip, "MAX_IMAGE_PIXELS", 200 * 200 - 1)
    ok, _, _, error = await processor.process_image_url(_url(data), len(data))
    assert not ok and "pixels" in error
    assert processor.current_memory == 0
    monkeypatch.setattr(cip, "MAX_IMAGE_PIXELS", 200 * 200)
    assert (await processor.process_image_url(_url(data), len(data)))[0] is True
    assert processor.current_memory == 0


@pytest.mark.parametrize("width", [1, 3, 7, 45])
async def test_wrapped_unpadded_payload_crosses_multiple_chunk_boundaries(width):
    """Whitespace and omitted trailing padding remain supported in the chunk helper."""
    data = _image(compress_level=9)
    encoded = _url(data).split(",", 1)[1].rstrip("=")
    wrapped = "\r\n".join(encoded[n : n + width] for n in range(0, len(encoded), width))
    chunks = [chunk async for chunk in cip.decode_base64_image_chunked(wrapped, chunk_size=width)]
    assert b"".join(chunks) == data
