"""Bound inline chat image processing and run raster operations on the shared CPU pool."""

import asyncio
import base64
import io
from collections.abc import AsyncIterator, Iterator
from threading import Lock
from typing import Any, Optional

from loguru import logger

from tldw_Server_API.app.core.Utils.cpu_bound_handler import get_cpu_thread_pool, run_cpu_bound_thread
from tldw_Server_API.app.core.Utils.image_validation import (
    MAX_IMAGE_PIXELS,
    PIL_AVAILABLE,
    get_max_base64_bytes,
    validate_image_pixel_limit,
    validate_mime_type,
)

if PIL_AVAILABLE:
    from PIL import Image
else:
    logger.warning("PIL not available, image processing will be limited")


CHUNK_SIZE = 1024 * 1024
MAX_IMAGE_DIMENSION = 4096


class _ImageBuffer(io.BytesIO):
    """Limit writes before retaining either a decoded chunk or an encoder's output."""

    def __init__(self, limit: int) -> None:
        super().__init__()
        self._limit = limit

    def write(self, data: Any, /) -> int:
        if self.tell() + memoryview(data).nbytes > self._limit:
            raise ValueError(f"Image too large: exceeds {self._limit} bytes")
        return super().write(data)


def _verify_image(data: bytes) -> None:
    """Reject oversized dimensions before decoding and verify the source container."""
    validate_image_pixel_limit(data)
    with Image.open(io.BytesIO(data)) as image:
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise ValueError(f"Image too large: {image.width * image.height} pixels")
        image.verify()


def _transform_image(
    data: bytes,
    mime_type: str,
    max_size: tuple[int, int] | None,
    max_bytes: int,
) -> bytes:
    """Resize and re-encode a bounded payload on a worker thread."""
    validate_image_pixel_limit(data)
    with io.BytesIO(data) as source, _ImageBuffer(max_bytes) as output:
        image = Image.open(source)
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise ValueError(f"Image too large: {image.width * image.height} pixels")
        with image:
            if max(image.size) > MAX_IMAGE_DIMENSION:
                image.thumbnail((MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION), Image.Resampling.LANCZOS)
            if max_size:
                image.thumbnail(max_size, Image.Resampling.LANCZOS)
            fmt = {"image/png": "PNG", "image/webp": "WEBP"}.get(mime_type, "JPEG")
            if image.mode in ("RGB", "RGBA"):
                image.save(output, format=fmt, optimize=True, quality=85)
            else:
                with image.convert("RGB") as rgb:
                    rgb.save(output, format=fmt, optimize=True, quality=85)
            return output.getvalue()


async def process_image_chunked(
    image_data: bytes,
    mime_type: str,
    max_size: Optional[tuple[int, int]] = None,
) -> AsyncIterator[bytes]:
    """Yield chunks after bounded off-loop transformation, or pass through without Pillow."""
    limit = get_max_base64_bytes()
    if len(image_data) > limit:
        raise ValueError(f"Image too large: exceeds {limit} bytes")
    try:
        if PIL_AVAILABLE:
            image_data = await run_cpu_bound_thread(_transform_image, image_data, mime_type, max_size, limit)
    except Exception as exc:
        raise ValueError(f"Failed to process image payload: {exc}") from exc
    for i in range(0, len(image_data), CHUNK_SIZE):
        yield image_data[i : i + CHUNK_SIZE]
        await asyncio.sleep(0)


def _decoded_chunks(
    encoded: str,
    chunk_size: int,
    *,
    offset: int = 0,
    limit: int | None = None,
) -> Iterator[bytes]:
    """Read complete base64 quartets without first copying the payload or all its whitespace."""
    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")
    remainder = ""
    padded = False
    while offset < len(encoded):
        # The last quartet can contain up to three bytes, including the first excess byte.
        budget = chunk_size if limit is None else min(chunk_size, limit + 1)
        width = 4 * ((budget + 2) // 3)
        part = remainder + "".join(encoded[offset : offset + width].split())
        offset += width
        if padded and part:
            raise ValueError("Invalid base64 data after padding")
        boundary = len(part) // 4 * 4
        remainder = part[boundary:]
        if not boundary:
            continue
        block = part[:boundary]
        decoded = base64.b64decode(block, validate=True)
        padded = block.endswith("=")
        if limit is not None:
            limit -= len(decoded)
            if limit < 0:
                raise ValueError("Image too large: decoded size exceeds limit")
        yield decoded
    if remainder:
        if padded or len(remainder) == 1:
            raise ValueError("Invalid base64 data: incomplete trailing quartet")
        yield base64.b64decode(remainder.ljust(4, "="), validate=True)


async def decode_base64_image_chunked(base64_str: str, chunk_size: int = CHUNK_SIZE) -> AsyncIterator[bytes]:
    """Decode a bare or data URL payload in blocks, tolerating whitespace and missing final padding."""
    offset = base64_str.find(",") + 1 if base64_str.startswith("data:") else 0
    for chunk in _decoded_chunks(base64_str, chunk_size, offset=offset):
        yield chunk
        await asyncio.sleep(0)


async def validate_and_process_image_stream(
    image_stream: AsyncIterator[bytes],
    mime_type: str,
    max_size_bytes: int,
) -> tuple[bool, Optional[bytes], str]:
    """Read an image up to the byte ceiling and verify its contents off the event loop."""
    try:
        with _ImageBuffer(max_size_bytes) as output:
            async for chunk in image_stream:
                output.write(chunk)
            data = output.getvalue()
        if PIL_AVAILABLE:
            try:
                await run_cpu_bound_thread(_verify_image, data)
            except Exception as exc:
                return False, None, f"Invalid image format: {exc}"
        return True, data, ""
    except Exception as exc:
        return False, None, f"Error processing image stream: {exc}"


def _process_payload(url: str, offset: int, mime_type: str, limit: int) -> bytes:
    """Decode, verify and transform one large image within a single worker reservation."""
    with _ImageBuffer(limit) as output:
        for chunk in _decoded_chunks(url, CHUNK_SIZE, offset=offset, limit=limit):
            output.write(chunk)
        data = output.getvalue()
    if not PIL_AVAILABLE:
        return data
    try:
        _verify_image(data)
    except Exception as exc:
        raise ValueError(f"Invalid image format: {exc}") from exc
    return _transform_image(data, mime_type, None, limit)


class StreamingImageProcessor:
    """Share a per-image byte reservation until each submitted worker actually finishes."""

    def __init__(self, max_memory_mb: int = 100):
        self.max_memory = max_memory_mb * 1024 * 1024
        self.current_memory = 0
        self._lock = Lock()

    def _release(self, reserved: int) -> None:
        """Called by the pool on completion or on cancellation before execution."""
        with self._lock:
            self.current_memory -= reserved

    async def process_image_url(
        self,
        image_url: str,
        max_size_bytes: int,
    ) -> tuple[bool, Optional[bytes], Optional[str], str]:
        """Process a data URL without copying the entire encoded payload on the event loop."""
        if not image_url.startswith("data:"):
            return False, None, None, "Not a data URL"
        offset = image_url.find(",") + 1
        if not offset:
            return False, None, None, "Invalid data URL"
        separator = image_url.find(";", 5, offset - 1)
        mime_type = image_url[5 : separator if separator >= 0 else offset - 1].strip().lower()
        if not validate_mime_type(mime_type):
            return False, None, mime_type, f"Unsupported image MIME type: {mime_type}"
        if not 0 < max_size_bytes <= self.max_memory:
            return False, None, None, "Requested image exceeds memory budget"

        for attempt in range(5):
            with self._lock:
                if self.current_memory + max_size_bytes <= self.max_memory:
                    self.current_memory += max_size_bytes
                    break
            if attempt == 4:
                return False, None, None, "Insufficient memory for processing"
            await asyncio.sleep(0.2)

        try:
            try:
                worker = get_cpu_thread_pool().submit(_process_payload, image_url, offset, mime_type, max_size_bytes)
            except Exception:
                self._release(max_size_bytes)
                raise
            # asyncio cancellation may stop waiting without stopping Pillow. The concurrent
            # future knows when the thread has really exited, even if its caller is gone.
            worker.add_done_callback(lambda _: self._release(max_size_bytes))
            data = await asyncio.wrap_future(worker)
            return True, data, mime_type, ""
        except Exception as exc:
            return False, None, mime_type, str(exc)

    async def batch_process_images(
        self, image_urls: list[str], max_size_bytes: int, max_concurrent: int = 3
    ) -> list[tuple[bool, Optional[bytes], Optional[str], str]]:
        """
        Process multiple images concurrently with memory management.

        Args:
            image_urls: List of image data URLs
            max_size_bytes: Maximum size per image
            max_concurrent: Maximum concurrent processing

        Returns:
            List of processing results
        """
        semaphore = asyncio.Semaphore(max_concurrent)

        async def process_with_limit(url: str) -> tuple[bool, Optional[bytes], Optional[str], str]:
            """Process one image URL while respecting the shared concurrency limit."""
            async with semaphore:
                return await self.process_image_url(url, max_size_bytes)

        tasks = [process_with_limit(url) for url in image_urls]
        return await asyncio.gather(*tasks)


# Global processor instance
_image_processor = StreamingImageProcessor()


def get_image_processor() -> StreamingImageProcessor:
    """Get the global image processor instance."""
    return _image_processor
