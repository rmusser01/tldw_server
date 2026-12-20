"""Decode and validate saved chat images for both sync and history reads."""

import io
from typing import Optional

from PIL import Image

from tldw_Server_API.app.core.Utils.image_validation import MAX_IMAGE_PIXELS, validate_image_pixel_limit


class InvalidSavedImage(ValueError):
    """A saved image is incomplete or malformed."""


class SavedImageTooLarge(InvalidSavedImage):
    """A saved image exceeds its byte or pixel budget."""


def _detect_image_mime_type(data: bytes) -> Optional[str]:
    """
    Detect image MIME type from magic bytes.

    Args:
        data: Raw image bytes

    Returns:
        MIME type string if recognized image format, None otherwise
    """
    if not data or len(data) < 12:
        return None

    # Check PNG
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"

    # Check JPEG (multiple signatures)
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"

    # Check GIF
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"

    # Check WebP (RIFF....WEBP)
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"

    # Check BMP
    if data[:2] == b"BM":
        return "image/bmp"

    # Check ICO
    if data[:4] == b"\x00\x00\x01\x00":
        return "image/x-icon"

    return None


def validate_saved_image(data: object, mime: object, *, max_bytes: int) -> bytes:
    """Verify the detected format, size and full image before accepting its bytes."""
    if isinstance(data, memoryview):
        data = data.tobytes()
    if not isinstance(data, bytes) or not isinstance(mime, str) or _detect_image_mime_type(data) != mime:
        raise InvalidSavedImage("A saved chat attachment is incomplete or invalid. Reload after repairing the source message.")
    if len(data) > max_bytes:
        raise SavedImageTooLarge("A saved chat attachment exceeds the image read limit.")
    try:
        validate_image_pixel_limit(data)
        with Image.open(io.BytesIO(data)) as decoded:
            if decoded.width * decoded.height > MAX_IMAGE_PIXELS:
                raise SavedImageTooLarge("A saved chat attachment exceeds the image pixel limit.")
            decoded.verify()
        with Image.open(io.BytesIO(data)) as decoded:
            decoded.load()
    except SavedImageTooLarge:
        raise
    except Image.DecompressionBombError as exc:
        raise SavedImageTooLarge("A saved chat attachment exceeds the image pixel limit.") from exc
    except (OSError, ValueError, SyntaxError) as exc:
        raise InvalidSavedImage("A saved chat attachment is incomplete or invalid.") from exc
    return data
