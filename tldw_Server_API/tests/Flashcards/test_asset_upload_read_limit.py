"""Bounded multipart asset reads, before decoding and storage."""

import io
from unittest.mock import Mock

import pytest
from fastapi import HTTPException, UploadFile
from PIL import Image
from starlette.datastructures import Headers

from tldw_Server_API.app.api.v1.endpoints.flashcards import upload_flashcard_asset
from tldw_Server_API.app.core.Utils import image_validation

pytestmark = pytest.mark.asyncio


def _upload(data: bytes, mime: str) -> UploadFile:
    """Supply a real spooled-file interface without a size or Content-Length hint."""
    return UploadFile(io.BytesIO(data), filename="slide.png", headers=Headers({"content-type": mime}))


@pytest.mark.parametrize("limit", [1, 8192, 65536])
async def test_large_image_stops_after_first_excess_byte(limit: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLASHCARD_ASSET_MAX_BYTES", str(limit))
    file = _upload(b"x" * (limit * 3 + 20), "image/png")
    db = Mock()
    parse = Mock(side_effect=AssertionError("oversized upload reached parser"))
    monkeypatch.setattr(image_validation, "validate_image_pixel_limit", parse)
    with pytest.raises(HTTPException) as rejected:
        await upload_flashcard_asset(file, db)
    assert file.file.tell() == limit + 1
    assert rejected.value.status_code == 400
    assert rejected.value.detail == f"Image exceeds max size of {limit} bytes"
    parse.assert_not_called()
    db.flashcard_store.add_flashcard_asset.assert_not_called()


async def test_exact_limit_keeps_image_and_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (3, 2)).save(buffer, format="PNG")
    png = buffer.getvalue()
    monkeypatch.setenv("FLASHCARD_ASSET_MAX_BYTES", str(len(png)))
    db = Mock()
    db.flashcard_store.add_flashcard_asset.return_value = "3fc78bf2-5550-4996-9c60-aef546780028"
    asset = await upload_flashcard_asset(_upload(png, "image/png"), db)
    assert (asset.width, asset.height, asset.byte_size, asset.mime_type) == (3, 2, len(png), "image/png")
    assert asset.reference == f"flashcard-asset://{asset.asset_uuid}"
    db.flashcard_store.add_flashcard_asset.assert_called_once_with(
        image_bytes=png, mime_type="image/png", original_filename="slide.png", width=3, height=2
    )


@pytest.mark.parametrize(
    ("mime", "detail"),
    [
        ("text/plain", "Unsupported image MIME type: text/plain"),
        ("image/png", "Uploaded image failed integrity validation"),
    ],
)
async def test_invalid_upload_keeps_existing_error(mime: str, detail: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLASHCARD_ASSET_MAX_BYTES", "8")
    db = Mock()
    with pytest.raises(HTTPException) as rejected:
        await upload_flashcard_asset(_upload(b"invalid", mime), db)
    assert rejected.value.status_code == 400
    assert rejected.value.detail == detail
    db.flashcard_store.add_flashcard_asset.assert_not_called()
