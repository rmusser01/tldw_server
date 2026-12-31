"""Shared original PDF behavior across document routes and navigation."""

import sys
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints.media import document_figures, document_outline, navigation
from tldw_Server_API.app.core import Storage

pytestmark = pytest.mark.asyncio
_LIMIT = 500 * 1024 * 1024


@pytest.fixture(params=[document_outline, document_figures, navigation], ids=["outline", "figures", "navigation"])
def reader(request, monkeypatch):
    """Expose each consumer with the same original, database and storage."""
    module = request.param
    db = Mock()
    media = {"type": "document"}
    db.get_media_status_by_id.return_value = media
    db.get_media_file.return_value = {"storage_path": "paper.PDF", "mime_type": "application/pdf"}
    storage = AsyncMock()
    storage.exists.return_value = True
    storage.get_size.return_value = _LIMIT
    monkeypatch.setattr(Storage, "get_storage_backend", lambda: storage)

    async def read():
        if module is navigation:
            return await navigation._extract_pdf_outline_nodes(7, db, media)
        user = SimpleNamespace(id=3)
        if module is document_outline:
            response = await document_outline.get_document_outline(media_id=7, db=db, current_user=user)
            return response.entries
        response = await document_figures.get_document_figures(media_id=7, min_size=50, db=db, current_user=user)
        return response.figures

    return SimpleNamespace(read=read, db=db, storage=storage, module=module)


@pytest.mark.parametrize("path,mime", [("paper.PDF", None), ("opaque", "Application/PDF")])
async def test_parse_pdf_at_exact_limit(reader, path, mime):
    pymupdf = pytest.importorskip("pymupdf")
    with pymupdf.open() as doc:
        page = doc.new_page()
        doc.set_toc([[1, "Chapter", 1]])
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, 80, 80), False)
        pixmap.clear_with(100)
        page.insert_image(pymupdf.Rect(0, 0, 80, 80), pixmap=pixmap)
        handle = BytesIO(doc.tobytes())
    reader.db.get_media_file.return_value = {"storage_path": path, "mime_type": mime}
    reader.storage.retrieve.return_value = handle

    assert len(await reader.read()) == 1  # nosec B101
    assert handle.closed  # nosec B101
    reader.storage.retrieve.assert_awaited_once_with(path)


@pytest.mark.parametrize("stage", ["get_size", "retrieve"])
async def test_disappearing_original_is_empty(reader, stage, monkeypatch):
    monkeypatch.setitem(sys.modules, "pymupdf", Mock())
    getattr(reader.storage, stage).side_effect = FileNotFoundError
    assert await reader.read() == []  # nosec B101


async def test_non_pdf_skips_storage(reader, monkeypatch):
    monkeypatch.setitem(sys.modules, "pymupdf", Mock())
    reader.db.get_media_file.return_value = {"storage_path": "paper.txt", "mime_type": None}
    assert await reader.read() == []  # nosec B101
    reader.storage.exists.assert_not_awaited()


@pytest.mark.parametrize("status", [413, 501, 500])
async def test_source_failures_preserve_endpoint_errors_and_navigation_fallback(reader, status, monkeypatch):
    monkeypatch.setitem(sys.modules, "pymupdf", None if status == 501 else Mock())
    if status == 413:
        reader.storage.get_size.return_value = _LIMIT + 1
    elif status == 500:
        reader.db.get_media_file.side_effect = RuntimeError("unavailable")
    if reader.module is navigation:
        assert await reader.read() == []  # nosec B101
    else:
        with pytest.raises(HTTPException) as error:
            await reader.read()
        assert error.value.status_code == status  # nosec B101
    reader.storage.retrieve.assert_not_awaited()


@pytest.mark.parametrize("record", [None, {"storage_path": None, "mime_type": "application/pdf"}])
async def test_missing_original_skips_storage(reader, record, monkeypatch):
    monkeypatch.setitem(sys.modules, "pymupdf", Mock())
    reader.db.get_media_file.return_value = record
    assert await reader.read() == []  # nosec B101
    reader.storage.exists.assert_not_awaited()
