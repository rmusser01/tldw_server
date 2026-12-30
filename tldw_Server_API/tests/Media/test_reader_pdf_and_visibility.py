"""Mounted reader contracts on real PDF data and native Media stores."""

import asyncio
import base64
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_request_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.endpoints.media import (
    document_annotations,
    document_figures,
    document_outline,
    reading_progress,
)
from tldw_Server_API.app.core import Storage
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Storage.filesystem_storage import FileSystemStorage

OWNER = 401


@pytest.fixture(params=["sqlite", "postgres"])
def reader(request, tmp_path):
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    with scoped_context(user_id=OWNER, is_admin=False):
        db = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id=str(OWNER), backend=backend)
        app = FastAPI()
        for module in (document_figures, document_outline, reading_progress, document_annotations):
            app.include_router(module.router, prefix="/api/v1/media")
        app.dependency_overrides[get_media_db_for_user] = lambda: db
        app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id=OWNER)
        try:
            with TestClient(app, raise_server_exceptions=False) as client:
                yield client, db
        finally:
            db.close_connection()


@pytest.fixture
def stored_pdf(reader, tmp_path, monkeypatch):
    client, db = reader
    storage = FileSystemStorage(tmp_path / "storage")
    monkeypatch.setattr(Storage, "get_storage_backend", lambda: storage)
    retrieved = []
    retrieve = storage.retrieve
    retrieve_stream = storage.retrieve_stream

    class _TrackedStream:
        def __init__(self, inner):
            self._inner = inner
            self.closed = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            return await self._inner.__anext__()

        async def aclose(self):
            self.closed = True
            await self._inner.aclose()

    async def keep_handle(key):
        handle = await retrieve(key)
        retrieved.append(handle)
        return handle

    def keep_stream(key):
        tracked = _TrackedStream(retrieve_stream(key))
        retrieved.append(tracked)
        return tracked

    monkeypatch.setattr(storage, "retrieve", keep_handle)
    monkeypatch.setattr(storage, "retrieve_stream", keep_stream)

    def save(data):
        media_id, _, _ = db.add_media_with_keywords(
            title="Reader sample",
            media_type="pdf",
            content="Page text",
            owner_user_id=OWNER,
        )
        key = asyncio.run(storage.store(str(OWNER), media_id, "reader.pdf", data, mime_type="application/pdf"))
        db.insert_media_file(media_id, "original", key, mime_type="application/pdf", file_size=len(data))
        return f"/api/v1/media/{media_id}"

    return client, save, retrieved


def test_image_and_outline_use_the_original_pdf(stored_pdf):
    pdf = pytest.importorskip("pymupdf")
    client, save, retrieved = stored_pdf
    with pdf.open() as doc:
        doc.new_page()
        page = doc.new_page()
        image = pdf.Pixmap(pdf.csRGB, pdf.IRect(0, 0, 60, 72), False)
        image.clear_with(173)
        page.insert_image(pdf.Rect(4, 8, 64, 80), pixmap=image)
        doc.set_toc([[1, "Illustrations", 2]])
        url = save(doc.tobytes())
    response = client.get(url + "/figures")
    assert response.status_code == 200  # nosec B101
    result = response.json()
    assert result["has_figures"] and result["total_count"] == 1  # nosec B101
    (figure,) = result["figures"]
    prefix, encoded = figure["data_url"].split(",", 1)
    assert prefix == "data:image/png;base64"  # nosec B101
    decoded = pdf.Pixmap(base64.b64decode(encoded, validate=True))
    assert (decoded.width, decoded.height) == (figure["width"], figure["height"]) == (60, 72)  # nosec B101
    assert (figure["id"], figure["page"]) == ("fig_2_0", 2)  # nosec B101
    outline = client.get(url + "/outline").json()
    assert outline["entries"] == [{"level": 1, "title": "Illustrations", "page": 2}]  # nosec B101
    assert outline["has_outline"] and outline["total_pages"] == 2  # nosec B101
    assert client.get(url + "/figures", params={"min_size": 100}).json()["figures"] == []  # nosec B101
    assert len(retrieved) == 3 and all(handle.closed for handle in retrieved)  # nosec B101


@pytest.mark.parametrize("endpoint,method", [("figures", "get_images"), ("outline", "get_toc")])
def test_blank_pdf_and_document_parse_errors_have_distinct_outcomes(stored_pdf, endpoint, method):
    pdf = pytest.importorskip("pymupdf")
    client, save, retrieved = stored_pdf
    with pdf.open() as doc:
        doc.new_page()
        url = save(doc.tobytes()) + "/" + endpoint
    empty = client.get(url)
    assert empty.status_code == 200  # nosec B101
    assert empty.json()[("has_figures" if endpoint == "figures" else "has_outline")] is False  # nosec B101
    if endpoint == "outline":
        assert empty.json()["total_pages"] == 1  # nosec B101

    opened = []
    original_open = pdf.open

    def capture(*args, **kwargs):
        document = original_open(*args, **kwargs)
        opened.append(document)
        return document

    owner = pdf.Page if endpoint == "figures" else pdf.Document
    with patch.object(pdf, "open", capture), patch.object(owner, method, side_effect=RuntimeError("parser details")):
        broken_page = client.get(url)
    assert broken_page.status_code == 500  # nosec B101
    assert broken_page.json() == {"detail": f"Error extracting document {endpoint}"}  # nosec B101
    assert len(opened) == 1 and opened[0].is_closed  # nosec B101
    assert len(retrieved) == 2 and all(handle.closed for handle in retrieved)  # nosec B101


def test_damaged_stored_pdf_returns_a_sanitized_error(stored_pdf):
    pytest.importorskip("pymupdf")
    client, save, retrieved = stored_pdf
    url = save(b"%PDF-1.7\nunfinished document")
    for endpoint in ("figures", "outline"):
        response = client.get(f"{url}/{endpoint}")
        assert response.status_code == 500  # nosec B101
        assert response.json() == {"detail": f"Error extracting document {endpoint}"}  # nosec B101
    assert len(retrieved) == 2 and all(handle.closed for handle in retrieved)  # nosec B101


@pytest.mark.parametrize("visibility", ["live", "missing", "trashed", "deleted"])
def test_reader_checks_visibility_without_returning_extracted_text(reader, monkeypatch, visibility):
    client, db = reader
    content = "reader text " * 100_000
    media_id, _, _ = db.add_media_with_keywords(
        title="Long document", media_type="pdf", content=content, owner_user_id=OWNER
    )
    if visibility == "missing":
        media_id += 1000
    elif visibility == "trashed":
        assert db.mark_as_trash(media_id)  # nosec B101
    elif visibility == "deleted":
        # Seed an existing tombstone. All eight HTTP reads run under the ordinary owner scope.
        with scoped_context(user_id=OWNER, is_admin=True):
            assert db.soft_delete_media(media_id)  # nosec B101
    reads = []
    get_status = db.get_media_status_by_id

    def read_status(target_id, *, include_deleted, include_trash):
        record = get_status(target_id, include_deleted=include_deleted, include_trash=include_trash)
        reads.append((target_id, include_deleted, include_trash))
        assert record is None or ("content" not in record and record["type"] == "pdf")  # nosec B101
        return record

    monkeypatch.setattr(db, "get_media_status_by_id", read_status)
    full_read = Mock(wraps=db.get_media_by_id)
    monkeypatch.setattr(db, "get_media_by_id", full_read)
    # No PDF file is registered, so parser availability is immaterial to this visibility check.
    try:
        import pymupdf  # noqa: F401 -- import checks optional PyMuPDF availability
    except ImportError:
        monkeypatch.setitem(sys.modules, "pymupdf", SimpleNamespace())
    for method, endpoint, body, success in (
        ("GET", "figures", None, 200),
        ("GET", "outline", None, 200),
        ("GET", "progress", None, 200),
        ("PUT", "progress", {"current_page": 1, "total_pages": 2}, 200),
        ("DELETE", "progress", None, 204),
        ("GET", "annotations", None, 200),
        ("POST", "annotations", {"location": "1", "text": "sample"}, 201),
        ("POST", "annotations/sync", {"annotations": []}, 200),
    ):
        reads.clear()
        response = client.request(method, f"/api/v1/media/{media_id}/{endpoint}", json=body)
        assert response.status_code == (success if visibility == "live" else 404), (method, endpoint, response.text)  # nosec B101
        full_read.assert_not_called()
        assert reads == [(media_id, False, False)]  # nosec B101
