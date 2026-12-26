"""ADR-146 backend contract tests for Document Workspace geometry, export, streaming, figures, and All Highlights."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.endpoints.media.document_annotations import (
    router as annotations_router,
)
from tldw_Server_API.app.api.v1.endpoints.media.document_figures import _extract_pdf_figures
from tldw_Server_API.app.api.v1.endpoints.media.document_rendering import (
    _export_document,
)
from tldw_Server_API.app.api.v1.endpoints.media.file import (
    router as file_router,
)
from tldw_Server_API.app.api.v1.schemas.document_annotations import (
    AnnotationColor,
    AnnotationRect,
    AnnotationType,
)
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_db.repositories.document_workspace_repository import (
    DocumentWorkspaceRepository,
)
from tldw_Server_API.app.core.Storage.filesystem_storage import FileSystemStorage


@pytest.fixture
def media_db_two_docs(tmp_path):
    db = MediaDatabase(db_path=tmp_path / "media_adr146.db", client_id="1")
    doc1_id, _, _ = db.add_media_with_keywords(
        url="https://example.com/paper-1.pdf",
        title="Attention Mechanisms",
        media_type="pdf",
        content="Scaled dot-product attention.",
        owner_user_id=1,
    )
    doc2_id, _, _ = db.add_media_with_keywords(
        url="https://example.com/book-2.epub",
        title="Deep Reading Guide",
        media_type="ebook",
        content="Active reading builds durable memory.",
        owner_user_id=1,
    )
    try:
        yield db, doc1_id, doc2_id
    finally:
        db.close_connection()


def _build_media_test_app(db, current_user_provider):
    app = FastAPI()
    app.include_router(annotations_router, prefix="/api/v1/media")
    app.include_router(file_router, prefix="/api/v1/media")
    app.dependency_overrides[get_media_db_for_user] = lambda: db
    app.dependency_overrides[get_request_user] = current_user_provider
    return app


def test_annotation_geometry_http_crud_sync_and_cross_document_listing(media_db_two_docs):
    db, doc1_id, doc2_id = media_db_two_docs
    user = User(id=1, username="reader", email="reader@example.com")
    app = _build_media_test_app(db, lambda: user)

    rects = [{"x": 0.1, "y": 0.2, "width": 0.5, "height": 0.04}]
    with TestClient(app) as client:
        create_res = client.post(
            f"/api/v1/media/{doc1_id}/annotations",
            json={
                "location": "1",
                "text": "Scaled dot-product attention",
                "color": AnnotationColor.yellow.value,
                "note": "Core formula",
                "annotation_type": AnnotationType.highlight.value,
                "rects": rects,
                "quote_prefix": "We compute ",
                "quote_suffix": " as follows.",
            },
        )
        assert create_res.status_code == 201
        created = create_res.json()
        assert created["rects"] == rects
        assert created["quote_prefix"] == "We compute "
        assert created["quote_suffix"] == " as follows."

        list_res = client.get(f"/api/v1/media/{doc1_id}/annotations")
        assert list_res.status_code == 200
        listed = list_res.json()
        assert len(listed["annotations"]) == 1
        assert listed["annotations"][0]["rects"] == rects

        update_res = client.put(
            f"/api/v1/media/{doc1_id}/annotations/{created['id']}",
            json={"color": AnnotationColor.blue.value, "note": "Updated formula note"},
        )
        assert update_res.status_code == 200
        updated = update_res.json()
        assert updated["color"] == AnnotationColor.blue.value
        assert updated["rects"] == rects

        sync_res = client.post(
            f"/api/v1/media/{doc2_id}/annotations/sync",
            json={
                "annotations": [
                    {
                        "location": "epubcfi(/6/4!/4/2/1:0)",
                        "text": "Active reading builds durable memory",
                        "color": AnnotationColor.green.value,
                        "note": "Great reminder",
                        "annotation_type": AnnotationType.highlight.value,
                        "chapter_title": "Chapter 1",
                        "percentage": 12.5,
                    }
                ],
                "client_ids": ["client-epub-1"],
            },
        )
        assert sync_res.status_code == 200
        assert sync_res.json()["synced_count"] == 1

        # Cross-document listing & search (Decision 5B)
        all_res = client.get("/api/v1/media/annotations", params={"limit": 50, "offset": 0})
        assert all_res.status_code == 200
        all_items = all_res.json()
        assert all_items["total_count"] == 2
        assert {item["media_title"] for item in all_items["annotations"]} == {
            "Attention Mechanisms",
            "Deep Reading Guide",
        }

        filtered_res = client.get(
            "/api/v1/media/annotations",
            params={
                "q": "durable memory",
                "color": AnnotationColor.green.value,
                "annotation_type": AnnotationType.highlight.value,
            },
        )
        assert filtered_res.status_code == 200
        filtered = filtered_res.json()
        assert filtered["total_count"] == 1
        assert filtered["annotations"][0]["media_id"] == doc2_id


@pytest.mark.parametrize(
    ("backend_type", "expected_media_predicate"),
    [
        (BackendType.SQLITE, "(m.deleted IS NULL OR m.deleted = 0)"),
        (BackendType.POSTGRESQL, "(m.deleted IS NULL OR m.deleted = FALSE)"),
    ],
)
def test_list_all_annotations_uses_backend_aware_media_deleted_predicate(
    backend_type, expected_media_predicate
):
    captured: list[tuple[str, tuple]] = []

    class _FakeMediaDB:
        def __init__(self, btype):
            self.backend_type = btype

        @contextmanager
        def transaction(self):
            yield object()

        def _fetchone_with_connection(self, _conn, query, params):
            captured.append((query, params))
            return {"cnt": 0}

        def _fetchall_with_connection(self, _conn, query, params):
            captured.append((query, params))
            return []

    repo = DocumentWorkspaceRepository(_FakeMediaDB(backend_type))
    rows, total = repo.list_all_annotations(user_id="42", limit=10, offset=0)

    assert rows == []
    assert total == 0
    assert len(captured) == 2
    count_sql, count_params = captured[0]
    list_sql, list_params = captured[1]
    assert expected_media_predicate in count_sql
    assert expected_media_predicate in list_sql
    assert "m.deleted = ?" not in count_sql
    assert "a.deleted = ?" in count_sql
    assert count_params == ("42", 0)
    assert list_params == ("42", 0, 10, 0)


@pytest.mark.asyncio
async def test_media_stream_token_and_range_streaming_http_contract(
    media_db_two_docs, tmp_path, monkeypatch
):
    db, doc1_id, _ = media_db_two_docs
    storage = FileSystemStorage(tmp_path / "storage")
    payload = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ" * 16
    stored_path = await storage.store("1", doc1_id, "paper.pdf", payload, "application/pdf")
    db.insert_media_file(
        doc1_id,
        "original",
        stored_path,
        original_filename="paper.pdf",
        file_size=len(payload),
        mime_type="application/pdf",
        checksum="streamchecksum1",
    )
    monkeypatch.setattr("tldw_Server_API.app.core.Storage.get_storage_backend", lambda: storage)
    monkeypatch.setenv("JWT_SECRET_KEY", "test-stream-signing-secret-at-least-32-chars!!")

    active_user = {"user": User(id=1, username="owner", email="owner@example.com")}
    app = _build_media_test_app(db, lambda: active_user["user"])

    with TestClient(app) as client:
        tok_res = client.post(f"/api/v1/media/{doc1_id}/file-token")
        assert tok_res.status_code == 200
        assert tok_res.headers.get("cache-control") == "no-store"
        token = tok_res.json()["token"]
        stream_url = tok_res.json()["stream_url"]

        # Full stream succeeds and disables caching
        full_res = client.get(stream_url)
        assert full_res.status_code == 200
        assert full_res.headers.get("cache-control") == "no-store"
        assert full_res.content == payload

        # Range request returns 206 Partial Content with exact slice and no-store
        range_res = client.get(stream_url, headers={"Range": "bytes=10-25"})
        assert range_res.status_code == 206
        assert range_res.headers.get("cache-control") == "no-store"
        assert range_res.headers.get("content-range") == f"bytes 10-25/{len(payload)}"
        assert range_res.content == payload[10:26]

        # Cross-user token replay is rejected with 403
        active_user["user"] = User(id=2, username="other", email="other@example.com")
        mismatch_res = client.get(
            f"/api/v1/media/{doc1_id}/stream",
            params={"token": token, "file_type": "original"},
        )
        assert mismatch_res.status_code == 403

        # Missing/non-positive user id fails closed with 401 (never falls back to user_id=1)
        active_user["user"] = SimpleNamespace(id=0, username="anon")
        invalid_user_res = client.post(f"/api/v1/media/{doc1_id}/file-token")
        assert invalid_user_res.status_code == 401

        # Unconfigured signing secret fails closed with 503
        active_user["user"] = User(id=1, username="owner", email="owner@example.com")
        monkeypatch.setattr(
            "tldw_Server_API.app.core.AuthNZ.settings.get_settings",
            lambda: SimpleNamespace(JWT_SECRET_KEY=None, SINGLE_USER_API_KEY=None),
        )
        monkeypatch.delenv("JWT_SECRET_KEY", raising=False)
        monkeypatch.delenv("SINGLE_USER_API_KEY", raising=False)
        no_secret_res = client.post(f"/api/v1/media/{doc1_id}/file-token")
        assert no_secret_res.status_code == 503


@pytest.mark.asyncio
async def test_annotated_pdf_export_uses_native_highlights_handles_256_rects_and_skips_manual_rows(
    media_db_two_docs, tmp_path, monkeypatch
):
    pymupdf = pytest.importorskip("pymupdf")
    db, doc1_id, _ = media_db_two_docs
    user = User(id=1, username="tester", email="tester@example.com")

    pdf_doc = pymupdf.open()
    page = pdf_doc.new_page(width=595, height=842)
    page.insert_text((72, 100), "Scaled dot-product attention is fast and expressive.", fontsize=12)
    pdf_bytes = pdf_doc.tobytes()
    pdf_doc.close()

    storage = FileSystemStorage(tmp_path / "storage")
    stored_path = await storage.store("1", doc1_id, "paper.pdf", pdf_bytes, "application/pdf")
    db.insert_media_file(
        doc1_id,
        "original",
        stored_path,
        original_filename="paper.pdf",
        file_size=len(pdf_bytes),
        mime_type="application/pdf",
        checksum="abc123",
    )
    monkeypatch.setattr("tldw_Server_API.app.core.Storage.get_storage_backend", lambda: storage)

    # Create a 256-rect highlight whose serialized rects_json exceeds 16,385 chars
    dense_rects = [
        AnnotationRect(
            x=round(0.0512345678901234 + (i % 4) * 0.15, 16),
            y=round(0.0512345678901234 + (i // 4) * 0.012, 16),
            width=0.1234567890123456,
            height=0.0112345678901234,
        )
        for i in range(256)
    ]

    app = _build_media_test_app(db, lambda: user)
    with TestClient(app) as client:
        r1 = client.post(
            f"/api/v1/media/{doc1_id}/annotations",
            json={
                "location": "1",
                "text": "Scaled dot-product attention",
                "color": AnnotationColor.yellow.value,
                "note": "Important 256-rect highlight",
                "annotation_type": AnnotationType.highlight.value,
                "rects": [r.model_dump() for r in dense_rects],
            },
        )
        assert r1.status_code == 201
        r2 = client.post(
            f"/api/v1/media/{doc1_id}/annotations",
            json={
                "location": "1",
                "text": "",
                "color": AnnotationColor.blue.value,
                "note": "Standalone page note",
                "annotation_type": AnnotationType.page_note.value,
            },
        )
        assert r2.status_code == 201
        r3 = client.post(
            f"/api/v1/media/{doc1_id}/annotations",
            json={
                "location": "manual:1733440000",
                "text": "Text-only note from /media",
                "color": AnnotationColor.pink.value,
                "note": "Should be skipped cleanly",
                "annotation_type": AnnotationType.highlight.value,
            },
        )
        assert r3.status_code == 201

    exported_rows = DocumentWorkspaceRepository(db).list_annotations_for_export(
        media_id=doc1_id, user_id="1", include_geometry=True
    )
    assert len(exported_rows[0]["rects_json"]) > 16385

    response = await _export_document(doc1_id, db, user)
    assert response.status_code == 200
    assert response.headers.get("X-TLDW-Skipped-Annotations") == "1"

    out_doc = pymupdf.open(stream=response.body, filetype="pdf")
    try:
        out_page = out_doc[0]
        annot_types = {a.type[1] for a in (out_page.annots() or [])}
        assert "Highlight" in annot_types
        assert "Text" in annot_types
    finally:
        out_doc.close()


@pytest.mark.asyncio
async def test_filesystem_storage_retrieve_range_stream_seeks_accurately(tmp_path):
    storage = FileSystemStorage(tmp_path / "storage")
    payload = bytes(range(256)) * 1024  # 256 KiB
    rel_path = await storage.store("1", 99, "large.pdf", payload, "application/pdf")

    collected = bytearray()
    async for chunk in storage.retrieve_range_stream(rel_path, 100_000, 100_511, chunk_size=128):
        collected.extend(chunk)

    assert bytes(collected) == payload[100_000:100_512]


def test_extract_pdf_figures_captures_bbox_and_caption():
    pymupdf = pytest.importorskip("pymupdf")
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 80, 60), False)
    pix.clear_with(200)
    png_bytes = pix.tobytes("png")

    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_image(pymupdf.Rect(100, 100, 300, 250), stream=png_bytes)
    page.insert_text((100, 275), "Figure 1: Transformer encoder-decoder overview.", fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()

    figures = _extract_pdf_figures(pdf_bytes, min_size=50)
    assert len(figures) == 1
    fig = figures[0]
    assert fig.page == 1
    assert fig.caption is not None and "Figure 1:" in fig.caption
    assert fig.bbox is not None and len(fig.bbox) == 4
    assert 0.0 <= fig.bbox[0] < fig.bbox[2] <= 1.0
    assert 0.0 <= fig.bbox[1] < fig.bbox[3] <= 1.0


def test_annotation_sync_request_documents_client_ids_idempotency_and_max_length():
    from pydantic import ValidationError

    from tldw_Server_API.app.api.v1.schemas.document_annotations import AnnotationSyncRequest

    schema = AnnotationSyncRequest.model_json_schema()
    client_ids_prop = schema["properties"]["client_ids"]
    assert "idempotency" in client_ids_prop["description"].lower()
    array_branch = next(
        branch for branch in client_ids_prop["anyOf"] if branch.get("type") == "array"
    )
    assert array_branch["items"]["maxLength"] == 128
    assert array_branch["items"]["minLength"] == 1

    valid = AnnotationSyncRequest(
        annotations=[{"location": "1", "text": "hello"}],
        client_ids=["a" * 128],
    )
    assert valid.client_ids == ["a" * 128]

    with pytest.raises(ValidationError):
        AnnotationSyncRequest(
            annotations=[{"location": "1", "text": "hello"}],
            client_ids=["a" * 129],
        )
