"""ADR-146 backend contract tests for Document Workspace geometry, export, streaming, figures, and All Highlights."""

from __future__ import annotations

import io
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user
from tldw_Server_API.app.api.v1.endpoints.media.document_annotations import (
    create_annotation,
    list_all_annotations,
    list_annotations,
    router as annotations_router,
    sync_annotations,
    update_annotation,
)
from tldw_Server_API.app.api.v1.endpoints.media.document_figures import _extract_pdf_figures
from tldw_Server_API.app.api.v1.endpoints.media.document_rendering import (
    _export_document,
)
from tldw_Server_API.app.api.v1.schemas.document_annotations import (
    AnnotationColor,
    AnnotationCreate,
    AnnotationRect,
    AnnotationSyncRequest,
    AnnotationType,
    AnnotationUpdate,
)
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


@pytest.mark.asyncio
async def test_annotation_geometry_crud_sync_and_cross_document_listing(media_db_two_docs):
    db, doc1_id, doc2_id = media_db_two_docs
    user = SimpleNamespace(id=1)

    rects = [AnnotationRect(x=0.1, y=0.2, width=0.5, height=0.04)]
    created = await create_annotation(
        body=AnnotationCreate(
            location="1",
            text="Scaled dot-product attention",
            color=AnnotationColor.yellow,
            note="Core formula",
            annotation_type=AnnotationType.highlight,
            rects=rects,
            quote_prefix="We compute ",
            quote_suffix=" as follows.",
        ),
        media_id=doc1_id,
        db=db,
        current_user=user,
    )
    assert created.rects == rects
    assert created.quote_prefix == "We compute "
    assert created.quote_suffix == " as follows."

    listed = await list_annotations(media_id=doc1_id, db=db, current_user=user)
    assert len(listed.annotations) == 1
    assert listed.annotations[0].rects == rects

    updated = await update_annotation(
        body=AnnotationUpdate(color=AnnotationColor.blue, note="Updated formula note"),
        media_id=doc1_id,
        annotation_id=created.id,
        db=db,
        current_user=user,
    )
    assert updated.color == AnnotationColor.blue
    assert updated.rects == rects

    synced = await sync_annotations(
        body=AnnotationSyncRequest(
            annotations=[
                AnnotationCreate(
                    location="epubcfi(/6/4!/4/2/1:0)",
                    text="Active reading builds durable memory",
                    color=AnnotationColor.green,
                    note="Great reminder",
                    annotation_type=AnnotationType.highlight,
                    chapter_title="Chapter 1",
                    percentage=12.5,
                )
            ],
            client_ids=["client-epub-1"],
        ),
        media_id=doc2_id,
        db=db,
        current_user=user,
    )
    assert synced.synced_count == 1

    # Cross-document listing & search (Decision 5B)
    all_items = await list_all_annotations(
        q=None,
        color=None,
        media_id=None,
        annotation_type=None,
        limit=50,
        offset=0,
        db=db,
        current_user=user,
    )
    assert all_items.total_count == 2
    titles = {item.media_title for item in all_items.annotations}
    assert titles == {"Attention Mechanisms", "Deep Reading Guide"}

    filtered = await list_all_annotations(
        q="durable memory",
        color=AnnotationColor.green,
        media_id=None,
        annotation_type=AnnotationType.highlight,
        limit=50,
        offset=0,
        db=db,
        current_user=user,
    )
    assert filtered.total_count == 1
    assert filtered.annotations[0].media_id == doc2_id


@pytest.mark.asyncio
async def test_annotated_pdf_export_uses_native_highlights_and_skips_manual_media_rows(
    media_db_two_docs, tmp_path, monkeypatch
):
    pymupdf = pytest.importorskip("pymupdf")
    db, doc1_id, _ = media_db_two_docs
    user = User(id=1, username="tester", email="tester@example.com")

    # Build a real 1-page PDF in local storage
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
    monkeypatch.setattr(
        "tldw_Server_API.app.api.v1.endpoints.media.document_rendering.Storage.get_storage_backend",
        lambda: storage,
    )

    # Create 1 geometry highlight, 1 page note, and 1 legacy /media manual:<ts> annotation
    await create_annotation(
        body=AnnotationCreate(
            location="1",
            text="Scaled dot-product attention",
            color=AnnotationColor.yellow,
            note="Important",
            annotation_type=AnnotationType.highlight,
            rects=[AnnotationRect(x=0.12, y=0.10, width=0.45, height=0.03)],
        ),
        media_id=doc1_id,
        db=db,
        current_user=user,
    )
    await create_annotation(
        body=AnnotationCreate(
            location="1",
            text="",
            color=AnnotationColor.blue,
            note="Standalone page note",
            annotation_type=AnnotationType.page_note,
        ),
        media_id=doc1_id,
        db=db,
        current_user=user,
    )
    await create_annotation(
        body=AnnotationCreate(
            location="manual:1733440000",
            text="Text-only note from /media",
            color=AnnotationColor.pink,
            note="Should be skipped cleanly",
            annotation_type=AnnotationType.highlight,
        ),
        media_id=doc1_id,
        db=db,
        current_user=user,
    )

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
    # Build a small PNG image using pymupdf Pixmap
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
