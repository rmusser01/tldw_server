"""A source that refuses visual analysis, such as a Radar paper, must keep its pages from a vision model."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing import persistence, visual_ingestion
from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "sent"),
    [
        (None, True),
        (persistence.DocumentDownloadOptions(), True),
        (persistence.DocumentDownloadOptions(allow_visual_analysis=False), False),
    ],
)
async def test_pdf_pages_reach_visual_analysis_only_when_the_source_allows_it(tmp_path, monkeypatch, options, sent):
    seen = {}

    async def process(**kwargs):
        seen.update(kwargs)
        return {"status": "Error", "error": "stop here"}

    monkeypatch.setattr(PDF_Processing_Lib, "process_pdf_task", process)
    monkeypatch.setattr(visual_ingestion, "visual_rag_enabled", lambda: True)
    paper = tmp_path / "paper.pdf"
    paper.write_bytes(b"%PDF-1.4")
    await persistence.process_document_like_item(
        item_input_ref="paper.pdf",
        processing_source=str(paper),
        media_type="pdf",
        is_url=False,
        form_data=SimpleNamespace(perform_chunking=False, perform_analysis=False, title=None, author=None, keywords=None),
        chunk_options=None,
        temp_dir=tmp_path,
        loop=asyncio.get_running_loop(),
        db_path=":memory:",
        client_id="test-client",
        download_options=options,
    )
    assert seen["enable_vlm"] is sent
