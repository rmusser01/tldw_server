"""Shared final chunk selection preserves provider-specific result contracts."""

import asyncio
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core import Chunking
from tldw_Server_API.app.core.Chunking.auto_boundary_assistant import (
    AutoChunkBoundaryAssistantResult,
    ChatAutoChunkBoundaryAssistant,
)
from tldw_Server_API.app.core.Chunking.chunker import Chunker
from tldw_Server_API.app.core.Ingestion_Media_Processing.result_chunking import BatchResultChunker

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.mark.parametrize(
    ("media_type", "size"),
    [
        ("document", 500),
        ("audio", 500),
        ("video", 500),
        ("email", 1000),
        ("ebook", 1000),
    ],
)
async def test_hierarchical_selection_keeps_media_defaults_and_skips_errors(monkeypatch, media_type, size):
    calls = []

    def hierarchy(self, text, **options):
        calls.append((text, options))
        return [{"text": text, "metadata": {"path": "one"}}]

    monkeypatch.setattr(Chunker, "chunk_text_hierarchical_flat", hierarchy)
    results = [
        {"status": "Error", "content": "not processed"},
        {"status": "Warning", "content": "body", "analysis": "provider result"},
    ]
    chunker = BatchResultChunker(SimpleNamespace(), media_type, {"hierarchical": True, "overlap": 0}, None)
    await chunker.apply(results)
    assert len(calls) == 1
    assert calls[0][0] == "body" and calls[0][1]["max_size"] == size
    assert calls[0][1]["overlap"] == 0
    assert "chunks" not in results[0]
    assert results[1]["chunks"][0]["metadata"] == {"path": "one"}
    assert results[1]["analysis"] == "provider result"


@pytest.mark.parametrize(
    ("media_type", "property_name"),
    [
        ("pdf", "analysis"),
        ("document", "analysis"),
        ("ebook", "analysis"),
        ("video", "summary"),
        ("video", "summary_error"),
    ],
)
async def test_existing_analyzed_manual_chunks_are_retained(media_type, property_name):
    original = [{"text": "body", "metadata": {property_name: "kept"}}]
    item = {"status": "Success", "content": "body", "chunks": original}
    chunker = BatchResultChunker(SimpleNamespace(), media_type, {"method": "words"}, None)
    await chunker.apply([item])
    assert item["chunks"] == original


async def test_explicit_empty_pdf_chunks_never_trigger_another_pass(monkeypatch):
    calls = []
    monkeypatch.setattr(Chunking, "improved_chunking_process", lambda *args: calls.append(args))
    row = {"status": "Warning", "content": "body", "chunks": []}
    await BatchResultChunker(SimpleNamespace(), "pdf", {"method": "words"}, None).apply([row])
    assert not calls
    assert row["chunks"] == []


async def test_overlapping_items_share_completed_assisted_plan(monkeypatch):
    entered, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def refine(self, request):
        calls.append(request.source_name)
        entered.set()
        await release.wait()
        return AutoChunkBoundaryAssistantResult.fallback(reason="ai_assist_unavailable", rationale="Local test.")

    monkeypatch.setattr(ChatAutoChunkBoundaryAssistant, "refine", refine)
    form = SimpleNamespace(
        chunking_mode="auto", perform_chunking=True, auto_chunking_goal="navigation_summary", auto_chunking_use_llm=True
    )
    batch = BatchResultChunker(form, "pdf", {"method": "initial"}, {"method": "initial"})
    rows = [{"input_ref": name, "content": "# Heading\n\nSome more text."} for name in ("one.pdf", "two.pdf")]
    first = asyncio.create_task(batch.resolve(rows[0]))
    await asyncio.wait_for(entered.wait(), timeout=3)
    second = asyncio.create_task(batch.resolve(rows[1]))
    await asyncio.sleep(0)
    release.set()
    one, two = await asyncio.gather(first, second)
    assert calls == ["one.pdf"]
    assert one == two and one["method"] != "initial"
    # The batch shares the decision. Each source can carry its own profile and explanation.
    for row in rows:
        plan = row["metadata"]["chunking_plan"]
        assert plan["method"] == one["method"]
        assert plan["max_size"] == one["max_size"]
        assert plan["overlap"] == one["overlap"]
        assert plan["used_llm"] is False
        assert "ai_assist_unavailable" in plan["fallback_reason"]
