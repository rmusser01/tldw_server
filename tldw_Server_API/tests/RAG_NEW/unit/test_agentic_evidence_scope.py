"""Behavior of the assembled evidence cache through the agentic pipeline."""

from dataclasses import replace

import pytest

from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.RAG.rag_service import agentic_chunker as ac
from tldw_Server_API.app.core.RAG.rag_service.advanced_cache import AdvancedAgenticCache
from tldw_Server_API.app.core.RAG.rag_service.request_resolution import ResolvedRAGRequest
from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.fixture
def evidence(monkeypatch):
    docs = [
        Document(id="7", content="Sample alpha", metadata={"title": "First", "revision": 1}),
        Document(id="8", content="Sample delta", metadata={"title": "Second"}),
    ]

    class Retriever:
        def __init__(self, *args, **kwargs):
            pass

        async def retrieve(self, **kwargs):
            return docs

    monkeypatch.setattr(ac, "MultiDatabaseRetriever", Retriever)
    monkeypatch.setattr(ac, "AGENTIC_CACHE", AdvancedAgenticCache())
    return docs


async def _search(owner="42", workspace="main", query="Sample", cfg=None):
    request = ResolvedRAGRequest(
        query=query,
        strategy="agentic",
        payload={"workspace_id": workspace, "sources": ["media_db", "notes"]},
        index_namespace="tenant",
        rag_profile=None,
        user_id=owner,
        feedback_user_id=owner,
    )
    return await ac.agentic_rag_pipeline(
        query=query,
        resolved_request=request,
        agentic=cfg or ac.AgenticConfig(cache_ttl_sec=5),
        enable_generation=False,
    )


async def test_repeat_reads_copy_provenance_and_expire_even_after_a_hit(evidence, monkeypatch):
    now = 1
    monkeypatch.setattr(ac, "AGENTIC_CACHE", AdvancedAgenticCache(clock=lambda: now))
    first = await _search()
    assert not first.cache_hit
    first.documents[0].metadata["provenance"].clear()
    now = 5
    hit = await _search()
    assert hit.cache_hit
    assert hit.metadata["provenance"][0]["document_id"] == "7"
    hit.metadata["provenance"].clear()
    assert (await _search()).metadata["provenance"]
    now = 6
    assert not (await _search()).cache_hit


async def test_unique_query_stream_evicts_unexpired_evidence(evidence, monkeypatch):
    cache = AdvancedAgenticCache(max_entries=3)
    monkeypatch.setattr(ac, "AGENTIC_CACHE", cache)
    for i in range(20):
        assert not (await _search(query=f"Sample {i}")).cache_hit
    assert (await _search(query="Sample 19")).cache_hit
    assert not (await _search(query="Sample 0")).cache_hit
    assert cache.invalidate_prefix("ephemeral_chunk", "") == 3


async def test_evidence_key_covers_source_revision_order_and_assembly_settings(evidence):
    cfg = ac.AgenticConfig(cache_ttl_sec=5)
    assert not (await _search(cfg=cfg)).cache_hit
    assert (await _search(cfg=cfg)).cache_hit
    evidence[0].content = "Sample bravo"
    fresh = await _search()
    assert not fresh.cache_hit
    assert "bravo" in fresh.documents[0].content
    evidence[0].metadata["revision"] = 2
    assert not (await _search()).cache_hit
    evidence[0].source = DataSource.NOTES
    assert not (await _search()).cache_hit
    evidence.reverse()
    assert not (await _search()).cache_hit
    assert not (await _search(cfg=replace(cfg, window_chars=700))).cache_hit


async def test_evidence_is_scoped_to_owner_workspace_and_active_membership(evidence):
    assert not (await _search()).cache_hit
    assert not (await _search(owner="91")).cache_hit
    assert not (await _search(workspace="other")).cache_hit
    for team in (3, 9):
        with scoped_context(user_id=42, team_ids=[3, 9], active_team_id=team):
            assert not (await _search()).cache_hit
            assert (await _search()).cache_hit
            assert not (await _search(owner="91")).cache_hit


@pytest.mark.parametrize("owner", [None, "", "  ", "rag_agentic", "anonymous", " 42", "-1", "0"])
async def test_unscoped_requests_bypass_reuse(evidence, owner):
    assert not (await _search(owner=owner)).cache_hit
    assert not (await _search(owner=owner)).cache_hit
    assert ac.AGENTIC_CACHE.invalidate_prefix("ephemeral_chunk", "") == 0


async def test_unserializable_evidence_revision_bypasses_cache(evidence):
    evidence[0].metadata["revision"] = object()
    assert not (await _search()).cache_hit
    assert not (await _search()).cache_hit
    assert ac.AGENTIC_CACHE.invalidate_prefix("ephemeral_chunk", "") == 0
