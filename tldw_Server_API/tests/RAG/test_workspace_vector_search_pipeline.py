"""Workspace selections must survive every query variant, including HyDE."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as up
from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

pytestmark = pytest.mark.asyncio


@pytest.fixture
def pipeline(monkeypatch):
    cache = MagicMock()
    retriever = MagicMock()
    retriever.retrieve = AsyncMock(
        return_value=[Document(id="media_7", content="selected evidence", metadata={"media_id": 7})]
    )
    retriever.retrievers = {DataSource.MEDIA_DB: MagicMock(retrieve_hybrid=AsyncMock(return_value=[]))}
    monkeypatch.setattr(up, "get_shared_cache", cache)
    monkeypatch.setattr(up, "MultiDatabaseRetriever", MagicMock(return_value=retriever))
    return cache, retriever


async def _run(ids, **kwargs):
    return await up.unified_rag_pipeline(
        query="selected evidence",
        sources=["media_db"],
        workspace_id="research-1",
        include_media_ids=ids,
        top_k=1,
        enable_cache=True,
        adaptive_cache=False,
        enable_generation=False,
        enable_reranking=False,
        **kwargs,
    )


async def test_selected_hyde_embeds_only_through_the_pinned_media_search(pipeline, monkeypatch):
    cache, retriever = pipeline
    embed = AsyncMock(return_value=[1.0, 0.0])
    monkeypatch.setattr(up, "generate_hypothetical_answer", MagicMock(return_value="hypothesis"))
    monkeypatch.setattr(up, "hyde_embed_text", embed)
    result = await _run([7], search_mode="hybrid", enable_hyde=True)

    cache.assert_not_called()
    embed.assert_not_called()
    assert retriever.retrieve.await_count == 2, result.errors
    base, extra = (call.kwargs for call in retriever.retrieve.await_args_list)
    assert extra["query"] == "hypothesis"
    assert extra["sources"] == [DataSource.MEDIA_DB]
    assert extra["allowed_media_ids"] == base["allowed_media_ids"] == [7]
    assert not extra["config"].use_fts
    assert extra["config"].workspace_vector_scope
    assert extra["config"].vector_selection is not None
    assert extra["config"].vector_selection is base["config"].vector_selection


@pytest.mark.parametrize("mode", ["fts", "hybrid"])
async def test_text_only_selection_does_not_run_hyde_or_query_vectors(pipeline, monkeypatch, mode):
    _, retriever = pipeline
    generate = MagicMock(return_value="hypothesis")
    monkeypatch.setattr(up, "generate_hypothetical_answer", generate)
    result = await _run([7], search_mode=mode, hybrid_alpha=0.0, enable_hyde=True)
    generate.assert_not_called()
    assert retriever.retrieve.await_count == 1, result.errors


async def test_empty_workspace_media_selection_cannot_read_global_cache_or_search(pipeline):
    cache, retriever = pipeline
    result = await _run([], search_mode="vector")
    cache.assert_not_called()
    retriever.retrieve.assert_not_awaited()
    assert not result.documents


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
async def test_rewrite_keeps_selection_and_vector_only_mode(pipeline, monkeypatch, mode):
    _, retriever = pipeline
    grader = MagicMock()
    grader.filter_relevant = AsyncMock(return_value=([], {"avg_relevance": 0.1}))
    monkeypatch.setattr(up, "DocumentGrader", MagicMock(return_value=grader))
    rewrite = SimpleNamespace(
        rewritten_query="rewrite", rewrite_type="improve_for_retrieval", confidence=0.8, explanation="test"
    )
    monkeypatch.setattr(
        up, "QueryRewriter", MagicMock(return_value=MagicMock(rewrite_query=MagicMock(return_value=[rewrite])))
    )
    result = await _run(
        [7],
        search_mode=mode,
        hybrid_alpha=1.0,
        enable_document_grading=True,
        enable_query_rewriting_loop=True,
        max_rewrite_attempts=1,
    )
    assert retriever.retrieve.await_count == 2, result.errors
    base, extra = (call.kwargs for call in retriever.retrieve.await_args_list)
    assert extra["query"] == "rewrite"
    assert extra["allowed_media_ids"] == [7]
    assert extra["config"].hybrid_alpha == 1.0
    assert extra["config"].use_fts == (mode == "hybrid")
    assert extra["config"].workspace_vector_scope
    assert extra["config"].vector_selection is base["config"].vector_selection
