"""Workspace selections must survive every query variant, including HyDE."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as up
from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

pytestmark = pytest.mark.asyncio


@pytest.fixture
def pipeline(monkeypatch):
    monkeypatch.setenv("WORKSPACE_VECTOR_INDEX_ENABLED", "true")
    cache = MagicMock()
    retriever = MagicMock()
    retriever.retrieve = AsyncMock(
        return_value=[Document(id="media_7", content="selected evidence", metadata={"media_id": 7})]
    )
    retriever.retrievers = {DataSource.MEDIA_DB: MagicMock(retrieve_hybrid=AsyncMock(return_value=[]))}
    monkeypatch.setattr(up, "get_shared_cache", cache)
    monkeypatch.setattr(up, "MultiDatabaseRetriever", MagicMock(return_value=retriever))
    return cache, retriever


async def _run(ids, *, top_k=1, query="selected evidence", workspace_id="research-1", **kwargs):
    return await up.unified_rag_pipeline(
        query=query,
        sources=["media_db"],
        workspace_id=workspace_id,
        include_media_ids=ids,
        top_k=top_k,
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


@pytest.mark.parametrize(("enabled", "workspace"), [(False, "research-1"), (True, None)])
async def test_ordinary_selection_keeps_the_original_passes(pipeline, monkeypatch, enabled, workspace):
    """Without an enabled workspace, HyDE precomputes its vector and no pass carries a generation pin."""
    _, retriever = pipeline
    monkeypatch.setenv("WORKSPACE_VECTOR_INDEX_ENABLED", str(enabled))
    embed = AsyncMock(return_value=[1.0, 0.0])
    monkeypatch.setattr(up, "generate_hypothetical_answer", MagicMock(return_value="hypothesis"))
    monkeypatch.setattr(up, "hyde_embed_text", embed)
    result = await _run([7], workspace_id=workspace, search_mode="hybrid", enable_hyde=True)

    embed.assert_awaited_once_with("hypothesis")
    assert retriever.retrieve.await_count == 1, result.errors
    config = retriever.retrieve.await_args.kwargs["config"]
    assert not config.workspace_vector_scope and config.vector_selection is None
    extra = retriever.retrievers[DataSource.MEDIA_DB].retrieve_hybrid.await_args.kwargs
    assert extra.keys() == {"query", "alpha", "index_namespace", "query_vector"}


async def test_selected_custom_store_hyde_uses_precomputed_vector(pipeline, monkeypatch):
    _, retriever = pipeline
    media = retriever.retrievers[DataSource.MEDIA_DB]
    media.vector_store = object()
    media._uses_selected_chroma.return_value = False
    embed = AsyncMock(return_value=[1.0, 0.0])
    monkeypatch.setattr(up, "generate_hypothetical_answer", MagicMock(return_value="hypothesis"))
    monkeypatch.setattr(up, "hyde_embed_text", embed)

    result = await _run([7], search_mode="hybrid", enable_hyde=True)

    embed.assert_awaited_once_with("hypothesis")
    assert retriever.retrieve.await_count == 1, result.errors
    media.retrieve_hybrid.assert_awaited_once()
    extra = media.retrieve_hybrid.await_args.kwargs
    assert extra["query"] == "selected evidence"
    assert extra["query_vector"] == [1.0, 0.0]
    assert extra["allowed_media_ids"] == [7]
    assert not extra["allow_fts_fallback"]


async def test_mixed_selection_projects_diagnostic_even_without_hits(pipeline):
    _, retriever = pipeline
    diagnostic = {"code": "media_vector_space_mixed", "media_ids": [7, 8]}

    async def mixed(**kwargs):
        kwargs["config"].vector_selection.diagnostic = diagnostic
        return []

    retriever.retrieve.side_effect = mixed
    result = await _run([7, 8], search_mode="vector")

    assert not result.documents
    assert result.metadata["media_vector_search"] == diagnostic


@pytest.mark.parametrize(
    ("stage", "text_mode"),
    [
        ("hyde", "fts"),
        ("expansion", "fts"),
        ("expansion", "late_chunk"),
        ("decomposition", "fts"),
        ("gap", "fts"),
        ("accumulation", "fts"),
    ],
)
async def test_invalidated_generation_keeps_only_independent_text(pipeline, monkeypatch, stage, text_mode):
    _, retriever = pipeline
    vector = Document(id="v", content="stale", metadata={"media_id": 7, "retrieval_mode": "vector"}, score=0.9)
    text = Document(id="t", content="text", metadata={"media_id": 7, "retrieval_mode": text_mode}, score=0.2)
    diagnostic = {"code": "media_vector_selection_changed", "media_ids": [7]}
    selections = []

    async def retrieve(**kwargs):
        selection = kwargs["config"].vector_selection
        selections.append(selection)
        if len(selections) == 1:
            return [vector, text]
        if kwargs["query"] == "hypothesis" and stage == "expansion":
            return [replace(vector, id=text.id)]
        selection.invalidated = True
        selection.diagnostic = diagnostic
        return []

    retriever.retrieve.side_effect = retrieve
    options = {}
    if stage in {"hyde", "expansion"}:
        monkeypatch.setattr(up, "generate_hypothetical_answer", MagicMock(return_value="hypothesis"))
        monkeypatch.setattr(up, "hyde_embed_text", AsyncMock())
        options["enable_hyde"] = True
        if stage == "expansion":
            monkeypatch.setattr(up, "multi_strategy_expansion", AsyncMock(return_value=["variant"]))
            options.update(expand_query=True, expansion_strategies=["entity"])
    elif stage == "decomposition":
        options.update(enable_query_decomposition=True, query="selected and evidence")
    elif stage == "gap":
        monkeypatch.setattr(up, "await_bounded_sync_call", AsyncMock(return_value='["follow up"]'))
        options["enable_gap_analysis"] = True
    else:

        async def accumulate(*, initial_results, retrieval_fn, filter_documents, **kwargs):
            docs = [replace(doc) for doc in initial_results]
            assert filter_documents(docs) is None
            await retrieval_fn("follow up", {doc.id for doc in docs})
            assert [doc.id for doc in filter_documents(docs)] == ["t"]
            return SimpleNamespace(
                documents=docs, total_rounds=2, is_sufficient=False, sufficiency_reason="", metadata={}
            )

        monkeypatch.setattr(up, "EvidenceAccumulator", MagicMock(return_value=SimpleNamespace(accumulate=accumulate)))
        options["enable_evidence_accumulation"] = True

    result = await _run([7], search_mode="hybrid", top_k=2, **options)
    assert len(selections) >= 2, result.errors
    assert all(selection is selections[0] for selection in selections)
    assert [doc["id"] for doc in result.documents] == ["t"], result.errors
    assert result.documents[0]["metadata"]["retrieval_mode"] == text_mode
    assert result.metadata["media_vector_search"] == diagnostic


@pytest.mark.parametrize(("old_id", "old_content"), [("v", "stale"), ("0", "stale"), ("0", "text 0")])
async def test_accumulator_does_not_reassess_revoked_evidence(pipeline, monkeypatch, old_id, old_content):
    _, retriever = pipeline
    assess = AsyncMock(return_value=(False, "missing evidence", ["follow up", "must not run"]))
    monkeypatch.setattr(up.EvidenceAccumulator, "_assess_evidence", assess)
    kept = Document(id="kept", content="original", metadata={"media_id": 7, "retrieval_mode": "fts"})

    async def retrieve(**kwargs):
        if kwargs["query"] == "follow up":
            kwargs["config"].vector_selection.invalidated = True
            replacements = [replace(kept, id=str(i), content=f"text {i}") for i in range(3)]
            return [*replacements, replace(kept, content="duplicate")]
        return [
            Document(id=old_id, content=old_content, metadata={"media_id": 7, "retrieval_mode": "vector"}),
            kept,
        ]

    retriever.retrieve.side_effect = retrieve
    result = await _run([7], search_mode="hybrid", top_k=4, enable_evidence_accumulation=True)
    assert {doc["id"]: doc["content"] for doc in result.documents} == {
        "0": "text 0",
        "1": "text 1",
        "2": "text 2",
        "kept": "original",
    }, result.errors
    assert all(doc["metadata"]["retrieval_mode"] == "fts" for doc in result.documents)
    assert result.metadata["evidence_accumulation"]["docs_added"] == 3
    assert retriever.retrieve.await_count == 2
    assess.assert_awaited_once()
    assert result.metadata["evidence_accumulation"]["stop_reason"] == "media_vector_selection_changed"


async def test_unselected_accumulation_keeps_original_call_signature(pipeline, monkeypatch):
    cache, retriever = pipeline
    cache.return_value = None
    accumulate = AsyncMock(
        return_value=SimpleNamespace(
            documents=retriever.retrieve.return_value,
            total_rounds=1,
            is_sufficient=True,
            sufficiency_reason="",
            metadata={},
        )
    )
    monkeypatch.setattr(up, "EvidenceAccumulator", MagicMock(return_value=SimpleNamespace(accumulate=accumulate)))

    result = await _run(None, search_mode="hybrid", enable_evidence_accumulation=True)
    assert accumulate.await_count == 1, result.errors
    assert "filter_documents" not in accumulate.await_args.kwargs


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

    async def retrieve(**kwargs):
        if kwargs["query"] == "rewrite":
            kwargs["config"].vector_selection.invalidated = True
            return []
        return [Document(id="v", content="stale", metadata={"media_id": 7, "retrieval_mode": "vector"})]

    retriever.retrieve.side_effect = retrieve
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
    assert not result.documents
    assert extra["config"].workspace_vector_scope
    assert extra["config"].vector_selection is base["config"].vector_selection
