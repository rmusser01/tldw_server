"""Workspace selections must survive every query variant, including HyDE."""

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from tldw_Server_API.app.core.RAG.rag_service import post_generation_verifier as verifier
from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as up
from tldw_Server_API.app.core.RAG.rag_service.database_retrievers import MediaDBRetriever, RetrievalConfig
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
    # A real retriever, as the pipeline shares it: its own config never names the workspace.
    media = MediaDBRetriever(None, RetrievalConfig(use_vector=False), media_db=object())
    monkeypatch.setattr(media, "retrieve_hybrid", AsyncMock(return_value=[]))
    retriever.retrievers = {DataSource.MEDIA_DB: media}
    monkeypatch.setattr(up, "get_shared_cache", cache)
    monkeypatch.setattr(up, "MultiDatabaseRetriever", MagicMock(return_value=retriever))
    return cache, retriever


async def _run(ids, *, top_k=1, query="selected evidence", workspace_id="research-1", **kwargs):
    options = {
        "query": query,
        "sources": ["media_db"],
        "workspace_id": workspace_id,
        "include_media_ids": ids,
        "top_k": top_k,
        "enable_cache": True,
        "adaptive_cache": False,
        "enable_generation": False,
        "enable_reranking": False,
    }
    return await up.unified_rag_pipeline(**{**options, **kwargs})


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


def _sources(call):
    """The retriever takes names as well as members, and a name must not slip past a comparison."""
    return [DataSource(source) for source in call["sources"]]


class _Generator:
    contexts: list[str] = []

    def __init__(self, *args, **kwargs):
        pass

    async def generate(self, **kwargs):
        self.contexts.append(str(kwargs.get("context")))
        return {"answer": "The answer is 42."}


@pytest.fixture
def answered(pipeline, monkeypatch, tmp_path):
    """Answer without a provider, and record the evidence each claim check is offered."""
    _, retriever = pipeline
    evidence = []

    async def run(*, retrieve_fn=None, **kwargs):
        if retrieve_fn is not None:
            evidence.append(await retrieve_fn("the claim", 5))
        return {"claims": [], "summary": {"supported": 0, "refuted": 1, "nei": 0}}

    engine = MagicMock(run=run)
    for module in (up, verifier):
        monkeypatch.setattr(module, "_resolve_claims_engine", lambda: lambda analyze: engine)
        monkeypatch.setattr(module, "AnswerGenerator", _Generator)
    monkeypatch.setattr(up, "multi_strategy_expansion", AsyncMock(return_value=[]))
    monkeypatch.setattr(verifier, "multi_strategy_expansion", AsyncMock(return_value=["variant"]))
    monkeypatch.setattr(verifier, "MultiDatabaseRetriever", MagicMock(return_value=retriever))
    missing = SimpleNamespace(present=set(), missing={"42"}, union_source_numbers=set())
    monkeypatch.setattr(up, "check_numeric_fidelity", lambda *_: missing)
    monkeypatch.setattr(_Generator, "contexts", [])
    path = str(tmp_path / "media.db")
    verify = {"media_db_path": path, "enable_post_verification": True, "adaptive_unsupported_threshold": 0.1}
    stages = {
        "numeric": {"media_db_path": path, "enable_numeric_fidelity": True, "numeric_fidelity_behavior": "retry"},
        "claims": {"enable_claims": True},
        "verifier": {**verify, "adaptive_max_retries": 1},
        "rerun": {
            **verify,
            "adaptive_max_retries": 0,
            "adaptive_rerun_on_low_confidence": True,
            "adaptive_rerun_include_generation": True,
        },
    }

    async def run_stage(stage, ids, **kwargs):
        return await _run(ids, search_mode="hybrid", top_k=4, enable_generation=True, **stages[stage], **kwargs)

    return run_stage, evidence


@pytest.mark.parametrize("stage", ["numeric", "claims", "verifier", "rerun"])
@pytest.mark.parametrize("changed", [False, True])
async def test_passes_after_the_answer_keep_the_sources_and_the_pin(pipeline, answered, stage, changed):
    """A check of the answer must not read more of the library than the answer could."""
    _, retriever = pipeline
    run_stage, evidence = answered
    calls = []

    async def retrieve(**kwargs):
        calls.append(kwargs)
        if len(calls) > 1 and changed:
            kwargs["config"].vector_selection.invalidated = True
            kwargs["config"].vector_selection.diagnostic = {"code": "media_vector_selection_changed", "media_ids": [7]}
        name = f"pass {len(calls)}"
        return [
            Document(id=f"{name} v", content=f"{name} vector", metadata={"media_id": 7, "retrieval_mode": "vector"}),
            Document(id=f"{name} t", content=f"{name} text", metadata={"media_id": 7, "retrieval_mode": "fts"}),
        ]

    retriever.retrieve.side_effect = retrieve
    result = await run_stage(stage, [7])

    # The verifier checks the claim, then repairs with the query and one rewrite of it.
    if stage != "rerun":  # A rerun also searches query variants of its own.
        assert len(calls) == {"numeric": 2, "claims": 2, "verifier": 4}[stage], result.errors
    retriever.retrievers[DataSource.MEDIA_DB].retrieve_hybrid.assert_not_awaited()
    for call in calls:
        assert call["allowed_media_ids"] == [7]
        assert _sources(call) == [DataSource.MEDIA_DB]
        assert call["config"].workspace_vector_scope
        assert call["config"].vector_selection is not None
    pins = [call["config"].vector_selection for call in calls]
    if stage == "rerun":  # Claim, whole new request with its own pin, claim.
        assert pins[0] is pins[1] is pins[-1] is not pins[2]
        assert all(pin is pins[2] for pin in pins[2:-1]) and len(pins) >= 4
    else:
        assert all(pin is pins[0] for pin in pins)
    if changed:
        assert result.metadata["media_vector_search"]["code"] == "media_vector_selection_changed"
        for documents in evidence:
            assert documents and all(doc.metadata["retrieval_mode"] == "fts" for doc in documents)
        if stage == "verifier":
            assert "vector" in _Generator.contexts[0] and "vector" not in _Generator.contexts[1]
        if stage == "numeric":
            assert {doc["id"] for doc in result.documents} == {"pass 1 t", "pass 2 t"}
    elif stage == "numeric":
        assert len(result.documents) == 4


@pytest.mark.parametrize("changed", [False, True])
async def test_numeric_retry_rebuilds_strips_only_from_evidence_the_pin_still_allows(pipeline, answered, changed):
    """The retry reselects strips from saved candidates, which its own search may have revoked."""
    _, retriever = pipeline
    run_stage, _ = answered
    calls = []

    async def retrieve(**kwargs):
        calls.append(kwargs)
        number = len(calls)
        if number > 1 and changed:
            kwargs["config"].vector_selection.invalidated = True
        return [
            Document(id=f"v{number}", content=f"query vector {number}", metadata={"media_id": 7, "retrieval_mode": "vector"}),
            Document(id=f"t{number}", content=f"query text {number}", metadata={"media_id": 7, "retrieval_mode": "fts"}),
            # Both passes find this chunk, first by vector and then by text.
            Document(
                id="both",
                content=f"query both {number}",
                score=2 - number,
                metadata={"media_id": 7, "retrieval_mode": "vector" if number == 1 else "fts"},
            ),
            Document(
                id="saved",
                content=f"query saved {number}",
                score=number,
                metadata={"media_id": 7, "retrieval_mode": "fts"},
            ),
        ]

    retriever.retrieve.side_effect = retrieve
    result = await run_stage("numeric", [7], enable_knowledge_strips=True, strip_min_relevance=0.0)

    assert len(calls) == 2 and len(_Generator.contexts) == 2, result.errors
    assert "query vector 1" in _Generator.contexts[0]
    kept = {"t1", "t2", "both", "saved"} | (set() if changed else {"v1", "v2"})
    assert {doc["metadata"]["original_doc_id"] for doc in result.documents} == kept
    # Text outlives a revoked vector, so it wins a same-ID collision despite the lower score.
    assert "query both 2" in _Generator.contexts[1] and "query both 1" not in _Generator.contexts[1]
    # Saved text may already be redacted, so raw text from the retry never replaces it.
    assert "query saved 1" in _Generator.contexts[1] and "query saved 2" not in _Generator.contexts[1]
    assert ("query vector" in _Generator.contexts[1]) != changed


@pytest.mark.parametrize("stage", ["numeric", "claims", "verifier", "rerun"])
async def test_passes_after_the_answer_never_search_media_the_workspace_did_not_name(pipeline, answered, stage):
    """A workspace with only notes selected gives no permission to read the owner's Media."""
    _, retriever = pipeline
    run_stage, _ = answered
    result = await run_stage(stage, [], sources=["media_db", "notes"], include_note_ids=["note"])
    media = retriever.retrievers[DataSource.MEDIA_DB]
    media.retrieve_hybrid.assert_not_awaited()
    for call in retriever.retrieve.await_args_list:
        assert DataSource.MEDIA_DB not in _sources(call.kwargs), result.errors
        assert call.kwargs["allowed_note_ids"] == ["note"]


async def test_ordinary_requests_keep_their_passes_after_the_answer(pipeline, answered, monkeypatch):
    _, retriever = pipeline
    run_stage, _ = answered
    await run_stage("numeric", [7], workspace_id=None)
    retry = retriever.retrieve.await_args.kwargs
    assert retry.keys() == {"query", "sources", "config", "index_namespace"}
    assert not retry["config"].workspace_vector_scope and retry["config"].vector_selection is None

    media = retriever.retrievers[DataSource.MEDIA_DB]
    await run_stage("claims", [7], workspace_id=None)
    assert media.retrieve_hybrid.await_args.kwargs == {"query": "the claim", "alpha": 0.7}

    build = MagicMock(side_effect=verifier.PostGenerationVerifier)
    monkeypatch.setattr(up, "PostGenerationVerifier", build)
    retriever.retrieve.reset_mock()
    await run_stage("verifier", [7], workspace_id=None)
    assert "selected" not in build.call_args.kwargs
    assert retriever.retrieve.await_count == 1


async def test_research_searches_share_the_sources_and_the_pin(pipeline, monkeypatch):
    """The research loop builds its own searches, so the pin must travel with the request scope."""
    from tldw_Server_API.app.core.RAG.rag_service import database_retrievers, research_agent
    from tldw_Server_API.app.core.RAG.rag_service.query_classifier import QueryClassification

    _, retriever = pipeline
    calls = []

    async def retrieve(**kwargs):
        calls.append(kwargs)
        kwargs["config"].vector_selection.invalidated = len(calls) == 2
        return [
            Document(id=f"v{len(calls)}", content="vector", metadata={"media_id": 7, "retrieval_mode": "vector"}),
            Document(id=f"t{len(calls)}", content="text", metadata={"media_id": 7, "retrieval_mode": "fts"}),
        ]

    retriever.retrieve.side_effect = retrieve
    retriever.__enter__.return_value = retriever
    monkeypatch.setattr(database_retrievers, "MultiDatabaseRetriever", MagicMock(return_value=retriever))
    classified = QueryClassification(search_local_db=True, standalone_query="selected evidence")
    monkeypatch.setattr(up, "classify_and_reformulate", AsyncMock(return_value=classified))
    plan = [("local_db_search", {"query": "first"}), ("local_db_search", {"query": "second"}), ("done", {})]
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call_async",
        AsyncMock(side_effect=[json.dumps({"action": name, "params": params}) for name, params in plan]),
    )
    assert research_agent.research_loop is up.research_loop

    result = await _run(
        [7],
        search_mode="hybrid",
        top_k=4,
        enable_query_classification=True,
        enable_research_loop=True,
        research_max_iterations=3,
        enable_pre_retrieval_clarification=False,
    )
    assert [call["query"] for call in calls] == ["first", "second"], result.errors
    assert all(call["allowed_media_ids"] == [7] and call["config"].workspace_vector_scope for call in calls)
    assert calls[0]["config"].vector_selection is calls[1]["config"].vector_selection is not None
    assert {doc["id"] for doc in result.documents} == {"t1", "t2"}


@pytest.mark.parametrize(("ids", "workspace"), [([7], "research-1"), ([], "research-1"), ([7], None)])
async def test_agentic_search_of_a_workspace_stays_inside_its_pin(answered, pipeline, monkeypatch, ids, workspace):
    from tldw_Server_API.app.core.RAG.rag_service import agentic_chunker, claims, generation, guardrails
    from tldw_Server_API.app.core.RAG.rag_service.request_resolution import ResolvedRAGRequest

    _, retriever = pipeline
    monkeypatch.setattr(agentic_chunker, "MultiDatabaseRetriever", MagicMock(return_value=retriever))
    monkeypatch.setattr(generation, "AnswerGenerator", _Generator)
    monkeypatch.setattr(claims, "ClaimsEngine", MagicMock(return_value=verifier._resolve_claims_engine()(None)))
    monkeypatch.setattr(guardrails, "check_numeric_fidelity", up.check_numeric_fidelity)
    media = retriever.retrievers[DataSource.MEDIA_DB]
    payload = {"query": "query", "sources": ["media_db"], "search_mode": "hybrid", "top_k": 2, "include_media_ids": ids}
    result = await agentic_chunker.agentic_rag_pipeline(
        query="query",
        sources=["media_db"],
        media_db_path="unused.db",
        search_mode="hybrid",
        enable_generation=True,
        enable_citations=False,
        enable_numeric_fidelity=True,
        numeric_fidelity_behavior="retry",
        enable_claims=True,
        resolved_request=ResolvedRAGRequest(
            query="query",
            strategy="agentic",
            payload={**payload, "workspace_id": workspace},
            index_namespace=None,
            rag_profile="fast",
            user_id="17",
            feedback_user_id="17",
        ),
    )
    calls = [call.kwargs for call in retriever.retrieve.await_args_list]
    if not ids:
        assert not calls and not result.documents
        media.retrieve_hybrid.assert_not_awaited()
    elif workspace is None:
        assert len(calls) == 2  # Coarse and numeric.
        assert calls[1].keys() == {"query", "sources", "config", "index_namespace"}
        assert all(call["config"].vector_selection is None for call in calls)
    else:
        assert len(calls) == 3  # Coarse, numeric and claim.
        media.retrieve_hybrid.assert_not_awaited()
        pin = calls[0]["config"].vector_selection
        assert pin is not None and all(call["config"].vector_selection is pin for call in calls)
        assert all(call["allowed_media_ids"] == [7] for call in calls)
