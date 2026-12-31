import types

import pytest

import tldw_Server_API.app.core.RAG.rag_service.unified_pipeline as up
from tldw_Server_API.app.core.Chat.Chat_Deps import ChatProviderError
from tldw_Server_API.app.core.exceptions import LLMPolicyRefusal, LLMQuotaExceededError
from tldw_Server_API.app.core.RAG.rag_service.result_model import RAGResult
from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document


def test_single_pdf_prompt_order_preserves_original_citation_ids():
    from tldw_Server_API.app.core.RAG.rag_service.pipeline.generation import _numbered_context

    docs = [
        Document(id=str(pos), content="part", source=DataSource.MEDIA_DB,
                 metadata={"media_id": "8", "media_type": "pdf", "start_char": pos, "end_char": pos + 4})
        for pos in (47, 12, 91)
    ]
    assert _numbered_context(docs) == [(2, docs[1]), (1, docs[0]), (3, docs[2])]
    assert docs[0].id == "47"
    docs[1].metadata["media_id"] = "9"
    assert _numbered_context(docs) == list(enumerate(docs, 1))
    docs[1].metadata.pop("media_id")
    assert _numbered_context(docs) == list(enumerate(docs, 1))


class FakeRetriever:
    def __init__(self, *args, **kwargs):
        self.retrievers = {}

    async def retrieve(self, query: str, sources=None, config=None, index_namespace=None, **kwargs):
        return [
            Document(id="m1", content="First doc with content", source=DataSource.MEDIA_DB, metadata={}, score=0.6),
            Document(id="m2", content="Second doc with content", source=DataSource.MEDIA_DB, metadata={}, score=0.5),
        ]


class FakeTwoTierReranker:
    def __init__(self, *args, **kwargs):
             # Force gating
        self.last_metadata = {"gated": True, "top_doc_prob": 0.1}

    async def rerank(self, query, documents, original_scores=None):
        # return original as scored docs (simplified)
        return [types.SimpleNamespace(document=d, rerank_score=getattr(d, "score", 0.0)) for d in documents]


class FakeAnswerGenerator:
    def __init__(self, *args, **kwargs):
        pass

    async def generate(self, *, query: str, context: str, prompt_template=None, max_tokens=None, temperature=None):
        # Distinguish calls by prompt content to simulate draft/refine
        if "CRITIQUE:" in context:
            return {"answer": "refined answer"}
        return {"answer": "draft answer"}


class ManyDocRetriever:
    def __init__(self, *args, **kwargs):
        self.retrievers = {}

    async def retrieve(self, query: str, sources=None, config=None, index_namespace=None, **kwargs):
        return [
            Document(
                id=f"m{i}",
                content=f"Document {i}",
                source=DataSource.MEDIA_DB,
                metadata={},
                score=1.0 - (i * 0.01),
            )
            for i in range(7)
        ]


@pytest.mark.asyncio
async def test_abstention_ask_behavior(monkeypatch):
    # Patch retriever and reranker
    monkeypatch.setattr(up, "MultiDatabaseRetriever", FakeRetriever)
    # create_reranker is imported symbol in unified_pipeline
    monkeypatch.setattr(up, "create_reranker", lambda *a, **k: FakeTwoTierReranker())

    res = await up.unified_rag_pipeline(
        query="What is the thing?",
        sources=["media_db"],
        enable_cache=False,
        search_mode="hybrid",
        enable_reranking=True,
        reranking_strategy="two_tier",
        enable_generation=True,
        enable_abstention=True,
        abstention_behavior="ask",
        top_k=3,
    )
    # Gated → abstention path should provide a clarifying answer
    ga = getattr(res, "generated_answer", None) or (res.get("generated_answer") if isinstance(res, dict) else None)
    assert ga and ("clarify" in ga.lower() or "clarification" in ga.lower())


@pytest.mark.asyncio
async def test_multi_turn_synthesis_happy_path(monkeypatch):
    from unittest.mock import Mock

    from tldw_Server_API.app.core.LLM_Calls import Summarization_General_Lib as sgl

    critique = Mock(return_value="Add supporting evidence.")
    monkeypatch.setattr(sgl, "analyze", critique)
    monkeypatch.setattr(up, "MultiDatabaseRetriever", FakeRetriever)
    monkeypatch.setattr(up, "AnswerGenerator", FakeAnswerGenerator)

    res = await up.unified_rag_pipeline(
        query="Explain topic X",
        sources=["media_db"],
        enable_cache=False,
        enable_reranking=False,
        enable_generation=True,
        enable_multi_turn_synthesis=True,
        synthesis_time_budget_sec=5.0,
        synthesis_draft_tokens=64,
        synthesis_refine_tokens=64,
        top_k=3,
    )
    critique.assert_called_once()
    prompt = critique.call_args.kwargs["input_data"]
    assert "draft answer" in prompt and "First doc with content" in prompt

    # Expect refined answer and synthesis metadata
    ga = getattr(res, "generated_answer", None) or (res.get("generated_answer") if isinstance(res, dict) else None)
    md = getattr(res, "metadata", None) or (res.get("metadata") if isinstance(res, dict) else {})
    assert ga == "refined answer"
    syn = md.get("synthesis") if isinstance(md, dict) else None
    assert isinstance(syn, dict) and syn.get("enabled") is True
    assert set((syn.get("durations") or {}).keys()) == {"draft", "critique", "refine"}


@pytest.mark.asyncio
async def test_generation_uses_explicit_provider_and_model(monkeypatch):
    monkeypatch.setattr(up, "MultiDatabaseRetriever", FakeRetriever)

    captured: dict[str, object] = {}

    class CapturingAnswerGenerator:
        def __init__(self, *args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs

        async def generate(self, *, query: str, context: str, prompt_template=None, max_tokens=None, temperature=None):
            captured["context"] = context
            return {
                "answer": "provider-model-ok",
                "provider": "anthropic",
                "model": "claude-3-5-haiku-latest",
                "tokens_used": 22,
                "generation_time": 0.12,
            }

    monkeypatch.setattr(up, "AnswerGenerator", CapturingAnswerGenerator)

    res = await up.unified_rag_pipeline(
        query="Use selected provider/model",
        sources=["media_db"],
        enable_cache=False,
        enable_reranking=False,
        enable_generation=True,
        generation_provider="anthropic",
        generation_model="claude-3-5-haiku-latest",
        top_k=2,
    )

    init_kwargs = captured.get("kwargs")
    assert isinstance(init_kwargs, dict)
    assert init_kwargs.get("provider") == "anthropic"
    assert init_kwargs.get("model") == "claude-3-5-haiku-latest"
    ga = getattr(res, "generated_answer", None) or (res.get("generated_answer") if isinstance(res, dict) else None)
    assert ga == "provider-model-ok"
    md = getattr(res, "metadata", None) or (res.get("metadata") if isinstance(res, dict) else {})
    assert md.get("provider") == "anthropic"
    assert md.get("model") == "claude-3-5-haiku-latest"
    assert md.get("tokens_used") == 22
    assert md.get("generation_time") == 0.12


@pytest.mark.asyncio
async def test_standard_generation_routes_through_generation_executor(monkeypatch):
    monkeypatch.setattr(up, "MultiDatabaseRetriever", FakeRetriever)
    monkeypatch.setattr(up, "AnswerGenerator", FakeAnswerGenerator)

    captured: dict[str, object] = {}

    async def fake_execute_generation_phase(
        *,
        resolved_request,
        retrieval_plan,
        derived_evidence,
        generate_answer_fn,
        generation_context,
    ):
        captured["resolved_request"] = resolved_request
        captured["retrieval_plan"] = retrieval_plan
        captured["derived_evidence"] = derived_evidence
        captured["generate_answer_fn"] = generate_answer_fn
        captured["generation_context"] = generation_context
        return RAGResult(
            documents=list(derived_evidence.documents),
            query=resolved_request.query,
            metadata={"model": "stub"},
            chunk_citations=[{"id": "doc-1"}],
            verification_report={"ok": True},
            generated_answer="executor answer",
        )

    monkeypatch.setattr(up, "execute_generation_phase", fake_execute_generation_phase)

    res = await up.unified_rag_pipeline(
        query="Use executor path",
        sources=["media_db"],
        enable_cache=False,
        enable_reranking=False,
        enable_generation=True,
        generation_prompt="concise",
        max_generation_tokens=64,
        top_k=2,
    )

    resolved_request = captured.get("resolved_request")
    derived_evidence = captured.get("derived_evidence")

    assert resolved_request is not None
    assert getattr(resolved_request, "query", None) == "Use executor path"
    assert getattr(resolved_request, "payload", {}).get("generation_prompt") == "concise"
    assert getattr(resolved_request, "payload", {}).get("max_generation_tokens") == 64
    assert captured.get("retrieval_plan") is not None
    assert derived_evidence is not None
    assert len(getattr(derived_evidence, "documents", [])) == 2
    assert captured.get("generation_context") == "[1] Page location unavailable\nFirst doc with content\n\n[2] Page location unavailable\nSecond doc with content"

    ga = getattr(res, "generated_answer", None) or (res.get("generated_answer") if isinstance(res, dict) else None)
    md = getattr(res, "metadata", None) or (res.get("metadata") if isinstance(res, dict) else {})
    assert ga == "executor answer"
    assert md.get("chunk_citations") == [{"id": "doc-1"}]


@pytest.mark.asyncio
async def test_generation_keeps_full_retrieval_set_when_executor_returns_smaller_document_sample(monkeypatch):
    monkeypatch.setattr(up, "MultiDatabaseRetriever", ManyDocRetriever)
    monkeypatch.setattr(up, "AnswerGenerator", FakeAnswerGenerator)

    async def fake_execute_generation_phase(
        *,
        resolved_request,
        retrieval_plan,
        derived_evidence,
        generate_answer_fn,
        generation_context,
    ):
        assert retrieval_plan is not None
        assert generation_context == "\n\n".join(
            f"[{index + 1}] Page location unavailable\nDocument {index}" for index in range(5)
        )
        return RAGResult(
            documents=list(derived_evidence.documents[:5]),
            query=resolved_request.query,
            metadata={"provider": "stub"},
            chunk_citations=[{"id": "doc-1"}],
            verification_report={"ok": True},
            generated_answer="executor answer",
        )

    monkeypatch.setattr(up, "execute_generation_phase", fake_execute_generation_phase)

    res = await up.unified_rag_pipeline(
        query="Keep all docs",
        sources=["media_db"],
        enable_cache=False,
        enable_reranking=False,
        enable_generation=True,
        top_k=7,
    )

    docs = getattr(res, "documents", None) or (res.get("documents") if isinstance(res, dict) else None)
    assert len(docs) == 7
    assert [doc["id"] if isinstance(doc, dict) else doc.id for doc in docs] == [f"m{i}" for i in range(7)]


@pytest.mark.asyncio
async def test_structured_response_generation_uses_writer_transformed_context(monkeypatch):
    monkeypatch.setattr(up, "MultiDatabaseRetriever", FakeRetriever)

    monkeypatch.setattr(up, "format_context_xml", lambda chunks: "XML::" + "|".join(chunk["content"] for chunk in chunks))
    monkeypatch.setattr(up, "build_writer_system_prompt", lambda mode, max_generation_tokens: f"SYSTEM::{mode}::{max_generation_tokens}")
    monkeypatch.setattr(up, "build_writer_user_prompt", lambda query, context_xml: f"USER::{query}::{context_xml}")
    monkeypatch.setattr(up, "get_writer_depth_policy", lambda **kwargs: {"mode": kwargs["mode"], "max_generation_tokens": kwargs["max_generation_tokens"]})

    captured: dict[str, object] = {}

    class CapturingStructuredAnswerGenerator:
        def __init__(self, *args, **kwargs):
            pass

        async def generate(self, *, query: str, context: str, prompt_template=None, max_tokens=None, temperature=None):
            captured["context"] = context
            captured["prompt_template"] = prompt_template
            return {"answer": "writer answer"}

    monkeypatch.setattr(up, "AnswerGenerator", CapturingStructuredAnswerGenerator)

    res = await up.unified_rag_pipeline(
        query="Use writer context",
        sources=["media_db"],
        enable_cache=False,
        enable_reranking=False,
        enable_generation=True,
        enable_structured_response=True,
        generation_prompt="base prompt",
        top_k=2,
    )

    assert captured["context"] == "USER::Use writer context::XML::First doc with content|Second doc with content"
    assert captured["prompt_template"] == "base prompt\n\nSYSTEM::balanced::4096"
    ga = getattr(res, "generated_answer", None) or (res.get("generated_answer") if isinstance(res, dict) else None)
    assert ga == "writer answer"


_AURORA = "Aurora lights glow over the horizon."
_WEATHER = "Clouds form above the mountains."
_SECOND = "Aurora colors vary with altitude."


def _numbered(*passages: str) -> str:
    """Write passages the way generation numbers them when no page is known."""
    return "\n\n".join(f"[{number}] Page location unavailable\n{text}" for number, text in enumerate(passages, 1))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("enabled", "contents", "selected"),
    [
        pytest.param(True, [_WEATHER], {}, id="all-rejected"),
        pytest.param(True, [_WEATHER, f"{_AURORA} {_WEATHER}"], {1: _AURORA}, id="one-match"),
        pytest.param(True, [_AURORA, _SECOND], {0: _AURORA, 1: _SECOND}, id="all-match"),
        pytest.param(True, [], {}, id="no-input"),
        pytest.param(False, [_WEATHER], {0: _WEATHER}, id="disabled"),
    ],
)
async def test_pipeline_generates_and_cites_only_retained_strips(
    monkeypatch: pytest.MonkeyPatch, enabled: bool, contents: list[str], selected: dict[int, str]
) -> None:
    """Strip selection constrains generated context, source diagnostics and both citation views."""
    from unittest.mock import AsyncMock, Mock

    documents = [
        Document(
            id=f"chunk-{i}",
            content=content,
            score=0.9 - 0.1 * i,
            metadata={"title": f"Article {i}"},
            source_document_id=f"source-{i}",
            source_document_metadata={"title": f"Source title {i}"},
            page_number=i + 1,
        )
        for i, content in enumerate(contents)
    ]
    retriever = Mock(retrievers={DataSource.MEDIA_DB: object()}, retrieve=AsyncMock(return_value=documents))
    monkeypatch.setattr(up, "MultiDatabaseRetriever", Mock(return_value=retriever))
    contexts: list[str] = []

    async def record_generation(*, context: str, **_kwargs: object) -> dict[str, str]:
        contexts.append(context)
        return {"answer": "Recorded."}

    monkeypatch.setattr(up, "AnswerGenerator", Mock(return_value=Mock(generate=record_generation)))
    result = await up.unified_rag_pipeline(
        query="aurora",
        sources=["media_db"],
        enable_cache=False,
        enable_reranking=False,
        enable_generation=True,
        enable_citations=True,
        enable_chunk_citations=True,
        include_retrieval_diagnostics=True,
        enable_knowledge_strips=enabled,
        strip_size_tokens=5,
        strip_min_relevance=0.9,
    )

    metadata = result.metadata
    assert contexts == ([_numbered(*selected.values())] if selected else [])
    if not selected:
        assert result.generated_answer is None
        assert metadata["answer_generation_skipped"] == "no_documents"
    if enabled and contents:
        assert metadata["knowledge_strips"]["resulting_docs"] == len(selected)
        assert metadata["knowledge_strips"]["filtered_strips"] == len(selected)
    else:
        assert "knowledge_strips" not in metadata

    ids = [f"chunk-{i}_filtered" if enabled else f"chunk-{i}" for i in selected]
    assert [doc["id"] for doc in result.documents] == ids
    assert metadata["documents_retrieved"] == len(selected)
    assert metadata["source_status"]["media_db"]["count"] == len(selected)
    assert [d["id"] for d in metadata.get("why_these_sources", {}).get("top_contexts", [])] == ids
    assert list(metadata.get("inline_citations", {}).values()) == ids
    assert metadata.get("citation_map", {}) == {f"source-{i}": [chunk] for i, chunk in zip(selected, ids, strict=True)}
    assert [c["chunk_id"] for c in metadata.get("chunk_citations", [])] == ids
    assert [c["chunk_id"] for c in result.citations if c["type"] == "chunk"] == ids
    assert [c["location"] for c in metadata.get("chunk_citations", [])] == [f"Page {i + 1}" for i in selected]
    assert len(metadata.get("academic_citations", [])) == len(selected)
    for i in selected:
        assert any(f"Source title {i}" in citation for citation in metadata["academic_citations"])
    if enabled:
        assert _WEATHER not in repr(result.citations)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("matches", "diagnostics"),
    [(False, True), (True, True), (True, False)],
    ids=["retry-rejected", "retry-adopted", "retry-no-diagnostics"],
)
async def test_adaptive_rerun_keeps_strip_selection(
    monkeypatch: pytest.MonkeyPatch, matches: bool, diagnostics: bool
) -> None:
    """Broader retrieval must not loosen the evidence policy on a low-confidence retry."""
    from unittest.mock import AsyncMock, Mock

    retry = "Aurora lights appear in the north."
    initial = Document("initial", _AURORA, {}, score=1.0)
    candidates = [Document("partial", _SECOND, {}, score=0.9)]
    if matches:
        candidates.extend(
            [
                Document("retry", f"{retry} {_WEATHER}", {}, score=0.8),
                Document("extra", _AURORA, {}, score=0.7),
            ]
        )
    retrievers = [
        Mock(retrievers={DataSource.MEDIA_DB: object()}, retrieve=AsyncMock(return_value=documents))
        for documents in ([initial], candidates)
    ]
    monkeypatch.setattr(up, "MultiDatabaseRetriever", Mock(side_effect=retrievers))
    monkeypatch.setattr(up, "multi_strategy_expansion", AsyncMock(return_value=[]))
    contexts: list[str] = []

    async def echo_context(*, context: str, **_kwargs: object) -> dict[str, str]:
        contexts.append(context)
        return {"answer": context}

    monkeypatch.setattr(up, "AnswerGenerator", Mock(return_value=Mock(generate=echo_context)))
    verification = [
        types.SimpleNamespace(
            fixed=False,
            unsupported_ratio=ratio,
            total_claims=1,
            unsupported_count=int(ratio),
            reason="test",
            claims=None,
            summary=None,
        )
        for ratio in (1.0, 0.0)
    ]
    verifier = Mock(verify_and_maybe_fix=AsyncMock(side_effect=verification))
    monkeypatch.setattr(up, "PostGenerationVerifier", Mock(return_value=verifier))

    result = await up.unified_rag_pipeline(
        query="aurora lights",
        sources=["media_db"],
        search_mode="fts",
        enable_cache=False,
        enable_reranking=False,
        enable_generation=True,
        enable_citations=True,
        enable_chunk_citations=True,
        include_retrieval_diagnostics=diagnostics,
        enable_knowledge_strips=True,
        strip_size_tokens=5,
        strip_min_relevance=0.9,
        max_strips=1,
        enable_post_verification=True,
        adaptive_rerun_on_low_confidence=True,
    )

    expected_id = "retry_filtered" if matches else "initial_filtered"
    retrievers[1].retrieve.assert_awaited()
    assert contexts == ([_numbered(_AURORA), _numbered(retry)] if matches else [_numbered(_AURORA)])  # nosec B101 - pytest assertion
    assert result.generated_answer == contexts[-1]  # nosec B101 - pytest assertion
    assert result.metadata["adaptive_rerun"]["adopted"] is matches  # nosec B101 - pytest assertion
    assert [doc["id"] for doc in result.documents] == [expected_id]  # nosec B101 - pytest assertion
    assert [c["chunk_id"] for c in result.citations if c["type"] == "chunk"] == [expected_id]  # nosec B101 - pytest assertion
    assert result.metadata["knowledge_strips"]["total_strips"] == (4 if matches else 1)  # nosec B101 - pytest assertion
    assert result.metadata["knowledge_strips"]["filtered_strips"] == 1  # nosec B101 - pytest assertion
    if diagnostics:
        assert result.metadata["source_status"]["media_db"]["count"] == 1  # nosec B101 - pytest assertion
    top = result.metadata.get("why_these_sources", {}).get("top_contexts", [])
    assert [doc["id"] for doc in top] == ([expected_id] if diagnostics else [])  # nosec B101 - pytest assertion


_NUMERIC = "Aurora lights appeared 99 times."
_PARTIAL_NUMERIC = "Clouds appeared 99 times."
_CANNED = {"answer": "Canned 99.", "provider": "fallback"}
_PROVIDER_DOWN = ChatProviderError("down", provider="provider-2")
_LIMIT_REACHED = LLMQuotaExceededError(category="tokens", current=10, limit=10, message="limit reached", retry_after=60)
_REFUSED = LLMPolicyRefusal("refused")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("enabled", "limit", "supplement", "retained", "failed_reply"),
    [
        pytest.param(True, 2, _PARTIAL_NUMERIC, None, None, id="no-qualifying-supplement"),
        pytest.param(True, 2, f"{_NUMERIC} {_WEATHER}", _NUMERIC, None, id="retained-supplement"),
        pytest.param(True, 2, _NUMERIC, _NUMERIC, {"answer": ""}, id="no-replacement-answer"),
        pytest.param(True, 2, _NUMERIC, _NUMERIC, {"answer": " "}, id="blank-answer"),
        pytest.param(True, 2, _NUMERIC, _NUMERIC, _CANNED, id="canned-answer"),
        pytest.param(True, 2, _NUMERIC, _NUMERIC, _LIMIT_REACHED, id="limit-reached"),
        pytest.param(True, 2, _NUMERIC, _NUMERIC, _PROVIDER_DOWN, id="provider-down"),
        pytest.param(True, 2, _NUMERIC, _NUMERIC, _REFUSED, id="refused"),
        pytest.param(True, 1, _NUMERIC, None, None, id="strip-limit"),
        pytest.param(False, 2, _PARTIAL_NUMERIC, _PARTIAL_NUMERIC, None, id="disabled"),
        pytest.param(False, 2, _NUMERIC, _NUMERIC, {"answer": " "}, id="disabled-blank-answer"),
        pytest.param(False, 2, _NUMERIC, _NUMERIC, _CANNED, id="disabled-canned-answer"),
        pytest.param(False, 2, _NUMERIC, _NUMERIC, _LIMIT_REACHED, id="disabled-limit-reached"),
        pytest.param(False, 2, _NUMERIC, _NUMERIC, _PROVIDER_DOWN, id="disabled-provider-down"),
        pytest.param(False, 2, _NUMERIC, _NUMERIC, _REFUSED, id="disabled-refused"),
    ],
)
async def test_numeric_retry_obeys_strip_selection(
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
    limit: int,
    supplement: str,
    retained: str | None,
    failed_reply: dict[str, str] | Exception | None,
) -> None:
    """A targeted search for a missing number still has to qualify against the original query."""
    from unittest.mock import AsyncMock, Mock

    initial = Document("first", _AURORA, {}, score=1.0)
    retry = Document("number", supplement, {}, score=0.8)
    retrievers = [
        Mock(retrievers={DataSource.MEDIA_DB: object()}, retrieve=AsyncMock(return_value=[document]))
        for document in (initial, retry)
    ]
    monkeypatch.setattr(up, "MultiDatabaseRetriever", Mock(side_effect=retrievers))
    contexts: list[str] = []

    async def answer(*, context: str, **_kwargs: object) -> dict[str, str]:
        contexts.append(context)
        if len(contexts) > 1 and isinstance(failed_reply, Exception):
            raise failed_reply
        if len(contexts) > 1 and failed_reply:
            return failed_reply
        number = len(contexts)
        return {"answer": f"{_NUMERIC} Answer {number}.", "provider": f"provider-{number}", "tokens_used": number}

    monkeypatch.setattr(up, "AnswerGenerator", Mock(return_value=Mock(generate=answer)))
    result = await up.unified_rag_pipeline(
        query="aurora lights",
        sources=["media_db"],
        media_db_path="media.db",
        search_mode="fts",
        enable_cache=False,
        enable_reranking=False,
        enable_generation=True,
        enable_citations=True,
        enable_chunk_citations=True,
        include_retrieval_diagnostics=True,
        enable_knowledge_strips=enabled,
        strip_size_tokens=5,
        strip_min_relevance=0.9,
        max_strips=limit,
        enable_numeric_fidelity=True,
        numeric_fidelity_behavior="retry",
    )

    retrievers[1].retrieve.assert_awaited()
    first = _numbered(_AURORA)
    assert contexts == ([first, _numbered(_AURORA, retained)] if retained else [first])  # nosec B101 - pytest assertion
    adopted = bool(retained) and not failed_reply
    number = 2 if adopted else 1
    assert result.generated_answer == f"{_NUMERIC} Answer {number}."  # nosec B101 - pytest assertion
    assert result.metadata["provider"] == f"provider-{number}"  # nosec B101 - pytest assertion
    assert result.metadata["tokens_used"] == number  # nosec B101 - pytest assertion
    ids = [f"{name}_filtered" if enabled else name for name in ("first", "number")[:number]]
    assert [doc["id"] for doc in result.documents] == ids  # nosec B101 - pytest assertion
    assert [c["chunk_id"] for c in result.citations if c["type"] == "chunk"] == ids  # nosec B101 - pytest assertion
    numeric = result.metadata["numeric_fidelity"]
    assert ("99" in numeric["missing"]) is not adopted  # nosec B101 - pytest assertion
    assert numeric.get("retry_docs_added", 0) == int(adopted)  # nosec B101 - pytest assertion
    assert [d["id"] for d in result.metadata["why_these_sources"]["top_contexts"]] == ids  # nosec B101 - pytest assertion
    if enabled:
        assert result.metadata["knowledge_strips"]["resulting_docs"] == len(ids)  # nosec B101 - pytest assertion
        assert result.metadata["knowledge_strips"]["filtered_strips"] == len(ids)  # nosec B101 - pytest assertion
        assert result.metadata["source_status"]["media_db"]["count"] == len(ids)  # nosec B101 - pytest assertion


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False], ids=["strips", "documents"])
async def test_numeric_retry_keeps_first_answer_when_new_sources_cannot_be_cited(
    monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    """An answer whose sources cannot be cited must not replace one with working citations."""
    from unittest.mock import AsyncMock, Mock

    retrievers = [
        Mock(retrievers={DataSource.MEDIA_DB: object()}, retrieve=AsyncMock(return_value=[document]))
        for document in (Document("first", _AURORA, {}, score=1.0), Document("number", _NUMERIC, {}, score=0.8))
    ]
    monkeypatch.setattr(up, "MultiDatabaseRetriever", Mock(side_effect=retrievers))
    answers = [{"answer": f"{_NUMERIC} Answer {number}.", "provider": f"provider-{number}"} for number in (1, 2)]
    monkeypatch.setattr(up, "AnswerGenerator", Mock(return_value=Mock(generate=AsyncMock(side_effect=answers))))
    cite = up.CitationGenerator.generate_citations

    async def cite_one_document(self: object, documents: list[Document], *args: object, **kwargs: object) -> object:
        if len(documents) > 1:
            raise ValueError("cannot cite")
        return await cite(self, documents, *args, **kwargs)

    monkeypatch.setattr(up.CitationGenerator, "generate_citations", cite_one_document)
    result = await up.unified_rag_pipeline(
        query="aurora lights",
        sources=["media_db"],
        media_db_path="media.db",
        search_mode="fts",
        enable_cache=False,
        enable_reranking=False,
        enable_generation=True,
        enable_citations=True,
        enable_chunk_citations=True,
        enable_knowledge_strips=enabled,
        strip_size_tokens=5,
        strip_min_relevance=0.9,
        enable_numeric_fidelity=True,
        numeric_fidelity_behavior="retry",
    )

    ids = ["first_filtered" if enabled else "first"]
    assert result.generated_answer == f"{_NUMERIC} Answer 1."  # nosec B101 - pytest assertion
    assert result.metadata["provider"] == "provider-1"  # nosec B101 - pytest assertion
    assert [doc["id"] for doc in result.documents] == ids  # nosec B101 - pytest assertion
    assert [c["chunk_id"] for c in result.citations if c["type"] == "chunk"] == ids  # nosec B101 - pytest assertion
    assert result.errors == ["Citation generation failed: cannot cite"]  # nosec B101 - pytest assertion


async def _retry_for_number(
    monkeypatch: pytest.MonkeyPatch, first: list[Document], more: list[Document], **options: object
) -> tuple[object, list[str], object]:
    """Run a number check whose first answer has an unknown 99; return the result, prompts and second retriever."""
    from unittest.mock import AsyncMock, Mock

    retrievers = [
        Mock(retrievers={DataSource.MEDIA_DB: object()}, retrieve=AsyncMock(return_value=documents))
        for documents in (first, more)
    ]
    monkeypatch.setattr(up, "MultiDatabaseRetriever", Mock(side_effect=retrievers))
    prompts: list[str] = []

    async def answer(*, context: str, **_kwargs: object) -> dict[str, str]:
        prompts.append(context)
        return {"answer": f"{_NUMERIC} Answer {len(prompts)}."}

    monkeypatch.setattr(up, "AnswerGenerator", Mock(return_value=Mock(generate=answer)))
    result = await up.unified_rag_pipeline(
        query="aurora lights",
        sources=["media_db"],
        media_db_path="media.db",
        search_mode="fts",
        enable_cache=False,
        enable_reranking=False,
        enable_generation=True,
        enable_citations=True,
        enable_chunk_citations=True,
        strip_size_tokens=5,
        strip_min_relevance=0.9,
        enable_numeric_fidelity=True,
        numeric_fidelity_behavior="retry",
        **options,
    )
    return result, prompts, retrievers[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False], ids=["strips", "documents"])
async def test_numeric_retry_cites_every_numbered_passage(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    """A small result limit must not leave a number of the prompt without its citation."""
    first = [Document(f"first-{i}", f"Aurora lights glow {i}.", {}, score=1.0) for i in ("north", "south")]
    more = [Document(f"more-{i}", f"Aurora lights came 99 times {i}.", {}, score=0.5) for i in ("east", "west")]

    result, prompts, _ = await _retry_for_number(monkeypatch, first, more, top_k=2, enable_knowledge_strips=enabled)

    assert "[4] " in prompts[1]  # nosec B101 - pytest assertion
    cited = [c["chunk_id"] for c in result.citations if c["type"] == "chunk"]
    assert cited == [doc["id"] for doc in result.documents] and len(cited) == 4  # nosec B101 - pytest assertion


@pytest.mark.asyncio
async def test_numeric_retry_searches_only_selected_media(monkeypatch: pytest.MonkeyPatch) -> None:
    """The extra search stays inside the sources the user picked."""
    first = [Document("first", _AURORA, {"media_id": 8}, score=1.0)]

    _, _, retriever = await _retry_for_number(monkeypatch, first, [], include_media_ids=[8])

    assert retriever.retrieve.await_args.kwargs["allowed_media_ids"] == [8]  # nosec B101 - pytest assertion


@pytest.mark.asyncio
async def test_numeric_retry_keeps_the_located_copy_of_a_passage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Finding a passage again must not trade its page for a higher raw score."""
    first = [Document("first", _AURORA, {"page_number": 7}, score=0.5)]
    more = [Document("first", _AURORA, {}, score=0.9), Document("number", _NUMERIC, {}, score=0.4)]

    _, prompts, _ = await _retry_for_number(monkeypatch, first, more)

    assert prompts[1].startswith(f"[1] PDF page 7\n{_AURORA}")  # nosec B101 - pytest assertion


@pytest.mark.asyncio
async def test_numeric_retry_needs_a_new_passage_in_the_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    """An addition the model never sees neither costs a call nor confirms the number."""
    first = [Document(f"first-{i}", _AURORA, {}, score=0.9) for i in "abcde"]

    result, prompts, _ = await _retry_for_number(monkeypatch, first, [Document("number", _NUMERIC, {}, score=0.1)])

    assert len(prompts) == 1  # nosec B101 - pytest assertion
    assert [doc["id"] for doc in result.documents] == [doc.id for doc in first]  # nosec B101 - pytest assertion
    assert "99" in result.metadata["numeric_fidelity"]["missing"]  # nosec B101 - pytest assertion


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [None, _REFUSED, _LIMIT_REACHED], ids=["checked", "refused", "limit-reached"])
async def test_numeric_retry_checks_the_claims_of_the_second_answer(
    monkeypatch: pytest.MonkeyPatch, failure: LLMPolicyRefusal | LLMQuotaExceededError | None
) -> None:
    """Verdicts on the first answer must not describe the second one."""
    checked: list[str] = []
    budgets: list[object] = []

    class Engine:
        def __init__(self, _analyze: object) -> None:
            pass

        async def run(self, *, answer: str, job_budget: object, **_kwargs: object) -> dict[str, object]:
            checked.append(answer)
            budgets.append(job_budget)
            if failure and len(checked) > 1:
                raise failure
            return {"claims": [{"text": answer}], "summary": {"supported": len(checked)}, "verifications": []}

    monkeypatch.setattr(up, "_resolve_claims_engine", lambda: Engine)
    first = [Document("first", _AURORA, {}, score=1.0)]
    more = [Document("number", _NUMERIC, {}, score=0.8)]

    result, _, _ = await _retry_for_number(monkeypatch, first, more, enable_claims=True, claims_budget_tokens=100)

    second = f"{_NUMERIC} Answer 2."
    assert result.generated_answer == second and checked[-1] == second  # nosec B101 - pytest assertion
    assert budgets[0] is not None and budgets[1] is budgets[0]  # nosec B101 - pytest assertion
    if failure:
        assert result.metadata["claims"] == {  # nosec B101 - pytest assertion
            "failure_code": failure.failure_code,
            "verification_available": False,
        }
        assert "factuality" not in result.metadata  # nosec B101 - pytest assertion
    else:
        assert result.metadata["claims"] == [{"text": second}]  # nosec B101 - pytest assertion
        assert result.metadata["factuality"] == {"supported": 2}  # nosec B101 - pytest assertion


@pytest.mark.asyncio
async def test_numeric_retry_reports_no_claims_when_they_are_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """A refused groundedness check must not look like a failed claim check."""
    from unittest.mock import AsyncMock

    grounded = types.SimpleNamespace(is_grounded=True, confidence=0.5)
    check = AsyncMock(side_effect=[(grounded, {"answer": 1}), _REFUSED])
    monkeypatch.setattr(up, "check_fast_groundedness", check)
    first = [Document("first", _AURORA, {}, score=1.0)]
    more = [Document("number", _NUMERIC, {}, score=0.8)]

    result, _, _ = await _retry_for_number(monkeypatch, first, more, enable_fast_hallucination_check=True)

    assert check.await_count == 2 and result.generated_answer == f"{_NUMERIC} Answer 2."  # nosec B101 - pytest assertion
    assert not {"claims", "fast_groundedness"} & set(result.metadata)  # nosec B101 - pytest assertion
