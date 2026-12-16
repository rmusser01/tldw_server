"""Grounding and OCR evidence must survive the real mapping and pipeline gates."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.RAG.rag_service import guardrails
from tldw_Server_API.app.core.RAG.rag_service.types import Document


def test_ocr_threshold_uses_valid_top_score_then_legacy_and_keeps_unknowns():
    metadata = [
        {"ocr_confidence": 0.0, "ocr": {"confidence": 1}},
        {"ocr_confidence": 0.2},
        {"ocr_confidence": 0.5, "ocr": {"confidence": 0}},
        {},
        {"ocr": {"confidence": 0}},
        {"ocr_confidence": "invalid", "ocr": {"confidence": "0.3"}},
        {"ocr": "unknown"},
        "malformed",
        {"ocr_confidence": "nan", "ocr": {"confidence": 0.1}},
        {"ocr_confidence": "0.8", "ocr": 42},
        {"ocr_confidence": None},
    ]
    docs = [Document(id=str(i), content="text", metadata=m) for i, m in enumerate(metadata)]
    originals = docs.copy()
    assert guardrails.gate_docs_by_ocr_confidence(docs, 0.0) == 0
    assert docs == originals
    assert guardrails.gate_docs_by_ocr_confidence(docs, 0.5) == 5
    assert [doc.id for doc in docs] == ["2", "3", "6", "7", "9", "10"]


@pytest.mark.parametrize("stance_on", ["citation", "evidence"])
def test_refuting_source_and_missing_source_cannot_support_a_verified_claim(stance_on):
    claim = "Calibration took three days."
    excerpt = "The lab calibrated over three days."
    source = "Earlier. " + excerpt + " Later. " + excerpt
    span = {"start": source.rindex(excerpt), "end": len(source)}
    docs = [Document(id="north", content=source, metadata={}), Document(id="south", content=excerpt, metadata={})]
    cites = [
        {"doc_id": "north", **span},
        {"doc_id": "missing", "start": 0, "end": len(excerpt)},
        {"doc_id": "south", "start": 0, "end": len(excerpt)},
    ]
    evidence = [{"doc_id": "north", "snippet": excerpt}, {"doc_id": "south", "snippet": excerpt}]
    (cites[-1] if stance_on == "citation" else evidence[-1])["stance"] = "CONTRADICTS"
    claims = [
        {"text": claim, "label": "supported", "status": "verified", "citations": cites, "evidence": evidence},
        {"text": "It took four days.", "label": "refuted", "citations": cites, "evidence": evidence},
    ]
    result = guardrails.build_hard_citations(claim + " It took four days.", docs, claims)
    assert result["sentences"][0]["citations"] == [{"doc_id": "north", **span}]
    assert (result["supported"], result["total"], result["coverage"]) == (1, 2, 0.5)


def test_partial_quote_is_not_verified_or_counted(monkeypatch):
    assert not guardrails._verify_offsets("The launch", 0, 10, "The launch was cancelled")
    assert not guardrails._verify_offsets("The launch", 0, 0, "The launch")
    monkeypatch.setattr(guardrails, "_find_offsets", lambda *_: (0, 10))
    result = guardrails.build_quote_citations('"The launch was cancelled"', [Document("a", "The launch", {})])
    assert result["coverage"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("behavior", ["ask", "decline", "continue"])
@pytest.mark.parametrize("agentic", [False, True], ids=["standard", "agentic"])
@pytest.mark.parametrize("clipped", [False, True])
async def test_pipeline_uses_real_citation_mapping_before_strict_action(monkeypatch, behavior, agentic, clipped):
    from tldw_Server_API.app.core.RAG.rag_service import agentic_chunker, generation, unified_pipeline

    docs = [Document(id="sensor", content="Coastal sensors measured barometric pressure.", metadata={}, score=1.0)]
    answer = 'Eight penguins wore "silver bells".'
    if clipped:
        answer = docs[0].content + " " * 5500 + answer + " " * 5500 + docs[0].content
    retriever = MagicMock()
    retriever.return_value.retrieve = AsyncMock(return_value=docs)
    generator = MagicMock()
    generator.return_value.generate = AsyncMock(return_value={"answer": answer})
    module = agentic_chunker if agentic else unified_pipeline
    monkeypatch.setattr(module, "MultiDatabaseRetriever", retriever)
    monkeypatch.setattr(generation if agentic else module, "AnswerGenerator", generator)
    pipeline = agentic_chunker.agentic_rag_pipeline if agentic else unified_pipeline.unified_rag_pipeline
    opts = (
        {"agentic": agentic_chunker.AgenticConfig(top_k_docs=1)}
        if agentic
        else {"enable_cache": False, "enable_reranking": False}
    )
    result = await pipeline(
        query="What did the sensors measure?",
        sources=["media_db"],
        search_mode="fts",
        enable_generation=True,
        require_hard_citations=True,
        low_confidence_behavior=behavior,
        **opts,
    )
    assert result.metadata["hard_citations"]["coverage"] == (1.0 if clipped else 0.0)
    assert bool(result.metadata["hard_citations"].get("truncated")) == clipped
    assert result.metadata["generation_gate"]["reason"] == "missing_hard_citations"
    if not clipped:
        assert result.metadata["quote_citations"]["quotes"] == [{"text": "silver bells", "citations": []}]
    if behavior == "ask":
        assert answer in result.generated_answer and "clarify" in result.generated_answer
    elif behavior == "decline":
        assert answer not in result.generated_answer and "Insufficient evidence" in result.generated_answer
    else:
        assert result.generated_answer == answer


def test_verified_source_claim_cannot_cover_unrelated_or_unexamined_answer_sentences():
    source = "The sensor measures pressure."
    doc = Document("sensor", source, {})
    payload = [
        {
            "text": source,
            "status": "verified",
            "label": "supported",
            "citations": [{"doc_id": "sensor", "start": 0, "end": len(source)}],
        }
    ]
    unrelated = "The forecast predicts seven cyclones."
    assert guardrails.build_hard_citations(unrelated, [doc], payload)["supported"] == 0
    result = guardrails.build_hard_citations(source + " " + unrelated, [doc], payload)
    assert (result["supported"], result["total"], result["coverage"]) == (1, 2, 0.5)
    assert result["sentences"][-1] == {"text": unrelated, "citations": []}


@pytest.mark.asyncio
async def test_pipeline_filters_zero_confidence_before_generation(monkeypatch):
    from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as up

    docs = [
        Document("zero", "Unreadable scan.", {"ocr_confidence": 0}, score=1),
        Document("equal", "Threshold document.", {"ocr": {"confidence": 0.5}}, score=0.9),
        Document("missing", "Unknown quality.", {"ocr": "legacy"}, score=0.8),
    ]
    retriever = MagicMock()
    retriever.return_value.retrieve = AsyncMock(return_value=docs)
    generator = MagicMock()
    generator.return_value.generate = AsyncMock(return_value={"answer": "Threshold document."})
    monkeypatch.setattr(up, "MultiDatabaseRetriever", retriever)
    monkeypatch.setattr(up, "AnswerGenerator", generator)
    result = await up.unified_rag_pipeline(
        query="How clear was the scan?",
        sources=["media_db"],
        search_mode="fts",
        enable_generation=True,
        enable_cache=False,
        enable_reranking=False,
        ocr_confidence_threshold=0.5,
    )
    assert [doc["id"] for doc in result.documents] == ["equal", "missing"]
    context = generator.return_value.generate.await_args.kwargs["context"]
    assert "Threshold document." in context and "Unknown quality." in context and "Unreadable scan." not in context


def test_missing_source_identity_and_refuted_unpunctuated_claim_cannot_supply_support():
    sentence = "The lake froze."
    docs = [Document(None, sentence, {}), Document("", sentence, {})]
    assert guardrails.build_hard_citations(sentence, docs)["supported"] == 0
    assert guardrails.build_quote_citations('"The lake froze."', docs)["supported"] == 0
    claim = [{"text": "the   lake froze", "label": "refuted", "citations": []}]
    assert guardrails.build_hard_citations(sentence, [Document("lake", sentence, {})], claim)["supported"] == 0


@given(st.text(alphabet="初àékΩ🌊", min_size=1, max_size=36), st.integers(min_value=0, max_value=50))
def test_citations_use_original_unicode_character_offsets(text, padding):
    sentence = f"Observation {text}."
    body = " " * padding + sentence
    doc = Document("ocean", body, {})
    hard = guardrails.build_hard_citations(sentence, [doc])
    quote = guardrails.build_quote_citations(f'"{sentence}"', [doc])
    for entry in (hard["sentences"][0], quote["quotes"][0]):
        (citation,) = entry["citations"]
        assert citation["doc_id"] == doc.id
        assert (citation["start"], citation["end"]) == (padding, len(body))
        assert body[citation["start"] : citation["end"]] == sentence


def test_mixed_stances_in_one_document_anchor_only_the_supporting_excerpt():
    claim = "The lake froze."
    source = "Rejected claim: The lake froze. Measurements confirmed solid ice."
    support = "Measurements confirmed solid ice."
    cited = {"doc_id": "lake", "start": source.index(claim), "end": source.index(claim) + len(claim)}
    records = [
        {
            "text": claim,
            "status": "verified",
            "citations": [cited],
            "evidence": [
                {"doc_id": "lake", "stance": "CONTRADICTS", "snippet": "Rejected claim: The lake froze."},
                {"doc_id": "lake", "stance": "SUPPORTS", "snippet": support},
            ],
        }
    ]
    result = guardrails.build_hard_citations(claim, [Document("lake", source, {})], records)
    assert result["sentences"][0]["citations"] == [
        {"doc_id": "lake", "start": source.index(support), "end": len(source)}
    ]


@pytest.mark.parametrize("markers", ["[1]", "[2] [10]", "[1][2]", "[1, 2].", "[1], [2]"])
def test_standalone_reference_markers_do_not_count_as_claims(markers):
    claim = "The lake froze."
    result = guardrails.build_hard_citations(f"{claim} {markers}", [Document("lake", claim, {})])
    assert (result["total"], result["supported"], result["coverage"]) == (1, 1, 1.0)
    assert [sentence["text"] for sentence in result["sentences"]] == [claim]


@pytest.mark.parametrize("markers", ["[1]", "[1][3]", "[1, 2]"])
def test_generated_inline_ordinals_require_an_exact_source_sentence(markers):
    fact = "The lake froze."
    cited = f"The lake froze {markers}."
    doc = Document("lake", "Record: " + fact, {})
    mismatch = Document("dry", "The lake did not freeze.", {})
    result = guardrails.build_hard_citations(cited, [mismatch, doc])
    assert result["sentences"] == [
        {"text": cited, "citations": [{"doc_id": "lake", "start": 8, "end": 8 + len(fact)}]}
    ]
    assert guardrails.build_hard_citations(cited, [mismatch])["supported"] == 0


@pytest.mark.parametrize("answer", ["The lake froze [allegedly].", "The lake froze[1].", "The lake [1] froze."])
def test_bracketed_qualifiers_and_embedded_indices_remain_part_of_the_claim(answer):
    assert guardrails.build_hard_citations(answer, [Document("lake", "The lake froze.", {})])["supported"] == 0


def test_changed_reference_marker_cannot_override_an_explicit_refutation():
    source = "The lake froze."
    verdict = {"text": "The lake froze [1].", "status": "refuted"}
    result = guardrails.build_hard_citations("The lake froze [2].", [Document("lake", source, {})], [verdict])
    assert result["supported"] == 0


def test_short_unrelated_sentence_contributes_to_coverage():
    answer = "The lake froze. Yes."
    summary = guardrails.build_hard_citations(answer, [Document("lake", "The lake froze.", {})])
    assert (summary["supported"], summary["total"]) == (1, 2)


def test_quote_cannot_span_the_omitted_middle_of_a_long_answer():
    answer = " " * 4994 + '"alpha' + " unsupported " + 'omega"' + " " * 4993
    doc = Document("lake", "alpha omega", {})
    assert guardrails.build_quote_citations(answer, [doc])["supported"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("run_verifier", [True, False])
async def test_standard_uses_verified_paraphrase_only_from_its_claims_engine(monkeypatch, run_verifier):
    from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as up

    answer = "The lake froze."
    excerpt = "The water solidified overnight."
    doc = Document("lake", "Log: " + excerpt, {}, score=1.0)
    retriever = MagicMock()
    retriever.return_value.retrieve = AsyncMock(return_value=[doc])
    generator = MagicMock()
    generator.return_value.generate = AsyncMock(return_value={"answer": answer})
    engine = MagicMock()
    expected = [{"doc_id": doc.id, "start": 5, "end": len(doc.content)}]
    engine.return_value.run = AsyncMock(
        return_value={
            "claims": [
                {
                    "text": answer,
                    "status": "verified",
                    "label": "supported",
                    "evidence": [{"doc_id": doc.id, "snippet": excerpt}],
                    "citations": expected,
                }
            ],
            "summary": {},
        }
    )
    monkeypatch.setattr(up, "MultiDatabaseRetriever", retriever)
    monkeypatch.setattr(up, "AnswerGenerator", generator)
    monkeypatch.setattr(up, "ClaimsEngine", engine)
    result = await up.unified_rag_pipeline(
        query="What happened?",
        sources=["media_db"],
        search_mode="fts",
        enable_cache=False,
        enable_reranking=False,
        enable_generation=True,
        enable_claims=run_verifier,
        metadata={"claims": engine.return_value.run.return_value["claims"]},
        require_hard_citations=True,
        low_confidence_behavior="decline",
    )
    if not run_verifier:
        assert "Insufficient evidence" in result.generated_answer
        assert result.metadata["hard_citations"]["supported"] == 0
        return
    assert engine.return_value.run.await_args.kwargs["answer"] == answer
    assert result.generated_answer == answer
    assert result.metadata["hard_citations"]["sentences"] == [{"text": answer, "citations": expected}]


@pytest.mark.asyncio
async def test_strict_citations_check_the_repaired_answer_before_return(monkeypatch):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as up

    doc = Document("lake", "The lake froze.", {}, score=1.0)
    retriever = MagicMock()
    retriever.return_value.retrieve = AsyncMock(return_value=[doc])
    generator = MagicMock()
    generator.return_value.generate = AsyncMock(return_value={"answer": doc.content})
    revised = "There were 500 flowering cacti on the iceberg."
    verifier = MagicMock()
    verifier.return_value.verify_and_maybe_fix = AsyncMock(
        return_value=SimpleNamespace(
            fixed=True,
            new_answer=revised,
            unsupported_ratio=0.0,
            total_claims=1,
            unsupported_count=0,
            reason="repair",
            claims=None,
            summary=None,
        )
    )
    monkeypatch.setattr(up, "MultiDatabaseRetriever", retriever)
    monkeypatch.setattr(up, "AnswerGenerator", generator)
    monkeypatch.setattr(up, "PostGenerationVerifier", verifier)
    result = await up.unified_rag_pipeline(
        query="What happened?",
        sources=["media_db"],
        search_mode="fts",
        enable_cache=False,
        enable_reranking=False,
        enable_generation=True,
        enable_post_verification=True,
        require_hard_citations=True,
        low_confidence_behavior="decline",
    )
    assert verifier.return_value.verify_and_maybe_fix.await_args.kwargs["answer"] == doc.content
    assert result.metadata["hard_citations"]["sentences"] == [{"text": revised, "citations": []}]
    assert "Insufficient evidence" in result.generated_answer


@pytest.mark.asyncio
@pytest.mark.parametrize("behavior", ["ask", "decline"])
async def test_post_verification_disclaimer_and_decline_preserve_hard_citations_and_gate(monkeypatch, behavior):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as up

    doc = Document("lake", "The lake froze.", {}, score=1.0)
    candidate = doc.content if behavior == "ask" else "Eight penguins wore silver bells."
    retriever = MagicMock()
    retriever.return_value.retrieve = AsyncMock(return_value=[doc])
    generator = MagicMock()
    generator.return_value.generate = AsyncMock(return_value={"answer": candidate})
    verifier = MagicMock()
    verifier.return_value.verify_and_maybe_fix = AsyncMock(
        return_value=SimpleNamespace(
            fixed=False,
            new_answer=None,
            unsupported_ratio=0.8,
            total_claims=1,
            unsupported_count=1,
            reason="low_confidence",
            claims=None,
            summary=None,
        )
    )
    monkeypatch.setattr(up, "MultiDatabaseRetriever", retriever)
    monkeypatch.setattr(up, "AnswerGenerator", generator)
    monkeypatch.setattr(up, "PostGenerationVerifier", verifier)
    result = await up.unified_rag_pipeline(
        query="What happened?",
        sources=["media_db"],
        search_mode="fts",
        enable_cache=False,
        enable_reranking=False,
        enable_generation=True,
        enable_post_verification=True,
        require_hard_citations=True,
        low_confidence_behavior=behavior,
    )
    assert result.metadata["generation_gate"]["reason"] == "nli_low_confidence"
    assert [s["text"] for s in result.metadata["hard_citations"]["sentences"]] == [candidate]
    if behavior == "ask":
        assert result.metadata["hard_citations"]["coverage"] == 1.0
        assert "Evidence is insufficient" in result.generated_answer
        assert "lack supporting citations" not in result.generated_answer
    else:
        assert result.metadata["hard_citations"]["coverage"] == 0.0
        assert result.generated_answer == "Insufficient evidence found to answer confidently."


@pytest.mark.asyncio
@pytest.mark.parametrize("numeric_behavior", ["ask", "decline"])
@pytest.mark.parametrize("agentic", [False, True], ids=["standard", "agentic"])
async def test_numeric_fidelity_disclaimer_and_decline_do_not_corrupt_hard_citations(
    monkeypatch, numeric_behavior, agentic
):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.RAG.rag_service import agentic_chunker, generation, unified_pipeline

    doc = Document("lake", "The lake froze.", {}, score=1.0)
    candidate = doc.content if numeric_behavior == "ask" else "Eight penguins wore silver bells."
    retriever = MagicMock()
    retriever.return_value.retrieve = AsyncMock(return_value=[doc])
    generator = MagicMock()
    generator.return_value.generate = AsyncMock(return_value={"answer": candidate})
    nf_result = SimpleNamespace(present=set(), missing={"99"}, union_source_numbers=set())
    module = agentic_chunker if agentic else unified_pipeline
    monkeypatch.setattr(module, "MultiDatabaseRetriever", retriever)
    monkeypatch.setattr(generation if agentic else module, "AnswerGenerator", generator)
    monkeypatch.setattr(guardrails if agentic else unified_pipeline, "check_numeric_fidelity", lambda *_: nf_result)
    pipeline = agentic_chunker.agentic_rag_pipeline if agentic else unified_pipeline.unified_rag_pipeline
    opts = (
        {"agentic": agentic_chunker.AgenticConfig(top_k_docs=1)}
        if agentic
        else {"enable_cache": False, "enable_reranking": False}
    )
    result = await pipeline(
        query="What happened?",
        sources=["media_db"],
        search_mode="fts",
        enable_generation=True,
        enable_numeric_fidelity=True,
        numeric_fidelity_behavior=numeric_behavior,
        require_hard_citations=True,
        low_confidence_behavior="decline",
        **opts,
    )
    assert [s["text"] for s in result.metadata["hard_citations"]["sentences"]] == [candidate]
    assert result.metadata.get("generation_gate", {}).get("reason") != "missing_hard_citations"
    if numeric_behavior == "ask":
        assert result.metadata["hard_citations"]["coverage"] == 1.0
        assert result.generated_answer.startswith(candidate)
        assert "numeric values could not be verified" in result.generated_answer
        assert "missing citations" not in result.generated_answer
    else:
        assert result.metadata["hard_citations"]["coverage"] == 0.0
        assert result.generated_answer == "Insufficient evidence to verify numeric claims in the current context."


@pytest.mark.asyncio
async def test_adopted_adaptive_rerun_is_not_re_gated_by_outer_citation_check(monkeypatch):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as up

    doc = Document("lake", "The lake froze.", {}, score=1.0)
    retriever = MagicMock()
    retriever.return_value.retrieve = AsyncMock(return_value=[doc])
    generator = MagicMock()
    generator.return_value.generate = AsyncMock(
        side_effect=[{"answer": "Eight penguins wore silver bells."}, {"answer": doc.content}]
    )
    verifier = MagicMock()
    verifier.return_value.verify_and_maybe_fix = AsyncMock(
        side_effect=[
            SimpleNamespace(
                fixed=False,
                new_answer=None,
                unsupported_ratio=0.9,
                total_claims=1,
                unsupported_count=1,
                reason="low_confidence",
                claims=None,
                summary=None,
            ),
            SimpleNamespace(
                fixed=False,
                new_answer=None,
                unsupported_ratio=0.0,
                total_claims=1,
                unsupported_count=0,
                reason="verified",
                claims=[{"label": "supported"}],
                summary={"supported": 1, "refuted": 0, "nei": 0},
            ),
        ]
    )
    nf_result = SimpleNamespace(present=set(), missing={"99"}, union_source_numbers=set())
    monkeypatch.setattr(up, "MultiDatabaseRetriever", retriever)
    monkeypatch.setattr(up, "AnswerGenerator", generator)
    monkeypatch.setattr(up, "PostGenerationVerifier", verifier)
    monkeypatch.setattr(up, "check_numeric_fidelity", lambda *_: nf_result)
    result = await up.unified_rag_pipeline(
        query="What happened?",
        sources=["media_db"],
        search_mode="fts",
        enable_cache=False,
        enable_reranking=False,
        enable_generation=True,
        enable_numeric_fidelity=True,
        numeric_fidelity_behavior="ask",
        enable_post_verification=True,
        adaptive_rerun_on_low_confidence=True,
        require_hard_citations=True,
        low_confidence_behavior="decline",
    )
    assert result.metadata["adaptive_rerun"]["adopted"] is True
    assert result.metadata["hard_citations"]["coverage"] == 1.0
    assert [s["text"] for s in result.metadata["hard_citations"]["sentences"]] == [doc.content]
    assert result.generated_answer.startswith(doc.content)
    assert "numeric values could not be verified" in result.generated_answer
    assert "missing citations" not in result.generated_answer


@pytest.mark.asyncio
@pytest.mark.parametrize("behavior", ["ask", "decline"])
async def test_agentic_nli_disclaimer_and_decline_preserve_hard_citations_and_gate(monkeypatch, behavior):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.RAG.rag_service import (
        agentic_chunker,
        generation,
        post_generation_verifier,
    )
    from tldw_Server_API.app.core.RAG.rag_service import (
        claims as rag_claims,
    )

    doc = Document("lake", "The lake froze.", {}, score=1.0)
    candidate = doc.content if behavior == "ask" else "Eight penguins wore silver bells."
    retriever = MagicMock()
    retriever.return_value.retrieve = AsyncMock(return_value=[doc])
    generator = MagicMock()
    generator.return_value.generate = AsyncMock(return_value={"answer": candidate})
    claims_engine = MagicMock()
    claims_engine.return_value.run = AsyncMock(return_value={"claims": [], "summary": {}})
    verifier = MagicMock()
    verifier.return_value.verify_and_maybe_fix = AsyncMock(
        return_value=SimpleNamespace(
            fixed=False,
            new_answer=None,
            unsupported_ratio=0.8,
            total_claims=1,
            unsupported_count=1,
            reason="low_confidence",
        )
    )
    monkeypatch.setattr(agentic_chunker, "MultiDatabaseRetriever", retriever)
    monkeypatch.setattr(generation, "AnswerGenerator", generator)
    monkeypatch.setattr(rag_claims, "ClaimsEngine", claims_engine)
    monkeypatch.setattr(post_generation_verifier, "PostGenerationVerifier", verifier)
    result = await agentic_chunker.agentic_rag_pipeline(
        query="What happened?",
        sources=["media_db"],
        search_mode="fts",
        enable_generation=True,
        enable_claims=True,
        require_hard_citations=True,
        low_confidence_behavior=behavior,
        agentic=agentic_chunker.AgenticConfig(top_k_docs=1),
    )
    assert result.metadata["generation_gate"]["reason"] == "nli_low_confidence"
    assert [s["text"] for s in result.metadata["hard_citations"]["sentences"]] == [candidate]
    if behavior == "ask":
        assert result.metadata["hard_citations"]["coverage"] == 1.0
        assert "Evidence is insufficient" in result.generated_answer
        assert "lack supporting citations" not in result.generated_answer
    else:
        assert result.metadata["hard_citations"]["coverage"] == 0.0
        assert result.generated_answer == "Insufficient evidence found to answer confidently."
