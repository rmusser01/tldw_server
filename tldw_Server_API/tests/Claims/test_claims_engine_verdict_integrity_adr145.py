"""Unit regression tests for ClaimsEngine verdict integrity and PostGenerationVerifier (ADR-145)."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest

from tldw_Server_API.app.core.Claims_Extraction.claims_engine import (
    Claim,
    ClaimsEngine,
    Evidence,
    HybridClaimVerifier,
    determine_verification_status,
)
from tldw_Server_API.app.core.RAG.rag_service.post_generation_verifier import (
    PostGenerationVerifier,
)
from tldw_Server_API.app.core.RAG.rag_service.types import (
    Document,
    SourceAuthority,
    VerificationStatus,
)

pytestmark = pytest.mark.unit


def _judge_returning(
    label: str,
    confidence: float = 0.99,
    rationale: str = "judge",
) -> Callable[..., str]:
    def _analyze(*_args: Any, **_kwargs: Any) -> str:
        return json.dumps({"label": label, "confidence": confidence, "rationale": rationale})

    return _analyze


def _install_fake_nli(
    monkeypatch: pytest.MonkeyPatch,
    verifier: HybridClaimVerifier,
    scores: list[dict[str, Any]],
) -> None:
    async def _fake_nli() -> Callable[[dict[str, str]], list[list[dict[str, Any]]]]:
        def _run(_pair: dict[str, str]) -> list[list[dict[str, Any]]]:
            return [scores]

        return _run

    monkeypatch.setattr(verifier, "_get_nli", _fake_nli)


@pytest.mark.asyncio
async def test_hybrid_verifier_nli_neutral_verdict_never_maps_to_refuted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    verifier = HybridClaimVerifier(_judge_returning("nei", 0.5))
    _install_fake_nli(
        monkeypatch,
        verifier,
        [
            {"label": "NEUTRAL", "score": 0.97},
            {"label": "ENTAILMENT", "score": 0.02},
            {"label": "CONTRADICTION", "score": 0.01},
        ],
    )
    doc = Document(id="d1", content="Water boils at 100C at sea level.", metadata={}, score=0.5)
    claim = Claim(id="c1", text="Mars has two moons.")
    result = await verifier.verify(claim=claim, query="q", base_documents=[doc], mode="nli")
    assert result.status == VerificationStatus.UNVERIFIED
    assert result.status != VerificationStatus.REFUTED


@pytest.mark.asyncio
async def test_hybrid_verifier_nli_supported_verdict_enforces_strict_numeric_precision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    verifier = HybridClaimVerifier(_judge_returning("supported", 0.99))
    _install_fake_nli(
        monkeypatch,
        verifier,
        [
            {"label": "ENTAILMENT", "score": 0.96},
            {"label": "NEUTRAL", "score": 0.03},
            {"label": "CONTRADICTION", "score": 0.01},
        ],
    )
    doc = Document(id="d1", content="The randomized trial enrolled 42 participants.", metadata={}, score=0.9)
    claim = Claim(id="c1", text="The randomized trial enrolled 999 participants.")
    result = await verifier.verify(
        claim=claim,
        query="participants",
        base_documents=[doc],
        mode="hybrid",
        numeric_precision_mode="academic",
    )
    assert result.status == VerificationStatus.NUMERICAL_ERROR


@pytest.mark.asyncio
async def test_hybrid_verifier_llm_judge_cannot_override_failed_numeric_check() -> None:
    verifier = HybridClaimVerifier(_judge_returning("supported", 0.99))
    doc = Document(id="d1", content="The randomized trial enrolled 42 participants.", metadata={}, score=0.9)
    claim = Claim(id="c1", text="The randomized trial enrolled 999 participants.")
    result = await verifier.verify(
        claim=claim,
        query="participants",
        base_documents=[doc],
        mode="llm",
        numeric_precision_mode="academic",
    )
    assert result.status == VerificationStatus.NUMERICAL_ERROR


@pytest.mark.asyncio
async def test_hybrid_verifier_llm_judge_cannot_override_failed_quote_check() -> None:
    verifier = HybridClaimVerifier(_judge_returning("supported", 0.99))
    doc = Document(id="d1", content="The report states that rainfall declined in 2024.", metadata={}, score=0.9)
    claim = Claim(id="c1", text='The author explicitly wrote "unicorns live here in abundance".')
    result = await verifier.verify(
        claim=claim,
        query="quote",
        base_documents=[doc],
        mode="llm",
    )
    assert result.status == VerificationStatus.MISQUOTED


def test_determine_verification_status_nei_with_high_retrieval_score_stays_unverified() -> None:
    claim = Claim(id="c1", text="Mars has liquid oceans today.")
    ev = [Evidence(doc_id="d1", snippet="Mars is a rocky planet.", score=0.85, authority=SourceAuthority.PEER_REVIEWED)]
    status, _conf, _rationale = determine_verification_status(
        claim=claim,
        evidence_snippets=ev,
        nli_label="nei",
        nli_confidence=0.6,
        doc_only_mode=True,
    )
    assert status == VerificationStatus.UNVERIFIED


@pytest.mark.asyncio
async def test_hybrid_verifier_doc_only_without_documents_returns_citation_not_found() -> None:
    verifier = HybridClaimVerifier(_judge_returning("supported", 0.99))
    claim = Claim(id="c1", text="The sky is blue.")
    result = await verifier.verify(
        claim=claim,
        query="sky",
        base_documents=[],
        mode="llm",
        doc_only_mode=True,
    )
    assert result.status == VerificationStatus.CITATION_NOT_FOUND
    assert result.evidence == []


@pytest.mark.asyncio
async def test_hybrid_verifier_doc_only_rejects_out_of_selection_evidence() -> None:
    verifier = HybridClaimVerifier(_judge_returning("supported", 0.99))
    selected = Document(id="selected-1", content="The trial enrolled 42 participants.", metadata={}, score=0.8)
    outsider = Document(id="outside-selection", content="The trial enrolled 999 participants.", metadata={}, score=0.99)

    async def _leaky_retrieve(_text: str, top_k: int = 5) -> list[Document]:
        return [outsider][:top_k]

    claim = Claim(id="c1", text="The trial enrolled 999 participants.")
    result = await verifier.verify(
        claim=claim,
        query="participants",
        base_documents=[selected],
        retrieve_fn=_leaky_retrieve,
        mode="llm",
        doc_only_mode=True,
        numeric_precision_mode="academic",
    )
    assert all(ev.doc_id == "selected-1" for ev in result.evidence)
    assert result.status == VerificationStatus.NUMERICAL_ERROR


@pytest.mark.asyncio
async def test_hybrid_verifier_unanchored_citation_offsets_are_none_not_fabricated_prefix() -> None:
    verifier = HybridClaimVerifier(_judge_returning("supported", 0.99))
    # Two chunks sharing the same doc_id where the winning snippet does not align
    # into the overwritten doc text must emit None offsets, never a (0, N) prefix.
    chunk_a = Document(
        id="d1",
        content="Quantum chromodynamics describes gluon interactions in subatomic physics.",
        metadata={},
        score=0.95,
    )
    chunk_b = Document(
        id="d1",
        content="Completely unrelated botanical glossary entry about ferns and moss.",
        metadata={},
        score=0.2,
    )
    claim = Claim(id="c1", text="Quantum chromodynamics describes gluon interactions.")
    result = await verifier.verify(
        claim=claim,
        query="quantum",
        base_documents=[chunk_a, chunk_b],
        mode="llm",
    )
    assert result.status == VerificationStatus.VERIFIED
    unanchored = [c for c in result.citations if c["start"] is None and c["end"] is None]
    assert unanchored, f"Expected None offsets for unanchored snippet, got {result.citations}"


@pytest.mark.asyncio
async def test_claims_engine_run_enforces_doc_only_and_academic_numeric_precision() -> None:
    engine = ClaimsEngine(_judge_returning("supported", 0.99))
    doc = Document(id="d1", content="The trial enrolled 42 participants.", metadata={}, score=0.9)
    res = await engine.run(
        answer="The trial enrolled 999 participants.",
        query="participants",
        documents=[doc],
        claim_extractor="heuristic",
        claim_verifier="llm",
        doc_only_mode=True,
        numeric_precision_mode="academic",
    )
    assert len(res["claims"]) == 1
    assert res["claims"][0]["status"] == VerificationStatus.NUMERICAL_ERROR.value


@pytest.mark.asyncio
async def test_post_generation_verifier_rejects_empty_recheck_and_keeps_unfixed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, int] = {"count": 0}

    async def _runner(**_kwargs: Any) -> dict[str, Any]:
        calls["count"] += 1
        if calls["count"] == 1:
            return {
                "claims": [{"id": "c1", "text": "Wrong", "label": "refuted"}],
                "summary": {"supported": 0, "refuted": 1, "nei": 0},
            }
        return {"claims": [], "summary": {}}

    class _FakeGen:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def generate(self, **_kwargs: Any) -> dict[str, str]:
            return {"answer": "Repaired answer"}

    import tldw_Server_API.app.core.RAG.rag_service.post_generation_verifier as pgv

    monkeypatch.setattr(pgv, "AnswerGenerator", _FakeGen)
    verifier = PostGenerationVerifier(claims_runner=_runner, max_retries=1, use_advanced_rewrites=False)
    outcome = await verifier.verify_and_maybe_fix(
        query="q",
        answer="Initial wrong answer",
        base_documents=[Document(id="d1", content="Fact", metadata={}, score=0.9)],
    )
    assert outcome.fixed is False


def test_unified_rag_request_and_run_config_preserve_answer_override() -> None:
    from tldw_Server_API.app.core.RAG.rag_schemas_unified import UnifiedRAGRequest
    from tldw_Server_API.app.core.RAG.rag_service.pipeline.run_config import RagRunConfig

    req = UnifiedRAGRequest(
        query="participants",
        enable_generation=False,
        enable_claims=True,
        doc_only_verification=True,
        numeric_precision_mode="academic",
        answer_override="The trial enrolled 999 participants.",
    )
    assert req.answer_override == "The trial enrolled 999 participants."
    rcfg = RagRunConfig.from_kwargs(
        query=req.query,
        enable_generation=req.enable_generation,
        enable_claims=req.enable_claims,
        doc_only_verification=req.doc_only_verification,
        numeric_precision_mode=req.numeric_precision_mode,
        answer_override=req.answer_override,
    )
    assert rcfg.verification.answer_override == "The trial enrolled 999 participants."
    assert rcfg.verification.doc_only_verification is True
    assert rcfg.verification.numeric_precision_mode == "academic"
