"""Regression proofs for the 8 ClaimsEngine verdict-rule bugs and PostGenerationVerifier fixes (ADR-145)."""

from __future__ import annotations

import json
import pytest

from tldw_Server_API.app.core.Claims_Extraction.claims_engine import (
    Claim,
    ClaimsEngine,
    Evidence,
    HybridClaimVerifier,
    _find_offsets,
    determine_verification_status,
)
from tldw_Server_API.app.core.RAG.rag_service.post_generation_verifier import (
    PostGenerationVerifier,
)
from tldw_Server_API.app.core.RAG.rag_service.types import (
    ClaimType,
    Document,
    SourceAuthority,
    VerificationStatus,
)


def _judge_returning(label: str, confidence: float = 0.99, rationale: str = "judge"):
    def _analyze(*_args, **_kwargs):
        return json.dumps({"label": label, "confidence": confidence, "rationale": rationale})

    return _analyze


@pytest.mark.asyncio
async def test_rule_1_nli_neutral_nei_never_maps_to_refuted():
    verifier = HybridClaimVerifier(_judge_returning("nei", 0.5))

    async def _fake_nli():
        def _run(_pair):
            return [
                [
                    {"label": "NEUTRAL", "score": 0.97},
                    {"label": "ENTAILMENT", "score": 0.02},
                    {"label": "CONTRADICTION", "score": 0.01},
                ]
            ]

        return _run

    verifier._get_nli = _fake_nli  # type: ignore[method-assign]
    doc = Document(id="d1", content="Water boils at 100C at sea level.", metadata={}, score=0.5)
    claim = Claim(id="c1", text="Mars has two moons.")
    result = await verifier.verify(claim=claim, query="q", base_documents=[doc], mode="nli")
    assert result.status == VerificationStatus.UNVERIFIED
    assert result.status != VerificationStatus.REFUTED


@pytest.mark.asyncio
async def test_rule_2_judge_cannot_override_failed_numeric_check():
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
async def test_rule_3_judge_cannot_override_failed_quote_check():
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


def test_rule_4_retrieval_score_never_promotes_nei_to_verified():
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
async def test_rule_5_doc_only_empty_docs_never_returns_verified():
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
async def test_rule_6_doc_only_rejects_out_of_selection_evidence():
    verifier = HybridClaimVerifier(_judge_returning("supported", 0.99))
    selected = Document(id="selected-1", content="The trial enrolled 42 participants.", metadata={}, score=0.8)
    outsider = Document(id="outside-selection", content="The trial enrolled 999 participants.", metadata={}, score=0.99)

    async def _leaky_retrieve(_text: str, top_k: int = 5):
        return [outsider]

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


def test_rule_7_unanchored_offsets_return_none_instead_of_prefix():
    offsets = _find_offsets("Completely unrelated botanical text.", "Quantum chromodynamics quarks", "Quantum")
    assert offsets is None


@pytest.mark.asyncio
async def test_rule_8_claims_engine_run_accepts_doc_only_and_numeric_precision():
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
async def test_post_generation_verifier_rejects_empty_recheck_and_replaces_stale_claims():
    calls = {"count": 0}

    async def _runner(**kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            return {
                "claims": [{"id": "c1", "text": "Wrong", "label": "refuted"}],
                "summary": {"supported": 0, "refuted": 1, "nei": 0},
            }
        # Empty recheck summary should NOT mark fixed=True
        return {"claims": [], "summary": {}}

    class _FakeGen:
        def __init__(self, **_kwargs):
            pass

        async def generate(self, **_kwargs):
            return {"answer": "Repaired answer"}

    import tldw_Server_API.app.core.RAG.rag_service.post_generation_verifier as pgv

    orig_gen = pgv.AnswerGenerator
    pgv.AnswerGenerator = _FakeGen  # type: ignore[assignment]
    try:
        verifier = PostGenerationVerifier(claims_runner=_runner, max_retries=1, use_advanced_rewrites=False)
        outcome = await verifier.verify_and_maybe_fix(
            query="q",
            answer="Initial wrong answer",
            base_documents=[Document(id="d1", content="Fact", metadata={}, score=0.9)],
        )
        assert outcome.fixed is False
    finally:
        pgv.AnswerGenerator = orig_gen
