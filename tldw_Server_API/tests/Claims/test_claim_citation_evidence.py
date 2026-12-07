"""A verdict can cite only the returned source spans that contributed evidence."""

import json

import pytest

from tldw_Server_API.app.core.Claims_Extraction import claims_engine as engine
from tldw_Server_API.app.core.RAG.rag_service.guardrails import build_hard_citations
from tldw_Server_API.app.core.RAG.rag_service.types import Document


def test_no_evidence_has_no_span_and_explicit_excerpt_prefers_exact_text():
    assert engine._find_offsets("Electrical conductivity.", "Snow geese migrate.", "Unknown passage.") == (0, 0)
    source = "A probe was calibrated once. Later, the probe was calibrated twice."
    excerpt = "the probe was calibrated twice."
    start, end = engine._find_offsets(source, "The probe was calibrated three times.", excerpt)
    assert source[start:end] == excerpt


@pytest.mark.asyncio
async def test_nli_reports_only_documents_with_the_deciding_stance():
    judge = engine.HybridClaimVerifier(lambda *_: pytest.fail("unexpected remote judge"))
    claim = engine.Claim("c", "A helicopter made the rescue.")
    docs = [
        Document("other", "The bus arrived.", {}),
        Document("support", "A chopper rescued them.", {}),
        Document("opposes", "Nobody was rescued.", {}),
    ]
    scores = {
        "The bus arrived.": ("neutral", 0.99),
        "A chopper rescued them.": ("entailment", 0.98),
        "Nobody was rescued.": ("contradiction", 0.86),
    }

    def nli(pair):
        label, score = scores[pair["text"]]
        return [[{"label": label, "score": score}]]

    judge._nli = nli
    result = await judge.verify(claim, "", docs, mode="nli")
    assert result.status.value == "verified"
    assert result.citations == [{"doc_id": "support", "start": 0, "end": len(docs[1].content)}]


@pytest.mark.asyncio
async def test_llm_claim_cites_only_attributed_verbatim_evidence_returned_to_judge():
    excerpt = "The crew repaired the telescope."
    doc = Document("observatory", "Event log. " + excerpt, {})
    claim = engine.Claim("c", "Staff restored the instrument.")
    docs = [
        doc,
        Document("garden", "The roses bloomed.", {}),
        Document("rebuttal", f"The rejected assertion said: {claim.text}", {}),
    ]
    judgment = {
        "label": "supported",
        "confidence": 0.95,
        "rationale": "The log records repairs.",
        "evidence": [
            {"doc_id": "observatory", "snippet": excerpt},
            {"doc_id": "garden", "snippet": "Invented contents."},
            {"doc_id": "elsewhere", "snippet": excerpt},
        ],
    }
    judge = engine.HybridClaimVerifier(lambda *_args, **_kwargs: json.dumps(judgment))
    result = await judge.verify(claim, "", docs, mode="llm")
    expected = [{"doc_id": doc.id, "start": doc.content.index(excerpt), "end": len(doc.content)}]
    assert result.citations == expected
    payload = [
        {
            "text": claim.text,
            "label": result.label,
            "status": result.status.value,
            "citations": result.citations,
            "evidence": [{"doc_id": e.doc_id, "snippet": e.snippet} for e in result.evidence],
        }
    ]
    assert build_hard_citations(claim.text, docs, payload)["sentences"][0]["citations"] == expected


@pytest.mark.asyncio
async def test_llm_refuting_excerpt_cannot_overwrite_or_cite_verified_claim():
    original_content = "Daily log. No repairs were started today. Instrument remained offline."
    refuting_excerpt = "No repairs were started today."
    doc = Document("observatory", original_content, {}, score=0.9)
    claim = engine.Claim("c", 'The daily log states "Instrument remained offline."')
    judgment = {
        "label": "refuted",
        "confidence": 0.6,
        "rationale": "The log says no repairs started.",
        "evidence": [{"doc_id": "observatory", "snippet": refuting_excerpt}],
    }
    judge = engine.HybridClaimVerifier(lambda *_args, **_kwargs: json.dumps(judgment))
    result = await judge.verify(claim, "", [doc], mode="llm")
    assert result.status == engine.VerificationStatus.VERIFIED
    assert result.evidence[0].snippet == original_content
    assert result.citations == []


@pytest.mark.asyncio
async def test_llm_supporting_excerpt_cannot_overwrite_or_cite_numerical_error_claim():
    original_content = "Measurements recorded 12% humidity at station alpha."
    supporting_excerpt = "Measurements recorded 12% humidity"
    doc = Document("station", original_content, {}, score=0.9)
    claim = engine.Claim("c", "Station alpha recorded 99% humidity.")
    judgment = {
        "label": "supported",
        "confidence": 0.6,
        "rationale": "Station alpha was measured.",
        "evidence": [{"doc_id": "station", "snippet": supporting_excerpt}],
    }
    judge = engine.HybridClaimVerifier(lambda *_args, **_kwargs: json.dumps(judgment))
    result = await judge.verify(claim, "", [doc], mode="llm")
    assert result.status == engine.VerificationStatus.NUMERICAL_ERROR
    assert result.evidence[0].snippet == original_content
    assert result.citations == []
