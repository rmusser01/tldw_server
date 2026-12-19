"""One placement and support contract for generated text, independent of provider."""

import pytest

from tldw_Server_API.app.core.Claims_Extraction import citation_support
from tldw_Server_API.app.core.Claims_Extraction.claims_engine import ClaimsEngine, ClaimVerification
from tldw_Server_API.app.core.RAG.rag_service.types import Document, VerificationStatus
from tldw_Server_API.app.core.Research_Workspace.section_verification import render_claim_verification


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["chapter", "overview", "qa"])
async def test_passage_support_cannot_hide_a_placement_gap(monkeypatch, stage):
    async def supported(unit, *args, **kwargs):
        return {**unit, "status": "supported", "reason": "Supported."}

    monkeypatch.setattr(citation_support, "_verify_unit", supported)
    answer = "The council acts. The mayor signs [P2]."
    report = await citation_support.verify_cited_text(
        answer, {"P2": {"text": "The council acts and the mayor signs."}}, provider="test", model="test",
        analyze_fn=supported, context={"stage": stage},
    )
    assert report["verdict"] == "supported"
    assert report["citation_review"] == citation_support.local_citation_gaps(answer, {"P2"})
    assert report["citation_review"][0]["reason"] == "shared_trailing_citation"
    assert report["quality"] == {
        "citation_completeness": {"passed": 0, "total": 1},
        "citation_correctness": {"passed": 1, "total": 1},
        "answer_completeness": None,
    }
    assert "share a citation" in render_claim_verification(report)


@pytest.mark.asyncio
@pytest.mark.parametrize("text,reason", [
    ("The mayor signs.", "missing_citation"),
    ("The mayor signs [P99].", "unknown_citation"),
    ("[P1]", "citation_without_claim"),
])
async def test_missing_or_orphaned_sources_never_get_semantic_credit(text, reason):
    report = await citation_support.verify_cited_text(
        text, {"P1": {"text": "Sign."}}, provider="test", model="test",
    )
    assert report["citation_review"][0]["reason"] == reason
    assert report["quality"]["citation_correctness"] == {"passed": 0, "total": 0}
    assert report["quality"]["citation_completeness"] == {"passed": 0, "total": 1}


@pytest.mark.asyncio
async def test_rag_checks_only_numbered_prompt_passages_and_keeps_unchecked_denominator(monkeypatch):
    engine = ClaimsEngine(lambda *a: None)
    other = Document(id="wrong", content="The mayor signs.", metadata={})
    cited = Document(id="right", content="The mayor objects.", metadata={})
    seen = []

    async def verify(**kwargs):
        assert kwargs["retrieve_fn"] is None and kwargs["doc_only_mode"]
        seen.append(kwargs["base_documents"])
        return ClaimVerification(kwargs["claim"], status=VerificationStatus.REFUTED)

    monkeypatch.setattr(engine.verifier, "verify", verify)
    result = await engine.run(
        "The mayor signs [2]. The mayor signs [3]. The mayor signs [1].", "Who signs?",
        [other, cited, other], citation_documents=[other, cited], claims_max=2,
    )
    assert seen == [[cited]]
    assert result["summary"]["citation_review"][0]["reason"] == "unknown_citation"
    assert result["summary"]["quality"]["citation_completeness"] == {"passed": 2, "total": 3}
    assert result["summary"]["quality"]["citation_correctness"] == {"passed": 0, "total": 1}
    assert result["summary"]["quality"]["answer_completeness"] is None


@pytest.mark.asyncio
async def test_numbered_rag_preserves_scope_even_when_judge_accepts_an_overstatement(monkeypatch):
    engine = ClaimsEngine(lambda *a: None)
    docs = [Document(id="export", content="Programs aimed at embedding firms in supply chains.", metadata={})]

    async def verify(**kwargs):
        return ClaimVerification(kwargs["claim"], status=VerificationStatus.VERIFIED)

    monkeypatch.setattr(engine.verifier, "verify", verify)
    result = await engine.run("Programs embedding firms in supply chains [1].", "What changed?",
                              docs, citation_documents=docs)
    assert result["summary"]["supported"] == 0
    assert "goal" in result["claims"][0]["rationale"]


@pytest.mark.asyncio
async def test_workspace_unavailable_source_is_a_gap_even_with_recognized_id():
    report = await citation_support.verify_cited_text(
        "The mayor signs [P1].", {"P1": {"resolution_error": "citation_source_changed_or_unresolved"}},
        provider="test", model="test",
    )
    assert report["quality"]["citation_completeness"] == {"passed": 0, "total": 1}
    assert report["findings"][0]["status"] == "not_checked"


@pytest.mark.asyncio
async def test_unknown_prompt_order_cannot_credit_an_agentic_synthetic_document(monkeypatch):
    engine = ClaimsEngine(lambda *a: None)
    synthetic = Document(id="combined", content="The mayor signs.", metadata={})

    async def forbidden(**kwargs):
        pytest.fail("Cannot infer numbered sources from a synthetic document")

    monkeypatch.setattr(engine.verifier, "verify", forbidden)
    result = await engine.run("The mayor signs [1].", "Who signs?", [synthetic], citation_documents=[])
    assert result["summary"]["quality"]["citation_correctness"]["total"] == 0
    assert result["summary"]["citation_review"][0]["reason"] == "unknown_citation"
