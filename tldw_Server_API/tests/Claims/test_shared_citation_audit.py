"""One placement and support contract for generated text, independent of provider."""

import json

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


def _document(title: str, content: str, **metadata) -> Document:
    return Document(id=title, content=content, metadata={"title": title, "source": "media_db", **metadata})


async def _rag_statuses(answer: str, docs: list[Document]) -> tuple[list[tuple[str, str, list[int] | None]], dict]:
    """Run the RAG path with a judge that approves everything, to expose only the binding."""
    def analyze(*args, **kwargs):
        return json.dumps({"claims": [{"text": "Paris is the capital of France."}], "label": "supported",
                           "confidence": 0.9, "rationale": "ok", "evidence": []})

    result = await ClaimsEngine(analyze).run(answer, "capital?", docs, claim_extractor="llm",
                                             claim_verifier="llm", citation_documents=docs)
    return [(row["text"], row["status"], row["span"]) for row in result["claims"]], result["summary"]


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [
    "Paris is the capital of France. See [the docs](https://example.org) for details.",
    "Paris is the capital of France [sic].\n\nIt has many museums.",
    "Paris is the capital of France, says the [2019] report.",
    "Paris is the capital of France, with [1,200] museums.",
    "Paris is the capital of France [^1].",
    # The source's own note marker, copied with its sentence.
    "Paris is the capital of France [12].",
    # Not a form that can be matched, but its numbers are sources.
    "Paris is the capital of France [1-2].",
    "Paris is the capital of France [1; 2].",
])
async def test_a_bracket_that_names_no_source_keeps_normal_extraction(answer):
    docs = [_document("Atlas", "Paris is the capital of France [12]."), _document("Rivers", "The Seine is a river.")]
    claims, summary = await _rag_statuses(answer, docs)
    assert [(text, status) for text, status, _ in claims] == [("Paris is the capital of France.", "verified")]
    assert summary["citation_review"]


@pytest.mark.asyncio
@pytest.mark.parametrize("citation", ["[99]", "[3]", "[2-9]", "[3; 4]", "[Source 9]", "[Source 9: Atlas (media_db)]", "[3, PDF p. 12]"])
@pytest.mark.parametrize("documents", [2, 0])
async def test_an_invented_citation_is_not_found_even_when_it_is_the_only_one(citation, documents):
    docs = [_document("Atlas", "Paris is the capital of France [12]."), _document("Rivers", "The Seine is a river.")][:documents]
    claims, summary = await _rag_statuses(f"Paris is the capital of France {citation}.", docs)
    assert [status for _, status, _ in claims] == ["citation_not_found"]
    assert [gap["reason"] for gap in summary["citation_review"]] == ["unknown_citation"]


@pytest.mark.asyncio
@pytest.mark.parametrize("bracket", [
    "[the docs](https://example.org)", "[sic]", "[2019]", "[12]", "[Smith, 2019]", "[^1]", "[Paris]", "[1,200]", "[3-year]",
])
@pytest.mark.parametrize("answer", ["Paris {} is the capital [1].", "Paris is the capital {} [1]."])
async def test_a_bracket_beside_a_citation_is_part_of_the_claim(answer, bracket):
    docs = [_document("Atlas", f"Paris is the capital. [12] {bracket}")]
    answer = answer.format(bracket)
    claims, summary = await _rag_statuses(answer, docs)
    assert [(text, status) for text, status, _ in claims] == [(answer.removesuffix(" [1]."), "verified")]
    assert answer[slice(*claims[0][2])] in answer
    assert summary["citation_review"] == []


@pytest.mark.asyncio
async def test_an_unknown_number_beside_a_real_citation_is_still_not_found():
    claims, _ = await _rag_statuses("Paris is the capital [1].\n\nIt is large [99].\n\nIt is old [1][99].",
                                    [_document("Atlas", "Paris is the capital.")])
    assert [status for _, status, _ in claims] == ["verified", "citation_not_found", "citation_not_found"]


@pytest.mark.asyncio
@pytest.mark.parametrize("title", ["Atlas", "Acts 1, 2, 3"])
async def test_a_copied_prompt_label_cites_its_own_source(title):
    """The RAG prompt labels passages "[Source 1: Title (source)]" when citations are off."""
    docs = [_document(title, "Paris is the capital."), _document("Rivers", "The Seine is a river.")]
    answer = f"Paris is the capital [Source 1: {title} (media_db)]. The Seine is a river [2]."
    claims, summary = await _rag_statuses(answer, docs)
    assert [status for _, status, _ in claims] == ["verified", "verified"]
    assert claims[0][0] == "Paris is the capital"
    assert answer[slice(*claims[0][2])] == f"Paris is the capital [Source 1: {title} (media_db)]"
    assert summary["citation_review"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("page", "status"), [(12, "verified"), (872, "citation_not_found")])
async def test_rag_citation_with_a_wrong_page_is_not_credited(page, status):
    spans = [{"page_number": 12, "start_char": 0, "end_char": 21}]
    claims, _ = await _rag_statuses(f"Paris is the capital [1, PDF p. {page}].",
                                    [_document("Atlas", "Paris is the capital.", page_spans=spans)])
    assert claims[0][1] == status
