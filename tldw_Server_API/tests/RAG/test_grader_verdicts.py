"""Keep explicit and unavailable judge verdicts distinct when filtering RAG documents."""

import json
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.RAG.rag_service.document_grader import DocumentGrader, GradingConfig
from tldw_Server_API.app.core.RAG.rag_service.quality_graders import FastGroundednessGrader

DOC = SimpleNamespace(id="article", content="published evidence", metadata={}, score=0.99)


@pytest.mark.asyncio
@pytest.mark.parametrize("response, expected", [
    ('{"is_relevant": false, "relevance_score": 0.99}', False),
    ('{"is_relevant": "false", "relevance_score": 0.99}', False),
    ('{"is_relevant": "no", "relevance_score": 0.99}', False),
    ("Irrelevant.", False),
    ("Unrelated.", False),
    ("The document is not helpful.", False),
    ("Yes, this document is relevant.", True),
    ("Yes, this is relevant; no additional sources needed.", True),
    ("<think>not relevant</think> Yes, relevant.", True),
    ('{"is_relevant": "yes", "relevance_score": 0.75}', True),
    ('{"is_relevant": true, "relevance_score": 0.75}', True),
])
async def test_verdict_controls_filtering_even_with_a_high_retrieval_score(response, expected):
    grader = DocumentGrader(analyze_fn=lambda *args, **kwargs: response)
    docs, metadata = await grader.filter_relevant("query", [DOC], threshold=0.3)
    assert docs == ([DOC] if expected else [])
    assert metadata["relevant_count"] == metadata["filtered_count"] == int(expected)
    assert metadata["grading_results"][0]["is_relevant"] is expected
    if not expected:
        assert metadata["avg_relevance"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", [
    '{"reasoning": "relevant", "relevance_score": 0.9}',
    '{"is_relevant": ["relevant"], "relevance_score": 0.9}',
    '{"is_relevant": true, "relevance_score": "NaN"}',
    '{"is_relevant": true, "relevance_score": "Infinity"}',
    '{"is_relevant": true, "relevance_score": true}',
    '{"is_relevant": true, "reasoning": "useful"',
    "Unable to judge.",
    '["relevant"]',
    'Verdict: {"is_relevant":true, "reasoning":"useful"',
    '{} {"is_relevant":true,"relevance_score":0.99}',
])
async def test_unusable_judgment_honors_disabled_retrieval_fallback(raw):
    grader = DocumentGrader(analyze_fn=lambda *args, **kwargs: raw, config=GradingConfig(fallback_to_score=False))
    docs, meta = await grader.filter_relevant("query", [DOC], threshold=0)
    assert docs == []
    result, = meta["grading_results"]
    assert (result["method"], result["is_relevant"], result["score"]) == ("error_fallback", False, 0.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("verdict", [False, "False", "no", " TRUE ", "yes", [], "unknown", None])
async def test_groundedness_uses_only_recognized_verdicts(verdict):
    fields = {"confidence": 0.8}
    if verdict is not None:
        fields["is_grounded"] = verdict
    grader = FastGroundednessGrader(analyze_fn=lambda *args, **kwargs: json.dumps(fields))
    result = await grader.grade("query", "answer", [DOC])
    if verdict in ([], "unknown", None):
        assert result.method == "error_fallback"
        assert result.metadata["verification_available"] is False
        assert result.is_grounded is False
    else:
        assert result.method == "llm"
        assert result.is_grounded is (str(verdict).strip().lower() in {"true", "yes"})


@pytest.mark.asyncio
async def test_explicit_negative_with_unusable_score_cannot_reintroduce_retrieval_match():
    grader = DocumentGrader(analyze_fn=lambda *args, **kwargs: '{"is_relevant":false,"relevance_score":"NaN"}')
    docs, meta = await grader.filter_relevant("query", [DOC], threshold=0)
    assert docs == []
    assert meta["relevant_count"] == 0
    assert meta["grading_results"][0]["score"] == 0.0

@pytest.mark.asyncio
@pytest.mark.parametrize("response", ["[]", "Not a judgment.", '{"is_grounded":true', '{"is_grounded":true,"confidence":"NaN"}'])
async def test_malformed_groundedness_reports_unavailable(response):
    result = await FastGroundednessGrader(analyze_fn=lambda *a, **kw: response).grade("query", "answer", [DOC])
    assert (result.is_grounded, result.confidence, result.metadata["verification_available"]) == (False, 0.0, False)


@pytest.mark.asyncio
async def test_unclear_verdict_identifies_retrieval_score_fallback():
    result = await DocumentGrader(analyze_fn=lambda *a, **kw: "Unable to judge.").grade_document("query", DOC)
    assert (result.method, result.relevance_score) == ("score_fallback", DOC.score)
    assert result.metadata["verification_available"] is False


@pytest.mark.asyncio
async def test_filter_count_uses_applied_threshold():
    grader = DocumentGrader(analyze_fn=lambda *a, **kw: '{"is_relevant":true,"relevance_score":0.1}')
    docs, metadata = await grader.filter_relevant("query", [DOC], threshold=0.5)
    assert docs == []
    assert metadata["relevant_count"] == metadata["filtered_count"] == 0
