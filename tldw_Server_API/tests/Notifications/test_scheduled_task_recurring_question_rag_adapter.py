from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.schemas.rag_schemas_unified import UnifiedRAGResponse
from tldw_Server_API.app.core.Embeddings.provider_runtime import is_embeddings_refusal
from tldw_Server_API.app.core.Scheduled_Tasks.recurring_question_rag_adapter import (
    RecurringQuestionRAGError,
    build_rag_request_from_definition,
    classify_rag_response,
    execute_recurring_question_rag,
    safe_rag_request_snapshot,
)


def _definition(question: str = "What changed?") -> SimpleNamespace:
    return SimpleNamespace(
        id="definition-1",
        input={"question": question},
        finding_policy={"preset": "balanced_findings", "min_score": 0.25, "top_k": 8},
    )


def test_build_rag_request_maps_scope_policy_and_generation_disabled():
    request = build_rag_request_from_definition(
        _definition(),
        scope_snapshot={"mode": "sources", "sources": ["media_db", "notes"]},
        finding_policy={"preset": "balanced_findings", "min_score": 0.25, "top_k": 8},
        generation_mode="disabled",
    )

    assert request.query == "What changed?"  # nosec B101
    assert request.sources == ["media_db", "notes"]  # nosec B101
    assert request.rag_profile == "balanced"  # nosec B101
    assert request.top_k == 8  # nosec B101
    assert request.min_score == 0.25  # nosec B101
    assert request.enable_generation is False  # nosec B101


def test_build_rag_request_rejects_empty_scope():
    with pytest.raises(RecurringQuestionRAGError, match="scope_empty"):
        build_rag_request_from_definition(
            _definition(),
            scope_snapshot={"mode": "sources", "sources": []},
            finding_policy={"preset": "balanced_findings"},
        )


def test_build_rag_request_refuses_a_stored_limit_the_search_cannot_apply():
    with pytest.raises(RecurringQuestionRAGError, match="scope_unsupported") as caught:
        build_rag_request_from_definition(
            _definition(),
            scope_snapshot={"mode": "sources", "sources": ["media_db"], "collection_ids": [7], "tag_ids": []},
            finding_policy={"preset": "balanced_findings"},
        )

    assert caught.value.retryable is False  # nosec B101
    assert caught.value.details == {"fields": ["collection_ids"]}  # nosec B101


def test_safe_rag_request_snapshot_strips_private_and_raw_fields():
    request = build_rag_request_from_definition(
        _definition(),
        scope_snapshot={"mode": "sources", "sources": ["media_db"]},
        finding_policy={
            "preset": "balanced_findings",
            "api_key": "secret",
            "raw_text": "RAW FULL SOURCE TEXT",
        },
    )

    snapshot = safe_rag_request_snapshot(request, extra={"access_token": "secret", "rawText": "RAW FULL SOURCE TEXT"})

    assert snapshot["query"] == "What changed?"  # nosec B101
    assert "api_key" not in str(snapshot)  # nosec B101
    assert "access_token" not in str(snapshot)  # nosec B101
    assert "RAW FULL SOURCE TEXT" not in str(snapshot)  # nosec B101


def test_safe_rag_request_snapshot_preserves_nonsecret_content_metadata():
    request = build_rag_request_from_definition(
        _definition(),
        scope_snapshot={"mode": "sources", "sources": ["media_db"]},
        finding_policy={"preset": "balanced_findings"},
    )

    snapshot = safe_rag_request_snapshot(
        request,
        extra={
            "content_type": "text/html",
            "content_length": 4096,
            "content": "RAW DOCUMENT BODY",
        },
    )

    assert snapshot["extra"]["content_type"] == "text/html"  # nosec B101
    assert snapshot["extra"]["content_length"] == 4096  # nosec B101
    assert "RAW DOCUMENT BODY" not in str(snapshot)  # nosec B101


@pytest.mark.asyncio
async def test_execute_recurring_question_rag_classifies_synthesized_and_evidence_only_findings():
    request = build_rag_request_from_definition(
        _definition(),
        scope_snapshot={"mode": "sources", "sources": ["media_db"]},
        finding_policy={"preset": "balanced_findings"},
        generation_mode="optional",
    )

    async def _synthesized(_request):
        return UnifiedRAGResponse(
            query=_request.query,
            documents=[{"id": "doc-1", "title": "Doc", "score": 0.91, "snippet": "short"}],
            generated_answer="A useful answer.",
        )

    synthesized = await execute_recurring_question_rag(request, rag_executor=_synthesized)

    assert synthesized.outcome == "finding"  # nosec B101
    assert synthesized.answer_mode == "synthesized"  # nosec B101
    assert synthesized.answer == "A useful answer."  # nosec B101

    async def _evidence_only(_request):
        return UnifiedRAGResponse(
            query=_request.query,
            documents=[{"id": "doc-1", "title": "Doc", "score": 0.91, "snippet": "short"}],
            generated_answer=None,
        )

    evidence_only = await execute_recurring_question_rag(request, rag_executor=_evidence_only)

    assert evidence_only.outcome == "finding"  # nosec B101
    assert evidence_only.answer_mode == "evidence_only"  # nosec B101
    assert evidence_only.answer is None  # nosec B101


_DENIED = HTTPException(
    status_code=403,
    detail={"error_code": "model_denied", "message": "The selected model is disabled by administrator policy."},
)


_STORE_OUTAGE = HTTPException(
    status_code=503,
    detail={
        "error_code": "credential_store_unavailable",
        "message": "Provider credential storage is temporarily unavailable.",
    },
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (_DENIED, ("model_denied", False)),
        (_STORE_OUTAGE, ("credential_store_unavailable", True)),  # an outage retries, as before K
        (RuntimeError("rag down"), ("rag_unavailable", True)),
    ],
    ids=["embeddings_refusal", "store_outage", "other_failure"],
)
async def test_execute_recurring_question_rag_retries_only_what_a_retry_can_fix(failure, expected):
    request = build_rag_request_from_definition(
        _definition(),
        scope_snapshot={"mode": "sources", "sources": ["media_db"]},
        finding_policy={"preset": "balanced_findings"},
        generation_mode="optional",
    )

    async def _failing(_request):
        raise failure

    with pytest.raises(RecurringQuestionRAGError) as caught:
        await execute_recurring_question_rag(request, rag_executor=_failing)

    assert (caught.value.code, caught.value.retryable) == expected  # nosec B101
    assert is_embeddings_refusal(_DENIED)  # nosec B101 - the refusal an admin-denied embedding model raises
    assert is_embeddings_refusal(_STORE_OUTAGE)  # nosec B101 - and the one an unreadable override store raises


_HERON = "The heron survey found forty nests at Willow Lake. "
_FILLER = (
    "What the council decided about the latest budget for the country account is set out below, "
    "and the other parties agreed. "
)
_MINUTES = "Staff met on Monday and approved supplies. " * 20


@pytest.mark.parametrize(
    ("text", "question", "expected"),
    [
        (_FILLER + _MINUTES + _HERON + _MINUTES, "What is new about the heron?", "forty nests"),
        (_MINUTES + _FILLER * 3 + _MINUTES + _HERON + _MINUTES, "What is the latest heron count?", "forty nests"),
        (_MINUTES + _FILLER * 3 + _MINUTES + _HERON + _MINUTES, "How many herons are there now?", "forty nests"),
        (_MINUTES + _FILLER * 3 + _HERON, "What does the report say about the heron?", "forty nests"),
        ("İstanbul'da toplantı yapıldı. " * 400 + "Balıkçıl sayımı kırk yuva buldu.", "balıkçıl sayımı yuva", "Balıkçıl"),
        ("会议批准了预算。" * 200 + "苍鹭调查发现四十个巢。", "苍鹭调查有多少巢？", "苍鹭"),
        (_MINUTES + _HERON, "Zebra?", "Staff met on Monday"),
    ],
    ids=["common-words", "filler", "plural", "report", "turkish", "chinese", "no-match"],
)
def test_finding_shows_the_passage_that_matches_the_question(text, question, expected):
    result = classify_rag_response(
        UnifiedRAGResponse(query=question, documents=[{"id": "1", "content": text, "score": 0.5}]),
        generation_mode="disabled",
        finding_policy={},
    )

    snippet = result.source_refs[0]["snippet"]
    assert expected in snippet  # nosec B101
    assert len(snippet) <= 303  # nosec B101
