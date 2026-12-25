"""RAG adapter for Recurring Question scheduled tasks."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any, Callable

from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import owns_chacha_checkouts
from tldw_Server_API.app.core.exceptions import LLMPolicyRefusal, LLMQuotaExceededError, RecurringQuestionRAGError
from tldw_Server_API.app.core.RAG.rag_schemas_unified import UnifiedRAGRequest, UnifiedRAGResponse

_PRIVATE_KEY_PARTS = (
    "api_key",
    "apikey",
    "access_token",
    "token",
    "secret",
    "password",
    "raw_text",
    "rawtext",
    "full_text",
    "document_text",
    "content",
)


@dataclass(frozen=True)
class RecurringQuestionRAGResult:
    """Classified result from one Recurring Question RAG execution."""

    outcome: str
    title: str
    summary: str
    answer: Any | None = None
    answer_mode: str = "none"
    confidence: dict[str, Any] = field(default_factory=dict)
    source_refs: list[dict[str, Any]] = field(default_factory=list)
    evidence_summary: dict[str, Any] = field(default_factory=dict)
    failure_reason: dict[str, Any] | None = None
    response_metadata: dict[str, Any] = field(default_factory=dict)


def build_rag_request_from_definition(
    definition: Any,
    *,
    scope_snapshot: dict[str, Any],
    finding_policy: dict[str, Any],
    generation_mode: str = "optional",
) -> UnifiedRAGRequest:
    """Map a Recurring Question definition snapshot to a safe Unified RAG request."""
    sources = _sources_from_scope(scope_snapshot)
    if not sources:
        raise RecurringQuestionRAGError("scope_empty", retryable=False)
    question = str(getattr(definition, "input", {}).get("question") or "").strip()
    if not question:
        raise RecurringQuestionRAGError("question_empty", retryable=False)
    top_k = _coerce_int(finding_policy.get("top_k"), default=10, minimum=1, maximum=100)
    min_score = _coerce_float(finding_policy.get("min_score"), default=0.0, minimum=0.0, maximum=1.0)
    profile = _profile_for_policy(finding_policy)
    enable_generation = generation_mode != "disabled"
    request_payload: dict[str, Any] = {
        "query": question,
        "sources": sources,
        "rag_profile": profile,
        "top_k": top_k,
        "min_score": min_score,
        "enable_generation": enable_generation,
        "enable_chunk_citations": True,
        # Each run must see what was added since the last one, not that run's cached result.
        "enable_cache": False,
    }
    if scope_snapshot.get("workspace_id"):
        request_payload["workspace_id"] = str(scope_snapshot["workspace_id"])
    collection_ids = scope_snapshot.get("collection_ids")
    if isinstance(collection_ids, list) and collection_ids:
        with_context = collection_ids[0]
        try:
            request_payload["collection_id"] = int(with_context)
        except (TypeError, ValueError):
            pass
    return UnifiedRAGRequest(**request_payload)


async def execute_recurring_question_rag(
    request: UnifiedRAGRequest,
    *,
    owner_user_id: int | None = None,
    rag_executor: Callable[[UnifiedRAGRequest], Any] | None = None,
    generation_mode: str = "optional",
    finding_policy: dict[str, Any] | None = None,
) -> RecurringQuestionRAGResult:
    """Execute RAG and classify the response.

    Without an injected ``rag_executor`` the search runs on the databases of ``owner_user_id``.
    """

    async def _search(search_request: UnifiedRAGRequest) -> Any:
        if rag_executor is None:
            return await _search_owner_library(search_request, owner_user_id)
        found = rag_executor(search_request)
        return await found if inspect.isawaitable(found) else found

    try:
        try:
            response = await _search(request)
        except (LLMQuotaExceededError, LLMPolicyRefusal):
            if generation_mode == "required" or not request.enable_generation:
                raise
            # An optional answer was refused: report the evidence without one.
            response = await _search(request.model_copy(update={"enable_generation": False}))
    except RecurringQuestionRAGError:
        raise
    except (LLMQuotaExceededError, LLMPolicyRefusal) as exc:
        raise RecurringQuestionRAGError(exc.failure_code, retryable=exc.retryable) from exc
    except Exception as exc:
        from tldw_Server_API.app.core.Embeddings.provider_runtime import is_embeddings_refusal

        if is_embeddings_refusal(exc):
            # An admin denial or a bad embeddings configuration fails the run with the code; a store outage retries.
            detail: dict[str, Any] = exc.detail if isinstance(exc.detail, dict) else {}
            code = str(detail.get("error_code") or "provider_request_invalid")
            raise RecurringQuestionRAGError(code, retryable=code == "credential_store_unavailable") from exc
        raise RecurringQuestionRAGError(
            "rag_unavailable",
            retryable=True,
            details={"error_type": type(exc).__name__},
        ) from exc
    if not isinstance(response, UnifiedRAGResponse):
        response = UnifiedRAGResponse.model_validate(response)
    return classify_rag_response(
        response,
        generation_mode=generation_mode,
        finding_policy=finding_policy or {},
    )


def classify_rag_response(
    response: UnifiedRAGResponse,
    *,
    generation_mode: str,
    finding_policy: dict[str, Any],
) -> RecurringQuestionRAGResult:
    """Classify a Unified RAG response into run/result semantics."""
    evidence_summary = summarize_rag_response(response)
    source_refs = _source_refs(response.documents)
    if response.errors:
        return RecurringQuestionRAGResult(
            outcome="degraded",
            title="Recurring Question RAG failed",
            summary="RAG returned errors while processing the question.",
            evidence_summary=evidence_summary,
            failure_reason={"code": "rag_response_error", "messages": list(response.errors)},
            response_metadata=response.metadata,
        )
    if not response.documents:
        return RecurringQuestionRAGResult(
            outcome="no_match",
            title="No matching sources found",
            summary="No searchable source matched this recurring question.",
            confidence={"label": "none"},
            evidence_summary=evidence_summary,
            response_metadata=response.metadata,
        )
    answer = response.generated_answer
    if isinstance(answer, dict):
        answer = answer.get("answer") or answer.get("text") or answer
    if generation_mode == "required" and not answer:
        return RecurringQuestionRAGResult(
            outcome="degraded",
            title="Answer generation unavailable",
            summary="Matching evidence was found, but required answer generation did not produce an answer.",
            confidence={"label": "low"},
            source_refs=source_refs,
            evidence_summary=evidence_summary,
            failure_reason={"code": "generation_required_unavailable"},
            response_metadata=response.metadata,
        )
    confidence = _confidence_from_documents(response.documents, finding_policy)
    if answer:
        return RecurringQuestionRAGResult(
            outcome="finding",
            title="Possible answer found",
            summary=_short_text(str(answer), limit=240),
            answer=answer,
            answer_mode="synthesized",
            confidence=confidence,
            source_refs=source_refs,
            evidence_summary=evidence_summary,
            response_metadata=response.metadata,
        )
    return RecurringQuestionRAGResult(
        outcome="finding",
        title="Relevant evidence found",
        summary="Matching evidence was found, but no generated answer was produced.",
        answer=None,
        answer_mode="evidence_only",
        confidence=confidence,
        source_refs=source_refs,
        evidence_summary=evidence_summary,
        response_metadata=response.metadata,
    )


def summarize_rag_response(response: UnifiedRAGResponse) -> dict[str, Any]:
    """Return a compact, storage-safe response summary."""
    return {
        "document_count": len(response.documents),
        "citation_count": len(response.citations or []) + len(response.chunk_citations or []),
        "answer_present": bool(response.generated_answer),
        "total_time": response.total_time,
        "cache_hit": response.cache_hit,
    }


def safe_rag_request_snapshot(
    request: UnifiedRAGRequest,
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a storage-safe RAG request snapshot."""
    snapshot = {
        "query": request.query,
        "sources": list(request.sources or []),
        "rag_profile": request.rag_profile,
        "search_mode": request.search_mode,
        "top_k": request.top_k,
        "min_score": request.min_score,
        "enable_generation": request.enable_generation,
        "workspace_id": request.workspace_id,
        "collection_id": request.collection_id,
    }
    if extra:
        snapshot["extra"] = extra
    return _sanitize_snapshot(snapshot)


@owns_chacha_checkouts
async def _search_owner_library(request: UnifiedRAGRequest, owner_user_id: int | None) -> UnifiedRAGResponse:
    """Run the search on the owner's databases; without a valid owner, fail instead of using another library."""
    if type(owner_user_id) is not int or owner_user_id <= 0:
        raise RecurringQuestionRAGError("owner_missing", retryable=False)
    from tldw_Server_API.app.core.Character_Chat.chacha_db_provider import get_chacha_db_for_owner
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
    from tldw_Server_API.app.core.RAG.rag_service.unified_pipeline import RagRunConfig, run_rag_pipeline

    owner = str(owner_user_id)
    media_db_path = str(DatabasePaths.get_media_db_path(owner_user_id))
    with (
        scoped_context(user_id=owner_user_id, is_admin=False),
        managed_media_database(owner, db_path=media_db_path, initialize=False) as media_db,
    ):
        chacha_db = await get_chacha_db_for_owner(owner_user_id)
        return await run_rag_pipeline(
            RagRunConfig.from_kwargs(
                **{
                    **request.model_dump(),
                    "user_id": owner,
                    "feedback_user_id": owner,
                    "media_db": media_db,
                    "chacha_db": chacha_db,
                }
            )
        )


def _sources_from_scope(scope: dict[str, Any]) -> list[str]:
    if scope.get("mode") == "all_searchable_library":
        raw_sources = scope.get("resolved_sources")
    else:
        raw_sources = scope.get("sources")
    if not isinstance(raw_sources, list):
        return []
    return list(dict.fromkeys(source.strip() for source in raw_sources if isinstance(source, str) and source.strip()))


def _profile_for_policy(policy: dict[str, Any]) -> str:
    preset = str(policy.get("preset") or "balanced_findings")
    if preset == "high_confidence_only":
        return "accuracy"
    return "balanced"


def _confidence_from_documents(documents: list[dict[str, Any]], finding_policy: dict[str, Any]) -> dict[str, Any]:
    scores = [_coerce_float(doc.get("score"), default=0.0, minimum=0.0, maximum=1.0) for doc in documents]
    best = max(scores or [0.0])
    min_score = _coerce_float(finding_policy.get("min_score"), default=0.0, minimum=0.0, maximum=1.0)
    if best >= max(0.8, min_score):
        label = "high"
    elif best >= max(0.5, min_score):
        label = "medium"
    else:
        label = "low"
    return {"label": label, "best_score": best}


def _source_refs(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []
    for index, document in enumerate(documents[:5]):
        # The pipeline keeps the title in the metadata and the passage in "content".
        metadata = document.get("metadata") or {}
        refs.append(
            {
                "source_id": str(
                    document.get("source_id")
                    or document.get("media_id")
                    or document.get("id")
                    or f"source-{index + 1}"
                ),
                "title": _short_text(
                    str(
                        document.get("title") or metadata.get("title") or document.get("source") or "Untitled"
                    ),
                    limit=160,
                ),
                "score": document.get("score"),
                "snippet": _short_text(
                    str(
                        document.get("snippet")
                        or document.get("excerpt")
                        or document.get("summary")
                        or document.get("content")
                        or ""
                    ),
                    limit=300,
                ),
            }
        )
    return refs


def _sanitize_snapshot(value: Any) -> Any:
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            if _is_private_key(str(key)):
                continue
            sanitized[key] = _sanitize_snapshot(item)
        return sanitized
    if isinstance(value, list):
        return [_sanitize_snapshot(item) for item in value]
    if isinstance(value, str):
        return _short_text(value, limit=500)
    return value


def _is_private_key(key: str) -> bool:
    normalized = "".join(ch for ch in key.lower() if ch.isalnum() or ch == "_")
    compact = normalized.replace("_", "")
    for part in _PRIVATE_KEY_PARTS:
        compact_part = part.replace("_", "")
        if part == "content":
            if normalized == part or compact == compact_part:
                return True
            continue
        if part in normalized or compact_part in compact:
            return True
    return False


def _short_text(value: str, *, limit: int) -> str:
    normalized = " ".join(value.split())
    if len(normalized) <= limit:
        return normalized
    return f"{normalized[: limit - 1].rstrip()}..."


def _coerce_int(value: Any, *, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(maximum, parsed))


def _coerce_float(value: Any, *, default: float, minimum: float, maximum: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(maximum, parsed))
