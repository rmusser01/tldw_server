from __future__ import annotations

import asyncio
import contextlib
import re
import types
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any, Final, Literal, TypedDict, cast

from loguru import logger

from tldw_Server_API.app.core.Chat.Chat_Deps import (
    ChatAPIError,
    ChatAuthenticationError,
    ChatBadRequestError,
    ChatConfigurationError,
)
from tldw_Server_API.app.core.exceptions import LLMPolicyRefusal
from tldw_Server_API.app.core.LLM_Calls.provider_results import ADMIN_POLICY_CODES, ADMIN_REFUSAL_STATUS
from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import ByokResolutionError
from tldw_Server_API.app.core.RAG.exceptions import RAGDatabaseError
from tldw_Server_API.app.core.RAG.rag_service.agentic_chunker import (
    agentic_rag_pipeline,
)
from tldw_Server_API.app.core.RAG.rag_service.agentic_execution import (
    build_agentic_execution_context,
)
from tldw_Server_API.app.core.RAG.rag_service.generation import generate_streaming_response
from tldw_Server_API.app.core.RAG.rag_service.guardrails import (
    _MAX_GUARDRAIL_TEXT,
    build_extractive_hard_citations,
    build_hard_citations,
)
from tldw_Server_API.app.core.RAG.rag_service.pipeline.generation import extract_answer_spans
from tldw_Server_API.app.core.RAG.rag_service.pipeline.query_prep import answer_requirements
from tldw_Server_API.app.core.RAG.rag_service.request_resolution import ResolvedRAGRequest
from tldw_Server_API.app.core.RAG.rag_service.retrieval_plan import RetrievalPlan
from tldw_Server_API.app.core.RAG.rag_service.runtime_provider_call import (
    close_provider_stream,
)
from tldw_Server_API.app.core.RAG.rag_service.source_health import CANONICAL_KNOWLEDGE_SOURCE_IDS
from tldw_Server_API.app.core.RAG.rag_service.unified_pipeline import (
    normalize_documents_for_generation,
    unified_rag_pipeline,
)

RAGStreamEvent = dict[str, Any]


class _RAGTerminalEventRequired(TypedDict):
    schema_version: Literal[1]
    type: Literal["complete", "error"]
    code: str
    upstream_dispatched: bool
    output_emitted: bool
    allow_non_stream_fallback: bool
    message: str


class RAGTerminalEvent(_RAGTerminalEventRequired, total=False):
    """Versioned terminal event shared with Knowledge QA clients."""

    status_code: int


PipelineCallable = Callable[..., Awaitable[Any]]
GenerationCallable = Callable[..., Awaitable[Any]]
_PUBLIC_STREAM_ERROR_MESSAGE = "Search failed due to an internal error."
_PUBLIC_STREAM_COMPLETE_MESSAGE = "Search completed."
_RAG_STREAM_SCHEMA_VERSION: Final[Literal[1]] = 1
_RAG_REPLAY_CERTIFICATION_CODE = "stream_transport_unavailable"
_RAG_TERMINAL_CODE_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_MAX_TERMINAL_MESSAGE_LENGTH = 240
_RETRIEVAL_HEARTBEAT_SECONDS = 15.0
_RAG_PROVIDER_ERROR_MESSAGES = {
    "provider_request_invalid": "The selected provider or model is invalid.",
    "provider_authentication_failed": "The selected provider credentials could not be authenticated.",
    "invalid_provider_credentials": "The selected provider credentials are invalid.",
    "missing_provider_credentials": "The selected provider credentials are not configured.",
    "credential_store_unavailable": "Provider credential storage is temporarily unavailable.",
    "credential_scope_revoked": "The selected provider credential scope is no longer available.",
    "provider_disabled": "The selected provider is disabled by administrator policy.",
    "model_not_allowed": (
        "The selected model is not offered on the server's key for this provider. Your own provider key may serve it."
    ),
    "model_denied": "The selected model is disabled by administrator policy.",
    "provider_configuration_invalid": "The selected provider configuration is invalid.",
    "provider_unavailable": "The selected provider is currently unavailable.",
    "llm_policy_refused": "Input violates moderation policy",
}

_EXTRA_CONTROL_KEYS = {
    "build_agentic_execution_context",
    "generate_streaming_response",
    "request_defaults",
}


def _pipeline_context(extra_context: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in extra_context.items()
        if key not in _EXTRA_CONTROL_KEYS
    }


def classify_rag_provider_error(exc: BaseException) -> tuple[str, int, str] | None:
    """Return a bounded public code, status, and message for typed provider failures."""
    if isinstance(exc, LLMPolicyRefusal):  # moderation refused the call: its own 400, not an internal error
        code = LLMPolicyRefusal.failure_code
        return code, 400, _RAG_PROVIDER_ERROR_MESSAGES[code]
    if isinstance(exc, ByokResolutionError):
        code = getattr(exc, "policy_code", exc.code)
        code = code if code in _RAG_PROVIDER_ERROR_MESSAGES else "provider_configuration_invalid"
        status_code = 403 if code in ADMIN_POLICY_CODES else 503
        return code, status_code, _RAG_PROVIDER_ERROR_MESSAGES[code]
    if isinstance(exc, ChatBadRequestError):
        code = "provider_request_invalid"
        return code, 400, _RAG_PROVIDER_ERROR_MESSAGES[code]
    if isinstance(exc, ChatAuthenticationError):
        code = "provider_authentication_failed"
        return code, 502, _RAG_PROVIDER_ERROR_MESSAGES[code]
    if isinstance(exc, ChatConfigurationError):
        code = str(getattr(exc, "error_code", "provider_configuration_invalid"))
        if code in ADMIN_REFUSAL_STATUS:  # the provider base class's admin-override refusal (TASK-15581)
            return code, ADMIN_REFUSAL_STATUS[code], _RAG_PROVIDER_ERROR_MESSAGES[code]
        if code not in {"missing_provider_credentials", "provider_configuration_invalid"}:
            code = "provider_configuration_invalid"
        return code, 503, _RAG_PROVIDER_ERROR_MESSAGES[code]
    if isinstance(exc, ChatAPIError):
        try:
            upstream_status = int(exc.status_code)
        except (TypeError, ValueError):
            upstream_status = 0
        if upstream_status == 400:
            code, status_code = "provider_request_invalid", 400
        elif upstream_status in {401, 403}:
            code, status_code = "provider_authentication_failed", 502
        else:
            code, status_code = "provider_unavailable", 502
        return code, status_code, _RAG_PROVIDER_ERROR_MESSAGES[code]
    from tldw_Server_API.app.core.Embeddings.provider_runtime import is_embeddings_refusal

    if is_embeddings_refusal(exc):  # the embeddings runtime refused the request (admin policy, bad configuration)
        detail = exc.detail
        if isinstance(detail, dict):
            code = str(detail.get("error_code") or "provider_request_invalid")
            message = detail.get("message") or _RAG_PROVIDER_ERROR_MESSAGES.get(code) or "The embeddings request was refused."
            return code, exc.status_code, str(message)[:_MAX_TERMINAL_MESSAGE_LENGTH]
        return "provider_request_invalid", 400, str(detail)[:_MAX_TERMINAL_MESSAGE_LENGTH]
    return None


def is_valid_rag_terminal_event(event: object) -> bool:
    """Return whether an object satisfies the strict version-one terminal schema."""
    if not isinstance(event, dict):
        return False
    schema_version = event.get("schema_version")
    if type(schema_version) is not int or schema_version != _RAG_STREAM_SCHEMA_VERSION:
        return False
    event_type = event.get("type")
    if event_type not in {"complete", "error"}:
        return False
    code = event.get("code")
    message = event.get("message")
    if not isinstance(code, str) or _RAG_TERMINAL_CODE_RE.fullmatch(code) is None:
        return False
    if (
        not isinstance(message, str)
        or not message
        or len(message) > _MAX_TERMINAL_MESSAGE_LENGTH
    ):
        return False

    upstream_dispatched = event.get("upstream_dispatched")
    output_emitted = event.get("output_emitted")
    allow_fallback = event.get("allow_non_stream_fallback")
    if not all(
        type(value) is bool
        for value in (upstream_dispatched, output_emitted, allow_fallback)
    ):
        return False
    if "status_code" in event:
        status_code = event["status_code"]
        if type(status_code) is not int or not 100 <= status_code <= 599:
            return False
    if output_emitted and not upstream_dispatched:
        return False
    if event_type == "complete":
        return (
            code == "complete"
            and upstream_dispatched is True
            and allow_fallback is False
        )
    if code == "complete":
        return False
    if allow_fallback:
        return (
            code == _RAG_REPLAY_CERTIFICATION_CODE
            and upstream_dispatched is False
            and output_emitted is False
        )
    return True


def may_replay_non_stream(event: object) -> bool:
    """Allow replay only for certified pre-dispatch version-one errors."""
    return bool(
        is_valid_rag_terminal_event(event)
        and isinstance(event, dict)
        and event["schema_version"] == _RAG_STREAM_SCHEMA_VERSION
        and event["type"] == "error"
        and event["code"] == _RAG_REPLAY_CERTIFICATION_CODE
        and event["upstream_dispatched"] is False
        and event["output_emitted"] is False
        and event["allow_non_stream_fallback"] is True
    )


def _rag_terminal_event(
    *,
    event_type: Literal["complete", "error"],
    code: str,
    message: str,
    upstream_dispatched: bool,
    output_emitted: bool,
    allow_non_stream_fallback: bool = False,
    status_code: int | None = None,
) -> RAGTerminalEvent:
    event: RAGTerminalEvent = {
        "schema_version": _RAG_STREAM_SCHEMA_VERSION,
        "type": event_type,
        "code": code,
        "upstream_dispatched": upstream_dispatched,
        "output_emitted": output_emitted,
        "allow_non_stream_fallback": allow_non_stream_fallback,
        "message": message,
    }
    if status_code is not None:
        event["status_code"] = status_code
    if not is_valid_rag_terminal_event(event):
        raise ValueError("Invalid RAG terminal event")
    return event


def rag_complete_event(*, output_emitted: bool) -> RAGTerminalEvent:
    """Build the explicit terminal event for a clean upstream completion."""
    return _rag_terminal_event(
        event_type="complete",
        code="complete",
        message=_PUBLIC_STREAM_COMPLETE_MESSAGE,
        upstream_dispatched=True,
        output_emitted=output_emitted,
    )


def rag_internal_error_event(
    *,
    upstream_dispatched: bool,
    output_emitted: bool,
) -> RAGTerminalEvent:
    """Build a bounded terminal event for an unexpected internal failure."""
    return _rag_terminal_event(
        event_type="error",
        code="stream_internal_error",
        message=_PUBLIC_STREAM_ERROR_MESSAGE,
        upstream_dispatched=upstream_dispatched,
        output_emitted=output_emitted,
    )


def rag_provider_error_event(
    exc: BaseException,
    *,
    upstream_dispatched: bool = True,
    output_emitted: bool = False,
) -> RAGTerminalEvent | None:
    """Build a detail-free stream event for a typed provider failure."""
    classified = classify_rag_provider_error(exc)
    if classified is None:
        return None
    code, status_code, message = classified
    return _rag_terminal_event(
        event_type="error",
        code=code,
        message=message,
        upstream_dispatched=upstream_dispatched,
        output_emitted=output_emitted,
        status_code=status_code,
    )


def _value(
    payload: dict[str, Any],
    request_defaults: dict[str, Any],
    key: str,
    fallback: Any = None,
) -> Any:
    value = payload.get(key)
    if value is not None:
        return value
    return request_defaults.get(key, fallback)


def _to_int(value: Any, fallback: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback


def _metadata_for_doc(doc: Any) -> dict[str, Any]:
    if isinstance(doc, dict):
        metadata = doc.get("metadata") or {}
    else:
        metadata = getattr(doc, "metadata", {}) or {}
    return metadata if isinstance(metadata, dict) else {}


def _id_for_doc(doc: Any) -> Any:
    if isinstance(doc, dict):
        return doc.get("id")
    return getattr(doc, "id", None)


def _score_for_doc(doc: Any) -> float:
    metadata = _metadata_for_doc(doc)
    raw_score = doc.get("score") if isinstance(doc, dict) else getattr(doc, "score", None)
    if raw_score is None:
        raw_score = metadata.get("score", 0.0)
    try:
        return float(raw_score or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _documents_from_result(result: Any) -> list[Any]:
    if isinstance(result, dict):
        documents = result.get("documents") or result.get("sources") or []
    else:
        documents = getattr(result, "documents", []) or []
    return list(documents)


def _normalize_research_event(event: Any) -> dict[str, Any]:
    event_type_raw = getattr(event, "event_type", "research_update")
    event_type = str(event_type_raw) if event_type_raw is not None else "research_update"
    if not event_type.startswith("research_"):
        event_type = f"research_{event_type}"
    data = getattr(event, "data", {})
    if not isinstance(data, dict):
        data = {"value": data}
    return {"type": event_type, "data": data}


@dataclass
class _PrefetchedEvidence:
    """Keep an early clarification alongside retrieved evidence until dispatch."""

    documents: list[Any]
    clarification_answer: str | None = None
    security_filter: dict[str, int] | None = None
    source_status: dict[str, dict[str, Any]] | None = None


def _public_source_status(raw: Any) -> dict[str, dict[str, Any]] | None:
    """Expose only canonical source names and bounded retrieval diagnostics."""
    if not isinstance(raw, dict):
        return None
    result = {}
    for source in CANONICAL_KNOWLEDGE_SOURCE_IDS:
        entry = raw.get(source)
        if not isinstance(entry, dict):
            continue
        status, count = entry.get("status"), entry.get("count")
        if status not in ("searched", "empty", "unavailable", "error"):
            continue
        if type(count) is not int or count < 0:
            continue
        safe = {"status": status, "count": count}
        reason = entry.get("reason")
        if reason in ("no_retriever_configured", "retrieval_failed", "no_matching_entries", "security_filtered"):
            safe["reason"] = reason
        filtered_count = entry.get("filtered_artifact_count")
        if type(filtered_count) is int and filtered_count >= 0:
            safe["filtered_artifact_count"] = filtered_count
        result[source] = safe
    return result or None


async def _retrieve_standard_documents(
    *,
    resolved_request: ResolvedRAGRequest,
    retrieval_plan: RetrievalPlan,
    standard_pipeline: PipelineCallable,
    pipeline_kwargs: dict[str, Any],
    payload: dict[str, Any],
    progress_queue: asyncio.Queue[Any] | None = None,
) -> _PrefetchedEvidence:
    kwargs = dict(pipeline_kwargs)
    kwargs.setdefault("query", resolved_request.query)
    kwargs.setdefault("top_k", retrieval_plan.top_k)
    kwargs.setdefault("search_mode", retrieval_plan.search_mode)
    kwargs.setdefault("resolved_request", resolved_request)
    kwargs.setdefault("retrieval_plan", retrieval_plan)
    kwargs["enable_generation"] = False  # retrieval only: the stream makes the one answer call (TASK-15482)
    if kwargs.get("enable_pre_retrieval_clarification") is None:
        # Unset, the gate follows enable_generation: the request's, not this retrieval step's.
        kwargs["enable_pre_retrieval_clarification"] = bool(payload.get("enable_generation"))

    if progress_queue is not None and bool(payload.get("enable_research_progress", False)):

        async def _stream_research_progress(event: Any) -> None:
            await progress_queue.put(_normalize_research_event(event))

        kwargs["research_progress_callback"] = _stream_research_progress
        kwargs["enable_research_progress"] = True

    retrieval_result = await standard_pipeline(**kwargs)
    documents = _documents_from_result(retrieval_result)
    errors = (
        retrieval_result.get("errors", [])
        if isinstance(retrieval_result, dict)
        else getattr(retrieval_result, "errors", [])
    ) or []
    if not documents and any(
        error in {"document_retrieval_failed", "media_db_fallback_failed", "pipeline_failed"}
        for error in errors
    ):
        raise RAGDatabaseError("Document retrieval failed.", operation_type="search")
    metadata = (
        retrieval_result.get("metadata", {})
        if isinstance(retrieval_result, dict)
        else getattr(retrieval_result, "metadata", {})
    )
    clarification = metadata.get("clarification") if isinstance(metadata, dict) else None
    answer = None
    if isinstance(clarification, dict) and clarification.get("required") is True:
        answer = (
            retrieval_result.get("generated_answer")
            if isinstance(retrieval_result, dict)
            else getattr(retrieval_result, "generated_answer", None)
        )
        if not isinstance(answer, str) or not answer.strip():
            answer = "Could you clarify your request?"
    filter_outcome = metadata.get("security_filter") if isinstance(metadata, dict) else None
    safe_filter_outcome = None
    if isinstance(filter_outcome, dict) and all(
        type(filter_outcome.get(key)) is int and filter_outcome[key] >= 0
        for key in ("excluded_count", "retained_count")
    ):
        safe_filter_outcome = {key: filter_outcome[key] for key in ("excluded_count", "retained_count")}
    return _PrefetchedEvidence(
        documents=normalize_documents_for_generation(documents),
        clarification_answer=answer,
        security_filter=safe_filter_outcome,
        source_status=_public_source_status(metadata.get("source_status")) if isinstance(metadata, dict) else None,
    )


async def _retrieve_with_progress_events(
    *,
    resolved_request: ResolvedRAGRequest,
    retrieval_plan: RetrievalPlan,
    standard_pipeline: PipelineCallable,
    pipeline_kwargs: dict[str, Any],
    payload: dict[str, Any],
) -> AsyncGenerator[RAGStreamEvent | _PrefetchedEvidence, None]:
    progress_queue: asyncio.Queue[Any] = asyncio.Queue()
    done_marker = object()
    error_marker = object()

    async def _runner() -> None:
        try:
            docs = await _retrieve_standard_documents(
                resolved_request=resolved_request,
                retrieval_plan=retrieval_plan,
                standard_pipeline=standard_pipeline,
                pipeline_kwargs=pipeline_kwargs,
                payload=payload,
                progress_queue=progress_queue,
            )
            await progress_queue.put(docs)
        except Exception as exc:  # noqa: BLE001 - propagate after queued progress drains
            await progress_queue.put((error_marker, exc))
        finally:
            await progress_queue.put(done_marker)

    retrieval_task = asyncio.create_task(_runner())
    docs = _PrefetchedEvidence(documents=[])
    pending_error: Exception | None = None
    try:
        while True:
            try:
                queued = await asyncio.wait_for(progress_queue.get(), _RETRIEVAL_HEARTBEAT_SECONDS)
            except asyncio.TimeoutError:
                # Cold local model loading can exceed a proxy's idle budget.
                # Keep retrieval connected without certifying evidence or an answer.
                yield {"type": "heartbeat"}
                continue
            if queued is done_marker:
                break
            if isinstance(queued, tuple) and len(queued) == 2 and queued[0] is error_marker:
                pending_error = queued[1]
                continue
            if isinstance(queued, _PrefetchedEvidence):
                docs = queued
                continue
            yield queued
    finally:
        if not retrieval_task.done():
            retrieval_task.cancel()
            try:
                await retrieval_task
            except asyncio.CancelledError:
                pass
    await retrieval_task
    if pending_error is not None:
        raise pending_error
    yield docs


def _prefetch_documents(
    *,
    resolved_request: ResolvedRAGRequest,
    retrieval_plan: RetrievalPlan,
    standard_pipeline: PipelineCallable,
    pipeline_kwargs: dict[str, Any],
    payload: dict[str, Any],
) -> AsyncGenerator[RAGStreamEvent | _PrefetchedEvidence, None]:
    return _retrieve_with_progress_events(
        resolved_request=resolved_request,
        retrieval_plan=retrieval_plan,
        standard_pipeline=standard_pipeline,
        pipeline_kwargs=pipeline_kwargs,
        payload=payload,
    )


async def _run_agentic_prefetch(
    *,
    resolved_request: ResolvedRAGRequest,
    retrieval_plan: RetrievalPlan,
    agentic_pipeline: PipelineCallable,
    pipeline_kwargs: dict[str, Any],
    payload: dict[str, Any],
    request_defaults: dict[str, Any],
    context_builder: Callable[..., tuple[dict[str, Any], Any]],
) -> tuple[_PrefetchedEvidence, list[RAGStreamEvent]]:
    agentic_payload, agentic_cfg = context_builder(
        resolved_request=resolved_request,
        retrieval_plan=retrieval_plan,
        payload_override=payload,
    )
    result = await agentic_pipeline(
        query=resolved_request.query,
        sources=list(retrieval_plan.sources),
        media_db=pipeline_kwargs.get("media_db"),
        chacha_db=pipeline_kwargs.get("chacha_db"),
        media_db_path=pipeline_kwargs.get("media_db_path"),
        notes_db_path=pipeline_kwargs.get("notes_db_path"),
        character_db_path=pipeline_kwargs.get("character_db_path"),
        kanban_db_path=pipeline_kwargs.get("kanban_db_path"),
        search_mode=retrieval_plan.search_mode,
        fts_level=_value(agentic_payload, request_defaults, "fts_level"),
        hybrid_alpha=_value(agentic_payload, request_defaults, "hybrid_alpha"),
        top_k=retrieval_plan.top_k,
        min_score=retrieval_plan.min_score,
        index_namespace=retrieval_plan.index_namespace,
        agentic=agentic_cfg,
        enable_generation=False,
        enable_citations=False,
        include_chunk_citations=False,
        debug_mode=bool(_value(agentic_payload, request_defaults, "debug_mode", False)),
        explain_only=bool(_value(agentic_payload, request_defaults, "explain_only", False)),
        resolved_request=resolved_request,
        retrieval_plan=retrieval_plan,
        **(
            {"credential_runtime": pipeline_kwargs.get("credential_runtime")}
            if pipeline_kwargs.get("credential_runtime") is not None
            else {}
        ),
    )

    metadata = getattr(result, "metadata", {}) if result is not None else {}
    metadata = metadata if isinstance(metadata, dict) else {}
    events: list[RAGStreamEvent] = []
    plan = metadata.get("agentic_metrics", {})
    events.append({"type": "plan", "plan": plan})
    provenance = metadata.get("provenance")
    if provenance:
        events.append({"type": "spans", "count": len(provenance), "provenance": provenance[:50]})
    docs = normalize_documents_for_generation(_documents_from_result(result))
    return _PrefetchedEvidence(
        documents=docs, source_status=_public_source_status(metadata.get("source_status")),
    ), events


def _context_events(
    *,
    docs: list[Any],
    payload: dict[str, Any],
    request_defaults: dict[str, Any],
    security_filter: dict[str, int] | None = None,
    source_status: dict[str, dict[str, Any]] | None = None,
) -> list[RAGStreamEvent]:
    top_k_requested = _value(payload, request_defaults, "top_k", 10)
    top_k_limit = min(10, _to_int(top_k_requested, 10))

    top_contexts = []
    for doc in (docs or [])[:top_k_limit]:
        metadata = _metadata_for_doc(doc)
        source = doc.get("source") if isinstance(doc, dict) else getattr(doc, "source", None)
        content = doc.get("content") if isinstance(doc, dict) else getattr(doc, "content", None)
        context = {
            "id": _id_for_doc(doc),
            "title": metadata.get("title"),
            "score": _score_for_doc(doc),
            "url": metadata.get("url"),
            "source": metadata.get("source_type") or metadata.get("source") or getattr(source, "value", source),
        }
        if isinstance(content, str) and content:
            context["excerpt"] = content[:4000]
        # Retain only public evidence fields from already-authorized retrieval.
        # Never forward the whole metadata dictionary or invent source provenance.
        for key in (
            "source_id",
            "source_type",
            "chunk_id",
            "evidence_origin",
            "source_status",
            "unavailable_reason",
            "page_number",
        ):
            value = metadata.get(key)
            if key == "source_id" and value is None:
                value = metadata.get("media_id") or metadata.get("note_id")
            if isinstance(value, (str, int, float)):
                context[key] = str(value) if key in ("source_id", "chunk_id") else value
        top_contexts.append(context)

    scores = [_score_for_doc(doc) for doc in (docs or [])]
    topicality = 0.0
    if scores:
        score_min, score_max = min(scores), max(scores)
        topicality = sum(
            (score - score_min) / (score_max - score_min) if score_max > score_min else 1.0 for score in scores
        ) / len(scores)

    why = {
        "topicality": round(float(topicality), 4),
        "diversity": None,
        "freshness": None,
    }
    rationale = {
        "plan": [
            "Gather top-k contexts",
            f"Rerank using strategy={payload.get('reranking_strategy', 'flashrank')}",
            "Ground claims from sources",
            "Synthesize final answer",
        ]
    }
    events: list[RAGStreamEvent] = [
        {
            "type": "contexts",
            "contexts": top_contexts,
            "why": why,
            **({"security_filter": security_filter} if security_filter is not None else {}),
            **({"source_status": source_status} if source_status is not None else {}),
        },
        {"type": "reasoning", **rationale},
    ]
    if not docs and security_filter and security_filter["excluded_count"] > 0:
        return events[:1]
    return events


def _generation_config(
    *,
    payload: dict[str, Any],
    request_defaults: dict[str, Any],
) -> dict[str, Any]:
    try:
        from tldw_Server_API.app.core.config import load_and_log_configs

        cfg = load_and_log_configs() or {}
    except Exception as config_error:  # noqa: BLE001 - config load is best-effort in streaming path
        logger.opt(exception=config_error).warning(
            "RAG streaming config load failed; using request/env defaults"
        )
        cfg = {}

    from .generation_defaults import resolve_generation_defaults

    provider, model = resolve_generation_defaults(
        cfg,
        _value(payload, request_defaults, "generation_provider"),
        _value(payload, request_defaults, "generation_model"),
    )

    max_tokens = _to_int(_value(payload, request_defaults, "max_generation_tokens", 500), 500)
    config = {
        "streaming": True,
        "provider": provider,
        "model": model,
        "max_tokens": max_tokens,
        "enable_citations": bool(_value(payload, request_defaults, "enable_citations", False)),
    }
    prompt_template = _value(payload, request_defaults, "generation_prompt")
    if isinstance(prompt_template, str) and prompt_template:
        config["prompt_template"] = prompt_template
    return config


async def _stream_generation_events(
    *,
    resolved_request: ResolvedRAGRequest,
    docs: list[Any],
    payload: dict[str, Any],
    request_defaults: dict[str, Any],
    generation_streamer: GenerationCallable,
    credential_runtime: Any = None,
    claims_tasks: set[asyncio.Task] | None = None,
    allow_claims: bool = True,
) -> AsyncIterator[RAGStreamEvent]:
    context = types.SimpleNamespace()
    context.documents = docs
    context.user_id = resolved_request.user_id
    context.trace_id = payload.get("trace_id")
    context.claims_tasks = claims_tasks
    context.query = resolved_request.query
    context.config = {
        "generation": _generation_config(payload=payload, request_defaults=request_defaults)
    }
    context.metadata = {}
    context.credential_runtime = credential_runtime

    await generation_streamer(
        context,
        enable_claims=allow_claims and bool(_value(payload, request_defaults, "enable_claims", False)),
        claim_extractor=_value(payload, request_defaults, "claim_extractor", "auto"),
        claim_verifier=_value(payload, request_defaults, "claim_verifier", "hybrid"),
        claims_conf_threshold=_value(payload, request_defaults, "claims_conf_threshold", 0.7),
        nli_model=_value(payload, request_defaults, "nli_model"),
        claims_budget_usd=_value(payload, request_defaults, "claims_budget_usd"),
        claims_budget_tokens=_value(payload, request_defaults, "claims_budget_tokens"),
        claims_budget_strict=_value(payload, request_defaults, "claims_budget_strict"),
        claims_top_k=_value(payload, request_defaults, "claims_top_k"),
        claims_max=_value(payload, request_defaults, "claims_max"),
        claims_concurrency=_value(payload, request_defaults, "claims_concurrency"),
    )

    last_overlay = None
    generation_stream = context.stream_generator
    try:
        async for chunk in generation_stream:
            yield {"type": "delta", "text": chunk}
            overlay = context.metadata.get("claims_overlay")
            if overlay and overlay != last_overlay:
                yield {"type": "claims_overlay", **overlay}
                last_overlay = overlay
    finally:
        await close_provider_stream(generation_stream)

    final_overlay = context.metadata.get("claims_overlay")
    if final_overlay:
        if final_overlay != last_overlay:
            yield {"type": "claims_overlay", **final_overlay}
        yield {"type": "final_claims", **final_overlay}


async def _collect_citation_candidate(events: AsyncIterator[RAGStreamEvent]) -> str:
    """Withhold deltas and provisional claims until the whole answer can be checked."""
    parts: list[str] = []
    remaining = _MAX_GUARDRAIL_TEXT
    async for event in events:
        if event["type"] == "delta" and event.get("text"):
            text = event["text"]
            remaining -= len(text)
            if remaining < 0:
                return ""
            parts.append(text)
    return "".join(parts)


_LOW_CONFIDENCE_ASK_NOTE = (
    "\n\n[Note] Some statements lack supporting citations. Please clarify or provide sources."
)


def _resolve_low_confidence_behavior(
    resolved_request: ResolvedRAGRequest,
    payload: dict[str, Any],
    request_defaults: dict[str, Any],
) -> tuple[str, bool]:
    """Resolve effective low_confidence_behavior and whether it was explicitly chosen."""
    raw = _value(payload, request_defaults, "low_confidence_behavior")
    behavior = raw.strip().lower() if isinstance(raw, str) else "continue"
    if behavior not in ("continue", "ask", "decline"):
        behavior = "continue"
    explicit = "low_confidence_behavior" in resolved_request.explicit_fields or behavior != "continue"
    if behavior == "continue":
        with contextlib.suppress(ImportError, TypeError, ValueError):
            from tldw_Server_API.app.core.config import rag_low_confidence_behavior

            cfg_lcb = rag_low_confidence_behavior(default="continue")
            if cfg_lcb != "continue":
                behavior = cfg_lcb
                explicit = True
    return behavior, explicit


def _requires_strict_hard_decline(
    resolved_request: ResolvedRAGRequest,
    payload: dict[str, Any],
    request_defaults: dict[str, Any],
    *,
    hard: bool,
    low_confidence_behavior: str,
    explicit_lcb: bool,
) -> bool:
    """Decide whether hard citations must buffer and decline vs stream with advisory citations."""
    if not hard:
        return False
    env_strict = False
    cfg_hard = False
    with contextlib.suppress(ImportError, TypeError, ValueError):
        from tldw_Server_API.app.core.config import rag_require_hard_citations
        from tldw_Server_API.app.core.RAG.rag_service.pipeline.query_prep import (
            strict_guardrails_enabled,
        )

        env_strict = strict_guardrails_enabled()
        cfg_hard = bool(rag_require_hard_citations(default=False))
    # Operator strict guardrail floor and explicit decline always fail closed.
    if env_strict or low_confidence_behavior == "decline":
        return True
    if low_confidence_behavior == "ask" or explicit_lcb:
        return False
    req_hard = bool(_value(payload, request_defaults, "require_hard_citations", False))
    hard_from_profile_only = False
    if (
        req_hard
        and bool(resolved_request.rag_profile)
        and ("require_hard_citations" not in resolved_request.explicit_fields)
    ):
        with contextlib.suppress(ImportError, ValueError):
            from tldw_Server_API.app.core.RAG.rag_service.profiles import get_profile_kwargs

            hard_from_profile_only = bool(
                get_profile_kwargs(cast(Any, str(resolved_request.rag_profile))).get(
                    "require_hard_citations"
                )
            )
    explicit_req_hard = req_hard and not hard_from_profile_only
    return explicit_req_hard or cfg_hard


def _merge_stream_claims(
    claims_by_key: dict[str, list[dict[str, Any]]],
    event: Mapping[str, Any],
) -> None:
    """Accumulate verified stream claims without erasing earlier sentences or intra-overlay conflicts."""
    if event.get("verification_available") is False:
        return
    raw_claims = event.get("claims")
    if not isinstance(raw_claims, list) or not raw_claims:
        return
    from tldw_Server_API.app.core.RAG.rag_service.guardrails import _claim_key

    overlay_groups: dict[str, list[dict[str, Any]]] = {}
    for claim in raw_claims:
        if not isinstance(claim, dict) or not isinstance(claim.get("text"), str):
            continue
        key = _claim_key(claim["text"])
        if not key:
            continue
        overlay_groups.setdefault(key, []).append(claim)
    for key, group in overlay_groups.items():
        claims_by_key[key] = group


async def _verify_buffered_claims(
    *,
    candidate: str,
    resolved_request: ResolvedRAGRequest,
    docs: list[Any],
    payload: dict[str, Any],
    request_defaults: dict[str, Any],
    credential_runtime: Any = None,
) -> list[dict[str, Any]] | None:
    """Run post-buffer claim verification for hard_decline + enable_claims requests."""
    try:
        from tldw_Server_API.app.core.RAG.rag_service.claims import ClaimsEngine
        from tldw_Server_API.app.core.RAG.rag_service.stream_claims import StreamClaims
    except ImportError:
        return None
    claim_ctx = types.SimpleNamespace(
        documents=docs,
        user_id=resolved_request.user_id,
        trace_id=payload.get("trace_id"),
        query=resolved_request.query,
        credential_runtime=credential_runtime,
        metadata={},
    )
    options = {
        "claim_extractor": _value(payload, request_defaults, "claim_extractor", "auto"),
        "claim_verifier": _value(payload, request_defaults, "claim_verifier", "hybrid"),
        "claims_conf_threshold": _value(payload, request_defaults, "claims_conf_threshold", 0.7),
        "nli_model": _value(payload, request_defaults, "nli_model"),
        "claims_budget_usd": _value(payload, request_defaults, "claims_budget_usd"),
        "claims_budget_tokens": _value(payload, request_defaults, "claims_budget_tokens"),
        "claims_budget_strict": _value(payload, request_defaults, "claims_budget_strict"),
        "claims_top_k": _value(payload, request_defaults, "claims_top_k"),
        "claims_max": _value(payload, request_defaults, "claims_max"),
        "claims_concurrency": _value(payload, request_defaults, "claims_concurrency"),
    }
    verifier: Any = None
    try:
        verifier = StreamClaims(claim_ctx, ClaimsEngine, options)
        verifier.pending = candidate
        await verifier.run_pending(claims_max_cap=None)
        overlay = claim_ctx.metadata.get("claims_overlay")
        if isinstance(overlay, dict) and overlay.get("verification_available") is not False:
            claims = overlay.get("claims")
            if isinstance(claims, list) and claims:
                return claims
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - fail closed if post-buffer claim verification is unavailable
        logger.warning("Post-buffer claims verification failed ({})", type(exc).__name__)
    finally:
        if verifier is not None:
            verifier.stopped = True
            verifier.pending = None
            resolution = getattr(verifier, "_resolution", None)
            if resolution is not None and not resolution.done():
                resolution.cancel()
    return None


def _insufficient_evidence() -> RAGTerminalEvent:
    """Decline without authorizing a second, ungrounded request."""
    return _rag_terminal_event(
        event_type="error",
        code="insufficient_evidence",
        message="Insufficient evidence to support the answer.",
        upstream_dispatched=True,
        output_emitted=False,
    )


async def stream_rag_events(
    *,
    resolved_request: ResolvedRAGRequest,
    retrieval_plan: RetrievalPlan,
    standard_pipeline: PipelineCallable = unified_rag_pipeline,
    agentic_pipeline: PipelineCallable = agentic_rag_pipeline,
    extra_context: dict[str, Any] | None = None,
) -> AsyncGenerator[RAGStreamEvent | RAGTerminalEvent, None]:
    context = dict(extra_context or {})
    claims_tasks = context.setdefault("claims_tasks", set())
    payload = dict(resolved_request.payload or {})
    request_defaults = dict(context.get("request_defaults") or {})
    pipeline_kwargs = _pipeline_context(context)

    generation_streamer: GenerationCallable = context.get(
        "generate_streaming_response",
        generate_streaming_response,
    )
    context_builder = context.get(
        "build_agentic_execution_context",
        build_agentic_execution_context,
    )
    output_emitted = False

    try:
        docs: list[Any] = []
        security_filter = None
        source_status = None
        agentic = str(resolved_request.strategy).strip().lower() == "agentic"
        if agentic:
            evidence, agentic_events = await _run_agentic_prefetch(
                resolved_request=resolved_request,
                retrieval_plan=retrieval_plan,
                agentic_pipeline=agentic_pipeline,
                pipeline_kwargs=pipeline_kwargs,
                payload=payload,
                request_defaults=request_defaults,
                context_builder=context_builder,
            )
            docs = evidence.documents
            source_status = evidence.source_status
            for event in agentic_events:
                yield event
        else:
            try:
                async with aclosing(_prefetch_documents(
                    resolved_request=resolved_request,
                    retrieval_plan=retrieval_plan,
                    standard_pipeline=standard_pipeline,
                    pipeline_kwargs=pipeline_kwargs,
                    payload=payload,
                )) as prefetch:
                    async for item in prefetch:
                        if isinstance(item, _PrefetchedEvidence):
                            if item.clarification_answer:
                                yield {"type": "clarification", "required": True, "stage": "pre_retrieval"}
                                yield {"type": "delta", "text": item.clarification_answer}
                                yield rag_complete_event(output_emitted=True)
                                return
                            docs = item.documents
                            security_filter = item.security_filter
                            source_status = item.source_status
                        else:
                            yield item
            except asyncio.CancelledError:
                raise
            except Exception as prefetch_error:  # noqa: BLE001 - preserve retrieval failure as a terminal event
                if classify_rag_provider_error(prefetch_error) is not None:
                    raise
                # Exception messages can contain private source text or credentials.
                logger.bind(
                    operation="rag_standard_retrieval",
                    exception_type=type(prefetch_error).__name__,
                ).error(
                    "RAG streaming standard retrieval failed (error={})",
                    type(prefetch_error).__name__,
                )
                # Retrieval may itself dispatch providers for embeddings or
                # query rewriting; never certify a safe non-stream replay.
                yield rag_internal_error_event(
                    upstream_dispatched=True,
                    output_emitted=output_emitted,
                )
                return

        extractive, hard = answer_requirements(
            bool(_value(payload, request_defaults, "strict_extractive", False)),
            bool(_value(payload, request_defaults, "require_hard_citations", False)),
        )
        low_confidence_behavior, explicit_lcb = _resolve_low_confidence_behavior(
            resolved_request, payload, request_defaults
        )
        hard_decline = _requires_strict_hard_decline(
            resolved_request,
            payload,
            request_defaults,
            hard=hard,
            low_confidence_behavior=low_confidence_behavior,
            explicit_lcb=explicit_lcb,
        )
        # Ground answers only in contexts exposed to the client.
        if extractive or hard or bool(_value(payload, request_defaults, "enable_citations", False)):
            visible_limit = min(10, _to_int(_value(payload, request_defaults, "top_k", 10), 10))
            docs = docs[:visible_limit]
        for event in _context_events(
            docs=docs,
            payload=payload,
            request_defaults=request_defaults,
            security_filter=security_filter,
            source_status=source_status,
        ):
            yield event

        if (extractive or hard_decline) and not any((doc.content or "").strip() for doc in docs):
            yield _insufficient_evidence()
            return

        if not docs and (agentic or (security_filter and security_filter["excluded_count"] > 0)):
            yield rag_complete_event(output_emitted=False)
            return

        if extractive or hard_decline:
            if extractive:
                spans = extract_answer_spans(resolved_request.query, docs)
                candidate = " ".join(text for _, text in spans)
            else:
                spans = []
                generation_events = _stream_generation_events(
                    resolved_request=resolved_request,
                    docs=docs,
                    payload=payload,
                    request_defaults=request_defaults,
                    generation_streamer=generation_streamer,
                    claims_tasks=claims_tasks,
                    credential_runtime=context.get("credential_runtime"),
                    allow_claims=False,
                )
                try:
                    candidate = await _collect_citation_candidate(generation_events)
                finally:
                    await close_provider_stream(generation_events)
            if not candidate.strip():
                yield _insufficient_evidence()
                return
            citations: dict[str, Any] | None = None
            if hard:
                if extractive:
                    citations = build_extractive_hard_citations(spans, docs)
                else:
                    citations = build_hard_citations(candidate, docs)
                    if (
                        hard_decline
                        and bool(_value(payload, request_defaults, "enable_claims", False))
                        and not citations.get("truncated")
                        and citations.get("coverage") != 1.0
                    ):
                        verified_claims = await _verify_buffered_claims(
                            candidate=candidate,
                            resolved_request=resolved_request,
                            docs=docs,
                            payload=payload,
                            request_defaults=request_defaults,
                            credential_runtime=context.get("credential_runtime"),
                        )
                        if verified_claims:
                            citations = build_hard_citations(
                                candidate, docs, claims_payload=verified_claims
                            )
                if hard_decline and (citations.get("coverage") != 1.0 or citations.get("truncated")):
                    yield _insufficient_evidence()
                    return
                citation_event: RAGStreamEvent = {"type": "hard_citations", **citations}
                yield citation_event
            output_emitted = True
            yield {"type": "delta", "text": candidate}
            if (
                citations is not None
                and not hard_decline
                and low_confidence_behavior == "ask"
                and (citations.get("coverage") != 1.0 or citations.get("truncated"))
            ):
                yield {"type": "delta", "text": _LOW_CONFIDENCE_ASK_NOTE}
        else:
            generation_events = _stream_generation_events(
                resolved_request=resolved_request,
                docs=docs,
                payload=payload,
                request_defaults=request_defaults,
                generation_streamer=generation_streamer,
                claims_tasks=claims_tasks,
                credential_runtime=context.get("credential_runtime"),
            )
            collected_parts: list[str] = []
            collected_len = 0
            collected_limit = _MAX_GUARDRAIL_TEXT + 1
            claims_by_key: dict[str, list[dict[str, Any]]] = {}
            try:
                async for event in generation_events:
                    event_type = event.get("type")
                    if event_type == "delta" and bool(event.get("text")):
                        output_emitted = True
                        if hard and collected_len < collected_limit:
                            text_piece = str(event["text"])
                            take = text_piece[: collected_limit - collected_len]
                            collected_parts.append(take)
                            collected_len += len(take)
                    elif hard and event_type in ("final_claims", "claims_overlay"):
                        _merge_stream_claims(claims_by_key, event)
                    yield event
            finally:
                await close_provider_stream(generation_events)
            if hard and collected_parts:
                collected_text = "".join(collected_parts)
                if collected_text.strip():
                    claims_payload = (
                        [claim for group in claims_by_key.values() for claim in group]
                        if claims_by_key
                        else None
                    )
                    citations = build_hard_citations(
                        collected_text, docs, claims_payload=claims_payload
                    )
                    citation_event = {"type": "hard_citations", **citations}
                    yield citation_event
                    if low_confidence_behavior == "ask" and (
                        citations.get("coverage") != 1.0 or citations.get("truncated")
                    ):
                        output_emitted = True
                        yield {"type": "delta", "text": _LOW_CONFIDENCE_ASK_NOTE}
        yield rag_complete_event(output_emitted=output_emitted)
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - streaming should surface error payload instead of crashing
        # This layer cannot certify that dispatch did not occur. Unknown
        # provider dispatch is conservatively represented as true.
        provider_event = rag_provider_error_event(
            exc,
            upstream_dispatched=True,
            output_emitted=output_emitted,
        )
        if provider_event is not None:
            logger.warning("RAG streaming provider failure: {}", provider_event["code"])
            yield provider_event
        else:
            logger.error("RAG streaming failed")
            yield rag_internal_error_event(
                upstream_dispatched=True,
                output_emitted=output_emitted,
            )
    finally:
        if claims_tasks:
            from .stream_claims import drain_stream_claims

            await drain_stream_claims(claims_tasks)
