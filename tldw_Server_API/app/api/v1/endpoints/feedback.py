"""Explicit feedback endpoints shared by chat and RAG."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, status
from loguru import logger
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import check_rate_limit, get_request_user, User

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.utils.http_errors import map_db_error_to_http
from tldw_Server_API.app.api.v1.schemas.feedback_schemas import (
    ErrorDetail,
    ExplicitFeedbackRequest,
    ExplicitFeedbackResponse,
    FeedbackDeleteResponse,
    FeedbackListResponse,
    FeedbackRecord,
    FeedbackUpdateRequest,
)
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as BackendDatabaseError
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.RAG.rag_service.analytics_system import FeedbackOwnershipError, UserFeedbackStore
import tldw_Server_API.app.core.RAG.rag_service.analytics_system as _analytics_system
from tldw_Server_API.app.core.DB_Management.db_errors import NotFoundError

router = APIRouter()

# Feedback idempotency is persisted in the user ChaCha DB so dedupe is shared
# across workers/processes.
_IDEMPOTENCY_WINDOW_SECONDS = 300
_STORAGE_ERRORS = (CharactersRAGDBError, BackendDatabaseError, sqlite3.Error)


@dataclass
class _IdempotencyRecord:
    feedback_id: str | None
    issues: list[str]
    user_notes: str | None
    pending: bool = False
    created_at: str | datetime | None = None


def _normalize_text_list(values: list[str] | None) -> list[str]:
    if not values:
        return []
    normalized: list[str] = []
    seen = set()
    for item in values:
        text = str(item).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        normalized.append(text)
    return normalized


async def _reserve_idempotency_record(
    store: UserFeedbackStore,
    key: str,
    issues: list[str],
    user_notes: str | None,
    *,
    owner_id: str | None = None,
) -> tuple[bool, _IdempotencyRecord]:
    reserved, record = await store.claim_idempotency(
        key,
        issues,
        user_notes,
        ttl_seconds=_IDEMPOTENCY_WINDOW_SECONDS,
        owner_id=owner_id,
    )
    return reserved, _IdempotencyRecord(
        feedback_id=record.get("feedback_id"),
        issues=_normalize_text_list(record.get("issues")),
        user_notes=record.get("user_notes"),
        pending=bool(record.get("pending")),
        created_at=record.get("created_at"),
    )


async def _finalize_idempotency_record(
    store: UserFeedbackStore,
    key: str,
    feedback_id: str | None,
    fallback_issues: list[str],
    fallback_user_notes: str | None,
    created_at: str | datetime | None = None,
) -> tuple[list[str], str | None, bool]:
    return await store.finalize_idempotency(
        key,
        feedback_id,
        fallback_issues,
        fallback_user_notes,
        created_at=created_at,
    )


async def _clear_idempotency_record(
    store: UserFeedbackStore,
    key: str,
    created_at: str | datetime | None = None,
) -> None:
    try:
        await store.clear_idempotency(key, created_at=created_at)
    except _STORAGE_ERRORS:
        logger.warning("Failed to clear feedback idempotency reservation")


async def _update_idempotency_record(
    store: UserFeedbackStore,
    key: str,
    issues: list[str],
    user_notes: str | None,
) -> None:
    await store.update_idempotency(key, issues, user_notes)


def _build_dedupe_key(
    *,
    user_key: str,
    request: ExplicitFeedbackRequest,
    conversation_id: str | None,
    query: str,
    document_ids: list[str],
    chunk_ids: list[str],
) -> str:
    if request.idempotency_key:
        return f"idem:{user_key}:{request.idempotency_key}"
    if request.message_id:
        return (
            f"chat:{user_key}:{conversation_id or ''}:{request.message_id}:"
            f"{request.feedback_type}:{request.helpful}:{request.relevance_score}"
        )
    normalized_query = str(query or "")
    if normalized_query.strip() == "":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="query is required when message_id is not provided",
        )
    identity = {
        "user": user_key,
        "conversation": conversation_id or "",
        "query": normalized_query,
        "feedback_type": request.feedback_type,
        "helpful": request.helpful,
        "relevance_score": request.relevance_score,
        "documents": sorted(document_ids),
        "chunks": sorted(chunk_ids),
        "corpus": request.corpus or "",
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"rag:v2:{hashlib.sha256(encoded).hexdigest()}"


def _ensure_conversation_owner(conversation: dict, current_user: User) -> None:
    conv_client_id = conversation.get("client_id")
    user_id = current_user.id
    if conv_client_id is None or user_id is None:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Forbidden for this conversation")
    if str(conv_client_id) != str(user_id):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Forbidden for this conversation")


@router.post(
    "/explicit",
    response_model=ExplicitFeedbackResponse,
    summary="Submit explicit feedback (chat + RAG)",
    dependencies=[Depends(check_rate_limit)],
    responses={
        400: {"model": ErrorDetail, "description": "Bad request (empty query, mismatched message)"},
        403: {"model": ErrorDetail, "description": "Forbidden – not the conversation/message owner"},
        404: {"model": ErrorDetail, "description": "Conversation or message not found"},
        422: {"model": ErrorDetail, "description": "Validation error (missing required fields)"},
    },
)
async def submit_explicit_feedback(
    payload: ExplicitFeedbackRequest,
    current_user: User = Depends(get_request_user),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> ExplicitFeedbackResponse:
    resolved_conversation_id = payload.conversation_id
    message = None

    if payload.message_id:
        message = db.get_message_by_id(payload.message_id)
        if not message or message.get("deleted"):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Message not found")
        message_owner = message.get("user_id") or message.get("owner_id") or message.get("client_id")
        if message_owner is not None and str(message_owner) != str(current_user.id):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Not allowed to submit feedback for this message",
            )
        if not resolved_conversation_id:
            resolved_conversation_id = message.get("conversation_id")
        if resolved_conversation_id != message.get("conversation_id"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Message is not in conversation",
            )

    if resolved_conversation_id:
        conversation = db.get_conversation_by_id(resolved_conversation_id)
        if not conversation or conversation.get("deleted"):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")
        _ensure_conversation_owner(conversation, current_user)

    resolved_query = payload.query
    if (resolved_query is None or str(resolved_query).strip() == "") and message is not None:
        resolved_query = message.get("content") or ""
    if resolved_query is None:
        resolved_query = ""
    resolved_query = str(resolved_query)

    issues = _normalize_text_list(payload.issues)
    document_ids = _normalize_text_list(payload.document_ids)
    chunk_ids = _normalize_text_list(payload.chunk_ids)
    user_key = str(current_user.id)

    dedupe_key = _build_dedupe_key(
        user_key=user_key,
        request=payload,
        conversation_id=resolved_conversation_id,
        query=resolved_query,
        document_ids=document_ids,
        chunk_ids=chunk_ids,
    )

    store = _analytics_system.UserFeedbackStore(db)
    try:
        reserved, existing = await _reserve_idempotency_record(
            store, dedupe_key, issues, payload.user_notes, owner_id=user_key
        )
    except FeedbackOwnershipError as exc:
        raise HTTPException(status_code=403, detail="Forbidden for this conversation") from exc
    except NotFoundError as exc:
        raise map_db_error_to_http(exc, default_detail="Feedback record not found") from exc
    except _STORAGE_ERRORS as exc:
        logger.exception("Failed to merge feedback update")
        raise map_db_error_to_http(exc, default_detail="merge_feedback_update_failed", log_error=False) from exc
    if not reserved:
        return ExplicitFeedbackResponse(ok=True, feedback_id=existing.feedback_id)

    try:
        collector = _analytics_system.UnifiedFeedbackSystem(chacha_db=db, user_feedback_store=store)
        result = await collector.submit_feedback(
            conversation_id=resolved_conversation_id or "",
            query=resolved_query,
            document_ids=document_ids,
            chunk_ids=chunk_ids,
            feedback_type=payload.feedback_type,
            relevance_score=payload.relevance_score,
            helpful=payload.helpful,
            issues=issues or None,
            user_notes=payload.user_notes,
            session_id=payload.session_id,
            _user_id=current_user.username if current_user else None,
            message_id=payload.message_id,
            reservation=(dedupe_key, existing.created_at, user_key),
        )
    except (FeedbackOwnershipError, NotFoundError) as exc:
        await _clear_idempotency_record(store, dedupe_key, existing.created_at)
        if isinstance(exc, FeedbackOwnershipError):
            raise HTTPException(status_code=403, detail="Forbidden for this conversation") from exc
        raise map_db_error_to_http(exc, default_detail="Conversation not found") from exc
    except _STORAGE_ERRORS as exc:
        await _clear_idempotency_record(store, dedupe_key, existing.created_at)
        raise map_db_error_to_http(exc, default_detail="Failed to record feedback") from exc
    except (HTTPException, ValueError, RuntimeError):
        await _clear_idempotency_record(store, dedupe_key, existing.created_at)
        raise
    except Exception as exc:
        await _clear_idempotency_record(store, dedupe_key, existing.created_at)
        logger.exception("Unexpected error in submit_feedback")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error",
        ) from exc

    if result.get("errors"):
        logger.warning("Explicit feedback completed with errors")

    feedback_id = result.get("feedback_id")
    if resolved_conversation_id and not feedback_id:
        await _clear_idempotency_record(store, dedupe_key, existing.created_at)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Could not record feedback")

    if not resolved_conversation_id:
        try:
            await _finalize_idempotency_record(
                store, dedupe_key, feedback_id, issues, payload.user_notes, existing.created_at
            )
        except _STORAGE_ERRORS as exc:
            logger.exception("Failed to finalize idempotency merge")
            raise map_db_error_to_http(exc, default_detail="merge_feedback_update_failed", log_error=False) from exc

    return ExplicitFeedbackResponse(ok=True, feedback_id=feedback_id)


# ---------------------------------------------------------------------------
# GET  /feedback  – list feedback for a conversation
# ---------------------------------------------------------------------------

@router.get(
    "",
    response_model=FeedbackListResponse,
    summary="List feedback for a conversation",
    dependencies=[Depends(check_rate_limit)],
    responses={
        403: {"model": ErrorDetail, "description": "Forbidden – not the conversation owner"},
        404: {"model": ErrorDetail, "description": "Conversation not found"},
    },
)
async def list_feedback(
    conversation_id: str,
    current_user: User = Depends(get_request_user),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> FeedbackListResponse:
    try:
        conversation = db.get_conversation_by_id(conversation_id)
        if not conversation or conversation.get("deleted"):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")
        _ensure_conversation_owner(conversation, current_user)

        store = _analytics_system.UnifiedFeedbackSystem(chacha_db=db)
        if not store.user_feedback:
            return FeedbackListResponse(ok=True, feedback=[])

        rows = await store.user_feedback.get_conversation_feedback(conversation_id)
        records = [FeedbackRecord(**row) for row in rows]
        return FeedbackListResponse(ok=True, feedback=records)
    except HTTPException:
        raise
    except _STORAGE_ERRORS as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to list feedback") from exc


# ---------------------------------------------------------------------------
# GET  /feedback/{feedback_id}  – get a single feedback entry
# ---------------------------------------------------------------------------

@router.get(
    "/{feedback_id}",
    response_model=FeedbackRecord,
    summary="Get a feedback entry",
    dependencies=[Depends(check_rate_limit)],
    responses={
        403: {"model": ErrorDetail, "description": "Forbidden – not the conversation owner"},
        404: {"model": ErrorDetail, "description": "Feedback record not found"},
    },
)
async def get_feedback(
    feedback_id: str,
    current_user: User = Depends(get_request_user),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> FeedbackRecord:
    try:
        store = _analytics_system.UnifiedFeedbackSystem(chacha_db=db)
        return FeedbackRecord(**await _visible_feedback(store.user_feedback, feedback_id, db, current_user))
    except _STORAGE_ERRORS as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to get feedback") from exc


def _require_feedback_store(store: UserFeedbackStore | None) -> UserFeedbackStore:
    if store is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Feedback record not found")
    return store


async def _visible_feedback(store: UserFeedbackStore | None, feedback_id: str, db: CharactersRAGDB, user: User) -> dict:
    record = await store.get_feedback_by_id(feedback_id) if store else None
    conversation = (
        db.get_conversation_by_id(record["conversation_id"]) if record and record.get("conversation_id") else None
    )
    if record is None or not conversation or conversation.get("deleted"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Feedback record not found")
    _ensure_conversation_owner(conversation, user)
    return record


# ---------------------------------------------------------------------------
# DELETE  /feedback/{feedback_id}  – retract a feedback entry
# ---------------------------------------------------------------------------

@router.delete(
    "/{feedback_id}",
    response_model=FeedbackDeleteResponse,
    summary="Delete a feedback entry",
    dependencies=[Depends(check_rate_limit)],
    responses={
        403: {"model": ErrorDetail, "description": "Forbidden – not the conversation owner"},
        404: {"model": ErrorDetail, "description": "Feedback record not found"},
    },
)
async def delete_feedback(
    feedback_id: str,
    current_user: User = Depends(get_request_user),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> FeedbackDeleteResponse:
    try:
        store = _analytics_system.UnifiedFeedbackSystem(chacha_db=db)
        feedback = _require_feedback_store(store.user_feedback)
        await _visible_feedback(feedback, feedback_id, db, current_user)
        deleted = await feedback.delete_feedback(feedback_id, owner_id=str(current_user.id))
        if not deleted:
            raise HTTPException(status_code=404, detail="Feedback record not found")
        return FeedbackDeleteResponse(ok=True, deleted=deleted)
    except HTTPException:
        raise
    except FeedbackOwnershipError as exc:
        raise HTTPException(status_code=403, detail="Forbidden for this conversation") from exc
    except _STORAGE_ERRORS as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to delete feedback") from exc


# ---------------------------------------------------------------------------
# PATCH  /feedback/{feedback_id}  – update issues / user_notes
# ---------------------------------------------------------------------------

@router.patch(
    "/{feedback_id}",
    response_model=ExplicitFeedbackResponse,
    summary="Update a feedback entry (issues / user_notes)",
    dependencies=[Depends(check_rate_limit)],
    responses={
        403: {"model": ErrorDetail, "description": "Forbidden – not the conversation owner"},
        404: {"model": ErrorDetail, "description": "Feedback record not found"},
    },
)
async def update_feedback(
    feedback_id: str,
    payload: FeedbackUpdateRequest,
    current_user: User = Depends(get_request_user),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> ExplicitFeedbackResponse:
    try:
        store = _analytics_system.UnifiedFeedbackSystem(chacha_db=db)
        feedback = _require_feedback_store(store.user_feedback)
        await _visible_feedback(feedback, feedback_id, db, current_user)
        updated = await feedback.merge_feedback_update(
            feedback_id,
            issues=payload.issues,
            user_notes=payload.user_notes,
            owner_id=str(current_user.id),
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="Feedback record not found")
        return ExplicitFeedbackResponse(ok=True, feedback_id=feedback_id)
    except HTTPException:
        raise
    except FeedbackOwnershipError as exc:
        raise HTTPException(status_code=403, detail="Forbidden for this conversation") from exc
    except _STORAGE_ERRORS as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to update feedback") from exc
