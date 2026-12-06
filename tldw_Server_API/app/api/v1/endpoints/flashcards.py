# flashcards.py
# REST endpoints for Flashcards/Decks backed by ChaChaNotes DB (schema v5)

import contextlib
import json
import os
import re
from datetime import datetime, timezone
from itertools import chain
from tempfile import SpooledTemporaryFile
from typing import Any, BinaryIO, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import Response, StreamingResponse
from loguru import logger
from pydantic import BaseModel
from starlette.types import Receive, Scope, Send

import tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps as _ChaCha_Notes_DB_Deps
import tldw_Server_API.app.core.Claims_Extraction.artifact_verification as _artifact_verification
import tldw_Server_API.app.core.config as _config
import tldw_Server_API.app.core.Flashcards.study_assistant as _study_assistant
import tldw_Server_API.app.core.Workflows.adapters.content as _content
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    User,
    check_rate_limit,
    get_auth_principal,
    get_request_user,
    require_expected_user_if_present,
)
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.jobs_deps import get_job_manager
from tldw_Server_API.app.api.v1.API_Deps.study_assistant_deps import (
    get_study_assistant_guidance,
    study_assistant_own_key,
)
from tldw_Server_API.app.api.v1.API_Deps.usage_quota_deps import (
    enforce_llm_quota_on_own_key,
)
from tldw_Server_API.app.api.v1.schemas.flashcards import (
    Deck,
    DeckCreate,
    DeckDeleteResponse,
    DeckShare,
    DeckShareDeleteResponse,
    DeckShareUpsert,
    DeckUpdate,
    Flashcard,
    FlashcardAnalyticsSummaryResponse,
    FlashcardAssetMetadata,
    FlashcardBulkCreateResponse,
    FlashcardBulkUpdateError,
    FlashcardBulkUpdateItem,
    FlashcardBulkUpdateResponse,
    FlashcardBulkUpdateResult,
    FlashcardCreate,
    FlashcardGenerateRequest,
    FlashcardGenerateResponse,
    FlashcardListResponse,
    FlashcardNextReviewResponse,
    FlashcardResetSchedulingRequest,
    FlashcardRestoreRequest,
    FlashcardReviewRequest,
    FlashcardReviewResponse,
    FlashcardReviewSessionSummary,
    FlashcardsImportRequest,
    FlashcardStateActionRequest,
    FlashcardTagSuggestionsResponse,
    FlashcardTagsUpdate,
    FlashcardTemplate,
    FlashcardTemplateCreate,
    FlashcardTemplateListResponse,
    FlashcardTemplateUpdate,
    FlashcardUndoReviewResponse,
    FlashcardUpdate,
    SourceReviewDueListResponse,
    SourceReviewOccurrenceActionResponse,
    SourceReviewPlanCreateRequest,
    SourceReviewPlanDeleteResponse,
    SourceReviewPlanListResponse,
    SourceReviewPlanResponse,
    StructuredQaImportPreviewRequest,
    StructuredQaImportPreviewResponse,
    StudyAssistantContextResponse,
    StudyAssistantRespondRequest,
    StudyAssistantRespondResponse,
    StudyPackDeckCardsResponse,
)
from tldw_Server_API.app.api.v1.schemas.study_packs import (
    StudyPackCreateJobRequest,
    StudyPackDeleteResponse,
    StudyPackJobAcceptedResponse,
    StudyPackJobListResponse,
    StudyPackJobStatusResponse,
    StudyPackListResponse,
    StudyPackMediaSection,
    StudyPackMediaSectionPreview,
    StudyPackSummaryResponse,
)
from tldw_Server_API.app.api.v1.utils.http_errors import map_db_error_to_http
from tldw_Server_API.app.api.v1.utils.pagination import build_offset_pagination_meta
from tldw_Server_API.app.core.AuthNZ.permissions import FLASHCARDS_ADMIN
from tldw_Server_API.app.core.AuthNZ.platform_admin import PLATFORM_ADMIN_PERMISSIONS
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Chat.Chat_Deps import (
    ChatAPIError,
    ChatAuthenticationError,
    ChatBadRequestError,
    ChatConfigurationError,
    ChatRateLimitError,
)
from tldw_Server_API.app.core.config_llm_providers import get_default_provider
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
    ConflictError,
    InputError,
)
from tldw_Server_API.app.core.DB_Management.db_errors import NotFoundError
from tldw_Server_API.app.core.DB_Management.media_db.runtime.session import MediaDbSession
from tldw_Server_API.app.core.DB_Management.scope_context import ScopeContext, get_scope, scoped_context
from tldw_Server_API.app.core.Flashcards.apkg_exporter import write_apkg_from_rows
from tldw_Server_API.app.core.Flashcards.apkg_importer import (
    APKGImportError,
    import_rows_from_apkg_bytes,
)
from tldw_Server_API.app.core.Flashcards.asset_refs import (
    build_flashcard_asset_markdown,
    build_flashcard_asset_reference,
    extract_flashcard_asset_uuids,
)
from tldw_Server_API.app.core.Flashcards.export_formats import csv_chunks, json_chunks
from tldw_Server_API.app.core.Flashcards.generation import (
    FlashcardGenerationPlanError,
    _build_test_mode_flashcards,
    _get_flashcard_generation_plan,
    _normalize_generated_flashcards,
)
from tldw_Server_API.app.core.Flashcards.scheduler_fsrs import (
    FsrsSettingsError,
    build_fsrs_next_interval_previews,
)
from tldw_Server_API.app.core.Flashcards.scheduler_sm2 import (
    SchedulerSettingsError,
    build_next_interval_previews,
    get_default_scheduler_settings_envelope,
)
from tldw_Server_API.app.core.Flashcards.source_review import normalize_source_review_bundle
from tldw_Server_API.app.core.Flashcards.structured_qa_import import parse_structured_qa_preview
from tldw_Server_API.app.core.Flashcards.verification import build_flashcard_verification_units
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.RAG.rag_service.types import Document
from tldw_Server_API.app.core.StudyPacks.chapter_browser import browse_deck_cards
from tldw_Server_API.app.core.StudyPacks.jobs import (
    STUDY_PACKS_DOMAIN,
    STUDY_PACKS_JOB_TYPE,
    build_study_pack_job_payload,
    extract_study_pack_source_items,
    study_pack_jobs_queue,
)
from tldw_Server_API.app.core.StudyPacks.media_sections import (
    MAX_STUDY_PACK_PASSES,
    plan_media_sections,
    section_passages,
)
from tldw_Server_API.app.core.StudyPacks.source_resolver import StudySourceResolver, _max_evidence_chars_per_source
from tldw_Server_API.app.core.StudyPacks.types import CHAPTER_ID_PATTERN, STUDY_PACK_FAILURE_MESSAGES
from tldw_Server_API.app.core.StudySuggestions.jobs import (
    STUDY_SUGGESTIONS_DOMAIN,
    STUDY_SUGGESTIONS_REFRESH_JOB_TYPE,
    build_study_suggestions_job_payload,
    study_suggestions_jobs_queue,
)
from tldw_Server_API.app.core.testing import is_test_mode
from tldw_Server_API.app.core.Utils.image_validation import (
    get_max_flashcard_asset_bytes,
    validate_uploaded_image_bytes,
)

router = APIRouter(prefix="/flashcards", tags=["flashcards"])
MAX_STUDY_PACK_JOBS_OFFSET = 10_000
_FLASHCARDS_INT_PARSE_EXCEPTIONS: tuple[type[BaseException], ...] = (
    TypeError,
    ValueError,
)


def _ensure_workspace_exists(db: CharactersRAGDB, workspace_id: Optional[str]) -> None:
    if workspace_id is None:
        return
    if db.workspace_store.get_workspace(workspace_id) is None:
        raise HTTPException(status_code=404, detail=f"Workspace '{workspace_id}' not found")


def _coerce_scheduler_type(value: Any) -> str:
    return "fsrs" if str(value or "").strip().lower() == "fsrs" else "sm2_plus"


def _parse_scheduler_settings_envelope(raw: Any) -> dict[str, Any]:
    if isinstance(raw, str):
        if not raw.strip():
            return {}
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    if isinstance(raw, dict):
        return raw
    return {}


def _should_return_test_mode_flashcards(error: object) -> bool:
    normalized = str(error or "").lower()
    if not normalized:
        return False
    return (
        "llm provider is required" in normalized
        or "requires an api key" in normalized
        or "didn't provide an api key" in normalized
    )


def _attach_scheduler_preview(card: dict[str, Any], deck: dict[str, Any] | None) -> dict[str, Any]:
    scheduler_type = _coerce_scheduler_type(deck.get("scheduler_type") if deck else None)
    card["scheduler_type"] = scheduler_type
    raw_settings = deck.get("scheduler_settings_json") if deck else None
    queue_state = str(card.get("queue_state") or "").strip().lower()

    if scheduler_type == "fsrs" and queue_state == "review":
        envelope = _parse_scheduler_settings_envelope(raw_settings)
        card["next_intervals"] = build_fsrs_next_interval_previews(card, envelope.get("fsrs"))
    else:
        card["next_intervals"] = build_next_interval_previews(card, raw_settings)
    return card


_FLASHCARDS_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = (
    AttributeError,
    CharactersRAGDBError,
    LookupError,
    OSError,
    RuntimeError,
    TypeError,
    UnicodeError,
    ValueError,
    json.JSONDecodeError,
)
_ADMIN_CLAIM_PERMISSIONS = PLATFORM_ADMIN_PERMISSIONS  # see core/AuthNZ/platform_admin.py
_STUDY_PACK_JOB_STATUS_MAP = {
    "queued": "queued",
    "processing": "running",
    "completed": "completed",
    "failed": "failed",
    "quarantined": "failed",
    "cancelled": "cancelled",
}


class ReviewSessionEndRequest(BaseModel):
    review_session_id: int


def _int_env(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
        return max(1, value)
    except _FLASHCARDS_INT_PARSE_EXCEPTIONS:
        return default


def _config_default_llm_provider() -> str | None:
    """Return the configured server default LLM provider when present."""
    cfg = _config.loaded_config_data

    for section in ("llm_api_settings", "API"):
        try:
            section_data = cfg.get(section)
        except (AttributeError, TypeError, KeyError):
            section_data = None
        if not isinstance(section_data, dict):
            continue
        default_api = section_data.get("default_api")
        if isinstance(default_api, str):
            candidate = default_api.strip()
            if candidate:
                return candidate
    return None


def _resolve_flashcard_generation_provider(request_provider: str | None) -> str:
    """Resolve provider for flashcard generation using the server's default contract."""
    provider = str(request_provider or "").strip()
    if provider:
        return provider.lower()

    cfg_default = _config_default_llm_provider()
    if cfg_default:
        return cfg_default.strip().lower()

    env_default = str(os.getenv("DEFAULT_LLM_PROVIDER") or "").strip()
    if env_default:
        return env_default.lower()

    if is_test_mode():
        return "local-llm"

    fallback = str(get_default_provider() or "openai").strip().lower()
    return fallback or "openai"


def _is_admin_principal(principal: AuthPrincipal) -> bool:
    perms = {
        str(permission).strip().lower()
        for permission in (principal.permissions or [])
        if str(permission).strip()
    }
    roles = {
        str(role).strip().lower()
        for role in (principal.roles or [])
        if str(role).strip()
    }
    return bool("admin" in roles or perms & _ADMIN_CLAIM_PERMISSIONS or FLASHCARDS_ADMIN.lower() in perms)


def _serialize_study_pack(pack: dict[str, Any]) -> dict[str, Any]:
    return StudyPackSummaryResponse.model_validate(pack).model_dump(mode="json")


def _serialize_source_review_plan(plan: dict[str, Any]) -> SourceReviewPlanResponse:
    """Convert a persisted plan row into its public response model."""
    data = dict(plan)
    data["source_bundle"] = data.pop("source_bundle_json", {"items": []})
    return SourceReviewPlanResponse.model_validate(data)


def _bounded_source_review_text(value: Any, limit: int) -> str | None:
    """Normalize optional source text and truncate it to a response-safe limit."""
    if value is None:
        return None
    return str(value).strip()[:limit] or None


def _source_review_source_summary(source_bundle: Any) -> list[dict[str, str | None]]:
    """Return bounded source identifiers and previews for due-list scanning."""

    if not isinstance(source_bundle, dict):
        return []
    source_items = source_bundle.get("items")
    if not isinstance(source_items, list):
        return []

    summary: list[dict[str, str | None]] = []
    for item in source_items[:10]:
        if not isinstance(item, dict):
            continue
        source_type = item.get("source_type")
        source_id = item.get("source_id")
        if source_type not in {"note", "media", "message"} or not isinstance(source_id, str):
            continue
        source_id = source_id.strip()[:256]
        if not source_id:
            continue
        label = item.get("label") or item.get("source_title")
        excerpt = item.get("excerpt_text")
        summary.append(
            {
                "source_type": source_type,
                "source_id": source_id,
                "label": _bounded_source_review_text(label, 200),
                "excerpt_preview": _bounded_source_review_text(excerpt, 240),
            }
        )
    return summary


def _serialize_source_review_occurrence(
    occurrence: dict[str, Any],
    *,
    include_launch_state: bool = True,
) -> SourceReviewOccurrenceActionResponse:
    """Convert an occurrence row into a bounded API response."""
    data = dict(occurrence)
    launch_state = data.pop("launch_state_json", None)
    source_bundle = data.pop("source_bundle_json", {"items": []})
    if isinstance(launch_state, str):
        with contextlib.suppress(json.JSONDecodeError):
            launch_state = json.loads(launch_state)
    if include_launch_state and isinstance(launch_state, dict):
        launch_state = {**launch_state, "source_bundle": source_bundle}
    else:
        launch_state = None
    data["source_summary"] = _source_review_source_summary(source_bundle)
    data["launch_state"] = launch_state
    return SourceReviewOccurrenceActionResponse.model_validate(data)


def _source_review_now_utc() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def _map_source_review_db_error(
    exc: Exception,
    *,
    default_detail: str,
) -> HTTPException:
    """Map source-review persistence failures through the shared DB mapper."""
    return map_db_error_to_http(exc, default_detail=default_detail)


def _serialize_study_pack_job(job: dict[str, Any]) -> dict[str, Any]:
    raw_status = str(job.get("status") or "").strip().lower()
    return {
        "id": int(job["id"]),
        "status": _STUDY_PACK_JOB_STATUS_MAP.get(raw_status, "queued"),
        "domain": str(job.get("domain") or ""),
        "queue": str(job.get("queue") or ""),
        "job_type": str(job.get("job_type") or ""),
    }


def _ensure_study_pack_job_access(job: dict[str, Any], *, current_user: User, principal: AuthPrincipal) -> None:
    if _is_admin_principal(principal):
        return
    owner_user_id = str(job.get("owner_user_id") or "").strip()
    if owner_user_id != str(current_user.id):
        raise HTTPException(status_code=404, detail="Study-pack job not found")


def _study_pack_from_job_result(db: CharactersRAGDB, job: dict[str, Any]) -> dict[str, Any] | None:
    result = job.get("result") or {}
    pack_id = result.get("pack_id") if isinstance(result, dict) else None
    if pack_id is None:
        return None
    pack = db.flashcard_store.get_study_pack(int(pack_id))
    return _serialize_study_pack(pack) if pack else None


def _public_study_pack_job_error(job: dict[str, Any]) -> str | None:
    raw_status = str(job.get("status") or "").strip().lower()
    if raw_status == "cancelled":
        reason = str(job.get("cancellation_reason") or "").strip()
        return reason or "Study pack generation was cancelled."
    if raw_status not in {"failed", "quarantined"}:
        return None

    message = STUDY_PACK_FAILURE_MESSAGES.get(str(job.get("error_code") or ""))
    if message:
        return message

    raw_error = str(job.get("last_error") or job.get("error_message") or "").strip()
    if raw_error:
        logger.warning("Study-pack job {} failed: {}", int(job["id"]), raw_error)
    return "Study pack generation failed."


def _enqueue_study_suggestions_refresh(
    *,
    jm: JobManager,
    current_user: User,
    anchor_type: str,
    anchor_id: int,
) -> None:
    try:
        jm.create_job(
            domain=STUDY_SUGGESTIONS_DOMAIN,
            queue=study_suggestions_jobs_queue(),
            job_type=STUDY_SUGGESTIONS_REFRESH_JOB_TYPE,
            payload=build_study_suggestions_job_payload(
                job_type=STUDY_SUGGESTIONS_REFRESH_JOB_TYPE,
                anchor_type=anchor_type,
                anchor_id=anchor_id,
            ),
            owner_user_id=str(current_user.id),
            priority=5,
            max_retries=1,
        )
    except _FLASHCARDS_NONCRITICAL_EXCEPTIONS:
        logger.warning("Study-suggestions refresh enqueue skipped")


async def _study_pack_db_for_job(
    job: dict[str, Any],
    *,
    request_db: CharactersRAGDB,
    current_user: User,
    principal: AuthPrincipal,
) -> CharactersRAGDB:
    if not _is_admin_principal(principal):
        return request_db

    owner_user_id = str(job.get("owner_user_id") or "").strip()
    if not owner_user_id or owner_user_id == str(current_user.id):
        return request_db

    return await _ChaCha_Notes_DB_Deps.get_chacha_db_for_owner(int(owner_user_id))


def _validate_bulk_flashcard_field_lengths(data: dict[str, Any]) -> None:
    """Reject oversize text fields before bulk flashcard insertion."""
    max_field_length = _int_env("FLASHCARDS_IMPORT_MAX_FIELD_LENGTH", 8192)
    field_labels = {
        "front": "Front",
        "back": "Back",
        "notes": "Notes",
        "extra": "Extra",
    }
    for field_name, label in field_labels.items():
        value = str(data.get(field_name) or "")
        if len(value.encode("utf-8")) > max_field_length:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "Flashcard field too long",
                    "invalid_fields": [field_name],
                    "message": f"Field too long: {label} (> {max_field_length} bytes)",
                },
            )


def _fetch_flashcard_or_404(card_uuid: str, db: CharactersRAGDB) -> dict:
    card = db.flashcard_store.get_flashcard(card_uuid)
    if not card:
        raise HTTPException(status_code=404, detail="Flashcard not found")
    return card


def _fetch_flashcard_template_or_404(template_id: int, db: CharactersRAGDB) -> FlashcardTemplate:
    """Return a validated flashcard template or raise a 404 when it does not exist."""

    template = db.flashcard_store.get_flashcard_template(template_id)
    if not template:
        raise HTTPException(status_code=404, detail="Flashcard template not found")
    return FlashcardTemplate.model_validate(template)


def _build_assistant_context_snapshot(context: dict[str, Any]) -> dict[str, Any]:
    return {
        "context_type": context.get("context_type"),
        "flashcard": context.get("flashcard"),
    }


def _default_study_assistant_message(action: str, context: dict[str, Any]) -> str:
    front = str((context.get("flashcard") or {}).get("front") or "this card").strip()
    return {
        "explain": f"Explain this card: {front}",
        "mnemonic": f"Give me a mnemonic for this card: {front}",
        "follow_up": f"I have a follow-up question about this card: {front}",
        "fact_check": f"Fact-check my explanation of this card: {front}",
        "freeform": f"Help me study this card: {front}",
    }.get(action, f"Help me study this card: {front}")


def _normalize_flashcard_model_fields(
    front: Optional[str],
    model_type: Optional[str],
    is_cloze: Optional[bool],
    reverse: Optional[bool],
) -> tuple[str, bool, bool]:
    if model_type is not None:
        effective_model = str(model_type).lower()
    elif is_cloze is True:
        effective_model = "cloze"
    elif reverse is True:
        effective_model = "basic_reverse"
    else:
        effective_model = "basic"

    if effective_model not in ("basic", "basic_reverse", "cloze"):
        raise HTTPException(status_code=400, detail="Invalid model_type")

    eff_is_cloze = effective_model == "cloze"
    eff_reverse = effective_model == "basic_reverse"

    if eff_is_cloze and not re.search(r"\{\{c\d+::", front or ""):
        raise HTTPException(
            status_code=400,
            detail={
                "error": "Invalid cloze",
                "invalid_fields": ["front"],
                "message": "Front must contain one or more {{cN::...}} patterns",
            },
        )
    return effective_model, eff_is_cloze, eff_reverse


def _normalize_flashcard_update_model_fields(
    current: dict[str, Any],
    data: dict[str, Any],
) -> None:
    if any(k in data for k in ("model_type", "reverse", "is_cloze")):
        current_model = current.get("model_type") or "basic"
        incoming_model = data.get("model_type")
        incoming_reverse = data.get("reverse")
        incoming_is_cloze = data.get("is_cloze")

        if incoming_model is not None:
            effective_model = str(incoming_model).lower()
        elif incoming_is_cloze is True:
            effective_model = "cloze"
        elif incoming_is_cloze is False:
            effective_model = "basic_reverse" if incoming_reverse is True else "basic"
        else:
            if incoming_reverse is True:
                effective_model = "basic_reverse" if current_model != "cloze" else "cloze"
            elif incoming_reverse is False:
                effective_model = "basic" if current_model == "basic_reverse" else current_model
            else:
                effective_model = current_model

        if effective_model not in ("basic", "basic_reverse", "cloze"):
            raise HTTPException(status_code=400, detail="Invalid model_type")

        data["model_type"] = effective_model
        data["is_cloze"] = (effective_model == "cloze")
        data["reverse"] = (effective_model == "basic_reverse")


def _prepare_flashcard_update(
    card_uuid: str,
    payload: FlashcardUpdate,
    db: CharactersRAGDB,
) -> tuple[dict[str, Any], int | None, list[str] | None]:
    data = payload.model_dump(exclude_unset=True)
    expected_version = data.pop("expected_version", None)
    tags = data.pop("tags", None)
    current = db.flashcard_store.get_flashcard(card_uuid)
    if not current:
        raise HTTPException(status_code=404, detail="Flashcard not found")

    if "deck_id" in data:
        deck_id = data.get("deck_id")
        if deck_id is not None:
            deck = db.flashcard_store.get_deck(int(deck_id))
            if not deck or bool(deck.get("deleted")):
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": "Deck not found",
                        "invalid_deck_ids": [int(deck_id)],
                        "message": "Fix or remove invalid deck_id and retry",
                    },
                )
            data["deck_id"] = int(deck_id)

    _normalize_flashcard_update_model_fields(current, data)

    effective_model = data.get("model_type") or current.get("model_type")
    if effective_model == "cloze":
        front_text = data.get("front") if "front" in data else (current.get("front") or "")
        if not re.search(r"\{\{c\d+::", front_text):
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "Invalid cloze",
                    "invalid_fields": ["front"],
                    "message": "Front must contain one or more {{cN::...}} patterns",
                },
            )

    return data, expected_version, tags


def _coerce_bulk_update_error(
    code: str,
    detail: str | dict[str, Any] | None,
) -> FlashcardBulkUpdateError:
    if isinstance(detail, dict):
        return FlashcardBulkUpdateError(
            code=code,
            message=str(detail.get("message") or detail.get("error") or code.replace("_", " ")),
            invalid_fields=[str(field) for field in detail.get("invalid_fields", [])],
            invalid_deck_ids=[int(deck_id) for deck_id in detail.get("invalid_deck_ids", [])],
        )
    return FlashcardBulkUpdateError(
        code=code,
        message=str(detail or code.replace("_", " ")),
    )


def _collect_flashcard_asset_refs_by_field(values: dict[str, Any]) -> dict[str, list[str]]:
    refs_by_field: dict[str, list[str]] = {}
    for field_name in ("front", "back", "extra", "notes"):
        refs = extract_flashcard_asset_uuids(values.get(field_name))
        if refs:
            refs_by_field[field_name] = refs
    return refs_by_field


def _validate_flashcard_asset_refs(
    refs_by_field: dict[str, list[str]],
    db: CharactersRAGDB,
    *,
    card_uuid: str | None = None,
) -> None:
    invalid_fields: list[str] = []
    problems: list[str] = []
    seen: set[str] = set()

    for field_name, asset_uuids in refs_by_field.items():
        for asset_uuid in asset_uuids:
            if asset_uuid in seen:
                continue
            seen.add(asset_uuid)
            asset = db.flashcard_store.get_flashcard_asset(asset_uuid)
            if not asset:
                invalid_fields.append(field_name)
                problems.append(f"Unknown asset: {asset_uuid}")
                continue
            attached_card_uuid = asset.get("card_uuid")
            if attached_card_uuid and attached_card_uuid != card_uuid:
                invalid_fields.append(field_name)
                problems.append(f"Asset already attached to another card: {asset_uuid}")

    if problems:
        deduped_fields = list(dict.fromkeys(invalid_fields))
        raise HTTPException(
            status_code=400,
            detail={
                "error": "Invalid flashcard asset reference",
                "invalid_fields": deduped_fields,
                "message": "; ".join(problems),
            },
        )


def _reconcile_flashcard_assets_or_500(card_uuid: str, db: CharactersRAGDB) -> None:
    card = db.flashcard_store.get_flashcard(card_uuid)
    if not card:
        raise HTTPException(status_code=404, detail="Flashcard not found")
    try:
        db.flashcard_store.reconcile_flashcard_asset_refs(
            card_uuid,
            front=card.get("front"),
            back=card.get("back"),
            extra=card.get("extra"),
            notes=card.get("notes"),
        )
    except (ConflictError, InputError) as exc:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "Invalid flashcard asset reference",
                "message": str(exc),
            },
        ) from exc


def _require_flashcards_admin(principal: AuthPrincipal) -> None:
    """Raise 403 if the principal lacks flashcards admin permission."""
    perms = {
        str(permission).strip().lower()
        for permission in (principal.permissions or [])
        if str(permission).strip()
    }
    roles = {
        str(role).strip().lower()
        for role in (principal.roles or [])
        if str(role).strip()
    }
    if FLASHCARDS_ADMIN.lower() not in perms and "admin" not in roles and not (perms & _ADMIN_CLAIM_PERMISSIONS):
        raise HTTPException(
            status_code=403,
            detail="Admin flashcards permission required for override",
        )


def _get_flashcards_apkg_max_media_bytes() -> int:
    """Resolve the total APKG media cap for flashcard import/export."""
    raw_bytes = os.getenv("FLASHCARDS_APKG_MAX_MEDIA_BYTES")
    if raw_bytes is not None:
        try:
            return max(1, int(raw_bytes))
        except _FLASHCARDS_INT_PARSE_EXCEPTIONS:
            logger.warning(
                "Invalid FLASHCARDS_APKG_MAX_MEDIA_BYTES={!r}; falling back to derived default.",
                raw_bytes,
            )
    return max(get_max_flashcard_asset_bytes() * 10, get_max_flashcard_asset_bytes())


@router.post("/decks", response_model=Deck)
def create_deck(payload: DeckCreate, db: CharactersRAGDB = Depends(get_chacha_db_for_user)):
    try:
        _ensure_workspace_exists(db, payload.workspace_id)
        visibility = payload.visibility if "visibility" in payload.model_fields_set else None
        review_prompt_side = payload.review_prompt_side if "review_prompt_side" in payload.model_fields_set else None
        parent_deck_id = payload.parent_deck_id if "parent_deck_id" in payload.model_fields_set else ...
        deck_id = db.flashcard_store.add_deck(
            payload.name,
            payload.description,
            payload.scheduler_settings.model_dump() if payload.scheduler_settings else None,
            scheduler_type=payload.scheduler_type,
            workspace_id=payload.workspace_id,
            parent_deck_id=parent_deck_id,
            visibility=visibility,
            review_prompt_side=review_prompt_side,
        )
        # Return the exact deck row by id
        deck = db.flashcard_store.get_deck(deck_id)
        if deck:
            return deck
        # Fallback: minimal shape if retrieval failed (should not happen)
        return {
            "id": deck_id,
            "name": payload.name,
            "description": payload.description,
            "workspace_id": payload.workspace_id,
            "parent_deck_id": None if parent_deck_id is ... else parent_deck_id,
            "visibility": visibility or "private",
            "review_prompt_side": payload.review_prompt_side,
            "created_at": None,
            "last_modified": None,
            "deleted": False,
            "client_id": "",
            "version": 1,
            "scheduler_type": payload.scheduler_type,
            "scheduler_settings_json": None,
            "scheduler_settings": (
                payload.scheduler_settings.model_dump()
                if payload.scheduler_settings
                else get_default_scheduler_settings_envelope()
            ),
        }
    except SchedulerSettingsError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except ConflictError as e:
        raise map_db_error_to_http(e) from e
    except (InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to create deck") from exc


@router.get("/decks", response_model=list[Deck])
def list_decks(
    request: Request,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    include_deleted: bool = False,
    workspace_id: Optional[str] = None,
    include_workspace_items: bool = False,
    shared_with_me: bool = False,
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
):
    try:
        shared_user_id: int | None = None
        if shared_with_me:
            scope = get_scope()
            candidate_uid = (
                getattr(scope, "user_id", None)
                or getattr(request.state, "user_id", None)
            )
            if candidate_uid is not None:
                try:
                    shared_user_id = int(candidate_uid)
                except (TypeError, ValueError):
                    shared_user_id = None
        return db.flashcard_store.list_decks(
            limit=limit,
            offset=offset,
            include_deleted=include_deleted,
            workspace_id=workspace_id,
            include_workspace_items=include_workspace_items,
            shared_with_user_id=shared_user_id,
        )
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to list decks") from exc


@router.patch("/decks/{deck_id}", response_model=Deck, dependencies=[Depends(require_expected_user_if_present)])
def update_deck(
    deck_id: int,
    payload: DeckUpdate,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
):
    data = payload.model_dump(exclude_unset=True)
    expected_version = data.pop("expected_version", None)
    scheduler_settings = data.pop("scheduler_settings", None)
    scheduler_type = data.pop("scheduler_type", None)
    review_prompt_side = data.pop("review_prompt_side", None)
    visibility = data.pop("visibility", None)
    workspace_id = data.pop("workspace_id", ...)
    parent_deck_id = data.pop("parent_deck_id", ...)
    try:
        if workspace_id is not ...:
            _ensure_workspace_exists(db, workspace_id)
        ok = db.flashcard_store.update_deck(
            deck_id,
            name=data.get("name"),
            description=data.get("description"),
            review_prompt_side=review_prompt_side,
            visibility=visibility,
            scheduler_settings=scheduler_settings,
            scheduler_type=scheduler_type,
            workspace_id=workspace_id,
            parent_deck_id=parent_deck_id,
            expected_version=expected_version,
        )
        if not ok:
            raise HTTPException(status_code=404, detail="Deck not found or not updated")
        deck = db.flashcard_store.get_deck(deck_id)
        if not deck:
            raise HTTPException(status_code=404, detail="Deck not found")
        return deck
    except SchedulerSettingsError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except ConflictError as e:
        raise map_db_error_to_http(e) from e
    except (InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to update deck") from exc


@router.get(
    "/decks/{deck_id}/shares",
    response_model=list[DeckShare],
    dependencies=[Depends(check_rate_limit)],
)
def list_deck_shares(
    deck_id: int,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> list[DeckShare]:
    """List all per-user share grants for a deck owned by the current user."""
    try:
        deck = db.flashcard_store.get_deck(deck_id)
        if not deck or deck.get("deleted"):
            raise HTTPException(status_code=404, detail="Deck not found")
        return [DeckShare.model_validate(item) for item in db.flashcard_store.list_deck_shares(deck_id)]
    except HTTPException:
        raise
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to list deck shares") from exc


@router.put(
    "/decks/{deck_id}/shares/{user_id}",
    response_model=DeckShare,
    dependencies=[Depends(check_rate_limit)],
)
def upsert_deck_share(
    deck_id: int,
    user_id: int,
    payload: DeckShareUpsert,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
) -> DeckShare:
    """Create or update a user's share role for a deck owned by the current user."""
    try:
        deck = db.flashcard_store.get_deck(deck_id)
        if not deck or deck.get("deleted"):
            raise HTTPException(status_code=404, detail="Deck not found")
        return DeckShare.model_validate(
            db.flashcard_store.upsert_deck_share(
                deck_id,
                user_id=user_id,
                role=payload.role,
                shared_by=int(current_user.id),
            )
        )
    except HTTPException:
        raise
    except ConflictError as exc:
        raise map_db_error_to_http(exc) from exc
    except (InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to share deck") from exc


@router.delete(
    "/decks/{deck_id}/shares/{user_id}",
    response_model=DeckShareDeleteResponse,
    dependencies=[Depends(check_rate_limit)],
)
def delete_deck_share(
    deck_id: int,
    user_id: int,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> DeckShareDeleteResponse:
    """Remove a per-user share grant from a deck owned by the current user."""
    try:
        deck = db.flashcard_store.get_deck(deck_id)
        if not deck or deck.get("deleted"):
            raise HTTPException(status_code=404, detail="Deck not found")
        return DeckShareDeleteResponse(removed=db.flashcard_store.delete_deck_share(deck_id, user_id=user_id))
    except HTTPException:
        raise
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to remove deck share") from exc


@router.delete("/decks/{deck_id}", response_model=DeckDeleteResponse)
def delete_deck(
    deck_id: int,
    expected_version: int = Query(..., ge=1),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> DeckDeleteResponse:
    try:
        deck = db.flashcard_store.get_deck(deck_id)
        if not deck or deck.get("deleted"):
            raise HTTPException(status_code=404, detail="Deck not found")
        db.flashcard_store.soft_delete_deck_by_id(deck_id, expected_version=expected_version)
        return DeckDeleteResponse(deleted=True)
    except HTTPException:
        raise
    except ConflictError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except CharactersRAGDBError as e:
        logger.error(f"Failed to delete deck: {e}")
        raise HTTPException(status_code=500, detail="Failed to delete deck") from e


@router.post("/assets", response_model=FlashcardAssetMetadata)
async def upload_flashcard_asset(
    file: UploadFile = File(...),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
):
    file_bytes = await file.read()
    is_valid, error_message, width, height = validate_uploaded_image_bytes(
        file_bytes,
        file.content_type or "",
    )
    if not is_valid:
        raise HTTPException(status_code=400, detail=error_message or "Invalid image upload")

    original_filename = file.filename or "image"
    alt_text = os.path.splitext(original_filename)[0] or "image"
    try:
        asset_uuid = db.flashcard_store.add_flashcard_asset(
            image_bytes=file_bytes,
            mime_type=file.content_type or "application/octet-stream",
            original_filename=original_filename,
            width=width,
            height=height,
        )
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to store flashcard asset") from exc

    reference = build_flashcard_asset_reference(asset_uuid)
    return FlashcardAssetMetadata(
        asset_uuid=asset_uuid,
        reference=reference,
        markdown_snippet=build_flashcard_asset_markdown(asset_uuid, alt_text),
        mime_type=file.content_type or "application/octet-stream",
        byte_size=len(file_bytes),
        width=width,
        height=height,
        original_filename=original_filename,
    )


@router.get(
    "/assets/{asset_uuid}/content",
    response_class=Response,
    responses={
        200: {
            "description": "Flashcard asset content.",
            "content": {
                "application/octet-stream": {},
            },
        },
    },
)
def get_flashcard_asset_content(
    asset_uuid: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
):
    asset = db.flashcard_store.get_flashcard_asset(asset_uuid)
    if not asset:
        raise HTTPException(status_code=404, detail="Flashcard asset not found")
    content = db.flashcard_store.get_flashcard_asset_content(asset_uuid)
    if content is None:
        raise HTTPException(status_code=404, detail="Flashcard asset content not found")
    return Response(content=content, media_type=str(asset.get("mime_type") or "application/octet-stream"))


@router.post("", response_model=Flashcard)
def create_flashcard(payload: FlashcardCreate, db: CharactersRAGDB = Depends(get_chacha_db_for_user)):
    try:
        data = payload.model_dump()
        refs_by_field = _collect_flashcard_asset_refs_by_field(data)
        _validate_flashcard_asset_refs(refs_by_field, db)
        # Convert tags list to tags_json string
        tags = data.pop("tags", None)
        if tags is not None:
            data["tags_json"] = json.dumps(tags)
        # Validate deck_id if provided
        deck_id = data.get("deck_id")
        if deck_id is not None:
            deck = db.flashcard_store.get_deck(int(deck_id))
            if not deck or bool(deck.get("deleted")):
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": "Deck not found",
                        "invalid_deck_ids": [int(deck_id)],
                        "message": "Fix or remove invalid deck_id and retry",
                    },
                )
        # Cloze validation if requested
        effective_model, eff_is_cloze, eff_reverse = _normalize_flashcard_model_fields(
            data.get("front"),
            data.get("model_type"),
            data.get("is_cloze"),
            data.get("reverse"),
        )
        data["model_type"] = effective_model
        data["is_cloze"] = eff_is_cloze
        data["reverse"] = eff_reverse
        card_uuid = db.flashcard_store.add_flashcard(data)
        # Link keyword tags if provided
        if tags:
            try:
                db.flashcard_store.set_flashcard_tags(card_uuid, tags)
            except _FLASHCARDS_NONCRITICAL_EXCEPTIONS as _e:
                logger.warning(f"Failed to link tags->keywords on create: {_e}")
        # Return the created flashcard via direct fetch
        card = db.flashcard_store.get_flashcard(card_uuid)
        if not card:
            raise HTTPException(status_code=500, detail="Failed to fetch created flashcard")
        if refs_by_field:
            _reconcile_flashcard_assets_or_500(card_uuid, db)
            card = db.flashcard_store.get_flashcard(card_uuid)
            if not card:
                raise HTTPException(status_code=500, detail="Failed to fetch created flashcard")
        return card
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to create flashcard") from exc


@router.post("/bulk", response_model=FlashcardBulkCreateResponse)
def create_flashcards_bulk(payload: list[FlashcardCreate], db: CharactersRAGDB = Depends(get_chacha_db_for_user)):
    try:
        card_dicts = []
        raw_list = []
        tag_lists: list[Optional[list[str]]] = []
        deck_ids_to_validate: set[int] = set()
        for item in payload:
            data = item.model_dump()
            _validate_bulk_flashcard_field_lengths(data)
            refs_by_field = _collect_flashcard_asset_refs_by_field(data)
            _validate_flashcard_asset_refs(refs_by_field, db)
            tags = data.pop("tags", None)
            if tags is not None:
                data["tags_json"] = json.dumps(tags)
            tag_lists.append(tags)
            if data.get("deck_id") is not None:
                try:
                    deck_ids_to_validate.add(int(data.get("deck_id")))
                except _FLASHCARDS_INT_PARSE_EXCEPTIONS:
                    raise HTTPException(status_code=400, detail="Invalid deck_id type") from None
            effective_model, eff_is_cloze, eff_reverse = _normalize_flashcard_model_fields(
                data.get("front"),
                data.get("model_type"),
                data.get("is_cloze"),
                data.get("reverse"),
            )
            data["model_type"] = effective_model
            data["is_cloze"] = eff_is_cloze
            data["reverse"] = eff_reverse
            raw_list.append(data)
        # Validate all referenced deck IDs before inserting; collect all invalids
        invalid_deck_ids: list[int] = []
        for did in deck_ids_to_validate:
            d = db.flashcard_store.get_deck(did)
            if not d or bool(d.get("deleted")):
                invalid_deck_ids.append(did)
        if invalid_deck_ids:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "One or more decks not found",
                    "invalid_deck_ids": sorted(invalid_deck_ids),
                    "message": "Fix or remove invalid deck_id values and retry",
                },
            )
        uuids = db.flashcard_store.add_flashcards_bulk(raw_list)
        # Link keyword tags for each created card
        for u, tags in zip(uuids, tag_lists):
            if tags:
                try:
                    db.flashcard_store.set_flashcard_tags(u, tags)
                except _FLASHCARDS_NONCRITICAL_EXCEPTIONS as _e:
                    logger.warning(f"Failed to link tags for {u}: {_e}")
            _reconcile_flashcard_assets_or_500(u, db)
        # Fetch created cards precisely by uuid (order-preserving)
        try:
            items = db.flashcard_store.get_flashcards_by_uuids(uuids)
            index = {c["uuid"]: c for c in items}
            for u in uuids:
                if u in index:
                    card_dicts.append(index[u])
        except _FLASHCARDS_NONCRITICAL_EXCEPTIONS:
            for u in uuids:
                c = db.flashcard_store.get_flashcard(u)
                if c:
                    card_dicts.append(c)
        return {"items": card_dicts, "count": len(card_dicts)}
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to create flashcards") from exc


@router.patch("/bulk", response_model=FlashcardBulkUpdateResponse)
def update_flashcards_bulk(
    payload: list[FlashcardBulkUpdateItem],
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
):
    try:
        results: list[FlashcardBulkUpdateResult] = []
        for item in payload:
            try:
                update_payload = FlashcardUpdate(
                    **item.model_dump(exclude={"uuid"}, exclude_unset=True)
                )
                data, expected_version, tags = _prepare_flashcard_update(item.uuid, update_payload, db)
                current = db.flashcard_store.get_flashcard(item.uuid)
                if not current:
                    raise HTTPException(status_code=404, detail="Flashcard not found")
                refs_by_field = _collect_flashcard_asset_refs_by_field(
                    {
                        key: data.get(key) if key in data else current.get(key)
                        for key in ("front", "back", "extra", "notes")
                    }
                )
                _validate_flashcard_asset_refs(refs_by_field, db, card_uuid=item.uuid)
                ok = db.flashcard_store.update_flashcard(item.uuid, data, expected_version, tags=tags)
                if not ok:
                    results.append(
                        FlashcardBulkUpdateResult(
                            uuid=item.uuid,
                            status="not_found",
                            error=_coerce_bulk_update_error("not_found", "Flashcard not found or not updated"),
                        )
                    )
                    continue
                card = db.flashcard_store.get_flashcard(item.uuid)
                if not card:
                    results.append(
                        FlashcardBulkUpdateResult(
                            uuid=item.uuid,
                            status="not_found",
                            error=_coerce_bulk_update_error("not_found", "Flashcard not found"),
                        )
                    )
                    continue
                if refs_by_field:
                    _reconcile_flashcard_assets_or_500(item.uuid, db)
                    card = db.flashcard_store.get_flashcard(item.uuid)
                    if not card:
                        results.append(
                            FlashcardBulkUpdateResult(
                                uuid=item.uuid,
                                status="not_found",
                                error=_coerce_bulk_update_error("not_found", "Flashcard not found"),
                            )
                        )
                        continue
                results.append(
                    FlashcardBulkUpdateResult(
                        uuid=item.uuid,
                        status="updated",
                        flashcard=card,
                    )
                )
            except HTTPException as exc:
                if exc.status_code == 404:
                    status = "not_found"
                    code = "not_found"
                elif exc.status_code == 400:
                    status = "validation_error"
                    code = "validation_error"
                else:
                    raise
                results.append(
                    FlashcardBulkUpdateResult(
                        uuid=item.uuid,
                        status=status,
                        error=_coerce_bulk_update_error(code, exc.detail),
                    )
                )
            except ConflictError as exc:
                results.append(
                    FlashcardBulkUpdateResult(
                        uuid=item.uuid,
                        status="conflict",
                        error=_coerce_bulk_update_error("conflict", str(exc)),
                    )
                )
        return FlashcardBulkUpdateResponse(results=results)
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to update flashcards") from exc


@router.get("", response_model=FlashcardListResponse)
def list_flashcards(
    deck_id: Optional[int] = None,
    workspace_id: Optional[str] = None,
    include_workspace_items: bool = False,
    include_scheduler_preview: bool = False,
    tag: Optional[str] = None,
    due_status: Optional[str] = Query('all', pattern="^(new|learning|due|suspended|all)$"),
    suspended_reason: Optional[str] = Query(None, pattern="^(manual|leech)$"),
    include_deleted: bool = False,
    only_deleted: bool = False,
    q: Optional[str] = None,
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
    order_by: Optional[str] = Query('due_at', pattern="^(due_at|created_at)$"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user)
):
    try:
        items = db.flashcard_store.list_flashcards(
            deck_id=deck_id,
            workspace_id=workspace_id,
            include_workspace_items=include_workspace_items,
            tag=tag,
            due_status=due_status or 'all',
            q=q,
            include_deleted=include_deleted,
            limit=limit,
            offset=offset,
            order_by=order_by or 'due_at',
            only_deleted=only_deleted,
            suspended_reason=suspended_reason,
        )
        total = db.flashcard_store.count_flashcards(
            deck_id=deck_id,
            workspace_id=workspace_id,
            include_workspace_items=include_workspace_items,
            tag=tag,
            due_status=due_status or 'all',
            q=q,
            include_deleted=include_deleted,
            only_deleted=only_deleted,
            suspended_reason=suspended_reason,
        )
        if include_scheduler_preview:
            decks: dict[int, dict[str, Any] | None] = {}
            for card in items:
                card_deck_id = card.get("deck_id")
                deck = None
                if card_deck_id is not None:
                    card_deck_id = int(card_deck_id)
                    if card_deck_id not in decks:
                        decks[card_deck_id] = db.flashcard_store.get_deck(card_deck_id)
                    deck = decks[card_deck_id]
                _attach_scheduler_preview(card, deck)
        total_int = int(total)
        return {
            "items": items,
            "count": len(items),
            "total": total_int,
            "pagination": build_offset_pagination_meta(
                total=total_int,
                limit=limit,
                offset=offset,
                count=len(items),
            ),
        }
    except (SchedulerSettingsError, FsrsSettingsError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to list flashcards") from exc


@router.get(
    "/tags",
    response_model=FlashcardTagSuggestionsResponse,
    dependencies=[Depends(check_rate_limit)],
)
def list_flashcard_tag_suggestions(
    q: Optional[str] = None,
    limit: int = Query(50, ge=1, le=100),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> FlashcardTagSuggestionsResponse:
    """List global flashcard tag suggestions.

    Args:
        q: Optional trimmed substring filter applied case-insensitively to tag names.
        limit: Maximum number of suggestions to return.
        db: Flashcards database dependency for the current user.

    Returns:
        A typed response containing matching tag suggestions and the number returned.
    """
    try:
        items = db.flashcard_store.list_flashcard_tag_suggestions(q=q, limit=limit)
        return FlashcardTagSuggestionsResponse(items=items, count=len(items))
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(
            exc,
            default_detail="Failed to list flashcard tag suggestions",
        ) from exc


@router.get("/analytics/summary", response_model=FlashcardAnalyticsSummaryResponse)
def get_flashcard_analytics_summary(
    deck_id: Optional[int] = Query(None, ge=1),
    workspace_id: Optional[str] = None,
    include_workspace_items: bool = False,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
):
    try:
        return db.flashcard_store.get_flashcard_analytics_summary(
            deck_id=deck_id,
            workspace_id=workspace_id,
            include_workspace_items=include_workspace_items,
        )
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(
            exc,
            default_detail="Failed to get flashcard analytics summary",
        ) from exc

## (export endpoint moved earlier)

## Note: /export endpoint is defined above to avoid path shadowing by /{card_uuid}

@router.get("/id/{card_uuid}", response_model=Flashcard)
def get_flashcard(card_uuid: str, db: CharactersRAGDB = Depends(get_chacha_db_for_user)):
    try:
        return _fetch_flashcard_or_404(card_uuid, db)
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to get flashcard") from exc


@router.patch("/{card_uuid}", response_model=Flashcard)
def update_flashcard(card_uuid: str, payload: FlashcardUpdate, db: CharactersRAGDB = Depends(get_chacha_db_for_user)):
    try:
        data, expected_version, tags = _prepare_flashcard_update(card_uuid, payload, db)
        current = db.flashcard_store.get_flashcard(card_uuid)
        if not current:
            raise HTTPException(status_code=404, detail="Flashcard not found")
        refs_by_field = _collect_flashcard_asset_refs_by_field(
            {
                key: data.get(key) if key in data else current.get(key)
                for key in ("front", "back", "extra", "notes")
            }
        )
        _validate_flashcard_asset_refs(refs_by_field, db, card_uuid=card_uuid)
        ok = db.flashcard_store.update_flashcard(card_uuid, data, expected_version, tags=tags)
        if not ok:
            raise HTTPException(status_code=404, detail="Flashcard not found or not updated")
        if refs_by_field:
            _reconcile_flashcard_assets_or_500(card_uuid, db)
        card = db.flashcard_store.get_flashcard(card_uuid)
        if not card:
            raise HTTPException(status_code=404, detail="Flashcard not found")
        return card
    except ConflictError as e:
        raise map_db_error_to_http(e) from e
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to update flashcard") from exc


@router.delete("/{card_uuid}")
def delete_flashcard(card_uuid: str, expected_version: int = Query(..., ge=1), db: CharactersRAGDB = Depends(get_chacha_db_for_user)):
    try:
        ok = db.flashcard_store.soft_delete_flashcard(card_uuid, expected_version)
        if not ok:
            raise HTTPException(status_code=404, detail="Flashcard not found or already deleted")
        return {"deleted": True}
    except ConflictError as e:
        raise map_db_error_to_http(e) from e
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to delete flashcard") from exc


@router.post("/{card_uuid}/reset-scheduling", response_model=Flashcard)
def reset_flashcard_scheduling(
    card_uuid: str,
    payload: FlashcardResetSchedulingRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
):
    try:
        ok = db.flashcard_store.reset_flashcard_scheduling(
            card_uuid,
            expected_version=payload.expected_version,
        )
        if not ok:
            raise HTTPException(status_code=404, detail="Flashcard not found or not updated")
        card = db.flashcard_store.get_flashcard(card_uuid)
        if not card:
            raise HTTPException(status_code=404, detail="Flashcard not found")
        return card
    except ConflictError as e:
        raise map_db_error_to_http(e) from e
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(
            exc,
            default_detail="Failed to reset flashcard scheduling",
        ) from exc


@router.post("/{card_uuid}/state", response_model=Flashcard)
def update_flashcard_state(
    card_uuid: str,
    payload: FlashcardStateActionRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
):
    """Suspend, unsuspend, bury, or unbury a flashcard without erasing SRS history (ADR-144)."""
    try:
        ok = db.flashcard_store.set_flashcard_queue_state(
            card_uuid,
            payload.action,
            expected_version=payload.expected_version,
        )
        if not ok:
            raise HTTPException(status_code=404, detail="Flashcard not found or not updated")
        card = db.flashcard_store.get_flashcard(card_uuid)
        if not card:
            raise HTTPException(status_code=404, detail="Flashcard not found")
        return card
    except ConflictError as e:
        raise map_db_error_to_http(e) from e
    except (InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(
            exc,
            default_detail="Failed to update flashcard state",
        ) from exc


@router.post("/{card_uuid}/restore", response_model=Flashcard)
def restore_flashcard(
    card_uuid: str,
    payload: FlashcardRestoreRequest | None = None,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
):
    """Restore a soft-deleted flashcard from Trash (ADR-144)."""
    try:
        ok = db.flashcard_store.restore_flashcard(
            card_uuid,
            expected_version=payload.expected_version if payload else None,
        )
        if not ok:
            raise HTTPException(status_code=404, detail="Flashcard not found or not restored")
        card = db.flashcard_store.get_flashcard(card_uuid)
        if not card:
            raise HTTPException(status_code=404, detail="Flashcard not found")
        return card
    except ConflictError as e:
        raise map_db_error_to_http(e) from e
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(
            exc,
            default_detail="Failed to restore flashcard",
        ) from exc


@router.post("/{card_uuid}/undo-last-review", response_model=FlashcardUndoReviewResponse)
def undo_last_flashcard_review(
    card_uuid: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
):
    """Atomically roll back the most recent review for a flashcard (ADR-144)."""
    try:
        return db.flashcard_store.undo_last_flashcard_review(card_uuid)
    except ConflictError as e:
        raise map_db_error_to_http(
            e,
            conflict_status_code=status.HTTP_409_CONFLICT,
        ) from e
    except (InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(
            exc,
            default_detail="Failed to undo last flashcard review",
        ) from exc


@router.put("/{card_uuid}/tags", response_model=Flashcard)
def set_flashcard_tags(card_uuid: str, payload: FlashcardTagsUpdate, db: CharactersRAGDB = Depends(get_chacha_db_for_user)):
    try:
        if not db.flashcard_store.set_flashcard_tags(card_uuid, payload.tags):
            raise HTTPException(status_code=404, detail="Flashcard not found or not updated")
        return _fetch_flashcard_or_404(card_uuid, db)
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to set flashcard tags") from exc


@router.get("/{card_uuid}/tags")
def get_flashcard_tags(card_uuid: str, db: CharactersRAGDB = Depends(get_chacha_db_for_user)):
    try:
        kws = db.flashcard_store.get_keywords_for_flashcard(card_uuid)
        return {"items": kws, "count": len(kws)}
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to get flashcard tags") from exc


@router.post(
    "/import/structured/preview",
    response_model=StructuredQaImportPreviewResponse,
)
def preview_structured_qa_import(
    payload: StructuredQaImportPreviewRequest,
    max_lines: Optional[int] = Query(
        None,
        ge=1,
        description="Admin override: max preview lines to parse (cannot exceed env cap)",
    ),
    max_line_length: Optional[int] = Query(
        None,
        ge=1,
        description="Admin override: max preview line length in bytes (cannot exceed env cap)",
    ),
    max_field_length: Optional[int] = Query(
        None,
        ge=1,
        description="Admin override: max preview field length in bytes (cannot exceed env cap)",
    ),
    principal: AuthPrincipal = Depends(get_auth_principal),
):
    """Preview structured Q&A text without creating flashcards."""
    env_max_lines = _int_env("FLASHCARDS_IMPORT_MAX_LINES", 10000)
    env_max_line_length = _int_env("FLASHCARDS_IMPORT_MAX_LINE_LENGTH", 32768)
    env_max_field_length = _int_env("FLASHCARDS_IMPORT_MAX_FIELD_LENGTH", 8192)

    if any(p is not None for p in (max_lines, max_line_length, max_field_length)):
        _require_flashcards_admin(principal)

    effective_max_lines = min(env_max_lines, max_lines) if max_lines else env_max_lines
    effective_max_line_length = (
        min(env_max_line_length, max_line_length)
        if max_line_length
        else env_max_line_length
    )
    effective_max_field_length = (
        min(env_max_field_length, max_field_length)
        if max_field_length
        else env_max_field_length
    )

    result = parse_structured_qa_preview(
        payload.content,
        max_lines=effective_max_lines,
        max_line_length=effective_max_line_length,
        max_field_length=effective_max_field_length,
    )
    return {
        "drafts": [draft.__dict__ for draft in result.drafts],
        "errors": [error.__dict__ for error in result.errors],
        "detected_format": result.detected_format,
        "skipped_blocks": result.skipped_blocks,
    }


@router.post("/import")
def import_flashcards(
    payload: FlashcardsImportRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    max_lines: Optional[int] = Query(None, ge=1, description="Admin override: max lines to import (cannot exceed env cap)"),
    max_line_length: Optional[int] = Query(None, ge=1, description="Admin override: max line length in bytes (cannot exceed env cap)"),
    max_field_length: Optional[int] = Query(None, ge=1, description="Admin override: max field length in bytes (cannot exceed env cap)"),
    principal: AuthPrincipal = Depends(get_auth_principal),
):
    try:
        delimiter = payload.delimiter or '\t'
        raw_lines = list((payload.content or '').splitlines())
        header_map: dict[str, int] = {}
        lines = raw_lines
        errors: list[dict] = []
        # Abuse caps
        # Configurable caps via environment
        ENV_MAX_LINES = _int_env('FLASHCARDS_IMPORT_MAX_LINES', 10000)
        ENV_MAX_LINE_LENGTH = _int_env('FLASHCARDS_IMPORT_MAX_LINE_LENGTH', 32768)
        ENV_MAX_FIELD_LENGTH = _int_env('FLASHCARDS_IMPORT_MAX_FIELD_LENGTH', 8192)
        # Effective caps: query param can only lower the env caps, and requires admin to use
        if any(p is not None for p in (max_lines, max_line_length, max_field_length)):
            _require_flashcards_admin(principal)
        MAX_LINES = min(ENV_MAX_LINES, max_lines) if max_lines else ENV_MAX_LINES
        MAX_LINE_LENGTH = min(ENV_MAX_LINE_LENGTH, max_line_length) if max_line_length else ENV_MAX_LINE_LENGTH
        MAX_FIELD_LENGTH = min(ENV_MAX_FIELD_LENGTH, max_field_length) if max_field_length else ENV_MAX_FIELD_LENGTH
        if payload.has_header and raw_lines:
            header = raw_lines[0]
            lines = raw_lines[1:]
            cols = [c.strip() for c in header.split(delimiter)]
            # Build header map (lower-cased keys)
            for idx, name in enumerate(cols):
                lname = name.strip().lower()
                header_map[lname] = idx
                # Also support variants without underscores (e.g., ModelType -> modeltype)
                header_map[lname.replace('_', '')] = idx
        # Build or cache decks by name
        decks_cache: dict[str, int] = {}
        # Preload existing decks once
        existing_decks = {
            d.get('name'): d.get('id')
            for d in db.flashcard_store.list_decks(limit=10000, offset=0, include_deleted=False, include_workspace_items=True)
        }
        default_deck_name = 'Default'
        # Ensure default deck exists in cache
        if default_deck_name not in existing_decks:
            did = db.flashcard_store.add_deck(default_deck_name, description=None)
            existing_decks[default_deck_name] = did
        decks_cache.update(existing_decks)
        created: list[dict] = []
        processed = 0
        for i, raw in enumerate(lines, start=1):
            if processed >= MAX_LINES:
                errors.append({'line': None, 'error': f'Maximum import line limit reached ({MAX_LINES})'})
                break
            if not raw.strip():
                continue
            # Enforce line length in bytes
            if len(raw.encode('utf-8')) > MAX_LINE_LENGTH:
                errors.append({'line': (i + 1 if payload.has_header else i), 'error': f'Line too long (>{MAX_LINE_LENGTH} bytes)'})
                continue
            parts = raw.split(delimiter)
            # Default mapping: Deck, Front, Back, Tags, Notes
            deck_name = front = back = tags_s = notes = extra = model_type = deck_desc = None
            reverse_flag = None
            is_cloze_flag = None
            def get_col(*names: str, _parts=parts) -> Optional[str]:
                for nm in names:
                    idx = header_map.get(nm)
                    if idx is not None and idx < len(_parts):
                        return _parts[idx].strip()
                return None

            if header_map:
                deck_name = get_col('deck', 'deckname', 'deck_name') or ''
                deck_desc = get_col('deckdescription', 'deck_description', 'deckdesc', 'deck desc')
                front = get_col('front', 'question') or ''
                back = get_col('back', 'answer') or ''
                tags_s = get_col('tags') or ''
                notes = get_col('notes', 'note') or ''
                extra = get_col('extra', 'back extra', 'back_extra') or None
                model_type = (get_col('model_type', 'modeltype', 'model', 'type') or '').lower() or None
                rev_val = (get_col('reverse', 'reversed') or '').lower()
                if rev_val in ('1', 'true', 'yes', 'y', 'on'):
                    reverse_flag = True
                elif rev_val in ('0', 'false', 'no', 'n', 'off'):
                    reverse_flag = False
                ic_val = (get_col('iscloze', 'is_cloze') or '').lower()
                if ic_val in ('1', 'true', 'yes', 'y', 'on'):
                    is_cloze_flag = True
                elif ic_val in ('0', 'false', 'no', 'n', 'off'):
                    is_cloze_flag = False
            else:
                # Expect 5 columns: Deck, Front, Back, Tags, Notes
                if len(parts) < 5:
                    parts = parts + [''] * (5 - len(parts))
                deck_name, front, back, tags_s, notes = [p.strip() for p in parts[:5]]
                extra = None
                model_type = None
                reverse_flag = None
                deck_desc = None
                is_cloze_flag = None

            # Basic validation: require front text (don't import empty rows)
            if not (front and front.strip()):
                errors.append({
                    'line': (i + 1 if payload.has_header else i),
                    'error': 'Missing required field: Front'
                })
                continue
            # Field length caps
            field_lengths = {
                'Deck': deck_name or '',
                'Front': front or '',
                'Back': back or '',
                'Tags': tags_s or '',
                'Notes': notes or '',
                'Extra': extra or '',
                'DeckDescription': deck_desc or '',
            }
            # Enforce field caps using UTF-8 byte length
            too_long = next(((k, v) for k, v in field_lengths.items() if len(v.encode('utf-8')) > MAX_FIELD_LENGTH), None)
            if too_long:
                errors.append({
                    'line': (i + 1 if payload.has_header else i),
                    'error': f'Field too long: {too_long[0]} (> {MAX_FIELD_LENGTH} bytes)'
                })
                continue

            # If header explicitly contains a deck column, enforce non-empty deck
            deck_keys = {'deck', 'deckname', 'deck_name'}
            if header_map and any(k in header_map for k in deck_keys) and not deck_name:
                errors.append({
                    'line': (i + 1 if payload.has_header else i),
                    'error': 'Missing required field: Deck'
                })
                continue

            # Stricter cloze rule: if cloze model or flag, require cN pattern in front
            effective_is_cloze = ((model_type or '') == 'cloze') or (is_cloze_flag is True)
            if effective_is_cloze and not re.search(r"\{\{c\d+::", front):
                errors.append({
                    'line': (i + 1 if payload.has_header else i),
                    'error': 'Invalid cloze: Front must contain one or more {{cN::...}} patterns'
                })
                continue
            # Resolve deck; default to 'Default' when none provided
            deck_id = None
            eff_deck_name = deck_name or default_deck_name
            if eff_deck_name in decks_cache:
                deck_id = decks_cache[eff_deck_name]
            else:
                if eff_deck_name in existing_decks:
                    deck_id = existing_decks[eff_deck_name]
                else:
                    deck_id = db.flashcard_store.add_deck(eff_deck_name, description=deck_desc)
                    existing_decks[eff_deck_name] = deck_id
                decks_cache[eff_deck_name] = deck_id
            # Parse tags from space-delimited
            tags_list = [t for t in (tags_s or '').replace(',', ' ').split() if t]
            # Determine effective model type
            if ((model_type or '').lower() == 'cloze') or (is_cloze_flag is True):
                eff_model_type = 'cloze'
            elif (model_type or '') in ('basic', 'basic_reverse'):
                eff_model_type = model_type  # type: ignore[assignment]
            elif reverse_flag is True:
                eff_model_type = 'basic_reverse'
            else:
                eff_model_type = 'basic'

            # Create card
            data: dict = {
                'deck_id': deck_id,
                'front': front,
                'back': back,
                'notes': notes,
                'tags_json': json.dumps(tags_list) if tags_list else None,
                'model_type': eff_model_type,
                'reverse': eff_model_type == 'basic_reverse',
            }
            if extra:
                data['extra'] = extra
            if eff_model_type == 'cloze':
                data['is_cloze'] = True
            uuid = db.flashcard_store.add_flashcard(data)
            created.append({'uuid': uuid, 'deck_id': deck_id})
            # Also ensure keyword links reflect tags
            if tags_list:
                db.flashcard_store.set_flashcard_tags(uuid, tags_list)
            processed += 1
        return {'imported': len(created), 'items': created, 'errors': errors}
    except HTTPException:
        raise
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to import flashcards") from exc
    except _FLASHCARDS_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"TSV import failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to import TSV flashcards") from e


@router.post("/import/json")
async def import_flashcards_json(
    file: UploadFile = File(...),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    max_items: Optional[int] = Query(None, ge=1, description="Admin override: max JSON items to import (cannot exceed env cap)"),
    max_field_length: Optional[int] = Query(None, ge=1, description="Admin override: max field length in bytes (cannot exceed env cap)"),
    principal: AuthPrincipal = Depends(get_auth_principal),
):
    try:
        raw = await file.read()
        # Caps via env
        ENV_MAX_ITEMS = _int_env('FLASHCARDS_IMPORT_MAX_LINES', 10000)
        ENV_MAX_FIELD_LENGTH = _int_env('FLASHCARDS_IMPORT_MAX_FIELD_LENGTH', 8192)
        if any(p is not None for p in (max_items, max_field_length)):
            _require_flashcards_admin(principal)
        MAX_ITEMS = min(ENV_MAX_ITEMS, max_items) if max_items else ENV_MAX_ITEMS
        MAX_FIELD_LENGTH = min(ENV_MAX_FIELD_LENGTH, max_field_length) if max_field_length else ENV_MAX_FIELD_LENGTH

        # Parse JSON: accept array or object with 'items' key
        import json as _json
        text = raw.decode('utf-8')
        try:
            data = _json.loads(text)
        except _json.JSONDecodeError:
            # Try JSON Lines: one JSON object per line
            items = []
            for ln in text.splitlines():
                if not ln.strip():
                    continue
                try:
                    items.append(_json.loads(ln))
                except _json.JSONDecodeError:
                    raise HTTPException(status_code=400, detail="Invalid JSON/JSONL upload: failed to parse a line") from None
            data = {'items': items}

        items = data.get('items') if isinstance(data, dict) and 'items' in data else data
        if not isinstance(items, list):
            raise HTTPException(status_code=400, detail="JSON content must be a list of objects or {'items': [...]} ")

        # Deck cache
        existing_decks = {
            d.get('name'): d.get('id')
            for d in db.flashcard_store.list_decks(limit=10000, offset=0, include_deleted=False, include_workspace_items=True)
        }
        decks_cache: dict[str, int] = dict(existing_decks)
        default_deck_name = 'Default'
        if default_deck_name not in decks_cache:
            did = db.flashcard_store.add_deck(default_deck_name, description=None)
            decks_cache[default_deck_name] = did
            existing_decks[default_deck_name] = did

        errors: list[dict] = []
        created: list[dict] = []
        processed = 0
        for idx, obj in enumerate(items, start=1):
            if processed >= MAX_ITEMS:
                errors.append({'index': idx, 'error': f'Maximum import item limit reached ({MAX_ITEMS})'})
                break
            if not isinstance(obj, dict):
                errors.append({'index': idx, 'error': 'Item must be a JSON object'})
                continue
            deck_name = (obj.get('deck') or obj.get('deck_name') or '').strip()
            deck_desc = (obj.get('deck_description') or obj.get('deckdesc') or obj.get('deckDescription') or None)
            front = (obj.get('front') or obj.get('question') or '').strip()
            back = (obj.get('back') or obj.get('answer') or '').strip()
            notes = (obj.get('notes') or obj.get('note') or '')
            extra = obj.get('extra')
            model_type = (obj.get('model_type') or obj.get('model') or obj.get('type') or '').lower() or None
            reverse_flag = obj.get('reverse')
            is_cloze_flag = obj.get('is_cloze')
            tags_val = obj.get('tags')
            if isinstance(tags_val, list):
                tags_list = [str(t) for t in tags_val]
            elif isinstance(tags_val, str):
                tags_list = [t for t in tags_val.replace(',', ' ').split() if t]
            else:
                tags_list = []

            # Validation
            if not front:
                errors.append({'index': idx, 'error': 'Missing required field: Front'})
                continue
            eff_deck = default_deck_name if deck_name == '' else deck_name
            # Field caps
            fields = {
                'Deck': eff_deck,
                'Front': front,
                'Back': back,
                'Notes': notes or '',
                'Extra': extra or '',
                'DeckDescription': deck_desc or ''
            }
            too_long = next(((k, v) for k, v in fields.items() if len((v or '').encode('utf-8')) > MAX_FIELD_LENGTH), None)
            if too_long:
                errors.append({'index': idx, 'error': f'Field too long: {too_long[0]} (> {MAX_FIELD_LENGTH} bytes)'} )
                continue
            # Cloze validation
            effective_is_cloze = ((model_type or '') == 'cloze') or (is_cloze_flag is True)
            if effective_is_cloze and not re.search(r"\{\{c\d+::", front):
                errors.append({'index': idx, 'error': 'Invalid cloze: Front must contain one or more {{cN::...}} patterns'})
                continue

            # Resolve/create deck
            if eff_deck in decks_cache:
                deck_id = decks_cache[eff_deck]
            else:
                deck_id = db.flashcard_store.add_deck(eff_deck, description=deck_desc)
                decks_cache[eff_deck] = deck_id
                existing_decks[eff_deck] = deck_id

            # Determine effective model type
            if effective_is_cloze:
                eff_model_type = 'cloze'
            elif (model_type or '') in ('basic', 'basic_reverse', 'cloze'):
                eff_model_type = model_type  # type: ignore[assignment]
            elif reverse_flag is True:
                eff_model_type = 'basic_reverse'
            else:
                eff_model_type = 'basic'

            # Build card
            data: dict = {
                'deck_id': deck_id,
                'front': front,
                'back': back,
                'notes': notes,
                'tags_json': _json.dumps(tags_list) if tags_list else None,
                'model_type': eff_model_type,
                'reverse': eff_model_type == 'basic_reverse',
            }
            if extra:
                data['extra'] = extra
            if effective_is_cloze:
                data['is_cloze'] = True

            uuid = db.flashcard_store.add_flashcard(data)
            created.append({'uuid': uuid, 'deck_id': deck_id})
            if tags_list:
                db.flashcard_store.set_flashcard_tags(uuid, tags_list)
            processed += 1

        return {'imported': len(created), 'items': created, 'errors': errors}
    except HTTPException:
        raise
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to import flashcards") from exc
    except _FLASHCARDS_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"JSON import failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to import JSON flashcards") from e


@router.post("/import/apkg")
async def import_flashcards_apkg(
    file: UploadFile = File(...),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    max_items: Optional[int] = Query(
        None,
        ge=1,
        description="Admin override: max APKG notes to import (cannot exceed env cap)",
    ),
    max_field_length: Optional[int] = Query(
        None,
        ge=1,
        description="Admin override: max APKG field length in bytes (cannot exceed env cap)",
    ),
    principal: AuthPrincipal = Depends(get_auth_principal),
):
    try:
        raw = await file.read()

        env_max_items = _int_env("FLASHCARDS_IMPORT_MAX_LINES", 10000)
        env_max_field_length = _int_env("FLASHCARDS_IMPORT_MAX_FIELD_LENGTH", 8192)
        apkg_max_media_bytes = _get_flashcards_apkg_max_media_bytes()
        if any(p is not None for p in (max_items, max_field_length)):
            _require_flashcards_admin(principal)
        effective_max_items = min(env_max_items, max_items) if max_items else env_max_items
        effective_max_field_length = (
            min(env_max_field_length, max_field_length)
            if max_field_length
            else env_max_field_length
        )

        def asset_importer(content: bytes, mime_type: str, original_filename: str) -> str:
            is_valid, error_message, width, height = validate_uploaded_image_bytes(content, mime_type)
            if not is_valid:
                raise APKGImportError(error_message or "Invalid APKG image media")
            try:
                return db.flashcard_store.add_flashcard_asset(
                    image_bytes=content,
                    mime_type=mime_type,
                    original_filename=original_filename,
                    width=width,
                    height=height,
                )
            except CharactersRAGDBError as exc:
                logger.error(f"Failed to store APKG flashcard asset: {exc}")
                raise APKGImportError("Failed to store APKG flashcard media") from exc

        rows, errors = import_rows_from_apkg_bytes(
            raw,
            max_notes=effective_max_items,
            max_field_length=effective_max_field_length,
            max_total_media_bytes=apkg_max_media_bytes,
            asset_importer=asset_importer,
        )

        existing_decks = {
            d.get("name"): d.get("id")
            for d in db.flashcard_store.list_decks(limit=10000, offset=0, include_deleted=False, include_workspace_items=True)
        }
        decks_cache: dict[str, int] = dict(existing_decks)
        if "Default" not in decks_cache:
            did = db.flashcard_store.add_deck("Default", description=None)
            decks_cache["Default"] = did
            existing_decks["Default"] = did

        created: list[dict[str, Any]] = []
        for idx, row in enumerate(rows, start=1):
            deck_name = str(row.get("deck_name") or "Default").strip() or "Default"
            deck_id = decks_cache.get(deck_name)
            if deck_id is None:
                deck_id = db.flashcard_store.add_deck(deck_name, description=None)
                decks_cache[deck_name] = deck_id
                existing_decks[deck_name] = deck_id

            tags_value = row.get("tags")
            if isinstance(tags_value, list):
                tags_list = [str(tag).strip() for tag in tags_value if str(tag).strip()]
            else:
                tags_list = []

            model_type = str(row.get("model_type") or "basic").lower()
            if model_type not in ("basic", "basic_reverse", "cloze"):
                errors.append(
                    {
                        "index": idx,
                        "error": f"Unsupported model_type in APKG note: {model_type}",
                    }
                )
                continue

            is_cloze = bool(row.get("is_cloze")) or model_type == "cloze"
            reverse = bool(row.get("reverse")) or model_type == "basic_reverse"
            data: dict[str, Any] = {
                "deck_id": deck_id,
                "front": str(row.get("front") or ""),
                "back": str(row.get("back") or ""),
                "notes": row.get("notes"),
                "extra": row.get("extra"),
                "tags_json": json.dumps(tags_list) if tags_list else None,
                "model_type": model_type,
                "reverse": reverse,
                "is_cloze": is_cloze,
                "ef": float(row.get("ef") or 2.5),
                "interval_days": int(row.get("interval_days") or 0),
                "repetitions": int(row.get("repetitions") or 0),
                "lapses": int(row.get("lapses") or 0),
                "due_at": row.get("due_at"),
            }
            uuid = db.flashcard_store.add_flashcard(data)
            if _collect_flashcard_asset_refs_by_field(data):
                _reconcile_flashcard_assets_or_500(uuid, db)
            if tags_list:
                db.flashcard_store.set_flashcard_tags(uuid, tags_list)
            created.append({"uuid": uuid, "deck_id": deck_id})

        return {"imported": len(created), "items": created, "errors": errors}
    except APKGImportError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except HTTPException:
        raise
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to import flashcards") from exc
    except _FLASHCARDS_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"APKG import failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to import APKG flashcards") from e


@router.post("/review", response_model=FlashcardReviewResponse)
def review_flashcard(payload: FlashcardReviewRequest, db: CharactersRAGDB = Depends(get_chacha_db_for_user)):
    try:
        card = db.flashcard_store.get_flashcard(payload.card_uuid)
        if not card:
            raise HTTPException(status_code=404, detail=f"Flashcard not found ({payload.card_uuid})")
        context = payload.review_context
        updated = db.flashcard_store.review_flashcard(
            payload.card_uuid,
            payload.rating,
            payload.answer_time_ms,
            review_session_id=payload.review_session_id,
            review_mode=context.review_mode if context is not None else None,
            review_deck_id=context.deck_id if context is not None else None,
            review_tag_filter=context.tag_filter if context is not None else None,
        )
        return updated
    except (SchedulerSettingsError, FsrsSettingsError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except ConflictError as e:
        raise map_db_error_to_http(
            e,
            conflict_status_code=status.HTTP_404_NOT_FOUND,
        ) from e
    except (InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to review flashcard") from exc


@router.get("/review-sessions", response_model=list[FlashcardReviewSessionSummary])
def list_review_sessions(
    deck_id: Optional[int] = Query(None, ge=1),
    scope_key: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = Query(20, ge=1, le=200),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
):
    try:
        return db.flashcard_store.list_flashcard_review_sessions(
            deck_id=deck_id,
            scope_key=scope_key,
            status=status,
            limit=limit,
        )
    except (InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to list flashcard review sessions") from exc


@router.post("/review-sessions/end", response_model=FlashcardReviewSessionSummary)
def end_review_session(
    payload: ReviewSessionEndRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
    jm: JobManager = Depends(get_job_manager),
):
    try:
        session = db.flashcard_store.mark_flashcard_review_session_completed(int(payload.review_session_id))
        _enqueue_study_suggestions_refresh(
            jm=jm,
            current_user=current_user,
            anchor_type="flashcard_review_session",
            anchor_id=int(session["id"]),
        )
        return session
    except ConflictError as exc:
        raise map_db_error_to_http(
            exc,
            conflict_status_code=status.HTTP_404_NOT_FOUND,
        ) from exc
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(
            exc,
            default_detail="Failed to complete flashcard review session",
        ) from exc


@router.get("/review/next", response_model=FlashcardNextReviewResponse)
def get_next_review_card(
    deck_id: Optional[int] = Query(None, ge=1),
    workspace_id: Optional[str] = None,
    include_workspace_items: bool = False,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
):
    try:
        card, selection_reason = db.get_next_review_card(
            deck_id=deck_id,
            workspace_id=workspace_id,
            include_workspace_items=include_workspace_items,
        )
        if not card:
            return {"card": None, "selection_reason": "none"}
        deck = db.flashcard_store.get_deck(int(card["deck_id"])) if card.get("deck_id") is not None else None
        card = _attach_scheduler_preview(card, deck)
        return {"card": card, "selection_reason": selection_reason}
    except (SchedulerSettingsError, FsrsSettingsError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except (InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to fetch next review card") from exc


@router.post(
    "/source-review-plans",
    response_model=SourceReviewPlanResponse,
    dependencies=[Depends(check_rate_limit)],
)
def create_source_review_plan(
    payload: SourceReviewPlanCreateRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    _current_user: User = Depends(get_request_user),
) -> SourceReviewPlanResponse:
    """Create a source-grounded review plan and its scheduled occurrences."""
    try:
        plan_id = db.workspace_store.create_source_review_plan(
            title=payload.title,
            starts_on=payload.starts_on.isoformat(),
            timezone_name=payload.timezone,
            source_bundle_json=normalize_source_review_bundle(payload.source_items),
            schedule=payload.computed_schedule(),
        )
        plan = db.workspace_store.get_source_review_plan(plan_id)
        if plan is None:
            raise CharactersRAGDBError("Created source review plan could not be loaded")
        return _serialize_source_review_plan(plan)
    except CharactersRAGDBError as exc:
        raise _map_source_review_db_error(
            exc,
            default_detail="Failed to create source review plan",
        ) from exc


@router.get(
    "/source-review-plans",
    response_model=SourceReviewPlanListResponse,
    dependencies=[Depends(check_rate_limit)],
)
def list_source_review_plans(
    limit: int = Query(50, ge=1),
    offset: int = Query(0, ge=0),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    _current_user: User = Depends(get_request_user),
) -> SourceReviewPlanListResponse:
    """List active source-grounded review plans for the current user."""
    try:
        plans, total = db.workspace_store.list_source_review_plans(limit=min(limit, 100), offset=offset)
        return SourceReviewPlanListResponse(
            items=[_serialize_source_review_plan(plan) for plan in plans],
            total=total,
        )
    except CharactersRAGDBError as exc:
        raise _map_source_review_db_error(
            exc,
            default_detail="Failed to list source review plans",
        ) from exc


@router.get(
    "/source-review-plans/due",
    response_model=SourceReviewDueListResponse,
    dependencies=[Depends(check_rate_limit)],
)
def list_due_source_review_occurrences(
    limit: int = Query(50, ge=1),
    offset: int = Query(0, ge=0),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    _current_user: User = Depends(get_request_user),
) -> SourceReviewDueListResponse:
    """List due source-review occurrences with bounded source summaries."""
    now = _source_review_now_utc()
    now_iso = now.isoformat().replace("+00:00", "Z")
    try:
        occurrences, total = db.workspace_store.list_due_source_review_occurrences(
            now_utc=now_iso,
            limit=min(limit, 100),
            offset=offset,
        )
        return SourceReviewDueListResponse(
            items=[
                _serialize_source_review_occurrence(
                    occurrence,
                    include_launch_state=False,
                )
                for occurrence in occurrences
            ],
            total=total,
            now=now,
        )
    except CharactersRAGDBError as exc:
        raise _map_source_review_db_error(
            exc,
            default_detail="Failed to list due source reviews",
        ) from exc


def _source_review_occurrence_action(
    *,
    db: CharactersRAGDB,
    occurrence_id: int,
    action: str,
) -> SourceReviewOccurrenceActionResponse:
    """Apply one occurrence lifecycle action and serialize its result."""
    try:
        if action == "start":
            occurrence = db.workspace_store.start_source_review_occurrence(occurrence_id)
        elif action == "complete":
            occurrence = db.workspace_store.complete_source_review_occurrence(occurrence_id)
        else:
            occurrence = db.workspace_store.skip_source_review_occurrence(occurrence_id)
        return _serialize_source_review_occurrence(occurrence)
    except (CharactersRAGDBError, NotFoundError) as exc:
        raise _map_source_review_db_error(
            exc,
            default_detail=f"Failed to {action} source review occurrence",
        ) from exc


@router.post(
    "/source-review-plans/occurrences/{occurrence_id}/start",
    response_model=SourceReviewOccurrenceActionResponse,
    dependencies=[Depends(check_rate_limit)],
)
def start_source_review_occurrence(
    occurrence_id: int,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    _current_user: User = Depends(get_request_user),
) -> SourceReviewOccurrenceActionResponse:
    """Start or resume one source-review occurrence."""
    return _source_review_occurrence_action(
        db=db,
        occurrence_id=occurrence_id,
        action="start",
    )


@router.post(
    "/source-review-plans/occurrences/{occurrence_id}/complete",
    response_model=SourceReviewOccurrenceActionResponse,
    dependencies=[Depends(check_rate_limit)],
)
def complete_source_review_occurrence(
    occurrence_id: int,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    _current_user: User = Depends(get_request_user),
) -> SourceReviewOccurrenceActionResponse:
    """Complete one in-progress source-review occurrence."""
    return _source_review_occurrence_action(
        db=db,
        occurrence_id=occurrence_id,
        action="complete",
    )


@router.post(
    "/source-review-plans/occurrences/{occurrence_id}/skip",
    response_model=SourceReviewOccurrenceActionResponse,
    dependencies=[Depends(check_rate_limit)],
)
def skip_source_review_occurrence(
    occurrence_id: int,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    _current_user: User = Depends(get_request_user),
) -> SourceReviewOccurrenceActionResponse:
    """Skip one pending or in-progress source-review occurrence."""
    return _source_review_occurrence_action(
        db=db,
        occurrence_id=occurrence_id,
        action="skip",
    )


@router.delete(
    "/source-review-plans/{plan_id}",
    response_model=SourceReviewPlanDeleteResponse,
    dependencies=[Depends(check_rate_limit)],
)
def delete_source_review_plan(
    plan_id: int,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    _current_user: User = Depends(get_request_user),
) -> SourceReviewPlanDeleteResponse:
    """Soft-delete a source-review plan and its active occurrences."""
    try:
        return SourceReviewPlanDeleteResponse(
            deleted=db.workspace_store.soft_delete_source_review_plan(plan_id)
        )
    except (CharactersRAGDBError, NotFoundError) as exc:
        raise _map_source_review_db_error(
            exc,
            default_detail="Failed to delete source review plan",
        ) from exc


@router.get(
    "/study-packs/media/{media_id}/sections",
    response_model=StudyPackMediaSectionPreview,
    dependencies=[Depends(check_rate_limit)],
)
def preview_study_pack_media_sections(
    media_id: int,
    media_db: MediaDbSession = Depends(get_media_db_for_user),
    current_user: User = Depends(get_request_user),
    request_scope: ScopeContext | None = Depends(get_scope),
) -> StudyPackMediaSectionPreview:
    """Show the saved source's chapter and section boundaries without returning its body."""
    try:
        # A preview must use the same media visibility as the queued owner job.
        with scoped_context(
            user_id=current_user.id,
            is_admin=False,
            session_role=request_scope.session_role if request_scope else None,
        ):
            resolver = StudySourceResolver(media_db=media_db, expand_whole_media=True)
            (item,) = resolver.resolve([{"source_type": "media", "source_id": str(media_id)}]).items
        limit = _max_evidence_chars_per_source()
        revision, sections = plan_media_sections(item.evidence_text, limit)
    except ValueError as exc:
        missing = str(exc).endswith(" not found")
        raise HTTPException(status_code=404 if missing else 422, detail=str(exc)) from exc

    return StudyPackMediaSectionPreview(
        revision=revision,
        max_generation_passes=MAX_STUDY_PACK_PASSES,
        pass_chars=limit,
        sections=[
            StudyPackMediaSection(
                index=index,
                title=section.title,
                character_count=section.end - section.start,
                generation_passes=sum(1 for _ in section_passages(item.evidence_text, section, limit)),
            )
            for index, section in enumerate(sections)
        ],
    )


@router.post("/study-packs/jobs", response_model=StudyPackJobAcceptedResponse, status_code=202)
def create_study_pack_job(
    payload: StudyPackCreateJobRequest,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
    jm: JobManager = Depends(get_job_manager),
) -> StudyPackJobAcceptedResponse:
    try:
        _ensure_workspace_exists(db, payload.workspace_id)
        job = jm.create_job(
            domain=STUDY_PACKS_DOMAIN,
            queue=study_pack_jobs_queue(),
            job_type=STUDY_PACKS_JOB_TYPE,
            payload=build_study_pack_job_payload(payload),
            owner_user_id=str(current_user.id),
            priority=5,
            max_retries=2,
        )
        return StudyPackJobAcceptedResponse(job=_serialize_study_pack_job(job))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/study-packs/jobs", response_model=StudyPackJobListResponse)
def list_study_pack_jobs(
    status: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0, le=MAX_STUDY_PACK_JOBS_OFFSET),
    current_user: User = Depends(get_request_user),
    principal: AuthPrincipal = Depends(get_auth_principal),
    jm: JobManager = Depends(get_job_manager),
) -> StudyPackJobListResponse:
    fetch_limit = limit + offset
    jobs = jm.list_jobs(
        domain=STUDY_PACKS_DOMAIN,
        queue=study_pack_jobs_queue(),
        status=status,
        owner_user_id=str(current_user.id),
        job_type=STUDY_PACKS_JOB_TYPE,
        limit=fetch_limit,
        sort_by="created_at",
        sort_order="desc",
    )
    visible_jobs: list[dict[str, Any]] = []
    for job in jobs:
        _ensure_study_pack_job_access(job, current_user=current_user, principal=principal)
        visible_jobs.append(_serialize_study_pack_job(job))
    paged_jobs = visible_jobs[offset:offset + limit]
    total = jm.count_jobs(
        domain=STUDY_PACKS_DOMAIN,
        queue=study_pack_jobs_queue(),
        status=status,
        owner_user_id=str(current_user.id),
        job_type=STUDY_PACKS_JOB_TYPE,
    )
    pagination = build_offset_pagination_meta(
        limit=limit,
        offset=offset,
        total=total,
        count=len(paged_jobs),
    )
    return StudyPackJobListResponse(jobs=paged_jobs, total=total, pagination=pagination)


@router.get("/study-packs/jobs/{job_id}", response_model=StudyPackJobStatusResponse)
async def get_study_pack_job_status(
    job_id: int,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
    principal: AuthPrincipal = Depends(get_auth_principal),
    jm: JobManager = Depends(get_job_manager),
) -> StudyPackJobStatusResponse:
    job = jm.get_job(job_id)
    if not job or str(job.get("domain") or "").strip().lower() != STUDY_PACKS_DOMAIN:
        raise HTTPException(status_code=404, detail="Study-pack job not found")
    _ensure_study_pack_job_access(job, current_user=current_user, principal=principal)

    study_pack = None
    raw_status = str(job.get("status") or "").strip().lower()
    if raw_status == "completed":
        study_pack_db = await _study_pack_db_for_job(
            job,
            request_db=db,
            current_user=current_user,
            principal=principal,
        )
        study_pack = _study_pack_from_job_result(study_pack_db, job)
    error = _public_study_pack_job_error(job)
    return StudyPackJobStatusResponse(
        job=_serialize_study_pack_job(job),
        study_pack=study_pack,
        error=error,
    )


@router.get(
    "/study-packs/decks/{deck_id}/cards",
    response_model=StudyPackDeckCardsResponse,
    dependencies=[Depends(check_rate_limit)],
)
def browse_study_pack_deck_cards(
    deck_id: int,
    chapter_id: str | None = Query(None, pattern=CHAPTER_ID_PATTERN),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> StudyPackDeckCardsResponse:
    try:
        deck = db.flashcard_store.get_deck(deck_id)
        if deck is None or deck["deleted"]:
            raise HTTPException(status_code=404, detail="Deck not found")
        page = browse_deck_cards(db, deck_id, chapter_id=chapter_id, limit=limit, offset=offset)
        return StudyPackDeckCardsResponse(
            **page,
            count=len(page["items"]),
            pagination=build_offset_pagination_meta(
                total=page["total"], limit=limit, offset=offset, count=len(page["items"]),
            ),
        )
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to browse the deck's cards") from exc


@router.get("/study-packs", response_model=StudyPackListResponse)
def list_study_packs(
    workspace_id: Optional[str] = None,
    include_workspace_items: bool = True,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> StudyPackListResponse:
    try:
        rows = db.flashcard_store.list_study_packs(
            workspace_id=workspace_id,
            include_workspace_items=include_workspace_items,
            limit=limit,
            offset=offset,
        )
        total = db.flashcard_store.count_study_packs(
            workspace_id=workspace_id,
            include_workspace_items=include_workspace_items,
        )
        items = [_serialize_study_pack(row) for row in rows]
        return StudyPackListResponse(
            items=items,
            count=len(items),
            total=total,
            pagination=build_offset_pagination_meta(
                total=total,
                limit=limit,
                offset=offset,
                count=len(items),
            ),
        )
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to list study packs") from exc


@router.get("/study-packs/{pack_id}", response_model=StudyPackSummaryResponse)
def get_study_pack_detail(
    pack_id: int,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
):
    pack = db.flashcard_store.get_study_pack(pack_id)
    if not pack:
        raise HTTPException(status_code=404, detail="Study pack not found")
    return _serialize_study_pack(pack)


@router.delete("/study-packs/{pack_id}", response_model=StudyPackDeleteResponse)
def delete_study_pack(
    pack_id: int,
    expected_version: Optional[int] = Query(None, ge=1),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> StudyPackDeleteResponse:
    try:
        deleted = db.flashcard_store.soft_delete_study_pack(pack_id, expected_version=expected_version)
        if not deleted:
            raise HTTPException(status_code=404, detail="Study pack not found")
        return StudyPackDeleteResponse(deleted=True)
    except ConflictError as exc:
        raise map_db_error_to_http(exc) from exc
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to delete study pack") from exc


@router.post("/study-packs/{pack_id}/regenerate", response_model=StudyPackJobAcceptedResponse, status_code=202)
def regenerate_study_pack(
    pack_id: int,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    current_user: User = Depends(get_request_user),
    jm: JobManager = Depends(get_job_manager),
) -> StudyPackJobAcceptedResponse:
    pack = db.flashcard_store.get_study_pack(pack_id)
    if not pack:
        raise HTTPException(status_code=404, detail="Study pack not found")

    source_items = extract_study_pack_source_items(pack.get("source_bundle_json"))
    if not source_items:
        raise HTTPException(status_code=400, detail="Study pack source bundle is empty")

    request = StudyPackCreateJobRequest.model_validate(
        {
            "title": pack.get("title"),
            "workspace_id": pack.get("workspace_id"),
            "deck_mode": "new",
            "source_items": source_items,
        }
    )
    try:
        job = jm.create_job(
            domain=STUDY_PACKS_DOMAIN,
            queue=study_pack_jobs_queue(),
            job_type=STUDY_PACKS_JOB_TYPE,
            payload=build_study_pack_job_payload(
                request,
                regenerate_from_pack_id=pack_id,
                expected_version=int(pack["version"]) if pack.get("version") is not None else None,
            ),
            owner_user_id=str(current_user.id),
            priority=5,
            max_retries=2,
        )
    except ValueError as exc:
        logger.warning("Study-pack regeneration payload rejected for pack {}: {}", pack_id, exc)
        raise HTTPException(
            status_code=400,
            detail="Study pack regeneration payload is too large to enqueue.",
        ) from exc
    return StudyPackJobAcceptedResponse(job=_serialize_study_pack_job(job))


@router.get("/{card_uuid}/assistant", response_model=StudyAssistantContextResponse)
def get_flashcard_assistant(
    card_uuid: str,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
):
    try:
        _fetch_flashcard_or_404(card_uuid, db)
        context = _study_assistant.build_flashcard_assistant_context(db, card_uuid)
        return {
            "thread": context["thread"],
            "messages": context["history"],
            "context_snapshot": _build_assistant_context_snapshot(context),
            "available_actions": context["available_actions"],
            "citations": context.get("citations") or [],
            "primary_citation": context.get("primary_citation"),
            "deep_dive_target": context.get("deep_dive_target"),
            "study_pack": context.get("study_pack"),
        }
    except HTTPException:
        raise
    except ConflictError as exc:
        raise map_db_error_to_http(
            exc,
            conflict_status_code=status.HTTP_404_NOT_FOUND,
        ) from exc
    except (InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to fetch study assistant context") from exc


@router.post(
    "/{card_uuid}/assistant/respond",
    response_model=StudyAssistantRespondResponse,
)
async def respond_flashcard_assistant(
    card_uuid: str,
    payload: StudyAssistantRespondRequest,
    own_key: Any = Depends(study_assistant_own_key),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    guidance: str | None = Depends(get_study_assistant_guidance),
):
    try:
        _fetch_flashcard_or_404(card_uuid, db)
        context = _study_assistant.build_flashcard_assistant_context(db, card_uuid)
        thread = context["thread"]
        if payload.expected_thread_version is not None and int(thread["version"]) != int(payload.expected_thread_version):
            raise HTTPException(status_code=409, detail="Study assistant thread version mismatch")

        user_content = str(payload.message or "").strip() or _default_study_assistant_message(payload.action, context)
        reply = await _study_assistant.generate_study_assistant_reply(
            action=payload.action,
            context=context,
            message=user_content,
            provider=payload.provider,
            model=payload.model,
            guidance=guidance,
            provider_credentials=own_key,
        )
        return db.append_study_assistant_turn(
            thread_id=int(thread["id"]),
            action=payload.action,
            input_modality=payload.input_modality,
            user_content=user_content,
            context_snapshot=_build_assistant_context_snapshot(context),
            provider=payload.provider,
            model=payload.model,
            expected_thread_version=payload.expected_thread_version,
            reply=reply,
        )
    except HTTPException:
        raise
    except ChatConfigurationError:
        raise HTTPException(
            status_code=400,
            detail="No usable chat provider and model are configured. Configure them or ask your server administrator.",
        ) from None
    except ChatAuthenticationError:
        raise HTTPException(
            status_code=400,
            detail="The chat provider rejected its credentials. Check provider settings or ask your server administrator.",
        ) from None
    except ChatBadRequestError:
        raise HTTPException(
            status_code=400,
            detail="The chat provider rejected the request. Check the selected provider and model.",
        ) from None
    except ChatRateLimitError:
        raise HTTPException(
            status_code=429,
            detail="The chat provider is rate limited. Try again shortly.",
        ) from None
    except ChatAPIError:
        raise HTTPException(
            status_code=502,
            detail="The chat provider could not complete the study response. Try again shortly.",
        ) from None
    except ConflictError as exc:
        raise map_db_error_to_http(
            exc,
            conflict_detail="Study assistant thread version mismatch",
        ) from exc
    except (InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to generate study assistant response") from exc
    except _FLASHCARDS_NONCRITICAL_EXCEPTIONS as exc:
        logger.error(f"Unexpected flashcard assistant failure: {exc}")
        raise HTTPException(status_code=500, detail="Failed to generate study assistant response") from exc


@router.post(
    "/generate",
    response_model=FlashcardGenerateResponse,
    dependencies=[Depends(check_rate_limit)],
)
async def generate_flashcards(
    payload: FlashcardGenerateRequest,
    current_user: User = Depends(get_request_user),
) -> FlashcardGenerateResponse:
    """Generate flashcards from free text using the workflows flashcard_generate adapter.

    Args:
        payload: Source text and generation options.
        current_user: Authenticated caller. Generation is not scoped per user,
            but it spends the operator's configured LLM provider credits, so it
            must not be reachable anonymously. Every other route on this router
            already resolves a user.

    Returns:
        The generated cards.
    """
    try:
        provider = _resolve_flashcard_generation_provider(payload.provider)
        own_key = await enforce_llm_quota_on_own_key(
            getattr(current_user, "id", None),
            provider,
            model=payload.model,
        )
        adapter_context: dict[str, Any] = {}
        if own_key is not None:
            adapter_context["provider_credentials"] = own_key
        result = await _content.run_flashcard_generate_adapter(
            {
                "text": payload.text,
                "num_cards": int(payload.num_cards or 10),
                "card_type": payload.card_type or "basic",
                "card_plan": _get_flashcard_generation_plan(payload) if payload.card_plan is not None else None,
                "difficulty": payload.difficulty,
                "focus_topics": payload.focus_topics,
                "provider": provider,
                "model": payload.model,
            },
            adapter_context,
        )

        if isinstance(result, dict) and result.get("__status__") == "cancelled":
            raise HTTPException(status_code=499, detail="Generation cancelled")

        error = result.get("error") if isinstance(result, dict) else None
        raw_flashcards = result.get("flashcards") if isinstance(result, dict) else []
        if error:
            if error == "duplicate_flashcards":
                raise HTTPException(status_code=422, detail=error)
            if is_test_mode() and _should_return_test_mode_flashcards(error):
                raw_flashcards = _build_test_mode_flashcards(payload)
            else:
                raise HTTPException(status_code=400, detail=str(error))

        try:
            generated_cards = _normalize_generated_flashcards(raw_flashcards, payload)
        except FlashcardGenerationPlanError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not generated_cards:
            raise HTTPException(
                status_code=422,
                detail="Flashcard generation returned no usable cards",
            )

        claim_verification = await _artifact_verification.verify_generated_artifact_against_sources(
            artifact_type="flashcards",
            units=build_flashcard_verification_units(generated_cards),
            source_documents=[
                Document(
                    id="flashcards-source",
                    content=payload.text,
                    metadata={"title": "Flashcard generation source"},
                )
            ],
            generation_provider=provider,
            generation_model=payload.model,
            verification_provider=payload.claims_verification_provider,
            verification_model=payload.claims_verification_model,
        )
        claim_verification_payload = claim_verification.to_dict()
        if claim_verification.verdict != "grounded":
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "claim_verification_failed",
                    "claimVerification": claim_verification_payload,
                },
            )

        return {
            "flashcards": generated_cards,
            "count": len(generated_cards),
            "claim_verification": claim_verification_payload,
        }
    except HTTPException:
        raise
    except _FLASHCARDS_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"Flashcard generation failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate flashcards") from e


class _FlashcardDownload(StreamingResponse):
    """Close the completed export on exhaustion, disconnect, or a failed ASGI send."""

    def __init__(self, output: BinaryIO, media_type: str, filename: str):
        self.output = output
        super().__init__(
            iter(lambda: output.read(64 * 1024), b""), media_type=media_type,
            headers={"Content-Disposition": f"attachment; filename={filename}"},
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.output.close()


@router.get(
    "/export",
    response_class=StreamingResponse,
    responses={
        200: {
            "description": "Flashcard export download.",
            "content": {
                "application/apkg": {},
                "application/json; charset=utf-8": {},
                "text/csv; charset=utf-8": {},
                "text/tab-separated-values; charset=utf-8": {},
            },
        },
    },
)
def export_flashcards(
    deck_id: Optional[int] = None,
    workspace_id: Optional[str] = None,
    include_workspace_items: bool = False,
    tag: Optional[str] = None,
    q: Optional[str] = None,
    export_format: Optional[str] = Query("csv", alias="format", pattern="^(csv|apkg|json)$"),
    include_reverse: Optional[bool] = False,
    delimiter: Optional[str] = Query('\t', description="CSV/TSV delimiter; default tab"),
    include_header: Optional[bool] = Query(False, description="Include header row for CSV/TSV"),
    extended_header: Optional[bool] = Query(False, description="Include Extra and Reverse columns"),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user)
):
    def asset_loader(asset_uuid: str) -> dict[str, Any]:
        asset = db.flashcard_store.get_flashcard_asset(asset_uuid)
        if not asset:
            raise ValueError(f"Managed flashcard asset not found: {asset_uuid}")
        content = db.flashcard_store.get_flashcard_asset_content(asset_uuid)
        if content is None:
            raise ValueError(f"Managed flashcard asset content missing: {asset_uuid}")
        return {
            "content": content,
            "mime_type": asset.get("mime_type"),
            "original_filename": asset.get("original_filename"),
        }

    try:
        # Prepare the entire snapshot on this sync worker. A slow or disconnected
        # reader then owns only the completed spool, and a late DB error is still HTTP 500.
        with contextlib.ExitStack() as files:
            output = files.enter_context(SpooledTemporaryFile(max_size=1024 * 1024))
            with chacha_operation(independent=True), contextlib.closing(db.flashcard_store.iter_flashcard_export_pages(
                deck_id=deck_id, workspace_id=workspace_id, include_workspace_items=include_workspace_items,
                tag=tag, q=q,
            )) as pages:
                if export_format == "apkg":
                    write_apkg_from_rows(
                        output, chain.from_iterable(pages), include_reverse=bool(include_reverse),
                        asset_loader=asset_loader, max_total_media_bytes=_get_flashcards_apkg_max_media_bytes(),
                    )
                    media_type, filename = "application/apkg", "flashcards.apkg"
                elif export_format == "json":
                    output.writelines(json_chunks(pages))
                    media_type, filename = "application/json; charset=utf-8", "flashcards.json"
                else:
                    dlm = delimiter or "\t"
                    output.writelines(csv_chunks(pages, dlm, bool(include_header), bool(extended_header)))
                    if dlm == "\t":
                        media_type, filename = "text/tab-separated-values; charset=utf-8", "flashcards.tsv"
                    else:
                        media_type, filename = "text/csv; charset=utf-8", "flashcards.csv"
            output.seek(0)
            response = _FlashcardDownload(output, media_type, filename)
            files.pop_all()  # The response now closes the file even when sending fails.
            return response
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to export flashcards") from exc


@router.post("/templates", response_model=FlashcardTemplate)
def create_flashcard_template(
    payload: FlashcardTemplateCreate,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> FlashcardTemplate:
    """Create a reusable flashcard authoring template for the current user."""

    try:
        template_id = db.flashcard_store.add_flashcard_template(**payload.model_dump())
        return _fetch_flashcard_template_or_404(template_id, db)
    except ConflictError as e:
        raise map_db_error_to_http(e) from e
    except (InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(
            exc,
            default_detail="Failed to create flashcard template",
        ) from exc


@router.get("/templates", response_model=FlashcardTemplateListResponse)
def list_flashcard_templates(
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
) -> FlashcardTemplateListResponse:
    """List flashcard authoring templates for the current user."""

    try:
        items = db.flashcard_store.list_flashcard_templates(limit=limit, offset=offset)
        total = db.flashcard_store.count_flashcard_templates()
        return FlashcardTemplateListResponse(
            items=items,
            count=len(items),
            total=total,
            pagination=build_offset_pagination_meta(
                total=total,
                limit=limit,
                offset=offset,
                count=len(items),
            ),
        )
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(
            exc,
            default_detail="Failed to list flashcard templates",
        ) from exc


@router.get("/templates/{template_id}", response_model=FlashcardTemplate)
def get_flashcard_template(
    template_id: int,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> FlashcardTemplate:
    """Fetch a single flashcard authoring template by ID."""

    try:
        return _fetch_flashcard_template_or_404(template_id, db)
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(
            exc,
            default_detail="Failed to get flashcard template",
        ) from exc


@router.patch("/templates/{template_id}", response_model=FlashcardTemplate)
def update_flashcard_template(
    template_id: int,
    payload: FlashcardTemplateUpdate,
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> FlashcardTemplate:
    """Update a flashcard authoring template using optimistic locking when provided."""

    data: dict[str, Any] = {}
    expected_version: Optional[int] = None
    try:
        data = payload.model_dump(exclude_unset=True)
        expected_version = data.pop("expected_version", None)
        ok = db.flashcard_store.update_flashcard_template(template_id, data, expected_version)
        if not ok:
            raise HTTPException(status_code=404, detail="Flashcard template not found or not updated")
        return _fetch_flashcard_template_or_404(template_id, db)
    except ConflictError as e:
        raise map_db_error_to_http(e) from e
    except (InputError, CharactersRAGDBError) as exc:
        raise map_db_error_to_http(
            exc,
            default_detail="Failed to update flashcard template",
        ) from exc


@router.delete("/templates/{template_id}")
def delete_flashcard_template(
    template_id: int,
    expected_version: int = Query(..., ge=1),
    db: CharactersRAGDB = Depends(get_chacha_db_for_user),
) -> dict[str, bool]:
    """Soft-delete a flashcard authoring template using optimistic locking."""

    try:
        ok = db.flashcard_store.soft_delete_flashcard_template(template_id, expected_version)
        if not ok:
            raise HTTPException(status_code=404, detail="Flashcard template not found or already deleted")
        return {"deleted": True}
    except ConflictError as e:
        raise map_db_error_to_http(e) from e
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(
            exc,
            default_detail="Failed to delete flashcard template",
        ) from exc


@router.get("/{card_uuid}", response_model=Flashcard)
def get_flashcard_alias(card_uuid: str, db: CharactersRAGDB = Depends(get_chacha_db_for_user)):
    try:
        return _fetch_flashcard_or_404(card_uuid, db)
    except CharactersRAGDBError as exc:
        raise map_db_error_to_http(exc, default_detail="Failed to get flashcard") from exc
