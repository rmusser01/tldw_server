"""
Unified RAG API Endpoint

This is the new, simplified RAG API that uses the unified pipeline.
All features are accessible through explicit parameters.
"""

import asyncio
import json
import os
import time
from collections.abc import Mapping
from contextlib import ExitStack
from typing import Any, NoReturn, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, Response, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from loguru import logger

import tldw_Server_API.app.core.AuthNZ.orgs_teams as orgs_teams
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    RequirePermission,
    TokenScopeGuard,
    User,
    check_rate_limit,
    get_auth_principal,
    get_request_user,
    rbac_rate_limit,
    require_expected_user,
)
from tldw_Server_API.app.api.v1.API_Deps.billing_deps import require_within_limit
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import (
    get_chacha_db_for_user,
)
from tldw_Server_API.app.api.v1.API_Deps.Collections_DB_Deps import get_collections_db_for_user

# Dependencies
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import (
    get_media_db_for_user,
)
from tldw_Server_API.app.api.v1.API_Deps.Prompts_DB_Deps import get_prompts_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.usage_quota_deps import (
    enforce_llm_quota,
    enforce_rag_query_quota,
    require_rag_query_quota,
)

# Schemas
from tldw_Server_API.app.api.v1.schemas.rag_schemas_unified import (
    ImplicitFeedbackEvent,
    KnowledgeSourceHealthResponse,
    UnifiedBatchRequest,
    UnifiedBatchResponse,
    UnifiedRAGRequest,
    UnifiedRAGResponse,
)
from tldw_Server_API.app.core.AuthNZ.permissions import MEDIA_READ
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Chat.Chat_Deps import ChatAPIError
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.Prompts_DB import PromptsDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.exceptions import raise_detached_error
from tldw_Server_API.app.core.Logging.log_context import ensure_request_id
from tldw_Server_API.app.core.Provider_Credentials.byok_helpers import (
    derive_trusted_credential_scope,
    is_trusted_base_url_principal,
)
from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import (
    ByokResolutionError,
)
from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import (
    capture_provider_override_call_snapshot,
)
from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
    ProviderCredentialRuntime,
    reject_provider_call_credentials,
)
from tldw_Server_API.app.core.RAG.exceptions import RAGDatabaseError
from tldw_Server_API.app.core.RAG.rag_service import transport as rag_transport
from tldw_Server_API.app.core.RAG.rag_service.agentic_chunker import (
    AgenticConfig,
)
from tldw_Server_API.app.core.RAG.rag_service.agentic_execution import (
    build_agentic_execution_context,
)
from tldw_Server_API.app.core.RAG.rag_service.generation import generate_streaming_response
from tldw_Server_API.app.core.RAG.rag_service.request_bundle import (
    ResolvedRequestBundle,
    build_request_bundle,
)
from tldw_Server_API.app.core.RAG.rag_service.request_resolution import (
    ResolvedRAGRequest,
    resolve_rag_request,
)
from tldw_Server_API.app.core.RAG.rag_service.retrieval_plan import (
    RetrievalPlan,
    build_retrieval_plan,
)
from tldw_Server_API.app.core.RAG.rag_service.runtime_provider_call import (
    close_provider_stream,
)
from tldw_Server_API.app.core.RAG.rag_service.source_health import build_source_health_entries
from tldw_Server_API.app.core.RAG.rag_service.streaming_executor import (
    classify_rag_provider_error,
    rag_internal_error_event,
    rag_provider_error_event,
)

# Unified Pipeline
from tldw_Server_API.app.core.RAG.rag_service.unified_pipeline import (
    UnifiedSearchResult,  # noqa: F401 - compatibility export for endpoint adapters
    advanced_search,
    simple_search,
)

_BATCH_ROUND2_DEFAULT_FIELDS = {
    "enable_suggestions",
    "enable_structured_response",
    "enable_image_search",
    "enable_video_search",
}

_READY_MEDIA_COLLECTION_STATUSES = frozenset({"completed", "skipped_existing"})
_EMPTY_MEDIA_SCOPE_SENTINEL = -1
_RAG_STREAM_DIAGNOSTIC_KEYS = frozenset({"error", "errors", "exception", "traceback", "stack"})
_PUBLIC_RAG_STREAM_DIAGNOSTIC = "RAG processing diagnostic omitted"
_RAG_PROVIDER_FAILURES = (ByokResolutionError, ChatAPIError)


_trusted_credential_runtime_scope = derive_trusted_credential_scope


def _log_rag_search_request(
    request: Request,
    route: str,
    query: str,
    started: float,
    count: int | None,
) -> None:
    """Log only bounded request metrics, including on failed searches."""
    logger.info(
        "RAG route={} request_id={} query_len={} elapsed_ms={:.1f} count={}",
        route, ensure_request_id(request), len(query), (time.perf_counter() - started) * 1000,
        count if count is not None else "failed",
    )


_PUBLIC_SEARCH_ERRORS = frozenset({
    "answer_generation_failed", "document_retrieval_failed", "hard_citations_failed",
    "media_db_fallback_failed", "nli_verification_failed", "numeric_fidelity_check_failed",
    "pipeline_failed", "query_classification_failed",
})


def _public_search_response(result: Any) -> UnifiedRAGResponse:
    """Keep partial results but omit free-form diagnostics from failed stages."""
    mapped = _response_mapping.rag_result_from_unified_search_result(result)
    if mapped.errors:
        mapped.errors = [
            code if isinstance(code, str) and code in _PUBLIC_SEARCH_ERRORS else _PUBLIC_RAG_STREAM_DIAGNOSTIC
            for code in mapped.errors
        ]
        # Providers may embed private text even in timing keys. Keep the evidence
        # provenance needed for attribution and trust classification on partial runs.
        mapped.timings = {}
        # The mapper promotes stage metadata to top-level response fields.
        mapped.retrieval_metrics = None
        mapped.query_classification = None
        mapped.research_summary = None
        mapped.faithfulness = None
        mapped.verification_report = None
        mapped.suggestions = None
        mapped.images = None
        mapped.videos = None
        mapped.reformulated_query = None
        mapped.metadata = {
            key: _sanitize_rag_stream_value(value)
            for key, value in mapped.metadata.items()
            if key in {"source_status", "derived_from_document_ids", "strategy", "web_fallback_used", "web_fallback"}
        }
    elif isinstance(mapped.metadata, dict):
        mapped.metadata = _sanitize_rag_stream_value(mapped.metadata)
    return _response_mapping.rag_result_to_response(mapped)


def _raise_search_http_error(exc: HTTPException) -> NoReturn:
    """Preserve client refusals and status codes without passing on upstream server details."""
    if exc.status_code < 500:
        raise exc
    if classify_rag_provider_error(exc) is not None:
        raise_detached_error(_rag_provider_http_exception(exc))
    raise_detached_error(HTTPException(
        status_code=exc.status_code,
        detail="Search failed due to an internal error.",
    ))


def _build_credential_runtime(
    request: Request,
    current_user: Optional[User],
) -> ProviderCredentialRuntime:
    """Create one request-owned provider credential runtime."""
    user_id, team_ids, org_ids, trusted_base_url_override = _trusted_credential_runtime_scope(request, current_user)

    return _build_credential_runtime_for_scope(
        user_id=user_id,
        team_ids=team_ids,
        org_ids=org_ids,
        trusted_base_url_override=trusted_base_url_override,
    )


def _build_credential_runtime_for_scope(
    *,
    user_id: int | None,
    team_ids: list[int],
    org_ids: list[int],
    trusted_base_url_override: bool,
) -> ProviderCredentialRuntime:
    """Create a provider runtime from an already trusted execution scope."""

    return _provider_credential_runtime.ProviderCredentialRuntime(
        user_id=user_id,
        team_ids=team_ids,
        org_ids=org_ids,
        trusted_base_url_override=trusted_base_url_override,
        override_snapshot_resolver=capture_provider_override_call_snapshot,
    )


def _rag_provider_http_exception(exc: BaseException) -> HTTPException:
    """Map typed provider failures to a bounded downstream HTTP response."""
    classified = classify_rag_provider_error(exc)
    if classified is None:
        classified = (
            "provider_configuration_invalid",
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "The selected provider configuration is invalid.",
        )
    code, status_code, message = classified
    return HTTPException(
        status_code=status_code,
        detail={"error_code": code, "message": message},
    )


# Request settings whose stage makes an LLM call besides the answer, on a provider the boundary cannot
# name before the pipeline runs (its own field, a config default or "openai"). TASK-13956.
_RAG_OTHER_LLM_STAGES = (
    "enable_query_classification", "enable_research_loop", "enable_document_grading",
    "enable_fast_hallucination_check", "enable_utility_grading", "enable_claims", "enable_post_verification",
    "enable_multi_turn_synthesis", "enable_suggestions", "enable_faithfulness_eval", "enable_evidence_accumulation",
    "enable_evidence_chains",
)
# Every other switch of the RAG request schemas makes no LLM call of its own, or makes it only inside a listed
# stage; test_rag_agentic_api.py's _NO_OTHER_LLM_CALL declares each one (TASK-15427).
# Of those, the stages that run only after the answer; /search/stream's retrieval step generates nothing (TASK-15482),
# so it never runs them. The rest run there (claims in the streamer, the others in retrieval); a test pins both sets.
_RAG_STREAM_SKIPPED_LLM_STAGES = frozenset({
    "enable_fast_hallucination_check", "enable_utility_grading", "enable_post_verification",
    "enable_multi_turn_synthesis", "enable_suggestions", "enable_faithfulness_eval",
})


def _rag_llm_providers(settings: Mapping[str, Any], *, stream: bool = False) -> list[str | None]:
    """The provider of each LLM call a RAG request makes, for ``enforce_llm_quota`` (TASK-13956).

    The answer's provider, as the generator resolves it, and the reformulation's when a chat history
    is reformulated, both canonical (TASK-15427). Any other LLM stage adds None, so an over-limit user
    is refused as before. ``stream`` leaves out the stages the stream does not run (TASK-15488).
    """
    # ponytail: a stage this list misses is still checked at its own call (refused there, never counted).
    from tldw_Server_API.app.core.config import load_and_log_configs
    from tldw_Server_API.app.core.LLM_Calls.provider_identity import canonical_provider_name
    from tldw_Server_API.app.core.RAG.rag_service.generation_defaults import resolve_generation_defaults

    named = settings.get("generation_provider")
    providers: list[str | None] = [
        resolve_generation_defaults(load_and_log_configs() or {}, named, settings.get("generation_model"))[0]
    ]
    if settings.get("chat_history") and settings.get("enable_query_reformulation", True):
        providers.append(canonical_provider_name(settings.get("classifier_provider") or named or "openai"))
    if (
        str(settings.get("strategy") or "standard") != "standard"
        or settings.get("search_depth_mode") == "quality"
        or (settings.get("enable_reranking", True) and settings.get("reranking_strategy") in {"llm_scoring", "two_tier"})
        or any(
            settings.get(flag)
            for flag in _RAG_OTHER_LLM_STAGES
            if not (stream and flag in _RAG_STREAM_SKIPPED_LLM_STAGES)
        )
    ):
        providers.append(None)
    return providers


def _resolved_rag_settings(request: Any, current_user: Any, allowed_fields: set[str] | None = None) -> dict[str, Any]:
    """The request as the pipeline runs it (a ``rag_profile``'s and the server's search defaults applied).

    For the quota check of a route that resolves its request only after the check (TASK-13956).
    """
    return resolve_rag_request(
        request,
        current_user=current_user,
        single_user_id_resolver=DatabasePaths.get_single_user_id,
        search_agent_setting_fn=_search_agent_setting,
        search_agent_allowed_fields=allowed_fields,
    ).payload


def _copy_rag_request_with_updates(
    request: UnifiedRAGRequest,
    updates: dict[str, Any],
) -> UnifiedRAGRequest:
    """Return a copy of a RAG request using the active Pydantic compatibility API."""
    model_copy = getattr(request, "model_copy", None)
    if callable(model_copy):
        return model_copy(update=updates)
    return request.copy(update=updates)


def _sanitize_rag_stream_value(value: Any, *, diagnostic: bool = False) -> Any:
    """Remove exception details from diagnostics before streaming to clients."""
    if diagnostic:
        if isinstance(value, list):
            return [_PUBLIC_RAG_STREAM_DIAGNOSTIC for _item in value]
        if isinstance(value, dict):
            return {
                key: _sanitize_rag_stream_value(item, diagnostic=True)
                for key, item in value.items()
            }
        if value is None:
            return None
        return _PUBLIC_RAG_STREAM_DIAGNOSTIC

    if isinstance(value, dict):
        return {
            key: _sanitize_rag_stream_value(
                item,
                diagnostic=str(key).lower() in _RAG_STREAM_DIAGNOSTIC_KEYS,
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_sanitize_rag_stream_value(item) for item in value]
    return value


def _sanitize_rag_stream_event(event: Any) -> Any:
    """Sanitize one RAG stream event at the HTTP boundary."""
    return _sanitize_rag_stream_value(event)


def _ready_media_ids_from_collection(collection: Any) -> list[int]:
    """Extract ordered, unique ready media IDs from a durable media collection row."""
    ready_ids: list[int] = []
    seen: set[int] = set()
    for item in getattr(collection, "items", []) or []:
        if getattr(item, "status", None) not in _READY_MEDIA_COLLECTION_STATUSES:
            continue
        media_id = getattr(item, "media_id", None)
        if not isinstance(media_id, int) or media_id <= 0 or media_id in seen:
            continue
        ready_ids.append(media_id)
        seen.add(media_id)
    return ready_ids


def _apply_media_collection_scope(
    request: UnifiedRAGRequest,
    collections_db: CollectionsDatabase,
) -> UnifiedRAGRequest:
    """Resolve request.collection_id to backend-owned ready media IDs for RAG retrieval."""
    collection_id = getattr(request, "collection_id", None)
    if collection_id is None:
        return request

    try:
        collection = collections_db.get_media_collection(int(collection_id))
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="media_collection_not_found",
        ) from exc
    ready_media_ids = _ready_media_ids_from_collection(collection)
    explicit_media_ids = request.include_media_ids
    if explicit_media_ids is not None:
        ready_set = set(ready_media_ids)
        scoped_media_ids = [
            int(media_id)
            for media_id in explicit_media_ids
            if isinstance(media_id, int) and media_id in ready_set
        ]
    else:
        scoped_media_ids = ready_media_ids

    if not scoped_media_ids:
        scoped_media_ids = [_EMPTY_MEDIA_SCOPE_SENTINEL]

    return _copy_rag_request_with_updates(request, {"include_media_ids": scoped_media_ids})


def _search_agent_setting(env_key: str, config_key: str) -> Optional[str]:
    """Read Search-Agent setting with env-over-config precedence."""
    env_value = os.getenv(env_key)
    if env_value is not None:
        return env_value
    try:
        return _config.get_config_value("Search-Agent", config_key, default=None)
    except (TypeError, ValueError):
        return None


def _build_unified_pipeline_kwargs(
    request: UnifiedRAGRequest,
    db_paths: dict[str, Optional[str]],
    media_db: Any,
    chacha_db: CharactersRAGDB,
    current_user: Optional[User],
    prompts_db: Optional[PromptsDatabase] = None,
    resolved_request: Optional[ResolvedRAGRequest] = None,
    retrieval_plan: Optional[RetrievalPlan] = None,
) -> dict[str, Any]:
    """Translate a resolved standard request into core pipeline keyword arguments."""
    return rag_transport.build_unified_pipeline_kwargs(
        request=request,
        db_paths=db_paths,
        media_db=media_db,
        chacha_db=chacha_db,
        current_user=current_user,
        prompts_db=prompts_db,
        resolved_request=resolved_request,
        retrieval_plan=retrieval_plan,
        search_agent_setting_fn=_search_agent_setting,
        single_user_id_resolver=DatabasePaths.get_single_user_id,
    )


def _build_batch_pipeline_kwargs(
    request: UnifiedBatchRequest,
    db_paths: dict[str, Optional[str]],
    current_user: Optional[User],
    resolved_request: Optional[ResolvedRAGRequest] = None,
    retrieval_plan: Optional[RetrievalPlan] = None,
) -> dict[str, Any]:
    """Translate a resolved batch request into shared batch pipeline options."""
    if resolved_request is None:
        resolved_request = resolve_rag_request(
            request,
            current_user=current_user,
            single_user_id_resolver=DatabasePaths.get_single_user_id,
            search_agent_setting_fn=_search_agent_setting,
            search_agent_allowed_fields=_BATCH_ROUND2_DEFAULT_FIELDS,
        )
    if retrieval_plan is None:
        retrieval_plan = build_retrieval_plan(resolved_request)
    payload = dict(resolved_request.payload)
    payload.pop("queries", None)
    payload.pop("query", None)
    payload.pop("max_concurrent", None)
    payload.pop("enable_checkpoint", None)
    payload["sources"] = list(retrieval_plan.sources)
    payload.update(db_paths)
    payload["index_namespace"] = retrieval_plan.index_namespace
    payload["retrieval_plan"] = retrieval_plan
    payload["user_id"] = resolved_request.user_id
    payload["feedback_user_id"] = resolved_request.feedback_user_id
    return payload


def _build_standard_request_bundle(
    request: UnifiedRAGRequest,
    *,
    current_user: Optional[User],
    db_paths: dict[str, Optional[str]],
    media_db: Any,
    chacha_db: CharactersRAGDB,
    prompts_db: Optional[PromptsDatabase] = None,
) -> ResolvedRequestBundle:
    """Resolve a standard request once and attach endpoint-owned pipeline resources."""
    if current_user is not None or request.strategy == "agentic":
        request = _copy_rag_request_with_updates(request, {"user_id": _authenticated_retrieval_owner(current_user)})
    return rag_transport.build_standard_request_bundle(
        request=request,
        current_user=current_user,
        db_paths=db_paths,
        media_db=media_db,
        chacha_db=chacha_db,
        prompts_db=prompts_db,
        search_agent_setting_fn=_search_agent_setting,
        single_user_id_resolver=DatabasePaths.get_single_user_id,
    )


def _build_batch_request_bundle(
    request: UnifiedBatchRequest,
    *,
    current_user: Optional[User],
    db_paths: dict[str, Optional[str]],
) -> ResolvedRequestBundle:
    """Resolve a batch request once and attach endpoint-owned pipeline paths."""
    return build_request_bundle(
        request=request,
        current_user=current_user,
        resolve_request_kwargs={
            "single_user_id_resolver": DatabasePaths.get_single_user_id,
            "search_agent_setting_fn": _search_agent_setting,
            "search_agent_allowed_fields": _BATCH_ROUND2_DEFAULT_FIELDS,
        },
        pipeline_kwargs_builder=lambda *, resolved_request, retrieval_plan: _build_batch_pipeline_kwargs(
            request=request,
            db_paths=db_paths,
            current_user=current_user,
            resolved_request=resolved_request,
            retrieval_plan=retrieval_plan,
        ),
    )


def _build_resume_batch_request(
    checkpoint_config: dict[str, Any],
    *,
    remaining_queries: list[str],
    max_concurrent: int,
) -> UnifiedBatchRequest:
    """Rebuild a batch request from persisted checkpoint config and remaining work."""
    request_payload = dict(checkpoint_config or {})
    request_payload["queries"] = list(remaining_queries)
    request_payload["max_concurrent"] = max_concurrent
    request_payload["enable_checkpoint"] = False
    return UnifiedBatchRequest(**request_payload)


_CHECKPOINT_UNSUPPORTED = object()


def _checkpoint_safe_value(value: Any) -> Any:
    """Return a JSON-persistable checkpoint value or the unsupported sentinel."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        safe: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, (str, int, float, bool)):
                continue
            safe_item = _checkpoint_safe_value(item)
            if safe_item is not _CHECKPOINT_UNSUPPORTED:
                safe[str(key)] = safe_item
        return safe
    if isinstance(value, (list, tuple)):
        safe_items: list[Any] = []
        for item in value:
            safe_item = _checkpoint_safe_value(item)
            if safe_item is not _CHECKPOINT_UNSUPPORTED:
                safe_items.append(safe_item)
        return safe_items
    return _CHECKPOINT_UNSUPPORTED


def _sanitize_checkpoint_config_for_persistence(config: dict[str, Any]) -> dict[str, Any]:
    """Drop runtime-only objects before persisting batch checkpoint config."""
    reject_provider_call_credentials(config)
    sanitized: dict[str, Any] = {}
    for key, value in dict(config or {}).items():
        safe_value = _checkpoint_safe_value(value)
        if safe_value is not _CHECKPOINT_UNSUPPORTED:
            sanitized[str(key)] = safe_value
    return sanitized


_CHECKPOINT_CREDENTIAL_SCOPE_KEY = "credential_scope"
_CHECKPOINT_SCOPE_FIELDS = frozenset({"owner_user_id", "team_ids", "org_ids"})
_CHECKPOINT_QUERY_FAILURE = "batch_query_failed"


def _checkpoint_creation_metadata(
    credential_scope: tuple[int | None, list[int], list[int], bool],
) -> dict[str, Any]:
    """Persist only a valid owner-bound credential identity."""
    owner_user_id, team_ids, org_ids, _ = credential_scope
    if owner_user_id is None:
        if team_ids or org_ids:
            raise ByokResolutionError("credential_scope_revoked", "credential_scope")
        return {}
    if type(owner_user_id) is not int or owner_user_id <= 0:
        raise ByokResolutionError("credential_scope_revoked", "credential_scope")
    if any(type(item) is not int or item <= 0 for item in [*team_ids, *org_ids]):
        raise ByokResolutionError("credential_scope_revoked", "credential_scope")
    return {
        _CHECKPOINT_CREDENTIAL_SCOPE_KEY: {
            "owner_user_id": owner_user_id,
            "team_ids": list(team_ids),
            "org_ids": list(org_ids),
        }
    }


def _checkpoint_admin_authorized(principal: AuthPrincipal) -> bool:
    """Return whether current principal has an explicit checkpoint admin claim."""
    roles = {str(role).strip().lower() for role in principal.roles}
    permissions = {
        str(permission).strip().lower() for permission in principal.permissions
    }
    return bool(
        principal.is_admin
        or roles & PLATFORM_ADMIN_ROLES
        or permissions & PLATFORM_ADMIN_PERMISSIONS
    )


def _checkpoint_scope_ids(value: Any) -> list[int]:
    """Validate one persisted checkpoint scope ID list without coercion."""
    if not isinstance(value, list):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="credential_scope_invalid",
        )
    if any(type(item) is not int or item <= 0 for item in value):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="credential_scope_invalid",
        )
    return sorted(set(value))


async def _checkpoint_resume_credential_scope(
    checkpoint: Any,
    principal: AuthPrincipal,
) -> tuple[int | None, list[int], list[int], bool]:
    """Authorize and revalidate a checkpoint's persisted credential identity."""
    metadata = getattr(checkpoint, "metadata", None) or {}
    if _CHECKPOINT_CREDENTIAL_SCOPE_KEY not in metadata:
        if not _checkpoint_admin_authorized(principal):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="checkpoint_owner_forbidden",
            )
        return None, [], [], False

    scope = metadata[_CHECKPOINT_CREDENTIAL_SCOPE_KEY]
    if not isinstance(scope, dict) or set(scope) != _CHECKPOINT_SCOPE_FIELDS:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="credential_scope_invalid",
        )

    owner_user_id = scope.get("owner_user_id")
    if type(owner_user_id) is not int or owner_user_id <= 0:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="credential_scope_invalid",
        )
    team_ids = _checkpoint_scope_ids(scope.get("team_ids"))
    org_ids = _checkpoint_scope_ids(scope.get("org_ids"))

    if principal.user_id != owner_user_id and not _checkpoint_admin_authorized(principal):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="checkpoint_owner_forbidden",
        )

    try:
        active_team_ids: set[int] = set()
        if team_ids:
            team_memberships = await orgs_teams.list_active_team_memberships_for_user(
                owner_user_id
            )
            active_team_ids = set()
            for membership in team_memberships:
                if not isinstance(membership, dict):
                    raise ValueError("invalid team membership row")
                team_id = membership.get("team_id")
                if type(team_id) is not int or team_id <= 0:
                    raise ValueError("invalid team membership row")
                active_team_ids.add(team_id)

        active_org_ids: set[int] = set()
        if org_ids:
            org_memberships = await orgs_teams.list_org_memberships_for_user(
                owner_user_id
            )
            active_org_ids = set()
            for membership in org_memberships:
                if not isinstance(membership, dict):
                    raise ValueError("invalid organization membership row")
                org_id = membership.get("org_id")
                if type(org_id) is not int or org_id <= 0:
                    raise ValueError("invalid organization membership row")
                if str(membership.get("status") or "").strip().lower() == "active":
                    active_org_ids.add(org_id)
    except Exception:  # noqa: BLE001 - fail closed when membership state is unavailable
        logger.warning("Checkpoint credential scope membership lookup unavailable")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="credential_scope_unavailable",
        ) from None

    if not set(team_ids).issubset(active_team_ids) or not set(org_ids).issubset(
        active_org_ids
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="credential_scope_revoked",
        )

    return (
        owner_user_id,
        team_ids,
        org_ids,
        is_trusted_base_url_principal(principal),
    )


def _checkpoint_error_codes(
    *,
    error: BaseException | None = None,
    result: Any = None,
) -> list[str]:
    """Return bounded error codes for persisted checkpoint results."""
    raw_errors: list[Any]
    if error is not None:
        raw_errors = [error]
    else:
        raw_errors = list(getattr(result, "errors", None) or [])

    codes: list[str] = []
    for raw_error in raw_errors:
        classified = (
            classify_rag_provider_error(raw_error)
            if isinstance(raw_error, BaseException)
            else None
        )
        code = classified[0] if classified is not None else _CHECKPOINT_QUERY_FAILURE
        if code not in codes:
            codes.append(code)
    return codes


def _resolve_implicit_feedback_user_id(
    request_user_id: Optional[str],
    current_user: Optional[User],
) -> Optional[str]:
    """
    Resolve a stable user identifier for implicit-feedback personalization state.

    Prefer explicit request user_id when provided, but normalize legacy
    ``single_user`` aliases to a numeric user id to avoid filesystem-path
    validation failures.
    """
    raw_request = str(request_user_id).strip() if request_user_id is not None else ""
    if raw_request:
        if raw_request.lower() == "single_user":
            if current_user is not None:
                current_id = getattr(current_user, "id_int", None)
                if isinstance(current_id, int):
                    return str(current_id)
                fallback_id = getattr(current_user, "id", None)
                if fallback_id is not None:
                    fallback_raw = str(fallback_id).strip()
                    if fallback_raw:
                        return fallback_raw
            try:
                return str(DatabasePaths.get_single_user_id())
            except (RuntimeError, ValueError, OSError, TypeError):
                pass
        return raw_request

    if current_user is None:
        return None

    current_id = getattr(current_user, "id_int", None)
    if isinstance(current_id, int):
        return str(current_id)

    fallback_id = getattr(current_user, "id", None)
    if fallback_id is None:
        return None

    fallback_raw = str(fallback_id).strip()
    return fallback_raw or None


def _authenticated_retrieval_owner(current_user: Optional[User]) -> str:
    """Use the principal which supplied both per-user database handles."""
    owner = _resolve_implicit_feedback_user_id(None, current_user)
    if not owner:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="A retrieval owner is required")
    return owner


def _resolve_kanban_db_path(current_user: Optional[User], request_user_id: Optional[str] = None) -> Optional[str]:
    """Resolve the Kanban DB path for the active user context."""
    user_id: Optional[Any] = None
    try:
        if current_user is not None:
            for attr in ("id", "id_int", "username"):
                value = getattr(current_user, attr, None)
                if value is not None:
                    user_id = value
                    break
        elif request_user_id:
            user_id = request_user_id
    except (AttributeError, TypeError):
        logger.debug("Failed to resolve user_id for kanban DB path", exc_info=True)
        user_id = request_user_id if current_user is None else None
    if user_id is None:
        try:
            user_id = DatabasePaths.get_single_user_id()
        except (RuntimeError, ValueError, OSError, TypeError):
            logger.debug("Failed to resolve single-user ID for kanban DB path", exc_info=True)
            return None
    try:
        return str(DatabasePaths.get_kanban_db_path(user_id))
    except (RuntimeError, ValueError, OSError, TypeError):
        logger.debug("Failed to resolve kanban DB path", exc_info=True)
        return None


def _resolve_source_health_user_id(current_user: Optional[User], request_user_id: Optional[str] = None) -> Optional[str]:
    """Resolve a filesystem-safe user directory component without creating storage."""
    return rag_transport.resolve_source_health_user_id(current_user, request_user_id)


def _resolve_existing_source_db_paths(
    current_user: Optional[User],
    request_user_id: Optional[str] = None,
) -> dict[str, str]:
    """Return existing source database paths without creating source storage."""
    return rag_transport.resolve_existing_source_db_paths(current_user, request_user_id)


def _media_db_uses_non_file_storage() -> bool:
    """Return whether Media DB search is configured for non-file content storage."""
    return rag_transport.media_db_uses_non_file_storage()


def _build_source_health_source_sets(
    *,
    existing_paths: dict[str, str],
    media_backend_uses_non_file_storage: bool = False,
) -> tuple[set[Any], set[Any]]:
    """Derive ready and empty source sets without creating source storage."""
    return rag_transport.build_source_health_source_sets(
        existing_paths=existing_paths,
        media_backend_uses_non_file_storage=media_backend_uses_non_file_storage,
    )


import tldw_Server_API.app.api.v1.API_Deps.billing_deps as _billing_deps
import tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps as _ChaCha_Notes_DB_Deps
import tldw_Server_API.app.api.v1.API_Deps.DB_Deps as _DB_Deps
import tldw_Server_API.app.api.v1.API_Deps.Prompts_DB_Deps as _Prompts_DB_Deps
import tldw_Server_API.app.core.config as _config
import tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime as _provider_credential_runtime
import tldw_Server_API.app.core.RAG.rag_service.agentic_chunker as _agentic_chunker
import tldw_Server_API.app.core.RAG.rag_service.analytics_system as _analytics_system
import tldw_Server_API.app.core.RAG.rag_service.response_mapping as _response_mapping
import tldw_Server_API.app.core.RAG.rag_service.streaming_executor as _streaming_executor
import tldw_Server_API.app.core.RAG.rag_service.unified_pipeline as _unified_pipeline
from tldw_Server_API.app.api.v1.API_Deps.notes_recovery import NotesPublicationRoute
from tldw_Server_API.app.core.AuthNZ.platform_admin import PLATFORM_ADMIN_PERMISSIONS, PLATFORM_ADMIN_ROLES
from tldw_Server_API.app.core.Billing.enforcement import LimitCategory
from tldw_Server_API.app.core.DB_Management.notes_purge_exports import owner_epoch as _notes_deletion_epoch

router = APIRouter(prefix="/api/v1/rag", tags=["rag-unified"], route_class=NotesPublicationRoute)

# Use central limiter instance for consistency across the app

async def _log_rag_queries_for_org(
    request_raw: Request,
    current_user: User,
    units: int = 1,
) -> None:
    """
    Best-effort helper to record RAG query usage into the shared
    ResourceDailyLedger for the active organization.

    This function never raises; failures are logged at debug level only.
    """
    await rag_transport.log_rag_queries_for_org_context(
        request_like=request_raw,
        current_user=current_user,
        units=units,
    )


# =============== Ablation helper ===============
try:
    from pydantic import BaseModel, Field
except ImportError:
    BaseModel = object  # type: ignore
    def Field(*a, **k):  # type: ignore
        return None


class AblationRequest(BaseModel):  # type: ignore[misc]
    query: str = Field(..., description="Query to ablate")
    top_k: int = Field(10, ge=1, le=50, description="Retrieval top_k")
    search_mode: str = Field("hybrid", description="fts|vector|hybrid")
    with_answer: bool = Field(False, description="Generate answer in each condition")
    agentic_top_k_docs: int = Field(3, ge=1, le=20)
    agentic_window_chars: int = Field(1200, ge=200, le=20000)
    agentic_max_tokens_read: int = Field(6000, ge=500, le=20000)
    reranking_strategy: str = Field("flashrank", description="flashrank|cross_encoder|hybrid|llama_cpp|none")


_RAG_SEARCH_ACCESS = (
    Depends(require_expected_user),
    Depends(check_rate_limit),
    Depends(rbac_rate_limit("rag.search")),
    Depends(RequirePermission(MEDIA_READ)),
    Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="rag.search", count_as="call")),
)


@router.post(
    "/ablate",
    summary="Run RAG ablations (baseline, +rerank, +agentic, +agentic strict)",
    description="Compare retrieval/generation across baseline vs reranked vs agentic vs agentic(stricter extractive).",
    dependencies=_RAG_SEARCH_ACCESS,
)
async def rag_ablate(
    request_raw: Request,
    request: AblationRequest,
    current_user: User = Depends(get_request_user),
    media_db: Any = Depends(get_media_db_for_user),
    chacha_db: CharactersRAGDB = Depends(get_chacha_db_for_user)
):
    owner = _authenticated_retrieval_owner(current_user)
    if request.with_answer:
        # Usage quotas (LLM usage accounting spec §4a): answer generation is checked before any work.
        await enforce_llm_quota(getattr(current_user, "id", None))
    try:
        credential_runtime = _build_credential_runtime(request_raw, current_user)
    except _RAG_PROVIDER_FAILURES as exc:
        raise_detached_error(_rag_provider_http_exception(exc))

    try:
        kanban_db_path = _resolve_kanban_db_path(current_user)
        db_paths = {
            "media_db_path": media_db.db_path if media_db else None,
            "notes_db_path": chacha_db.db_path if chacha_db else None,
            "character_db_path": chacha_db.db_path if chacha_db else None,
            "kanban_db_path": kanban_db_path,
        }

        common = {
            "query": request.query,
            "sources": ["media_db"],
            "media_db_path": db_paths["media_db_path"],
            "notes_db_path": db_paths["notes_db_path"],
            "character_db_path": db_paths["character_db_path"],
            "kanban_db_path": db_paths["kanban_db_path"],
            "media_db": media_db,
            "chacha_db": chacha_db,
            "search_mode": request.search_mode,
            "top_k": request.top_k,
            "min_score": 0.0,
            "enable_generation": bool(request.with_answer),
            "generation_model": None,
            "max_generation_tokens": 300,
            "credential_runtime": credential_runtime,
        }

        runs: list[dict[str, Any]] = []

        r1 = await _unified_pipeline.run_rag_pipeline(_unified_pipeline.RagRunConfig.from_kwargs(
            **common, user_id=owner, enable_reranking=False,
        ))
        runs.append({
            "label": "baseline",
            "result": _public_search_response(r1),
        })

        r2 = await _unified_pipeline.run_rag_pipeline(_unified_pipeline.RagRunConfig.from_kwargs(
            **common,
            user_id=owner,
            enable_reranking=True,
            reranking_strategy=request.reranking_strategy,
        ))
        runs.append({
            "label": "+rerank",
            "result": _public_search_response(r2),
        })

        agentic_request = ResolvedRAGRequest(
            query=request.query,
            strategy="agentic",
            payload={
                "query": request.query,
                "sources": common["sources"],
                "search_mode": request.search_mode,
                "top_k": request.top_k,
                "min_score": 0.0,
                "index_namespace": None,
            },
            index_namespace=None,
            rag_profile=None,
            user_id=owner,
            feedback_user_id=owner,
        )
        a_cfg = AgenticConfig(
            top_k_docs=request.agentic_top_k_docs,
            window_chars=request.agentic_window_chars,
            max_tokens_read=request.agentic_max_tokens_read,
            max_tool_calls=6,
            extractive_only=True,
            quote_spans=True,
            enable_tools=False,
            debug_trace=False,
        )
        r3 = await _agentic_chunker.agentic_rag_pipeline(
            **common,
            resolved_request=agentic_request,
            agentic=a_cfg,
            enable_citations=False,
        )
        runs.append({
            "label": "agentic",
            "result": _public_search_response(r3),
        })

        a_cfg_strict = AgenticConfig(
            top_k_docs=max(1, request.agentic_top_k_docs),
            window_chars=max(600, int(request.agentic_window_chars / 2)),
            max_tokens_read=max(1000, int(request.agentic_max_tokens_read / 2)),
            max_tool_calls=4,
            extractive_only=True,
            quote_spans=True,
            enable_tools=True,
            time_budget_sec=5.0,
            debug_trace=False,
        )
        r4 = await _agentic_chunker.agentic_rag_pipeline(
            **common,
            resolved_request=agentic_request,
            agentic=a_cfg_strict,
            enable_citations=False,
        )
        runs.append({
            "label": "agentic_strict",
            "result": _public_search_response(r4),
        })

        out = []
        for item in runs:
            res = item["result"]
            first = res.documents[0] if res.documents else None
            out.append({
                "label": item["label"],
                "total_time": res.total_time,
                "cache_hit": res.cache_hit,
                "doc_count": len(res.documents or []),
                "first_doc_id": (
                    first.get("id")
                    if isinstance(first, dict)
                    else getattr(first, "id", None)
                ) if first else None,
            })

        return {"summary": out, "runs": runs}
    except _RAG_PROVIDER_FAILURES as exc:
        raise_detached_error(_rag_provider_http_exception(exc))
    except HTTPException as exc:
        _raise_search_http_error(exc)
    except Exception:  # noqa: BLE001 - expose only a detached, bounded failure
        logger.error("RAG ablation failed")
        raise_detached_error(HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="RAG ablation failed due to an internal error.",
        ))
    finally:
        await credential_runtime.close()


@router.get(
    "/capabilities",
    summary="Capabilities",
    description="List RAG pipeline features and defaults available to the current user",
    # The description says "available to the current user", so there has to be one.
    dependencies=[Depends(get_request_user)],
)
async def get_capabilities(request: Request):
    """Return supported features, defaults and configuration limits for the unified RAG pipeline.

    This endpoint is informational and does not require database access. It reflects
    the capabilities compiled into the service and basic configuration toggles.
    """
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.config import RAG_SERVICE_CONFIG

    settings = get_settings()

    # High-level features supported by the pipeline
    import os as _os
    # Resolve environment-defaults for VLM
    vlm_defaults = {
        "VLM_TABLE_MODEL_NAME": _os.getenv("VLM_TABLE_MODEL_NAME", "microsoft/table-transformer-detection"),
        "VLM_TABLE_REVISION": _os.getenv("VLM_TABLE_REVISION", None),
        "VLM_TABLE_THRESHOLD": _os.getenv("VLM_TABLE_THRESHOLD", "0.9"),
    }

    features = {
        "agentic_chunking": {
            "supported": True,
            "strategies": ["standard", "agentic"],
            "parameters": [
                "strategy",
                "agentic_top_k_docs",
                "agentic_window_chars",
                "agentic_max_tokens_read",
                "agentic_max_tool_calls",
                "agentic_enable_tools",
                "agentic_use_llm_planner",
                "agentic_time_budget_sec",
                "agentic_cache_ttl_sec",
                "agentic_enable_query_decomposition",
                "agentic_subgoal_max",
                "agentic_enable_semantic_within",
                "agentic_enable_section_index",
                "agentic_prefer_structural_anchors",
                "agentic_enable_table_support",
                "agentic_enable_vlm_late_chunking",
                "agentic_vlm_backend",
                "agentic_vlm_detect_tables_only",
                "agentic_vlm_max_pages",
                "agentic_vlm_late_chunk_top_k_docs",
                "agentic_use_provider_embeddings_within",
                "agentic_provider_embedding_model_id",
                "agentic_extractive_only",
                "agentic_quote_spans",
                "agentic_debug_trace",
                "agentic_adaptive_budgets",
                "agentic_coverage_target",
                "agentic_min_corroborating_docs",
                "agentic_max_redundancy",
                "agentic_enable_metrics",
                "explain_only",
            ],
            "defaults": {
                "strategy": "standard",
                "agentic_top_k_docs": 3,
                "agentic_window_chars": 1200,
                "agentic_max_tokens_read": 6000,
                "agentic_max_tool_calls": 8,
                "agentic_enable_tools": False,
                "agentic_use_llm_planner": False,
                "agentic_cache_ttl_sec": 600,
                "agentic_enable_query_decomposition": False,
                "agentic_subgoal_max": 3,
                "agentic_enable_semantic_within": True,
                "agentic_enable_section_index": True,
                "agentic_prefer_structural_anchors": True,
                "agentic_enable_table_support": True,
                "agentic_enable_vlm_late_chunking": False,
                "agentic_vlm_backend": None,
                "agentic_vlm_detect_tables_only": True,
                "agentic_vlm_max_pages": None,
                "agentic_vlm_late_chunk_top_k_docs": 2,
                "agentic_use_provider_embeddings_within": False,
                "agentic_provider_embedding_model_id": None,
                "agentic_adaptive_budgets": True,
                "agentic_coverage_target": 0.8,
                "agentic_min_corroborating_docs": 2,
                "agentic_max_redundancy": 0.9,
                "agentic_enable_metrics": True,
            },
        },
        "query_expansion": {
            "supported": True,
            "methods": ["acronym", "synonym", "domain", "entity"],
        },
        "claims": {
            "supported": True,
            "extractors": ["aps", "claimify", "auto"],
            "verifiers": ["nli", "llm", "hybrid"],
            "defaults": {
                "top_k": 5,
                "confidence_threshold": 0.7,
                "max": 25
            },
            "nli": {
                "env": ["RAG_NLI_MODEL", "RAG_NLI_MODEL_PATH"],
                "override_param": "nli_model"
            }
        },
        "semantic_cache": {
            "supported": True,
            "adaptive_thresholds": True,
            "config": RAG_SERVICE_CONFIG.get("cache", {})
        },
        "sources": {
            "supported": True,
            "datastores": ["media_db", "notes", "characters", "chats"],
        },
        "security_filtering": {
            "supported": True,
            "pii_detection": True
        },
        "citation_generation": {
            "supported": True,
            "styles": ["apa", "mla", "chicago", "harvard", "ieee"],
            "include_page_numbers": True
        },
        "guardrails": {
            "supported": True,
            "require_hard_citations": True,
            "notes": "When require_hard_citations=true and coverage<1.0, agentic path abstains with a succinct message"
        },
        "answer_generation": {
            "supported": True,
            "configurable_model": True,
            "pre_retrieval_clarification": True
        },
        "reranking": {
            "supported": True,
            "strategies": ["flashrank", "cross_encoder", "hybrid", "llama_cpp"],
            "models": [
                "flashrank",
                "cross-encoder (e.g., BAAI/bge-reranker-v2-m3, Jina reranker)",
                "GGUF via llama.cpp (e.g., Qwen3-Embedding-0.6B_f16.gguf, BGE/Jina GGUF)"
            ]
        },
        "table_processing": {
            "supported": True,
            "methods": ["markdown", "html", "hybrid"]
        },
        "vlm_late_chunking": {
            "supported": True,
            "backends": ["docling", "hf_table_transformer"],
            "parameters": [
                "enable_vlm_late_chunking",
                "vlm_backend",
                "vlm_detect_tables_only",
                "vlm_max_pages",
                "vlm_late_chunk_top_k_docs"
            ],
            "env": [
                "VLM_TABLE_MODEL_NAME",
                "VLM_TABLE_REVISION",
                "VLM_TABLE_THRESHOLD"
            ],
            "defaults": vlm_defaults,
            "backends_endpoint": "/api/v1/rag/vlm/backends",
            "note": "Env defaults reflect current process environment; Table Transformer threshold is 0.9 by default."
        },
        "enhanced_chunking": {
            "supported": True,
            "parent_context": True,
            "sibling_context": True,
            "parameters": [
                "parent_context_size",
                "include_parent_document",
                "parent_max_tokens",
                "include_sibling_chunks",
                "sibling_window",
                "chunk_type_filter"
            ]
        },
        "feedback": {
            "supported": True,
            "apply_feedback_boost": True
        },
        "monitoring": {
            "supported": True,
            "observability": True,
            "trace_id": True
        },
        "analytics": {
            "supported": True
        },
        "batch_processing": {
            "supported": True,
            "concurrent": True,
            "defaults": {"max_concurrent": 5},
            "limits": {"max_concurrent_max": 20}
        },
        "resilience": {
            "supported": True,
            "retries": True,
            "circuit_breakers": True,
            "research_action_dedup": True
        },
        "streaming": {
            "supported": True,
            "endpoint": "/api/v1/rag/search/stream",
            "media_type": "application/x-ndjson",
            "events": ["delta", "claims_overlay", "final_claims"]
        },
        "quick_wins": {
            "supported": True,
            "parameters": ["highlight_results", "highlight_query_terms", "track_cost", "debug_mode", "include_rerank_debug_documents"]
        },
        "user_context": {
            "supported": True,
            "fields": ["user_id", "session_id"]
        },
        "webui": {
            "supported": True,
            "controls": [
                "strategy",
                "agentic_enable_tools",
                "agentic_max_tool_calls",
                "agentic_max_tokens_read",
                "agentic_adaptive_budgets",
                "agentic_time_budget_sec",
                "require_hard_citations",
                "enable_numeric_fidelity",
                "agentic_enable_query_decomposition",
                "agentic_enable_vlm_late_chunking"
            ],
            "explain_panel": True,
            "highlight_spans": True,
            "section_anchors": True
        }
    }

    # Search modes and configuration ranges
    search = {
        "modes": ["hybrid", "vector", "fts"],
        "hybrid": {
            "alpha_default": RAG_SERVICE_CONFIG.get("retriever", {}).get("hybrid_alpha", 0.5),
            "alpha_range": [0.0, 1.0],
            "normalize_scores": RAG_SERVICE_CONFIG.get("retriever", {}).get("hybrid_alpha", 0.5) is not None
        },
        "vector": {
            "top_k_default": RAG_SERVICE_CONFIG.get("retriever", {}).get("vector_top_k", 10),
            "top_k_max": 100
        },
        "fts": {
            "top_k_default": RAG_SERVICE_CONFIG.get("retriever", {}).get("fts_top_k", 10),
            "query_expansion": True,
            "fuzzy_matching": True
        }
    }

    defaults = {
        "retriever": RAG_SERVICE_CONFIG.get("retriever", {}),
        "processor": RAG_SERVICE_CONFIG.get("processor", {}),
        "cache": RAG_SERVICE_CONFIG.get("cache", {}),
        "batch_size": RAG_SERVICE_CONFIG.get("batch_size", 32),
        "num_workers": RAG_SERVICE_CONFIG.get("num_workers", 4),
        "min_score": 0.0,
        "use_connection_pool": True,
        "use_embedding_cache": True
    }

    limits = {
        "top_k_max": 100,
        "documents_per_db_max": 1000,
        "answer_tokens_max": 2048,
        "timeout_seconds_max": 60.0
    }

    auth = {
        "mode": settings.AUTH_MODE,
        "user_scoped": True
    }

    quick_start = {
        "agentic_search": {
            "endpoint": "/api/v1/rag/search",
            "method": "POST",
            "body": {
                "query": "Summarize key findings of ResNet",
                "strategy": "agentic",
                "search_mode": "hybrid",
                "top_k": 8,
                "enable_generation": False,
                "agentic_enable_tools": True,
                "agentic_max_tool_calls": 6
            }
        },
        "agentic_verify": {
            "endpoint": "/api/v1/rag/search",
            "method": "POST",
            "body": {
                "query": "How many experiments were run and what supported the conclusion?",
                "strategy": "agentic",
                "enable_generation": True,
                "require_hard_citations": True,
                "enable_numeric_fidelity": True,
                "numeric_fidelity_behavior": "continue"
            }
        },
        "agentic_explain": {
            "endpoint": "/api/v1/rag/search",
            "method": "POST",
            "body": {
                "query": "Explain residual connections and dropout",
                "strategy": "agentic",
                "enable_generation": False,
                "explain_only": True,
                "agentic_enable_tools": True,
                "agentic_enable_query_decomposition": True
            }
        },
        "agentic_multihop_vlm": {
            "endpoint": "/api/v1/rag/search",
            "method": "POST",
            "body": {
                "query": "Compare accuracy tables for ResNet vs EfficientNet across datasets",
                "strategy": "agentic",
                "search_mode": "hybrid",
                "top_k": 8,
                "enable_generation": False,
                "agentic_enable_tools": True,
                "agentic_enable_query_decomposition": True,
                "agentic_subgoal_max": 3,
                "agentic_enable_vlm_late_chunking": True,
                "agentic_vlm_backend": "hf_table_transformer",
                "agentic_vlm_detect_tables_only": True,
                "agentic_vlm_late_chunk_top_k_docs": 2
            }
        },
        "ablate": {
            "endpoint": "/api/v1/rag/ablate",
            "method": "POST",
            "body": {
                "query": "How does dropout prevent overfitting?",
                "top_k": 10,
                "search_mode": "hybrid",
                "with_answer": False,
                "reranking_strategy": "none"
            }
        }
    }

    return {
        "pipeline": "unified",
        "version": "1.0.0",
        "features": features,
        "search": search,
        "defaults": defaults,
        "limits": limits,
        "auth": auth,
        "quick_start": quick_start,
    }


@router.get(
    "/vlm/backends",
    summary="VLM Backends",
    description="List VLM (Vision-Language) backends and their availability",
    response_description="Backend availability map",
    # Capability disclosure: names the deployment's configured VLM backends.
    dependencies=[Depends(get_request_user)],
)
async def list_vlm_backends():
    """
    Report available VLM backends from the ingestion registry.

    Returns a mapping like { "hf_table_transformer": {"available": true}, "docling": {"available": false} }.
    """
    try:
        from tldw_Server_API.app.core.Ingestion_Media_Processing.VLM.registry import list_backends as _list
        backends = _list() or {}
    except Exception:  # noqa: BLE001 - optional registry failures should not break endpoint
        backends = {}
    return {"backends": backends}


@router.get(
    "/source-health",
    response_model=KnowledgeSourceHealthResponse,
    summary="Knowledge source health",
    description="Read-only pre-query source readiness for Knowledge QA.",
    dependencies=[
        Depends(check_rate_limit),
        Depends(rbac_rate_limit("rag.search")),
        Depends(RequirePermission(MEDIA_READ)),
        Depends(TokenScopeGuard("any", require_if_present=True, endpoint_id="rag.search", count_as="call")),
    ],
)
async def source_health_endpoint(
    current_user: User = Depends(get_request_user),
) -> KnowledgeSourceHealthResponse:
    """Return safe pre-query readiness for canonical Knowledge QA sources."""
    existing_paths = await run_in_threadpool(_resolve_existing_source_db_paths, current_user)
    configured_sources, empty_sources = _build_source_health_source_sets(
        existing_paths=existing_paths,
        media_backend_uses_non_file_storage=_media_db_uses_non_file_storage(),
    )
    return KnowledgeSourceHealthResponse(
        sources=build_source_health_entries(
            configured_sources=configured_sources,
            empty_sources=empty_sources,
        )
    )


@router.post(
    "/search",
    response_model=UnifiedRAGResponse,
    summary="Unified RAG Search",
    description="""
    The unified RAG search endpoint with ALL features accessible via parameters.

    **Key Features:**
    - No configuration files needed
    - Every feature is a direct parameter
    - Mix and match any features
    - Transparent execution

    **Available Features:**
    - Query expansion (acronym, synonym, domain, entity)
    - Semantic caching with adaptive thresholds
    - Multi-database search (media, notes, characters, chats)
    - Security filtering and PII detection
    - Citation generation (APA, MLA, Chicago, Harvard)
    - Answer generation from context
    - Document reranking (FlashRank, Cross-Encoder, Hybrid)
    - Table processing and extraction
    - Enhanced chunking with parent context
    - User feedback collection
    - Performance monitoring and observability
    - Batch processing support
    - Resilience features (retries, circuit breakers)

    Simply set any feature parameter to enable it. All parameters are optional
    except the query itself.
    """,
    response_description="Search results with all requested features applied",
    dependencies=[
        *_RAG_SEARCH_ACCESS,
        Depends(require_within_limit(LimitCategory.RAG_QUERIES_DAY, 1)),
        Depends(require_rag_query_quota(1)),
    ]
)
async def unified_search_endpoint(
    request_raw: Request,
    request: UnifiedRAGRequest,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_request_user),
    media_db: Any = Depends(get_media_db_for_user),
    chacha_db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    prompts_db: PromptsDatabase = Depends(get_prompts_db_for_user),
    collections_db: CollectionsDatabase = Depends(get_collections_db_for_user),
):
    """
    Unified RAG search with all features as parameters.

    This endpoint replaces the complex configuration-based approach with
    a simple, parameter-driven interface. Every feature in the RAG system
    is accessible by setting the appropriate parameter.
    """
    started = time.perf_counter()
    count: int | None = None
    try:
        credential_runtime = _build_credential_runtime(request_raw, current_user)
    except _RAG_PROVIDER_FAILURES as exc:
        raise_detached_error(_rag_provider_http_exception(exc))

    try:
        request = _apply_media_collection_scope(request, collections_db)
        # Topic monitoring (non-blocking) for query text
        try:
            from tldw_Server_API.app.core.Monitoring.topic_monitoring_service import get_topic_monitoring_service
            mon = get_topic_monitoring_service()
            uid = (current_user.username if current_user else request.user_id) or None
            team_ids = None
            org_ids = None
            try:
                if hasattr(request_raw, 'state'):
                    team_ids = getattr(request_raw.state, 'team_ids', None)
                    org_ids = getattr(request_raw.state, 'org_ids', None)
            except Exception:  # noqa: BLE001 - topic monitoring should not break requests
                logger.debug("Topic monitoring request-state extraction failed; continuing")
            if request.query:
                mon.schedule_evaluate_and_alert(
                    user_id=str(uid) if uid else None,
                    text=request.query,
                    source="rag.search",
                    scope_type="user",
                    scope_id=str(uid) if uid else None,
                    team_ids=team_ids,
                    org_ids=org_ids,
                )
        except Exception:  # noqa: BLE001 - topic monitoring should not break requests
            logger.debug("Topic monitoring scheduling failed; continuing")

        # Set up database paths
        db_paths = {
            "media_db_path": media_db.db_path if media_db else None,
            # Notes are stored in ChaChaNotes DB by design; reuse its path for notes_db
            "notes_db_path": chacha_db.db_path if chacha_db else None,
            "character_db_path": chacha_db.db_path if chacha_db else None,
            "kanban_db_path": _resolve_kanban_db_path(current_user, request.user_id),
            "prompts_db_path": getattr(prompts_db, "db_path_str", None) if prompts_db else None,
        }
        standard_bundle = _build_standard_request_bundle(
            request,
            current_user=current_user,
            db_paths=db_paths,
            media_db=media_db,
            chacha_db=chacha_db,
            prompts_db=prompts_db,
        )
        strategy_value = str(standard_bundle.resolved_request.strategy).strip().lower()
        # Usage quotas (LLM usage accounting spec §4a): a request that generates an answer is checked.
        # The resolved payload is what the pipeline receives; the agentic branch reads the same value.
        if bool(standard_bundle.resolved_request.payload.get("enable_generation", request.enable_generation)):
            await enforce_llm_quota(
                getattr(current_user, "id", None), provider=_rag_llm_providers(standard_bundle.resolved_request.payload)
            )

        # Branch: agentic strategy builds a synthetic chunk at query time
        if strategy_value == 'agentic':
            resolved_request = standard_bundle.resolved_request
            retrieval_plan = standard_bundle.retrieval_plan
            effective_payload, agentic_cfg = build_agentic_execution_context(
                resolved_request=resolved_request,
                retrieval_plan=retrieval_plan,
                payload_override=standard_bundle.resolved_request.payload,
            )

            try:
                result = await _agentic_chunker.agentic_rag_pipeline(
                    query=resolved_request.query,
                    sources=list(retrieval_plan.sources),
                    media_db=media_db,
                    chacha_db=chacha_db,
                    media_db_path=db_paths.get("media_db_path"),
                    notes_db_path=db_paths.get("notes_db_path"),
                    character_db_path=db_paths.get("character_db_path"),
                    kanban_db_path=db_paths.get("kanban_db_path"),
                    search_mode=retrieval_plan.search_mode,
                    fts_level=effective_payload.get("fts_level", request.fts_level),
                    hybrid_alpha=effective_payload.get("hybrid_alpha", request.hybrid_alpha),
                    top_k=retrieval_plan.top_k,
                    min_score=retrieval_plan.min_score,
                    index_namespace=retrieval_plan.index_namespace,
                    agentic=agentic_cfg,
                    enable_generation=bool(effective_payload.get("enable_generation", request.enable_generation)),
                    generation_model=effective_payload.get("generation_model", request.generation_model),
                    generation_provider=effective_payload.get("generation_provider", request.generation_provider),
                    generation_prompt=effective_payload.get("generation_prompt", request.generation_prompt),
                    max_generation_tokens=int(effective_payload.get("max_generation_tokens", request.max_generation_tokens)),
                    enable_citations=bool(effective_payload.get("enable_citations", request.enable_citations)),
                    include_chunk_citations=bool(
                        effective_payload.get("enable_chunk_citations", request.enable_chunk_citations)
                    ),
                    debug_mode=bool(effective_payload.get("debug_mode", request.debug_mode)),
                    # expose verification flags on agentic path
                    require_hard_citations=bool(effective_payload.get("require_hard_citations", False)),
                    enable_numeric_fidelity=bool(effective_payload.get("enable_numeric_fidelity", False)),
                    numeric_fidelity_behavior=str(effective_payload.get("numeric_fidelity_behavior", "continue")),
                    enable_claims=bool(effective_payload.get("enable_claims", False)),
                    claim_verifier=str(effective_payload.get("claim_verifier", "hybrid")),
                    claims_top_k=int(effective_payload.get("claims_top_k", 5) or 5),
                    claims_conf_threshold=float(effective_payload.get("claims_conf_threshold", 0.7) or 0.7),
                    claims_max=int(effective_payload.get("claims_max", 25) or 25),
                    nli_model=effective_payload.get("nli_model", None),
                    claims_concurrency=int(effective_payload.get("claims_concurrency", 8) or 8),
                    adaptive_unsupported_threshold=float(
                        effective_payload.get("adaptive_unsupported_threshold", 0.15) or 0.15
                    ),
                    low_confidence_behavior=str(effective_payload.get("low_confidence_behavior", "continue")),
                    resolved_request=resolved_request,
                    retrieval_plan=retrieval_plan,
                    credential_runtime=credential_runtime,
                )
            except (*_RAG_PROVIDER_FAILURES, RAGDatabaseError):
                raise
            except Exception:  # noqa: BLE001 - unexpected failures must fail closed
                logger.warning("Agentic RAG pipeline failed")
                raise
        else:
            # Execute unified pipeline with all parameters from request
            kwargs = dict(standard_bundle.pipeline_kwargs)
            kwargs["credential_runtime"] = credential_runtime
            result = await _unified_pipeline.run_rag_pipeline(_unified_pipeline.RagRunConfig.from_kwargs(**kwargs))

        # Convert to response format
        response = _public_search_response(result)
        count = len(getattr(response, "documents", ()))

        # Best-effort RAG query usage logging for billing/analytics.
        await _log_rag_queries_for_org(request_raw, current_user, units=1)

    except _RAG_PROVIDER_FAILURES as exc:
        raise_detached_error(_rag_provider_http_exception(exc))
    except RAGDatabaseError:
        raise_detached_error(HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error_code": "document_retrieval_failed", "message": "Document retrieval failed."},
        ))
    except HTTPException as exc:
        _raise_search_http_error(exc)
    except Exception:  # noqa: BLE001 - expose only a detached, bounded failure
        logger.error("Unified search failed due to an internal error")
        raise_detached_error(
            HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Search failed due to an internal error.",
            )
        )
    else:
        return response
    finally:
        await credential_runtime.close()
        _log_rag_search_request(request_raw, "search", request.query, started, count)


@router.post(
    "/feedback/implicit",
    summary="Record implicit RAG feedback",
    description="Capture click/expand/copy signals from the WebUI for learning-to-rank and personalization.",
    dependencies=[Depends(check_rate_limit)]
)
async def rag_implicit_feedback(
    request: ImplicitFeedbackEvent,
    current_user: User = Depends(get_request_user),
):
    try:
        from tldw_Server_API.app.core.config import implicit_feedback_enabled
        if not implicit_feedback_enabled():
            return {"ok": True, "disabled": True}
        user_id = _resolve_implicit_feedback_user_id(request.user_id, current_user)
        collector = _analytics_system.UnifiedFeedbackSystem()
        await collector.record_implicit_interaction(
            user_id=user_id,
            query=request.query,
            doc_id=request.doc_id,
            event_type=request.event_type,
            impression=request.impression_list or [],
            corpus=request.corpus,
            chunk_ids=request.chunk_ids or [],
            rank=request.rank,
            session_id=request.session_id,
            conversation_id=request.conversation_id,
            message_id=request.message_id,
            dwell_ms=request.dwell_ms,
        )
    except _analytics_system.PersonalizationPersistenceError:
        raise_detached_error(
            HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Could not save personalization feedback",
                headers={"Retry-After": "1"},
            )
        )
    except Exception:  # noqa: BLE001 - expose only a detached, bounded failure
        logger.warning("Failed to record implicit feedback")
        raise_detached_error(HTTPException(status_code=400, detail="Could not record feedback"))
    else:
        return {"ok": True}


@router.post(
    "/batch",
    response_model=UnifiedBatchResponse,
    summary="Batch RAG Search",
    description="""
    Process multiple queries concurrently using the unified pipeline.

    All parameters from the single search endpoint are available and will
    be applied to all queries in the batch.
    """,
    response_description="Batch processing results",
    dependencies=[
        Depends(check_rate_limit),
        Depends(RequirePermission(MEDIA_READ)),
    ]
)
async def unified_batch_endpoint(
    request_raw: Request,
    response: Response,
    request: UnifiedBatchRequest,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_request_user),
    principal: AuthPrincipal = Depends(get_auth_principal),
    media_db: Any = Depends(get_media_db_for_user),
    chacha_db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    prompts_db: PromptsDatabase = Depends(get_prompts_db_for_user),
):
    """
    Batch processing endpoint for multiple queries.

    Processes multiple queries concurrently with the same parameters.
    """
    try:
        credential_scope = _trusted_credential_runtime_scope(request_raw, current_user)
        credential_runtime = _build_credential_runtime_for_scope(
            user_id=credential_scope[0],
            team_ids=credential_scope[1],
            org_ids=credential_scope[2],
            trusted_base_url_override=credential_scope[3],
        )
    except _RAG_PROVIDER_FAILURES as exc:
        raise_detached_error(_rag_provider_http_exception(exc))

    admission_complete = False
    try:
        requested_units = len(request.queries or [])
        limit_checker = _billing_deps.require_within_limit(LimitCategory.RAG_QUERIES_DAY, requested_units)
        org_header = request_raw.headers.get("X-TLDW-Org-Id")
        org_query = request_raw.query_params.get("org_id")
        try:
            org_header_id = int(org_header) if org_header is not None else None
        except (TypeError, ValueError):
            org_header_id = None
        try:
            org_query_id = int(org_query) if org_query is not None else None
        except (TypeError, ValueError):
            org_query_id = None

        await limit_checker(
            response=response,
            principal=principal,
            x_tldw_org_id=org_header_id,
            org_id=org_query_id,
        )
        await enforce_rag_query_quota(getattr(current_user, "id", None), requested_units)
        if request.enable_generation:
            # Usage quotas (LLM usage accounting spec §4a): one flag turns generation on for every query. The
            # providers come from the resolved request, which carries the server's search defaults (TASK-13956).
            resolved_settings = _resolved_rag_settings(request, current_user, _BATCH_ROUND2_DEFAULT_FIELDS)
            await enforce_llm_quota(getattr(current_user, "id", None), provider=_rag_llm_providers(resolved_settings))

        admission_complete = True
        logger.info(
            f"Batch RAG search: {requested_units} queries, "
            f"user={current_user.username if current_user else 'anonymous'}"
        )

        start_time = time.time()

        # Set up database paths
        db_paths = {
            "media_db_path": media_db.db_path if media_db else None,
            "notes_db_path": chacha_db.db_path if chacha_db else None,
            "character_db_path": chacha_db.db_path if chacha_db else None,
            "kanban_db_path": _resolve_kanban_db_path(current_user, request.user_id),
            "prompts_db_path": getattr(prompts_db, "db_path_str", None) if prompts_db else None,
        }

        batch_bundle = _build_batch_request_bundle(
            request=request,
            db_paths=db_paths,
            current_user=current_user,
        )
        kwargs = dict(batch_bundle.pipeline_kwargs)
        kwargs["credential_runtime"] = credential_runtime
        checkpoint_id: Optional[str] = None
        checkpoint_manager = None
        checkpoint_state = None
        if request.enable_checkpoint:
            from tldw_Server_API.app.core.RAG.rag_service.checkpoint import CheckpointManager

            checkpoint_manager = CheckpointManager()
            checkpoint_config = _sanitize_checkpoint_config_for_persistence(kwargs)
            checkpoint_config["queries"] = list(request.queries)
            checkpoint_config["max_concurrent"] = request.max_concurrent
            checkpoint_metadata = _checkpoint_creation_metadata(credential_scope)
            if any(source in {"notes", "sql"} for source in (request.sources or ())):
                deletion_epoch = await asyncio.to_thread(_notes_deletion_epoch, str(current_user.id))
                if deletion_epoch is not None:
                    checkpoint_metadata["notes_deletion_epoch"] = deletion_epoch
            checkpoint_state = checkpoint_manager.create(
                "rag_batch",
                total_items=len(request.queries or []),
                config=checkpoint_config,
                metadata=checkpoint_metadata,
            )
            checkpoint_id = checkpoint_state.checkpoint_id
        # Process batch
        on_query_done = None
        saved_indices: set[int] = set()
        cp_lock = asyncio.Lock()
        if checkpoint_state is not None and checkpoint_manager is not None:
            cp_state_cell = [checkpoint_state]

            async def _on_query_done(
                query_index: int,
                query_text: str,
                result: Optional[Any],
                error: Optional[BaseException],
            ) -> None:
                errors = _checkpoint_error_codes(error=error, result=result)

                payload: dict[str, Any] = {
                    "query_index": int(query_index),
                    "query": query_text,
                    "status": "error" if errors else "ok",
                }
                if errors:
                    payload["errors"] = errors

                try:
                    async with cp_lock:
                        cp_state_cell[0] = checkpoint_manager.save_progress(
                            cp_state_cell[0],
                            payload,
                        )
                        saved_indices.add(int(query_index))
                except Exception as cp_err:  # noqa: BLE001 - checkpointing should not fail batch
                    logger.warning(f"Checkpoint incremental save failed: {cp_err}")

            on_query_done = _on_query_done

        results = await _unified_pipeline.unified_batch_pipeline(
            queries=request.queries,
            max_concurrent=request.max_concurrent,
            media_db=media_db,
            chacha_db=chacha_db,
            prompts_db=prompts_db,
            on_query_done=on_query_done,
            **kwargs
        )

        # Convert results
        responses = [_response_mapping.rag_result_to_response(_response_mapping.rag_result_from_unified_search_result(r)) for r in results]

        # Count successes and failures
        successful = sum(1 for r in results if not r.errors)
        failed = len(results) - successful

        total_time = time.time() - start_time

        # Each query in the batch counts as one RAG query unit.
        await _log_rag_queries_for_org(request_raw, current_user, units=requested_units)

        if checkpoint_state is not None and checkpoint_manager is not None:
            missing_results: list[dict[str, Any]] = []
            for idx, res in enumerate(results):
                if idx in saved_indices:
                    continue
                errors = _checkpoint_error_codes(
                    error=res if isinstance(res, BaseException) else None,
                    result=res,
                )
                payload: dict[str, Any] = {
                    "query_index": int(idx),
                    "query": request.queries[idx] if idx < len(request.queries) else "",
                    "status": "error" if errors else "ok",
                }
                if errors:
                    payload["errors"] = errors
                missing_results.append(payload)
            if missing_results:
                try:
                    checkpoint_state = checkpoint_manager.save_batch_progress(
                        checkpoint_state,
                        missing_results,
                    )
                except Exception as cp_err:  # noqa: BLE001
                    logger.warning(f"Checkpoint final save failed: {cp_err}")

        return UnifiedBatchResponse(
            results=responses,
            total_queries=requested_units,
            successful=successful,
            failed=failed,
            total_time=total_time,
            checkpoint_id=checkpoint_id,
        )

    except _RAG_PROVIDER_FAILURES as exc:
        raise_detached_error(_rag_provider_http_exception(exc))
    except Exception as exc:  # noqa: BLE001 - pass through admission decisions only
        if not admission_complete and isinstance(exc, HTTPException):
            # FastAPI builds a new error response from the exception's headers.
            exc.headers = {**_billing_deps.billing_headers(response), **(exc.headers or {})}
            raise
        logger.error("Batch RAG search failed due to an internal error")
        raise_detached_error(
            HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Batch search failed due to an internal error.",
            )
        )
    finally:
        await credential_runtime.close()


@router.get(
    "/simple",
    summary="Simple Search",
    description="""
    Simplified search endpoint for basic use cases.

    Uses sensible defaults:
    - Caching enabled
    - Reranking enabled
    - No query expansion
    """,
    response_description="Search results",
    dependencies=[
        Depends(check_rate_limit),
        Depends(RequirePermission(MEDIA_READ)),
        Depends(require_within_limit(LimitCategory.RAG_QUERIES_DAY, 1)),
        Depends(require_rag_query_quota(1)),
    ]
)
async def simple_search_endpoint(
    request: Request,
    query: str,
    top_k: int = 10,
    sources: Optional[list[str]] = None,
    current_user: User = Depends(get_request_user),
    media_db: Any = Depends(get_media_db_for_user),
    chacha_db: CharactersRAGDB = Depends(get_chacha_db_for_user),
):
    """
    Simple search for basic use cases.
    """
    started = time.perf_counter()
    count: int | None = None
    try:
        credential_runtime = _build_credential_runtime(request, current_user)
    except _RAG_PROVIDER_FAILURES as exc:
        raise_detached_error(_rag_provider_http_exception(exc))

    try:
        # Topic monitoring (non-blocking)
        try:
            from tldw_Server_API.app.core.Monitoring.topic_monitoring_service import get_topic_monitoring_service
            mon = get_topic_monitoring_service()
            uid = str(current_user.username)
            mon.schedule_evaluate_and_alert(
                user_id=uid,
                text=query,
                source="rag.simple_search",
                scope_type="user",
                scope_id=uid,
            )
        except Exception:  # noqa: BLE001 - topic monitoring should not break requests
            logger.debug("Topic monitoring in simple search failed; continuing")

        # Use the simple_search wrapper
        effective_sources = sources or ["media_db", "notes", "characters"]
        documents = await simple_search(
            query,
            top_k,
            sources=effective_sources,
            media_db=media_db,
            chacha_db=chacha_db,
            media_db_path=(media_db.db_path if media_db else None),
            notes_db_path=(chacha_db.db_path if chacha_db else None),
            character_db_path=(chacha_db.db_path if chacha_db else None),
            kanban_db_path=_resolve_kanban_db_path(current_user),
            user_id=_resolve_implicit_feedback_user_id(None, current_user),
            credential_runtime=credential_runtime,
        )

        # Best-effort RAG query logging (counts as a single query).
        await _log_rag_queries_for_org(request, current_user, units=1)

        normalized_docs = []
        for doc in documents:
            if isinstance(doc, dict):
                normalized_docs.append({
                    "id": doc.get("id"),
                    "content": doc.get("content"),
                    "metadata": doc.get("metadata") or {},
                    "score": doc.get("score", 0.0),
                })
            else:
                normalized_docs.append({
                    "id": getattr(doc, "id", None),
                    "content": getattr(doc, "content", None),
                    "metadata": getattr(doc, "metadata", {}) or {},
                    "score": getattr(doc, "score", 0.0),
                })

        count = len(normalized_docs)
        return {
            "query": query,
            "documents": normalized_docs,
            "count": len(normalized_docs)
        }

    except _RAG_PROVIDER_FAILURES as exc:
        raise_detached_error(_rag_provider_http_exception(exc))
    except HTTPException as exc:
        _raise_search_http_error(exc)
    except Exception:  # noqa: BLE001 - expose only a detached, bounded failure
        logger.error("Simple search failed")
        raise_detached_error(HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Search failed due to an internal error.",
        ))
    finally:
        await credential_runtime.close()
        _log_rag_search_request(request, "simple", query, started, count)


@router.post(
    "/batch/resume/{checkpoint_id}",
    response_model=UnifiedBatchResponse,
    summary="Resume interrupted batch",
    description="Resume a batch RAG operation from a checkpoint.",
    dependencies=[
        Depends(check_rate_limit),
        Depends(RequirePermission(MEDIA_READ)),
    ],
)
async def resume_batch_endpoint(
    checkpoint_id: str,
    request_raw: Request,
    response: Response,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_request_user),
    principal: AuthPrincipal = Depends(get_auth_principal),
    media_db: Any = Depends(get_media_db_for_user),
    chacha_db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    prompts_db: PromptsDatabase = Depends(get_prompts_db_for_user),
):
    """Resume a batch RAG operation from a previously saved checkpoint."""
    credential_runtime: _provider_credential_runtime.ProviderCredentialRuntime | None = None
    owner_resource_stack = ExitStack()

    try:
        from tldw_Server_API.app.core.RAG.rag_service.checkpoint import CheckpointManager

        manager = CheckpointManager()
        checkpoint = manager.load_by_id(checkpoint_id)
        credential_scope = await _checkpoint_resume_credential_scope(
            checkpoint,
            principal,
        )
        if any(source in {"notes", "sql"} for source in (checkpoint.config.get("sources") or ())):
            deletion_epoch = await asyncio.to_thread(_notes_deletion_epoch, str(credential_scope[0]))
            if deletion_epoch != (checkpoint.metadata or {}).get("notes_deletion_epoch"):
                raise HTTPException(status_code=409, detail="Restart Notes retrieval after permanent deletion.")

        if checkpoint.is_complete:
            return UnifiedBatchResponse(
                results=[],
                total_queries=checkpoint.total_items,
                successful=checkpoint.completed_items,
                failed=0,
                total_time=0.0,
            )

        # Extract remaining queries from config
        all_queries: list[str] = checkpoint.config.get("queries", [])
        total_queries = len(all_queries)

        def _completed_indices_from_checkpoint() -> set[int]:
            indices: set[int] = set()
            for entry in checkpoint.results or []:
                if not isinstance(entry, dict):
                    continue
                status = entry.get("status")
                if status == "in_progress":
                    continue
                raw_idx = entry.get("query_index")
                if isinstance(raw_idx, str):
                    try:
                        raw_idx = int(raw_idx)
                    except (TypeError, ValueError):
                        raw_idx = None
                if isinstance(raw_idx, int) and 0 <= raw_idx < total_queries:
                    indices.add(raw_idx)
            if not indices and checkpoint.completed_items:
                count = min(checkpoint.completed_items, total_queries)
                indices.update(range(count))
            return indices

        completed_indices = _completed_indices_from_checkpoint()
        remaining_indices = [i for i in range(total_queries) if i not in completed_indices]
        remaining_queries = [all_queries[i] for i in remaining_indices]

        if not remaining_queries:
            return UnifiedBatchResponse(
                results=[],
                total_queries=checkpoint.total_items,
                successful=checkpoint.completed_items,
                failed=0,
                total_time=0.0,
            )

        owner_user_id = credential_scope[0]
        execution_user = current_user
        execution_media_db = media_db
        execution_chacha_db = chacha_db
        execution_prompts_db = prompts_db
        if owner_user_id is not None:
            execution_user = User(
                id=owner_user_id,
                username=f"checkpoint-owner-{owner_user_id}",
                email=None,
            )
            try:
                owner_resource_stack.enter_context(
                    scoped_context(
                        user_id=owner_user_id,
                        org_ids=credential_scope[2],
                        team_ids=credential_scope[1],
                        active_org_id=(
                            credential_scope[2][0]
                            if len(credential_scope[2]) == 1
                            else None
                        ),
                        active_team_id=(
                            credential_scope[1][0]
                            if len(credential_scope[1]) == 1
                            else None
                        ),
                        is_admin=False,
                    )
                )
                execution_media_db = owner_resource_stack.enter_context(
                    _DB_Deps.managed_media_db_for_owner(owner_user_id)
                )
                execution_chacha_db = await _ChaCha_Notes_DB_Deps.get_chacha_db_for_owner(owner_user_id)
                execution_prompts_db = await _Prompts_DB_Deps.get_prompts_db_for_user(
                    request_raw,
                    execution_user,
                )
            except Exception:  # noqa: BLE001 - owner resources must fail closed
                logger.warning("Checkpoint owner resources are unavailable")
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="checkpoint_owner_resources_unavailable",
                ) from None

        credential_runtime = _build_credential_runtime_for_scope(
            user_id=credential_scope[0],
            team_ids=credential_scope[1],
            org_ids=credential_scope[2],
            trusted_base_url_override=credential_scope[3],
        )

        max_concurrent = checkpoint.config.get("max_concurrent", 5)
        resume_config = dict(checkpoint.config)
        if owner_user_id is not None:
            resume_config["user_id"] = str(owner_user_id)
            resume_config["feedback_user_id"] = str(owner_user_id)
        if bool(resume_config.get("enable_generation")):
            # Usage quotas (LLM usage accounting spec §4a): the saved request generates answers,
            # and the work runs for the checkpoint's owner.
            await enforce_llm_quota(getattr(execution_user, "id", None), provider=_rag_llm_providers(resume_config))

        db_paths = {
            "media_db_path": execution_media_db.db_path if execution_media_db else None,
            "notes_db_path": execution_chacha_db.db_path if execution_chacha_db else None,
            "character_db_path": execution_chacha_db.db_path if execution_chacha_db else None,
            "kanban_db_path": _resolve_kanban_db_path(
                execution_user,
                resume_config.get("user_id"),
            ),
            "prompts_db_path": (
                getattr(execution_prompts_db, "db_path_str", None)
                if execution_prompts_db
                else None
            ),
        }
        resume_request = _build_resume_batch_request(
            resume_config,
            remaining_queries=remaining_queries,
            max_concurrent=max_concurrent,
        )
        batch_bundle = _build_batch_request_bundle(
            request=resume_request,
            db_paths=db_paths,
            current_user=execution_user,
        )
        kwargs = dict(batch_bundle.pipeline_kwargs)
        kwargs["credential_runtime"] = credential_runtime

        start_time = time.time()

        # Track checkpoint state for incremental saves via per-query callback
        _cp_state = [checkpoint]  # mutable cell to update from closure
        _saved_indices: set[int] = set()
        _cp_lock = asyncio.Lock()

        async def _on_query_done(
            query_index: int,
            query_text: str,
            result: Optional[Any],
            error: Optional[BaseException],
        ) -> None:
            """Save checkpoint progress incrementally per completed query."""
            errors = _checkpoint_error_codes(error=error, result=result)

            payload: dict[str, Any] = {
                "query_index": int(query_index),
                "query": query_text,
                "status": "error" if errors else "ok",
            }
            if errors:
                payload["errors"] = errors

            try:
                async with _cp_lock:
                    _cp_state[0] = manager.save_progress(_cp_state[0], payload)
                    _saved_indices.add(int(query_index))
            except Exception as _cp_err:  # noqa: BLE001 - checkpoint should not fail request
                logger.warning(f"Checkpoint incremental save failed: {_cp_err}")

        results = await _unified_pipeline.unified_batch_pipeline(
            queries=remaining_queries,
            max_concurrent=max_concurrent,
            on_query_done=_on_query_done,
            query_indices=remaining_indices,
            media_db=execution_media_db,
            chacha_db=execution_chacha_db,
            prompts_db=execution_prompts_db,
            **kwargs,
        )

        responses = [_response_mapping.rag_result_to_response(_response_mapping.rag_result_from_unified_search_result(r)) for r in results]
        successful = sum(1 for r in results if not r.errors)
        failed = len(results) - successful
        total_time = time.time() - start_time

        # Final checkpoint update for any queries not captured by incremental saves
        missing_results: list[dict[str, Any]] = []
        for local_idx, global_idx in enumerate(remaining_indices):
            if global_idx in _saved_indices:
                continue
            res = results[local_idx] if local_idx < len(results) else None
            errors = _checkpoint_error_codes(
                error=res if isinstance(res, BaseException) else None,
                result=res,
            )
            payload: dict[str, Any] = {
                "query_index": int(global_idx),
                "query": remaining_queries[local_idx] if local_idx < len(remaining_queries) else "",
                "status": "error" if errors else "ok",
            }
            if errors:
                payload["errors"] = errors
            missing_results.append(payload)
        if missing_results:
            manager.save_batch_progress(_cp_state[0], missing_results)

        return UnifiedBatchResponse(
            results=responses,
            total_queries=len(remaining_queries),
            successful=successful,
            failed=failed,
            total_time=total_time,
        )
    except _RAG_PROVIDER_FAILURES as exc:
        raise_detached_error(_rag_provider_http_exception(exc))
    except HTTPException:
        raise
    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Checkpoint '{checkpoint_id}' not found.",
        ) from None
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        ) from e
    except Exception as e:
        logger.error(f"Batch resume error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Batch resume failed due to an internal error.",
        ) from e
    finally:
        try:
            if credential_runtime is not None:
                await credential_runtime.close()
        finally:
            try:
                owner_resource_stack.close()
            except Exception:  # noqa: BLE001 - cleanup must not leak backend details
                logger.warning("Checkpoint owner resource cleanup failed")


@router.post(
    "/search/stream",
    summary="Unified RAG Streaming Search",
    description="Stream generated answer chunks with optional incremental claim overlay events (NDJSON)",
    dependencies=[
        Depends(check_rate_limit),
        Depends(RequirePermission(MEDIA_READ)),
        Depends(require_within_limit(LimitCategory.RAG_QUERIES_DAY, 1)),
        Depends(require_rag_query_quota(1)),
    ],
    response_class=StreamingResponse,
    responses={
        200: {
            "description": "NDJSON stream of unified RAG search events",
            "content": {"application/x-ndjson": {}},
        },
    },
)
async def unified_search_stream_endpoint(
    request_raw: Request,
    request: UnifiedRAGRequest,
    current_user: User = Depends(get_request_user),
    media_db: Any = Depends(get_media_db_for_user),
    chacha_db: CharactersRAGDB = Depends(get_chacha_db_for_user),
    prompts_db: PromptsDatabase = Depends(get_prompts_db_for_user),
    collections_db: CollectionsDatabase = Depends(get_collections_db_for_user),
):
    if not request.enable_generation:
        raise HTTPException(status_code=400, detail="enable_generation must be true for streaming.")
    # Usage quotas (LLM usage accounting spec §4a), before the streaming response starts. The providers come
    # from the resolved request, which carries a profile's switches and the server's search defaults (TASK-13956).
    resolved_settings = _resolved_rag_settings(request, current_user)
    await enforce_llm_quota(
        getattr(current_user, "id", None), provider=_rag_llm_providers(resolved_settings, stream=True)
    )
    request = _apply_media_collection_scope(request, collections_db)

    # Streaming search counts as a single RAG query.
    await _log_rag_queries_for_org(request_raw, current_user, units=1)

    shared_db_paths = {
        "media_db_path": media_db.db_path if media_db else None,
        "notes_db_path": chacha_db.db_path if chacha_db else None,
        "character_db_path": chacha_db.db_path if chacha_db else None,
        "kanban_db_path": None,
        "prompts_db_path": getattr(prompts_db, "db_path_str", None) if prompts_db else None,
    }
    stream_bundle = _build_standard_request_bundle(
        request,
        current_user=current_user,
        db_paths=shared_db_paths,
        media_db=media_db,
        chacha_db=chacha_db,
        prompts_db=prompts_db,
    )
    resolved_request = stream_bundle.resolved_request
    kanban_db_path = _resolve_kanban_db_path(current_user, resolved_request.user_id)
    stream_pipeline_kwargs = dict(stream_bundle.pipeline_kwargs)
    stream_pipeline_kwargs["kanban_db_path"] = kanban_db_path
    stream_pipeline_kwargs["prompts_db_path"] = getattr(prompts_db, "db_path_str", None) if prompts_db else None
    stream_pipeline_kwargs["prompts_db"] = prompts_db
    stream_pipeline_kwargs["resolved_request"] = resolved_request
    stream_pipeline_kwargs["retrieval_plan"] = stream_bundle.retrieval_plan
    request_defaults = {
        "claims_concurrency": request.claims_concurrency,
        "claims_max": request.claims_max,
        "claims_top_k": request.claims_top_k,
        "debug_mode": request.debug_mode,
        "enable_claims": request.enable_claims,
        "explain_only": getattr(request, "explain_only", False),
        "fts_level": request.fts_level,
        "generation_model": request.generation_model,
        "generation_prompt": request.generation_prompt,
        "generation_provider": request.generation_provider,
        "hybrid_alpha": request.hybrid_alpha,
        "max_generation_tokens": request.max_generation_tokens,
        "top_k": request.top_k,
    }
    base_stream_context = {
        **stream_pipeline_kwargs,
        "build_agentic_execution_context": build_agentic_execution_context,
        "generate_streaming_response": generate_streaming_response,
        "request_defaults": request_defaults,
    }

    async def event_generator():
        credential_runtime: _provider_credential_runtime.ProviderCredentialRuntime | None = None
        claims_tasks: set[asyncio.Task] = set()
        rag_stream: Any = None
        output_emitted = False
        try:
            credential_runtime = _build_credential_runtime(request_raw, current_user)
            rag_stream = _streaming_executor.stream_rag_events(
                resolved_request=resolved_request,
                retrieval_plan=stream_bundle.retrieval_plan,
                standard_pipeline=_unified_pipeline.unified_rag_pipeline,
                agentic_pipeline=_agentic_chunker.agentic_rag_pipeline,
                extra_context={
                    **base_stream_context,
                    "claims_tasks": claims_tasks,
                    "credential_runtime": credential_runtime,
                },
            )
            async for event in rag_stream:
                if event.get("type") == "delta" and bool(event.get("text")):
                    output_emitted = True
                yield json.dumps(_sanitize_rag_stream_event(event)) + "\n"
        except asyncio.CancelledError:
            raise
        except _RAG_PROVIDER_FAILURES as exc:
            provider_event = rag_provider_error_event(
                exc,
                upstream_dispatched=credential_runtime is not None,
                output_emitted=output_emitted,
            )
            if provider_event is not None:
                yield json.dumps(_sanitize_rag_stream_event(provider_event)) + "\n"
        except Exception:  # noqa: BLE001 - stream initialization must return bounded details
            logger.error("RAG stream initialization failed")
            yield json.dumps(
                _sanitize_rag_stream_event(
                    rag_internal_error_event(
                        upstream_dispatched=credential_runtime is not None,
                        output_emitted=output_emitted,
                    )
                )
            ) + "\n"
        finally:
            try:
                if rag_stream is not None:
                    await close_provider_stream(rag_stream)
            finally:
                try:
                    if claims_tasks:
                        from tldw_Server_API.app.core.RAG.rag_service.stream_claims import drain_stream_claims

                        await drain_stream_claims(claims_tasks)
                finally:
                    if credential_runtime is not None:
                        await credential_runtime.close()

    # lgtm[py/stack-trace-exposure]: stream events are sanitized before serialization.
    return StreamingResponse(event_generator(), media_type="application/x-ndjson")


@router.get(
    "/advanced",
    summary="Advanced Search",
    description="""
    Advanced search with commonly used features enabled.

    Automatically enables:
    - Query expansion
    - Citations
    - Answer generation
    - Table processing
    - Performance analysis
    """,
    response_description="Full search results with analysis",
    dependencies=[Depends(check_rate_limit), Depends(RequirePermission(MEDIA_READ))]
)
async def advanced_search_endpoint(
    request: Request,
    query: str,
    with_citations: bool = True,
    with_answer: bool = True,
    current_user: User = Depends(get_request_user),
    media_db: Any = Depends(get_media_db_for_user),
    chacha_db: CharactersRAGDB = Depends(get_chacha_db_for_user)
):
    """
    Advanced search with common features enabled.
    """
    owner = _authenticated_retrieval_owner(current_user)
    if with_answer:
        # Usage quotas (LLM usage accounting spec §4a): answer generation is checked before any work. Its only
        # LLM call is the answer, on the default provider (advanced_search turns on no other LLM stage).
        await enforce_llm_quota(getattr(current_user, "id", None), provider=_rag_llm_providers({}))
    started = time.perf_counter()
    count: int | None = None
    try:
        credential_runtime = _build_credential_runtime(request, current_user)
    except _RAG_PROVIDER_FAILURES as exc:
        raise_detached_error(_rag_provider_http_exception(exc))

    try:
        # Topic monitoring (non-blocking)
        try:
            from tldw_Server_API.app.core.Monitoring.topic_monitoring_service import get_topic_monitoring_service
            mon = get_topic_monitoring_service()
            uid = str(current_user.username)
            mon.schedule_evaluate_and_alert(
                user_id=uid,
                text=query,
                source="rag.advanced_search",
                scope_type="user",
                scope_id=uid,
            )
        except Exception:  # noqa: BLE001 - topic monitoring should not break requests
            logger.debug("Topic monitoring in advanced search failed; continuing")

        # Set up database paths
        db_paths = {
            "media_db_path": media_db.db_path if media_db else None,
            "notes_db_path": chacha_db.db_path if chacha_db else None,
            "character_db_path": chacha_db.db_path if chacha_db else None,
            "kanban_db_path": _resolve_kanban_db_path(current_user),
        }

        # Use the advanced_search wrapper
        result = await advanced_search(
            query=query,
            user_id=owner,
            with_citations=with_citations,
            with_answer=with_answer,
            media_db=media_db,
            chacha_db=chacha_db,
            credential_runtime=credential_runtime,
            **db_paths
        )

        response = _public_search_response(result)
        count = len(getattr(response, "documents", ()))
        return response

    except _RAG_PROVIDER_FAILURES as exc:
        raise_detached_error(_rag_provider_http_exception(exc))
    except HTTPException as exc:
        _raise_search_http_error(exc)
    except Exception:  # noqa: BLE001 - expose only a detached, bounded failure
        logger.error("Advanced search failed")
        raise_detached_error(HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Search failed due to an internal error.",
        ))
    finally:
        await credential_runtime.close()
        _log_rag_search_request(request, "advanced", query, started, count)


@router.get(
    "/features",
    summary="List Available Features",
    description="Get a list of all available features in the unified pipeline",
    response_description="Feature list with descriptions",
    dependencies=[Depends(get_request_user)],
)
async def list_features():
    """
    List all available features in the unified pipeline.
    """
    features_out = {
        "query_expansion": {
                "description": "Expand queries with synonyms, acronyms, domain terms, and entities",
                "parameters": ["expand_query", "expansion_strategies", "spell_check"]
        },
        "caching": {
                "description": "Semantic caching with adaptive thresholds",
                "parameters": ["enable_cache", "cache_threshold", "adaptive_cache"]
        },
        "security": {
                "description": "PII detection, content filtering, and access control",
                "parameters": ["enable_security_filter", "detect_pii", "redact_pii", "sensitivity_level"]
        },
        "citations": {
                "description": "Generate citations in various formats",
                "parameters": ["enable_citations", "citation_style", "include_page_numbers"]
        },
        "generation": {
                "description": "Generate answers from retrieved context",
                "parameters": [
                    "enable_generation",
                    "generation_provider",
                    "generation_model",
                    "generation_prompt",
                    "enable_pre_retrieval_clarification",
                    "clarification_timeout_sec",
                ]
        },
        "reranking": {
                "description": "Rerank documents for better relevance",
                "parameters": ["enable_reranking", "reranking_strategy", "rerank_top_k"]
        },
        "feedback": {
                "description": "Collect and apply user feedback",
                "parameters": ["collect_feedback", "feedback_user_id", "apply_feedback_boost"]
        },
        "monitoring": {
                "description": "Performance monitoring and observability",
                "parameters": ["enable_monitoring", "enable_observability", "trace_id"]
        },
        "table_processing": {
                "description": "Extract and process tables from documents",
                "parameters": ["enable_table_processing", "table_method"]
        },
        "vlm_late_chunking": {
                "description": "Add VLM-derived hints (tables/images) as late chunks from PDFs",
                "parameters": [
                    "enable_vlm_late_chunking",
                    "vlm_backend",
                    "vlm_detect_tables_only",
                    "vlm_max_pages",
                    "vlm_late_chunk_top_k_docs"
                ]
        },
        "enhanced_chunking": {
                "description": "Advanced document chunking with parent context",
                "parameters": ["enable_enhanced_chunking", "chunk_type_filter", "enable_parent_expansion"]
        },
        "batch_processing": {
                "description": "Process multiple queries concurrently",
                "parameters": ["enable_batch", "batch_queries", "batch_concurrent"]
        },
        "resilience": {
                "description": "Fault tolerance with retries and circuit breakers",
                "parameters": [
                    "enable_resilience",
                    "retry_attempts",
                    "circuit_breaker",
                    "enable_research_action_dedup",
                ]
        }
    }

    # Compute totals dynamically
    total_features = len(features_out)
    total_parameters = sum(len(v.get("parameters", [])) for v in features_out.values())

    return {
        "features": features_out,
        "total_features": total_features,
        "total_parameters": total_parameters
    }


@router.get(
    "/health/simple",
    summary="Unified Health (Simple)",
    description="Lightweight health check for the unified RAG pipeline",
    response_description="Health status",
    dependencies=[Depends(check_rate_limit)]
)
async def unified_health_simple(request: Request):
    """
    Health check for the unified pipeline.
    """
    try:
        # Test basic search functionality
        test_result = await simple_search("test", top_k=1)

        return {
            "status": "healthy",
            "pipeline": "unified",
            "version": "1.0.0",
            "test_successful": len(test_result) >= 0
        }
    except Exception as e:  # noqa: BLE001 - health check should not fail unexpectedly
        logger.error(f"Health check failed: {e}")
        return {
            "status": "unhealthy",
            "pipeline": "unified",
            "version": "1.0.0",
            "error": "AN ERROR HAS OCCURRED - RAG HEALTH CHECK FAILED - SEE SERVER LOGS",
        }
