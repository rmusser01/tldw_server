# embeddings_v5_production_enhanced.py
# Enhanced version with circuit breaker pattern and improved error recovery
"""
Production-ready OpenAI-compatible embeddings API with circuit breaker.

Key enhancements over v5:
- Circuit breaker pattern for fault tolerance
- Improved connection cleanup on failures
- Better error recovery mechanisms
- Enhanced monitoring and observability
"""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager, suppress
from datetime import datetime
from typing import Any

import numpy as np
import redis.asyncio as aioredis
from fastapi import APIRouter, BackgroundTasks, Body, Depends, Header, HTTPException, Query, Request, Response, status
from fastapi.responses import JSONResponse, StreamingResponse
from loguru import logger
from pydantic import BaseModel, Field

import tldw_Server_API.app.api.v1.API_Deps.Audit_DB_Deps as _Audit_DB_Deps
import tldw_Server_API.app.api.v1.utils.embeddings_requests as _requests
import tldw_Server_API.app.core.config as _config
import tldw_Server_API.app.core.Embeddings.ChromaDB_Library as _ChromaDB_Library
import tldw_Server_API.app.core.Embeddings.engine_execution as _engine_execution
import tldw_Server_API.app.core.Embeddings.provider_runtime as _runtime
import tldw_Server_API.app.core.Embeddings.request_execution as _execution
import tldw_Server_API.app.core.Embeddings.request_policy as _policy
import tldw_Server_API.app.core.Infrastructure.redis_factory as _redis_factory
import tldw_Server_API.app.core.Streaming.streams as _streams
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    RequirePermission,
    RequireRole,
    User,
    get_request_user,
    rbac_rate_limit,
)
from tldw_Server_API.app.api.v1.API_Deps.billing_deps import require_within_limit
from tldw_Server_API.app.api.v1.schemas.embeddings_models import CreateEmbeddingRequest, CreateEmbeddingResponse
from tldw_Server_API.app.core.Audit.unified_audit_service import AuditContext, AuditEventCategory, AuditEventType
from tldw_Server_API.app.core.AuthNZ.permissions import EMBEDDINGS_ADMIN, SYSTEM_CONFIGURE
from tldw_Server_API.app.core.Billing.enforcement import LimitCategory
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager
from tldw_Server_API.app.core.Embeddings.dlq_crypto import decrypt_payload_if_present
from tldw_Server_API.app.core.Embeddings.messages import validate_schema
from tldw_Server_API.app.core.Embeddings.provider_runtime import (
    _EMBEDDINGS_NONCRITICAL_EXCEPTIONS,
    EmbeddingProvider,
    get_or_create_counter,
    get_or_create_gauge,
)
from tldw_Server_API.app.core.Infrastructure.circuit_breaker import registry as circuit_breaker_registry
from tldw_Server_API.app.core.Logging.log_context import ensure_request_id, ensure_traceparent, get_ps_logger
from tldw_Server_API.app.core.testing import env_flag_enabled

# DLQ/admin metrics
dlq_requeued_total = get_or_create_counter(
    'embedding_dlq_requeued_total',
    'Number of DLQ items requeued via admin API',
    ['queue_name', 'status']
)
dlq_requeue_errors_total = get_or_create_counter(
    'embedding_dlq_requeue_errors_total',
    'Errors during DLQ requeue operations',
    ['queue_name', 'error_type']
)

# Orchestrator observability metrics
orchestrator_sse_connections = get_or_create_gauge(
    'orchestrator_sse_connections',
    'Current number of active SSE connections to orchestrator'
)

orchestrator_sse_disconnects_total = get_or_create_counter(
    'orchestrator_sse_disconnects_total',
    'Total number of SSE disconnect events from orchestrator',
    []
)

orchestrator_summary_failures_total = get_or_create_counter(
    'orchestrator_summary_failures_total',
    'Total number of summary failures (fallbacks returned)',
    []
)


# ============================================================================
# Configuration and Constants
# ============================================================================


EMBEDDING_MODEL_WARMUP_FAILED_DETAIL = "Warmup failed"
EMBEDDING_MODEL_DOWNLOAD_FAILED_DETAIL = "Download failed"


# ============================================================================
# Redis helpers for DLQ admin endpoints
# ============================================================================


def _dlq_stream_name(stage: str) -> str:
    stage = stage.strip().lower()
    if stage not in {"chunking", "embedding", "storage", "content"}:
        raise HTTPException(status_code=400, detail="Invalid stage; must be one of chunking|embedding|storage|content")
    return f"embeddings:{stage}:dlq"

def _live_stream_name(stage: str) -> str:
    stage = stage.strip().lower()
    if stage not in {"chunking", "embedding", "storage", "content"}:
        raise HTTPException(status_code=400, detail="Invalid stage; must be one of chunking|embedding|storage|content")
    return f"embeddings:{stage}"


# Provider models configuration
PROVIDER_MODELS = {
    EmbeddingProvider.OPENAI: [
        "text-embedding-ada-002",
        "text-embedding-3-small",
        "text-embedding-3-large"
    ],
    EmbeddingProvider.COHERE: [
        "embed-english-v3.0",
        "embed-multilingual-v3.0"
    ],
    EmbeddingProvider.HUGGINGFACE: [
        "sentence-transformers/all-MiniLM-L6-v2",
        "sentence-transformers/all-mpnet-base-v2",
        "intfloat/multilingual-e5-large-instruct",
        "Qwen/Qwen3-Embedding-0.6B",
        # Newly added supported models
        "NovaSearch/stella_en_1.5B_v5",
        "NovaSearch/stella_en_400M_v5",
        "jinaai/jina-embeddings-v4",
        "intfloat/multilingual-e5-large",
        "mixedbread-ai/mxbai-embed-large-v1",
        "jinaai/jina-embeddings-v3",
        "BAAI/bge-large-en-v1.5",
        "BAAI/bge-small-en-v1.5",
    ],
    EmbeddingProvider.MLX: [],
}


def _chroma_manager_for_user(user: User) -> ChromaDBManager:
    cfg = _config.settings.get("EMBEDDING_CONFIG", {}).copy()
    try:
        user_db_base_dir = str(DatabasePaths.get_user_db_base_dir())
    except Exception as exc:  # noqa: BLE001 - canonical storage failures must fail closed
        logger.error(
            "Canonical user DB base resolution failed ({})",
            type(exc).__name__,
        )
        raise
    cfg["USER_DB_BASE_DIR"] = user_db_base_dir
    user_id = getattr(user, "id", None) or _config.settings.get("SINGLE_USER_FIXED_ID", "1")
    return _ChromaDB_Library.ChromaDBManager(user_id=str(user_id), user_embedding_config=cfg)


@asynccontextmanager
async def _embeddings_router_lifespan(app):
    # Startup
    logger.info("Starting embeddings service v5 enhanced (with circuit breaker)")
    await _runtime.embedding_cache.start_cleanup_task()
    if not _engine_execution.EMBEDDINGS_AVAILABLE:
        logger.error("Embeddings implementation not available - service will not function")
    try:
        ci = os.getenv("CI", "").lower() == "true"
        auto_dl = os.getenv("AUTO_DOWNLOAD_MODELS", "true").lower() == "true"
        if ci and auto_dl:
            async def _preload_models_on_startup():
                try:
                    cfg = _config.settings.get("EMBEDDING_CONFIG", {}) or {}
                    preload_list = []
                    env_models = os.getenv("PRELOAD_EMBEDDING_MODELS")
                    if env_models:
                        preload_list.extend([m.strip() for m in env_models.split(",") if m.strip()])
                    try:
                        cfg_preload = cfg.get("preload_models", []) or []
                        if isinstance(cfg_preload, list):
                            preload_list.extend([str(m).strip() for m in cfg_preload if str(m).strip()])
                    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
                        pass
                    default_model = cfg.get("embedding_model") or cfg.get("default_model_id") or "sentence-transformers/all-MiniLM-L6-v2"
                    default_provider = cfg.get("embedding_provider") or "huggingface"
                    if default_model:
                        if ":" in default_model:
                            preload_list.append(default_model)
                        else:
                            preload_list.append(f"{default_provider}:{default_model}")
                    seen = set()
                    final_models = []
                    for m in preload_list:
                        if m and m not in seen:
                            seen.add(m)
                            final_models.append(m)
                    if final_models:
                        logger.info(f"CI detected; preloading {len(final_models)} embedding model(s): {final_models}")
                        for full in final_models:
                            try:
                                if ":" in full:
                                    prov, mdl = full.split(":", 1)
                                    provider = prov.strip().lower()
                                    model = mdl.strip()
                                else:
                                    model = full.strip()
                                    provider = _policy.guess_provider_for_model(model)
                                if not _policy.is_model_allowed(provider, model):
                                    logger.warning(f"Skipping preload for disallowed model {provider}:{model}")
                                    continue
                                if provider == "openai" and not _config.settings.get("OPENAI_API_KEY"):
                                    logger.info("Skipping OpenAI preload due to missing OPENAI_API_KEY")
                                    continue
                                await _runtime.create_embeddings_batch_async(texts=["ci preload"], provider=provider, model_id=model)
                                logger.info(f"Preloaded model {provider}:{model}")
                            except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as e:
                                logger.warning(f"Failed to preload model {full}: {e}")
                except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as e:
                    logger.error(f"Unexpected error during preload task: {e}")
            asyncio.create_task(_preload_models_on_startup())
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"Failed to schedule model preloads: {e}")
    logger.info("Embeddings service started successfully")

    try:
        yield
    finally:
        # Shutdown
        logger.info("Shutting down embeddings service")
        await _runtime.embedding_cache.stop_cleanup_task()
        await _runtime.connection_manager.close_all()
        logger.info("Embeddings service shutdown complete")

router = APIRouter(
    tags=["embeddings"],
    responses={
        401: {"description": "Unauthorized"},
        403: {"description": "Forbidden"},
        429: {"description": "Rate limit exceeded"},
        500: {"description": "Internal server error"},
        503: {"description": "Service unavailable"}
    },
    lifespan=_embeddings_router_lifespan,
)

# ============================================================================
# Helper Functions
# ============================================================================


# ---------------------------------------------------------------------------
# On-demand vector compaction (admin only)
# ---------------------------------------------------------------------------

class CompactorRunRequest(BaseModel):
    user_id: str | None = Field(default=None, description="Target user_id; defaults to current admin in single-user mode")
    media_db_path: str | None = Field(default=None, description="Override path to the per-user media database; defaults to settings")


class CompactorRunResponse(BaseModel):
    user_id: str
    collections_touched: int
    ts: float


@router.post(
    "/embeddings/compactor/run",
    response_model=CompactorRunResponse,
    summary="Run a one-shot vector compaction for a user (admin only)",
    dependencies=[Depends(RequirePermission(EMBEDDINGS_ADMIN))],
)
async def run_compactor_once(
    req: CompactorRunRequest,
    current_user: User = Depends(get_request_user),
):
    try:
        # Lazy import to avoid heavy imports on module import
        from tldw_Server_API.app.core.Embeddings.services.vector_compactor import (
            compact_once as _compact_once,  # type: ignore
        )
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as exc:
        logger.exception("Compactor module import failed")
        raise HTTPException(status_code=503, detail="Compactor unavailable") from exc
    uid = str(req.user_id or current_user.id)
    try:
        touched = await _compact_once(uid, db_path=req.media_db_path or None)
        return CompactorRunResponse(user_id=uid, collections_touched=int(touched or 0), ts=datetime.utcnow().timestamp())
    except HTTPException:
        raise
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as e:
        logger.exception(
            "Compactor run failed for user '{}' with db_path_override={}",
            uid,
            bool(req.media_db_path),
        )
        raise HTTPException(status_code=500, detail="Compactor run failed") from e

# ============================================================================
# Public Configuration Endpoint
# ============================================================================

@router.get("/embeddings/providers-config", summary="List configured embedding providers and models")
async def get_embeddings_providers_config(current_user: User = Depends(get_request_user)):
    """Return enabled providers and their models from the simplified embeddings config.

    Response:
        {
          "default_provider": str,
          "default_model": str,
          "providers": [ {"name": str, "models": [str, ...]}, ... ]
        }
    """
    try:
        from tldw_Server_API.app.core.Embeddings.simplified_config import get_config as _get_cfg
        cfg = _get_cfg()
        providers = []
        for p in cfg.get_enabled_providers():
            providers.append({
                "name": p.name,
                "models": list(p.models or [])
            })
        return {
            "default_provider": cfg.default_provider,
            "default_model": cfg.default_model,
            "providers": providers,
        }
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"Failed to read embeddings providers config: {e}")
        raise HTTPException(status_code=500, detail="Failed to load embeddings configuration") from e

# ============================================================================
# API Endpoints
# ============================================================================

@router.post(
    "/embeddings",
    response_model=CreateEmbeddingResponse,
    status_code=status.HTTP_200_OK,
    summary="Create embeddings (enhanced with circuit breaker)",
    dependencies=[
        Depends(rbac_rate_limit("embeddings.create")),
        Depends(require_within_limit(LimitCategory.API_CALLS_DAY, 1)),
    ],
    responses={
        status.HTTP_402_PAYMENT_REQUIRED: {
            "description": "Billing limit exceeded. Upgrade plan to continue."
        },
    },
)
async def create_embedding_endpoint(
    request: Request,
    embedding_request: CreateEmbeddingRequest = Body(...),
    current_user: User = Depends(get_request_user),
    background_tasks: BackgroundTasks = BackgroundTasks(),
    x_provider: str | None = Header(None, alias="x-provider"),
    response: Response = None
):
    if env_flag_enabled("EMBEDDINGS_ORCHESTRATOR_ENABLED"):
        return await _requests._create_embedding_with_orchestrator(
            request=request,
            embedding_request=embedding_request,
            current_user=current_user,
            background_tasks=background_tasks,
            x_provider=x_provider,
            response=response,
        )
    return await _requests._create_embedding_legacy(
        request=request,
        embedding_request=embedding_request,
        current_user=current_user,
        background_tasks=background_tasks,
        x_provider=x_provider,
        response=response,
    )


class EmbeddingsBatchRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, description="Texts to embed")
    model: str | None = Field(None, description="Embedding model identifier")
    provider: str | None = Field(None, description="Embedding provider override")
    dimensions: int | None = Field(None, description="Requested output dimensions if supported")
    batch_size: int | None = Field(None, description="Hint for provider batch sizing")


class EmbeddingsBatchResponse(BaseModel):
    embeddings: list[list[float]]
    model: str
    provider: str
    count: int


@router.post(
    "/embeddings/batch",
    response_model=EmbeddingsBatchResponse,
    summary="Create embeddings for a batch of texts",
    dependencies=[
        Depends(rbac_rate_limit("embeddings.create")),
        Depends(require_within_limit(LimitCategory.API_CALLS_DAY, 1)),
    ],
    responses={
        status.HTTP_402_PAYMENT_REQUIRED: {
            "description": "Billing limit exceeded. Upgrade plan to continue."
        },
    },
)
async def create_embeddings_batch_endpoint(
    payload: EmbeddingsBatchRequest,
    request: Request,
    current_user: User = Depends(get_request_user),
    response: Response = None
) -> EmbeddingsBatchResponse:
    texts = payload.texts or []
    if not texts:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="texts must not be empty")

    for text in texts:
        if not isinstance(text, str):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="All texts must be strings")
        if not text.strip():
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="texts cannot contain empty strings")

    model, provider = _policy._resolve_model_and_provider(payload.model, payload.provider)

    enforce_policy = _policy._should_enforce_policy_for_request(request, current_user)
    allowed_providers = _policy._get_allowed_providers()
    allowed_models = _policy._get_allowed_models()
    _policy._enforce_embedding_policy_decision(
        provider=provider,
        model=model,
        provider_header=payload.provider,
        dimensions=payload.dimensions,
        encoding_format=None,
        enforce_policy=enforce_policy,
        allowed_providers=allowed_providers,
        allowed_models=allowed_models,
    )

    max_tokens = _policy._get_model_max_tokens(provider, model)
    too_long = []
    for idx, text in enumerate(texts):
        tok = _policy.count_tokens(text, model)
        if tok > max_tokens:
            too_long.append({"index": idx, "tokens": tok})

    if too_long:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "error": "input_too_long",
                "message": f"One or more inputs exceed max tokens {max_tokens} for model {model}",
                "details": too_long
            }
        )

    # Backpressure and tenant quotas (best-effort; request may be None in some test paths)
    try:
        if request is not None:
            exc = await _requests._check_backpressure_and_quotas(request, current_user)
            if exc is not None:
                raise exc
    except HTTPException:
        raise
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        pass

    user_metadata = _requests._build_user_metadata(current_user)

    credentials = await _execution._resolve_embeddings_byok(
        provider,
        current_user,
        request,
        model=model,
    )
    if provider in _execution.EMBEDDINGS_PROVIDERS_REQUIRE_KEY and not credentials.api_key:
        if not _execution._should_skip_missing_key(provider, credentials):
            _execution._raise_missing_embeddings_key(provider)
    active_credentials = credentials
    try:
        embeddings = await _execution._create_owned_provider_batches(
            texts,
            provider=provider,
            model=model,
            dimensions=payload.dimensions,
            credentials=active_credentials,
            metadata=user_metadata,
        )
    except HTTPException as auth_exc:
        if not (
            provider == "openai"
            and getattr(active_credentials, "auth_source", None) == "oauth"
            and _execution._is_http_401_error(auth_exc)
        ):
            provider_auth_status = _runtime._provider_auth_status_code(auth_exc)
            if provider_auth_status is not None:
                _runtime._raise_provider_auth_http_exception(provider_auth_status)
            raise
        try:
            active_credentials = await _execution._resolve_embeddings_byok(
                provider,
                current_user,
                request,
                model=model,
                force_oauth_refresh=True,
                rejected_credentials=active_credentials,
            )
        except HTTPException:
            _execution._record_oauth_401_retry(provider, "refresh_failed")
            raise
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            _execution._record_oauth_401_retry(provider, "refresh_failed")
            _runtime._raise_provider_auth_http_exception(
                _runtime._provider_auth_status_code(auth_exc)
            )
        if not active_credentials.api_key:
            _execution._record_oauth_401_retry(provider, "refresh_missing_api_key")
            _runtime._raise_provider_auth_http_exception(
                _runtime._provider_auth_status_code(auth_exc)
            )
        try:
            embeddings = await _execution._create_owned_provider_batches(
                texts,
                provider=provider,
                model=model,
                dimensions=payload.dimensions,
                credentials=active_credentials,
                metadata=user_metadata,
            )
        except HTTPException as retry_exc:
            retry_auth_status = _runtime._provider_auth_status_code(retry_exc)
            if retry_auth_status is not None:
                if retry_auth_status == status.HTTP_401_UNAUTHORIZED:
                    _execution._record_oauth_401_retry(provider, "retry_auth_failed")
                else:
                    _execution._record_oauth_401_retry(provider, "retry_failed")
                _runtime._raise_provider_auth_http_exception(retry_auth_status)
            _execution._record_oauth_401_retry(provider, "retry_failed")
            raise
        _execution._record_oauth_401_retry(provider, "success")

    if payload.dimensions is not None:
        embeddings = _policy.adjust_dimensions(embeddings, payload.dimensions, provider, model)

    # Attach quota headers if present (parity with single-item endpoint)
    try:
        if hasattr(request, 'state') and response is not None:
            if getattr(request.state, 'rate_limit_limit', None) is not None:
                response.headers["X-RateLimit-Limit"] = str(request.state.rate_limit_limit)
                response.headers["X-RateLimit-Remaining"] = str(request.state.rate_limit_remaining)
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        pass

    return EmbeddingsBatchResponse(
        embeddings=embeddings,
        model=model,
        provider=provider,
        count=len(embeddings)
    )


# ============================================================================
# Model Management Endpoints
# ============================================================================

@router.get(
    "/embeddings/models",
    summary="List available embedding models",
    # Capability disclosure: model ids and allowlist status.
    dependencies=[Depends(get_request_user)],
)
async def list_embedding_models():
    """List configured/known models with allowlist status."""
    cfg = _config.settings.get("EMBEDDING_CONFIG", {}) or {}
    default_model = cfg.get("default_model_id") or cfg.get("embedding_model") or "text-embedding-3-small"
    default_provider = cfg.get("embedding_provider", "openai")

    # Collect known models from provider table + default
    known: list[dict[str, Any]] = []
    seen = set()
    # static provider models
    for prov, lst in PROVIDER_MODELS.items():
        for m in lst:
            key = (prov.value, m)
            if key in seen:
                continue
            seen.add(key)
            allowed = _policy.is_model_allowed(prov.value, m)
            known.append({"provider": prov.value, "model": m, "allowed": allowed, "default": False})
    # add default
    default_marked = False
    for item in known:
        if item.get("provider") == default_provider and item.get("model") == default_model:
            item["default"] = True
            default_marked = True
            break
    if not default_marked:
        known.append({
            "provider": default_provider,
            "model": default_model,
            "allowed": _policy.is_model_allowed(default_provider, default_model),
            "default": True
        })

    return {"data": known, "allowed_providers": _policy._get_allowed_providers(), "allowed_models": _policy._get_allowed_models()}


@router.get("/embeddings/models/{model_id:path}", summary="Get embedding model metadata")
async def get_embedding_model_info(
    model_id: str,
    request: Request,
    provider: str | None = Query(None, description="Provider override"),
    current_user: User = Depends(get_request_user),
):
    model = model_id
    resolved_provider = _policy.guess_provider_for_model(model, provider)

    if not _policy.is_model_allowed(resolved_provider, model):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model not available")
    _runtime._refuse_unimplemented_provider(resolved_provider)

    user_metadata = _requests._build_user_metadata(current_user)

    try:
        credentials = await _execution._resolve_embeddings_byok(
            resolved_provider,
            current_user,
            request,
            model=model,
        )
        if resolved_provider in _execution.EMBEDDINGS_PROVIDERS_REQUIRE_KEY and not credentials.api_key:
            _execution._raise_missing_embeddings_key(resolved_provider)
        active_credentials = credentials
        try:
            vectors = await _execution._create_owned_provider_batches(
                ["model probe"],
                provider=resolved_provider,
                model=model,
                dimensions=None,
                credentials=active_credentials,
                metadata=user_metadata,
            )
        except HTTPException as auth_exc:
            if not (
                resolved_provider == "openai"
                and getattr(active_credentials, "auth_source", None) == "oauth"
                and _execution._is_http_401_error(auth_exc)
            ):
                provider_auth_status = _runtime._provider_auth_status_code(auth_exc)
                if provider_auth_status is not None:
                    _runtime._raise_provider_auth_http_exception(provider_auth_status)
                raise
            try:
                active_credentials = await _execution._resolve_embeddings_byok(
                    resolved_provider,
                    current_user,
                    request,
                    model=model,
                    force_oauth_refresh=True,
                    rejected_credentials=active_credentials,
                )
            except HTTPException:
                _execution._record_oauth_401_retry(resolved_provider, "refresh_failed")
                raise
            except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
                _execution._record_oauth_401_retry(resolved_provider, "refresh_failed")
                _runtime._raise_provider_auth_http_exception(
                    _runtime._provider_auth_status_code(auth_exc)
                )
            if not active_credentials.api_key:
                _execution._record_oauth_401_retry(resolved_provider, "refresh_missing_api_key")
                _runtime._raise_provider_auth_http_exception(
                    _runtime._provider_auth_status_code(auth_exc)
                )
            try:
                vectors = await _execution._create_owned_provider_batches(
                    ["model probe"],
                    provider=resolved_provider,
                    model=model,
                    dimensions=None,
                    credentials=active_credentials,
                    metadata=user_metadata,
                )
            except HTTPException as retry_exc:
                retry_auth_status = _runtime._provider_auth_status_code(retry_exc)
                if retry_auth_status is not None:
                    if retry_auth_status == status.HTTP_401_UNAUTHORIZED:
                        _execution._record_oauth_401_retry(
                            resolved_provider,
                            "retry_auth_failed",
                        )
                    else:
                        _execution._record_oauth_401_retry(resolved_provider, "retry_failed")
                    _runtime._raise_provider_auth_http_exception(retry_auth_status)
                _execution._record_oauth_401_retry(resolved_provider, "retry_failed")
                raise
            _execution._record_oauth_401_retry(resolved_provider, "success")
    except HTTPException:
        raise
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as exc:
        logger.error(
            "Embedding model info probe failed provider={} error_type={}",
            resolved_provider,
            type(exc).__name__,
        )
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Embedding service unavailable") from exc

    dimension = None
    if vectors and vectors[0]:
        first = vectors[0]
        if isinstance(first, (list, tuple, np.ndarray)):
            dimension = len(first)

    max_tokens = _policy._get_model_max_tokens(resolved_provider, model)

    return {
        "model": model,
        "provider": resolved_provider,
        "dimension": dimension,
        "max_tokens": max_tokens,
        "allowed": True
    }


class TenantQuotaResponse(BaseModel):
    limit_rps: int
    remaining: int | None = None


@router.get("/embeddings/tenant/quotas", summary="Get current tenant quotas (if multi-tenant)")
async def get_tenant_quotas(
    request: Request,
    current_user: User = Depends(get_request_user),
) -> TenantQuotaResponse:
    tenant_rps = _requests._tenant_rps_runtime()
    if not _requests._should_enforce_tenant_rps(request) or tenant_rps <= 0:
        return TenantQuotaResponse(limit_rps=0, remaining=None)
    client = None
    try:
        client = await _requests._get_redis_client()
        key = f"embeddings:tenant:rps:{getattr(current_user, 'id', 'anon')}"
        val = await client.get(key)
        used = int(val or 0)
        return TenantQuotaResponse(limit_rps=tenant_rps, remaining=max(0, tenant_rps - used))
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        return TenantQuotaResponse(limit_rps=tenant_rps, remaining=None)
    finally:
        try:
            if client is not None:
                await _redis_factory.ensure_async_client_closed(client)
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            pass


class PriorityBumpRequest(BaseModel):
    job_id: str
    priority: str = Field(..., description="one of: high|normal|low")
    ttl_seconds: int | None = Field(default=600, ge=1, le=86400)


@router.post(
    "/embeddings/job/priority/bump",
    summary="Override/bump job priority for routing into priority queues (best-effort)",
    dependencies=[
        Depends(RequireRole("admin")),
        Depends(RequirePermission(EMBEDDINGS_ADMIN)),
    ],
)
async def bump_job_priority(
    req: PriorityBumpRequest,
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    pr = (req.priority or "").strip().lower()
    if pr not in ("high", "normal", "low"):
        raise HTTPException(status_code=400, detail="priority must be one of: high|normal|low")

    try:
        logger.info(
            "Embeddings admin priority bump requested",
            extra={
                "admin_id": getattr(current_user, "id", None),
                "job_id": req.job_id,
                "priority": pr,
            },
        )
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        # Logging must not interfere with admin operations
        pass
    client: aioredis.Redis | None = None
    try:
        client = await _requests._get_redis_client()
        key = f"embeddings:priority:override:{req.job_id}"
        await client.set(key, pr)
        await client.expire(key, int(req.ttl_seconds or 600))
        return {
            "status": "ok",
            "job_id": req.job_id,
            "priority": pr,
            "ttl_seconds": int(req.ttl_seconds or 600),
        }
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as e:
        raise HTTPException(status_code=500, detail="Failed to set priority override") from e
    finally:
        try:
            if client is not None:
                await _redis_factory.ensure_async_client_closed(client)
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            # Connection cleanup must never interfere with HTTP error semantics
            pass


class ModelActionRequest(BaseModel):
    model: str
    provider: str | None = None


class CollectionCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, description="Collection name")
    metadata: dict[str, Any] | None = Field(default=None, description="Collection metadata")
    embedding_model: str | None = Field(default=None, description="Embedding model to associate")
    provider: str | None = Field(default=None, description="Provider override for dimension detection")


class CollectionResponse(BaseModel):
    name: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class CollectionStatsResponse(BaseModel):
    name: str
    count: int
    embedding_dimension: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


@router.post(
    "/embeddings/models/warmup",
    summary="Warmup (preload) an embedding model (admin)",
    dependencies=[Depends(RequireRole("admin")), Depends(RequirePermission(SYSTEM_CONFIGURE))],
)
async def warmup_model(
    payload: ModelActionRequest,
    current_user: User = Depends(get_request_user),
):
    provider = _policy.guess_provider_for_model(payload.model, payload.provider)
    if not _policy.is_model_allowed(provider, payload.model):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Model/provider not allowed")
    user_metadata = _requests._build_user_metadata(current_user)

    try:
        await _runtime.create_embeddings_batch_async(
            texts=["model warmup test"],
            provider=provider,
            model_id=payload.model,
            metadata=user_metadata,
        )
        return {"status": "ok", "provider": provider, "model": payload.model, "warmed": True}
    except HTTPException:
        raise
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"Warmup failed for {provider}:{payload.model}: {e}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=EMBEDDING_MODEL_WARMUP_FAILED_DETAIL,
        ) from e


@router.post(
    "/embeddings/models/download",
    summary="Download/prepare a model (admin)",
    dependencies=[Depends(RequireRole("admin")), Depends(RequirePermission(SYSTEM_CONFIGURE))],
)
async def download_model(
    payload: ModelActionRequest,
    current_user: User = Depends(get_request_user),
):
    provider = _policy.guess_provider_for_model(payload.model, payload.provider)
    if not _policy.is_model_allowed(provider, payload.model):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Model/provider not allowed")
    user_metadata = _requests._build_user_metadata(current_user)

    try:
        # Trigger a load without depending on real content by generating a small embedding
        await _runtime.create_embeddings_batch_async(
            texts=["download model"],
            provider=provider,
            model_id=payload.model,
            metadata=user_metadata,
        )
        return {"status": "ok", "provider": provider, "model": payload.model, "downloaded": True}
    except HTTPException:
        raise
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"Download failed for {provider}:{payload.model}: {e}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=EMBEDDING_MODEL_DOWNLOAD_FAILED_DETAIL,
        ) from e

@router.delete(
    "/embeddings/cache",
    summary="Clear embedding cache (admin only)",
    dependencies=[Depends(RequireRole("admin")), Depends(RequirePermission(SYSTEM_CONFIGURE))],
)
async def clear_cache(
    current_user: User = Depends(get_request_user),
):
    """Clear the embedding cache - requires admin privileges"""

    cache_stats = _runtime.embedding_cache.stats()
    await _runtime.embedding_cache.clear()

    logger.info(
        "Cache cleared by admin",
        extra={
            "admin_id": current_user.id,
            "entries_cleared": cache_stats['size']
        }
    )

    return {
        "message": "Cache cleared successfully",
        "entries_removed": cache_stats['size']
    }


# ============================================================================
# Chroma Collection Management
# ============================================================================

@router.post(
    "/embeddings/collections",
    response_model=CollectionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a ChromaDB collection"
)
async def create_collection(
    payload: CollectionCreateRequest,
    current_user: User = Depends(get_request_user),
) -> CollectionResponse:
    name = (payload.name or "").strip()
    if not name:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Collection name is required")

    manager = _chroma_manager_for_user(current_user)

    user_metadata = _requests._build_user_metadata(current_user)

    try:
        manager.client.get_collection(name=name)
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        pass
    else:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"Collection '{name}' already exists")

    metadata = payload.metadata.copy() if isinstance(payload.metadata, dict) else {}
    model, provider = _policy._resolve_model_and_provider(payload.embedding_model, payload.provider)
    _runtime._refuse_unimplemented_provider(provider)

    if payload.embedding_model:
        metadata.setdefault("embedding_model", model)
    metadata.setdefault("provider", provider)

    dimension = None
    try:
        vectors = await _runtime.create_embeddings_batch_async(
            texts=["collection probe"],
            provider=provider,
            model_id=model,
            metadata=user_metadata,
        )
        if vectors and vectors[0]:
            first = vectors[0]
            if isinstance(first, (list, tuple, np.ndarray)):
                dimension = len(first)
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(f"Collection dimension probe failed for {name}: {exc}")

    if dimension:
        metadata.setdefault("embedding_dimension", dimension)

    collection = manager.client.create_collection(name=name, metadata=metadata)
    coll_metadata = getattr(collection, "metadata", None) or metadata
    return CollectionResponse(name=collection.name, metadata=coll_metadata)


@router.get(
    "/embeddings/collections",
    response_model=list[CollectionResponse],
    summary="List ChromaDB collections"
)
async def list_collections(current_user: User = Depends(get_request_user)) -> list[CollectionResponse]:
    manager = _chroma_manager_for_user(current_user)
    collections = manager.client.list_collections()
    response: list[CollectionResponse] = []
    for collection in collections:
        metadata = getattr(collection, "metadata", {}) or {}
        response.append(CollectionResponse(name=collection.name, metadata=metadata))
    return response


@router.delete(
    "/embeddings/collections/{collection_name}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    summary="Delete a ChromaDB collection"
)
async def delete_collection(
    collection_name: str,
    current_user: User = Depends(get_request_user),
) -> Response:
    manager = _chroma_manager_for_user(current_user)
    try:
        manager.client.delete_collection(name=collection_name)
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(f"Failed to delete collection {collection_name}: {exc}")
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Collection not found") from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/embeddings/collections/{collection_name}/stats",
    response_model=CollectionStatsResponse,
    summary="Retrieve collection statistics"
)
async def get_collection_stats(
    collection_name: str,
    current_user: User = Depends(get_request_user),
) -> CollectionStatsResponse:
    manager = _chroma_manager_for_user(current_user)
    try:
        collection = manager.client.get_collection(name=collection_name)
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Collection not found") from None

    try:
        count = int(collection.count())
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        try:
            data = collection.get(limit=0, include=[])
            count = len(data.get("ids") or [])
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            count = 0

    metadata = getattr(collection, "metadata", {}) or {}
    dimension = metadata.get("embedding_dimension")

    if dimension is None:
        try:
            sample = collection.get(limit=1, include=["embeddings"])
            embeddings = sample.get("embeddings") or []
            candidate = None
            if embeddings:
                bucket = embeddings[0]
                if isinstance(bucket, list) and bucket:
                    candidate = bucket[0]
                elif isinstance(bucket, (np.ndarray, tuple)):
                    candidate = bucket
            if candidate is not None and hasattr(candidate, "__len__"):
                dimension = len(candidate)
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            pass

    return CollectionStatsResponse(
        name=collection.name,
        count=count,
        embedding_dimension=dimension,
        metadata=metadata
    )

@router.get(
    "/embeddings/health",
    summary="Health check with circuit breaker status"
)
async def health_check():
    """Enhanced health check with circuit breaker status"""

    # Get circuit breaker status for all providers
    breaker_status = {}
    for provider in EmbeddingProvider:
        breaker_name = f"embeddings_{provider.value}"
        breaker = circuit_breaker_registry.get(breaker_name)
        if breaker:
            status_info = breaker.get_status()
            breaker_status[provider.value] = {
                "state": status_info["state"],
                "failure_count": status_info["failure_count"],
                "last_failure": status_info["last_failure_time"]
            }

    try:
        hyde_enabled = bool(_config.settings.get("HYDE_ENABLED", False))
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        hyde_enabled = False
    try:
        hyde_questions = int(_config.settings.get("HYDE_QUESTIONS_PER_CHUNK", 0) or 0)
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        hyde_questions = 0
    hyde_info = {
        "enabled": hyde_enabled,
        "questions_per_chunk": hyde_questions,
    }
    hyde_provider = _config.settings.get("HYDE_PROVIDER")
    hyde_model = _config.settings.get("HYDE_MODEL")
    if hyde_provider:
        hyde_info["provider"] = hyde_provider
    if hyde_model:
        hyde_info["model"] = hyde_model
    hyde_weight = _config.settings.get("HYDE_WEIGHT_QUESTION_MATCH")
    if hyde_weight is not None:
        with suppress(_EMBEDDINGS_NONCRITICAL_EXCEPTIONS):
            hyde_info["weight"] = float(hyde_weight)
    hyde_k_fraction = _config.settings.get("HYDE_K_FRACTION")
    if hyde_k_fraction is not None:
        with suppress(_EMBEDDINGS_NONCRITICAL_EXCEPTIONS):
            hyde_info["k_fraction"] = float(hyde_k_fraction)

    health_status = {
        "status": "healthy" if _engine_execution.EMBEDDINGS_AVAILABLE else "degraded",
        "service": "embeddings_v5_production_enhanced",
        "timestamp": datetime.utcnow().isoformat(),
        "cache_stats": _runtime.embedding_cache.stats(),
        "active_requests": _requests.active_embedding_requests._value.get(),
        "circuit_breakers": breaker_status,
        "hyde": hyde_info,
    }

    if not _engine_execution.EMBEDDINGS_AVAILABLE:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=health_status
        )

    return health_status

@router.get(
    "/embeddings/circuit-breakers",
    summary="Get circuit breaker status (admin only)",
    dependencies=[Depends(RequireRole("admin")), Depends(RequirePermission(SYSTEM_CONFIGURE))],
)
async def get_circuit_breakers(
    _current_user: User = Depends(get_request_user),
):
    """Get detailed circuit breaker status - requires admin privileges"""

    return circuit_breaker_registry.get_all_status()

@router.post(
    "/embeddings/circuit-breakers/{provider}/reset",
    summary="Reset circuit breaker (admin only)",
    dependencies=[Depends(RequireRole("admin")), Depends(RequirePermission(SYSTEM_CONFIGURE))],
)
async def reset_circuit_breaker(
    provider: str,
    current_user: User = Depends(get_request_user),
):
    """Reset specific circuit breaker - requires admin privileges"""

    breaker_name = f"embeddings_{provider}"
    breaker = circuit_breaker_registry.get(breaker_name)

    if not breaker:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Circuit breaker for provider '{provider}' not found"
        )

    breaker.reset()

    logger.info(
        "Circuit breaker reset by admin",
        extra={
            "admin_id": current_user.id,
            "provider": provider
        }
    )

    return {
        "message": f"Circuit breaker for '{provider}' reset successfully"
    }

@router.get(
    "/embeddings/metrics",
    summary="Get service metrics (admin only)",
    dependencies=[Depends(RequireRole("admin")), Depends(RequirePermission(SYSTEM_CONFIGURE))],
)
async def get_metrics(
    request: Request,
    current_user: User = Depends(get_request_user),
):
    """Get detailed service metrics - requires admin privileges"""

    # Helper to sum counters across all labels
    def _sum_counter(c):
        try:
            total = 0.0
            for metric in c.collect():
                for s in metric.samples:
                    # Only sum the main counter samples (exclude created/_total duplicates if any appear)
                    if s.name.endswith('_total') or s.name == metric.name:
                        total += float(s.value)
            return int(total)
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            return None

    def _safe_gauge_value(g):
        try:
            return g._value.get()
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            return None

    def _details(metric):
        try:
            samples = []
            for m in metric.collect():
                for s in m.samples:
                    entry = {"name": s.name, "value": float(s.value)}
                    with suppress(_EMBEDDINGS_NONCRITICAL_EXCEPTIONS):
                        entry.update(s.labels)
                    samples.append(entry)
            return samples
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            return []

    payload = {
        "cache": _runtime.embedding_cache.stats(),
        "active_requests": _safe_gauge_value(_requests.active_embedding_requests),
        "circuit_breakers": circuit_breaker_registry.get_all_status(),
        "counters": {
            "requests_total": _sum_counter(_requests.embedding_requests_total),
            "provider_failures_total": _sum_counter(_requests.embedding_provider_failures),
            "fallbacks_total": _sum_counter(_requests.embedding_fallbacks_total),
            "policy_denied_total": _sum_counter(_policy.embedding_policy_denied_total),
            "dimension_adjustments_total": _sum_counter(_policy.embedding_dimension_adjustments_total),
            "token_inputs_total": _sum_counter(_requests.embedding_token_inputs_total),
        },
        "details": {
            "requests": _details(_requests.embedding_requests_total),
            "provider_failures": _details(_requests.embedding_provider_failures),
            "fallbacks": _details(_requests.embedding_fallbacks_total),
            "policy_denied": _details(_policy.embedding_policy_denied_total),
            "dimension_adjustments": _details(_policy.embedding_dimension_adjustments_total),
            "token_inputs": _details(_requests.embedding_token_inputs_total),
        },
        "config": {
            "enforce_policy": _policy._should_enforce_policy_for_request(request, current_user),
            "dimension_policy": _policy._dimension_policy(),
            "cache": {
                "ttl_seconds": _runtime.CACHE_TTL_SECONDS,
                "max_size": _runtime.MAX_CACHE_SIZE,
                "cleanup_interval": _runtime.CACHE_CLEANUP_INTERVAL,
            }
        }
    }
    return payload


# ============================================================================
# DLQ Admin Endpoints
# ============================================================================

class DLQItem(BaseModel):
    entry_id: str = Field(..., description="Redis stream entry ID")
    queue: str = Field(..., description="DLQ stream name")
    job_id: str | None = None
    error: str | None = None
    failed_at: str | None = None
    payload: dict[str, Any] | None = None
    fields: dict[str, Any] = Field(default_factory=dict)
    dlq_state: str | None = None
    operator_note: str | None = None


def _redact_obj(obj: Any, depth: int = 0) -> Any:
    """Redact likely PII/secrets from nested structures for previews."""
    if depth > 5:
        return obj
    SENSITIVE_KEYS = {"api_key", "authorization", "token", "password", "secret", "access_token", "id_token"}
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            key_low = str(k).lower().replace("-", "_")
            if key_low in SENSITIVE_KEYS:
                out[k] = "***REDACTED***"
            else:
                out[k] = _redact_obj(v, depth + 1)
        return out
    if isinstance(obj, list):
        return [_redact_obj(x, depth + 1) for x in obj]
    if isinstance(obj, str) and len(obj) > 12 and any(x in obj.lower() for x in ("sk-", "api_key", "bearer ")):
        return "***REDACTED***"
    return obj


@router.get(
    "/embeddings/dlq",
    summary="List DLQ items for a stage (admin only)",
    dependencies=[Depends(RequirePermission(EMBEDDINGS_ADMIN))],
)
async def list_dlq_items(
    stage: str = Query("embedding", description="Stage: chunking|embedding|storage|content"),
    count: int = Query(50, ge=1, le=500, description="Max items to return"),
    job_id: str | None = Query(None, description="Optional job_id to filter"),
    _current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    """List DLQ items for a stage.

    _current_user is included to enforce authentication via dependencies.
    """
    stream = _dlq_stream_name(stage)
    client: aioredis.Redis | None = None
    try:
        client = await _requests._get_redis_client()
        # Reverse range: most recent first
        entries = await client.xrevrange(stream, "+", "-", count=count)
        items: list[DLQItem] = []
        for entry_id, fields in entries:
            # fields is a dict[str,str]
            payload = None
            try:
                raw_payload = fields.get("payload")
                if raw_payload:
                    payload = json.loads(raw_payload)
                elif fields.get("payload_enc"):
                    payload = decrypt_payload_if_present(fields.get("payload_enc"))
            except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
                payload = None
            if payload is not None:
                payload = _redact_obj(payload)
            ji = fields.get("job_id")
            if job_id and ji != job_id:
                continue
            # sidecar state (quarantine/approval)
            dlq_state = None
            operator_note = None
            try:
                state_key = f"dlqstate:{stream}:{entry_id}"
                state_map = await client.hgetall(state_key)
                if isinstance(state_map, dict):
                    dlq_state = state_map.get("state") or fields.get("dlq_state")
                    operator_note = state_map.get("operator_note")
            except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
                # Fallback to inline DLQ state fields if available
                dlq_state = fields.get("dlq_state")

            items.append(DLQItem(
                entry_id=entry_id,
                queue=stream,
                job_id=ji,
                error=fields.get("error"),
                failed_at=fields.get("failed_at"),
                payload=payload,
                fields=fields,
                dlq_state=dlq_state,
                operator_note=operator_note,
            ))
        return {"stream": stream, "count": len(items), "items": [i.model_dump() for i in items]}
    except HTTPException:
        raise
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as e:
        raise HTTPException(status_code=500, detail="Failed to list DLQ items") from e
    finally:
        try:
            if client is not None:
                await _redis_factory.ensure_async_client_closed(client)
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            # Connection cleanup must never interfere with HTTP error semantics
            pass


class DLQRequeueRequest(BaseModel):
    stage: str = Field(..., description="Stage: chunking|embedding|storage|content")
    entry_id: str = Field(..., description="Redis stream entry ID")
    delete_from_dlq: bool = Field(default=True)
    override_fields: dict[str, Any] | None = Field(default=None, description="Optional field overrides before requeue")


@router.post(
    "/embeddings/dlq/requeue",
    summary="Requeue a DLQ item to its live stream (admin only)",
    dependencies=[Depends(RequirePermission(EMBEDDINGS_ADMIN))],
)
async def requeue_dlq_item(
    req: DLQRequeueRequest,
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    dlq_stream = _dlq_stream_name(req.stage)
    live_stream = _live_stream_name(req.stage)
    client = await _requests._get_redis_client()
    try:
        # Fetch the specific entry
        # XCLAIM not suitable; use XRANGE and filter by ID
        entries = await client.xrange(dlq_stream, min=req.entry_id, max=req.entry_id, count=1)
        if not entries:
            raise HTTPException(status_code=404, detail="DLQ entry not found")
        entry_id, fields = entries[0]
        # Quarantine enforcement: require approved_for_requeue if any state present
        try:
            st_map = await client.hgetall(f"dlqstate:{dlq_stream}:{entry_id}")
            effective_state = st_map.get("state") or fields.get("dlq_state")
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            effective_state = fields.get("dlq_state")
        if effective_state and effective_state not in ("approved_for_requeue",):
            dlq_requeued_total.labels(queue_name=dlq_stream, status="blocked").inc()
            raise HTTPException(status_code=400, detail=f"DLQ entry in state '{effective_state}', not approved for requeue")
        # Prepare requeue payload
        requeue_fields = dict(fields)
        warning = None
        # Validate original payload JSON (if present) and surface warnings
        try:
            raw = fields.get("payload")
            if raw:
                try:
                    original = json.loads(raw)
                except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
                    original = None
                if isinstance(original, dict):
                    try:
                        validate_schema(req.stage, original)
                    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as ve:
                        logger.bind(
                            operation="dlq_requeue",
                            stage=req.stage.strip().lower(),
                            stream=dlq_stream,
                            entry_id=entry_id,
                        ).warning("DLQ payload schema validation failed: {}", type(ve).__name__)
                        warning = "Payload schema validation failed"
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            pass
        # Remove DLQ-specific fields
        for k in ["consumer_group", "worker_id", "failed_at", "error", "payload"]:
            requeue_fields.pop(k, None)
        if req.override_fields:
            requeue_fields.update(req.override_fields)
        # Requeue to live stream
        await client.xadd(live_stream, requeue_fields)
        # Optionally delete from DLQ
        if req.delete_from_dlq:
            with suppress(_EMBEDDINGS_NONCRITICAL_EXCEPTIONS):
                await client.xdel(dlq_stream, entry_id)
        dlq_requeued_total.labels(queue_name=dlq_stream, status="success").inc()
        out = {"message": "requeued", "from": dlq_stream, "to": live_stream, "entry_id": entry_id}
        if warning:
            out["warning"] = warning
        # Audit: DLQ requeue single
        try:
            svc = await _Audit_DB_Deps.get_audit_service_for_user(current_user)
            ctx = AuditContext(
                user_id=str(getattr(current_user, "id", "")),
                endpoint="/api/v1/embeddings/dlq/requeue",
                method="POST",
            )
            await svc.log_event(
                event_type=AuditEventType.DATA_UPDATE,
                category=AuditEventCategory.SECURITY,
                context=ctx,
                resource_type="dlq",
                resource_id=entry_id,
                action="requeue",
                metadata={"from": dlq_stream, "to": live_stream, "stage": req.stage, "warning": bool(warning)},
            )
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            pass
        return out
    except HTTPException:
        dlq_requeued_total.labels(queue_name=dlq_stream, status="not_found").inc()
        raise
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as e:
        dlq_requeue_errors_total.labels(queue_name=dlq_stream, error_type=type(e).__name__).inc()
        raise HTTPException(status_code=500, detail="Failed to requeue DLQ item") from e
    finally:
        await _redis_factory.ensure_async_client_closed(client)


class DLQRequeueBulkRequest(BaseModel):
    stage: str
    entry_ids: list[str]
    delete_from_dlq: bool = True
    override_fields: dict[str, Any] | None = None


@router.post(
    "/embeddings/dlq/requeue/bulk",
    summary="Bulk requeue DLQ items to live stream (admin only)",
    dependencies=[Depends(RequirePermission(EMBEDDINGS_ADMIN))],
)
async def requeue_dlq_bulk(
    req: DLQRequeueBulkRequest,
    current_user: User = Depends(get_request_user),
) -> dict[str, Any]:
    dlq_stream = _dlq_stream_name(req.stage)
    live_stream = _live_stream_name(req.stage)
    client = await _requests._get_redis_client()
    results: list[dict[str, Any]] = []
    try:
        for eid in req.entry_ids:
            status = "success"
            warning = None
            try:
                entries = await client.xrange(dlq_stream, min=eid, max=eid, count=1)
                if not entries:
                    status = "not_found"
                else:
                    eid_found, fields = entries[0]
                    try:
                        st_map = await client.hgetall(f"dlqstate:{dlq_stream}:{eid_found}")
                        effective_state = st_map.get("state") or fields.get("dlq_state")
                    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
                        effective_state = fields.get("dlq_state")
                    if effective_state and effective_state not in ("approved_for_requeue",):
                        status = f"blocked:{effective_state}"
                        results.append({"entry_id": eid, "status": status})
                        continue
                    requeue_fields = dict(fields)
                    # Validate original payload JSON (if present) and surface warnings
                    try:
                        raw = fields.get("payload")
                        if raw:
                            try:
                                original = json.loads(raw)
                            except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
                                original = None
                            if isinstance(original, dict):
                                try:
                                    validate_schema(req.stage, original)
                                except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as ve:
                                    logger.bind(
                                        operation="dlq_requeue_bulk",
                                        stage=req.stage.strip().lower(),
                                        stream=dlq_stream,
                                        entry_id=eid_found,
                                    ).warning("DLQ payload schema validation failed: {}", type(ve).__name__)
                                    warning = "Payload schema validation failed"
                    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
                        pass
                    for k in ["consumer_group", "worker_id", "failed_at", "error"]:
                        requeue_fields.pop(k, None)
                    requeue_fields.pop("payload", None)
                    if req.override_fields:
                        requeue_fields.update(req.override_fields)
                    await client.xadd(live_stream, requeue_fields)
                    if req.delete_from_dlq:
                        with suppress(_EMBEDDINGS_NONCRITICAL_EXCEPTIONS):
                            await client.xdel(dlq_stream, eid)
            except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as e:
                status = "error"
                dlq_requeue_errors_total.labels(queue_name=dlq_stream, error_type=type(e).__name__).inc()
            else:
                dlq_requeued_total.labels(queue_name=dlq_stream, status=status).inc()
            res = {"entry_id": eid, "status": status}
            if warning:
                res["warning"] = warning
            results.append(res)
        # Audit: DLQ bulk requeue summary
        try:
            svc = await _Audit_DB_Deps.get_audit_service_for_user(current_user)
            ctx = AuditContext(
                user_id=str(getattr(current_user, "id", "")),
                endpoint="/api/v1/embeddings/dlq/requeue/bulk",
                method="POST",
            )
            counts = {"success": 0, "not_found": 0, "blocked": 0, "error": 0}
            for r in results:
                st = str(r.get("status", "success"))
                if st.startswith("blocked"):
                    counts["blocked"] += 1
                elif st in counts:
                    counts[st] += 1
                elif st.startswith("error"):
                    counts["error"] += 1
            await svc.log_event(
                event_type=AuditEventType.DATA_UPDATE,
                category=AuditEventCategory.SECURITY,
                context=ctx,
                resource_type="dlq",
                resource_id=dlq_stream,
                action="bulk_requeue",
                metadata={"stage": req.stage, **counts, "total": len(req.entry_ids)},
            )
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            pass
        return {"from": dlq_stream, "to": live_stream, "results": results}
    finally:
        await _redis_factory.ensure_async_client_closed(client)


@router.get(
    "/embeddings/dlq/stats",
    summary="DLQ and queue depths (admin only)",
    dependencies=[Depends(RequirePermission(EMBEDDINGS_ADMIN))],
)
async def get_dlq_stats(
    current_user: User = Depends(get_request_user),
):
    client = await _requests._get_redis_client()
    try:
        queues = ["embeddings:chunking", "embeddings:embedding", "embeddings:storage", "embeddings:content"]
        depths = {}
        dlq_depths = {}
        for q in queues:
            try:
                depths[q] = await client.xlen(q)
            except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
                depths[q] = 0
            dq = f"{q}:dlq"
            try:
                dlq_depths[dq] = await client.xlen(dq)
            except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
                dlq_depths[dq] = 0
        total_dlq = sum(dlq_depths.values())

        # Aggregate worker metrics to summarize stage processed/failed
        stages = {"chunking": {"processed": 0, "failed": 0},
                  "embedding": {"processed": 0, "failed": 0},
                  "storage": {"processed": 0, "failed": 0}}
        try:
            cursor = 0
            processed = 0
            while True:
                cursor, keys = await client.scan(cursor, match="worker:metrics:*", count=100)
                for k in keys:
                    if processed >= _requests.ORCH_SCAN_MAX_KEYS:
                        cursor = 0
                        break
                    data = await client.get(k)
                    processed += 1
                    if not data:
                        continue
                    try:
                        m = json.loads(data)
                        stage = str(m.get("worker_type", "")).lower()
                        proc = int(m.get("jobs_processed", 0) or 0)
                        fail = int(m.get("jobs_failed", 0) or 0)
                        if stage in stages:
                            stages[stage]["processed"] += proc
                            stages[stage]["failed"] += fail
                    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
                        continue
                if cursor == 0:
                    break
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            pass

        return {"queues": depths, "dlq": dlq_depths, "total_dlq": total_dlq, "stages": stages}
    finally:
        await _redis_factory.ensure_async_client_closed(client)


# ---------------------------------------------------------------------------
# DLQ Quarantine State Management (admin only)
# ---------------------------------------------------------------------------

class DLQStateSetRequest(BaseModel):
    stage: str
    entry_id: str
    state: str  # quarantined | approved_for_requeue | ignored
    operator_note: str | None = None


def _dlq_state_key(stream: str, entry_id: str) -> str:
    return f"dlqstate:{stream}:{entry_id}"


@router.post(
    "/embeddings/dlq/state",
    summary="Set DLQ quarantine state (admin only)",
    dependencies=[Depends(RequirePermission(EMBEDDINGS_ADMIN))],
)
async def set_dlq_state(req: DLQStateSetRequest, current_user: User = Depends(get_request_user)):
    client = await _requests._get_redis_client()
    try:
        dlq_stream = _dlq_stream_name(req.stage)
        # Validate entry exists
        entries = await client.xrange(dlq_stream, min=req.entry_id, max=req.entry_id, count=1)
        if not entries:
            raise HTTPException(status_code=404, detail="DLQ entry not found")
        st = (req.state or "").strip().lower()
        if st not in ("quarantined", "approved_for_requeue", "ignored"):
            raise HTTPException(status_code=400, detail="Invalid state")
        if st == "approved_for_requeue" and not (req.operator_note and req.operator_note.strip()):
            raise HTTPException(status_code=400, detail="operator_note is required to approve requeue")
        val = {
            "state": st,
            "operator_note": req.operator_note or "",
            "updated_by": getattr(current_user, "username", "admin"),
            "updated_at": datetime.utcnow().isoformat(),
        }
        await client.hset(_dlq_state_key(dlq_stream, req.entry_id), mapping=val)
        # Audit: DLQ quarantine state change
        try:
            svc = await _Audit_DB_Deps.get_audit_service_for_user(current_user)
            ctx = AuditContext(
                user_id=str(getattr(current_user, "id", "")),
                endpoint="/api/v1/embeddings/dlq/state",
                method="POST",
            )
            await svc.log_event(
                event_type=AuditEventType.DATA_UPDATE,
                category=AuditEventCategory.SECURITY,
                context=ctx,
                resource_type="dlq",
                resource_id=req.entry_id,
                action="quarantine_state",
                metadata={"stage": req.stage, "state": st, "operator_note": req.operator_note or ""},
            )
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            pass
        return {"ok": True, "stream": dlq_stream, "entry_id": req.entry_id, "state": st}
    finally:
        await _redis_factory.ensure_async_client_closed(client)


# ---------------------------------------------------------------------------
# Stage Controls: pause/resume/drain per stage (admin only)
# ---------------------------------------------------------------------------

class StageControlRequest(BaseModel):
    stage: str  # chunking|embedding|storage|content|all
    action: str  # pause|resume|drain


def _stage_key(stage: str, suffix: str) -> str:
    stage = stage.strip().lower()
    if stage not in {"chunking", "embedding", "storage", "content"}:
        raise HTTPException(status_code=400, detail="Invalid stage; must be chunking|embedding|storage|content")
    return f"embeddings:stage:{stage}:{suffix}"


@router.get(
    "/embeddings/stage/status",
    summary="Get per-stage pause/drain flags (admin only)",
    dependencies=[Depends(RequirePermission(EMBEDDINGS_ADMIN))],
)
async def get_stage_status(current_user: User = Depends(get_request_user)):
    client = await _requests._get_redis_client()
    try:
        out = {}
        for st in ("chunking", "embedding", "storage", "content"):
            paused = await client.get(_stage_key(st, "paused"))
            drain = await client.get(_stage_key(st, "drain"))
            out[st] = {
                "paused": str(paused).lower() in ("1", "true", "yes"),
                "drain": str(drain).lower() in ("1", "true", "yes"),
            }
        return out
    finally:
        await _redis_factory.ensure_async_client_closed(client)


@router.post(
    "/embeddings/stage/control",
    summary="Pause/Resume/Drain a stage (admin only)",
    dependencies=[Depends(RequirePermission(EMBEDDINGS_ADMIN))],
)
async def control_stage(req: StageControlRequest, current_user: User = Depends(get_request_user)):
    client = await _requests._get_redis_client()
    try:
        stages = [req.stage] if req.stage != "all" else ["chunking", "embedding", "storage", "content"]
        for st in stages:
            if req.action == "pause":
                await client.set(_stage_key(st, "paused"), "1")
            elif req.action == "resume":
                await client.delete(_stage_key(st, "paused"))
                await client.delete(_stage_key(st, "drain"))
            elif req.action == "drain":
                # Mark drain intent and pause new reads; in-flight items will finish
                await client.set(_stage_key(st, "drain"), "1")
                await client.set(_stage_key(st, "paused"), "1")
            else:
                raise HTTPException(status_code=400, detail="Invalid action; must be pause|resume|drain")
        # Audit
        try:
            svc = await _Audit_DB_Deps.get_audit_service_for_user(current_user)
            ctx = AuditContext(
                user_id=str(getattr(current_user, "id", "")),
                endpoint="/api/v1/embeddings/stage/control",
                method="POST",
            )
            await svc.log_event(
                event_type=AuditEventType.CONFIG_CHANGED,
                category=AuditEventCategory.SYSTEM,
                context=ctx,
                resource_type="embeddings_stage",
                resource_id=",".join(stages),
                action=req.action,
                metadata={"stages": stages, "action": req.action},
            )
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            pass
        return {"ok": True, "stages": stages, "action": req.action}
    finally:
        await _redis_factory.ensure_async_client_closed(client)


# ---------------------------------------------------------------------------
# Job skip registry (admin only)
# ---------------------------------------------------------------------------

class JobSkipRequest(BaseModel):
    job_id: str
    ttl_seconds: int | None = Field(default=7 * 24 * 3600, ge=60, description="TTL for skip registry entry")


def _skip_key(job_id: str) -> str:
    return f"embeddings:skip:job:{job_id}"


@router.post(
    "/embeddings/job/skip",
    summary="Mark a job_id as skipped (admin only)",
    dependencies=[Depends(RequirePermission(EMBEDDINGS_ADMIN))],
)
async def mark_job_skipped(req: JobSkipRequest, current_user: User = Depends(get_request_user)):
    client = await _requests._get_redis_client()
    try:
        await client.set(_skip_key(req.job_id), "1", ex=int(req.ttl_seconds))
        # Audit
        try:
            svc = await _Audit_DB_Deps.get_audit_service_for_user(current_user)
            ctx = AuditContext(
                user_id=str(getattr(current_user, "id", "")),
                endpoint="/api/v1/embeddings/job/skip",
                method="POST",
            )
            await svc.log_event(
                event_type=AuditEventType.DATA_UPDATE,
                category=AuditEventCategory.SECURITY,
                context=ctx,
                resource_type="job",
                resource_id=req.job_id,
                action="skip",
                metadata={"ttl_seconds": int(req.ttl_seconds or 0)},
            )
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            pass
        return {"ok": True, "job_id": req.job_id, "ttl_seconds": req.ttl_seconds}
    finally:
        await _redis_factory.ensure_async_client_closed(client)


@router.get(
    "/embeddings/job/skip/status",
    summary="Check if a job_id is marked as skipped (admin only)",
    dependencies=[Depends(RequirePermission(EMBEDDINGS_ADMIN))],
)
async def get_job_skip_status(job_id: str = Query(..., description="Job ID to check"), current_user: User = Depends(get_request_user)):
    client = await _requests._get_redis_client()
    try:
        val = await client.get(_skip_key(job_id))
        return {"job_id": job_id, "skipped": str(val).lower() in ("1", "true", "yes")}
    finally:
        await _redis_factory.ensure_async_client_closed(client)


# ---------------------------------------------------------------------------
# Ledger Admin Endpoints (idempotency/dedupe)
# ---------------------------------------------------------------------------

class LedgerEntry(BaseModel):
    key: str
    status: str | None = None
    ts: int | None = None
    job_id: str | None = None
    raw: dict[str, Any] | str | None = None
    ttl_seconds: int | None = None


@router.get(
    "/embeddings/ledger/status",
    summary="Inspect ledger entries by idempotency_key/dedupe_key (admin only)",
    dependencies=[Depends(RequirePermission(EMBEDDINGS_ADMIN))],
)
async def get_ledger_status(
    idempotency_key: str | None = Query(default=None),
    dedupe_key: str | None = Query(default=None),
    _current_user: User = Depends(get_request_user),
) -> dict[str, LedgerEntry | None]:
    """Return current ledger values for provided keys.

    _current_user is included to enforce authentication and RBAC via dependencies.

    Reads:
      - embeddings:ledger:idemp:{idempotency_key}
      - embeddings:ledger:dedupe:{dedupe_key}
    Values may be plain strings or JSON objects with {status, ts, job_id}.
    """
    if not idempotency_key and not dedupe_key:
        raise HTTPException(status_code=400, detail="Provide idempotency_key and/or dedupe_key")
    client = await _requests._get_redis_client()
    try:
        out: dict[str, LedgerEntry | None] = {"idempotency": None, "dedupe": None}
        if idempotency_key:
            k = f"embeddings:ledger:idemp:{idempotency_key}"
            raw = await client.get(k)
            ttl = await client.ttl(k)
            entry = LedgerEntry(key=k, ttl_seconds=(int(ttl) if isinstance(ttl, (int, float)) else None))
            if raw is not None:
                try:
                    obj = json.loads(raw)
                    entry.status = str(obj.get("status")) if isinstance(obj, dict) else None
                    entry.ts = int(obj.get("ts")) if isinstance(obj, dict) and obj.get("ts") is not None else None
                    entry.job_id = str(obj.get("job_id")) if isinstance(obj, dict) else None
                    entry.raw = obj if isinstance(obj, dict) else raw
                except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
                    entry.raw = raw
                    entry.status = str(raw)
            out["idempotency"] = entry
        if dedupe_key:
            k = f"embeddings:ledger:dedupe:{dedupe_key}"
            raw = await client.get(k)
            ttl = await client.ttl(k)
            entry = LedgerEntry(key=k, ttl_seconds=(int(ttl) if isinstance(ttl, (int, float)) else None))
            if raw is not None:
                try:
                    obj = json.loads(raw)
                    entry.status = str(obj.get("status")) if isinstance(obj, dict) else None
                    entry.ts = int(obj.get("ts")) if isinstance(obj, dict) and obj.get("ts") is not None else None
                    entry.job_id = str(obj.get("job_id")) if isinstance(obj, dict) else None
                    entry.raw = obj if isinstance(obj, dict) else raw
                except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
                    entry.raw = raw
                    entry.status = str(raw)
            out["dedupe"] = entry
        return out
    finally:
        await _redis_factory.ensure_async_client_closed(client)


# ---------------------------------------------------------------------------
# Re-embed Scheduling (admin only)
# ---------------------------------------------------------------------------

class ReembedScheduleRequest(BaseModel):
    media_id: int = Field(..., description="Target media_id to re-embed")
    user_id: str | None = Field(default=None, description="Owner user id; defaults to current admin")
    idempotency_key: str | None = Field(default=None, description="Optional idempotency key to dedupe creation")
    dedupe_key: str | None = Field(default=None, description="Optional dedupe key; defaults to idempotency_key if not provided")
    operation_id: str | None = Field(default=None, description="Optional operation id for replay prevention")
    priority: int | None = Field(default=50, ge=0, le=100)
    user_tier: str | None = Field(default="free")
    embedder_name: str | None = None
    embedder_version: str | None = None


class ReembedScheduleResponse(BaseModel):
    id: int
    uuid: str | None = None
    status: str
    domain: str
    queue: str
    job_type: str


@router.post(
    "/embeddings/reembed/schedule",
    response_model=ReembedScheduleResponse,
    summary="Schedule a re-embed expansion job (admin only)",
    dependencies=[Depends(RequirePermission(EMBEDDINGS_ADMIN))],
)
async def schedule_reembed(
    req: ReembedScheduleRequest,
    request: Request,
    current_user: User = Depends(get_request_user),
):
    """Create a media embeddings Jobs row to re-embed content.

    Domain: embeddings, Queue: EMBEDDINGS_JOBS_QUEUE (default),
    Job Types: embeddings_pipeline (root) with Redis Streams chunking stage.
    """
    # Build payload
    uid = str(req.user_id or current_user.id)
    payload = {
        "user_id": uid,
        "media_id": int(req.media_id),
        "embedding_model": req.embedder_name,
        "embedding_provider": None,
        "request_source": "reembed",
        "operation_id": req.operation_id,
        "user_tier": req.user_tier or "free",
        "embedder_version": req.embedder_version,
        "current_stage": "chunking",
        "force_regenerate": False,
    }
    # Construct default idempotency/dedupe if not provided
    idempotency_key = req.idempotency_key or f"reembed:{uid}:{int(req.media_id)}:{req.embedder_name or ''}:{req.embedder_version or ''}"

    # Create job via JobManager
    try:
        from tldw_Server_API.app.core.Jobs.manager import JobManager  # local import to avoid hard dep at import-time
        db_url = os.getenv("JOBS_DB_URL")
        backend = "postgres" if (db_url and db_url.startswith("postgres")) else None
        jm = JobManager(backend=backend, db_url=db_url)
        queue = (os.getenv("EMBEDDINGS_JOBS_QUEUE") or "default").strip() or "default"
        root_queue = (os.getenv("EMBEDDINGS_ROOT_JOBS_QUEUE") or "").strip()
        if not root_queue:
            root_queue = "low" if queue != "low" else "default"
        rid = ensure_request_id(request) if request is not None else None
        tp = ensure_traceparent(request) if request is not None else ""
        priority = max(1, min(10, int((req.priority or 50) / 10)))
        root_row = jm.create_job(
            domain="embeddings",
            queue=root_queue,
            job_type="embeddings_pipeline",
            payload=payload,
            owner_user_id=uid,
            priority=priority,
            idempotency_key=idempotency_key,
            request_id=rid,
        )
        from tldw_Server_API.app.core.Embeddings import redis_pipeline

        stage_payload = dict(payload)
        stage_payload["root_job_uuid"] = root_row.get("uuid")
        stage_payload["parent_job_uuid"] = root_row.get("uuid")
        stage_payload["user_id"] = uid
        if rid:
            stage_payload["request_id"] = rid
        if tp:
            stage_payload["trace_id"] = tp
        if idempotency_key:
            stage_payload["idempotency_key"] = f"{idempotency_key}:chunking"
        try:
            stream_id = redis_pipeline.enqueue_chunking_job(
                payload=stage_payload,
                root_job_uuid=str(root_row.get("uuid") or ""),
                force_regenerate=False,
                require_redis=not redis_pipeline.allow_stub(),
            )
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            with suppress(_EMBEDDINGS_NONCRITICAL_EXCEPTIONS):
                jm.fail_job(
                    int(root_row["id"]),
                    error="Failed to enqueue re-embed job to Redis",
                    retryable=False,
                    enforce=False,
                )
            raise
        get_ps_logger(request_id=rid, ps_component="endpoint", ps_job_kind="reembed", traceparent=tp).info(
            "Scheduled re-embed job: root_id=%s stream_id=%s media_id=%s",
            root_row.get("id"),
            stream_id,
            payload.get("media_id"),
        )
        return ReembedScheduleResponse(
            id=int(root_row.get("id")),
            uuid=root_row.get("uuid"),
            status=str(root_row.get("status")),
            domain=str(root_row.get("domain")),
            queue=str(root_row.get("queue")),
            job_type=str(root_row.get("job_type")),
        )
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as e:
        raise HTTPException(status_code=500, detail="Failed to schedule re-embed") from e


# ---------------------------------------------------------------------------
# Orchestrator snapshot + SSE (admin only)
# ---------------------------------------------------------------------------


async def _sse_orchestrator_stream(client: aioredis.Redis):
    import asyncio as _asyncio
    import random as _random
    while True:
        try:
            payload = await _requests._build_orchestrator_snapshot(client)
            data = json.dumps(payload)
            # Emit event type for clients that use it
            yield f"event: summary\ndata: {data}\n\n"
            # Optional heartbeat comment
            yield ":\n\n"
            # Jittered interval around 5s
            await _asyncio.sleep(_random.uniform(4.5, 5.5))  # nosec B311 - non-cryptographic retry jitter
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            # Keep the stream alive; emit a sanitized error and log details server-side
            try:
                logger.exception("Orchestrator stream error")
                yield f"event: error\ndata: {json.dumps({'error': 'Temporary service error'})}\n\n"
            except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
                pass
            await _asyncio.sleep(_random.uniform(4.5, 5.5))  # nosec B311 - non-cryptographic retry jitter


@router.get(
    "/embeddings/orchestrator/events",
    summary="SSE: embeddings orchestrator live summary (admin only)",
    response_class=StreamingResponse,
    responses={
        200: {
            "description": "Embeddings orchestrator event stream.",
            "content": {"text/event-stream": {}},
        },
    },
    dependencies=[Depends(RequirePermission(EMBEDDINGS_ADMIN))],
)
async def orchestrator_events(_current_user: User = Depends(get_request_user)):
    # Admin/embeddings-admin gate is enforced via AuthNZ permissions; _current_user is used for audit context.
    try:
        logger.info(
            "Embeddings orchestrator SSE connection initiated",
            extra={"user_id": getattr(_current_user, "id", None)},
        )
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        # Audit logging is best-effort and must not break the SSE stream
        pass
    client = await _requests._get_redis_client()

    # Legacy path (default): keep existing SSE generator behavior
    if os.getenv("STREAMS_UNIFIED", "0") != "1":
        async def _gen():
            try:
                orchestrator_sse_connections.inc()
                async for chunk in _sse_orchestrator_stream(client):
                    yield chunk
            finally:
                try:
                    orchestrator_sse_connections.dec()
                    orchestrator_sse_disconnects_total.inc()
                except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
                    pass
                await _redis_factory.ensure_async_client_closed(client)
        return StreamingResponse(_gen(), media_type="text/event-stream")

    # Unified path (flagged): use SSEStream with standardized heartbeats and error handling
    async def _gen_unified():
        import random as _random
        try:
            orchestrator_sse_connections.inc()
            stream = _streams.SSEStream(
                # Honor env defaults for interval/mode; allow overriding via env
                heartbeat_interval_s=None,
                heartbeat_mode=None,
                close_on_error=False,  # do not close the stream on transient errors
                labels={"component": "embeddings", "endpoint": "orchestrator_events"},
            )

            async def _produce():
                while True:
                    try:
                        payload = await _requests._build_orchestrator_snapshot(client)
                        await stream.send_event("summary", payload)
                    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
                        # Emit a non-fatal sanitized error frame and continue; log details server-side
                        logger.exception("Provider error during orchestrator snapshot")
                        await stream.error("provider_error", "Temporary service error", data=None, close=False)
                    # Jittered ~5s cadence
                    await asyncio.sleep(_random.uniform(4.5, 5.5))  # nosec B311 - non-cryptographic retry jitter

            producer = asyncio.create_task(_produce())
            try:
                async for line in stream.iter_sse():
                    yield line
            except asyncio.CancelledError:
                # Client cancelled: cancel producer promptly and re-raise
                if not producer.done():
                    with suppress(_EMBEDDINGS_NONCRITICAL_EXCEPTIONS):
                        producer.cancel()
                    with suppress(_EMBEDDINGS_NONCRITICAL_EXCEPTIONS):
                        await asyncio.gather(producer, return_exceptions=True)
                raise
            else:
                # Normal shutdown: the producer loop is long-running, so cancel before awaiting it.
                if not producer.done():
                    with suppress(_EMBEDDINGS_NONCRITICAL_EXCEPTIONS):
                        producer.cancel()
                    with suppress(_EMBEDDINGS_NONCRITICAL_EXCEPTIONS):
                        await asyncio.gather(producer, return_exceptions=True)
        finally:
            try:
                orchestrator_sse_connections.dec()
                orchestrator_sse_disconnects_total.inc()
            except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
                pass
            await _redis_factory.ensure_async_client_closed(client)

    headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    }
    return StreamingResponse(_gen_unified(), media_type="text/event-stream", headers=headers)


@router.get(
    "/embeddings/orchestrator/summary",
    summary="Orchestrator summary for polling (admin only)",
    dependencies=[Depends(RequirePermission(EMBEDDINGS_ADMIN))],
)
async def orchestrator_summary(current_user: User = Depends(get_request_user)):
    """Return a snapshot identical to the SSE payload.

    Includes: queues, dlq, ages, stages, flags, ts
    """
    client: aioredis.Redis | None = None
    def _zero_snapshot() -> dict[str, Any]:
        return {"queues": {}, "dlq": {}, "ages": {}, "stages": {}, "flags": {}, "ts": datetime.utcnow().timestamp()}

    try:
        client = await _requests._get_redis_client()
        if getattr(client, "_tldw_is_stub", False):
            with suppress(_EMBEDDINGS_NONCRITICAL_EXCEPTIONS):
                orchestrator_summary_failures_total.inc()
            snapshot = _zero_snapshot()
            await _redis_factory.ensure_async_client_closed(client)
            client = None
            return snapshot
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        with suppress(_EMBEDDINGS_NONCRITICAL_EXCEPTIONS):
            orchestrator_summary_failures_total.inc()
        return _zero_snapshot()
    try:
        return await _requests._build_orchestrator_snapshot(client)
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        with suppress(_EMBEDDINGS_NONCRITICAL_EXCEPTIONS):
            orchestrator_summary_failures_total.inc()
        return _zero_snapshot()
    finally:
        await _redis_factory.ensure_async_client_closed(client)
