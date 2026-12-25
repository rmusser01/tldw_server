"""The POST /embeddings request flows: admission, quotas, RG tokens, formatting (TASK-13950.28)."""

from __future__ import annotations

import base64
import json
import os
import time
import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import suppress
from typing import Any

import numpy as np
import redis.asyncio as aioredis
from fastapi import BackgroundTasks, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from loguru import logger

import tldw_Server_API.app.core.config as _config
import tldw_Server_API.app.core.Embeddings.engine_execution as _engine_execution
import tldw_Server_API.app.core.Embeddings.provider_runtime as _runtime
import tldw_Server_API.app.core.Embeddings.request_execution as _execution
import tldw_Server_API.app.core.Embeddings.request_policy as _policy
import tldw_Server_API.app.core.Embeddings.result_mapping as _result_mapping
import tldw_Server_API.app.core.Infrastructure.redis_factory as _redis_factory
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, resolve_user_id_for_request
from tldw_Server_API.app.api.v1.schemas.embeddings_models import (
    CreateEmbeddingRequest,
    CreateEmbeddingResponse,
    EmbeddingData,
    EmbeddingsBatchRequest,
    EmbeddingsBatchResponse,
    EmbeddingUsage,
)
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthContext, AuthPrincipal, is_single_user_principal
from tldw_Server_API.app.core.AuthNZ.settings import is_single_user_profile_mode
from tldw_Server_API.app.core.config_sections.redis import redis_url_env
from tldw_Server_API.app.core.Embeddings.orchestrator import PreparedEmbeddingRequest
from tldw_Server_API.app.core.Embeddings.provider_runtime import (
    _EMBEDDINGS_NONCRITICAL_EXCEPTIONS,
    _cfg_int,
    get_or_create_counter,
    get_or_create_gauge,
    get_or_create_histogram,
)
from tldw_Server_API.app.core.Embeddings.redis_pipeline import load_queues
from tldw_Server_API.app.core.Embeddings.request_types import (
    EmbeddingDomainError,
    EmbeddingInputError,
    EmbeddingRateLimitError,
    EmbeddingRequestContext,
)
from tldw_Server_API.app.core.Infrastructure.redis_factory import create_async_redis_client
from tldw_Server_API.app.core.Resource_Governance.deps import derive_entity_key
from tldw_Server_API.app.core.Resource_Governance.governor import RGRequest
from tldw_Server_API.app.core.testing import env_flag_enabled, is_test_mode, is_truthy
from tldw_Server_API.app.core.Usage.usage_tracker import backfill_legacy_tokens_to_ledger, log_llm_usage

# Create metrics using safe getters
embedding_requests_total = get_or_create_counter(
    'embedding_requests_total',
    'Total number of embedding requests',
    ['provider', 'model', 'status']
)


embedding_request_duration = get_or_create_histogram(
    'embedding_request_duration_seconds',
    'Duration of embedding requests',
    ['provider', 'model']
)


active_embedding_requests = get_or_create_gauge(
    'active_embedding_requests',
    'Number of active embedding requests'
)


# Additional observability counters
embedding_provider_failures = get_or_create_counter(
    'embedding_provider_failures_total',
    'Provider failures by reason',
    ['provider', 'model', 'reason']
)


embedding_fallbacks_total = get_or_create_counter(
    'embedding_fallbacks_total',
    'Count of provider fallbacks taken',
    ['from_provider', 'to_provider']
)


embedding_token_inputs_total = get_or_create_counter(
    'embedding_token_inputs_total',
    'Number of requests using token array inputs',
    ['mode']  # single or batch
)


# Export queue age and stage flags for Prometheus scraping
embedding_queue_age_current_seconds = get_or_create_gauge(
    'embedding_queue_age_current_seconds',
    'Current age (seconds) of oldest message per queue',
    ['queue_name']
)


embedding_stage_flag = get_or_create_gauge(
    'embedding_stage_flag',
    'Per-stage control flags as gauges (1=true,0=false)',
    ['stage', 'flag']
)


# Backpressure and quotas configuration
def _cfg_float(name: str, default_val: float) -> float:
    try:
        v = _config.settings.get(name, None)
        if isinstance(v, (int, float)):
            return float(v)
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        pass
    try:
        env = os.getenv(name)
        if env is not None and str(env).strip() != "":
            return float(env)
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        pass
    return float(default_val)


BP_MAX_DEPTH = int(_cfg_int("EMB_BACKPRESSURE_MAX_DEPTH", 25000))
BP_MAX_AGE_S = _cfg_float("EMB_BACKPRESSURE_MAX_AGE_SECONDS", 300.0)
TENANT_RPS = int(_cfg_int("EMBEDDINGS_TENANT_RPS", 0))  # 0 disables


# Orchestrator snapshot scan cap (prevent unbounded SCAN work per build)
ORCH_SCAN_MAX_KEYS = int(_cfg_int("EMB_ORCH_MAX_SCAN_KEYS", 500))


def _tenant_rps_runtime() -> int:
    """Resolve the effective tenant RPS limit at runtime.

    Prefers the environment variable (handy for tests/overrides) and otherwise
    returns the module-level default.

    Note: The module-level `TENANT_RPS` is already initialized from config/env
    at import time and is also frequently monkeypatched in unit tests. Reading
    `core.config.settings` here would bypass those monkeypatches, so we treat it
    as an initialization-time input only.
    """
    try:
        env_val = os.getenv("EMBEDDINGS_TENANT_RPS")
        if env_val is not None and str(env_val).strip() != "":
            parsed = int(env_val)
            # In pytest, the global conftest sets EMBEDDINGS_TENANT_RPS=0 to
            # disable tenant quotas by default. Allow explicit monkeypatches
            # of TENANT_RPS to override that default within unit tests.
            if (
                parsed <= 0
                and os.getenv("PYTEST_CURRENT_TEST") is not None
                and int(globals().get("TENANT_RPS", 0) or 0) > 0
            ):
                return int(TENANT_RPS)
            return parsed
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        pass
    return TENANT_RPS


async def _orchestrator_depth_and_age(client: aioredis.Redis) -> tuple[int, float]:
    """Return (max_queue_depth, max_queue_age_seconds) for core embeddings queues."""
    queues = load_queues()
    depths = []
    ages = []
    now = time.time()
    for q in queues.streams.values():
        try:
            d = await client.xlen(q)
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            d = 0
        depths.append(int(d or 0))
        try:
            items = await client.xrange(q, "-", "+", count=1)
            if items:
                first_id = items[0][0]
                if isinstance(first_id, bytes):
                    first_id = first_id.decode("ascii")
                if first_id is None:
                    ages.append(0.0)
                    continue
                ts_ms = float(first_id.split("-", 1)[0])
                ages.append(max(0.0, now - (ts_ms / 1000.0)))
            else:
                ages.append(0.0)
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            ages.append(0.0)
    return (max(depths) if depths else 0, max(ages) if ages else 0.0)


def _is_embeddings_backpressure_redis_enabled() -> bool:
    """Return whether Redis-backed embeddings backpressure should inspect streams."""

    redis_enabled_env = os.getenv("REDIS_ENABLED")
    if redis_enabled_env is not None:
        return is_truthy(redis_enabled_env)

    try:
        configured = _config.settings.get("REDIS_ENABLED", None)
        if configured is not None:
            if isinstance(configured, str):
                return is_truthy(configured)
            return bool(configured)
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        pass

    return bool(os.getenv("EMBEDDINGS_REDIS_URL") or redis_url_env())


def _should_enforce_tenant_rps(request: Request) -> bool:
    """
    Decide whether to enforce per-tenant RPS quotas for this request.

    Behaviour:
    - When EMBEDDINGS_TENANT_RPS_PROFILE_AWARE is unset/false (\"0\"/\"false\"/\"off\"):
      fall back to the legacy mode/profile guard via ``_is_multi_user_runtime()``,
      preserving existing behaviour.
    - When the flag is enabled (any other truthy value):
      * Disable tenant quotas for single-user profiles (PROFILE indicating
        local single-user/desktop), regardless of AUTH_MODE.
      * Disable tenant quotas when the authenticated principal is explicitly
        tagged as the single-user profile (helper-detected).
      * Otherwise, treat the runtime as multi-tenant and enforce quotas when
        a positive RPS limit is configured.
    """
    flag = os.getenv("EMBEDDINGS_TENANT_RPS_PROFILE_AWARE", "").strip().lower()
    if flag in {"", "0", "false", "off"}:
        # Compatibility path: preserve legacy AUTH_MODE/profile heuristics.
        return _is_multi_user_runtime()

    principal: AuthPrincipal | None = None
    try:
        ctx = getattr(request.state, "auth", None)
        if isinstance(ctx, AuthContext):
            principal = ctx.principal
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        principal = None

    try:
        single_profile = _is_single_user_profile()
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        single_profile = False

    if single_profile:
        # Local single-user/desktop profiles should not see tenant-style
        # RPS quotas even when AUTH_MODE is misconfigured.
        return False

    # Principal-first: if we can see an explicit single-user principal, do not
    # enforce tenant quotas even under multi-user profiles.
    return principal is None or not is_single_user_principal(principal)


async def _check_backpressure_and_quotas(request: Request, user: User) -> HTTPException | None:
    """Return HTTPException(429) if backpressure or tenant quota exceeded; else None."""
    # Orchestrator-based backpressure
    client = None
    if _is_embeddings_backpressure_redis_enabled():
        try:
            client = await _get_redis_client()
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            client = None
        try:
            if client is not None:
                depth, age = await _orchestrator_depth_and_age(client)
                if depth >= BP_MAX_DEPTH or age >= BP_MAX_AGE_S:
                    retry_after = 5
                    if age >= BP_MAX_AGE_S:
                        retry_after = min(60, int(max(5, age / 2)))
                    headers = {"Retry-After": str(retry_after)}
                    return HTTPException(status_code=429, detail="Backpressure: queue overload", headers=headers)
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            pass
        finally:
            try:
                if client is not None:
                    await _redis_factory.ensure_async_client_closed(client)
            except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug("Failed to close embeddings backpressure Redis client: {}", exc)

    # Per-tenant quotas in multi-user mode
    try:
        # Read tenant RPS dynamically so tests can monkeypatch env at runtime
        tenant_rps = _tenant_rps_runtime()

        if _should_enforce_tenant_rps(request) and tenant_rps > 0:
            client2 = None
            try:
                client2 = await _get_redis_client()
                # Use a single rolling key with 1-second TTL to avoid flakiness across second boundaries
                key = f"embeddings:tenant:rps:{getattr(user, 'id', 'anon')}"
                current = await client2.incr(key)
                # Ensure expiry of 1 second for a strict RPS window
                await client2.expire(key, 1)
                remaining = max(0, tenant_rps - int(current or 0))
                if current > tenant_rps:
                    headers = {"Retry-After": "1", "X-RateLimit-Limit": str(tenant_rps), "X-RateLimit-Remaining": str(0)}
                    return HTTPException(status_code=429, detail="Tenant quota exceeded", headers=headers)
                else:
                    if hasattr(request, 'state'):
                        try:
                            request.state.rate_limit_limit = tenant_rps
                            request.state.rate_limit_remaining = remaining
                        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
                            pass
            finally:
                with suppress(*_EMBEDDINGS_NONCRITICAL_EXCEPTIONS):
                    if client2 is not None:
                        await _redis_factory.ensure_async_client_closed(client2)
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as exc:
        user_id = getattr(user, "id", "anon")
        request_state = getattr(request, "state", None)
        request_id = getattr(request_state, "request_id", None)
        logger.bind(
            user_id=str(user_id),
            request_id=str(request_id) if request_id is not None else None,
            exception_type=type(exc).__name__,
            event="embeddings_tenant_quota_redis_unavailable",
        ).opt(exception=exc).warning("Embeddings tenant quota Redis unavailable; failing closed")
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Tenant quota temporarily unavailable",
            headers={"Retry-After": "1"},
        )
    return None


async def _get_redis_client() -> aioredis.Redis:
    client: aioredis.Redis = await create_async_redis_client(context="embeddings_api")
    return client


def _build_user_metadata(user: User | None) -> dict[str, Any] | None:
    """Create metadata dict for rate limiter propagation.

    In test contexts (TESTING=true), skip attaching user metadata so that
    the embeddings batcher does not apply rate limiting during tests.
    """
    try:
        # Bypass rate limiting propagation in tests
        if env_flag_enabled("TESTING"):
            return None
        if user is None:
            return None
        user_id = getattr(user, "id", None)
        if user_id is None:
            return None
        return {"user_id": str(user_id)}
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        return None


def _build_embedding_request_context(
    *,
    request: Request,
    embedding_request: CreateEmbeddingRequest,
    current_user: User,
    x_provider: str | None,
) -> EmbeddingRequestContext:
    request_id = None
    try:
        request_id = (
            getattr(request.state, "request_id", None)
            or request.headers.get("X-Request-ID")
        )
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        request_id = None
    return EmbeddingRequestContext(
        user_id=getattr(current_user, "id", None),
        model_field=embedding_request.model,
        provider_header=x_provider,
        dimensions=embedding_request.dimensions,
        encoding_format=embedding_request.encoding_format,
        request_id=request_id,
        endpoint_path=str(getattr(getattr(request, "url", None), "path", "/api/v1/embeddings")),
        testing=env_flag_enabled("TESTING") or is_test_mode(),
    )


def _embedding_domain_error_to_http(exc: EmbeddingDomainError) -> HTTPException | JSONResponse:
    if exc.code == "input_too_long":
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "error": "input_too_long",
                "message": exc.message,
                "details": exc.details,
            },
        )

    if exc.code in {
        "empty_input",
        "invalid_input_type",
        "too_many_inputs",
        "invalid_token_array",
        "unknown_provider",
        "provider_model_mismatch",
        "invalid_dimensions",
        "model_required",
    } or isinstance(exc, EmbeddingInputError):
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=exc.message)

    if exc.code in {"provider_denied", "model_denied"}:
        return HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=exc.message)

    if exc.code == "provider_unsupported":
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=exc.message)

    if exc.code == "provider_rate_limited" or isinstance(exc, EmbeddingRateLimitError):
        headers = None
        if exc.retry_after is not None:
            headers = {"Retry-After": str(int(exc.retry_after))}
        return HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=exc.message,
            headers=headers,
        )

    if exc.code == "missing_provider_credentials":
        provider = exc.provider or "unknown"
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error_code": "missing_provider_credentials",
                "message": exc.message or f"Embeddings provider '{provider}' requires an API key.",
            },
        )

    if exc.code == "provider_malformed_response":
        return HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=exc.message)

    if exc.code in {
        "provider_unavailable",
        "fallback_exhausted",
        "circuit_breaker_open",
        "internal_execution_failure",
    }:
        return HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=exc.message)

    return HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=exc.message)


def _record_embedding_fallback(from_provider: str, to_provider: str) -> None:
    try:
        embedding_fallbacks_total.labels(from_provider=from_provider, to_provider=to_provider).inc()
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug("Failed to record embedding fallback metric: {}", exc)


def _record_embedding_provider_failure(provider: str, model: str, error: EmbeddingDomainError) -> None:
    try:
        reason = f"http_{_embedding_domain_error_to_http(error).status_code}"
        embedding_provider_failures.labels(provider=provider, model=model, reason=reason).inc()
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug("Failed to record embedding provider failure metric: {}", exc)


async def _reserve_embedding_rg_tokens(
    *,
    request: Request,
    current_user: User,
    token_total: int,
) -> tuple[Any | None, str | None, str | None, int]:
    try:
        rg_governor = getattr(request.app.state, "rg_governor", None)
        rg_loader = getattr(request.app.state, "rg_policy_loader", None)
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        return None, None, None, 0

    if rg_governor is None or rg_loader is None:
        return None, None, None, 0

    try:
        policy_id = str(getattr(request.state, "rg_policy_id", None) or "embeddings.default")
        # Never the client's X-Request-ID: a repeated op_id replays the cached reservation.
        op_id = str(uuid.uuid4())
        entity = derive_entity_key(request)
        try:
            entity_scope, entity_value = entity.split(":", 1)
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            user_id = resolve_user_id_for_request(
                current_user,
                error_status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
            entity_scope, entity_value = "user", str(user_id)

        daily_cap = 0
        try:
            pol = rg_loader.get_policy(policy_id) or {}
            daily_cap = int((pol.get("tokens") or {}).get("daily_cap") or 0)
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            daily_cap = 0
        if daily_cap > 0:
            await backfill_legacy_tokens_to_ledger(
                entity_scope=str(entity_scope),
                entity_value=str(entity_value),
            )

        reserved_units = max(1, int(token_total or 0))
        dec, handle_id = await rg_governor.reserve(
            RGRequest(
                entity=entity,
                categories={"tokens": {"units": int(reserved_units)}},
                tags={"policy_id": policy_id, "endpoint": request.url.path},
            ),
            op_id=op_id,
        )
        if not bool(getattr(dec, "allowed", False)):
            retry_after = int(getattr(dec, "retry_after", None) or 1)
            headers = {"Retry-After": str(retry_after)}
            try:
                pol = rg_loader.get_policy(policy_id) or {}
                per_min = int((pol.get("tokens") or {}).get("per_min") or 0)
                limit_val = per_min or int((pol.get("tokens") or {}).get("daily_cap") or 0)
                if limit_val:
                    headers.update(
                        {
                            "X-RateLimit-Limit": str(limit_val),
                            "X-RateLimit-Remaining": "0",
                            "X-RateLimit-Reset": str(retry_after),
                        }
                    )
                    if per_min > 0:
                        headers.update(
                            {
                                "X-RateLimit-PerMinute-Limit": str(per_min),
                                "X-RateLimit-PerMinute-Remaining": "0",
                                "X-RateLimit-Tokens-Remaining": "0",
                            }
                        )
            except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
                pass
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded",
                headers=headers,
            )
        return rg_governor, str(handle_id), op_id, reserved_units
    except HTTPException:
        raise
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as rg_exc:
        logger.debug(f"RG tokens reserve skipped: {rg_exc}")
        return None, None, None, 0


def _prepared_total_tokens(prepared: Any) -> int:
    normalized = getattr(prepared, "normalized_input", None)
    if normalized is None:
        normalized = getattr(prepared, "normalized", None)
    return int(getattr(normalized, "total_tokens", None) or getattr(prepared, "total_tokens", 0) or 0)


def _format_embedding_result_data(
    vectors: Sequence[Sequence[float]],
    encoding_format: str | None,
    *,
    embeddings_from_adapter: bool = False,
) -> list[EmbeddingData]:
    output_data: list[EmbeddingData] = []
    fmt = encoding_format or "float"
    for index, embedding in enumerate(vectors):
        embedding_values = list(embedding)
        arr, did_l2 = _policy.decide_and_apply_l2(
            embedding_values,
            fmt,
            embeddings_from_adapter=embeddings_from_adapter,
        )
        processed_value: str | list[float]
        if fmt == "base64":
            processed_value = base64.b64encode(arr.tobytes()).decode("utf-8")
        else:
            processed_value = arr.tolist() if did_l2 else embedding_values
        output_data.append(EmbeddingData(embedding=processed_value, index=index))
    return output_data


async def _create_embedding_with_orchestrator(
    *,
    request: Request,
    embedding_request: CreateEmbeddingRequest,
    current_user: User,
    background_tasks: BackgroundTasks,
    x_provider: str | None,
    response: Response | None,
) -> CreateEmbeddingResponse | JSONResponse:
    """Create embeddings through the inline workflow (the only POST /embeddings flow since TASK-13950.223)."""
    _ = background_tasks
    if not _engine_execution.EMBEDDINGS_AVAILABLE:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Embeddings service unavailable; dependencies not installed",
        )

    active_embedding_requests.inc()
    start_time = time.time()
    rg_governor = None
    rg_handle_id: str | None = None
    rg_commit_op_id: str | None = None
    rg_reserved_units = 0
    rg_actual_units = 0

    try:
        exc = await _check_backpressure_and_quotas(request, current_user)
        if exc is not None:
            raise exc

        user_metadata = _build_user_metadata(current_user)
        context = _build_embedding_request_context(
            request=request,
            embedding_request=embedding_request,
            current_user=current_user,
            x_provider=x_provider,
        )
        endpoint_executor = _execution._EndpointEmbeddingExecutor(
            request=request,
            current_user=current_user,
            user_metadata=user_metadata,
        )
        orchestrator = _execution._build_embedding_request_orchestrator(
            request=request,
            current_user=current_user,
            user_metadata=user_metadata,
            context=context,
            executor=endpoint_executor,
            record_fallback=_record_embedding_fallback,
            record_provider_failure=_record_embedding_provider_failure,
        )

        mapped_domain_error: HTTPException | None = None
        try:
            async def _reserve_before_execute(prepared: PreparedEmbeddingRequest) -> None:
                """Count token-array input, then reserve RG units before cache/provider execution."""
                nonlocal rg_governor, rg_handle_id, rg_commit_op_id, rg_reserved_units
                input_mode = prepared.normalized_input.token_input_mode
                if input_mode != "none":
                    try:
                        embedding_token_inputs_total.labels(mode=input_mode).inc()
                    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as exc:
                        logger.debug("Failed to record embedding token input metric: {}", exc)
                rg_reserved_units = max(1, _prepared_total_tokens(prepared))
                rg_governor, rg_handle_id, rg_commit_op_id, rg_reserved_units = await _reserve_embedding_rg_tokens(
                    request=request,
                    current_user=current_user,
                    token_total=rg_reserved_units,
                )

            workflow_runner = _execution._build_embedding_inline_workflow_runner(
                orchestrator,
                pre_execute=_reserve_before_execute,
            )
            outcome = await workflow_runner.run(embedding_request.input, context)
        except EmbeddingDomainError as domain_exc:
            mapped = _embedding_domain_error_to_http(domain_exc)
            if isinstance(mapped, JSONResponse):
                return mapped
            mapped_domain_error = mapped
        if mapped_domain_error is not None:
            raise mapped_domain_error

        await endpoint_executor.touch_resolved_credentials(outcome.provider, outcome.model)
        _execution._record_orchestrator_cache_hits(outcome)
        rg_actual_units = int(outcome.total_tokens or outcome.prompt_tokens or rg_reserved_units)
        for header_name, header_value in _result_mapping.map_embedding_response_headers(outcome).items():
            if response is not None:
                response.headers[str(header_name)] = str(header_value)

        output_data = _format_embedding_result_data(
            outcome.vectors,
            embedding_request.encoding_format,
            embeddings_from_adapter=outcome.embeddings_from_adapter,
        )

        duration = time.time() - start_time
        embedding_request_duration.labels(
            provider=outcome.provider,
            model=outcome.model,
        ).observe(duration)
        embedding_requests_total.labels(
            provider=outcome.provider,
            model=outcome.model,
            status="success",
        ).inc()

        logger.info(
            f"Created {len(output_data)} embeddings",
            extra={
                "user_id": current_user.id,
                "provider": outcome.provider,
                "model": outcome.model,
                "duration": duration,
                "fallback_from": outcome.fallback_from,
            },
        )

        try:
            user_id = getattr(current_user, "id", None)
            api_key_id = None
            try:
                if request is not None and hasattr(request, "state"):
                    api_key_id = getattr(request.state, "api_key_id", None)
            except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
                api_key_id = None
            await log_llm_usage(
                user_id=user_id,
                key_id=api_key_id,
                request=request,
                endpoint=f"{request.method}:{request.url.path}",
                operation="embeddings",
                provider=outcome.provider,
                model=outcome.model,
                status=200,
                latency_ms=int(duration * 1000),
                prompt_tokens=int(outcome.prompt_tokens or 0),
                completion_tokens=0,
                total_tokens=int(outcome.total_tokens or 0),
                request_id=(
                    getattr(getattr(request, "state", None), "request_id", None)
                    or request.headers.get("X-Request-ID")
                ),
            )
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            pass

        try:
            if hasattr(request, "state") and response is not None:
                if getattr(request.state, "rate_limit_limit", None) is not None:
                    response.headers["X-RateLimit-Limit"] = str(request.state.rate_limit_limit)
                    response.headers["X-RateLimit-Remaining"] = str(request.state.rate_limit_remaining)
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            pass

        return CreateEmbeddingResponse(
            data=output_data,
            model=(
                f"{outcome.provider}:{outcome.model}"
                if outcome.provider != "openai"
                else outcome.model
            ),
            usage=EmbeddingUsage(
                prompt_tokens=int(outcome.prompt_tokens or 0),
                total_tokens=int(outcome.total_tokens or 0),
            ),
        )
    finally:
        try:
            if rg_governor is not None and rg_handle_id:
                actual = int(rg_actual_units or rg_reserved_units or 0)
                actual = max(0, actual)
                await rg_governor.commit(
                    rg_handle_id,
                    actuals={"tokens": int(actual)},
                    op_id=rg_commit_op_id,
                )
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as rg_commit_exc:
            logger.debug(f"RG tokens commit skipped/failed: {rg_commit_exc}")
        active_embedding_requests.dec()


def _is_single_user_profile() -> bool:
    """Check if profile indicates single-user deployment."""
    try:
        return is_single_user_profile_mode()
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug("Failed to resolve profile for runtime mode: {}", exc)
        return False


def _is_multi_user_runtime() -> bool:
    """Detect whether the current runtime should be treated as multi-user."""
    try:
        return not _is_single_user_profile()
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        return True


def orchestrator_priority_enabled() -> bool:
    """Resolve priority reporting for both sampling and snapshot construction."""
    return os.getenv("EMBEDDINGS_PRIORITY_ENABLED", "false").lower() in ("1", "true", "yes")


async def _worker_metrics(client: aioredis.Redis) -> AsyncIterator[str | bytes | None]:
    """Bound both total keys and MGET size, even if SCAN exceeds its count hint."""
    remaining = ORCH_SCAN_MAX_KEYS
    batch_size = 100
    cursor = 0
    mget = getattr(client, "mget", None)
    # MATCH may return empty pages across a large, unrelated keyspace.
    for _ in range(ORCH_SCAN_MAX_KEYS):
        cursor, keys = await client.scan(cursor, match="worker:metrics:*", count=batch_size)
        count = min(remaining, len(keys))
        for start in range(0, count, batch_size):
            batch = keys[start:min(start + batch_size, count)]
            if mget is None:
                # The in-memory Redis adapter only implements single-key GET.
                for key in batch:
                    yield await client.get(key)
            else:
                for value in await mget(batch):
                    yield value
        remaining -= count
        if cursor == 0 or remaining == 0:
            return
    if cursor:
        logger.warning("Orchestrator worker scan reached its page limit, reporting partial stage counters")


async def _build_orchestrator_snapshot(client: aioredis.Redis, now_ts: float | None = None) -> dict[str, Any]:
    """Compute a single orchestrator snapshot.

    Returns dict with keys: queues, dlq, ages, stages, flags, ts
    """
    from time import time as _now
    if now_ts is None:
        now_ts = _now()

    # Build the same structure as get_dlq_stats and add queue ages and stage flags
    queues = load_queues()
    depths: dict[str, int] = {}
    dlq_depths: dict[str, int] = {}
    ages: dict[str, float] = {}
    # Optional per-priority depths when priority routing is enabled
    priority_enabled = orchestrator_priority_enabled()
    priority_depths: dict[str, dict[str, int]] = {"chunking": {}, "embedding": {}, "storage": {}, "content": {}}
    for stage, q in queues.streams.items():
        try:
            depths[q] = await client.xlen(q)
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            depths[q] = 0
        # Expose per-priority sub-queue depths (high/normal/low)
        if priority_enabled:
            for pr in ("high", "normal", "low"):
                sub = f"{q}:{pr}"
                try:
                    dsub = await client.xlen(sub)
                except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
                    dsub = 0
                depths[sub] = dsub
                priority_depths[stage][pr] = dsub
        # queue age (oldest entry)
        try:
            rng = await client.xrange(q, min='-', max='+', count=1)
            if rng:
                first_id, _ = rng[0]
                ts_ms = int(str(first_id).split('-')[0])
                ages[q] = max(0.0, (now_ts * 1000 - ts_ms) / 1000.0)
            else:
                ages[q] = 0.0
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            ages[q] = 0.0
        dq = queues.dlq_stream(stage)
        try:
            dlq_depths[dq] = await client.xlen(dq)
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            dlq_depths[dq] = 0
        with suppress(*_EMBEDDINGS_NONCRITICAL_EXCEPTIONS):
            embedding_queue_age_current_seconds.labels(queue_name=q).set(float(ages.get(q, 0.0)))

    # stage counters (aggregate from worker snapshots)
    stages: dict[str, dict[str, int]] = {
        "chunking": {"processed": 0, "failed": 0},
        "embedding": {"processed": 0, "failed": 0},
        "storage": {"processed": 0, "failed": 0},
        "content": {"processed": 0, "failed": 0},
    }
    with suppress(*_EMBEDDINGS_NONCRITICAL_EXCEPTIONS):
        async for data in _worker_metrics(client):
            if not data:
                continue
            try:
                m = json.loads(data)
                st = str(m.get("worker_type", "")).lower()
                if st in stages:
                    stages[st]["processed"] += int(m.get("jobs_processed", 0) or 0)
                    stages[st]["failed"] += int(m.get("jobs_failed", 0) or 0)
            except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
                continue

    # stage flags
    flags: dict[str, dict[str, bool]] = {}
    for st in ("chunking", "embedding", "storage", "content"):
        p = await client.get(f"embeddings:stage:{st}:paused")
        d = await client.get(f"embeddings:stage:{st}:drain")
        flags[st] = {
            "paused": str(p).lower() in ("1", "true", "yes"),
            "drain": str(d).lower() in ("1", "true", "yes"),
        }
        try:
            embedding_stage_flag.labels(stage=st, flag="paused").set(1.0 if flags[st]["paused"] else 0.0)
            embedding_stage_flag.labels(stage=st, flag="drain").set(1.0 if flags[st]["drain"] else 0.0)
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            pass

    return {"queues": depths, "dlq": dlq_depths, "ages": ages, "stages": stages, "flags": flags, "priority": priority_depths if priority_enabled else {}, "ts": now_ts}


async def _create_embeddings_batch(
    payload: EmbeddingsBatchRequest,
    request: Request,
    current_user: User,
    response: Response | None,
) -> EmbeddingsBatchResponse | JSONResponse:
    """Run ``POST /embeddings/batch``."""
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
            exc = await _check_backpressure_and_quotas(request, current_user)
            if exc is not None:
                raise exc
    except HTTPException:
        raise
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        pass

    user_metadata = _build_user_metadata(current_user)

    credentials = await _execution._resolve_embeddings_byok(
        provider,
        current_user,
        request,
        model=model,
    )
    if provider in _execution.EMBEDDINGS_PROVIDERS_REQUIRE_KEY and not credentials.api_key:
        if not _execution._should_skip_missing_key(provider, credentials):
            _execution._raise_missing_embeddings_key(provider)
    embeddings = await _execution._create_owned_batches_with_oauth_retry(
        texts,
        provider=provider,
        model=model,
        dimensions=payload.dimensions,
        credentials=credentials,
        metadata=user_metadata,
        current_user=current_user,
        request=request,
    )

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


async def _embedding_model_info(
    model_id: str,
    request: Request,
    provider: str | None,
    current_user: User,
) -> dict[str, Any]:
    """Run ``GET /embeddings/models/{model_id}``: probe the model and report its dimension."""
    model = model_id
    resolved_provider = _policy.guess_provider_for_model(model, provider)

    if not _policy.is_model_allowed(resolved_provider, model):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model not available")
    _runtime._refuse_unimplemented_provider(resolved_provider)

    user_metadata = _build_user_metadata(current_user)

    try:
        credentials = await _execution._resolve_embeddings_byok(
            resolved_provider,
            current_user,
            request,
            model=model,
        )
        if resolved_provider in _execution.EMBEDDINGS_PROVIDERS_REQUIRE_KEY and not credentials.api_key:
            _execution._raise_missing_embeddings_key(resolved_provider)
        vectors = await _execution._create_owned_batches_with_oauth_retry(
            ["model probe"],
            provider=resolved_provider,
            model=model,
            dimensions=None,
            credentials=credentials,
            metadata=user_metadata,
            current_user=current_user,
            request=request,
        )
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
