"""Credentials, the owned-batch OAuth retry and the request executor for embeddings (TASK-13950.28)."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

import numpy as np
from fastapi import HTTPException, Request, status
from loguru import logger

import tldw_Server_API.app.core.config as _config
import tldw_Server_API.app.core.Embeddings.provider_runtime as _runtime
import tldw_Server_API.app.core.Embeddings.request_policy as _policy
import tldw_Server_API.app.core.Embeddings.workflow_runner as _workflow_runner
import tldw_Server_API.app.core.Provider_Credentials.byok_helpers as _byok_helpers
import tldw_Server_API.app.core.Provider_Credentials.byok_runtime as _byok_runtime
import tldw_Server_API.app.core.testing as _testing
from tldw_Server_API.app.core.Chat.bounded_daemon import await_owned_worker
from tldw_Server_API.app.core.Embeddings.execution_coordinator import RecordFallback, RecordProviderFailure
from tldw_Server_API.app.core.Embeddings.orchestrator import EmbeddingExecutorOutput, EmbeddingRequestOrchestrator
from tldw_Server_API.app.core.Embeddings.provider_resolution import resolve_provider_model
from tldw_Server_API.app.core.Embeddings.provider_runtime import (
    _EMBEDDINGS_NONCRITICAL_EXCEPTIONS,
    EmbeddingProvider,
    _embeddings_credential_http_exception,
    get_or_create_counter,
)
from tldw_Server_API.app.core.Embeddings.request_batching import EmbeddingsRateLimitError
from tldw_Server_API.app.core.Embeddings.request_types import (
    EmbeddingDomainError,
    EmbeddingExecutionError,
    EmbeddingExecutionOutcome,
    EmbeddingInputError,
    EmbeddingPolicyError,
    EmbeddingProviderError,
    EmbeddingRateLimitError,
    EmbeddingRequestContext,
)
from tldw_Server_API.app.core.Embeddings.vector_validation import (
    validated_embedding_vectors,
)
from tldw_Server_API.app.core.Embeddings.workflow_runner import EmbeddingInlineWorkflowRunner, PreExecuteHook
from tldw_Server_API.app.core.exceptions import NetworkError, RetryExhaustedError
from tldw_Server_API.app.core.Infrastructure.circuit_breaker import CircuitBreakerOpenError as CircuitBreakerError
from tldw_Server_API.app.core.Provider_Credentials.byok_config import (
    PROVIDER_APP_CONFIG_KEYS,
)
from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import (
    ByokResolutionError,
    ResolvedByokCredentials,
    record_byok_missing_credentials,
    resolve_static_server_fallback_from_snapshot,
)
from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import capture_provider_override_call_snapshot
from tldw_Server_API.app.core.testing import env_flag_enabled

User = Any  # annotation only: core must not import the api's User

byok_oauth_401_retry_total = get_or_create_counter(
    'byok_oauth_401_retry_total',
    'OpenAI OAuth 401 retry outcomes',
    ['provider', 'outcome']
)


_AUTHORITATIVE_SYNC_EMBEDDING_PROVIDERS = frozenset({"openai", "local_api"})


EMBEDDINGS_PROVIDERS_REQUIRE_KEY = {
    "openai",
    "cohere",
    "google",
}


async def _resolve_embeddings_byok(
    provider: str,
    current_user: User | None,
    request: Request | None,
    *,
    model: str | None = None,
    force_oauth_refresh: bool = False,
    rejected_credentials: ResolvedByokCredentials | None = None,
) -> ResolvedByokCredentials:
    user_id_int = getattr(current_user, "id_int", None) if current_user else None
    if user_id_int is None and current_user is not None:
        try:
            raw_id = getattr(current_user, "id", None)
            if raw_id is not None:
                user_id_int = int(raw_id)
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            user_id_int = None
    try:
        override_snapshot = capture_provider_override_call_snapshot(provider)
        override_snapshot.enforce(model)

        rejected_credential_generation = None
        if force_oauth_refresh and rejected_credentials is not None:
            if not isinstance(rejected_credentials, ResolvedByokCredentials):
                raise ByokResolutionError("invalid_provider_credentials", provider)
            try:
                rejected_credential_generation = getattr(
                    rejected_credentials,
                    "_credential_generation",
                    None,
                )
            except Exception:  # noqa: BLE001 - credential metadata fails closed
                raise ByokResolutionError(
                    "invalid_provider_credentials",
                    provider,
                ) from None
            if (
                rejected_credential_generation is not None
                and (
                    not isinstance(rejected_credential_generation, str)
                    or not rejected_credential_generation.strip()
                )
            ):
                raise ByokResolutionError("invalid_provider_credentials", provider)

        try:
            server_config_snapshot = _byok_helpers.load_server_config_snapshot()
            static_fallback = resolve_static_server_fallback_from_snapshot(
                provider,
                server_config_snapshot,
            )
            fallback_override = (
                override_snapshot.server_fallback(static_fallback)
                or static_fallback
            )
        except ByokResolutionError:
            raise
        except Exception:  # noqa: BLE001 - config capture failures must fail closed
            raise ByokResolutionError(
                "invalid_provider_credentials",
                provider,
            ) from None

        resolver_kwargs: dict[str, Any] = {
            "user_id": user_id_int,
            "request": request,
            "force_oauth_refresh": force_oauth_refresh,
            "fallback_override": fallback_override,
            "server_config_snapshot": server_config_snapshot,
        }
        if force_oauth_refresh and rejected_credential_generation is not None:
            resolver_kwargs["rejected_credential_generation"] = (
                rejected_credential_generation
            )
        resolution = await _byok_runtime.resolve_byok_credentials(
            provider,
            **resolver_kwargs,
        )
        override_snapshot.ensure_healthy()
        return resolution
    except ByokResolutionError as exc:
        raise _embeddings_credential_http_exception(exc) from None


def _raise_missing_embeddings_key(provider: str) -> None:
    record_byok_missing_credentials(provider, operation="embeddings")
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail={
            "error_code": "missing_provider_credentials",
            "message": f"Embeddings provider '{provider}' requires an API key.",
        },
    )


def _is_http_401_error(exc: BaseException) -> bool:
    return _runtime._provider_auth_status_code(exc) == status.HTTP_401_UNAUTHORIZED


def _record_oauth_401_retry(provider: str, outcome: str) -> None:
    try:
        byok_oauth_401_retry_total.labels(provider=provider, outcome=outcome).inc()
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        pass


def _should_skip_missing_key(
    provider: str,
    credentials: ResolvedByokCredentials | None = None,
) -> bool:
    if not _testing.is_test_context():
        return False
    if credentials is None:
        return True
    source = getattr(credentials, "source", None)
    return not source or source == "none"


_BYOK_API_URL_FIELD_CANDIDATES = (
    "base_url",
    "api_base_url",
    "api_url",
    "embedding_api_url",
    "endpoint_url",
    "endpoint",
)


def _first_config_url_value(values: Mapping[str, object] | None) -> str | None:
    """Return the first supported endpoint URL value from a config mapping."""
    if not isinstance(values, Mapping):
        return None
    for key in _BYOK_API_URL_FIELD_CANDIDATES:
        value = values.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _provider_app_config_sections(provider: str) -> tuple[str, ...]:
    """Return likely app-config sections for a provider's endpoint overrides."""
    provider_key = (provider or "").strip().lower()
    candidates = [
        PROVIDER_APP_CONFIG_KEYS.get(provider_key),
        f"{provider_key}_api" if provider_key else None,
        provider_key,
        provider_key.replace("_", "-") if provider_key else None,
    ]
    seen: set[str] = set()
    sections: list[str] = []
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        sections.append(candidate)
    return tuple(sections)


def _resolve_credentials_api_url(
    provider: str,
    credentials: ResolvedByokCredentials | None,
) -> str | None:
    """Resolve a BYOK endpoint override from credential fields or merged app config."""
    if credentials is None:
        return None

    credential_fields = getattr(credentials, "credential_fields", None)
    api_url = _first_config_url_value(credential_fields if isinstance(credential_fields, Mapping) else None)
    if api_url:
        return api_url

    app_config = getattr(credentials, "app_config", None)
    if not isinstance(app_config, Mapping):
        return None
    for section_name in _provider_app_config_sections(provider):
        section = app_config.get(section_name)
        api_url = _first_config_url_value(section if isinstance(section, Mapping) else None)
        if api_url:
            return api_url
    return None


def _resolve_embeddings_adapter_base_url(
    provider: str,
    credentials: ResolvedByokCredentials,
) -> str | None:
    """Resolve one request-local endpoint before an embedding adapter dispatches."""
    selected = _resolve_credentials_api_url(provider, credentials)
    if selected:
        return selected.rstrip("/")

    provider_key = (provider or "").strip().lower()
    default_endpoint = _runtime._EMBEDDINGS_ADAPTER_DEFAULT_ENDPOINTS.get(provider_key)
    if default_endpoint is None:
        return None
    if provider_key == "huggingface" and not (
        isinstance(api_key := getattr(credentials, "api_key", None), str) and api_key.strip()
    ):
        return None
    return default_endpoint


def _credentials_require_cache_isolation(
    credentials: ResolvedByokCredentials | None,
) -> bool:
    """Return whether private BYOK state must bypass provider-global state."""
    if credentials is None:
        return False
    uses_byok = getattr(credentials, "uses_byok", None)
    if isinstance(uses_byok, bool):
        return uses_byok
    source = getattr(credentials, "source", None)
    return isinstance(source, str) and source.strip().lower() in {"user", "team", "org"}


async def _await_explicit_sync_embeddings(
    awaitable: Awaitable[Any],
    *,
    provider: str,
    expected: int,
    on_valid_late_result: Callable[[], Awaitable[None] | None],
) -> Any:
    """Own explicit sync fallback work and mark only a strict-valid late result."""

    if (provider or "").strip().lower() not in _AUTHORITATIVE_SYNC_EMBEDDING_PROVIDERS:
        return await awaitable

    async def _mark_valid_result(result: Any) -> None:
        if validated_embedding_vectors(result, expected=expected) is None:
            return
        callback_result = on_valid_late_result()
        if callback_result is not None:
            await callback_result

    return await await_owned_worker(
        awaitable,
        on_cancel_result=_mark_valid_result,
    )


async def _create_owned_provider_batches(
    texts: list[str],
    *,
    provider: str,
    model: str,
    dimensions: int | None,
    credentials: ResolvedByokCredentials,
    metadata: dict[str, Any] | None,
) -> list[list[float]]:
    """Create public provider batches and mark this exact attempt at most once."""

    usage_marked = False

    async def _mark_usage_once() -> None:
        nonlocal usage_marked
        if usage_marked:
            return
        usage_marked = True
        touch_last_used = getattr(credentials, "touch_last_used", None)
        if not callable(touch_last_used):
            return
        result = touch_last_used()
        if asyncio.iscoroutine(result):
            await await_owned_worker(result)

    # Coalesce before splitting so repeated inputs across batches share one derivation.
    unique = list(dict.fromkeys(texts))
    by_text: dict[str, list[float]] = {}
    for batch_start in range(0, len(unique), _runtime.MAX_BATCH_SIZE):
        batch_texts = unique[batch_start : batch_start + _runtime.MAX_BATCH_SIZE]
        batch_vectors = await _await_explicit_sync_embeddings(
            _runtime.create_embeddings_batch_async(
                texts=batch_texts,
                provider=provider,
                model_id=model,
                dimensions=dimensions,
                api_key=credentials.api_key,
                api_url=_resolve_embeddings_adapter_base_url(
                    provider,
                    credentials,
                ),
                metadata=metadata,
                cache_scope_sensitive=_credentials_require_cache_isolation(
                    credentials
                ),
            ),
            provider=provider,
            expected=len(batch_texts),
            on_valid_late_result=_mark_usage_once,
        )
        validated = validated_embedding_vectors(
            batch_vectors,
            expected=len(batch_texts),
        )
        if validated is None:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Embedding provider returned invalid embedding vectors",
            )
        await _mark_usage_once()
        by_text.update(zip(batch_texts, validated, strict=True))
    if len(unique) == len(texts):
        return list(by_text.values())
    return [by_text[text].copy() for text in texts]


class _EndpointEmbeddingCache:
    def __init__(self, should_bypass: Callable[[], bool] | None = None) -> None:
        self._should_bypass = should_bypass or (lambda: False)

    async def get(self, key: str) -> list[float] | None:
        if self._should_bypass():
            return None
        return await _runtime.embedding_cache.get(key)

    async def set(self, key: str, value: list[float]) -> object:
        if self._should_bypass():
            return None
        return await _runtime.embedding_cache.set(key, value)


class _EndpointEmbeddingExecutor:
    def __init__(
        self,
        *,
        request: Request,
        current_user: User,
        user_metadata: dict[str, Any] | None,
    ) -> None:
        self._request = request
        self._current_user = current_user
        self._user_metadata = user_metadata
        self._credential_cache: dict[tuple[str, str], ResolvedByokCredentials] = {}
        self._touched_credentials: set[tuple[str, object]] = set()

    async def create(
        self,
        texts: list[str],
        *,
        provider: str,
        model: str,
        dimensions: int | None,
    ) -> list[list[float]] | EmbeddingExecutorOutput:
        provider = (provider or "").strip().lower()
        try:
            provider_enum = EmbeddingProvider(provider)
        except ValueError as exc:
            raise EmbeddingPolicyError(
                "unknown_provider",
                f"Unknown provider: {provider}",
                provider=provider,
                model=model,
            ) from exc

        credentials = await self._resolve_provider_credentials(provider, model)
        self._ensure_provider_key(provider, model, credentials)

        try:
            vectors = await self._create_provider_batches(
                texts,
                provider_enum,
                provider=provider,
                model=model,
                dimensions=dimensions,
                credentials=credentials,
            )
        except HTTPException as exc:
            if not (
                provider == "openai"
                and getattr(credentials, "auth_source", None) == "oauth"
                and _is_http_401_error(exc)
            ):
                provider_auth_status = _runtime._provider_auth_status_code(exc)
                if provider_auth_status is not None:
                    _runtime._raise_provider_auth_http_exception(provider_auth_status)
                if _is_nonretryable_provider_http_error(exc):
                    raise
                raise _http_exception_to_embedding_domain_error(exc, provider, model) from exc
            try:
                refreshed_credentials = await self._resolve_provider_credentials(
                    provider,
                    model,
                    force_oauth_refresh=True,
                )
            except HTTPException:
                _record_oauth_401_retry(provider, "refresh_failed")
                raise
            except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
                _record_oauth_401_retry(provider, "refresh_failed")
                _runtime._raise_provider_auth_http_exception(
                    _runtime._provider_auth_status_code(exc)
                )
            if not getattr(refreshed_credentials, "api_key", None):
                _record_oauth_401_retry(provider, "refresh_missing_api_key")
                _runtime._raise_provider_auth_http_exception(
                    _runtime._provider_auth_status_code(exc)
                )
            try:
                vectors = await self._create_provider_batches(
                    texts,
                    provider_enum,
                    provider=provider,
                    model=model,
                    dimensions=dimensions,
                    credentials=refreshed_credentials,
                )
            except HTTPException as retry_exc:
                retry_auth_status = _runtime._provider_auth_status_code(retry_exc)
                if retry_auth_status is not None:
                    if retry_auth_status == status.HTTP_401_UNAUTHORIZED:
                        _record_oauth_401_retry(provider, "retry_auth_failed")
                    else:
                        _record_oauth_401_retry(provider, "retry_failed")
                    _runtime._raise_provider_auth_http_exception(retry_auth_status)
                _record_oauth_401_retry(provider, "retry_failed")
                if _is_nonretryable_provider_http_error(retry_exc):
                    raise
                raise _http_exception_to_embedding_domain_error(retry_exc, provider, model) from retry_exc
            _record_oauth_401_retry(provider, "success")
            credentials = refreshed_credentials
        except EmbeddingDomainError:
            raise
        except EmbeddingsRateLimitError as exc:
            raise EmbeddingRateLimitError(
                "provider_rate_limited",
                "Rate limit exceeded",
                retryable=True,
                provider=provider,
                model=model,
                retry_after=getattr(exc, "retry_after", None),
            ) from exc
        except CircuitBreakerError as exc:
            raise EmbeddingExecutionError(
                "circuit_breaker_open",
                "Embedding provider circuit breaker is open",
                retryable=True,
                provider=provider,
                model=model,
                cause_class=type(exc).__name__,
            ) from exc
        except (NetworkError, RetryExhaustedError, ConnectionError, TimeoutError) as exc:
            raise EmbeddingProviderError(
                "provider_unavailable",
                "Embedding provider unavailable",
                retryable=True,
                provider=provider,
                model=model,
                cause_class=type(exc).__name__,
            ) from exc
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as exc:
            raise EmbeddingExecutionError(
                "internal_execution_failure",
                "Embedding provider execution failed",
                retryable=True,
                provider=provider,
                model=model,
                cause_class=type(exc).__name__,
            ) from exc

        vectors = self._validate_vector_count(
            vectors,
            expected=len(texts),
            provider=provider,
            model=model,
        )
        await self._touch_credentials(credentials, provider)
        return vectors

    async def _resolve_provider_credentials(
        self,
        provider: str,
        model: str,
        *,
        force_oauth_refresh: bool = False,
    ) -> ResolvedByokCredentials:
        cache_key = self._credential_cache_key(provider, model)
        cached = self._credential_cache.get(cache_key)
        if cached is not None and not force_oauth_refresh:
            return cached
        credentials = await _resolve_embeddings_byok(
            provider,
            self._current_user,
            self._request,
            model=model,
            force_oauth_refresh=force_oauth_refresh,
            rejected_credentials=(cached if force_oauth_refresh else None),
        )
        self._credential_cache[cache_key] = credentials
        return credentials

    @staticmethod
    def _credential_cache_key(provider: str, model: str) -> tuple[str, str]:
        """Return the normalized provider and exact dispatched-model identity."""
        return (provider or "").strip().lower(), model or ""

    async def preflight_provider(self, provider: str, model: str) -> None:
        credentials = await self._resolve_provider_credentials(provider, model)
        self._ensure_provider_key(provider, model, credentials)

    async def touch_resolved_credentials(self, provider: str, model: str) -> None:
        provider_key = (provider or "").strip().lower()
        if not provider_key:
            return
        credentials = self._credential_cache.get(
            self._credential_cache_key(provider_key, model)
        )
        if credentials is not None:
            await self._touch_credentials(credentials, provider_key)

    def has_cache_sensitive_credentials(self) -> bool:
        """Return whether this request has credentials unsafe for shared caching."""
        return any(
            _credentials_require_cache_isolation(credentials)
            for credentials in self._credential_cache.values()
        )

    def backend_identity(self, provider: str, model: str) -> str | None:
        """Return a cache backend identity using any resolved BYOK endpoint config."""
        provider_key = (provider or "").strip().lower()
        credentials = self._credential_cache.get(
            self._credential_cache_key(provider_key, model)
        )
        try:
            return _orchestrator_backend_identity(provider_key, model, credentials)
        except TypeError:
            return _orchestrator_backend_identity(provider_key, model)

    @staticmethod
    def _ensure_provider_key(
        provider: str,
        model: str,
        credentials: ResolvedByokCredentials,
    ) -> None:
        if provider in EMBEDDINGS_PROVIDERS_REQUIRE_KEY and not credentials.api_key:
            if not _should_skip_missing_key(provider, credentials):
                raise EmbeddingProviderError(
                    "missing_provider_credentials",
                    f"Embeddings provider '{provider}' requires an API key.",
                    provider=provider,
                    model=model,
                )

    async def _create_provider_batches(
        self,
        texts: list[str],
        provider_enum: EmbeddingProvider,
        *,
        provider: str,
        model: str,
        dimensions: int | None,
        credentials: ResolvedByokCredentials,
    ) -> list[list[float]]:
        if (
            provider == "openai"
            and env_flag_enabled("TESTING")
            and not env_flag_enabled("USE_REAL_OPENAI_IN_TESTS")
        ):
            return _synthesize_openai_embeddings(texts, model)

        config = _runtime.build_provider_config(
            provider_enum,
            model,
            credentials.api_key,
            _resolve_embeddings_adapter_base_url(provider, credentials),
            dimensions,
        )
        config["_runtime_credentials_resolved"] = True
        config["_runtime_credentials_private"] = _credentials_require_cache_isolation(
            credentials
        )
        all_vectors: list[list[float]] = []
        for batch_start in range(0, len(texts), _runtime.MAX_BATCH_SIZE):
            batch_texts = texts[batch_start:batch_start + _runtime.MAX_BATCH_SIZE]
            batch_vectors = await _await_explicit_sync_embeddings(
                _runtime.create_embeddings_with_circuit_breaker(
                    batch_texts,
                    provider,
                    model,
                    config,
                    metadata=self._user_metadata,
                    dimensions=dimensions,
                ),
                provider=provider,
                expected=len(batch_texts),
                on_valid_late_result=lambda: self._touch_credentials(
                    credentials,
                    provider,
                ),
            )
            batch_vectors = self._validate_vector_count(
                batch_vectors,
                expected=len(batch_texts),
                provider=provider,
                model=model,
            )
            await self._touch_credentials(credentials, provider)
            all_vectors.extend(batch_vectors)
        return all_vectors

    @staticmethod
    def _validate_vector_count(
        vectors: object,
        *,
        expected: int,
        provider: str,
        model: str,
    ) -> list[list[float]]:
        validated = validated_embedding_vectors(vectors, expected=expected)
        if validated is None:
            count: int | str = len(vectors) if isinstance(vectors, list) else "invalid"
            raise EmbeddingProviderError(
                "provider_malformed_response",
                f"Embedding provider returned {count} embeddings, expected {expected} for batch",
                provider=provider,
                model=model,
            )
        return validated

    async def _touch_credentials(self, credentials: ResolvedByokCredentials, provider: str) -> None:
        provider_key = (provider or "").strip().lower()
        generation = getattr(credentials, "_credential_generation", None)
        snapshot_key: object = (
            generation
            if isinstance(generation, str) and generation.strip()
            else id(credentials)
        )
        usage_key = (provider_key, snapshot_key)
        if usage_key in self._touched_credentials:
            return
        self._touched_credentials.add(usage_key)
        touch_last_used = getattr(credentials, "touch_last_used", None)
        if not callable(touch_last_used):
            return
        try:
            result = touch_last_used()
            if asyncio.iscoroutine(result):
                await await_owned_worker(result)
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(
                "BYOK touch_last_used failed provider={} error_type={}",
                provider_key or "unknown",
                type(exc).__name__,
            )


def _synthesize_openai_embeddings(texts: list[str], model: str) -> list[list[float]]:
    dim = 3072 if "3-large" in (model or "").lower() else 1536
    embeddings: list[list[float]] = []
    for text in texts:
        seed = int(hashlib.sha256((model + "|" + text).encode("utf-8")).hexdigest()[:16], 16)
        rng = np.random.default_rng(seed)
        vec = rng.standard_normal(dim, dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        embeddings.append(vec.tolist())
    return embeddings


def _http_exception_to_embedding_domain_error(
    exc: HTTPException,
    provider: str,
    model: str,
) -> EmbeddingDomainError:
    detail = getattr(exc, "detail", None)
    message = str(detail if not isinstance(detail, dict) else detail.get("message") or detail)
    if (
        exc.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
        and isinstance(detail, dict)
        and detail.get("error_code") == "missing_provider_credentials"
    ):
        return EmbeddingProviderError(
            "missing_provider_credentials",
            str(detail.get("message") or f"Embeddings provider '{provider}' requires an API key."),
            provider=provider,
            model=model,
        )
    if exc.status_code == status.HTTP_429_TOO_MANY_REQUESTS:
        retry_after = None
        try:
            retry_after = int((getattr(exc, "headers", None) or {}).get("Retry-After") or 0) or None
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            retry_after = None
        return EmbeddingRateLimitError(
            "provider_rate_limited",
            message,
            retryable=True,
            provider=provider,
            model=model,
            retry_after=retry_after,
        )
    if exc.status_code == status.HTTP_502_BAD_GATEWAY:
        return EmbeddingProviderError(
            "provider_malformed_response",
            message,
            provider=provider,
            model=model,
        )
    if exc.status_code == status.HTTP_503_SERVICE_UNAVAILABLE:
        return EmbeddingProviderError(
            "provider_unavailable",
            message,
            retryable=True,
            provider=provider,
            model=model,
        )
    if exc.status_code == status.HTTP_400_BAD_REQUEST:
        return EmbeddingInputError(
            "invalid_input_type",
            message,
            provider=provider,
            model=model,
        )
    return EmbeddingExecutionError(
        "internal_execution_failure",
        message,
        retryable=True,
        provider=provider,
        model=model,
    )


def _is_nonretryable_provider_http_error(exc: HTTPException) -> bool:
    try:
        code = int(getattr(exc, "status_code", 0) or 0)
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        return False
    return 400 <= code < 500 and code != status.HTTP_429_TOO_MANY_REQUESTS


def _record_orchestrator_dimension_adjustment(provider: str, model: str, method: str) -> None:
    _policy.embedding_dimension_adjustments_total.labels(
        provider=provider,
        model=model,
        method=method,
    ).inc()


def _record_orchestrator_cache_hits(outcome: EmbeddingExecutionOutcome) -> None:
    """Record cache hits from the orchestrator path on the legacy metric."""
    try:
        cache_hits = int(outcome.cache_hits or 0)
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        cache_hits = 0
    if cache_hits <= 0:
        return
    try:
        _runtime.embedding_cache_hits.labels(
            provider=outcome.provider,
            model=outcome.model,
        ).inc(cache_hits)
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        pass


def _build_embedding_request_orchestrator(
    *,
    request: Request,
    current_user: User,
    user_metadata: dict[str, Any] | None,
    context: EmbeddingRequestContext,
    executor: _EndpointEmbeddingExecutor | None = None,
    record_fallback: RecordFallback | None = None,
    record_provider_failure: RecordProviderFailure | None = None,
) -> EmbeddingRequestOrchestrator:
    try:
        settings_config = _config.settings.get("EMBEDDING_CONFIG", {}) or {}
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        settings_config = {}
    settings_config = settings_config if isinstance(settings_config, dict) else {}

    max_tokens = 8192
    try:
        intent = resolve_provider_model(
            context.model_field,
            context.provider_header,
            settings_config=settings_config,
            require_model=True,
            guess_provider=_policy.guess_provider_for_model,
        )
        max_tokens = _policy._get_model_max_tokens(intent.provider, intent.model)
    except EmbeddingPolicyError:
        pass

    endpoint_executor = executor or _EndpointEmbeddingExecutor(
        request=request,
        current_user=current_user,
        user_metadata=user_metadata,
    )

    return EmbeddingRequestOrchestrator(
        count_tokens=_policy.count_tokens,
        tokens_to_texts=_policy.tokens_to_texts,
        cache_key_fn=_runtime.get_cache_key,
        cache=_EndpointEmbeddingCache(endpoint_executor.has_cache_sensitive_credentials),
        executor=endpoint_executor,
        settings_config=settings_config,
        max_tokens=max_tokens,
        implemented_providers=_policy.IMPLEMENTED_PROVIDERS,
        allowed_providers=_policy._get_allowed_providers(),
        allowed_models=_policy._get_allowed_models(),
        enforce_policy=_policy._should_enforce_policy_for_request(request, current_user),
        allow_fallback_with_header=_policy._allow_fallback_with_header(),
        settings_fallback_chain=_policy._embedding_policy_setting("EMBEDDINGS_FALLBACK_CHAIN", {}) or {},
        settings_fallback_model_map=_policy._embedding_policy_setting("EMBEDDINGS_FALLBACK_MODEL_MAP", None),
        dimension_policy=_policy._dimension_policy(),
        guess_provider=_policy.guess_provider_for_model,
        backend_identity_resolver=endpoint_executor.backend_identity,
        record_dimension_adjustment=(
            None
            if context.encoding_format == "base64"
            else _record_orchestrator_dimension_adjustment
        ),
        provider_preflight=endpoint_executor.preflight_provider,
        record_fallback=record_fallback,
        record_provider_failure=record_provider_failure,
    )


def _build_embedding_inline_workflow_runner(
    orchestrator: EmbeddingRequestOrchestrator,
    *,
    pre_execute: PreExecuteHook | None = None,
) -> EmbeddingInlineWorkflowRunner:
    """Build the inline workflow runner for the feature-flagged embeddings path."""
    return _workflow_runner.EmbeddingInlineWorkflowRunner(
        orchestrator.preparation_pipeline,
        orchestrator.execution_coordinator,
        pre_execute=pre_execute,
    )


def _orchestrator_backend_identity(
    provider: str,
    model: str,
    credentials: ResolvedByokCredentials | None = None,
) -> str | None:
    try:
        provider_enum = EmbeddingProvider(provider)
        config = _runtime.build_provider_config(
            provider_enum,
            model,
            getattr(credentials, "api_key", None),
            _resolve_credentials_api_url(provider, credentials),
            None,
        )
        return _runtime._normalize_cache_backend_identity(config, provider)
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        return None


async def _create_owned_batches_with_oauth_retry(
    texts: list[str],
    *,
    provider: str,
    model: str,
    dimensions: int | None,
    credentials: ResolvedByokCredentials,
    metadata: dict[str, Any] | None,
    current_user: User,
    request: Request | None,
) -> list[list[float]]:
    """Create owned batches; on an OpenAI OAuth 401 refresh the credentials once and retry once."""
    active_credentials = credentials
    try:
        embeddings = await _create_owned_provider_batches(
            texts,
            provider=provider,
            model=model,
            dimensions=dimensions,
            credentials=active_credentials,
            metadata=metadata,
        )
    except HTTPException as auth_exc:
        if not (
            provider == "openai"
            and getattr(active_credentials, "auth_source", None) == "oauth"
            and _is_http_401_error(auth_exc)
        ):
            provider_auth_status = _runtime._provider_auth_status_code(auth_exc)
            if provider_auth_status is not None:
                _runtime._raise_provider_auth_http_exception(provider_auth_status)
            raise
        try:
            active_credentials = await _resolve_embeddings_byok(
                provider,
                current_user,
                request,
                model=model,
                force_oauth_refresh=True,
                rejected_credentials=active_credentials,
            )
        except HTTPException:
            _record_oauth_401_retry(provider, "refresh_failed")
            raise
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            _record_oauth_401_retry(provider, "refresh_failed")
            _runtime._raise_provider_auth_http_exception(
                _runtime._provider_auth_status_code(auth_exc)
            )
        if not active_credentials.api_key:
            _record_oauth_401_retry(provider, "refresh_missing_api_key")
            _runtime._raise_provider_auth_http_exception(
                _runtime._provider_auth_status_code(auth_exc)
            )
        try:
            embeddings = await _create_owned_provider_batches(
                texts,
                provider=provider,
                model=model,
                dimensions=dimensions,
                credentials=active_credentials,
                metadata=metadata,
            )
        except HTTPException as retry_exc:
            retry_auth_status = _runtime._provider_auth_status_code(retry_exc)
            if retry_auth_status is not None:
                if retry_auth_status == status.HTTP_401_UNAUTHORIZED:
                    _record_oauth_401_retry(provider, "retry_auth_failed")
                else:
                    _record_oauth_401_retry(provider, "retry_failed")
                _runtime._raise_provider_auth_http_exception(retry_auth_status)
            _record_oauth_401_retry(provider, "retry_failed")
            raise
        _record_oauth_401_retry(provider, "success")
    return embeddings
