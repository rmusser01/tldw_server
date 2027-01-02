"""Run one embeddings request for one provider: cache, batches, circuit breaker and adapter dispatch (TASK-13950.28)."""

from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import functools
import hashlib
import os
import threading
import time
import weakref
from asyncio import Lock
from contextlib import suppress
from dataclasses import dataclass, field
from enum import Enum
from fnmatch import fnmatch
from functools import lru_cache
from typing import Any, NoReturn, TypeGuard
from urllib.parse import parse_qs, urlencode, urlsplit, urlunsplit

from fastapi import HTTPException, status
from loguru import logger
from prometheus_client import REGISTRY, Counter, Gauge, Histogram

import tldw_Server_API.app.core.AuthNZ.crypto_utils as _crypto_utils
import tldw_Server_API.app.core.config as _config
import tldw_Server_API.app.core.Embeddings.engine_execution as _engine_execution
import tldw_Server_API.app.core.LLM_Calls.embeddings_adapter_registry as _embeddings_adapter_registry
import tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides as _overrides
import tldw_Server_API.app.core.testing as _testing
from tldw_Server_API.app.core.Chat.bounded_daemon import DaemonCapacityError
from tldw_Server_API.app.core.Embeddings import embedding_policy as embedding_policy_core
from tldw_Server_API.app.core.Embeddings import sync_loop_thread as _sync_bridge
from tldw_Server_API.app.core.Embeddings.async_embeddings import EmbeddingProviderError as RuntimeEmbeddingProviderError
from tldw_Server_API.app.core.Embeddings.provider_resolution import (
    _embedding_model_spec_from_config,
    configured_local_embedding_scope,
    embedding_call_target,
    split_provider_model,
)
from tldw_Server_API.app.core.Embeddings.request_batching import EmbeddingsRateLimitError
from tldw_Server_API.app.core.Embeddings.request_types import EmbeddingPolicyError
from tldw_Server_API.app.core.Embeddings.vector_validation import (
    validated_embedding_vectors,
    validated_indexed_embedding_data,
)
from tldw_Server_API.app.core.exceptions import (
    ChatAPIError,
    ChatAuthenticationError,
    ChatBadRequestError,
    ChatConfigurationError,
    ChatProviderError,
    ChatRateLimitError,
    NetworkError,
    RetryExhaustedError,
    raise_detached_error,
)
from tldw_Server_API.app.core.http_client import create_async_client as _create_async_client
from tldw_Server_API.app.core.Infrastructure.circuit_breaker import (
    CircuitBreaker,
)
from tldw_Server_API.app.core.Infrastructure.circuit_breaker import (
    CircuitBreakerOpenError as CircuitBreakerError,
)
from tldw_Server_API.app.core.Infrastructure.circuit_breaker import (
    registry as circuit_breaker_registry,
)
from tldw_Server_API.app.core.LLM_Calls.openai_credentials import provider_credential_base_url
from tldw_Server_API.app.core.LLM_Calls.provider_results import ADMIN_POLICY_CODES
from tldw_Server_API.app.core.LLM_Calls.providers.base import EmbeddingsUpstreamError
from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import ByokResolutionError
from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
    PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY,
    ProviderCallCredentials,
    is_runtime_issued_provider_call_credentials,
)
from tldw_Server_API.app.core.testing import env_flag_enabled, is_truthy
from tldw_Server_API.app.core.Usage.llm_call_context import USER_KEY_SOURCE

# One tuple for every embeddings module; engine_execution holds it because it imports none of them.
_EMBEDDINGS_NONCRITICAL_EXCEPTIONS = _engine_execution._EMBEDDINGS_NONCRITICAL_EXCEPTIONS


# Safely get or create metrics
def get_or_create_counter(name, description, labelnames):
    """Get existing counter or create new one"""
    try:
        # Check if metric already exists
        if name in REGISTRY._names_to_collectors:
            collector = REGISTRY._names_to_collectors[name]
            # Verify it's a Counter with matching labels
            if hasattr(collector, '_labelnames') and set(collector._labelnames) == set(labelnames):
                return collector
            # If labels don't match, unregister the old one
            REGISTRY.unregister(collector)
        return Counter(name, description, labelnames)
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        # Try to create new counter, handling any registration issues
        try:
            return Counter(name, description, labelnames)
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            # Return existing if we can't create new
            if name in REGISTRY._names_to_collectors:
                return REGISTRY._names_to_collectors[name]
            raise


def get_or_create_histogram(name, description, labelnames):
    """Get existing histogram or create new one"""
    try:
        if name in REGISTRY._names_to_collectors:
            collector = REGISTRY._names_to_collectors[name]
            # Verify it's a Histogram with matching labels
            if hasattr(collector, '_labelnames') and set(collector._labelnames) == set(labelnames):
                return collector
            # If labels don't match, unregister the old one
            REGISTRY.unregister(collector)
        return Histogram(name, description, labelnames)
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        # Try to create new, or return existing
        try:
            return Histogram(name, description, labelnames)
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            if name in REGISTRY._names_to_collectors:
                return REGISTRY._names_to_collectors[name]
            raise


def get_or_create_gauge(name, description, labelnames=None):
    """Get existing gauge or create new one"""
    try:
        if name in REGISTRY._names_to_collectors:
            collector = REGISTRY._names_to_collectors[name]
            expected_labels = set(labelnames) if labelnames else set()
            existing_labels = set(collector._labelnames) if hasattr(collector, '_labelnames') else set()
            if expected_labels == existing_labels:
                return collector
            # If labels don't match, unregister the old one
            REGISTRY.unregister(collector)
        if labelnames:
            return Gauge(name, description, labelnames)
        return Gauge(name, description)
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        # Try to create new, or return existing
        try:
            if labelnames:
                return Gauge(name, description, labelnames)
            return Gauge(name, description)
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            if name in REGISTRY._names_to_collectors:
                return REGISTRY._names_to_collectors[name]
            raise


embedding_cache_hits = get_or_create_counter(
    'embedding_cache_hits_total',
    'Number of cache hits',
    ['provider', 'model']
)


embedding_cache_size = get_or_create_gauge(
    'embedding_cache_size',
    'Current size of embedding cache'
)


class EmbeddingProvider(str, Enum):
    OPENAI = "openai"
    HUGGINGFACE = "huggingface"
    ONNX = "onnx"
    LOCAL_API = "local_api"
    COHERE = "cohere"
    VOYAGE = "voyage"
    GOOGLE = "google"
    MISTRAL = "mistral"
    MLX = "mlx"


# Production configuration
DEFAULT_MAX_BATCH_SIZE = 100


DEFAULT_MAX_CACHE_SIZE = 5000
DEFAULT_CACHE_TTL_SECONDS = 3600
DEFAULT_CACHE_CLEANUP_INTERVAL = 300
DEFAULT_REQUEST_TIMEOUT = 30
EMBEDDING_SERVICE_FAILED_DETAIL = "Embedding service error"


# Allow overriding via settings/env
def _cfg_int(name: str, default_val: int) -> int:
    try:
        from tldw_Server_API.app.core.config import settings as _settings
        val = _settings.get(name, None)
        if isinstance(val, (int, float)):
            return int(val)
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        pass
    try:
        env = os.getenv(name)
        if env is not None and str(env).strip() != "":
            return int(env)
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        pass
    return default_val


MAX_BATCH_SIZE = _cfg_int("EMBEDDINGS_MAX_BATCH_SIZE", DEFAULT_MAX_BATCH_SIZE)
MAX_CACHE_SIZE = _cfg_int("EMBEDDINGS_CACHE_MAX_SIZE", DEFAULT_MAX_CACHE_SIZE)
CACHE_TTL_SECONDS = _cfg_int("EMBEDDINGS_CACHE_TTL_SECONDS", DEFAULT_CACHE_TTL_SECONDS)
CACHE_CLEANUP_INTERVAL = _cfg_int("EMBEDDINGS_CACHE_CLEANUP_INTERVAL", DEFAULT_CACHE_CLEANUP_INTERVAL)
REQUEST_TIMEOUT = _cfg_int("EMBEDDINGS_REQUEST_TIMEOUT", DEFAULT_REQUEST_TIMEOUT)


class _EmbeddingProviderAuthenticationHTTPException(HTTPException):
    """Bounded upstream-auth marker that preserves retry semantics internally."""

    def __init__(self, upstream_status_code: int | None) -> None:
        self.upstream_status_code = (
            status.HTTP_403_FORBIDDEN
            if upstream_status_code == status.HTTP_403_FORBIDDEN
            else status.HTTP_401_UNAUTHORIZED
        )
        super().__init__(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Embedding provider authentication failed",
        )


class _EmbeddingsRequestRefused(HTTPException):
    """A 400 raised before any provider call: the request is refused, not failed upstream."""

    def __init__(self, detail: str) -> None:
        super().__init__(status_code=status.HTTP_400_BAD_REQUEST, detail=detail)


def _provider_auth_status_code(exc: BaseException) -> int | None:
    """Return a downstream provider auth status without inspecting its message."""
    if isinstance(exc, _EmbeddingProviderAuthenticationHTTPException):
        return exc.upstream_status_code
    try:
        status_code = int(getattr(exc, "status_code", 0) or 0)
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        return None
    return status_code if status_code in {401, 403} else None


def _raise_provider_auth_http_exception(
    upstream_status_code: int | None,
) -> NoReturn:
    """Raise a detached 502 while retaining only the status needed for OAuth retry."""
    raise_detached_error(
        _EmbeddingProviderAuthenticationHTTPException(upstream_status_code)
    )


# Circuit breaker configuration
CIRCUIT_BREAKER_FAILURE_THRESHOLD = 5


CIRCUIT_BREAKER_RECOVERY_TIMEOUT = 60
CIRCUIT_BREAKER_SUCCESS_THRESHOLD = 2


def _split_provider_model(model: str) -> tuple[str | None, str]:
    """Split provider/model while preserving the legacy helper API."""
    # Compatibility shim: provider_resolution owns parsing once endpoint callers migrate.
    return split_provider_model(model)


class TTLCache:
    """Thread-safe cache with TTL support and automatic cleanup"""

    def __init__(self, max_size: int = MAX_CACHE_SIZE, ttl_seconds: int = CACHE_TTL_SECONDS):
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self.cache: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()
        self.cleanup_task: asyncio.Task[None] | None = None
        # Optional daemon-thread cleanup to decouple from app loop
        self._cleanup_thread: threading.Thread | None = None
        self._cleanup_stop: threading.Event | None = None
        try:
            self._use_thread = is_truthy(os.getenv("EMBEDDINGS_TTLCACHE_DAEMON", "true"))
        except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
            self._use_thread = True
        self._access_sequence = 0
        self.hits = 0
        self.misses = 0

    def _mark_access_locked(self, entry: dict[str, Any], current_time: float) -> None:
        """Record a deterministic recency order for LRU eviction."""
        self._access_sequence += 1
        entry['last_access'] = current_time
        entry['last_access_order'] = self._access_sequence

    async def start_cleanup_task(self):
        """Start background cleanup task"""
        if self._use_thread:
            # Start daemon thread once
            if self._cleanup_thread is None or not self._cleanup_thread.is_alive():
                self._cleanup_stop = threading.Event()

                def _runner():
                    try:
                        while self._cleanup_stop and not self._cleanup_stop.is_set():
                            with suppress(*_EMBEDDINGS_NONCRITICAL_EXCEPTIONS):
                                self._cleanup_expired_locked()
                            if self._cleanup_stop:
                                self._cleanup_stop.wait(CACHE_CLEANUP_INTERVAL)
                            else:
                                time.sleep(CACHE_CLEANUP_INTERVAL)
                    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
                        pass

                self._cleanup_thread = threading.Thread(
                    target=_runner,
                    name="embeddings-ttlcache",
                    daemon=True,
                )
                self._cleanup_thread.start()
        else:
            if self.cleanup_task is None:
                self.cleanup_task = asyncio.create_task(self._cleanup_loop())

    async def stop_cleanup_task(self):
        """Stop background cleanup task"""
        if self._use_thread:
            try:
                if self._cleanup_stop:
                    self._cleanup_stop.set()
                # No need to join daemon thread during interpreter teardown, but attempt a brief join
                if self._cleanup_thread and self._cleanup_thread.is_alive():
                    self._cleanup_thread.join(timeout=0.5)
            except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
                pass
            finally:
                self._cleanup_thread = None
                self._cleanup_stop = None
        else:
            if self.cleanup_task:
                self.cleanup_task.cancel()
                with suppress(asyncio.CancelledError):
                    await self.cleanup_task
                self.cleanup_task = None

    async def _cleanup_loop(self):
        """Background task to clean up expired entries"""
        while True:
            try:
                await asyncio.sleep(CACHE_CLEANUP_INTERVAL)
                self._cleanup_expired_locked()
            except asyncio.CancelledError:
                break
            except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as e:
                logger.error(f"Error in cache cleanup: {e}")

    def _cleanup_expired_locked(self):
        """Remove expired entries under the cache lock."""
        with self._lock:
            current_time = time.time()
            expired_keys = [
                key for key, value in self.cache.items()
                if current_time - value['timestamp'] > self.ttl_seconds
            ]

            for key in expired_keys:
                del self.cache[key]

            if expired_keys:
                logger.info(f"Cleaned up {len(expired_keys)} expired cache entries")
                embedding_cache_size.set(len(self.cache))

    async def cleanup_expired(self):
        """Async wrapper for cache cleanup."""
        self._cleanup_expired_locked()

    async def get(self, key: str) -> Any | None:
        """Get value from cache if not expired"""
        with self._lock:
            entry = self.cache.get(key)
            if entry is None:
                self.misses += 1
                return None

            current_time = time.time()
            if current_time - entry['timestamp'] <= self.ttl_seconds:
                self._mark_access_locked(entry, current_time)
                self.hits += 1
                return entry['value']

            # Entry expired; remove and count as miss
            del self.cache[key]
            embedding_cache_size.set(len(self.cache))
            self.misses += 1
            return None

    async def set(self, key: str, value: Any):
        """Set value in cache with TTL"""
        with self._lock:
            if key not in self.cache and len(self.cache) >= self.max_size:
                lru_key = min(
                    self.cache.keys(),
                    key=lambda k: self.cache[k].get('last_access_order', 0)
                )
                with suppress(*_EMBEDDINGS_NONCRITICAL_EXCEPTIONS):
                    logger.debug(f"Embeddings TTLCache evict LRU key={lru_key[:8]}..., size={len(self.cache)}")
                del self.cache[lru_key]

            current_time = time.time()
            self.cache[key] = {
                'value': value,
                'timestamp': current_time,
            }
            self._mark_access_locked(self.cache[key], current_time)
            embedding_cache_size.set(len(self.cache))

    async def clear(self):
        """Clear all cache entries"""
        with self._lock:
            self.cache.clear()
            embedding_cache_size.set(0)
            self.hits = 0
            self.misses = 0

    def stats(self) -> dict[str, Any]:
        """Get cache statistics"""
        with self._lock:
            total_requests = self.hits + self.misses
            return {
                'size': len(self.cache),
                'max_size': self.max_size,
                'ttl_seconds': self.ttl_seconds,
                'hits': self.hits,
                'misses': self.misses,
                'hit_rate': (self.hits / total_requests) if total_requests else 0.0
            }


@dataclass
class _LoopPools:
    """One event loop's clients: an httpx client belongs to the loop it was made on (TASK-13950.222)."""

    pools: dict[str, Any] = field(default_factory=dict)
    lock: Lock = field(default_factory=Lock)
    closed: bool = False


async def _close_client(session: Any) -> None:
    try:
        close = getattr(session, "aclose", None)
        if callable(close):
            await close()
        else:
            close = getattr(session, "close", None)
            if callable(close):
                close()
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        pass


class ConnectionPoolManager:
    """Pooled provider clients, kept per event loop so no client is ever used on, or closed from, another loop."""

    def __init__(self):
        self._loops: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, _LoopPools] = weakref.WeakKeyDictionary()
        self._loops_lock = threading.Lock()

    def _for_running_loop(self) -> _LoopPools:
        loop = asyncio.get_running_loop()
        with self._loops_lock:
            # A closed loop's clients cannot be closed from here, and they pin it (a keep-alive transport holds its
            # loop), so the weak key would never go: drop them unclosed, as close_loop_pools_threadsafe does.
            for closed in [known for known in self._loops if known.is_closed()]:
                del self._loops[closed]
            entry = self._loops.get(loop)
            if entry is None:
                entry = self._loops[loop] = _LoopPools()
            return entry

    @property
    def pools(self) -> dict[str, Any]:
        """The running loop's clients."""
        return self._for_running_loop().pools

    @property
    def lock(self) -> Lock:
        """The running loop's lock."""
        return self._for_running_loop().lock

    async def get_session(self, provider: str) -> Any:
        """Get or create the running loop's session for provider"""
        entry = self._for_running_loop()
        async with entry.lock:
            if entry.closed:
                # Service is spinning back up; allow sessions to be recreated.
                entry.closed = False

            existing = entry.pools.get(provider)
            if existing is not None and getattr(existing, "is_closed", False):
                # Drop stale client so a fresh one can be created.
                await _close_client(existing)
                entry.pools.pop(provider, None)

            if provider not in entry.pools:
                entry.pools[provider] = _create_async_client(timeout=REQUEST_TIMEOUT)
            return entry.pools[provider]

    @staticmethod
    async def _close_entry(entry: _LoopPools) -> None:
        async with entry.lock:
            entry.closed = True
            for session in entry.pools.values():
                await _close_client(session)
            entry.pools.clear()

    async def close_all(self):
        """Close the running loop's connection pools"""
        await self._close_entry(self._for_running_loop())

    async def remove_provider(self, provider: str):
        """Remove and close the running loop's session for provider"""
        entry = self._for_running_loop()
        async with entry.lock:
            if provider in entry.pools:
                await _close_client(entry.pools.pop(provider))

    def close_loop_pools_threadsafe(self, loop: asyncio.AbstractEventLoop, timeout: float) -> None:
        """Close ``loop``'s clients on ``loop`` if it is still running; any other loop's are dropped unclosed."""
        with self._loops_lock:
            entry = self._loops.pop(loop, None)
        if entry is not None and loop.is_running():
            asyncio.run_coroutine_threadsafe(self._close_entry(entry), loop).result(timeout=timeout)

    def registered_loops(self) -> list[asyncio.AbstractEventLoop]:
        with self._loops_lock:
            return list(self._loops)

    def reset_after_fork(self) -> None:
        """A forked child has none of the parent's loop threads: forget their clients and take a fresh lock."""
        self._loops_lock = threading.Lock()
        self._loops = weakref.WeakKeyDictionary()


def get_or_create_circuit_breaker(provider: str) -> CircuitBreaker:
    """Get or create circuit breaker for provider"""
    breaker_name = f"embeddings_{provider}"
    breaker = circuit_breaker_registry.get(breaker_name)

    if not breaker:
        breaker = CircuitBreaker(
            name=breaker_name,
            failure_threshold=CIRCUIT_BREAKER_FAILURE_THRESHOLD,
            recovery_timeout=CIRCUIT_BREAKER_RECOVERY_TIMEOUT,
            expected_exception=(ConnectionError, TimeoutError, NetworkError, RetryExhaustedError),
            success_threshold=CIRCUIT_BREAKER_SUCCESS_THRESHOLD
        )
        circuit_breaker_registry.register(breaker)

    return breaker


embedding_cache = TTLCache()
connection_manager = ConnectionPoolManager()


# Register cleanup on process exit
def cleanup_on_exit():
    """Synchronous cleanup for process exit"""
    # Avoid logging in atexit, as sinks may already be closed.
    # Prefer asyncio.run to avoid relying on a possibly-missing current loop in 3.11+.
    try:
        try:
            asyncio.run(embedding_cache.stop_cleanup_task())
        except RuntimeError:
            # If a running loop prevents asyncio.run, fall back to best-effort
            pass
        # A client is closed only on its own, still-running loop; a stopped loop's clients are dropped.
        for loop in connection_manager.registered_loops():
            with suppress(*_EMBEDDINGS_NONCRITICAL_EXCEPTIONS, concurrent.futures.CancelledError):
                connection_manager.close_loop_pools_threadsafe(loop, timeout=5)
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        # Swallow any errors during interpreter teardown
        pass

atexit.register(cleanup_on_exit)
# Registered after cleanup_on_exit, so it runs first (atexit is last-in, first-out): the bridge latches and stops before
# the cleanup closes the bridge loop's clients, so a late caller gets the retryable "shutdown".
atexit.register(_sync_bridge.shutdown)

_EMBEDDING_CACHE_KEY_PBKDF2_ITERATIONS = 10_000


def get_cache_key(
    text: str,
    provider: str,
    model: str,
    dimensions: int | None = None,
    backend_identity: str | None = None,
) -> str:
    """Generate cache key for embedding"""
    key_parts = [text, provider, model]
    if dimensions:
        key_parts.append(str(dimensions))
    if backend_identity:
        key_parts.append(backend_identity)
    key_string = "|".join(key_parts)
    # Cache inputs may contain low-entropy secrets (for example pasted passwords), so
    # derive the deterministic cache key with a password-safe KDF rather than a direct digest.
    return hashlib.pbkdf2_hmac(
        "sha256",
        key_string.encode("utf-8"),
        _embedding_cache_key_secret(),
        _EMBEDDING_CACHE_KEY_PBKDF2_ITERATIONS,
        dklen=32,
    ).hex()


@lru_cache(maxsize=1)
def _embedding_cache_key_secret() -> bytes:
    """Return a stable keyed-hash secret for embedding cache partitioning."""
    try:
        return _crypto_utils.derive_hmac_key()
    except ValueError:
        if _testing.is_test_context():
            # Keep cache keys deterministic in test contexts when AuthNZ secrets are absent.
            return b"tldw_embeddings_cache_hmac_fallback"
        raise


_SENSITIVE_QUERY_KEYS = frozenset({
    "access_token", "api_key", "apikey", "auth", "bearer",
    "credential", "key", "passwd", "password", "secret", "token",
})


def _sanitize_query(query: str) -> str:
    """Remove known sensitive query params, keep the rest sorted for determinism."""
    params = parse_qs(query, keep_blank_values=True)
    filtered = {
        k: v for k, v in params.items()
        if k.lower() not in _SENSITIVE_QUERY_KEYS
    }
    if not filtered:
        return ""
    return urlencode(sorted(filtered.items()), doseq=True)


def _normalize_cache_backend_identity(config: dict[str, Any], provider: str) -> str | None:
    """Derive stable backend identity for cache partitioning."""
    _ = provider
    api_url = str(config.get("api_url") or "").strip()
    if not api_url:
        return None

    parsed = urlsplit(api_url)
    if parsed.scheme and parsed.hostname:
        host = parsed.hostname
        if parsed.port is not None:
            host = f"{host}:{parsed.port}"
        sanitized_query = _sanitize_query(parsed.query)
        return urlunsplit((parsed.scheme, host, parsed.path.rstrip("/"), sanitized_query, ""))
    return api_url.rstrip("/")


_EMBEDDINGS_ADAPTER_DEFAULT_ENDPOINTS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "google": "https://generativelanguage.googleapis.com/v1",
    "huggingface": "https://api-inference.huggingface.co/models",
}


def _validate_dimensions_request(provider: str, model: str, dimensions: int | None) -> int | None:
    """Validate requested dimensions for the provider/model pair."""
    # Compatibility shim: embedding_policy owns this after endpoint helper migration.
    try:
        return embedding_policy_core.validate_dimensions_request(provider, model, dimensions)
    except EmbeddingPolicyError as exc:
        raise _EmbeddingsRequestRefused(exc.message) from exc


# Models that require trust_remote_code=True for HuggingFace loading
def _hf_trusts_remote_code(model_name: str) -> bool:
    try:
        patterns = _config.settings.get("TRUSTED_HF_REMOTE_CODE_MODELS", []) or []
        for pat in patterns:
            if fnmatch(model_name, pat) or fnmatch(model_name.lower(), pat.lower()):
                logger.info(f"HF trust_remote_code enabled for model '{model_name}' (matched '{pat}')")
                return True
        return False
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as e:
        logger.warning(f"Failed to evaluate TRUSTED_HF_REMOTE_CODE_MODELS for '{model_name}': {e}")
        return False


def build_provider_config(
    provider: EmbeddingProvider,
    model: str | None,
    api_key: str | None = None,
    api_url: str | None = None,
    dimensions: int | None = None
) -> dict[str, Any]:
    """Build provider-specific configuration"""
    if not model:
        raise ValueError(f"model is required for provider {provider.value}")

    # The configured provider keeps its [Embeddings] endpoint and key (the engine's default-model spec read them).
    emb = _config.settings.get("EMBEDDING_CONFIG") or {}
    configured = str(emb.get("embedding_provider") or "").strip().lower()
    caller_supplied_endpoint = bool(api_key or api_url)

    if provider == EmbeddingProvider.OPENAI:
        if dimensions is not None:
            if dimensions <= 0:
                raise ValueError(f"dimensions must be positive, got {dimensions}")
            max_dims = {"text-embedding-3-small": 1536, "text-embedding-3-large": 3072}
            model_key = (model or "").split(":", 1)[-1]
            max_dim = max_dims.get(model_key)
            if max_dim is not None and dimensions > max_dim:
                raise ValueError(f"dimensions {dimensions} exceeds maximum {max_dim} for model {model_key}")
        config = {
            "provider": "openai",
            "model_name_or_path": model,
            "api_key": api_key or _config.settings.get("OPENAI_API_KEY"),
        }
        if not caller_supplied_endpoint and configured == "openai" and emb.get("embedding_api_key"):
            config["api_key"] = emb["embedding_api_key"]
        if api_url:
            config["api_url"] = api_url
            config["api_base_url"] = api_url
        if dimensions is not None:
            config["dimensions"] = dimensions
        return config
    elif provider == EmbeddingProvider.HUGGINGFACE:
        config = {
            "provider": "huggingface",
            "model_name_or_path": model,
            "trust_remote_code": _hf_trusts_remote_code(model),
            "hf_cache_dir_subpath": "huggingface_cache",
        }
        if api_key:
            config["api_key"] = api_key
        resolved_api_url = api_url or (
            _EMBEDDINGS_ADAPTER_DEFAULT_ENDPOINTS["huggingface"] if api_key else None
        )
        if resolved_api_url:
            config["api_url"] = resolved_api_url
        return config
    elif provider == EmbeddingProvider.COHERE:
        config = {
            "provider": "cohere",
            "model_name_or_path": model,
            "api_key": api_key or _config.settings.get("COHERE_API_KEY"),
        }
        if api_url:
            config["api_url"] = api_url
        return config
    elif provider == EmbeddingProvider.GOOGLE:
        configured_key = api_key or _config.settings.get("GOOGLE_API_KEY")
        config = {
            "provider": "google",
            "model_name_or_path": model,
            "api_key": configured_key,
        }
        resolved_api_url = api_url or (
            _EMBEDDINGS_ADAPTER_DEFAULT_ENDPOINTS["google"] if configured_key else None
        )
        if resolved_api_url:
            config["api_url"] = resolved_api_url
        return config
    elif provider == EmbeddingProvider.ONNX:
        return {
            "provider": "onnx",
            "model_name_or_path": model,
        }
    elif provider == EmbeddingProvider.LOCAL_API:
        config = {
            "provider": "local_api",
            "model_name_or_path": model,
            "api_url": api_url or _config.settings.get("LOCAL_API_URL"),
        }
        if not api_url and not config["api_url"] and configured == "local_api":
            config["api_url"] = emb.get("embedding_api_url")
        if api_key:
            config["api_key"] = api_key
        elif not caller_supplied_endpoint and configured == "local_api" and emb.get("embedding_api_key"):
            config["api_key"] = emb["embedding_api_key"]
        return config
    elif provider == EmbeddingProvider.MLX:
        return {
            "provider": "mlx",
            "model_name_or_path": model,
        }
    else:
        raise ValueError(f"Unknown provider: {provider}")


def _adapter_execution_request(
    texts: list[str],
    *,
    provider: str,
    model_id: str | None,
    config: dict[str, Any],
    metadata: dict[str, Any] | None,
    dimensions: int | None,
) -> dict[str, Any]:
    """Build the request an adapter's ``aembed`` runs: wire fields, session factory, engine runner."""
    return {
        "input": texts,
        "model": config.get("model_name_or_path", model_id),
        "api_key": config.get("api_key"),
        "base_url": config.get("api_url"),
        "timeout": REQUEST_TIMEOUT,
        "http_client": functools.partial(connection_manager.get_session, provider),
        "run_engine": functools.partial(_engine_execution.run_engine_embeddings, provider),
        "model_id": model_id,
        "dimensions": dimensions,
        "metadata": metadata,
        "provider_config": config,
    }


def _chat_api_error_to_http_failure(provider: str, exc: ChatAPIError) -> tuple[int, str]:
    """Map an adapter's ChatAPIError to a bounded HTTP status and static detail."""
    label = provider.upper()
    if isinstance(exc, ChatAuthenticationError):
        auth_status = (
            status.HTTP_403_FORBIDDEN
            if getattr(exc, "status_code", None) == status.HTTP_403_FORBIDDEN
            else status.HTTP_401_UNAUTHORIZED
        )
        return auth_status, "Embedding provider authentication failed"
    if isinstance(exc, ChatBadRequestError):
        return status.HTTP_400_BAD_REQUEST, f"{label} embeddings request rejected"
    if isinstance(exc, ChatRateLimitError):
        return status.HTTP_429_TOO_MANY_REQUESTS, f"{label} embeddings rate limited"
    if isinstance(exc, ChatConfigurationError):
        return status.HTTP_503_SERVICE_UNAVAILABLE, f"{label} embeddings provider misconfigured"
    if isinstance(exc, ChatProviderError):
        if getattr(exc, "status_code", None) == status.HTTP_503_SERVICE_UNAVAILABLE:
            return status.HTTP_503_SERVICE_UNAVAILABLE, f"{label} embeddings provider unavailable"
        return status.HTTP_502_BAD_GATEWAY, f"{label} embeddings provider error"
    return status.HTTP_502_BAD_GATEWAY, f"{label} embeddings provider error"


async def _embed_with_adapter(provider: str, request: dict[str, Any]) -> Any:
    """Run one batch through the registered adapter and return its unvalidated rows."""
    adapter = _embeddings_adapter_registry.get_embeddings_registry().get_adapter(provider)
    if adapter is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"{provider.upper()} embeddings adapter unavailable",
        )
    failure: tuple[int, str] | None = None
    rows: Any = None
    try:
        rows = (await adapter.aembed(request)).get("data")
    except EmbeddingsUpstreamError as exc:
        failure = (exc.status_code, exc.message)
    except ChatAPIError as exc:
        logger.warning(
            "Embedding adapter raised ChatAPIError provider={} error_type={}",
            provider,
            type(exc).__name__,
        )
        failure = _chat_api_error_to_http_failure(provider, exc)
    if failure is not None:
        raise HTTPException(status_code=failure[0], detail=failure[1])
    return rows


async def embed_pinned_local_batch(
    texts: list[str],
    *,
    model: str,
    dimensions: int,
    endpoint: str,
    api_key: str | None,
    timeout: float,
) -> list[list[float]]:
    """One exact deployment request through the runtime adapter, without batching or memoization."""
    from tldw_Server_API.app.core import http_client
    from tldw_Server_API.app.core.LLM_Calls.providers.engine_embeddings_adapters import LocalAPIEmbeddingsAdapter

    provider = EmbeddingProvider.LOCAL_API.value
    if not endpoint or not model or not 1 <= len(texts) <= MAX_BATCH_SIZE:
        raise ValueError("Invalid embedding deployment")
    _validate_dimensions_request(provider, model, dimensions)
    _refuse_admin_denied_provider(provider, f"{provider}:{model}")
    adapter = _embeddings_adapter_registry.get_embeddings_registry().get_adapter(provider)
    if type(adapter) is not LocalAPIEmbeddingsAdapter:
        raise ValueError("Unsupported embedding deployment")

    async def run_pinned(request: dict[str, Any]) -> Any:
        # The regular explicit engine's fetch follows redirects. Preserve its
        # local_api wire contract but forbid another hop or transport retry.
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        response = await http_client.afetch(
            method="POST",
            url=endpoint,
            headers=headers,
            json={"texts": request["input"], "model": model},
            timeout=timeout,
            retry=http_client.RetryPolicy(attempts=1),
            allow_redirects=False,
            sensitive_observability=True,
            max_response_bytes=8 * 1024 * 1024,
            transport="httpx",
            configured_endpoint=configured_local_embedding_scope(endpoint),
        )
        try:
            if not 200 <= response.status_code < 300:
                raise ValueError(EMBEDDING_SERVICE_FAILED_DETAIL)
            payload = response.json()
            if payload.get("model", model) != model:
                raise ValueError(EMBEDDING_SERVICE_FAILED_DETAIL)
            return payload["embeddings"]
        finally:
            await response.aclose()

    request = _adapter_execution_request(
        texts,
        provider=provider,
        model_id=model,
        config=build_provider_config(EmbeddingProvider.LOCAL_API, model, api_key, endpoint),
        metadata=None,
        dimensions=dimensions,
    )
    request["run_engine"] = run_pinned
    rows = (await adapter.aembed(request)).get("data")
    vectors = validated_indexed_embedding_data(rows, expected=len(texts))
    if vectors is None or any(len(vector) != dimensions or not any(vector) for vector in vectors):
        raise ValueError(EMBEDDING_SERVICE_FAILED_DETAIL)
    return vectors


async def create_embeddings_with_circuit_breaker(
    texts: list[str],
    provider: str,
    model_id: str | None,
    config: dict[str, Any],
    metadata: dict[str, Any] | None = None,
    dimensions: int | None = None,
) -> list[list[float]]:
    """Create embeddings with circuit breaker protection"""
    private_runtime_credentials = config.get("_runtime_credentials_private") is True
    breaker = None if private_runtime_credentials else get_or_create_circuit_breaker(provider)

    try:
        # Use circuit breaker to protect the call
        async def _create():
            return await _embed_with_adapter(
                provider,
                _adapter_execution_request(
                    texts,
                    provider=provider,
                    model_id=model_id,
                    config=config,
                    metadata=metadata,
                    dimensions=dimensions,
                ),
            )

        rows = await _create() if breaker is None else await breaker.call_async(_create)
        # Validation stays outside the breaker: a malformed reply is a breaker success.
        validated = validated_indexed_embedding_data(rows, expected=len(texts))
        if validated is None:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Embedding provider returned invalid embedding vectors",
            )
        return validated

    except RuntimeEmbeddingProviderError as e:
        logger.warning(
            "Embedding runtime provider failure provider={} code={} error_type={}",
            provider,
            e.code,
            type(e).__name__,
        )
        if e.code == "malformed_response":
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Embedding provider returned invalid embedding vectors",
            ) from None
        if e.code == "authentication":
            _raise_provider_auth_http_exception(e.status_code)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=EMBEDDING_SERVICE_FAILED_DETAIL,
        ) from None
    except HTTPException as e:
        provider_auth_status = _provider_auth_status_code(e)
        if provider_auth_status is not None:
            _raise_provider_auth_http_exception(provider_auth_status)
        raise
    except CircuitBreakerError as e:
        logger.warning(
            "Embedding circuit breaker open provider={} error_type={}",
            provider,
            type(e).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Service temporarily unavailable for provider {provider}. Please try again later."
        ) from e
    except DaemonCapacityError:
        logger.warning("Embedding provider capacity exhausted provider={}", provider)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=EMBEDDING_SERVICE_FAILED_DETAIL,
        ) from None
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as e:
        logger.error(
            "Failed to create embeddings provider={} error_type={}",
            provider,
            type(e).__name__,
        )
        raise


def _refuse_unimplemented_provider(provider: str) -> None:
    message = embedding_policy_core.unimplemented_provider_message(provider)
    if message:
        raise _EmbeddingsRequestRefused(message)


_EMBEDDINGS_CREDENTIAL_ERROR_MESSAGES = {
    "invalid_provider_credentials": "The selected provider credentials are invalid.",
    "credential_store_unavailable": "Provider credential storage is temporarily unavailable.",
    "credential_scope_revoked": "The selected provider credential scope is no longer available.",
    "provider_disabled": "The selected provider is disabled by administrator policy.",
    "model_not_allowed": "The selected model is not allowed for this provider.",
    "model_denied": "The selected model is disabled by administrator policy.",
}


_EMBEDDINGS_CREDENTIAL_ERROR_CODES = frozenset(
    {"missing_provider_credentials", *_EMBEDDINGS_CREDENTIAL_ERROR_MESSAGES}
)


def _is_embeddings_credential_http_exception(exc: HTTPException) -> bool:
    """Return whether a bounded HTTP error represents credential or policy state."""
    try:
        detail = exc.detail
    except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS:
        return False
    return (
        isinstance(detail, dict)
        and detail.get("error_code") in _EMBEDDINGS_CREDENTIAL_ERROR_CODES
    )


def is_embeddings_refusal(exc: BaseException) -> TypeGuard[HTTPException]:
    """Return whether the runtime refused the request itself: a pre-call 400, or a credential or policy error.

    An upstream 400 (the adapter mapping a provider's rejection) is not a refusal.
    """
    return isinstance(exc, _EmbeddingsRequestRefused) or (
        isinstance(exc, HTTPException) and _is_embeddings_credential_http_exception(exc)
    )


def embeddings_refusal_code(exc: HTTPException) -> str:
    """The code a refusal carries: its ``error_code``, else ``provider_request_invalid`` (a pre-call 400)."""
    detail = exc.detail
    if isinstance(detail, dict) and detail.get("error_code"):
        return str(detail["error_code"])
    return "provider_request_invalid"


def _embeddings_credential_http_exception(exc: ByokResolutionError) -> HTTPException:
    """Map a typed credential-resolution failure to a bounded public response."""
    code = getattr(exc, "policy_code", exc.code)
    message = _EMBEDDINGS_CREDENTIAL_ERROR_MESSAGES.get(code)
    if message is None:
        code = "invalid_provider_credentials"
        message = _EMBEDDINGS_CREDENTIAL_ERROR_MESSAGES[code]
    return HTTPException(
        status_code=(
            status.HTTP_403_FORBIDDEN
            if code in ADMIN_POLICY_CODES
            else status.HTTP_503_SERVICE_UNAVAILABLE
        ),
        detail={"error_code": code, "message": message},
    )


def _embeddings_provider_name(provider: str) -> str:
    """The runtime's spelling of a provider: lower case, with ``local`` naming local_api (as the RAG helpers map it)."""
    name = (provider or "").strip().lower()
    return "local_api" if name == "local" else name


def _refuse_admin_denied_provider(provider: str, model: str | None, *, allowlist: bool = True) -> None:
    """Refuse a provider the admin disabled or a model the override denies, as POST /embeddings does (ADR-086).

    ``allowed_models`` applies unless ``allowlist`` is False, which only a call on the user's own key passes (the
    rule its credential was resolved under). An override store that cannot be read fails closed with 503
    ``credential_store_unavailable``.

    The policy is always ``provider``'s. A ``provider:`` prefix on ``model`` is dropped only when it names that same
    provider; any other colon is part of the model id (``nomic-embed-text:latest``), which is checked whole. A
    mismatched prefix cannot run another provider's model: the batch function refuses it with a 400 first.
    """
    if model:
        prefix_provider, stripped_model = _split_provider_model(model)
        if prefix_provider and _embeddings_provider_name(prefix_provider) == _embeddings_provider_name(provider):
            model = stripped_model
    try:
        _overrides.capture_provider_override_call_snapshot(provider).enforce(model, allowlist=allowlist)
    except ByokResolutionError as exc:
        raise _embeddings_credential_http_exception(exc) from None


def _refuse_invalid_credentials(credentials: object, provider: str) -> None:
    """Fail closed on a handle the credential runtime did not issue for this provider, or one with no key."""
    api_key = getattr(credentials, "api_key", None)
    if (
        not is_runtime_issued_provider_call_credentials(credentials, provider=provider)
        or not isinstance(api_key, str)
        or not api_key.strip()
    ):
        code = "invalid_provider_credentials"
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error_code": code, "message": _EMBEDDINGS_CREDENTIAL_ERROR_MESSAGES[code]},
        )


async def create_embeddings_batch_async(
    texts: list[str],
    provider: str,
    model_id: str | None = None,
    dimensions: int | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
    metadata: dict[str, Any] | None = None,
    cache_scope_sensitive: bool = False,
    *,
    credentials: ProviderCallCredentials | None = None,
) -> list[list[float]]:
    """Async wrapper for embeddings with caching and circuit breaker.

    ``credentials`` is a runtime-issued handle: its key and endpoint replace the caller's (which must then be None),
    and the call bypasses the shared cache and circuit breaker.
    """
    # Compatibility shim: orchestrator owns request execution after legacy path removal.
    provider = (provider or "").strip().lower()

    if model_id:
        prefix_provider, stripped_model = _split_provider_model(model_id)
        if prefix_provider:
            if provider and prefix_provider != provider.lower():
                raise _EmbeddingsRequestRefused(
                    f"Model provider prefix '{prefix_provider}' does not match provider '{provider}'"
                )
            provider = prefix_provider
            model_id = stripped_model

    embeddings: list[list[float] | None] = []
    uncached_texts = []
    uncached_indices = []

    try:
        provider_enum = EmbeddingProvider(provider)
    except ValueError:
        raise _EmbeddingsRequestRefused(f"Unknown provider: {provider}") from None
    _refuse_unimplemented_provider(provider)
    if credentials is not None:
        _refuse_invalid_credentials(credentials, provider)
        if api_key is not None or api_url is not None:
            # Key and endpoint both come from the handle, so a server key never meets a caller URL.
            raise _EmbeddingsRequestRefused("Invalid embedding provider configuration")
    _refuse_admin_denied_provider(
        provider,
        # Re-qualified: the prefix was stripped above, so the policy must not strip a second one from the name.
        f"{provider}:{model_id}" if model_id else model_id,
        allowlist=credentials is None or credentials.credential_source != USER_KEY_SOURCE,
    )
    if credentials is not None:
        api_key = credentials.api_key
        # The engine binds an OpenAI handle's endpoint itself; other providers take it here.
        api_url = None if provider == EmbeddingProvider.OPENAI.value else provider_credential_base_url(credentials)
        cache_scope_sensitive = True

    try:
        _validate_dimensions_request(provider, model_id or "", dimensions)
        config = build_provider_config(
            provider_enum,
            model_id,
            api_key,
            api_url,
            dimensions,
        )
        if cache_scope_sensitive:
            config["_runtime_credentials_resolved"] = True
            config["_runtime_credentials_private"] = True
        if credentials is not None and provider == EmbeddingProvider.OPENAI.value:
            config[PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY] = credentials
    except ValueError as exc:
        raise _EmbeddingsRequestRefused("Invalid embedding provider configuration") from exc

    cache_enabled = cache_scope_sensitive is not True
    backend_identity = _normalize_cache_backend_identity(config, provider)

    # Check cache
    for i, text in enumerate(texts):
        cache_key = get_cache_key(
            text,
            provider,
            model_id or "default",
            dimensions,
            backend_identity=backend_identity,
        )
        cached = await embedding_cache.get(cache_key) if cache_enabled else None
        validated_cached = (
            validated_embedding_vectors([cached], expected=1)
            if cached is not None
            else None
        )

        if validated_cached is not None:
            embeddings.append(validated_cached[0])
            # Ensure Prometheus labels are always strings
            embedding_cache_hits.labels(provider=provider, model=(model_id or "default")).inc()
        else:
            embeddings.append(None)
            uncached_texts.append(text)
            uncached_indices.append(i)

    # Process uncached texts
    if uncached_texts:
        # Process in batches with circuit breaker (or synthesize in test mode for OpenAI)
        all_new_embeddings = []
        if (
            provider == "openai"
            and env_flag_enabled("TESTING")
            and not env_flag_enabled("USE_REAL_OPENAI_IN_TESTS")
        ):
            import numpy as _np
            mdl = (model_id or "text-embedding-3-small").lower()
            dim = 1536
            if "3-large" in mdl:
                dim = 3072
            for t in uncached_texts:
                seed = int(hashlib.sha256(((model_id or "") + "|" + t).encode("utf-8")).hexdigest()[:16], 16)
                rng = _np.random.default_rng(seed)
                vec = rng.standard_normal(dim, dtype=_np.float32)
                nrm = _np.linalg.norm(vec)
                if nrm > 0:
                    vec = vec / nrm
                all_new_embeddings.append(vec.tolist())
        else:
            for batch_start in range(0, len(uncached_texts), MAX_BATCH_SIZE):
                batch_end = min(batch_start + MAX_BATCH_SIZE, len(uncached_texts))
                batch_texts = uncached_texts[batch_start:batch_end]

                try:
                    batch_embeddings = await create_embeddings_with_circuit_breaker(
                        batch_texts,
                        provider,
                        model_id,
                        config,
                        metadata=metadata,
                        dimensions=dimensions,
                    )
                    validated_batch = validated_embedding_vectors(
                        batch_embeddings,
                        expected=len(batch_texts),
                    )
                    if validated_batch is None:
                        batch_count = len(batch_embeddings) if isinstance(batch_embeddings, list) else "invalid"
                        raise HTTPException(
                            status_code=status.HTTP_502_BAD_GATEWAY,
                            detail=(
                                f"Embedding provider returned {batch_count} embeddings, "
                                f"expected {len(batch_texts)} for batch"
                            ),
                        )
                    all_new_embeddings.extend(validated_batch)
                except EmbeddingsRateLimitError as e:
                    headers = {"Retry-After": str(e.retry_after)} if e.retry_after else None
                    raise HTTPException(
                        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                        detail="Rate limit exceeded",
                        headers=headers,
                    ) from e
                except HTTPException:
                    raise
                except _EMBEDDINGS_NONCRITICAL_EXCEPTIONS as e:
                    logger.error(
                        "Failed to create embeddings batch provider={} error_type={}",
                        provider,
                        type(e).__name__,
                    )

                    # Try to close and recreate connection for this provider
                    await connection_manager.remove_provider(provider)

                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail=EMBEDDING_SERVICE_FAILED_DETAIL,
                    ) from e

        if len(all_new_embeddings) != len(uncached_texts):
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=(
                    f"Embedding provider returned {len(all_new_embeddings)} total embeddings, "
                    f"expected {len(uncached_texts)}"
                ),
            )

        # Update results and cache
        for i, (idx, text) in enumerate(zip(uncached_indices, uncached_texts)):
            embedding = all_new_embeddings[i]
            embeddings[idx] = embedding

            cache_key = get_cache_key(
                text,
                provider,
                model_id or "default",
                dimensions,
                backend_identity=backend_identity,
            )
            if cache_enabled:
                await embedding_cache.set(cache_key, embedding)

    validated = validated_embedding_vectors(embeddings, expected=len(texts))
    if validated is None:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Embedding provider returned invalid embedding vectors",
        )
    return validated


def create_embeddings_batch_blocking(
    texts: list[str],
    provider: str,
    model_id: str | None = None,
    dimensions: int | None = None,
    *,
    metadata: dict[str, Any] | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
    cache_scope_sensitive: bool = False,
    credentials: ProviderCallCredentials | None = None,
    timeout: float | None = None,
) -> list[list[float]]:
    """``create_embeddings_batch_async`` for synchronous code, run on the shared embeddings loop thread (TASK-13950.222).

    Raises ``EmbeddingsBridgeError("on_event_loop")`` on a thread with a running loop and ``("reentrant")`` on the
    bridge's own executor, both before anything is scheduled. A refusal (``is_embeddings_refusal``) is raised as the
    runtime raised it; any other runtime ``HTTPException`` becomes ``EmbeddingsBridgeError("upstream")``.
    ``metadata["user_id"]`` is dropped: per-user token budgets do not apply to synchronous callers.
    """
    _sync_bridge.refuse_if_on_event_loop()
    if api_url and not api_key:
        effective = (provider or "").strip() or (_split_provider_model(model_id or "")[0] or "")
        if _embeddings_provider_name(effective) != EmbeddingProvider.LOCAL_API.value:
            # build_provider_config would attach the server's key to the caller's URL.
            raise _EmbeddingsRequestRefused("Invalid embedding provider configuration")
    if metadata:
        metadata = {key: value for key, value in metadata.items() if key != "user_id"}
    try:
        vectors: list[list[float]] = _sync_bridge.run(
            (list(texts), provider, model_id, dimensions),
            {
                "api_key": api_key,
                "api_url": api_url,
                "metadata": metadata,
                "cache_scope_sensitive": cache_scope_sensitive,
                "credentials": credentials,
            },
            timeout,
        )
        return vectors
    except HTTPException as exc:
        if is_embeddings_refusal(exc):
            raise
        raise _sync_bridge.EmbeddingsBridgeError(
            "upstream",
            status_code=getattr(exc, "upstream_status_code", exc.status_code),
            detail=exc.detail,
        ) from None


def _spec_field(spec: Any, name: str) -> Any:
    return spec.get(name) if isinstance(spec, dict) else getattr(spec, name, None)


def _refuse_a_spec_the_runtime_would_not_run(
    spec: Any,
    provider: str,
    model: str | None,
    api_key: str | None,
    api_url: str | None,
) -> None:
    """Refuse a model spec whose model, endpoint or key differs from what the runtime would use.

    The runtime builds its config from the server's (``build_provider_config``), not from the caller's per-user copy,
    so a differing field would run a different model or send a different key. The provider is not compared:
    ``embedding_call_target`` takes it from this spec whenever the spec names one. ``trust_remote_code``, ``dimensions``
    and storage dirs are not compared either: the admin list owns remote code, and K's async path ignores the others.
    """
    try:
        runtime = build_provider_config(EmbeddingProvider(provider), _split_provider_model(model or "")[1], api_key, api_url)
    except ValueError:
        return  # the runtime refuses this call by itself
    differing = []
    spec_model = _spec_field(spec, "model_name_or_path")
    if spec_model and str(spec_model) != runtime.get("model_name_or_path"):
        differing.append("model_name_or_path")
    spec_url = _spec_field(spec, "api_url")
    if provider != EmbeddingProvider.LOCAL_API.value and spec_url and str(spec_url) != runtime.get("api_url"):
        differing.append("api_url")
    spec_key = _spec_field(spec, "api_key")
    if isinstance(spec_key, str) and spec_key.strip() and not api_key and spec_key.strip() != runtime.get("api_key"):
        differing.append("api_key")
    if differing:
        # Field names only: never a value.
        raise _sync_bridge.refuse(
            "config_mismatch", "the model spec differs from the runtime's config in " + ", ".join(differing)
        )


def create_embeddings_batch_for_config_blocking(
    texts: list[str],
    user_app_config: dict[str, Any],
    model_id_override: str | None = None,
    *,
    timeout: float | None = None,
) -> list[list[float]]:
    """The engine's ``create_embeddings_batch(texts, user_app_config, model_id_override)`` on the runtime (TASK-13950.222).

    The config selects the model (``embedding_call_target``; an unconfigured override is a ``ValueError``), and a spec
    the runtime would run differently is refused with ``EmbeddingsBridgeError("config_mismatch")``.
    """
    _sync_bridge.refuse_if_on_event_loop()  # before resolution, so a config error cannot hide the programming error
    provider, model, api_key, api_url = embedding_call_target(user_app_config, model_id_override)
    if api_url:
        try:
            configured_url = build_provider_config(EmbeddingProvider(provider), model).get("api_url")
        except ValueError:
            configured_url = None
        if configured_url == api_url:
            # Unlike the Workflows and K paths, which send the spec URL explicitly, this hands the server's own URL back
            # to config, so any server key it attaches goes only to the server's own endpoint.
            api_url = None
    spec = _embedding_model_spec_from_config(user_app_config, model_id_override)
    if spec is not None:
        _refuse_a_spec_the_runtime_would_not_run(spec, provider, model, api_key, api_url)
    return create_embeddings_batch_blocking(texts, provider, model, api_key=api_key, api_url=api_url, timeout=timeout)


def create_embedding_for_config_blocking(
    text: str,
    user_app_config: dict[str, Any],
    model_id_override: str | None = None,
    *,
    timeout: float | None = None,
) -> list[float]:
    """The engine's ``create_embedding(text, user_app_config, model_id_override)`` on the runtime: one vector."""
    return create_embeddings_batch_for_config_blocking([text], user_app_config, model_id_override, timeout=timeout)[0]
