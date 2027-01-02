"""Provider readiness and single-provider execution attempts for embeddings."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Protocol

from tldw_Server_API.app.core.Embeddings.cache_keys import CacheKeyFn, derive_cache_keys
from tldw_Server_API.app.core.Embeddings.preparation import BackendIdentityResolver
from tldw_Server_API.app.core.Embeddings.request_types import (
    EmbeddingDomainError,
    EmbeddingExecutorOutput,
    PreparedEmbeddingRequest,
)
from tldw_Server_API.app.core.Embeddings.vector_processing import (
    EmbeddingVectorProcessor,
)

ProviderPreflight = Callable[[str, str], Awaitable[None]]


async def _no_provider_preflight(provider: str, model: str) -> None:
    """Accept a provider/model pair when no readiness check is configured."""
    del provider, model


class EmbeddingProviderReadinessCheck:
    """Run provider readiness checks without cache or execution side effects."""

    def __init__(self, provider_preflight: ProviderPreflight | None = None) -> None:
        """Create a readiness check backed by an optional preflight callable."""
        self._provider_preflight = provider_preflight or _no_provider_preflight

    async def check(self, provider: str, model: str) -> None:
        """Validate that the provider/model pair is ready for execution."""
        await self._provider_preflight(provider, model)


class ProviderAttemptCache(Protocol):
    """Cache boundary required by a single provider attempt."""

    async def get(self, key: str) -> list[float] | None:
        """Return a cached provider-native vector, or ``None`` on a miss."""
        raise NotImplementedError

    async def set(self, key: str, value: list[float]) -> object:
        """Store a validated provider-native vector under ``key``."""
        raise NotImplementedError


class ProviderAttemptExecutor(Protocol):
    """Provider execution boundary required by a single attempt."""

    async def create(
        self,
        texts: list[str],
        *,
        provider: str,
        model: str,
        dimensions: int | None,
    ) -> list[list[float]] | EmbeddingExecutorOutput:
        """Create embeddings for cache misses using one provider/model pair."""
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class ProviderAttemptSuccess:
    """Successful provider attempt with ordered vectors and cache totals."""

    vectors: list[list[float]]
    provider: str
    model: str
    cache_hits: int
    cache_misses: int
    embeddings_from_adapter: bool = False


@dataclass(frozen=True, slots=True)
class ProviderCallFailure:
    """Provider-domain failure that may be considered by fallback routing."""

    error: EmbeddingDomainError


class EmbeddingProviderAttempt:
    """Execute one provider/model against ordered input and cache boundaries."""

    def __init__(
        self,
        *,
        cache_key_fn: CacheKeyFn,
        cache: ProviderAttemptCache,
        executor: ProviderAttemptExecutor,
        backend_identity_resolver: BackendIdentityResolver,
        vector_processor: EmbeddingVectorProcessor | None = None,
    ) -> None:
        """Create an attempt runner with injected cache and execution boundaries."""
        self._cache_key_fn = cache_key_fn
        self._cache = cache
        self._executor = executor
        self._backend_identity_resolver = backend_identity_resolver
        self._vector_processor = vector_processor or EmbeddingVectorProcessor()

    async def execute(
        self,
        prepared: PreparedEmbeddingRequest,
        *,
        provider: str,
        model: str,
    ) -> ProviderAttemptSuccess | ProviderCallFailure:
        """Execute one provider/model attempt while preserving input order."""
        plan = prepared.execution_plan
        read_identity = self._backend_identity_resolver(provider, model)
        texts = prepared.normalized_input.texts
        keys = await derive_cache_keys(texts, self._cache_key_fn, provider, model, plan.dimensions, read_identity)
        results: list[list[float] | None] = []
        miss_indices: dict[str, list[int]] = {}

        # Keep per-position lookups for hit accounting and LRU order.
        for index, text in enumerate(texts):
            cached = await self._cache.get(keys[text])
            cached_vector = self._vector_processor.validate_cached_vector(cached)
            if cached_vector is None:
                results.append(None)
                miss_indices.setdefault(text, []).append(index)
                continue
            results.append(
                self._vector_processor.process_cached_vector(
                    cached_vector,
                    provider=provider,
                    model=model,
                    dimensions=plan.dimensions,
                    dimension_policy=prepared.effective_dimension_policy,
                )
            )

        embeddings_from_adapter = False
        pending_cache_writes: list[tuple[str, list[float]]] = []
        if miss_indices:
            miss_texts = list(miss_indices)
            try:
                output = await self._executor.create(
                    miss_texts,
                    provider=provider,
                    model=model,
                    dimensions=plan.dimensions,
                )
            except EmbeddingDomainError as exc:
                return ProviderCallFailure(exc)

            miss_vectors, embeddings_from_adapter = _coerce_executor_output(output)
            cache_vectors = self._vector_processor.validate_vector_count(
                miss_vectors,
                expected=len(miss_texts),
                provider=provider,
                model=model,
            )
            processed_misses = self._vector_processor.process_vectors(
                cache_vectors,
                provider=provider,
                model=model,
                dimensions=plan.dimensions,
                dimension_policy=prepared.effective_dimension_policy,
            )
            write_identity = self._backend_identity_resolver(provider, model)
            if not embeddings_from_adapter and write_identity != read_identity:
                # Credential refresh can switch the backend during execution.
                keys = await derive_cache_keys(
                    miss_texts, self._cache_key_fn, provider, model, plan.dimensions, write_identity
                )
            for text, vector, cache_vector in zip(miss_texts, processed_misses, cache_vectors, strict=True):
                for index in miss_indices[text]:
                    results[index] = vector
                if not embeddings_from_adapter:
                    pending_cache_writes.append((keys[text], cache_vector))

        vectors = self._vector_processor.validate_vector_count(
            results,
            expected=len(prepared.normalized_input.texts),
            provider=provider,
            model=model,
        )
        for key, vector in pending_cache_writes:
            await self._cache.set(key, vector)
        misses = sum(map(len, miss_indices.values()))
        return ProviderAttemptSuccess(
            vectors=vectors,
            provider=provider,
            model=model,
            cache_hits=len(results) - misses,
            cache_misses=misses,
            embeddings_from_adapter=embeddings_from_adapter,
        )


def _coerce_executor_output(
    output: list[list[float]] | EmbeddingExecutorOutput,
) -> tuple[list[list[float]], bool]:
    """Normalize executor output to vectors plus adapter-origin metadata."""
    if isinstance(output, EmbeddingExecutorOutput):
        return output.vectors, output.embeddings_from_adapter
    return output, False


__all__ = [
    "CacheKeyFn",
    "EmbeddingExecutorOutput",
    "EmbeddingProviderAttempt",
    "EmbeddingProviderReadinessCheck",
    "ProviderAttemptCache",
    "ProviderAttemptExecutor",
    "ProviderAttemptSuccess",
    "ProviderCallFailure",
    "ProviderPreflight",
]
