"""Bound key derivation to one worker at a time per embedding request."""

from __future__ import annotations

from collections.abc import Callable

from anyio import to_thread

CacheKeyFn = Callable[[str, str, str, int | None, str | None], str]
_KEYS_PER_CHUNK = 32


async def derive_cache_keys(
    texts: list[str],
    key_fn: CacheKeyFn,
    provider: str,
    model: str,
    dimensions: int | None,
    backend_identity: str | None,
) -> dict[str, str]:
    """Derive once per exact text within a single provider, model, dimension and backend scope."""
    unique = list(dict.fromkeys(texts))

    def derive_chunk(chunk: list[str]) -> dict[str, str]:
        return {text: key_fn(text, provider, model, dimensions, backend_identity) for text in chunk}

    # Use AnyIO's thread limiter and yield between chunks even on a large cold batch.
    keys: dict[str, str] = {}
    for start in range(0, len(unique), _KEYS_PER_CHUNK):
        keys.update(await to_thread.run_sync(derive_chunk, unique[start : start + _KEYS_PER_CHUNK]))
    return keys
