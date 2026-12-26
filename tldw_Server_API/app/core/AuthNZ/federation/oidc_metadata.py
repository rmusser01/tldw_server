"""Bounded, loop-local reuse of validated public OIDC metadata."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from threading import Lock
from time import monotonic
from typing import Any
from weakref import WeakKeyDictionary

_TTL_SECONDS = 300
_REFRESH_COOLDOWN_SECONDS = 30
_MAX_ENTRIES = 64
_MAX_IN_FLIGHT = 32

Metadata = dict[str, Any]
CacheKey = tuple[Any, ...]
Loader = Callable[[], Awaitable[Metadata]]


@dataclass(frozen=True, slots=True)
class _Entry:
    value: Metadata
    expires_at: float
    refresh_after: float


class OIDCMetadataCache:
    """Coalesce independent requests without coupling cancellation or retaining completed tasks."""

    def __init__(self) -> None:
        self._entries: OrderedDict[CacheKey, _Entry] = OrderedDict()
        self._pending: dict[CacheKey, asyncio.Task[Metadata]] = {}

    async def read(
        self, key: CacheKey, load: Loader, *, refresh: Metadata | None = None,
    ) -> tuple[Metadata, bool]:
        """Return metadata and whether it came from a warm entry.

        A stale signing key may trigger one extra fetch. Only replace the
        generation that failed verification and rate-limit forced refreshes
        per provider, never per untrusted kid.
        """
        task = self._pending.get(key)
        if task is None:
            now = monotonic()
            entry = self._entries.get(key)
            if entry and now < entry.expires_at:
                if refresh is not entry.value or now < entry.refresh_after:
                    self._entries.move_to_end(key)
                    return entry.value, True
            if len(self._pending) >= _MAX_IN_FLIGHT:
                raise ValueError("OIDC metadata refresh capacity exhausted")
            if entry and now >= entry.expires_at:
                self._entries.pop(key, None)
            task = asyncio.create_task(self._load(key, load, forced=refresh is not None))
            self._pending[key] = task
            task.add_done_callback(lambda done: self._finish(key, done))
        return await asyncio.shield(task), False

    def _finish(self, key: CacheKey, task: asyncio.Task[Metadata]) -> None:
        """Release the flight and observe failure even if every waiter disconnected."""
        self._pending.pop(key, None)
        if not task.cancelled():
            task.exception()

    async def _load(self, key: CacheKey, load: Loader, *, forced: bool) -> Metadata:
        try:
            metadata = await load()
        except BaseException:
            if forced:
                now = monotonic()
                existing = self._entries.get(key)
                if existing and now < existing.expires_at:
                    self._entries[key] = _Entry(
                        existing.value,
                        existing.expires_at,
                        max(existing.refresh_after, now + _REFRESH_COOLDOWN_SECONDS),
                    )
            raise
        now = monotonic()
        self._entries[key] = _Entry(
            metadata, now + _TTL_SECONDS, now + _REFRESH_COOLDOWN_SECONDS if forced else now,
        )
        self._entries.move_to_end(key)
        if len(self._entries) > _MAX_ENTRIES:
            self._entries.popitem(last=False)
        return metadata


_caches: WeakKeyDictionary[asyncio.AbstractEventLoop, OIDCMetadataCache] = WeakKeyDictionary()
_lock = Lock()


def metadata_cache() -> OIDCMetadataCache:
    """Share entries across request-scoped service instances on the current worker loop."""
    loop = asyncio.get_running_loop()
    with _lock:
        cache = _caches.get(loop)
        if cache is None:
            cache = _caches[loop] = OIDCMetadataCache()
        return cache


def public_signing_keys(payload: Any) -> Metadata:
    """Retain only asymmetric public verification parameters, never arbitrary JWKS fields."""
    keys = payload.get("keys") if isinstance(payload, dict) else None
    required = {"RSA": ("n", "e"), "EC": ("crv", "x", "y"), "OKP": ("crv", "x")}
    public = []
    if not isinstance(keys, list):
        raise ValueError("OIDC JWKS response is invalid")
    for key in keys:
        if not isinstance(key, dict) or not isinstance(key.get("kty"), str):
            raise ValueError("OIDC JWKS response is invalid")
        fields = required.get(key["kty"])
        if not fields:
            continue
        if not all(isinstance(key.get(name), str) and key[name].strip() for name in fields):
            raise ValueError("OIDC JWKS response is invalid")
        public.append({
            name: key[name] for name in ("kty", "kid", "alg", "use", *fields) if isinstance(key.get(name), str)
        })
    if not public:
        raise ValueError("OIDC JWKS response is invalid")
    # A mixed JWKS still requires an explicit key ID, even when only one
    # public key remains after discarding unsupported key types.
    return {"keys": public, "require_kid": len(keys) != 1}
