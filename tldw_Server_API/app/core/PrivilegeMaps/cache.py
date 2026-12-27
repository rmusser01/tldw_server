from __future__ import annotations

import contextlib
import json
import os
import threading
import time
from typing import Any

from fastapi.encoders import jsonable_encoder
from loguru import logger

from tldw_Server_API.app.core.Infrastructure.redis_factory import (
    _REDIS_CLIENT_EXCEPTIONS,
    create_sync_redis_client,
)
from tldw_Server_API.app.core.Metrics import get_metrics_registry
from tldw_Server_API.app.core.RAG.rag_service.advanced_cache import MemoryCache

_PRIVILEGE_CACHE_NONCRITICAL_EXCEPTIONS = (
    AssertionError,
    AttributeError,
    ConnectionError,
    FileNotFoundError,
    ImportError,
    IndexError,
    json.JSONDecodeError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TypeError,
    UnicodeDecodeError,
    ValueError,
) + _REDIS_CLIENT_EXCEPTIONS


def _truthy(value: str) -> bool:
    return str(value or "").strip().lower() not in {"0", "false", "no", "off", ""}


class DistributedPrivilegeCache:
    """
    Lightweight distributed cache for privilege summaries.

    Provides in-process caching with optional Redis persistence and invalidation broadcasts.
    """

    def __init__(self, namespace: str | None = None) -> None:
        self._namespace = (namespace or os.getenv("PRIVILEGE_CACHE_NAMESPACE") or "privmap").strip()
        self._local = MemoryCache()
        self._backend_name = (os.getenv("PRIVILEGE_CACHE_BACKEND", "memory") or "memory").strip().lower()
        self._redis = None
        self._poll_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._sliding_ttl = _truthy(os.getenv("PRIVILEGE_CACHE_SLIDING_TTL", "1"))
        self._generation: int = 0
        self._last_generation_sync: float = 0.0
        self._generation_poll_interval = max(
            0.5,
            float(os.getenv("PRIVILEGE_CACHE_GENERATION_SYNC_SECONDS", "2") or "2"),
        )
        self._pubsub = None
        self._pubsub_thread: threading.Thread | None = None
        self._stop_event = threading.Event()

        if self._backend_name == "redis":
            self._redis = self._create_redis_client()
            if self._redis is None:
                self._backend_name = "memory"

        self._metrics = None
        self._metrics_labels: dict[str, str] = {}
        self._init_metrics()

        self._bootstrap_generation()
        self._start_pubsub_listener()
        self._update_entry_gauge()

    def get(self, key: str) -> Any | None:
        self._sync_generation()
        return self._get_unsynced(key)

    def get_for_scope(self, base_key: str) -> tuple[str, Any | None]:
        """Sync generation once and return ``(scoped_key, cached_value)`` for that generation."""
        self._sync_generation()
        with self._state_lock:
            generation = self._generation
        key = f"{base_key}::{generation}"
        return key, self._get_unsynced(key)

    def _get_unsynced(self, key: str) -> Any | None:
        with self._state_lock:
            value = self._local.get(key)
        if value is not None:
            self._record_hit(layer="local")
            return value
        self._record_miss(layer="local")
        if self._redis is None:
            return None
        redis_key = self._redis_key(key)
        try:
            payload = self._redis.get(redis_key)
        except _PRIVILEGE_CACHE_NONCRITICAL_EXCEPTIONS as exc:  # pragma: no cover - defensive logging only
            logger.debug("Privilege cache redis get failed: {}", exc)
            self._record_miss(layer="backend")
            return None
        if not payload:
            self._record_miss(layer="backend")
            return None
        try:
            parsed = json.loads(payload)
            if isinstance(parsed, dict):
                decoded = parsed.get("payload", parsed)
                redis_ttl = parsed.get("ttl")
            else:
                decoded = parsed
                redis_ttl = None
            if redis_ttl is not None:
                try:
                    ttl = int(redis_ttl)
                except _PRIVILEGE_CACHE_NONCRITICAL_EXCEPTIONS:
                    ttl = None
            else:
                ttl = None
        except _PRIVILEGE_CACHE_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug("Privilege cache redis payload decode failed: {}", exc)
            self._record_miss(layer="backend")
            return None
        if self._sliding_ttl and ttl and ttl > 0:
            with contextlib.suppress(*_PRIVILEGE_CACHE_NONCRITICAL_EXCEPTIONS):
                self._redis.expire(redis_key, ttl)
        if isinstance(decoded, dict) and decoded.get("__cached_ts"):
            decoded.pop("__cached_ts", None)
        with self._state_lock:
            self._local.set(key, decoded, ttl_sec=ttl)
        self._record_hit(layer="backend")
        self._update_entry_gauge()
        return decoded

    def set(self, key: str, value: Any, ttl_sec: int | None = None) -> None:
        with self._state_lock:
            self._local.set(key, value, ttl_sec=ttl_sec)
        self._update_entry_gauge()
        if self._redis is None:
            return
        payload = {
            "payload": jsonable_encoder(value),
            "ttl": ttl_sec if ttl_sec is not None else None,
            "__cached_ts": time.time(),
        }
        redis_key = self._redis_key(key)
        try:
            if ttl_sec and ttl_sec > 0:
                self._redis.setex(redis_key, ttl_sec, json.dumps(payload, separators=(",", ":")))
            else:
                self._redis.set(redis_key, json.dumps(payload, separators=(",", ":")))
        except _PRIVILEGE_CACHE_NONCRITICAL_EXCEPTIONS as exc:  # pragma: no cover - best-effort logging
            logger.debug("Privilege cache redis set failed: {}", exc)

    def invalidate(self) -> None:
        """Clear local cache and broadcast invalidation to peer workers."""
        with self._state_lock:
            self._local.clear()
            if self._redis is None:
                self._generation += 1
        self._update_entry_gauge()
        if self._redis is None:
            self._set_generation_gauge()
            self._record_invalidation()
            return
        try:
            new_generation = int(self._redis.incr(self._generation_key()))
            with self._state_lock:
                self._local.clear()
                if new_generation > self._generation:
                    self._generation = new_generation
                current_generation = self._generation
        except _PRIVILEGE_CACHE_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug("Privilege cache generation increment failed: {}", exc)
            with self._state_lock:
                current_generation = self._generation
        try:
            channel = self._invalidate_channel()
            self._redis.publish(channel, str(current_generation))
        except _PRIVILEGE_CACHE_NONCRITICAL_EXCEPTIONS:
            # Publish is best-effort; fallback generation polling covers rest.
            pass
        self._set_generation_gauge()
        self._record_invalidation()

    def close(self) -> None:
        """Stop background workers."""
        self._stop_event.set()
        if self._pubsub is not None:
            with contextlib.suppress(*_PRIVILEGE_CACHE_NONCRITICAL_EXCEPTIONS):
                self._pubsub.close()
        if self._pubsub_thread and self._pubsub_thread.is_alive():
            self._pubsub_thread.join(timeout=0.5)
        self._pubsub_thread = None
        self._pubsub = None

    @property
    def generation(self) -> int:
        self._sync_generation()
        with self._state_lock:
            return self._generation

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _create_redis_client(self):
        try:
            return create_sync_redis_client(
                preferred_url=os.getenv("PRIVILEGE_CACHE_REDIS_URL"),
                context="privilege_maps_cache",
                fallback_to_fake=True,
                decode_responses=True,
            )
        except _PRIVILEGE_CACHE_NONCRITICAL_EXCEPTIONS as exc:
            logger.warning("Unable to initialize privilege cache redis client: {}", exc)
            return None

    def _bootstrap_generation(self) -> None:
        if self._redis is None:
            self._set_generation_gauge()
            return
        try:
            raw = self._redis.get(self._generation_key())
            if raw is None:
                self._redis.set(self._generation_key(), "0")
                self._generation = 0
            else:
                self._generation = int(raw)
        except _PRIVILEGE_CACHE_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug("Privilege cache generation bootstrap failed: {}", exc)
        self._set_generation_gauge()

    def _sync_generation(self, force: bool = False) -> None:
        if self._redis is None:
            return
        # A burst of summaries entering the worker pool needs only one due poll.
        with self._poll_lock:
            self._poll_generation(force)

    def _poll_generation(self, force: bool) -> None:
        """Refresh the generation monotonically without rolling back concurrent invalidations."""
        if self._redis is None:
            return
        now = time.time()
        if not force and (now - self._last_generation_sync) < self._generation_poll_interval:
            return
        with self._state_lock:
            observed = self._generation
        try:
            raw = self._redis.get(self._generation_key())
            remote_generation = int(raw) if raw is not None else 0
            cleared = False
            with self._state_lock:
                should_apply = (
                    remote_generation > self._generation
                    or (raw is None and self._generation == observed and observed != 0)
                )
                if should_apply:
                    self._generation = remote_generation
                    self._local.clear()
                    cleared = True
            if cleared:
                self._update_entry_gauge()
        except _PRIVILEGE_CACHE_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug("Privilege cache generation sync failed: {}", exc)
        finally:
            self._last_generation_sync = time.time()
            self._set_generation_gauge()

    def _start_pubsub_listener(self) -> None:
        if self._redis is None:
            return
        if not hasattr(self._redis, "pubsub"):
            return
        try:
            self._pubsub = self._redis.pubsub(ignore_subscribe_messages=True)
            channel = self._invalidate_channel()
            self._pubsub.subscribe(channel)
        except _PRIVILEGE_CACHE_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug("Privilege cache pubsub subscribe failed: {}", exc)
            self._pubsub = None
            return

        def _listen() -> None:
            if self._pubsub is None:
                return
            try:
                for message in self._pubsub.listen():
                    if self._stop_event.is_set():
                        break
                    if not message or message.get("type") != "message":
                        continue
                    data = message.get("data")
                    try:
                        new_generation = int(data)
                    except _PRIVILEGE_CACHE_NONCRITICAL_EXCEPTIONS:
                        new_generation = None
                    updated_gen = False
                    with self._state_lock:
                        self._local.clear()
                        if new_generation is not None and new_generation > self._generation:
                            self._generation = new_generation
                            updated_gen = True
                    self._update_entry_gauge()
                    if updated_gen:
                        self._set_generation_gauge()
            except _PRIVILEGE_CACHE_NONCRITICAL_EXCEPTIONS as exc:  # pragma: no cover - defensive logging
                logger.debug("Privilege cache pubsub listener exited: {}", exc)

        self._pubsub_thread = threading.Thread(target=_listen, name="privmap-cache-pubsub", daemon=True)
        self._pubsub_thread.start()

    def _generation_key(self) -> str:
        return f"{self._namespace}:generation"

    def _invalidate_channel(self) -> str:
        return f"{self._namespace}:invalidate"

    def _redis_key(self, key: str) -> str:
        return f"{self._namespace}:summary:{key}"

    def _init_metrics(self) -> None:
        try:
            registry = get_metrics_registry()
        except _PRIVILEGE_CACHE_NONCRITICAL_EXCEPTIONS:  # pragma: no cover - metrics optional
            self._metrics = None
            self._metrics_labels = {}
            return
        self._metrics = registry
        self._metrics_labels = {"backend": self._resolve_backend_label()}

    def _resolve_backend_label(self) -> str:
        if self._backend_name == "redis":
            if self._redis is None:
                return "memory"
            cls_name = self._redis.__class__.__name__
            if "InMemory" in cls_name:
                return "redis_stub"
            return "redis"
        return "memory"

    def _record_hit(self, *, layer: str) -> None:
        if not self._metrics:
            return
        labels = dict(self._metrics_labels)
        labels["layer"] = layer
        try:
            self._metrics.increment("privilege_cache_hits_total", 1, labels)
        except _PRIVILEGE_CACHE_NONCRITICAL_EXCEPTIONS:  # pragma: no cover - defensive
            pass

    def _record_miss(self, *, layer: str) -> None:
        if not self._metrics:
            return
        labels = dict(self._metrics_labels)
        labels["layer"] = layer
        try:
            self._metrics.increment("privilege_cache_misses_total", 1, labels)
        except _PRIVILEGE_CACHE_NONCRITICAL_EXCEPTIONS:  # pragma: no cover - defensive
            pass

    def _record_invalidation(self) -> None:
        if not self._metrics:
            return
        try:
            self._metrics.increment("privilege_cache_invalidations_total", 1, self._metrics_labels)
        except _PRIVILEGE_CACHE_NONCRITICAL_EXCEPTIONS:  # pragma: no cover
            pass

    def _set_generation_gauge(self) -> None:
        if not self._metrics:
            return
        try:
            self._metrics.set_gauge("privilege_cache_generation", float(self._generation), self._metrics_labels)
        except _PRIVILEGE_CACHE_NONCRITICAL_EXCEPTIONS:  # pragma: no cover
            pass

    def _update_entry_gauge(self) -> None:
        if not self._metrics:
            return
        size = 0
        try:
            with self._state_lock:
                store = getattr(self._local, "_store", {})
                size = len(store)
        except _PRIVILEGE_CACHE_NONCRITICAL_EXCEPTIONS:
            size = 0
        try:
            self._metrics.set_gauge("privilege_cache_entries", float(size), self._metrics_labels)
        except _PRIVILEGE_CACHE_NONCRITICAL_EXCEPTIONS:  # pragma: no cover
            pass


_GLOBAL_CACHE: DistributedPrivilegeCache | None = None


def get_privilege_cache() -> DistributedPrivilegeCache:
    global _GLOBAL_CACHE
    if _GLOBAL_CACHE is None:
        _GLOBAL_CACHE = DistributedPrivilegeCache()
    return _GLOBAL_CACHE


def invalidate_privilege_cache() -> None:
    get_privilege_cache().invalidate()


def reset_privilege_cache() -> None:
    global _GLOBAL_CACHE
    if _GLOBAL_CACHE is not None:
        with contextlib.suppress(*_PRIVILEGE_CACHE_NONCRITICAL_EXCEPTIONS):
            _GLOBAL_CACHE.close()
    _GLOBAL_CACHE = None
