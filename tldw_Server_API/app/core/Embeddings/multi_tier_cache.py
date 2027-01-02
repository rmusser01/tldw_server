# multi_tier_cache.py
# Multi-tier caching system for embeddings with L1 (memory), L2 (disk), and L3 (remote) caches

import asyncio
import base64
import builtins
import functools
import io
import json
import math
import pickle
import sqlite3
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, overload

from loguru import logger

from tldw_Server_API.app.core.DB_Management.embedding_disk_cache import EmbeddingDiskIndex
from tldw_Server_API.app.core.Embeddings.metrics_integration import get_metrics
from tldw_Server_API.app.core.Infrastructure.redis_factory import create_sync_redis_client
from tldw_Server_API.app.core.Metrics import get_metrics_registry

_REDIS_ERRORS: tuple[type[Exception], ...]
try:
    from redis.exceptions import RedisError

    _REDIS_ERRORS = (RedisError,)
except ImportError:
    _REDIS_ERRORS = ()

_CACHE_NONCRITICAL_EXCEPTIONS = (
    *_REDIS_ERRORS,
    EOFError,
    OSError,
    ValueError,
    TypeError,
    KeyError,
    RuntimeError,
    AttributeError,
    ConnectionError,
    TimeoutError,
    pickle.PickleError,
    json.JSONDecodeError,
)


@dataclass
class CacheEntry:
    """Represents a cache entry"""
    key: str
    value: Any
    size_bytes: int
    created_at: float
    last_accessed: float
    access_count: int
    ttl: Optional[float] = None

    def is_expired(self) -> bool:
        """Check if entry has expired"""
        if self.ttl is None:
            return False
        return time.time() >= self.created_at + self.ttl

    def update_access(self):
        """Update access statistics"""
        self.last_accessed = time.time()
        self.access_count += 1


@dataclass(frozen=True)
class _CacheHit:
    """Return value and promotion limits from the same tier lookup."""

    value: Any
    expires_at: float | None
    access_count: int = 0


def _lifetime(now: float, ttl: int, expires_at: float | None) -> float:
    """Bound a write by both its tier TTL and any upstream expiration."""
    return ttl if expires_at is None else min(ttl, expires_at - now)


class _SafeUnpickler(pickle.Unpickler):
    """Restrictive unpickler for cache values."""

    _SAFE_BUILTINS = {
        "dict",
        "list",
        "set",
        "tuple",
        "str",
        "bytes",
        "int",
        "float",
        "bool",
    }

    def find_class(self, module, name):  # type: ignore[override]
        if module == "builtins" and name in self._SAFE_BUILTINS:
            return getattr(builtins, name)
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        raise pickle.UnpicklingError(f"Disallowed type: {module}.{name}")


def _safe_pickle_load(file_obj) -> Any:
    """Safely unpickle from a file-like object."""
    return _SafeUnpickler(file_obj).load()


def _safe_pickle_loads(data: bytes) -> Any:
    """Safely unpickle from bytes."""
    return _SafeUnpickler(io.BytesIO(data)).load()


class L1MemoryCache:
    """
    Level 1 cache - In-memory LRU cache for hot data.
    Fastest access, limited size.
    """

    def __init__(self, max_size_mb: int = 512, ttl_seconds: int = 300, max_entries: int | None = None):
        """
        Initialize L1 memory cache.

        Args:
            max_size_mb: Maximum cache size in MB
            ttl_seconds: Default TTL for entries
            max_entries: Optional additional entry-count limit.
        """
        self.max_entries = max_entries
        self.max_size_bytes = max_size_mb * 1024 * 1024
        self.default_ttl = ttl_seconds
        self.cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self.current_size_bytes = 0
        self._lock = threading.RLock()
        self.metrics = get_metrics()

        # Statistics
        self.stats = {
            'hits': 0,
            'misses': 0,
            'evictions': 0,
            'expired': 0
        }

        logger.info(f"L1 Memory cache initialized: {max_size_mb}MB, TTL={ttl_seconds}s")

    def get(self, key: str) -> Optional[Any]:
        """Get value from cache"""
        with self._lock:
            if key not in self.cache:
                self.stats['misses'] += 1
                self.metrics.log_cache_miss("L1")
                return None

            entry = self.cache[key]

            # Check expiration
            if entry.is_expired():
                self._remove_entry(key)
                self.stats['expired'] += 1
                self.stats['misses'] += 1
                self.metrics.log_cache_miss("L1")
                return None

            # Update LRU order
            self.cache.move_to_end(key)
            entry.update_access()

            self.stats['hits'] += 1
            self.metrics.log_cache_hit("L1")

            return entry.value

    def set(
        self, key: str, value: Any, ttl: Optional[int] = None, *, expires_at: float | None = None
    ) -> bool:
        """Set value in cache"""
        if ttl is not None and ttl <= 0:
            return False
        with self._lock:
            size_bytes = self._estimate_size(value)
            now = time.time()
            lifetime = _lifetime(now, self.default_ttl if ttl is None else ttl, expires_at)
            if lifetime <= 0 or size_bytes > self.max_size_bytes:
                return False
            if key in self.cache:
                existing_entry = self.cache[key]
                self.current_size_bytes = max(0, self.current_size_bytes - existing_entry.size_bytes)
                del self.cache[key]

            # Check if we need to evict entries
            while self.current_size_bytes + size_bytes > self.max_size_bytes or (
                self.max_entries is not None and len(self.cache) >= self.max_entries
            ):
                if not self._evict_lru():
                    return False  # Cannot make space

            # Create entry
            entry = CacheEntry(
                key=key,
                value=value,
                size_bytes=size_bytes,
                created_at=now,
                last_accessed=now,
                access_count=0,
                ttl=lifetime,
            )

            # Add to cache
            self.cache[key] = entry
            self.current_size_bytes += size_bytes

            return True

    def _evict_lru(self) -> bool:
        """Evict least recently used entry"""
        if not self.cache:
            return False

        # Get oldest entry (first in OrderedDict)
        key = next(iter(self.cache))
        self._remove_entry(key)
        self.stats['evictions'] += 1

        return True

    def _remove_entry(self, key: str):
        """Remove an entry from cache"""
        if key in self.cache:
            entry = self.cache[key]
            self.current_size_bytes -= entry.size_bytes
            del self.cache[key]

    def discard_before(self, key: str, started: float) -> None:
        """Discard a superseded value without removing a newer write."""
        with self._lock:
            if key in self.cache and self.cache[key].created_at <= started:
                self._remove_entry(key)

    def _estimate_size(self, value: Any) -> int:
        """Estimate size of value in bytes"""
        try:
            return len(pickle.dumps(value))
        except _CACHE_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(f"Failed to estimate pickle size; using default. error={e}")
            try:
                get_metrics_registry().increment(
                    "app_warning_events_total",
                    labels={"component": "embeddings_cache", "event": "l1_estimate_size_failed"},
                )
            except _CACHE_NONCRITICAL_EXCEPTIONS:
                logger.debug("metrics increment failed for embeddings_cache l1_estimate_size_failed")
            return 1024  # Default estimate

    def clear(self):
        """Clear all cache entries"""
        with self._lock:
            self.cache.clear()
            self.current_size_bytes = 0

    def get_stats(self) -> dict[str, Any]:
        """Get cache statistics"""
        hit_rate = (self.stats['hits'] /
                   (self.stats['hits'] + self.stats['misses']) * 100
                   if self.stats['hits'] + self.stats['misses'] > 0 else 0)

        return {
            'level': 'L1',
            'entries': len(self.cache),
            'size_mb': self.current_size_bytes / (1024 * 1024),
            'max_size_mb': self.max_size_bytes / (1024 * 1024),
            'hit_rate': f"{hit_rate:.1f}%",
            **self.stats
        }


class L2DiskCache:
    """Shared SQLite disk cache. The quota accounts for serialized payload bytes."""

    def __init__(
        self, cache_dir: str = "./cache/l2", max_size_gb: int = 10, ttl_seconds: int = 3600,
        max_entries: int | None = None,
    ):
        self.cache_dir = Path(cache_dir).resolve()
        self.max_entries = max_entries
        self.max_size_bytes = max_size_gb * 1024 * 1024 * 1024
        self.default_ttl = ttl_seconds
        self._lock = threading.RLock()
        self.metrics = get_metrics()
        self.stats = {"hits": 0, "misses": 0, "evictions": 0, "expired": 0}
        self.index: EmbeddingDiskIndex | None = None
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            self.index = EmbeddingDiskIndex(self.cache_dir / "embeddings-v2.sqlite3")
        except (*_CACHE_NONCRITICAL_EXCEPTIONS, sqlite3.Error) as exc:
            self._report_error("l2_init_error", exc)

    def get(self, key: str) -> Optional[Any]:
        """Get the value without the promotion metadata."""
        hit = self.get_entry(key)
        return hit.value if hit else None

    def get_entry(self, key: str) -> _CacheHit | None:
        """Read the value, access count and original deadline in one transaction."""
        with self._lock:
            if self.index is None:
                self.stats["misses"] += 1
                self.metrics.log_cache_miss("L2")
                return None
            try:
                data, expired, info = self.index.read(key, time.time)
                if expired:
                    self.stats["expired"] += 1
                if data is not None and info is not None:
                    try:
                        value = _safe_pickle_loads(data)
                    except (*_CACHE_NONCRITICAL_EXCEPTIONS, OverflowError):
                        self.index.discard(key, access_order=info["access_order"])
                        raise
                    self.stats["hits"] += 1
                    self.metrics.log_cache_hit("L2")
                    return _CacheHit(value, info["expires_at"], info["access_count"])
            except (*_CACHE_NONCRITICAL_EXCEPTIONS, sqlite3.Error, OverflowError) as exc:
                self._report_error("l2_read_error", exc)
            self.stats["misses"] += 1
            self.metrics.log_cache_miss("L2")
            return None

    @staticmethod
    def _report_error(event: str, error: Exception) -> None:
        """Report a nonfatal cache failure without logging the key or value."""
        logger.warning("L2 cache operation failed: {} ({})", event, type(error).__name__)
        try:
            get_metrics_registry().increment(
                "app_exception_events_total",
                labels={"component": "embeddings_cache", "event": event},
            )
        except _CACHE_NONCRITICAL_EXCEPTIONS:
            logger.debug("Failed to increment L2 cache error metric")

    def get_access_count(self, key: str) -> int:
        """Return the shared access count for a cached item."""
        if self.index is None:
            return 0
        try:
            with self._lock:
                return int(self.index.get(key, {}).get("access_count", 0))
        except (*_CACHE_NONCRITICAL_EXCEPTIONS, sqlite3.Error) as exc:
            self._report_error("l2_read_error", exc)
            return 0

    def set(
        self, key: str, value: Any, ttl: Optional[int] = None, *, expires_at: float | None = None
    ) -> bool:
        """Admit a serialized value without sacrificing existing entries on failure."""
        if self.index is None or (ttl is not None and ttl <= 0):
            return False
        try:
            payload = pickle.dumps(value)
            if len(payload) > self.max_size_bytes:
                return False
            with self._lock:
                now = time.time()
                lifetime = _lifetime(now, self.default_ttl if ttl is None else ttl, expires_at)
                if lifetime <= 0:
                    return False
                self.stats["evictions"] += self.index.put(
                    key, payload, now, now + lifetime, self.max_size_bytes, self.max_entries
                )
                return True
        except (*_CACHE_NONCRITICAL_EXCEPTIONS, sqlite3.Error, OverflowError) as exc:
            self._report_error("l2_write_error", exc)
            return False

    def discard(self, key: str) -> None:
        """Discard an entry from disk without letting L2 errors abort other tiers."""
        if self.index is None:
            return
        try:
            with self._lock:
                self.index.discard(key)
        except (*_CACHE_NONCRITICAL_EXCEPTIONS, sqlite3.Error) as exc:
            self._report_error("l2_delete_error", exc)

    def discard_before(self, key: str, started: float) -> None:
        """Discard a superseded value without removing a newer write."""
        if self.index is None:
            return
        try:
            with self._lock:
                self.index.discard(key, before=started)
        except (*_CACHE_NONCRITICAL_EXCEPTIONS, sqlite3.Error) as exc:
            self._report_error("l2_delete_error", exc)

    def _get_total_size(self) -> int:
        """Read the shared byte count in constant time."""
        if self.index is None:
            return 0
        try:
            return self.index.totals()[1]
        except (*_CACHE_NONCRITICAL_EXCEPTIONS, sqlite3.Error) as exc:
            self._report_error("l2_stats_error", exc)
            return 0

    def clear(self) -> None:
        """Clear all disk entries in one transaction."""
        if self.index is None:
            return
        try:
            with self._lock:
                self.index.clear()
        except (*_CACHE_NONCRITICAL_EXCEPTIONS, sqlite3.Error) as exc:
            self._report_error("l2_clear_error", exc)

    def get_stats(self) -> dict[str, Any]:
        """Read consistent global occupancy alongside this instance's event counts."""
        count, used = 0, 0
        if self.index is not None:
            try:
                count, used = self.index.totals()
            except (*_CACHE_NONCRITICAL_EXCEPTIONS, sqlite3.Error) as exc:
                self._report_error("l2_stats_error", exc)
        with self._lock:
            stats_snapshot = dict(self.stats)
        requests = stats_snapshot["hits"] + stats_snapshot["misses"]
        hit_rate = stats_snapshot["hits"] / requests * 100 if requests else 0
        return {
            "level": "L2",
            "entries": count,
            "size_gb": used / (1024**3),
            "max_size_gb": self.max_size_bytes / (1024**3),
            "hit_rate": f"{hit_rate:.1f}%",
            **stats_snapshot,
        }


class L3RemoteCache:
    """
    Level 3 cache - Remote cache (Redis) for distributed caching.
    Shared across instances.
    """

    def __init__(
        self,
        redis_host: str = "localhost",
        redis_port: int = 6379,
        redis_db: int = 0,
        ttl_seconds: int = 7200,
        key_prefix: str = "emb:",
        max_entries: int | None = None,
    ):
        """
        Initialize L3 remote cache.

        Args:
            redis_host: Redis host
            redis_port: Redis port
            redis_db: Redis database number
            ttl_seconds: Default TTL for entries
            key_prefix: Prefix for cache keys
            max_entries: Optional additional entry-count limit.
        """
        self.redis_client = None
        self.default_ttl = ttl_seconds
        self.key_prefix = key_prefix
        self.max_entries = max_entries
        self._write_lock = threading.Lock()
        self.metrics = get_metrics()

        # Try to connect to Redis
        try:
            preferred_url = f"redis://{redis_host}:{int(redis_port)}/{int(redis_db)}"
            self.redis_client = create_sync_redis_client(
                preferred_url=preferred_url,
                context="embeddings_l3_cache",
                fallback_to_fake=True,
                decode_responses=False,
            )
            self.enabled = True
            if getattr(self.redis_client, "_tldw_is_stub", False):
                logger.info("L3 Remote cache using in-memory stub (Redis unavailable)")
            else:
                logger.info(f"L3 Remote cache connected to Redis at {redis_host}:{redis_port}")
        except _CACHE_NONCRITICAL_EXCEPTIONS as e:
            logger.warning(f"L3 Remote cache disabled, Redis not available: {e}")
            try:
                get_metrics_registry().increment(
                    "app_warning_events_total",
                    labels={"component": "embeddings_cache", "event": "l3_redis_unavailable"},
                )
            except _CACHE_NONCRITICAL_EXCEPTIONS:
                logger.debug("metrics increment failed for embeddings_cache l3_redis_unavailable")
            self.enabled = False

        # Statistics
        self.stats = {
            'hits': 0,
            'misses': 0,
            'errors': 0
        }

    def get(self, key: str) -> Optional[Any]:
        """Get the value without the promotion metadata."""
        hit = self.get_entry(key)
        return hit.value if hit else None

    def get_entry(self, key: str) -> _CacheHit | None:
        """Load the original deadline alongside the value, even with subsecond TTL remaining."""
        if not self.enabled or self.redis_client is None:
            return None

        full_key = f"{self.key_prefix}{key}"

        try:
            data = self.redis_client.get(full_key)

            if data is None:
                self.stats['misses'] += 1
                self.metrics.log_cache_miss("L3")
                return None

            if isinstance(data, str):
                # The in-process Redis fallback stores strings.
                data = base64.b64decode(data, validate=True)
            if data.startswith(b"emb1:"):
                _, expires, payload = data.split(b":", 2)
                deadline = float(expires)
                if not math.isfinite(deadline) or time.time() >= deadline:
                    self.stats["misses"] += 1
                    self.metrics.log_cache_miss("L3")
                    return None
            else:
                # Legacy Redis values are readable until Redis expires them, but
                # their unknown write deadline makes promotion unsafe.
                deadline, payload = 0.0, data
            value = _safe_pickle_loads(payload)
            self.stats['hits'] += 1
            self.metrics.log_cache_hit("L3")
            return _CacheHit(value, deadline)

        except _CACHE_NONCRITICAL_EXCEPTIONS as e:
            logger.error(f"Error reading from L3 cache: {e}")
            try:
                get_metrics_registry().increment(
                    "app_exception_events_total",
                    labels={"component": "embeddings_cache", "event": "l3_read_error"},
                )
            except _CACHE_NONCRITICAL_EXCEPTIONS:
                logger.debug("metrics increment failed for embeddings_cache l3_read_error")
            self.stats['errors'] += 1
            return None

    def set(
        self, key: str, value: Any, ttl: Optional[int] = None, *, expires_at: float | None = None
    ) -> bool:
        """Set value in cache"""
        if not self.enabled or self.redis_client is None:
            return False
        if ttl is not None and ttl <= 0:
            return False

        full_key = f"{self.key_prefix}{key}"

        try:
            payload = pickle.dumps(value)
            now = time.time()
            lifetime = _lifetime(now, self.default_ttl if ttl is None else ttl, expires_at)
            if lifetime <= 0:
                return False
            data = f"emb1:{now + lifetime}:".encode("ascii") + payload
            encoded = base64.b64encode(data).decode("ascii") if getattr(self.redis_client, "_tldw_is_stub", False) else data
            with self._write_lock:
                self.redis_client.setex(full_key, math.ceil(lifetime), encoded)
                if self.max_entries is not None:
                    self._trim_writes(full_key)
            return True

        except _CACHE_NONCRITICAL_EXCEPTIONS as e:
            logger.error(f"Error writing to L3 cache: {e}")
            try:
                get_metrics_registry().increment(
                    "app_exception_events_total",
                    labels={"component": "embeddings_cache", "event": "l3_write_error"},
                )
            except _CACHE_NONCRITICAL_EXCEPTIONS:
                logger.debug("metrics increment failed for embeddings_cache l3_write_error")
            self.stats['errors'] += 1
            return False

    def _trim_writes(self, full_key: str) -> None:
        """Bound the policy namespace without scanning unrelated Redis keys."""
        client = self.redis_client
        limit = self.max_entries
        if client is None or limit is None:
            return
        index = f"{self.key_prefix}__writes"
        sequence = f"{self.key_prefix}__sequence"
        order = client.incr(sequence)
        client.zadd(index, {full_key: order})
        client.expire(sequence, self.default_ttl)
        client.expire(index, self.default_ttl)
        for old_key in client.zrange(index, 0, -limit - 1):
            client.delete(old_key)
            client.zrem(index, old_key)

    def clear(self):
        """Clear all cache entries with our prefix"""
        if not self.enabled or self.redis_client is None:
            return

        try:
            # Find all keys with our prefix
            pattern = f"{self.key_prefix}*"
            keys = self.redis_client.keys(pattern)

            if keys:
                self.redis_client.delete(*keys)
                logger.info(f"Cleared {len(keys)} entries from L3 cache")

        except _CACHE_NONCRITICAL_EXCEPTIONS as e:
            logger.error(f"Error clearing L3 cache: {e}")
            try:
                get_metrics_registry().increment(
                    "app_exception_events_total",
                    labels={"component": "embeddings_cache", "event": "l3_clear_error"},
                )
            except _CACHE_NONCRITICAL_EXCEPTIONS:
                logger.debug("metrics increment failed for embeddings_cache l3_clear_error")

    def get_stats(self) -> dict[str, Any]:
        """Get cache statistics"""
        hit_rate = (self.stats['hits'] /
                   (self.stats['hits'] + self.stats['misses']) * 100
                   if self.stats['hits'] + self.stats['misses'] > 0 else 0)

        stats = {
            'level': 'L3',
            'enabled': self.enabled,
            'hit_rate': f"{hit_rate:.1f}%",
            **self.stats
        }

        # Add Redis info if available
        if self.enabled and self.redis_client is not None:
            try:
                info = self.redis_client.info('memory')
                stats['memory_used_mb'] = info.get('used_memory', 0) / (1024 * 1024)
            except _CACHE_NONCRITICAL_EXCEPTIONS as e:
                logger.debug(f"Failed to fetch Redis memory info: error={e}")
                try:
                    get_metrics_registry().increment(
                        "app_warning_events_total",
                        labels={"component": "embeddings_cache", "event": "l3_info_failed"},
                    )
                except _CACHE_NONCRITICAL_EXCEPTIONS:
                    logger.debug("metrics increment failed for embeddings_cache l3_info_failed")

        return stats


class MultiTierCache:
    """
    Multi-tier cache orchestrator.
    Manages L1, L2, and L3 caches with automatic promotion/demotion.
    """

    def __init__(self, config: Optional[dict[str, Any]] = None):
        """
        Initialize multi-tier cache.

        Args:
            config: Configuration dictionary
        """
        config = config or {}

        self._ttl = config.get("ttl_seconds")
        limit = config.get("max_entries")

        # Initialize cache tiers
        self.l1 = L1MemoryCache(
            max_size_mb=config.get('l1_size_mb', 512),
            ttl_seconds=config.get('l1_ttl', self._ttl or 300),
            max_entries=limit,
        )

        self.l2 = L2DiskCache(
            cache_dir=config.get('l2_dir', './cache/l2'),
            max_size_gb=config.get('l2_size_gb', 10),
            ttl_seconds=config.get('l2_ttl', self._ttl or 3600),
            max_entries=limit,
        )

        self.l3 = L3RemoteCache(
            redis_host=config.get('redis_host', 'localhost'),
            redis_port=config.get('redis_port', 6379),
            ttl_seconds=config.get('l3_ttl', self._ttl or 7200),
            max_entries=limit,
            key_prefix=config.get("redis_prefix", "emb:"),
        )

        # Promotion thresholds
        self.l2_to_l1_threshold = config.get('l2_to_l1_threshold', 5)  # Access count
        self.l3_to_l2_threshold = config.get('l3_to_l2_threshold', 3)

        logger.info("Multi-tier cache initialized with L1, L2, and L3 tiers")
        self._sync_loop_warned = False

    async def _call_in_executor(self, func: Callable[..., Any], *args, **kwargs):
        """Run a blocking cache operation in the default executor."""
        loop = asyncio.get_running_loop()
        bound = functools.partial(func, *args, **kwargs)
        return await loop.run_in_executor(None, bound)

    async def get_async(self, key: str) -> Optional[Any]:
        """Async get from cache with automatic promotion"""
        # Try L1
        value = self.l1.get(key)
        if value is not None:
            return value

        hit = await self._call_in_executor(self.l2.get_entry, key)
        if hit is not None:
            if hit.access_count >= self.l2_to_l1_threshold:
                self.l1.set(key, hit.value, expires_at=hit.expires_at)
            return hit.value

        if self.l3.enabled:
            hit = await self._call_in_executor(self.l3.get_entry, key)
            if hit is not None:
                await self._call_in_executor(self.l2.set, key, hit.value, expires_at=hit.expires_at)
                self.l1.set(key, hit.value, expires_at=hit.expires_at)
                return hit.value

        return None

    def _get_sync(self, key: str) -> Optional[Any]:
        """Synchronous get for use inside a running loop (L1 only to avoid blocking)."""
        value = self.l1.get(key)
        if value is not None:
            return value
        return None

    def get(self, key: str) -> Optional[Any]:
        """Synchronous get from cache"""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            if not self._sync_loop_warned:
                self._sync_loop_warned = True
                logger.warning(
                    "MultiTierCache.get called from a running event loop; "
                    "returning L1-only. Use await get_async for L2/L3."
                )
            return self._get_sync(key)

        return asyncio.run(self.get_async(key))

    async def set_async(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        """Async set in cache"""
        if ttl is not None and ttl <= 0:
            return False
        duration = self._ttl if ttl is None else ttl
        started = time.time()
        deadline = None if duration is None else started + duration
        memory = self.l1.set(key, value, duration, expires_at=deadline)
        disk = await self._call_in_executor(self.l2.set, key, value, duration, expires_at=deadline)
        remote = self.l3.enabled and await self._call_in_executor(
            self.l3.set, key, value, duration, expires_at=deadline
        )
        if not (memory or disk or remote):
            return False
        # A successful replacement must not be shadowed by an older value in a
        # tier that could not admit the new size.
        if not memory:
            self.l1.discard_before(key, started)
        if not disk:
            await self._call_in_executor(self.l2.discard_before, key, started)
        return True

    def _set_sync(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        """Synchronous set for use inside a running loop (L1 only to avoid blocking)."""
        if ttl is not None and ttl <= 0:
            return False
        return self.l1.set(key, value, ttl)

    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> bool:
        """Synchronous set in cache"""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            if not self._sync_loop_warned:
                self._sync_loop_warned = True
                logger.warning(
                    "MultiTierCache.set called from a running event loop; "
                    "writing L1-only. Use await set_async for L2/L3."
                )
            return self._set_sync(key, value, ttl)

        return asyncio.run(self.set_async(key, value, ttl))

    def invalidate(self, key: str):
        """Invalidate entry across all tiers"""
        # Remove from L1
        with self.l1._lock:
            if key in self.l1.cache:
                self.l1._remove_entry(key)

        # Remove from L2
        self.l2.discard(key)

        # Remove from L3
        if self.l3.enabled and self.l3.redis_client is not None:
            full_key = f"{self.l3.key_prefix}{key}"
            try:
                self.l3.redis_client.delete(full_key)
            except _CACHE_NONCRITICAL_EXCEPTIONS as e:
                logger.debug(f"Failed to delete L3 cache key: key={full_key}, error={e}")
                try:
                    get_metrics_registry().increment(
                        "app_warning_events_total",
                        labels={"component": "embeddings_cache", "event": "l3_delete_failed"},
                    )
                except _CACHE_NONCRITICAL_EXCEPTIONS:
                    logger.debug("metrics increment failed for embeddings_cache l3_delete_failed")

    def clear_all(self):
        """Clear all cache tiers"""
        self.l1.clear()
        self.l2.clear()
        self.l3.clear()

    def get_statistics(self) -> dict[str, Any]:
        """Get statistics for all tiers"""
        disk = self.l2.get_stats()
        return {
            'l1': self.l1.get_stats(),
            'l2': disk,
            'l3': self.l3.get_stats(),
            'total_entries': (
                len(self.l1.cache) +
                disk['entries'] +
                (self.l3.redis_client.dbsize() if self.l3.enabled and self.l3.redis_client is not None else 0)
            )
        }


# Global multi-tier cache
_multi_tier_cache: Optional[MultiTierCache] = None


@functools.lru_cache(maxsize=4)
def _service_cache(directory: Path, ttl: int, maximum: int) -> MultiTierCache:
    """Share storage only between services with the same retention policy."""
    return MultiTierCache({
        "ttl_seconds": ttl,
        "max_entries": maximum,
        "l2_dir": directory / f"service-{ttl}-{maximum}",
        "redis_prefix": f"emb:service:{ttl}:{maximum}:",
    })


@overload
def get_multi_tier_cache(policy: None = None) -> MultiTierCache: ...


@overload
def get_multi_tier_cache(policy: Any) -> MultiTierCache | None: ...


def get_multi_tier_cache(policy: Any = None) -> MultiTierCache | None:
    """Skip disabled service tiers and retain the default cache for decorator callers."""
    if policy is not None:
        if not policy.enabled or policy.ttl_seconds <= 0 or policy.max_size <= 0:
            return None
        return _service_cache(Path.cwd() / "cache/l2", policy.ttl_seconds, policy.max_size)

    global _multi_tier_cache
    if _multi_tier_cache is None:
        _multi_tier_cache = MultiTierCache()
    return _multi_tier_cache


# Cache decorator for automatic caching
def cached(ttl: int = 300, cache_tier: str = "multi"):
    """
    Decorator for automatic caching of function results.

    Args:
        ttl: Time to live in seconds
        cache_tier: Which tier to use (l1, l2, l3, multi)
    """
    def decorator(func):
        cache = get_multi_tier_cache()

        if asyncio.iscoroutinefunction(func):
            async def async_wrapper(*args, **kwargs):
                # Create cache key from function name and arguments
                key = f"{func.__name__}:{str(args)}:{str(kwargs)}"

                # Try to get from cache
                if cache_tier == "multi":
                    value = await cache.get_async(key)
                else:
                    tier = getattr(cache, cache_tier.lower(), cache.l1)
                    value = tier.get(key)

                if value is not None:
                    return value

                # Compute value
                value = await func(*args, **kwargs)

                # Store in cache
                if cache_tier == "multi":
                    await cache.set_async(key, value, ttl)
                else:
                    tier = getattr(cache, cache_tier.lower(), cache.l1)
                    tier.set(key, value, ttl)

                return value
            return async_wrapper
        else:
            def sync_wrapper(*args, **kwargs):
                # Create cache key
                key = f"{func.__name__}:{str(args)}:{str(kwargs)}"

                # Try to get from cache
                if cache_tier == "multi":
                    value = cache.get(key)
                else:
                    tier = getattr(cache, cache_tier.lower(), cache.l1)
                    value = tier.get(key)

                if value is not None:
                    return value

                # Compute value
                value = func(*args, **kwargs)

                # Store in cache
                if cache_tier == "multi":
                    cache.set(key, value, ttl)
                else:
                    tier = getattr(cache, cache_tier.lower(), cache.l1)
                    tier.set(key, value, ttl)

                return value
            return sync_wrapper
    return decorator
