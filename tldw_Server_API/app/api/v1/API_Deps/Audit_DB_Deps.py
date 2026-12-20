"""
Manages user-specific audit service instances for dependency injection.
"""

import asyncio
import concurrent.futures
import contextlib
import threading
import time
import weakref
from collections import Counter, OrderedDict
from dataclasses import InitVar, dataclass, field
from typing import Any, Callable, Optional, Union

from fastapi import Depends, HTTPException, status
from loguru import logger

try:
    from cachetools import Cache, LRUCache

    _HAS_CACHETOOLS = True
except ImportError:
    _HAS_CACHETOOLS = False
    logger.warning(
        "cachetools not found. Using bounded fallback LRU. Install with: pip install cachetools"
    )

# Local Imports
from tldw_Server_API.app.core.Audit.storage_mode import audit_setting_bool, resolve_audit_storage_mode
from tldw_Server_API.app.core.Audit.unified_audit_service import (
    AuditShutdownError,
    UnifiedAuditService,
)
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.exceptions import (
    ServiceInitializationError,
    ServiceInitializationTimeoutError,
)
from tldw_Server_API.app.core.testing import is_test_context

#######################################################################################################################



@dataclass(frozen=True)
class AuditShutdownSummary:
    """Summarize how many audit services shutdown attempted, stopped, or failed."""

    requested: int = 0
    stopped: int = 0
    timeout_count: int = 0
    error_count: int = 0
    errors: tuple[str, ...] = ()


def _settings_int(
    key: str,
    default: int,
    *,
    min_value: Optional[int] = None,
    max_value: Optional[int] = None,
) -> int:
    """Coerce a potentially loosely-typed settings value to int with clamping."""
    raw = settings.get(key, default)
    try:
        if isinstance(raw, bool):
            raise TypeError("bool is not a valid int setting")
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        logger.warning(f"Invalid {key}={raw!r}; using default {default}")
        value = default
    if min_value is not None:
        value = max(min_value, value)
    if max_value is not None:
        value = min(max_value, value)
    return value


def _settings_float(
    key: str,
    default: float,
    *,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
) -> float:
    """Coerce a potentially loosely-typed settings value to float with clamping."""
    raw = settings.get(key, default)
    try:
        if isinstance(raw, bool):
            raise TypeError("bool is not a valid float setting")
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        logger.warning(f"Invalid {key}={raw!r}; using default {default}")
        value = default
    if min_value is not None:
        value = max(min_value, value)
    if max_value is not None:
        value = min(max_value, value)
    return value


def _settings_bool(key: str, default: bool) -> bool:
    return audit_setting_bool(settings, key, default)


def _resolve_audit_storage_mode() -> str:
    return resolve_audit_storage_mode(settings)


def _shared_audit_db_path() -> str:
    """Resolve shared audit DB path from settings."""
    return str(DatabasePaths.get_shared_audit_db_path())


def _shutdown_cache_keys(user_id: Optional[Union[int, str]]) -> list[Optional[Union[int, str]]]:
    if _resolve_audit_storage_mode() == "shared":
        return [None]
    return [user_id]


def _finalize_shutdown_summary(
    *,
    summary: AuditShutdownSummary,
    raise_on_error: bool,
    message: str,
    first_exception: BaseException | None,
) -> AuditShutdownSummary:
    if raise_on_error and (summary.timeout_count or summary.error_count):
        raise AuditShutdownError(f"{message}: {summary}") from first_exception
    return summary


async def _stop_audit_service_instance(
    service: UnifiedAuditService,
    *,
    label: str,
    timeout_s: Optional[float] = None,
) -> tuple[bool, bool, Optional[str], Optional[BaseException]]:
    owner_loop = getattr(service, "owner_loop", None)
    future: concurrent.futures.Future[Any] | None = None
    if owner_loop:
        try:
            if owner_loop.is_closed():
                owner_loop = None
            elif not owner_loop.is_running():
                logger.warning(
                    f"Audit service owner loop not running; forcing shutdown on current loop ({label})"
                )
                owner_loop = None
        except (AttributeError, RuntimeError):
            owner_loop = None

    try:
        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None

        if owner_loop and current_loop is not owner_loop:
            future = asyncio.run_coroutine_threadsafe(service.stop(), owner_loop)
            awaitable = asyncio.wrap_future(future)
        else:
            awaitable = service.stop()

        if timeout_s is not None and timeout_s > 0:
            await asyncio.wait_for(awaitable, timeout=timeout_s)
        else:
            await awaitable
        return True, False, None, None
    except asyncio.TimeoutError as exc:
        if future is not None:
            with contextlib.suppress(Exception):
                future.cancel()
        timeout_label = (
            f"Audit service shutdown timed out after {timeout_s:.2f}s ({label})"
            if timeout_s is not None
            else f"Audit service shutdown timed out ({label})"
        )
        logger.error(timeout_label)
        return False, True, timeout_label, exc
    except Exception as exc:
        logger.error(
            "Error shutting down audit service ({}): {}",
            label,
            type(exc).__name__,
            exc_info=True,
        )
        return False, False, f"{type(exc).__name__}: {exc}", exc


def _mark_service_used(service: UnifiedAuditService) -> None:
    try:
        service._last_used_ts = time.monotonic()  # type: ignore[attr-defined]
    except (AttributeError, RuntimeError, TypeError):
        logger.debug("Failed to mark service used timestamp")


def _schedule_service_stop(user_id: Optional[Union[int, str]], service: UnifiedAuditService, reason: str) -> None:
    """Schedule graceful shutdown of an audit service instance."""
    if service is None:
        return

    if getattr(service, "_tldw_stop_scheduled", False):
        return

    service._tldw_stop_scheduled = True  # type: ignore[attr-defined]
    evicted_at = time.monotonic()
    try:
        service._tldw_evicted_at = evicted_at  # type: ignore[attr-defined]
    except (AttributeError, RuntimeError, TypeError) as exc:
        logger.debug("Failed to set eviction timestamp for user {}: {}", user_id, exc)
    service_key = id(service)

    with _services_stopping_lock:
        if service_key in _services_stopping:
            return
        _services_stopping.add(service_key)

    def _clear_stopping_flag():
        """Clear the stopping flag after service is stopped."""
        with _services_stopping_lock:
            _services_stopping.discard(service_key)
        try:
            service._tldw_stop_scheduled = False  # type: ignore[attr-defined]
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed to clear stop-scheduled flag on audit service: {}", exc)

    async def _stop():
        try:
            eviction_deadline = time.monotonic() + EVICTION_MAX_WAIT_SECONDS
            while True:
                if time.monotonic() >= eviction_deadline:
                    logger.warning(
                        "Audit service for user {} eviction wait exceeded ({}s); forcing stop.",
                        user_id,
                        EVICTION_MAX_WAIT_SECONDS,
                    )
                    break
                if EVICTION_GRACE_SECONDS > 0:
                    remaining = eviction_deadline - time.monotonic()
                    await asyncio.sleep(min(EVICTION_GRACE_SECONDS, max(0.0, remaining)))
                else:
                    # Yield control to avoid a tight loop if grace is disabled.
                    await asyncio.sleep(0)
                last_used = getattr(service, "_last_used_ts", None)
                evicted_ts = getattr(service, "_tldw_evicted_at", None)
                if (
                    last_used is not None
                    and evicted_ts is not None
                    and last_used > evicted_ts
                ):
                    try:
                        service._tldw_evicted_at = last_used  # type: ignore[attr-defined]
                    except (AttributeError, RuntimeError, TypeError) as exc:
                        logger.debug(
                            "Failed to update eviction timestamp for user {}: {}",
                            user_id,
                            exc,
                        )
                    if time.monotonic() >= eviction_deadline:
                        logger.warning(
                            "Audit service for user {} eviction wait exceeded ({}s); forcing stop.",
                            user_id,
                            EVICTION_MAX_WAIT_SECONDS,
                        )
                        break
                    logger.debug(
                        "Audit service for user {} reused after eviction; delaying stop.",
                        user_id,
                    )
                    continue
                break
            await service.stop()
            logger.info(f"Audit service for user {user_id} stopped ({reason}).")
        except (LookupError, OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.error(
                f"Failed to stop audit service for user {user_id} ({reason}): {exc}",
                exc_info=True,
            )
        finally:
            _clear_stopping_flag()

    owner_loop = getattr(service, "owner_loop", None)
    if owner_loop:
        try:
            if owner_loop.is_closed():
                owner_loop = None
            elif not owner_loop.is_running():
                logger.warning(
                    "Audit service owner loop not running; shutting down on current loop."
                )
                owner_loop = None
        except (AttributeError, RuntimeError):
            owner_loop = None

    try:
        current_loop = asyncio.get_running_loop()
    except RuntimeError:
        current_loop = None

    def _run():
        try:
            asyncio.run(_stop())
        except (LookupError, OSError, RuntimeError, TypeError, ValueError) as e:
            logger.error(
                f"Audit service stop failed for user {user_id} in fallback thread: {type(e).__name__}: {e}"
            )

    if owner_loop and owner_loop is not current_loop:
        try:
            future = asyncio.run_coroutine_threadsafe(_stop(), owner_loop)
        except RuntimeError:
            # Owner loop closed between our check and the submission; fall through
            # to the current-loop or thread-based fallback below.
            pass
        else:
            _track_scheduled_stop_future(future)

            def _log_result(fut):
                exc = fut.exception()
                if exc:
                    logger.error(
                        f"Failed to stop audit service for user {user_id} ({reason}): {exc}",
                        exc_info=True,
                    )

            future.add_done_callback(_log_result)
            return

    if current_loop:
        # In test contexts, avoid leaving background stop tasks pending on loop shutdown.
        if is_test_context():
            threading.Thread(target=_run, name=f"audit-stop-{user_id}", daemon=True).start()
            return
        task = current_loop.create_task(_stop())
        _track_scheduled_stop_future(task)
        return

    threading.Thread(target=_run, name=f"audit-stop-{user_id}", daemon=True).start()


_services_stopping: set[int] = set()
_services_stopping_lock = threading.Lock()  # Protects _services_stopping service-id set
_scheduled_stop_futures: set[Union[concurrent.futures.Future[Any], asyncio.Task[Any]]] = set()
_scheduled_stop_lock = threading.Lock()


def _track_scheduled_stop_future(future: Union[concurrent.futures.Future[Any], asyncio.Task[Any]]) -> None:
    """Track a cross-loop audit stop future or same-loop task until completion."""
    with _scheduled_stop_lock:
        _scheduled_stop_futures.add(future)

    def _cleanup(done_future: Union[concurrent.futures.Future[Any], asyncio.Task[Any]]) -> None:
        with _scheduled_stop_lock:
            _scheduled_stop_futures.discard(done_future)

    future.add_done_callback(_cleanup)


async def _drain_scheduled_audit_stops(timeout: Optional[float] = None) -> None:
    """Wait for any tracked cross-loop audit stop futures to finish."""
    with _scheduled_stop_lock:
        pending = [future for future in _scheduled_stop_futures if not future.done()]

    if not pending:
        return

    # asyncio.Task instances are already asyncio futures; concurrent.futures.Future
    # instances need wrapping so they can be awaited on this event loop.
    awaitables = []
    for future in pending:
        if isinstance(future, asyncio.Task):
            awaitables.append(future)
        else:
            awaitables.append(asyncio.wrap_future(future))

    waiter = asyncio.gather(*awaitables, return_exceptions=True)
    if timeout is None or timeout <= 0:
        await waiter
    else:
        await asyncio.wait_for(waiter, timeout=timeout)


def _handle_cache_eviction(user_id: Optional[Union[int, str]], service: UnifiedAuditService, reason: str) -> None:
    """Handle cache eviction/removal by scheduling a stop unless manually managed."""
    if service is None:
        return
    logger.debug(f"Evicting audit service for user {user_id} ({reason}).")
    _schedule_service_stop(user_id, service, reason)


class _SmallLRUCache:
    """Minimal LRU cache with eviction callback."""

    def __init__(
        self,
        maxsize: int,
        on_evict: Callable[[Optional[Union[int, str]], UnifiedAuditService, str], None],
    ):
        self.maxsize = maxsize
        self._on_evict = on_evict
        self._data: OrderedDict[Optional[Union[int, str]], UnifiedAuditService] = OrderedDict()

    def get(self, key: Optional[Union[int, str]]) -> Optional[UnifiedAuditService]:
        if key in self._data:
            self._data.move_to_end(key)
            return self._data[key]
        return None

    def __setitem__(self, key: Optional[Union[int, str]], value: UnifiedAuditService) -> None:
        self._data[key] = value
        self._data.move_to_end(key)
        while len(self._data) > self.maxsize:
            evicted_key, evicted_value = self._data.popitem(last=False)
            self._on_evict(evicted_key, evicted_value, "capacity")

    def pop(
        self,
        key: Optional[Union[int, str]],
        default: Optional[UnifiedAuditService] = None,
    ) -> Optional[UnifiedAuditService]:
        if key in self._data:
            value = self._data.pop(key)
            self._on_evict(key, value, "removed")
            return value
        return default

    def pop_no_callback(
        self,
        key: Optional[Union[int, str]],
        default: Optional[UnifiedAuditService] = None,
    ) -> Optional[UnifiedAuditService]:
        """Pop without triggering eviction callback (for manual shutdown)."""
        return self._data.pop(key, default)

    def keys(self):
        return list(self._data.keys())


if _HAS_CACHETOOLS:

    class _EvictingLRUCache(LRUCache):
        """LRUCache variant that fires a callback whenever items are removed."""

        _MISSING = object()

        def __init__(
            self,
            maxsize: int,
            on_evict: Callable[[Optional[Union[int, str]], UnifiedAuditService, str], None],
        ):
            super().__init__(maxsize=maxsize)
            self._on_evict = on_evict

        def popitem(self):
            key, value = super().popitem()
            self._on_evict(key, value, "capacity")
            return key, value

        def __delitem__(self, key):
            value = self[key]
            super().__delitem__(key)
            self._on_evict(key, value, "removed")

        def pop(self, key, default=_MISSING):
            if key in self:
                value = Cache.pop(self, key)
                self._on_evict(key, value, "removed")
                return value
            if default is self._MISSING:
                raise KeyError(key)
            return default

        def pop_no_callback(self, key, default=None):
            """Pop without triggering eviction callback (for manual shutdown)."""
            if key in self:
                # Cache.pop dispatches back through our eviction hook.
                value = self[key]
                super().__delitem__(key)
                return value
            return default


# --- Configuration ---
MAX_CACHED_AUDIT_INSTANCES = _settings_int("MAX_CACHED_AUDIT_INSTANCES", 20, min_value=1, max_value=1000)
EVICTION_GRACE_SECONDS = _settings_float(
    "AUDIT_EVICTION_GRACE_SECONDS",
    2.0,
    min_value=0.0,
    max_value=300.0,
)
EVICTION_MAX_WAIT_SECONDS = _settings_float(
    "AUDIT_EVICTION_MAX_WAIT_SECONDS",
    max(EVICTION_GRACE_SECONDS * 5.0, 10.0),
    min_value=1.0,
    max_value=600.0,
)

_CACHE_IMPL = "cachetools.LRUCache" if _HAS_CACHETOOLS else "_SmallLRUCache"
logger.info(
    f"Using {_CACHE_IMPL} for audit service instances (maxsize={MAX_CACHED_AUDIT_INSTANCES})."
)


def _build_cache() -> Any:
    """Construct a cache instance for a single event loop."""
    if _HAS_CACHETOOLS:
        return _EvictingLRUCache(
            maxsize=MAX_CACHED_AUDIT_INSTANCES,
            on_evict=_handle_cache_eviction,
        )
    return _SmallLRUCache(
        MAX_CACHED_AUDIT_INSTANCES,
        on_evict=_handle_cache_eviction,
    )


_CacheKey = Optional[Union[int, str]]


@dataclass
class _Initialization:
    """One owner-loop construction and its cross-loop cleanup completion signal."""

    task: asyncio.Task[UnifiedAuditService]
    finished: concurrent.futures.Future[None] = field(default_factory=concurrent.futures.Future)
    shutdown: bool = False
    timed_out: bool = False
    cleanup: asyncio.Task[None] | None = None

    def cancel(self) -> None:
        """Request cancellation only once, so a second shutdown cannot interrupt stop()."""
        if not self.task.done() and not self.task.cancelling() and self.cleanup is None:
            self.task.cancel()


@dataclass
class _LoopState:
    """Keep idle state from retaining the weak registry key."""

    cache: Any
    loop: InitVar[asyncio.AbstractEventLoop]
    loop_ref: weakref.ReferenceType[asyncio.AbstractEventLoop] = field(init=False)
    initializing_users: dict[_CacheKey, _Initialization] = field(default_factory=dict)
    initializing_events: dict[_CacheKey, asyncio.Event] = field(default_factory=dict)

    def __post_init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop_ref = weakref.ref(loop)


# Registry lookup, reservation, publication and shutdown removal must be atomic
# across loops. Never hold this lock across an await.
_STATE_LOCK = threading.RLock()
_STATE_BY_LOOP: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, _LoopState]" = weakref.WeakKeyDictionary()
_GLOBAL_AUDIT_SHUTDOWN_COUNT = 0
_SHUTTING_DOWN_KEYS: Counter[_CacheKey] = Counter()


def _retire_if_empty(state: _LoopState) -> None:
    """Remove only this exact registration while holding _STATE_LOCK."""
    if state.initializing_users or state.initializing_events or state.cache.keys():
        return
    loop = state.loop_ref()
    if loop is not None and _STATE_BY_LOOP.get(loop) is state:
        del _STATE_BY_LOOP[loop]


def _state_for_loop() -> _LoopState:
    """Return (or create) per-loop state for audit services."""
    loop = asyncio.get_running_loop()
    with _STATE_LOCK:
        state = _STATE_BY_LOOP.get(loop)
        if state is None:
            state = _LoopState(loop=loop, cache=_build_cache())
            _STATE_BY_LOOP[loop] = state
        return state


def _all_loop_states() -> list[_LoopState]:
    """Snapshot all known loop states."""
    with _STATE_LOCK:
        return list(_STATE_BY_LOOP.values())


def _signal_initializing_event(state: _LoopState, event: asyncio.Event) -> None:
    """Wake audit initialization waiters on the event loop that owns the event."""
    owner_loop = state.loop_ref()
    if owner_loop is None:
        return

    try:
        current_loop = asyncio.get_running_loop()
    except RuntimeError:
        current_loop = None

    if owner_loop is current_loop:
        event.set()
        return

    try:
        if owner_loop.is_closed():
            logger.debug("Skipping audit init waiter wake-up because owner loop is closed.")
            return
        owner_loop.call_soon_threadsafe(event.set)
    except RuntimeError as exc:
        logger.debug("Failed to signal audit init waiter on owner loop: {}", exc)


def _check_admission(key: _CacheKey) -> None:
    """Reject requests racing a shutdown, including on a newly created loop."""
    if _GLOBAL_AUDIT_SHUTDOWN_COUNT:
        raise ServiceInitializationError(f"Audit service initialization aborted during global shutdown for user {key}")
    if _SHUTTING_DOWN_KEYS[key]:
        raise ServiceInitializationError(f"Audit service initialization aborted during shutdown for user {key}")


async def _initialize_service(service: UnifiedAuditService) -> None:
    """Own the partial service until initialization succeeds."""
    try:
        await service.initialize()
    except BaseException:
        # A timeout or shutdown may arrive while handling an earlier failure.
        cleanup = asyncio.create_task(_stop_audit_service_instance(service, label="incomplete initialization"))
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            await cleanup
            raise
        raise


async def _create_audit_service_for_user(user_id: Union[int, str]) -> UnifiedAuditService:
    """
    Create a new audit service instance for a specific user.

    Args:
        user_id: The user's ID

    Returns:
        Initialized UnifiedAuditService instance
    """
    storage_mode = _resolve_audit_storage_mode()
    if storage_mode == "shared":
        db_path = _shared_audit_db_path()
        logger.info(f"Creating shared audit service for user {user_id} at path: {db_path}")
    else:
        db_path = DatabasePaths.get_audit_db_path(user_id)
        logger.info(f"Creating audit service for user {user_id} at path: {db_path}")

    # Create the service with user-specific database
    service = UnifiedAuditService(
        db_path=str(db_path),
        storage_mode=storage_mode,
        retention_days=_settings_int("AUDIT_RETENTION_DAYS", 30, min_value=1, max_value=3650),
        enable_pii_detection=_settings_bool("AUDIT_ENABLE_PII_DETECTION", True),
        enable_risk_scoring=_settings_bool("AUDIT_ENABLE_RISK_SCORING", True),
        buffer_size=_settings_int("AUDIT_BUFFER_SIZE", 100, min_value=1, max_value=100000),
        flush_interval=_settings_float("AUDIT_FLUSH_INTERVAL", 5.0, min_value=0.1, max_value=3600.0),
    )

    # Initialize the service (creates database, starts background tasks)
    await _initialize_service(service)

    logger.info(f"Audit service initialized successfully for user {user_id}")
    return service


async def _create_default_audit_service() -> UnifiedAuditService:
    """Create a shared default audit service (no user-specific DB path)."""
    storage_mode = _resolve_audit_storage_mode()
    db_path: Optional[str]
    if storage_mode == "shared":
        db_path = _shared_audit_db_path()
        logger.info(f"Creating shared default audit service at path: {db_path}")
    else:
        db_path = None
        logger.info("Creating default audit service.")
    service = UnifiedAuditService(
        db_path=db_path,
        storage_mode=storage_mode,
        retention_days=_settings_int("AUDIT_RETENTION_DAYS", 30, min_value=1, max_value=3650),
        enable_pii_detection=_settings_bool("AUDIT_ENABLE_PII_DETECTION", True),
        enable_risk_scoring=_settings_bool("AUDIT_ENABLE_RISK_SCORING", True),
        buffer_size=_settings_int("AUDIT_BUFFER_SIZE", 100, min_value=1, max_value=100000),
        flush_interval=_settings_float("AUDIT_FLUSH_INTERVAL", 5.0, min_value=0.1, max_value=3600.0),
    )
    await _initialize_service(service)
    logger.info("Default audit service initialized successfully.")
    return service


def _finish_initialization(state: _LoopState, key: _CacheKey) -> None:
    """Release the reservation only after publication or disposal."""
    with _STATE_LOCK:
        pending = state.initializing_users.pop(key, None)
        event = state.initializing_events.pop(key, None)
        if event:
            _signal_initializing_event(state, event)
        _retire_if_empty(state)
        if pending is not None and not pending.finished.done():
            pending.finished.set_result(None)


async def _discard_initialization(state: _LoopState, key: _CacheKey, pending: _Initialization) -> None:
    """Keep ownership of a late result even when the requesting task has gone away."""
    try:
        try:
            service = await pending.task
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.warning("Discarded audit initialization failed ({})", type(exc).__name__)
            return
        await _stop_audit_service_instance(service, label="unpublished initialization")
    finally:
        _finish_initialization(state, key)


async def _get_or_create_audit_service_for_key(user_id: _CacheKey) -> UnifiedAuditService:
    """Share one initialization per loop/key with one deadline per requesting task."""
    key = None if _resolve_audit_storage_mode() == "shared" else user_id
    loop = asyncio.get_running_loop()
    deadline = None
    timeout_message = f"Timeout waiting for audit service initialization for user {user_id}"
    shutdown_message = f"Audit service initialization aborted during shutdown for user {user_id}"

    while True:
        with _STATE_LOCK:
            _check_admission(key)
            state = _state_for_loop()
            cached_service: UnifiedAuditService | None = state.cache.get(key)
            if cached_service is not None:
                _mark_service_used(cached_service)
                return cached_service
            if deadline is None:
                deadline = loop.time() + _settings_float(
                    "AUDIT_INIT_TIMEOUT_SECONDS", 30.0, min_value=0.1, max_value=300.0
                )
            pending = state.initializing_users.get(key)
            if pending is None:
                create = _create_default_audit_service() if key is None else _create_audit_service_for_user(key)
                pending = _Initialization(loop.create_task(create))
                state.initializing_users[key] = pending
                break
            if pending.shutdown:
                raise ServiceInitializationError(shutdown_message)
            # A fresh retry may wait for disposal. Existing waiters share the winner's failure.
            retry = pending.timed_out
            event = state.initializing_events.setdefault(key, asyncio.Event())
        try:
            async with asyncio.timeout_at(deadline):
                await event.wait()
        except TimeoutError as exc:
            raise ServiceInitializationTimeoutError(timeout_message) from exc
        if pending.shutdown:
            raise ServiceInitializationError(shutdown_message)
        if (pending.timed_out and not retry) or loop.time() >= deadline:
            raise ServiceInitializationTimeoutError(timeout_message)

    published = False
    try:
        # wait_for would wait indefinitely for a factory that delays cancellation.
        done, _ = await asyncio.wait({pending.task}, timeout=deadline - loop.time())
        with _STATE_LOCK:
            if pending.shutdown:
                raise ServiceInitializationError(shutdown_message)
            _check_admission(key)
            if not done or loop.time() >= deadline:
                pending.timed_out = True
                timeout_event = state.initializing_events.pop(key, None)
                if timeout_event is not None:
                    _signal_initializing_event(state, timeout_event)
                raise ServiceInitializationTimeoutError(timeout_message)
            service = pending.task.result()
            state.cache[key] = service
            published = True
            _mark_service_used(service)
            return service
    except Exception as exc:
        logger.error("Failed to initialize audit service for user {} ({})", user_id, type(exc).__name__)
        raise
    finally:
        task = pending.task
        if published or (task.done() and (task.cancelled() or task.exception() is not None)):
            _finish_initialization(state, key)
        else:
            pending.cancel()
            pending.cleanup = loop.create_task(_discard_initialization(state, key, pending))


async def get_or_create_audit_service_for_user_id(user_id: int) -> UnifiedAuditService:
    """Get (or create) a cached UnifiedAuditService for a concrete user_id.

    This is the core implementation behind the FastAPI dependency
    `get_audit_service_for_user`, but is also usable from non-DI code paths
    where you already have a user id (e.g., post-authentication flows).
    """
    if not isinstance(user_id, int):
        raise TypeError("user_id must be an int")
    return await _get_or_create_audit_service_for_key(user_id)


async def get_or_create_default_audit_service() -> UnifiedAuditService:
    """Return a shared default audit service (used when no user_id is available)."""
    return await _get_or_create_audit_service_for_key(None)


async def get_or_create_audit_service_for_user_id_optional(
    user_id: Optional[Union[int, str]]
) -> UnifiedAuditService:
    """Get an audit service for a user id or fall back to the default service."""
    storage_mode = _resolve_audit_storage_mode()
    if storage_mode == "shared":
        # Shared mode uses a single DB; accept any user_id (including non-numeric).
        return await get_or_create_default_audit_service()
    if user_id is None:
        return await get_or_create_default_audit_service()
    try:
        if isinstance(user_id, bool):
            raise TypeError("bool is not a valid user id")
        uid_int = int(user_id)
    except (TypeError, ValueError):
        raw_id = str(user_id).strip().lower()
        if raw_id in {"system", "unidentified_user"}:
            logger.warning("Non-numeric system user_id {!r}; routing to default audit service.", user_id)
            return await get_or_create_default_audit_service()
        if is_test_context():
            # In tests we allow non-numeric ids to map to per-user storage paths.
            return await _get_or_create_audit_service_for_key(str(user_id))
        msg = f"Invalid non-numeric user_id {user_id!r} for audit service"
        logger.error(msg)
        raise ServiceInitializationError(msg) from None
    return await get_or_create_audit_service_for_user_id(uid_int)

# --- Main Dependency Function ---

async def get_audit_service_for_user(
    current_user: User = Depends(get_request_user)
) -> UnifiedAuditService:
    """
    FastAPI dependency to get the UnifiedAuditService instance for the identified user.

    Handles caching, initialization, and lifecycle management.
    Uses configuration values from the 'settings' dictionary.

    Args:
        current_user: The User object provided by `get_request_user`.

    Returns:
        A UnifiedAuditService instance for the user.

    Raises:
        HTTPException: If the service cannot be initialized.
    """
    if current_user is None:
        logger.error("get_audit_service_for_user called without a valid User object.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="User identification failed for audit service.",
        )

    try:
        raw_id: Optional[Union[int, str]] = getattr(current_user, "id_int", None)
        if raw_id is None:
            raw_id = getattr(current_user, "id", None)
        return await get_or_create_audit_service_for_user_id_optional(raw_id)
    except Exception as e:
        logger.error(
            "Failed to initialize audit service for user {}: {}",
            getattr(current_user, "id", None),
            e,
            exc_info=True,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not initialize audit service.",
        ) from e

# --- Cleanup Functions ---


def _take_for_shutdown(
    states: list[_LoopState], keys: list[_CacheKey] | None = None
) -> tuple[list[UnifiedAuditService], list[concurrent.futures.Future[None]]]:
    """Detach cached services and revoke publication rights in one critical section."""
    services = []
    completions = []
    for state in states:
        selected = (
            keys
            if keys is not None
            else (set(state.cache.keys()) | set(state.initializing_users) | set(state.initializing_events))
        )
        for key in selected:
            pending = state.initializing_users.get(key)
            if pending is not None:
                pending.shutdown = True
                owner_loop = pending.task.get_loop()
                scheduled = False
                if not owner_loop.is_closed():
                    try:
                        owner_loop.call_soon_threadsafe(pending.cancel)
                        scheduled = True
                    except RuntimeError:
                        scheduled = False
                if scheduled:
                    completions.append(pending.finished)
                else:
                    state.initializing_users.pop(key, None)
                    if pending.task.done() and not pending.task.cancelled():
                        try:
                            if pending.task.exception() is None:
                                recovered = pending.task.result()
                                if recovered is not None:
                                    services.append(recovered)
                        except BaseException:
                            pass
                    if not pending.finished.done():
                        pending.finished.set_result(None)
            event = state.initializing_events.pop(key, None)
            if event is not None:
                _signal_initializing_event(state, event)
            pop = getattr(state.cache, "pop_no_callback", state.cache.pop)
            service = pop(key, None)
            if service is not None:
                services.append(service)
    return services, completions


async def _drain_initializations(completions: list[concurrent.futures.Future[None]], timeout: float) -> None:
    """Bound shutdown without cancelling owner-loop cleanup on timeout."""
    if completions:
        _, pending = await asyncio.wait([asyncio.wrap_future(f) for f in completions], timeout=timeout or None)
        if pending:
            raise TimeoutError("Audit initialization cleanup timed out")


async def shutdown_user_audit_service(user_id: int) -> AuditShutdownSummary:
    """Stop cached and initializing audit services for a specific user."""
    errors: list[str] = []
    stopped = 0
    timeouts = 0
    keys = _shutdown_cache_keys(user_id)
    states = []
    try:
        with _STATE_LOCK:
            _SHUTTING_DOWN_KEYS.update(keys)
            states = _all_loop_states()
            services, completions = _take_for_shutdown(states, keys)
        for service in services:
            stopped_ok, _, error_message, _exc = await _stop_audit_service_instance(service, label=f"user {user_id}")
            if stopped_ok:
                stopped += 1
            elif error_message:
                errors.append(error_message)
        if completions:
            timeout = _settings_float("AUDIT_SHUTDOWN_TIMEOUT_SECONDS", 10.0, min_value=0.0, max_value=300.0)
            try:
                await _drain_initializations(completions, timeout)
            except TimeoutError as exc:
                timeouts += 1
                errors.append(str(exc))
        return AuditShutdownSummary(
            requested=len(services),
            stopped=stopped,
            timeout_count=timeouts,
            error_count=len(errors) - timeouts,
            errors=tuple(errors),
        )
    finally:
        with _STATE_LOCK:
            for key in keys:
                _SHUTTING_DOWN_KEYS[key] -= 1
                if not _SHUTTING_DOWN_KEYS[key]:
                    del _SHUTTING_DOWN_KEYS[key]
            for state in states:
                _retire_if_empty(state)


async def shutdown_all_audit_services(*, raise_on_error: bool = True) -> AuditShutdownSummary:
    """
    Shutdown all cached audit service instances.
    Useful for application shutdown.
    """
    shutdown_timeout_s = 0.0
    timeout_count = 0
    error_count = 0
    stopped_count = 0
    errors: list[str] = []
    first_exception: BaseException | None = None

    global _GLOBAL_AUDIT_SHUTDOWN_COUNT
    states = []
    try:
        with _STATE_LOCK:
            _GLOBAL_AUDIT_SHUTDOWN_COUNT += 1
            states = _all_loop_states()
            services, completions = _take_for_shutdown(states)
        total_instances = len(services)
        logger.info(f"Shutting down audit services for {total_instances} instances...")

        def _service_label(service: UnifiedAuditService) -> str:
            storage_mode = getattr(service, "storage_mode", None)
            return f"id={id(service)} storage_mode={storage_mode}"

        with _scheduled_stop_lock:
            stops_pending = any(not future.done() for future in _scheduled_stop_futures)
        # Settings load only when something waits on the timeout: test teardowns run an empty shutdown
        # while a test's config-loader stub is still patched in (TASK-13400).
        if services or stops_pending or completions:
            shutdown_timeout_s = _settings_float("AUDIT_SHUTDOWN_TIMEOUT_SECONDS", 10.0, min_value=0.0, max_value=300.0)
        if services:
            stop_tasks = [
                asyncio.create_task(
                    _stop_audit_service_instance(
                        service,
                        label=_service_label(service),
                        timeout_s=shutdown_timeout_s if shutdown_timeout_s > 0 else None,
                    )
                )
                for service in services
            ]
            stop_results = await asyncio.gather(*stop_tasks)
            for stopped_ok, timeout_hit, error_message, exc in stop_results:
                if stopped_ok:
                    stopped_count += 1
                elif timeout_hit:
                    timeout_count += 1
                    if error_message:
                        errors.append(error_message)
                    if first_exception is None:
                        first_exception = exc
                else:
                    error_count += 1
                    if error_message:
                        errors.append(error_message)
                    if first_exception is None:
                        first_exception = exc

        try:
            await _drain_initializations(completions, shutdown_timeout_s)
        except TimeoutError as exc:
            timeout_count += 1
            errors.append(str(exc))
            if first_exception is None:
                first_exception = exc

        try:
            if services or stops_pending:
                await _drain_scheduled_audit_stops(timeout=shutdown_timeout_s if shutdown_timeout_s > 0 else None)
        except asyncio.TimeoutError as exc:
            timeout_count += 1
            drain_message = f"TimeoutError: scheduled audit stop drain timed out after {shutdown_timeout_s:.2f}s"
            errors.append(drain_message)
            if first_exception is None:
                first_exception = exc
            logger.error(f"Scheduled audit stop drain timed out after {shutdown_timeout_s:.2f}s")

        summary = AuditShutdownSummary(
            requested=total_instances,
            stopped=stopped_count,
            timeout_count=timeout_count,
            error_count=error_count,
            errors=tuple(errors),
        )

        if timeout_count or error_count:
            logger.warning(
                f"Audit services shutdown completed with issues (timeouts={timeout_count}, errors={error_count})."
            )
        else:
            logger.info("All audit services shut down successfully.")

        return _finalize_shutdown_summary(
            summary=summary,
            raise_on_error=raise_on_error,
            message="Audit services shutdown completed with issues",
            first_exception=first_exception,
        )
    finally:
        with _STATE_LOCK:
            for state in states:
                _retire_if_empty(state)
            _GLOBAL_AUDIT_SHUTDOWN_COUNT -= 1


# Example of how to register for shutdown event in FastAPI:
# from fastapi import FastAPI
# app = FastAPI()
# @app.on_event("shutdown")
# async def shutdown_event():
#     await shutdown_all_audit_services()

#
# End of Audit_DB_Deps.py
########################################################################################################################
