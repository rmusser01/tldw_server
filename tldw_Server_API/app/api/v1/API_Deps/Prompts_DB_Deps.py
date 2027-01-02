# tldw_Server_API/app/api/v1/API_Deps/Prompts_DB_Deps.py
#
# Imports
import asyncio
import sqlite3
import uuid as _uuid
from collections.abc import Callable
from pathlib import Path
from typing import Optional

from cachetools import LRUCache  # Assuming cachetools is available

#
# Third-party imports
from fastapi import Depends, HTTPException, Request, status
from loguru import logger

from tldw_Server_API.app.api.v1.utils.http_errors import map_db_error_to_http
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Prompt_Management.Prompts_Interop import (
    ConflictError,
    DatabaseError,
    InputError,
    PromptsDatabase,
    SchemaError,
)
from tldw_Server_API.app.core.testing import is_test_mode

#
# Local Imports

#
########################################################################################################################
#
# Functions:

# Back-compat for tests that patch this module-level path.
try:
    MAIN_USER_DATA_BASE_DIR = DatabasePaths.get_user_db_base_dir()
except (OSError, ValueError, RuntimeError):
    MAIN_USER_DATA_BASE_DIR = None

# --- Configuration ---
SERVER_CLIENT_ID = settings.get("SERVER_CLIENT_ID")
if not SERVER_CLIENT_ID:
    SERVER_CLIENT_ID = "default_server_client_id_prompts"  # Unique default
    logger.warning(f"SERVER_CLIENT_ID not set for prompts, using placeholder: {SERVER_CLIENT_ID}")

# --- Per-user prompt library cache ---
MAX_CACHED_PROMPTS_DB_INSTANCES = settings.get("MAX_CACHED_PROMPTS_DB_INSTANCES", 20)
# These mappings are owned by the event loop. Only published instances enter the
# bounded LRU. One independent task owns each construction through publication.
_initializations: dict[tuple[int, str], asyncio.Task[None]] = {}
_readers: dict[int, tuple[PromptsDatabase, set[asyncio.Event]]] = {}
_deferred_retirements: dict[int, tuple[tuple[int, str], PromptsDatabase, str]] = {}
_fallback_close_tasks: set[asyncio.Task[None]] = set()
_active_retirement_tasks: set[asyncio.Task[None]] = set()
_closing_depth = 0
_CLOSE_ERRORS = (DatabaseError, sqlite3.Error, OSError, RuntimeError, ValueError, TypeError)
_pending_close_queue: asyncio.Queue[tuple[tuple[int, str], PromptsDatabase, str] | None] | None = None
_pending_close_stopping = False
_pending_close_loop: asyncio.AbstractEventLoop | None = None
_pending_close_task: asyncio.Task | None = None

# --- Helper Functions ---


def _get_prompts_db_path_for_user(user_id: int, salt: Optional[str] = None) -> Path:
    """
    Determines the Prompts database file path for a given user ID.
    Ensures the user's specific directory exists.
    Path: USER_DB_BASE_DIR / <user_id> / prompts_user_dbs / user_prompts_v2.sqlite
    When salt is provided: USER_DB_BASE_DIR / <user_id> / prompts_user_dbs / user_prompts_v2_{salt}.sqlite
    """
    db_file = DatabasePaths.get_prompts_db_path(user_id, salt=salt)
    logger.info(f"Ensured Prompts DB directory for user {user_id}: {db_file.parent}")
    return db_file


# --- Main Dependency Function ---


def _borrow_for_request(request: Request, database: PromptsDatabase) -> None:
    """Keep the awaitable dependency usable by direct callers and nested dependencies."""
    # Both Depends and direct calls inside a route share FastAPI's request exit
    # stack, which outlives streaming and any background response work.
    scope = getattr(request, "scope", None)
    stack = scope.get("fastapi_inner_astack") if isinstance(scope, dict) else None
    if stack is None:
        return
    key = id(database)
    entry = _readers.get(key)
    if entry is None:
        readers: set[asyncio.Event] = set()
        _readers[key] = (database, readers)
    else:
        readers = entry[1]
    done = asyncio.Event()
    readers.add(done)

    def release() -> None:
        readers.discard(done)
        pending: tuple[tuple[int, str], PromptsDatabase, str] | None = None
        if not readers:
            _readers.pop(key, None)
            pending = _deferred_retirements.pop(key, None)
        done.set()
        if pending is not None:
            _enqueue_unborrowed_close(pending[0], pending[1], reason=pending[2])

    stack.callback(release)


async def _wait_for_readers(database: PromptsDatabase) -> None:
    """Once removed from the cache the instance cannot acquire new borrowers."""
    entry = _readers.get(id(database))
    if entry is not None:
        _, readers = entry
        if readers:
            await asyncio.gather(*(done.wait() for done in list(readers)))


def _close_handles(database: PromptsDatabase) -> None:
    """Retire all handles, supporting older single-connection adapters."""
    close = getattr(database, "close_all_connections", None)
    if close is None:
        close = database.close_connection
    close()


def _close_prompts_db_instance_sync(
    cache_key: tuple[int, str],
    db_instance: PromptsDatabase,
    *,
    reason: str,
) -> None:
    try:
        _close_handles(db_instance)
        logger.info(
            "Closed PromptsDatabase instance for cache_key={} (reason={}).",
            cache_key,
            reason,
        )
    except _CLOSE_ERRORS as exc:
        logger.error(
            "Failed to close PromptsDatabase instance",
            error_type=type(exc).__name__,
        )


def _schedule_off_loop_close(
    cache_key: tuple[int, str],
    db_instance: PromptsDatabase,
    *,
    reason: str,
) -> bool:
    """Schedule an off-thread close on the active loop when possible."""
    try:
        loop = asyncio.get_running_loop()
        task = loop.create_task(
            asyncio.to_thread(
                _close_prompts_db_instance_sync,
                cache_key,
                db_instance,
                reason=reason,
            )
        )
    except RuntimeError:
        return False
    _fallback_close_tasks.add(task)
    task.add_done_callback(_fallback_close_tasks.discard)
    return True


def _enqueue_unborrowed_close(
    cache_key: tuple[int, str],
    db_instance: PromptsDatabase,
    *,
    reason: str,
) -> None:
    if not _ensure_pending_close_worker() or _pending_close_queue is None:
        if not _schedule_off_loop_close(cache_key, db_instance, reason=reason):
            _close_prompts_db_instance_sync(cache_key, db_instance, reason=reason)
        return
    try:
        _pending_close_queue.put_nowait((cache_key, db_instance, reason))
    except (asyncio.QueueFull, RuntimeError) as exc:
        logger.error(
            "Failed to enqueue PromptsDatabase close",
            error_type=type(exc).__name__,
        )
        _schedule_off_loop_close(cache_key, db_instance, reason=reason)


def _enqueue_prompts_db_close(
    cache_key: tuple[int, str],
    db_instance: PromptsDatabase,
    *,
    reason: str,
) -> None:
    key = id(db_instance)
    if key in _readers:
        # Defer enqueue until the last borrower exits so long-lived requests do
        # not head-of-line block unrelated evictions on the FIFO close worker.
        _deferred_retirements[key] = (cache_key, db_instance, reason)
        return
    _enqueue_unborrowed_close(cache_key, db_instance, reason=reason)


async def _process_pending_closes() -> None:
    queue = _pending_close_queue
    if queue is None:
        return
    while True:
        item = await queue.get()
        try:
            if item is None:
                return
            cache_key, db_instance, reason = item
            await _wait_for_readers(db_instance)
            await asyncio.to_thread(
                _close_prompts_db_instance_sync,
                cache_key,
                db_instance,
                reason=reason,
            )
        except asyncio.CancelledError:
            raise
        except _CLOSE_ERRORS as exc:
            logger.error(
                "Failed to process pending PromptsDatabase close",
                error_type=type(exc).__name__,
            )
        finally:
            queue.task_done()


def _ensure_pending_close_worker() -> bool:
    global _pending_close_loop, _pending_close_queue, _pending_close_task
    if _pending_close_stopping:
        return False
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        # No running event loop yet; worker will be started on first async entry.
        return False
    if _pending_close_task is not None and not _pending_close_task.done() and _pending_close_loop is loop:
        return True
    if _pending_close_task is not None and (_pending_close_task.done() or _pending_close_loop is not loop):
        _pending_close_task = None
    if _pending_close_queue is None or _pending_close_loop is not loop:
        _pending_close_queue = asyncio.Queue()
        _pending_close_loop = loop
    _pending_close_task = loop.create_task(_process_pending_closes())
    return True


def start_prompts_pending_close_worker(
    *,
    on_started: Callable[[asyncio.Task], None] | None = None,
) -> bool:
    """Start the async close worker when called from an active event loop."""
    previous = _pending_close_task
    started = _ensure_pending_close_worker()
    if on_started is not None and _pending_close_task is not None and _pending_close_task is not previous:
        on_started(_pending_close_task)
    if not started:
        logger.debug("Prompts close worker startup deferred.")
    return started


async def stop_prompts_pending_close_worker(*, expected_task: asyncio.Task | None = None) -> None:
    """Seal the queue and wait for all previously accepted closes in FIFO order."""
    global _pending_close_stopping
    task = _pending_close_task
    if expected_task is not None and task is not expected_task:
        return
    if task is not None and not task.done():
        if not _pending_close_stopping:
            if _pending_close_queue is None:
                raise RuntimeError("Active prompt close worker has no queue")
            _pending_close_queue.put_nowait(None)
            _pending_close_stopping = True
            task.add_done_callback(_release_close_worker)
        await asyncio.shield(task)
    else:
        _release_close_worker(task)
    if _fallback_close_tasks:
        await asyncio.gather(*(asyncio.shield(t) for t in list(_fallback_close_tasks)), return_exceptions=True)


def _release_close_worker(task: asyncio.Task | None) -> None:
    """Release state when the worker exits even if the shutdown waiter was cancelled."""
    global _pending_close_loop, _pending_close_queue, _pending_close_task, _pending_close_stopping
    if _pending_close_task is task:
        _pending_close_task = None
        _pending_close_queue = None
        _pending_close_loop = None
        _pending_close_stopping = False


def _on_prompts_db_eviction(cache_key: tuple[int, str], db_instance: PromptsDatabase) -> None:
    _enqueue_prompts_db_close(cache_key, db_instance, reason="evicted")


class _EvictingLRUCache(LRUCache):
    def __init__(self, *args, on_evict=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._on_evict = on_evict
        self.closing = False

    def popitem(self):
        cache_key, value = super().popitem()
        if self._on_evict is not None:
            try:
                self._on_evict(cache_key, value)
            except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
                logger.error(
                    "Prompts DB cache eviction callback failed",
                    error_type=type(exc).__name__,
                )
        return cache_key, value


_user_db_instances = _EvictingLRUCache(
    maxsize=MAX_CACHED_PROMPTS_DB_INSTANCES,
    on_evict=_on_prompts_db_eviction,
)


def _create_prompts_db_instance(
    user_id: int,
    salt: Optional[str],
    client_id: str,
) -> tuple[PromptsDatabase, Path]:
    """Initialize the cached database without retaining a worker connection."""
    # Pass salt positionally so older test monkeypatches that still accept
    # (user_id, db_version) remain compatible.
    db_path = _get_prompts_db_path_for_user(user_id, salt)
    db_instance = PromptsDatabase(db_path=str(db_path), client_id=client_id)
    db_instance.user_id = str(user_id)
    db_instance.close_connection()
    return db_instance, db_path


async def _initialize_database(cache_key: tuple[int, str]) -> None:
    """Own the off-thread constructor until its result is published or fails."""
    user_id, salt = cache_key
    try:
        database, _ = await asyncio.to_thread(_create_prompts_db_instance, user_id, salt or None, SERVER_CLIENT_ID)
        if _user_db_instances.closing or _pending_close_stopping:
            await asyncio.to_thread(_close_handles, database)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Prompts DB shutting down",
            )
        _user_db_instances[cache_key] = database
    except HTTPException:
        raise
    except (DatabaseError, SchemaError, InputError, ConflictError) as e:
        logger.error(
            "Failed to initialize PromptsDatabase",
            user_id=user_id,
            error_type=type(e).__name__,
        )
        raise map_db_error_to_http(
            e,
            default_detail="Prompts DB unavailable",
            input_status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            conflict_status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            conflict_detail="Prompts DB unavailable",
        ) from e
    except OSError as e:
        logger.error(
            "Failed to get PromptsDatabase path",
            user_id=user_id,
            error_type=type(e).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prompts DB unavailable",
        ) from e
    except Exception as e:
        logger.error(
            "Unexpected error initializing PromptsDatabase",
            user_id=user_id,
            error_type=type(e).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred during prompts database setup.",
        ) from e
    finally:
        _initializations.pop(cache_key, None)


def _observe_initialization(task: asyncio.Task[None]) -> None:
    """Consume logged errors even when every waiter cancelled."""
    if not task.cancelled():
        task.exception()


async def get_prompts_db_for_user(
    request: Request,
    current_user: User = Depends(get_request_user),
) -> PromptsDatabase:
    """Borrow the user's cached prompt library through the end of the request."""
    if not isinstance(current_user, User) or not hasattr(current_user, "id") or not isinstance(current_user.id, int):
        logger.error(
            f"get_prompts_db_for_user called with an invalid User object. "
            f"Expected User model with int id. Got type: {type(current_user)}, value: {current_user}"
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="User identification failed for Prompts DB (Invalid User object).",
        )

    user_id = current_user.id

    # In test mode, isolate DB per app instance to avoid cross-test conflicts
    salt = ""
    try:
        if is_test_mode():
            if not hasattr(request.app.state, "prompts_db_salt"):
                request.app.state.prompts_db_salt = _uuid.uuid4().hex
            salt = str(request.app.state.prompts_db_salt)
    except (AttributeError, RuntimeError, ValueError):
        salt = ""

    cache_key = (user_id, salt)

    while True:
        if _user_db_instances.closing or _pending_close_stopping:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Prompts DB shutting down")
        start_prompts_pending_close_worker()
        database = _user_db_instances.get(cache_key)
        if database is not None:
            # The accessor checks and repairs the caller's own thread-local handle.
            _borrow_for_request(request, database)
            return database
        task = _initializations.get(cache_key)
        if task is None:
            task = asyncio.create_task(_initialize_database(cache_key))
            _initializations[cache_key] = task
            task.add_done_callback(_observe_initialization)
        # Cancelling a waiter must not abandon the to_thread result. Recheck the
        # cache after waking in case another publication already evicted it.
        await asyncio.shield(task)


async def try_get_prompts_db_for_user(
    request: Request,
    current_user: User = Depends(get_request_user),
) -> Optional[PromptsDatabase]:
    """Optional Prompts DB dependency for routes that support mixed resource types."""
    try:
        return await get_prompts_db_for_user(request, current_user)
    except HTTPException as exc:
        if exc.status_code in {401, 403}:
            raise
        logger.warning("Optional Prompts DB unavailable (status_code={})", exc.status_code)
        return None
    except (DatabaseError, SchemaError, InputError, ConflictError, OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.warning("Optional Prompts DB unexpected error ({})", type(exc).__name__)
        return None


async def close_all_cached_prompts_db_instances() -> None:
    """Finish owned constructors, detach the cache, then close after borrowers exit."""
    global _closing_depth
    _closing_depth += 1
    _user_db_instances.closing = True
    try:
        if _initializations:
            await asyncio.gather(*(asyncio.shield(task) for task in list(_initializations.values())), return_exceptions=True)
        # Detach synchronously before awaiting so overlapping shutdown calls cannot
        # race on pop(key) and LRUCache.clear cannot schedule duplicate evictions.
        detached: list[PromptsDatabase] = []
        seen_ids: set[int] = set()
        for key in list(_user_db_instances):
            db_instance = _user_db_instances.pop(key, None)
            if db_instance is not None and id(db_instance) not in seen_ids:
                seen_ids.add(id(db_instance))
                detached.append(db_instance)
        for pending_id in list(_deferred_retirements):
            pending = _deferred_retirements.pop(pending_id, None)
            if pending is not None and id(pending[1]) not in seen_ids:
                seen_ids.add(id(pending[1]))
                detached.append(pending[1])

        async def _retire(db_instance: PromptsDatabase) -> None:
            try:
                await _wait_for_readers(db_instance)
                await asyncio.to_thread(_close_handles, db_instance)
            except _CLOSE_ERRORS as exc:
                logger.error(
                    "Failed to close cached PromptsDatabase instance",
                    error_type=type(exc).__name__,
                )

        if detached:
            for db_instance in detached:
                rt = asyncio.create_task(_retire(db_instance))
                _active_retirement_tasks.add(rt)
                rt.add_done_callback(_active_retirement_tasks.discard)
        if _active_retirement_tasks:
            await asyncio.gather(
                *(asyncio.shield(t) for t in list(_active_retirement_tasks)),
                return_exceptions=True,
            )
        if _fallback_close_tasks:
            await asyncio.gather(*(asyncio.shield(task) for task in list(_fallback_close_tasks)), return_exceptions=True)
    finally:
        _closing_depth -= 1
        if _closing_depth <= 0:
            _closing_depth = 0
            _user_db_instances.closing = False
