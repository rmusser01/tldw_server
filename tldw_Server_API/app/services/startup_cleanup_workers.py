"""
Cleanup-worker startup helpers extracted from the application lifespan.
"""

from __future__ import annotations

import asyncio
import inspect
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from loguru import logger

from tldw_Server_API.app.services.lifecycle_worker_specs import (
    WorkerLifecycleContext,
    WorkerSpec,
)
from tldw_Server_API.app.services.worker_registry import (
    ManagedWorker,
    ShutdownPhase,
    start_stop_event_worker,
)

_STARTUP_GUARD_EXCEPTIONS = (
    AttributeError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
)
_TRUTHY_VALUES = {"true", "1", "yes", "y", "on"}
_EPHEMERAL_OWNER_PAGE_SIZE = 32


@dataclass
class CleanupWorkerHandles:
    """Startup-owned cleanup worker resources that still require shutdown handling."""

    cleanup_task: Any | None = None
    chatbooks_cleanup_task: Any | None = None
    chatbooks_cleanup_stop_event: Any | None = None
    storage_cleanup_service: Any | None = None


def provide_cleanup_worker_specs(
    _context: WorkerLifecycleContext | None = None,
) -> tuple[WorkerSpec, ...]:
    """Return declarative specs for cleanup workers."""

    return (
        WorkerSpec(
            name="ephemeral_cleanup_task",
            task_name="ephemeral_cleanup_task",
            category="cleanup",
            phase=ShutdownPhase.BACKGROUND_WORKER_SHUTDOWN,
            enabled=_ephemeral_cleanup_worker_enabled,
            factory=lambda context, stop_event: _run_ephemeral_cleanup_loop(
                context.settings,
                stop_event=stop_event,
            ),
        ),
        WorkerSpec(
            name="chatbooks_cleanup",
            task_name="chatbooks_cleanup_task",
            category="cleanup",
            phase=ShutdownPhase.BACKGROUND_WORKER_SHUTDOWN,
            enabled=_chatbooks_cleanup_worker_enabled,
            factory=lambda _context, stop_event: _run_chatbooks_cleanup_loop(stop_event),
        ),
        WorkerSpec(
            name="storage_cleanup_service",
            task_name="storage_cleanup_service",
            category="cleanup",
            phase=ShutdownPhase.BACKGROUND_WORKER_SHUTDOWN,
            enabled=_storage_cleanup_worker_enabled,
            factory=lambda _context, stop_event: _run_storage_cleanup_service(stop_event),
        ),
        WorkerSpec(
            name="notes_trash_purge_task",
            task_name="notes_trash_purge_task",
            category="cleanup",
            phase=ShutdownPhase.BACKGROUND_WORKER_SHUTDOWN,
            enabled=_notes_trash_purge_worker_enabled,
            factory=lambda _context, stop_event: _run_notes_trash_purge_loop(stop_event),
        ),
        WorkerSpec(
            name="sync_outbox_drain_task",
            task_name="sync_outbox_drain_task",
            category="cleanup",
            phase=ShutdownPhase.BACKGROUND_WORKER_SHUTDOWN,
            enabled=_sync_outbox_drain_worker_enabled,
            factory=lambda _context, stop_event: _run_sync_outbox_drain_loop(stop_event),
        ),
    )


def _ephemeral_cleanup_worker_enabled(context: WorkerLifecycleContext) -> bool:
    return _settings_truthy(context.settings.get("EPHEMERAL_CLEANUP_ENABLED", True))


def _chatbooks_cleanup_worker_enabled(_context: WorkerLifecycleContext) -> bool:
    interval_sec = int(os.getenv("CHATBOOKS_CLEANUP_INTERVAL_SEC", "0") or "0")
    return interval_sec > 0


def maintenance_worker_default(context: WorkerLifecycleContext) -> bool:
    """Allow background maintenance by default outside isolated worker lifecycles."""
    return not context.test_mode


def _storage_cleanup_worker_enabled(context: WorkerLifecycleContext) -> bool:
    storage_cleanup_default = "true" if maintenance_worker_default(context) else "false"
    return os.getenv("STORAGE_CLEANUP_ENABLED", storage_cleanup_default).lower() in _TRUTHY_VALUES


def _notes_trash_purge_worker_enabled(context: WorkerLifecycleContext) -> bool:
    """Notes Trash retention (decision 28 of #3101): on by default, off under tests like storage cleanup."""
    from tldw_Server_API.app.core.config_sections.notes import load_notes_trash_purge_config

    return load_notes_trash_purge_config().job_enabled(default=maintenance_worker_default(context))


async def _run_notes_trash_purge_loop(stop_event: Any) -> None:
    from tldw_Server_API.app.services import notes_trash_purge_service

    return await notes_trash_purge_service.run_notes_trash_purge_loop(stop_event)


def _sync_outbox_drain_worker_enabled(context: WorkerLifecycleContext) -> bool:
    """Sync v2 outbox sweep (#3182): on by default, off under tests like the Notes Trash job."""
    from tldw_Server_API.app.core.config_sections.sync_outbox import load_sync_outbox_drain_config

    return load_sync_outbox_drain_config().job_enabled(default=maintenance_worker_default(context))


async def _run_sync_outbox_drain_loop(stop_event: Any) -> None:
    from tldw_Server_API.app.services import sync_outbox_drain_service

    return await sync_outbox_drain_service.run_sync_outbox_drain_loop(stop_event)


async def _run_storage_cleanup_service(stop_event: Any) -> None:
    storage_cleanup_service = _get_storage_cleanup_service()
    started = False
    try:
        await storage_cleanup_service.start()
        started = True
        await stop_event.wait()
    except asyncio.CancelledError:
        raise
    except _STARTUP_GUARD_EXCEPTIONS:
        if started:
            await _stop_started_storage_cleanup_service(storage_cleanup_service)
            started = False
        raise
    finally:
        if started:
            await storage_cleanup_service.stop()


async def start_cleanup_workers(
    app_settings: Mapping[str, Any],
    *,
    test_mode: bool,
    worker_inventory: Any | None = None,
) -> CleanupWorkerHandles:
    """Start the small cleanup-worker startup slice and return explicit handles."""
    cleanup_task = await _start_ephemeral_cleanup_worker(
        app_settings,
        worker_inventory=worker_inventory,
    )
    secondary = await _start_secondary_cleanup_workers(
        test_mode=test_mode,
        worker_inventory=worker_inventory,
    )
    return CleanupWorkerHandles(
        cleanup_task=cleanup_task,
        chatbooks_cleanup_task=secondary.chatbooks_cleanup_task,
        chatbooks_cleanup_stop_event=secondary.chatbooks_cleanup_stop_event,
        storage_cleanup_service=secondary.storage_cleanup_service,
    )


async def _start_secondary_cleanup_workers(
    *,
    test_mode: bool,
    worker_inventory: Any | None = None,
) -> CleanupWorkerHandles:
    """Start cleanup workers whose enablement is driven by process env."""
    chatbooks_cleanup_task, chatbooks_cleanup_stop_event = await _start_chatbooks_cleanup_worker(
        worker_inventory=worker_inventory,
    )
    storage_cleanup_service = await _start_storage_cleanup_worker(
        test_mode=test_mode,
        worker_inventory=worker_inventory,
    )
    return CleanupWorkerHandles(
        chatbooks_cleanup_task=chatbooks_cleanup_task,
        chatbooks_cleanup_stop_event=chatbooks_cleanup_stop_event,
        storage_cleanup_service=storage_cleanup_service,
    )


async def _start_ephemeral_cleanup_worker(
    app_settings: Mapping[str, Any],
    *,
    worker_inventory: Any | None = None,
) -> Any | None:
    """Start the ephemeral collections cleanup loop when enabled."""
    try:
        enabled = _settings_truthy(app_settings.get("EPHEMERAL_CLEANUP_ENABLED", True))

        if enabled:
            if worker_inventory is not None:
                task, _stop_event = await start_stop_event_worker(
                    worker_inventory,
                    name="ephemeral_cleanup_task",
                    task_name="ephemeral_cleanup_task",
                    coroutine_factory=lambda stop_event: _run_ephemeral_cleanup_loop(
                        app_settings,
                        stop_event=stop_event,
                    ),
                    category="cleanup",
                    shutdown_phase=ShutdownPhase.BACKGROUND_WORKER_SHUTDOWN,
                )
                return task
            return asyncio.create_task(
                _run_ephemeral_cleanup_loop(app_settings),
                name="ephemeral_cleanup_task",
            )
        logger.info("Ephemeral cleanup worker disabled by settings")
        return None
    except _STARTUP_GUARD_EXCEPTIONS as exc:
        logger.warning(f"Failed to start ephemeral cleanup worker: {exc}")
        return None


async def _run_ephemeral_cleanup_loop(
    app_settings: Mapping[str, Any],
    *,
    single_uid: int | None = None,
    db_path: str | None = None,
    interval_sec: int | None = None,
    stop_event: Any | None = None,
) -> None:
    """Run ephemeral collection cleanup until cancelled or the stop event is set."""
    if _stop_requested(stop_event):
        return

    from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings

    multi_user = (app_settings.get("AUTH_MODE") or get_settings().AUTH_MODE) == "multi_user"
    if not multi_user and single_uid is None:
        single_uid = int(app_settings.get("SINGLE_USER_FIXED_ID") or get_settings().SINGLE_USER_FIXED_ID)
    if interval_sec is None:
        interval_sec = max(1, int(app_settings.get("EPHEMERAL_CLEANUP_INTERVAL_SEC", 1800)))
    after_id = None
    logger.info(f"Starting ephemeral collections cleanup worker (every {interval_sec}s)")
    while not _stop_requested(stop_event):
        sleep_for = interval_sec
        try:
            enabled_dyn = _settings_truthy(app_settings.get("EPHEMERAL_CLEANUP_ENABLED", True))
            if enabled_dyn:
                sleep_for = max(1, int(app_settings.get("EPHEMERAL_CLEANUP_INTERVAL_SEC", interval_sec)))
                if multi_user:
                    users = await AuthnzUsersRepo.from_pool()
                    rows = await users.list_owner_ids_page(after_id=after_id, limit=_EPHEMERAL_OWNER_PAGE_SIZE)
                    owners = [row["id"] for row in rows]
                else:
                    owners = [single_uid]
                shared_db = await asyncio.to_thread(_get_shared_evaluations_db) if owners else None
                for owner in owners:
                    if _stop_requested(stop_event):
                        return
                    try:
                        await _clean_expired_for_owner(
                            app_settings, owner, shared_db, None if multi_user else db_path, stop_event,
                            allow_legacy_single_user=not multi_user,
                        )
                    except Exception as exc:  # noqa: BLE001 - one unavailable owner must not stop the page
                        logger.warning("Evaluation cleanup failed for owner {} ({})", owner, type(exc).__name__)
                after_id = owners[-1] if len(owners) == _EPHEMERAL_OWNER_PAGE_SIZE else None
        except Exception as exc:  # noqa: BLE001 - retry AuthNZ and shared database outages on the next tick
            logger.warning("Evaluation cleanup could not process the owner page ({})", type(exc).__name__)
        await _sleep_or_stop(stop_event, sleep_for)


async def _clean_expired_for_owner(
    settings: Mapping[str, Any], owner: int, db: Any, db_path: str | None, stop_event: Any,
    *, allow_legacy_single_user: bool,
) -> None:
    """Reconcile one registry with the same owner's vector adapter."""
    from tldw_Server_API.app.core.Evaluations.ephemeral_cleanup import delete_ephemeral_collection

    if db is None:
        if db_path is None:
            path = _get_evaluations_db_path(owner, allow_legacy_single_user=allow_legacy_single_user)
            if not path.is_file():
                return
            db_path = str(path)
        db = await asyncio.to_thread(_create_evaluations_db, db_path)
    user_id = str(owner)
    expired = await asyncio.to_thread(db.list_expired_ephemeral_collections, user_id=user_id)
    if not expired:
        return
    adapter = _create_vector_store_adapter(settings, user_id)
    try:
        await _maybe_await(adapter.initialize())
        for name in expired:
            if _stop_requested(stop_event):
                break
            try:
                await delete_ephemeral_collection(db, adapter, name, user_id=user_id)
            except Exception as exc:  # noqa: BLE001 - retry this entry while continuing other collections
                logger.warning("Evaluation collection cleanup failed for owner {} ({})", owner, type(exc).__name__)
    finally:
        close = getattr(adapter, "close", None)
        if close is not None:
            await _maybe_await(close())


async def _start_chatbooks_cleanup_worker(
    *,
    worker_inventory: Any | None = None,
) -> tuple[Any | None, Any | None]:
    """Start the scheduled chatbooks cleanup worker when enabled."""
    try:
        interval_sec = int(os.getenv("CHATBOOKS_CLEANUP_INTERVAL_SEC", "0") or "0")
        if interval_sec > 0:
            if worker_inventory is not None:
                task, stop_event = await start_stop_event_worker(
                    worker_inventory,
                    name="chatbooks_cleanup",
                    task_name="chatbooks_cleanup_task",
                    coroutine_factory=_run_chatbooks_cleanup_loop,
                    category="cleanup",
                    shutdown_phase=ShutdownPhase.BACKGROUND_WORKER_SHUTDOWN,
                )
            else:
                stop_event = asyncio.Event()
                task = asyncio.create_task(
                    _run_chatbooks_cleanup_loop(stop_event),
                    name="chatbooks_cleanup_task",
                )
            logger.info("Chatbooks cleanup worker started")
            return task, stop_event
        logger.info("Chatbooks cleanup worker disabled by settings")
        return None, None
    except _STARTUP_GUARD_EXCEPTIONS as exc:
        logger.warning(f"Failed to start chatbooks cleanup worker: {exc}")
        return None, None


async def _start_storage_cleanup_worker(
    *,
    test_mode: bool,
    worker_inventory: Any | None = None,
) -> Any | None:
    """Start the storage cleanup worker when enabled by the current mode/env."""
    try:
        storage_cleanup_default = "false" if test_mode else "true"
        storage_cleanup_enabled = os.getenv("STORAGE_CLEANUP_ENABLED", storage_cleanup_default).lower() in {
            "true",
            "1",
            "yes",
            "y",
            "on",
        }
        if storage_cleanup_enabled:
            storage_cleanup_service = _get_storage_cleanup_service()
            await storage_cleanup_service.start()
            if worker_inventory is not None:
                await _register_storage_cleanup_service(
                    worker_inventory=worker_inventory,
                    storage_cleanup_service=storage_cleanup_service,
                )
            logger.info("Storage cleanup worker started")
            return storage_cleanup_service
        logger.info("Storage cleanup worker disabled by settings")
        return None
    except _STARTUP_GUARD_EXCEPTIONS as exc:
        logger.warning(f"Failed to start storage cleanup worker: {exc}")
        return None


async def _register_storage_cleanup_service(
    *,
    worker_inventory: Any,
    storage_cleanup_service: Any,
) -> None:
    """Register a started storage cleanup service with lifecycle inventory."""
    task = _get_storage_cleanup_task(storage_cleanup_service)
    if task is None:
        logger.warning("Storage cleanup worker started without a task handle; lifecycle inventory skipped")
        return
    try:
        worker_inventory.register(
            ManagedWorker(
                name="storage_cleanup_service",
                task=task,
                stop_event=None,
                shutdown_callback=storage_cleanup_service.stop,
                category="cleanup",
                shutdown_phase=ShutdownPhase.BACKGROUND_WORKER_SHUTDOWN,
            )
        )
    except _STARTUP_GUARD_EXCEPTIONS:
        await _stop_started_storage_cleanup_service(storage_cleanup_service)
        raise


def _get_storage_cleanup_task(storage_cleanup_service: Any) -> Any | None:
    """Return the public or legacy background task handle from the cleanup service."""
    task = getattr(storage_cleanup_service, "task", None)
    if task is not None:
        return task
    return getattr(storage_cleanup_service, "_task", None)


async def _stop_started_storage_cleanup_service(storage_cleanup_service: Any) -> None:
    """Best-effort rollback for a service that started but failed inventory registration."""
    try:
        await storage_cleanup_service.stop()
    except _STARTUP_GUARD_EXCEPTIONS as exc:
        logger.debug(f"Storage cleanup startup rollback stop failed: {exc}")


async def _maybe_await(value: Any) -> Any:
    """Await values that are awaitable and return plain values unchanged."""
    if inspect.isawaitable(value):
        return await value
    return value


def _stop_requested(stop_event: Any | None) -> bool:
    """Return whether a lifecycle stop event has been signaled."""
    if stop_event is None:
        return False
    is_set = getattr(stop_event, "is_set", None)
    if not callable(is_set):
        return False
    return bool(is_set())


async def _sleep_or_stop(stop_event: Any | None, delay: int) -> None:
    """Sleep for delay seconds, returning early when a stop event is signaled."""
    if stop_event is None:
        await asyncio.sleep(delay)
        return
    wait = getattr(stop_event, "wait", None)
    if not callable(wait):
        await asyncio.sleep(delay)
        return
    try:
        await asyncio.wait_for(wait(), timeout=delay)
    except asyncio.TimeoutError:
        pass


def _settings_truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY_VALUES
    return bool(value)


def _get_shared_evaluations_db() -> Any:
    """Open the shared PostgreSQL registry when configured, including accounts without local files."""
    from tldw_Server_API.app.core.DB_Management.DB_Manager import (
        create_evaluations_database,
        get_content_backend_instance,
    )

    backend = get_content_backend_instance()
    if backend is None:
        return None
    return create_evaluations_database(db_path=":memory:", backend=backend)


def _create_evaluations_db(db_path: str) -> Any:
    from tldw_Server_API.app.core.DB_Management.DB_Manager import (
        create_evaluations_database as _create_evals_db,
    )

    return _create_evals_db(db_path=db_path)


def _get_evaluations_db_path(user_id: int, *, allow_legacy_single_user: bool = False) -> Any:
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths as _DBP

    return _DBP.resolve_evaluations_db_path(user_id, allow_legacy_single_user=allow_legacy_single_user)


def _create_vector_store_adapter(app_settings: Mapping[str, Any], user_id: str) -> Any:
    from tldw_Server_API.app.core.RAG.rag_service.vector_stores import (
        create_from_settings_for_user as _create_vs_from_settings,
    )

    return _create_vs_from_settings(app_settings, user_id)


async def _run_chatbooks_cleanup_loop(stop_event: Any) -> Any:
    from tldw_Server_API.app.services.chatbooks_cleanup_service import (
        run_chatbooks_cleanup_loop as _run_chatbooks_cleanup,
    )

    return await _run_chatbooks_cleanup(stop_event)


def _get_storage_cleanup_service() -> Any:
    from tldw_Server_API.app.services.storage_cleanup_service import (
        get_cleanup_service as _get_storage_cleanup,
    )

    return _get_storage_cleanup()
