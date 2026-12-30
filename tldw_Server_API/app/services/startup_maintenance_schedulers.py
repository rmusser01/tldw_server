"""
Maintenance-scheduler startup helpers extracted from the application lifespan.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.testing import is_truthy as _is_truthy
from tldw_Server_API.app.services.lifecycle_worker_specs import (
    WorkerLifecycleContext,
    WorkerSpec,
)
from tldw_Server_API.app.services.lifecycle_worker_startup_adapters import (
    run_started_task_until_stop,
)
from tldw_Server_API.app.services.lifecycle_workers import (
    ManagedWorker,
    ShutdownPhase,
    WorkerInventory,
    start_stop_event_worker,
)

_STARTUP_GUARD_EXCEPTIONS = (
    AttributeError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
)


@dataclass
class MaintenanceSchedulerHandles:
    """Startup-owned maintenance scheduler handles that should stay referenced in lifespan."""

    quality_eval_task: Any | None = None
    outputs_purge_task: Any | None = None
    kanban_activity_cleanup_task: Any | None = None
    ingestion_sources_cleanup_task: Any | None = None
    ingestion_sources_scheduler_task: Any | None = None
    media_files_cleanup_task: Any | None = None
    kanban_purge_task: Any | None = None
    files_export_gc_task: Any | None = None
    notifications_prune_task: Any | None = None
    jobs_prune_task: Any | None = None


def provide_maintenance_scheduler_worker_specs(
    _context: WorkerLifecycleContext | None = None,
) -> tuple[WorkerSpec, ...]:
    """Return declarative specs for maintenance scheduler workers."""

    return (
        _maintenance_scheduler_spec(
            name="quality_eval_task",
            task_name="rag_quality_eval_scheduler",
            env_key="RAG_QUALITY_EVAL_ENABLED",
            starter=_start_quality_eval_scheduler_service,
        ),
        _maintenance_scheduler_spec(
            name="outputs_purge_task",
            task_name="outputs_purge_scheduler",
            env_key="OUTPUTS_PURGE_ENABLED",
            starter=_start_outputs_purge_scheduler_service,
        ),
        _maintenance_scheduler_spec(
            name="kanban_activity_cleanup_scheduler",
            task_name="kanban_activity_cleanup_scheduler",
            env_key="KANBAN_ACTIVITY_CLEANUP_ENABLED",
            starter=_start_kanban_activity_cleanup_scheduler_service,
            stopper=_stop_kanban_retention_task,
        ),
        WorkerSpec(
            name="ingestion_sources_cleanup",
            task_name="ingestion_sources_cleanup_task",
            category="maintenance",
            phase=ShutdownPhase.BACKGROUND_WORKER_SHUTDOWN,
            enabled=_env_enabled_predicate("INGESTION_SOURCES_CLEANUP_ENABLED"),
            factory=lambda _context, stop_event: _run_ingestion_sources_cleanup_loop(
                stop_event
            ),
        ),
        _maintenance_scheduler_spec(
            name="ingestion_sources_scheduler",
            task_name="ingestion_sources_scheduler_task",
            enabled_fn=_ingestion_sources_scheduler_enabled,
            starter=_start_ingestion_sources_scheduler_service,
            stopper=_stop_ingestion_sources_scheduler_service,
        ),
        WorkerSpec(
            name="media_files_cleanup",
            task_name="media_files_cleanup_task",
            category="maintenance",
            phase=ShutdownPhase.BACKGROUND_WORKER_SHUTDOWN,
            enabled=lambda _context: _media_files_cleanup_enabled(),
            factory=lambda _context, stop_event: _run_media_files_cleanup_loop(
                stop_event
            ),
        ),
        _maintenance_scheduler_spec(
            name="kanban_purge_scheduler",
            task_name="kanban_purge_scheduler",
            env_key="KANBAN_PURGE_ENABLED",
            starter=_start_kanban_purge_scheduler_service,
            stopper=_stop_kanban_retention_task,
        ),
        _maintenance_scheduler_spec(
            name="files_export_gc_task",
            task_name="file_artifacts_export_gc",
            env_key="FILES_EXPORT_GC_ENABLED",
            starter=_start_file_artifacts_export_gc_scheduler_service,
        ),
        _maintenance_scheduler_spec(
            name="notifications_prune_task",
            task_name="notifications_prune_scheduler",
            env_key="NOTIFICATIONS_PRUNE_ENABLED",
            starter=_start_notifications_prune_scheduler_service,
        ),
        _maintenance_scheduler_spec(
            name="jobs_prune_task",
            task_name="jobs_prune_scheduler",
            env_key="JOBS_PRUNE_ENFORCE",
            starter=_start_jobs_prune_scheduler_service,
        ),
    )


async def _stop_kanban_retention_task(task: asyncio.Task) -> None:
    """The lifecycle owner must wait for native SQLite work even during a timed stop."""
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


def _maintenance_scheduler_spec(
    *,
    name: str,
    task_name: str,
    env_key: str | None = None,
    enabled_fn: Callable[[], bool] | None = None,
    starter: Callable[[], Awaitable[Any | None]],
    stopper: Callable[[Any], Awaitable[None]] | None = None,
) -> WorkerSpec:
    predicate: Callable[[WorkerLifecycleContext], bool]
    if enabled_fn is not None:
        def _predicate(_context: WorkerLifecycleContext) -> bool:
            return enabled_fn()

        predicate = _predicate
    elif env_key is not None:
        predicate = _env_enabled_predicate(env_key)
    else:
        raise ValueError("either env_key or enabled_fn is required")
    return WorkerSpec(
        name=name,
        task_name=task_name,
        category="maintenance",
        phase=ShutdownPhase.BACKGROUND_WORKER_SHUTDOWN,
        enabled=predicate,
        factory=lambda _context, stop_event: run_started_task_until_stop(
            stop_event,
            starter=starter,
            stopper=stopper,
        ),
    )


def _ingestion_sources_scheduler_enabled() -> bool:
    from tldw_Server_API.app.core.config_sections.jobs import ingestion_sources_scheduler_enabled

    return ingestion_sources_scheduler_enabled()


def _media_files_cleanup_enabled() -> bool:
    from tldw_Server_API.app.core.config_sections.jobs import media_files_cleanup_enabled

    return media_files_cleanup_enabled()


def _env_enabled_predicate(env_key: str) -> Callable[[WorkerLifecycleContext], bool]:
    def _enabled(_context: WorkerLifecycleContext) -> bool:
        return _env_enabled(env_key)

    return _enabled


async def start_maintenance_schedulers(
    *,
    worker_inventory: WorkerInventory | None = None,
) -> MaintenanceSchedulerHandles:
    """Start the env-gated maintenance scheduler batch and return explicit task handles."""
    return MaintenanceSchedulerHandles(
        quality_eval_task=await _start_quality_eval_scheduler(
            worker_inventory=worker_inventory,
        ),
        outputs_purge_task=await _start_outputs_purge_scheduler(
            worker_inventory=worker_inventory,
        ),
        kanban_activity_cleanup_task=await _start_kanban_activity_cleanup_scheduler(
            worker_inventory=worker_inventory,
        ),
        ingestion_sources_cleanup_task=await _start_ingestion_sources_cleanup_scheduler(
            worker_inventory=worker_inventory,
        ),
        ingestion_sources_scheduler_task=await _start_ingestion_sources_scheduler(
            worker_inventory=worker_inventory,
        ),
        media_files_cleanup_task=await _start_media_files_cleanup_scheduler(
            worker_inventory=worker_inventory,
        ),
        kanban_purge_task=await _start_kanban_purge_scheduler(
            worker_inventory=worker_inventory,
        ),
        files_export_gc_task=await _start_file_artifacts_export_gc_scheduler(
            worker_inventory=worker_inventory,
        ),
        notifications_prune_task=await _start_notifications_prune_scheduler(
            worker_inventory=worker_inventory,
        ),
        jobs_prune_task=await _start_jobs_prune_scheduler(
            worker_inventory=worker_inventory,
        ),
    )


def _env_enabled(key: str) -> bool:
    return _is_truthy(os.getenv(key, "false"))


async def _start_quality_eval_scheduler(
    *,
    worker_inventory: WorkerInventory | None = None,
) -> Any | None:
    return await _start_env_gated_task(
        env_key="RAG_QUALITY_EVAL_ENABLED",
        disabled_message="RAG quality eval scheduler disabled (RAG_QUALITY_EVAL_ENABLED != true)",
        started_message="RAG quality eval scheduler started",
        failure_message="Failed to start RAG quality eval scheduler: {exc}",
        starter=_start_quality_eval_scheduler_service,
        worker_inventory=worker_inventory,
        worker_name="quality_eval_task",
    )


async def _start_outputs_purge_scheduler(
    *,
    worker_inventory: WorkerInventory | None = None,
) -> Any | None:
    return await _start_env_gated_task(
        env_key="OUTPUTS_PURGE_ENABLED",
        disabled_message="Outputs purge scheduler disabled (OUTPUTS_PURGE_ENABLED != true)",
        started_message="Outputs purge scheduler started",
        failure_message="Failed to start Outputs purge scheduler: {exc}",
        starter=_start_outputs_purge_scheduler_service,
        worker_inventory=worker_inventory,
        worker_name="outputs_purge_task",
    )


async def _start_kanban_activity_cleanup_scheduler(
    *,
    worker_inventory: WorkerInventory | None = None,
) -> Any | None:
    return await _start_env_gated_task(
        env_key="KANBAN_ACTIVITY_CLEANUP_ENABLED",
        disabled_message="Kanban activity cleanup scheduler disabled (KANBAN_ACTIVITY_CLEANUP_ENABLED != true)",
        started_message="Kanban activity cleanup scheduler started",
        failure_message="Failed to start Kanban activity cleanup scheduler: {exc}",
        starter=_start_kanban_activity_cleanup_scheduler_service,
        worker_inventory=worker_inventory,
        worker_name="kanban_activity_cleanup_scheduler",
    )


async def _start_ingestion_sources_cleanup_scheduler(
    *,
    worker_inventory: WorkerInventory | None = None,
) -> Any | None:
    async def _start_service() -> Any | None:
        if worker_inventory is None:
            return await _start_ingestion_sources_cleanup_scheduler_service()
        return await _start_ingestion_sources_cleanup_registered(worker_inventory)

    return await _start_env_gated_task(
        env_key="INGESTION_SOURCES_CLEANUP_ENABLED",
        disabled_message=(
            "Ingestion source archive cleanup scheduler disabled "
            "(INGESTION_SOURCES_CLEANUP_ENABLED != true)"
        ),
        started_message="Ingestion source archive cleanup scheduler started",
        failure_message="Failed to start ingestion source archive cleanup scheduler: {exc}",
        starter=_start_service,
    )


async def _start_ingestion_sources_scheduler(
    *,
    worker_inventory: WorkerInventory | None = None,
) -> Any | None:
    return await _start_env_gated_task(
        enabled_fn=_ingestion_sources_scheduler_enabled,
        disabled_message=(
            "Ingestion sources scheduler disabled "
            "(INGESTION_SOURCES_SCHEDULER_ENABLED != true)"
        ),
        started_message="Ingestion sources scheduler started",
        failure_message="Failed to start ingestion sources scheduler: {exc}",
        starter=_start_ingestion_sources_scheduler_service,
        stopper=_stop_ingestion_sources_scheduler_service,
        worker_inventory=worker_inventory,
        worker_name="ingestion_sources_scheduler",
    )


async def _start_media_files_cleanup_scheduler(
    *,
    worker_inventory: WorkerInventory | None = None,
) -> Any | None:
    async def _start_service() -> Any | None:
        if worker_inventory is None:
            return await _start_media_files_cleanup_scheduler_service()
        return await _start_media_files_cleanup_registered(worker_inventory)

    return await _start_env_gated_task(
        enabled_fn=_media_files_cleanup_enabled,
        disabled_message="Media files cleanup scheduler disabled (MEDIA_FILES_CLEANUP_ENABLED != true)",
        started_message="Media files cleanup scheduler started",
        failure_message="Failed to start media files cleanup scheduler: {exc}",
        starter=_start_service,
    )


async def _start_kanban_purge_scheduler(
    *,
    worker_inventory: WorkerInventory | None = None,
) -> Any | None:
    return await _start_env_gated_task(
        env_key="KANBAN_PURGE_ENABLED",
        disabled_message="Kanban purge scheduler disabled (KANBAN_PURGE_ENABLED != true)",
        started_message="Kanban purge scheduler started",
        failure_message="Failed to start Kanban purge scheduler: {exc}",
        starter=_start_kanban_purge_scheduler_service,
        worker_inventory=worker_inventory,
        worker_name="kanban_purge_scheduler",
    )


async def _start_file_artifacts_export_gc_scheduler(
    *,
    worker_inventory: WorkerInventory | None = None,
) -> Any | None:
    return await _start_env_gated_task(
        env_key="FILES_EXPORT_GC_ENABLED",
        disabled_message="File artifacts export GC scheduler disabled (FILES_EXPORT_GC_ENABLED != true)",
        started_message="File artifacts export GC scheduler started",
        failure_message="Failed to start File artifacts export GC scheduler: {exc}",
        starter=_start_file_artifacts_export_gc_scheduler_service,
        worker_inventory=worker_inventory,
        worker_name="files_export_gc_task",
    )


async def _start_notifications_prune_scheduler(
    *,
    worker_inventory: WorkerInventory | None = None,
) -> Any | None:
    return await _start_env_gated_task(
        env_key="NOTIFICATIONS_PRUNE_ENABLED",
        disabled_message="Notifications prune scheduler disabled (NOTIFICATIONS_PRUNE_ENABLED != true)",
        started_message="Notifications prune scheduler started",
        failure_message="Failed to start Notifications prune scheduler: {exc}",
        starter=_start_notifications_prune_scheduler_service,
        worker_inventory=worker_inventory,
        worker_name="notifications_prune_task",
    )


async def _start_jobs_prune_scheduler(
    *,
    worker_inventory: WorkerInventory | None = None,
) -> Any | None:
    return await _start_env_gated_task(
        env_key="JOBS_PRUNE_ENFORCE",
        disabled_message="Jobs prune scheduler disabled (JOBS_PRUNE_ENFORCE != true)",
        started_message="Jobs prune scheduler started",
        failure_message="Failed to start Jobs prune scheduler: {exc}",
        starter=_start_jobs_prune_scheduler_service,
        worker_inventory=worker_inventory,
        worker_name="jobs_prune_task",
    )


async def _start_env_gated_task(
    *,
    env_key: str | None = None,
    enabled_fn: Callable[[], bool] | None = None,
    disabled_message: str,
    started_message: str,
    failure_message: str,
    starter: Callable[[], Awaitable[Any | None]],
    stopper: Callable[[Any], Awaitable[None]] | None = None,
    worker_inventory: WorkerInventory | None = None,
    worker_name: str | None = None,
) -> Any | None:
    """Start one env-gated scheduler and optionally register it for managed shutdown.

    Scheduler startup failures return ``None``. Inventory registration failures
    roll back the started task so unregistered maintenance work does not leak.
    """

    try:
        is_enabled = enabled_fn() if enabled_fn is not None else _env_enabled(env_key or "")
        if not is_enabled:
            logger.info(disabled_message)
            return None
        task = await starter()
        if task:
            await _register_maintenance_scheduler_task(
                worker_inventory=worker_inventory,
                task=task,
                worker_name=worker_name,
                stopper=stopper,
            )
            logger.info(started_message)
        return task
    except _STARTUP_GUARD_EXCEPTIONS as exc:
        logger.warning(failure_message.format(exc=exc))
        return None


async def _register_maintenance_scheduler_task(
    *,
    worker_inventory: WorkerInventory | None,
    task: Any,
    worker_name: str | None,
    stopper: Callable[[Any], Awaitable[None]] | None = None,
) -> None:
    if worker_inventory is None or worker_name is None:
        return

    shutdown_callback: Callable[[], Awaitable[None]] | None = None
    if stopper is not None:
        async def _stop_registered() -> None:
            await stopper(task)

        shutdown_callback = _stop_registered

    try:
        worker_inventory.register(
            ManagedWorker(
                name=worker_name,
                task=task,
                stop_event=None,
                shutdown_callback=shutdown_callback,
                category="maintenance",
                shutdown_phase=ShutdownPhase.BACKGROUND_WORKER_SHUTDOWN,
            )
        )
    except _STARTUP_GUARD_EXCEPTIONS:
        if stopper is not None:
            with contextlib.suppress(*_STARTUP_GUARD_EXCEPTIONS):
                await stopper(task)
        else:
            await _cancel_unregistered_task(task)
        raise


async def _cancel_unregistered_task(task: Any, *, timeout: float = 1.0) -> None:
    try:
        task.cancel()
    except _STARTUP_GUARD_EXCEPTIONS as exc:
        logger.debug(f"Maintenance scheduler startup rollback cancel failed: {exc}")
        return
    try:
        await asyncio.wait_for(task, timeout=timeout)
    except asyncio.CancelledError:
        pass
    except asyncio.TimeoutError:
        logger.warning(
            "Maintenance scheduler did not cancel within {}s during startup rollback",
            timeout,
        )
    except _STARTUP_GUARD_EXCEPTIONS as exc:
        logger.debug(f"Maintenance scheduler raised during startup rollback: {exc}")


async def _start_quality_eval_scheduler_service() -> Any | None:
    from tldw_Server_API.app.services.quality_eval_scheduler import start_quality_eval_scheduler

    return await start_quality_eval_scheduler()


async def _start_outputs_purge_scheduler_service() -> Any | None:
    from tldw_Server_API.app.services.outputs_purge_scheduler import start_outputs_purge_scheduler

    return await start_outputs_purge_scheduler()


async def _start_kanban_activity_cleanup_scheduler_service() -> Any | None:
    from tldw_Server_API.app.services.kanban_activity_cleanup_service import (
        start_kanban_activity_cleanup_scheduler,
    )

    return await start_kanban_activity_cleanup_scheduler()


async def _start_ingestion_sources_cleanup_scheduler_service() -> Any | None:
    from tldw_Server_API.app.services.ingestion_sources_cleanup_service import (
        start_ingestion_sources_cleanup_scheduler,
    )

    return await start_ingestion_sources_cleanup_scheduler()


async def _start_ingestion_sources_cleanup_registered(
    worker_inventory: WorkerInventory,
) -> Any | None:
    task, _stop_event = await start_stop_event_worker(
        worker_inventory,
        name="ingestion_sources_cleanup",
        task_name="ingestion_sources_cleanup_task",
        coroutine_factory=_run_ingestion_sources_cleanup_loop,
        category="maintenance",
        shutdown_phase=ShutdownPhase.BACKGROUND_WORKER_SHUTDOWN,
    )
    return task


async def _run_ingestion_sources_cleanup_loop(stop_event: asyncio.Event) -> None:
    from tldw_Server_API.app.services.ingestion_sources_cleanup_service import (
        run_ingestion_sources_cleanup_loop,
    )

    await run_ingestion_sources_cleanup_loop(stop_event)


async def _start_ingestion_sources_scheduler_service() -> Any | None:
    from tldw_Server_API.app.services.ingestion_sources_scheduler import (
        start_ingestion_sources_scheduler,
    )

    return await start_ingestion_sources_scheduler()


async def _stop_ingestion_sources_scheduler_service(task: Any | None) -> None:
    from tldw_Server_API.app.services.ingestion_sources_scheduler import (
        stop_ingestion_sources_scheduler,
    )

    await stop_ingestion_sources_scheduler(task)


async def _start_media_files_cleanup_scheduler_service() -> Any | None:
    from tldw_Server_API.app.services.media_files_cleanup_service import (
        start_cleanup_scheduler,
    )

    return start_cleanup_scheduler()


async def _start_media_files_cleanup_registered(
    worker_inventory: WorkerInventory,
) -> Any | None:
    task, _stop_event = await start_stop_event_worker(
        worker_inventory,
        name="media_files_cleanup",
        task_name="media_files_cleanup_task",
        coroutine_factory=_run_media_files_cleanup_loop,
        category="maintenance",
        shutdown_phase=ShutdownPhase.BACKGROUND_WORKER_SHUTDOWN,
    )
    return task


async def _run_media_files_cleanup_loop(stop_event: asyncio.Event) -> None:
    from tldw_Server_API.app.services.media_files_cleanup_service import (
        run_media_files_cleanup_loop,
    )

    await run_media_files_cleanup_loop(stop_event)


async def _start_kanban_purge_scheduler_service() -> Any | None:
    from tldw_Server_API.app.services.kanban_purge_service import start_kanban_purge_scheduler

    return await start_kanban_purge_scheduler()


async def _start_file_artifacts_export_gc_scheduler_service() -> Any | None:
    from tldw_Server_API.app.services.file_artifacts_export_gc_service import (
        start_file_artifacts_export_gc_scheduler,
    )

    return await start_file_artifacts_export_gc_scheduler()


async def _start_notifications_prune_scheduler_service() -> Any | None:
    from tldw_Server_API.app.services.notifications_prune_service import start_notifications_prune_scheduler

    return await start_notifications_prune_scheduler()


async def _start_jobs_prune_scheduler_service() -> Any | None:
    from tldw_Server_API.app.services.jobs_prune_scheduler import start_jobs_prune_scheduler

    return await start_jobs_prune_scheduler()
