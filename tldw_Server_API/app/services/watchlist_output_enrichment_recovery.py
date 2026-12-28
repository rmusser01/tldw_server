"""Redrive pending Watchlists output requests saved before Scheduler admission or a process restart."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

from loguru import logger

from tldw_Server_API.app.core.config import load_comprehensive_config
from tldw_Server_API.app.core.DB_Management import DB_Manager
from tldw_Server_API.app.core.DB_Management import watchlist_enrichment_index as pending_index
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseBackend
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.content_backend import backend_target_key, get_content_backend
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Scheduler import Scheduler, get_global_scheduler
from tldw_Server_API.app.core.Watchlists.output_enrichment_handler import schedule_output_enrichment
from tldw_Server_API.app.services._scheduler_common import enumerate_user_ids_cached
from tldw_Server_API.app.services.lifecycle_worker_specs import (
    WorkerLifecycleContext,
    WorkerSpec,
    stop_event_worker_spec,
)
from tldw_Server_API.app.services.lifecycle_workers import ShutdownPhase
from tldw_Server_API.app.services.startup_cleanup_workers import maintenance_worker_default


def _sqlite_owners() -> list[tuple[int, Path, tuple[object, ...]]]:
    base = DatabasePaths.resolve_user_db_base_dir()
    owners: list[tuple[int, Path, tuple[object, ...]]] = []
    for owner in enumerate_user_ids_cached(base):
        directory = base / str(owner)
        path = directory / DatabasePaths.MEDIA_DB_NAME
        if owner > 0 and not directory.is_symlink() and not path.is_symlink() and path.is_file():
            stat = path.stat()
            owners.append((owner, path, (str(path), stat.st_dev, stat.st_ino)))
    return owners


async def _owners() -> AsyncIterator[tuple[int, Path | DatabaseBackend, tuple[object, ...]]]:
    if DB_Manager.content_db_settings.backend_type == BackendType.SQLITE:
        for entry in await asyncio.to_thread(_sqlite_owners):
            yield entry
        return

    from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo

    fixed = DatabasePaths.get_single_user_id()
    backend = await asyncio.to_thread(lambda: get_content_backend(load_comprehensive_config()))
    if backend is None:
        raise RuntimeError("PostgreSQL content backend unavailable")
    key = backend_target_key(backend)
    yield fixed, backend, (key, fixed)
    users = await AuthnzUsersRepo.from_pool()
    after = None
    while page := await users.list_owner_ids_page(after_id=after, limit=100):
        for row in page:
            owner = int(row["id"])
            if owner != fixed:
                yield owner, backend, (key, owner)
        after = int(page[-1]["id"])


def _page(owner: int, store: Path | DatabaseBackend, after: int, legacy_after: int) -> pending_index.PendingPage:
    with scoped_context(user_id=owner, is_admin=False):
        if isinstance(store, Path):
            return pending_index.inspect_sqlite_page(store, owner, after, legacy_after)
        return pending_index.inspect_postgres_page(store, owner, after, legacy_after)


def _upgrade_pending_store(owner: int) -> None:
    # Only called after read-only discovery observed a real outstanding Watchlists request.
    with scoped_context(user_id=owner, is_admin=False), CollectionsDatabase.for_user(owner) as db:
        pending_index.ensure_pending_index(db.backend)


def _record_terminal_queue_state(owner: int, output: int, status: str) -> None:
    with scoped_context(user_id=owner, is_admin=False), CollectionsDatabase.for_user(owner) as db:
        db.patch_output_artifact_metadata(
            output, required_status="pending",
            updates={"enrichment_status": "failed", "enrichment_error": f"scheduler_{status}"},
        )


async def redrive_pending_output_enrichments(
    scheduler: Scheduler | None = None, stop_event: asyncio.Event | None = None,
    *, legacy_cursors: dict[tuple[object, ...], tuple[int, bool]] | None = None,
) -> None:
    """Resubmit the stable owner/output key and reconcile exhausted tasks with pending outputs."""
    if legacy_cursors is None:
        legacy_cursors = {}
    async for owner, store, key in _owners():
        if stop_event is not None and stop_event.is_set():
            return
        after = 0
        try:
            while True:
                cursor, revisit = legacy_cursors.get(key, (0, False))
                page = await asyncio.to_thread(_page, owner, store, after, cursor)
                if page.legacy_cursor is not None and page.pending:
                    try:
                        await asyncio.to_thread(_upgrade_pending_store, owner)
                        page = await asyncio.to_thread(_page, owner, store, after, cursor)
                    except Exception as exc:  # noqa: BLE001 - dispatch legacy work while awaiting schema-owner migration.
                        logger.bind(user_id=owner, error_type=type(exc).__name__).warning(
                            "Watchlists pending output index upgrade deferred",
                        )
                if page.legacy_cursor is None:
                    legacy_cursors.pop(key, None)
                elif page.legacy_cursor == cursor and revisit:
                    # A restricted PostgreSQL role can deliver existing requests before the owner migrates.
                    # Rediscover that store after reaching its end, including requests that lost admission.
                    legacy_cursors[key] = (0, False)
                else:
                    legacy_cursors[key] = (page.legacy_cursor, revisit or bool(page.pending))
                if not page.pending:
                    break
                after = page.pending[-1]
                if scheduler is None:
                    scheduler = await get_global_scheduler()
                for output in page.pending:
                    if stop_event is not None and stop_event.is_set():
                        return
                    try:
                        result = await schedule_output_enrichment(output_id=output, user_id=owner, scheduler=scheduler)
                        if result.task_id:
                            task = await scheduler.get_task(result.task_id)
                            if task is not None and task.status.value in {"dead", "failed", "cancelled", "completed"}:
                                await asyncio.to_thread(_record_terminal_queue_state, owner, output, task.status.value)
                    except Exception as exc:  # noqa: BLE001 - isolate queue and terminal-write outages per output.
                        logger.bind(user_id=owner, output_id=output, error_type=type(exc).__name__).warning(
                            "Watchlists output recovery deferred",
                        )
                if page.legacy_cursor is not None:
                    break
        except Exception as exc:  # noqa: BLE001 - isolate an unavailable owner store.
            logger.bind(user_id=owner, error_type=type(exc).__name__).warning("Watchlists workspace recovery deferred")


async def _recover_until_stopped(stop_event: asyncio.Event) -> None:
    legacy_cursors: dict[tuple[object, ...], tuple[int, bool]] = {}
    while not stop_event.is_set():
        try:
            await redrive_pending_output_enrichments(stop_event=stop_event, legacy_cursors=legacy_cursors)
        except Exception as exc:  # noqa: BLE001 - retry catalog or owner-discovery outages on the next pass.
            logger.bind(error_type=type(exc).__name__).warning("Watchlists output discovery deferred")
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=60)
        except TimeoutError:
            continue


def provide_enrichment_recovery_specs(_context: WorkerLifecycleContext | None = None) -> tuple[WorkerSpec, ...]:
    """Run recovery independently of optional recurring Workflow schedules."""
    return (
        stop_event_worker_spec(
            name="watchlist_output_enrichment_recovery",
            category="watchlists",
            phase=ShutdownPhase.BACKGROUND_WORKER_SHUTDOWN,
            worker_service=_recover_until_stopped,
            enabled=maintenance_worker_default,
        ),
    )
