"""
Claims rebuild startup helpers extracted from the application lifespan.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
from tldw_Server_API.app.services.lifecycle_worker_specs import (
    WorkerLifecycleContext,
    WorkerSpec,
)
from tldw_Server_API.app.services.lifecycle_workers import (
    ShutdownPhase,
    start_stop_event_worker,
)

_STARTUP_GUARD_EXCEPTIONS = (
    AttributeError,
    DatabaseError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
)


_BATCH_SIZE = 25


@dataclass(frozen=True)
class ClaimsRebuildWorkerHandle:
    """Legacy direct-start handle for the claims rebuild worker."""

    task: Any
    stop_event: asyncio.Event


def provide_claims_rebuild_worker_specs(
    _context: WorkerLifecycleContext | None = None,
) -> tuple[WorkerSpec, ...]:
    """Return the declarative spec for the claims rebuild worker."""

    return (
        WorkerSpec(
            name="claims_rebuild",
            task_name="claims_task",
            category="claims",
            phase=ShutdownPhase.BACKGROUND_WORKER_SHUTDOWN,
            enabled=_claims_rebuild_worker_enabled,
            factory=lambda context, stop_event: _run_claims_rebuild_loop(
                context.settings,
                stop_event=stop_event,
                interval_sec=int(context.settings.get("CLAIMS_REBUILD_INTERVAL_SEC", 3600)),
                policy=str(context.settings.get("CLAIMS_REBUILD_POLICY", "missing")).lower(),
            ),
        ),
    )


def _claims_rebuild_worker_enabled(context: WorkerLifecycleContext) -> bool:
    return bool(context.settings.get("CLAIMS_REBUILD_ENABLED", False))


async def start_claims_rebuild_worker(
    app_settings: Mapping[str, Any],
    *,
    worker_inventory: Any | None = None,
) -> ClaimsRebuildWorkerHandle | Any | None:
    """Start the claims rebuild worker when enabled."""
    try:
        enabled = bool(app_settings.get("CLAIMS_REBUILD_ENABLED", False))
        if not enabled:
            logger.info("Claims rebuild worker disabled by settings")
            return None

        interval_sec = int(app_settings.get("CLAIMS_REBUILD_INTERVAL_SEC", 3600))
        policy = str(app_settings.get("CLAIMS_REBUILD_POLICY", "missing")).lower()

        if worker_inventory is not None:
            task, _registered_stop_event = await start_stop_event_worker(
                worker_inventory,
                name="claims_rebuild",
                task_name="claims_task",
                coroutine_factory=lambda registered_stop_event: _run_claims_rebuild_loop(
                    app_settings,
                    stop_event=registered_stop_event,
                    interval_sec=interval_sec,
                    policy=policy,
                ),
                category="claims",
                shutdown_phase=ShutdownPhase.BACKGROUND_WORKER_SHUTDOWN,
            )
            return task

        stop_event = asyncio.Event()
        task = asyncio.create_task(
            _run_claims_rebuild_loop(
                app_settings,
                stop_event=stop_event,
                interval_sec=interval_sec,
                policy=policy,
            )
        )
        return ClaimsRebuildWorkerHandle(task=task, stop_event=stop_event)
    except _STARTUP_GUARD_EXCEPTIONS as exc:
        logger.warning(f"Failed to start claims rebuild worker: {exc}")
        return None


async def _run_claims_rebuild_loop(
    app_settings: Mapping[str, Any],
    *,
    stop_event: asyncio.Event,
    interval_sec: int,
    policy: str,
) -> None:
    """Run claims rebuild iterations until the lifecycle stop event is set.

    The loop performs one bounded rebuild scan per interval and exits when the
    caller-owned stop event is signaled by either the managed lifecycle worker
    registry or the legacy direct-task shutdown path.
    """
    logger.info(f"Starting claims rebuild worker (every {interval_sec}s, policy={policy})")
    service = await asyncio.to_thread(_get_claims_rebuild_service)
    after_media_id = None
    while not stop_event.is_set():
        try:
            after_media_id = await asyncio.to_thread(
                run_claims_rebuild_iteration,
                app_settings,
                service,
                policy=policy,
                after_media_id=after_media_id,
                is_stopping=stop_event.is_set,
            )
        except asyncio.CancelledError:
            # The synchronous DB read owns its session and may outlive cancellation.
            stop_event.set()
            raise
        except _STARTUP_GUARD_EXCEPTIONS as exc:
            logger.warning(f"Claims rebuild loop error: {exc}")
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_sec)
        except asyncio.TimeoutError:
            continue


def run_claims_rebuild_iteration(
    app_settings: Mapping[str, Any],
    service: Any,
    *,
    policy: str,
    after_media_id: int | None = None,
    is_stopping: Callable[[], bool] | None = None,
) -> int | None:
    """Submit one page and return the cursor for this loop's next tick."""
    if is_stopping and is_stopping():
        return None
    with _claims_rebuild_db_session(app_settings) as (user_id, db_path, db):
        media_ids = _list_claims_rebuild_media_ids(
            db,
            policy=policy,
            stale_days=int(app_settings.get("CLAIMS_STALE_DAYS", 7)),
            compare_media_last_modified=False,
            limit=_BATCH_SIZE + 1,
            after_media_id=after_media_id,
        )
    if not media_ids or (is_stopping and is_stopping()):
        return None
    page = media_ids[:_BATCH_SIZE]
    service.submit_scheduled_batch(page, db_path=db_path, owner_user_id=user_id)
    return page[-1] if len(media_ids) > _BATCH_SIZE else None


@contextmanager
def _claims_rebuild_db_session(
    app_settings: Mapping[str, Any],
) -> Iterator[tuple[int, str, Any]]:
    """Yield one managed Media DB session for the claims rebuild worker loop."""
    user_id = int(app_settings.get("SINGLE_USER_FIXED_ID", "1"))
    db_path = str(_get_user_media_db_path(user_id))
    client_id = str(app_settings.get("SERVER_CLIENT_ID", "SERVER_API_V1"))
    with _claims_rebuild_scope(user_id), _managed_media_database(
        client_id=client_id,
        db_path=db_path,
        initialize=False,
    ) as db:
        yield user_id, db_path, db


def _get_claims_rebuild_service() -> Any:
    from tldw_Server_API.app.core.Claims_Extraction.claims_rebuild_service import (
        get_claims_rebuild_service as _get_claims_svc,
    )

    return _get_claims_svc()


def _claims_rebuild_scope(user_id: int) -> Any:
    from tldw_Server_API.app.core.Claims_Extraction.claims_rebuild_service import (
        claims_rebuild_scope,
    )

    return claims_rebuild_scope(user_id)


def _get_user_media_db_path(user_id: int) -> Any:
    from tldw_Server_API.app.core.DB_Management.db_path_utils import (
        get_user_media_db_path,
    )

    return get_user_media_db_path(user_id)


def _managed_media_database(*, client_id: str, db_path: str, initialize: bool) -> Any:
    from tldw_Server_API.app.core.DB_Management.media_db.api import (
        managed_media_database,
    )

    return managed_media_database(
        client_id=client_id,
        db_path=db_path,
        initialize=initialize,
    )


def _list_claims_rebuild_media_ids(
    db: Any,
    *,
    policy: str,
    stale_days: int,
    compare_media_last_modified: bool,
    limit: int,
    after_media_id: int | None = None,
) -> list[int]:
    from tldw_Server_API.app.core.Claims_Extraction.claims_service import (
        list_claims_rebuild_media_ids,
    )

    return list_claims_rebuild_media_ids(
        db,
        policy=policy,
        stale_days=stale_days,
        compare_media_last_modified=compare_media_last_modified,
        limit=limit,
        after_media_id=after_media_id,
    )
