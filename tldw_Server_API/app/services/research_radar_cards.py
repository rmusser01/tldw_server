"""Lifecycle worker for Radar card reconciliation and exclusive Jobs, once an operator names a model."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from loguru import logger

from tldw_Server_API.app.core.AuthNZ import blocked_owners
from tldw_Server_API.app.core.DB_Management.research_radar import radar_activity
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.testing import env_flag_enabled
from tldw_Server_API.app.core.Utils.radar_card_config import settings
from tldw_Server_API.app.services.lifecycle_worker_specs import (
    ShutdownPhase,
    WorkerLifecycleContext,
    WorkerSpec,
    stop_event_worker_spec,
)
from tldw_Server_API.app.services.startup_cleanup_workers import maintenance_worker_default


def _configured() -> bool:
    """Load no card machinery until Radar is on and an operator has named a model."""
    if not env_flag_enabled("RESEARCH_RADAR_ENABLED", default=True) or not all(settings().values()):
        return False
    from tldw_Server_API.app.core.Watchlists import academic_monitor

    return academic_monitor.enabled()


def _enabled(context: WorkerLifecycleContext) -> bool:
    return maintenance_worker_default(context) and _configured()


def _reconcile(owner: int, place: Any, manager: Any) -> None:
    from tldw_Server_API.app.core.DB_Management.research_radar_cards import CardStore
    from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
    from tldw_Server_API.app.core.Watchlists.academic_card_jobs import dispatch

    if blocked_owners.owner_blocked(owner):
        return
    with scoped_context(user_id=owner, is_admin=False):
        if not radar_activity(owner, place, datetime.now(timezone.utc))[0]:
            return
        dispatch(CardStore(WatchlistsDatabase.for_user(owner)), manager)


async def run_card_worker(stop: asyncio.Event) -> None:
    """Poll Jobs independently of the collection loop. Each pass offers one card per owner."""
    from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerSDK
    from tldw_Server_API.app.core.Jobs.worker_utils import jobs_manager_from_env
    from tldw_Server_API.app.core.Watchlists import academic_card_jobs as cards
    from tldw_Server_API.app.services.watchlist_output_enrichment_recovery import _owners

    manager = jobs_manager_from_env()
    sdk = WorkerSDK(
        manager,
        WorkerConfig(
            domain=cards.DOMAIN,
            queue="default",
            worker_id=f"radar-{uuid4().hex}",
            lease_seconds=120,
            bind_completion_token=True,
        ),
    )

    async def handle(job: dict[str, Any]) -> dict[str, Any]:
        return await cards.process(job, manager)

    # Stores keep one connection per thread, so visit every owner from the same one.
    visitor = ThreadPoolExecutor(1, "radar-cards")
    poller = asyncio.create_task(sdk.run(handler=handle, job_type=cards.JOB_TYPE))
    try:
        while not stop.is_set() and not poller.done() and _configured():
            try:
                async for owner, place, _ in _owners():
                    if stop.is_set() or poller.done() or not _configured():
                        return
                    try:
                        await asyncio.get_running_loop().run_in_executor(visitor, _reconcile, owner, place, manager)
                    except Exception as exc:  # noqa: BLE001 - isolate catalog failures per owner.
                        logger.bind(error_type=type(exc).__name__).warning("Radar card dispatch deferred")
            except Exception as exc:  # noqa: BLE001 - discovery can resume on the next pass.
                logger.bind(error_type=type(exc).__name__).warning("Radar card inventory deferred")
            try:
                await asyncio.wait_for(stop.wait(), timeout=30)
            except asyncio.TimeoutError:
                continue
    finally:
        sdk.stop()
        visitor.shutdown(wait=False)
        await poller


def provide_radar_card_specs(_context: WorkerLifecycleContext) -> tuple[WorkerSpec, ...]:
    """Register as a Jobs poller so shutdown quiesces it before storage teardown."""
    return (
        stop_event_worker_spec(
            name="research_radar_cards",
            category="jobs",
            phase=ShutdownPhase.JOB_POLLER_QUIESCE,
            worker_service=run_card_worker,
            enabled=_enabled,
        ),
    )
