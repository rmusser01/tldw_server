"""Periodic recovery of pending claim edits in existing workspace databases."""

from __future__ import annotations

import asyncio

from loguru import logger

from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.Claims_Extraction.claim_vector_reconciliation import deliver
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.DB_Manager import content_db_settings
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
from tldw_Server_API.app.core.DB_Management.media_db.runtime import claim_vector_work as work
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.testing import is_truthy
from tldw_Server_API.app.core.Utils.claims_owner_identity import (
    existing_sqlite_claim_owner_ids,
    is_routable_claims_owner_id_text,
)
from tldw_Server_API.app.services.lifecycle_worker_specs import (
    WorkerLifecycleContext,
    WorkerSpec,
    stop_event_worker_spec,
)
from tldw_Server_API.app.services.lifecycle_workers import ShutdownPhase


def _pending_owners(path: str | None, after: str) -> list[str]:
    with (
        scoped_context(user_id=None, is_admin=True),
        managed_media_database(
            client_id="claims_vector_discovery",
            db_path=path,
            existing_only=True,
        ) as db,
    ):
        return work.pending_owners(db, after)


def _claim_page(owner: str, path: str | None, after: str) -> list[str]:
    with (
        scoped_context(user_id=int(owner), is_admin=True),
        managed_media_database(
            client_id=owner,
            db_path=path,
            existing_only=True,
        ) as db,
    ):
        return work.pending_claims(db, owner, after)


async def _owners(stop_event: asyncio.Event):
    if stop_event.is_set():
        return
    paths: list[str | None] = [None]
    if content_db_settings.backend_type == BackendType.SQLITE:
        base = await asyncio.to_thread(DatabasePaths.resolve_user_db_base_dir)
        if stop_event.is_set():
            return
        directories = await asyncio.to_thread(existing_sqlite_claim_owner_ids, base, DatabasePaths.MEDIA_DB_NAME)
        paths = [str(base / str(directory) / DatabasePaths.MEDIA_DB_NAME) for directory in sorted(directories)]
    for path in paths:
        if stop_event.is_set():
            return
        after = ""
        try:
            while not stop_event.is_set() and (owners := await asyncio.to_thread(_pending_owners, path, after)):
                for owner in owners:
                    if stop_event.is_set():
                        return
                    if is_routable_claims_owner_id_text(owner):
                        yield owner, path
                after = owners[-1]
        except Exception as exc:  # noqa: BLE001 - continue scanning the other existing databases.
            logger.bind(error_type=type(exc).__name__).warning("Claim vector owner discovery deferred")


async def recover_once(stop_event: asyncio.Event) -> None:
    """Keyset pagination lets later owners and claims run even if an early delivery fails."""
    if stop_event.is_set() or not config.settings.get("CLAIMS_EMBED", False):
        return
    async for owner, path in _owners(stop_event):
        after = ""
        try:
            while not stop_event.is_set() and (claims := await asyncio.to_thread(_claim_page, owner, path, after)):
                for claim_uuid in claims:
                    if stop_event.is_set():
                        return
                    await asyncio.to_thread(deliver, owner, claim_uuid, path)
                after = claims[-1]
        except Exception as exc:  # noqa: BLE001 - isolate one unavailable workspace per sweep.
            logger.bind(error_type=type(exc).__name__).warning("Claim vector workspace recovery deferred")
        if stop_event.is_set():
            return


async def run_recovery(stop_event: asyncio.Event) -> None:
    """Sweep immediately after startup, then retry at one-minute intervals."""
    while not stop_event.is_set():
        try:
            await recover_once(stop_event)
        except Exception as exc:  # noqa: BLE001 - a discovery outage is retried next sweep.
            logger.bind(error_type=type(exc).__name__).warning("Claim vector recovery deferred")
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=60)
        except TimeoutError:
            continue


def _recovery_worker_enabled(context: WorkerLifecycleContext) -> bool:
    raw = context.settings.get("CLAIM_VECTOR_RECOVERY_ENABLED")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return not context.test_mode
    return raw if isinstance(raw, bool) else is_truthy(str(raw))


def provide_claim_vector_recovery_specs(_context: WorkerLifecycleContext | None = None) -> tuple[WorkerSpec, ...]:
    """Register durability recovery independently of optional rebuild and Jobs workers."""
    return (
        stop_event_worker_spec(
            name="claim_vector_recovery",
            worker_service=run_recovery,
            category="claims",
            phase=ShutdownPhase.BACKGROUND_WORKER_SHUTDOWN,
            enabled=_recovery_worker_enabled,
        ),
    )
