"""Sync v2 outbox sweep: publish what owners saved outside the log when no request did.

#3182, Wave 12 lane 12D (sync doc §4.2). A completion saved without a Sync
selection records, in its own ChaChaNotes transaction, the objects it still has
to publish (``db.sync_outbox``). They are drained inline after the save, then at
the start of the owner's next device push or pull, and, when neither ran or
both left rows pending (a blocked dataset, a busy fence, a Sync outage), by this
sweep. Settings, read through ``core/config_sections/sync_outbox.py``:

* ``SYNC_V2_OUTBOX_DRAIN_ENABLED``: on by default, off under pytest like the
  Notes Trash job;
* ``SYNC_V2_OUTBOX_DRAIN_INTERVAL_SEC`` (300, at least 30);
* ``SYNC_V2_OUTBOX_DRAIN_BATCH`` (200, 1 to 1000): rows per owner per pass;
* ``SYNC_V2_OUTBOX_STALE_WARN_SEC`` (86400, 60 to a year): a row still
  pending that long after it was saved is logged once as a warning.

Owners are walked as the Trash job walks them (``chacha_owner_sweep.py``). An
owner without an active Sync profile is passed over before their ChaChaNotes is
opened: the lookup reads only the owner's Sync storage, which in multi-user mode
is a per-owner file, so an owner who never used Sync costs one file check. An
owner whose lookup fails is skipped and retried on the next pass without calling
the drain, which would drop the rows as having no profile. A lookup refused by
the configuration (a shared Sync store in multi-user mode) would refuse every
owner alike, so it ends the pass with one warning. Every process runs
the sweep; two drains of one owner publish nothing twice (the drain publishes by
object id), and within a process an owner another drain is draining is left to
it (``core/Sync/v2/outbox_drainer.py``).
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.config_sections.sync_outbox import load_sync_outbox_drain_config
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.Sync.v2.errors import SyncStoreConfigurationError
from tldw_Server_API.app.core.Sync.v2.outbox import SyncOutboxDrainResult
from tldw_Server_API.app.core.Sync.v2.outbox_drainer import (
    drain_owner_outbox,
    release_owner_drain,
    try_claim_owner_drain,
)
from tldw_Server_API.app.services.chacha_owner_sweep import (
    OWNER_PAGE_SIZE,
    OpenOwnerDatabase,
    OwnerPage,
    iter_owner_ids,
)
from tldw_Server_API.app.services.chacha_owner_sweep import authnz_owner_page as _authnz_owner_page
from tldw_Server_API.app.services.chacha_owner_sweep import open_owner_chacha_database as _open_owner_database
from tldw_Server_API.app.services.chacha_owner_sweep import wait_for_next_pass as _wait_for_next_pass

ResolveSyncService = Callable[[str], Any]

_OWNER_PAGE_SIZE = OWNER_PAGE_SIZE

# Every process runs the sweep. Started together, their drains of each owner would queue on
# the owner's projection fence, so each waits a random part of the interval before its first pass.
START_JITTER_FRACTION = 0.25


@dataclass(frozen=True)
class SyncOutboxDrainPassResult:
    """What one sweep did across all owners.

    ``owners`` counts the owners with an active Sync profile and a ChaChaNotes
    database the pass reached, including those whose drain failed or was left
    to another drain (``busy_owners``). ``failed_owners`` were skipped because
    their Sync lookup, their database or their drain failed; they are retried on
    the next pass. The row counts add up the drains' own results.
    """

    owners: int = 0
    published: int = 0
    dropped: int = 0
    failed_rows: int = 0
    pending: int = 0
    failed_owners: int = 0
    busy_owners: int = 0


async def run_sync_outbox_drain_pass(
    *,
    batch_size: int,
    list_owner_page: OwnerPage,
    open_owner_db: OpenOwnerDatabase,
    resolve_sync_service: ResolveSyncService,
    stale_warn_sec: int | None = None,
    stale_warned: set[tuple[str, int]] | None = None,
    now: datetime | None = None,
    stop_event: asyncio.Event | None = None,
) -> SyncOutboxDrainPassResult:
    """Drain up to ``batch_size`` outbox rows of every owner with an active Sync profile, once.

    For each owner, ``resolve_sync_service`` (the owner id as text) answers the
    owner's active service, or ``None`` when they have no Sync storage or no
    active profile; such an owner is passed over before ``open_owner_db`` is
    called. ``open_owner_db`` answers ``None`` for an owner without a
    ChaChaNotes database, who is passed over too.

    With ``stale_warn_sec``, an owner's oldest pending row saved longer ago than
    that is logged as a warning, once per row for as long as ``stale_warned``
    (the rows already warned about) is kept. ``stop_event`` is checked before
    every owner.
    """
    owners = published = dropped = failed_rows = pending = failed_owners = busy_owners = 0
    stale_before = None
    if stale_warn_sec is not None:
        stale_before = (now or datetime.now(timezone.utc)) - timedelta(seconds=stale_warn_sec)
    warned = stale_warned if stale_warned is not None else set()

    def stop_requested() -> bool:
        return stop_event is not None and stop_event.is_set()

    async for owner in iter_owner_ids(list_owner_page, page_size=_OWNER_PAGE_SIZE, stop_requested=stop_requested):
        owner_id = str(owner)
        try:
            sync_service = await asyncio.to_thread(resolve_sync_service, owner_id)
            if sync_service is None:
                continue
            db = await open_owner_db(owner)
        except SyncStoreConfigurationError as exc:
            failed_owners += 1
            logger.bind(error_type=type(exc).__name__).warning(
                "sync_outbox_drain: the configuration refuses Sync for owner {} and so for every owner; "
                "this pass stops, and the next one retries.",
                owner_id,
            )
            break
        except Exception as exc:  # noqa: BLE001 - one owner's failure must not stop the others
            failed_owners += 1
            _log_owner_skipped(owner_id, exc)
            continue
        if db is None:
            continue
        owners += 1
        if not try_claim_owner_drain(owner_id):
            busy_owners += 1
            continue
        try:
            result = await asyncio.to_thread(
                _drain_owner,
                db,
                owner_id=owner_id,
                sync_service=sync_service,
                batch_size=batch_size,
                stale_before=stale_before,
                stale_warned=warned,
            )
        except Exception as exc:  # noqa: BLE001 - one owner's failure must not stop the others
            failed_owners += 1
            _log_owner_skipped(owner_id, exc)
            continue
        finally:
            release_owner_drain(owner_id)
        published += result.published
        dropped += result.dropped
        failed_rows += result.failed
        pending += result.pending
    return SyncOutboxDrainPassResult(
        owners=owners,
        published=published,
        dropped=dropped,
        failed_rows=failed_rows,
        pending=pending,
        failed_owners=failed_owners,
        busy_owners=busy_owners,
    )


def _drain_owner(
    db: Any,
    *,
    owner_id: str,
    sync_service: Any,
    batch_size: int,
    stale_before: datetime | None,
    stale_warned: set[tuple[str, int]],
) -> SyncOutboxDrainResult:
    """Drain one owner on this worker thread, in its own ChaChaNotes operation.

    The operation scope gives the thread an owned PostgreSQL checkout that is
    returned when the owner is done, instead of a thread-local connection kept
    by the worker thread; ``drain_owner_outbox`` commits the outbox writes
    before it goes back. The stale-row check after it is a warning only: when
    it fails, the drain's result still counts.
    """
    with chacha_operation(independent=True):
        result = drain_owner_outbox(db, owner_id=owner_id, sync_service=sync_service, limit=batch_size)
        if stale_before is not None and result != SyncOutboxDrainResult():
            try:
                _warn_if_stale(db, owner_id, stale_before, stale_warned)
            except Exception as exc:  # noqa: BLE001 - the rows are already drained; only the warning is lost
                logger.bind(error_type=type(exc).__name__).warning(
                    "sync_outbox_drain: owner {}'s stale-row check failed ({}); retried on the next pass",
                    owner_id,
                    type(exc).__name__,
                )
    return result


def _warn_if_stale(db: Any, owner_id: str, stale_before: datetime, warned: set[tuple[str, int]]) -> None:
    """Warn once about the owner's oldest pending row when it was saved before ``stale_before``."""
    oldest = db.sync_outbox.list_pending(owner_id, 1)
    if not oldest:
        return
    row = oldest[0]
    saved_at = _as_utc(row["created_at"])
    key = (owner_id, int(row["seq"]))
    if saved_at is None or saved_at >= stale_before or key in warned:
        return
    warned.add(key)
    logger.warning(
        "Sync outbox: owner {} row {} ({} {}) saved at {} still waits to be published "
        "(attempts={}, last error {}); check the owner's Sync dataset for an unresolved conflict.",
        owner_id,
        row["seq"],
        row["domain"],
        row["object_id"],
        row["created_at"],
        row["attempts"],
        row["last_error_code"],
    )


def _as_utc(value: Any) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def _log_owner_skipped(owner_id: str, exc: Exception) -> None:
    logger.bind(error_type=type(exc).__name__).warning(
        "sync_outbox_drain: owner {} skipped ({}); retried on the next pass", owner_id, type(exc).__name__
    )


async def run_sync_outbox_drain_loop(stop_event: asyncio.Event) -> None:
    """Run a sweep soon and then every ``SYNC_V2_OUTBOX_DRAIN_INTERVAL_SEC`` until stopped.

    The first pass waits a random part (up to ``START_JITTER_FRACTION``) of the
    interval, so processes started together do not sweep together.
    """
    from tldw_Server_API.app.core.Sync.v2.server_origin import get_active_server_origin_sync_service_for_user

    config = load_sync_outbox_drain_config()
    logger.info(
        "Starting Sync v2 outbox drain worker: interval={}s batch={} stale_warn={}s",
        config.interval_sec,
        config.batch_size,
        config.stale_warn_sec,
    )
    list_owner_page: OwnerPage | None = None
    stale_warned: set[tuple[str, int]] = set()
    start_delay = random.SystemRandom().uniform(0, config.interval_sec * START_JITTER_FRACTION)
    await _wait_for_next_pass(stop_event, start_delay)
    while not stop_event.is_set():
        try:
            if list_owner_page is None:
                # Inside the try: AuthNZ may not be ready yet, and the next pass retries.
                list_owner_page = await _authnz_owner_page()
            result = await run_sync_outbox_drain_pass(
                batch_size=config.batch_size,
                list_owner_page=list_owner_page,
                open_owner_db=_open_owner_database,
                resolve_sync_service=get_active_server_origin_sync_service_for_user,
                stale_warn_sec=config.stale_warn_sec,
                stale_warned=stale_warned,
                stop_event=stop_event,
            )
            if result.published or result.dropped or result.failed_rows or result.pending or result.failed_owners:
                logger.info(
                    "Sync v2 outbox drain published={} dropped={} failed_rows={} pending={} owners={} "
                    "failed_owners={} busy_owners={}",
                    result.published,
                    result.dropped,
                    result.failed_rows,
                    result.pending,
                    result.owners,
                    result.failed_owners,
                    result.busy_owners,
                )
        except Exception as exc:  # noqa: BLE001 - retry AuthNZ and database outages on the next pass
            logger.bind(error_type=type(exc).__name__).warning("sync_outbox_drain: pass failed; retried next pass")
        await _wait_for_next_pass(stop_event, config.interval_sec)


__all__ = [
    "START_JITTER_FRACTION",
    "SyncOutboxDrainPassResult",
    "run_sync_outbox_drain_loop",
    "run_sync_outbox_drain_pass",
]
