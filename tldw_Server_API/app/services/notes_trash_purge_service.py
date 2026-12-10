"""Notes Trash retention: permanently delete notes that stayed in Trash past the retention window.

NL-06, decision 28 of #3101 (ADR-142 §5). Settings, read through
``core/config_sections/notes.py``:

* ``NOTES_TRASH_PURGE_ENABLED``: on by default, off under pytest like the storage
  cleanup worker;
* ``NOTES_TRASH_RETENTION_DAYS`` (30): 0 or less turns the job off;
* ``NOTES_TRASH_PURGE_INTERVAL_SEC`` (86400);
* ``NOTES_TRASH_PURGE_BATCH`` (200): notes per owner per query.

Owners come from AuthNZ (``list_owner_ids_page``) and each owner's database is
opened the Postgres-aware way. Every note goes through
``core/Notes/trash_purge.purge_trashed_note``, so Sync v2 devices are told under
the #3198 rule and Sync never blocks a purge.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.config_sections.notes import load_notes_trash_purge_config
from tldw_Server_API.app.core.Notes.trash_purge import NotesTrashPurgeResult, purge_trashed_notes

OwnerPage = Callable[[int | None, int], Awaitable[list[int]]]
OpenOwnerDatabase = Callable[[int], Awaitable[Any | None]]
ResolveSyncService = Callable[[str], Any]

_OWNER_PAGE_SIZE = 100


@dataclass(frozen=True)
class NotesTrashPurgePassResult:
    """What one pass did across all owners."""

    owners: int
    purged: int
    published: int
    failed_owners: int
    failed_notes: int = 0
    deferred: int = 0


def trash_cutoff(now: datetime, retention_days: int) -> str:
    """Return the ISO 8601 UTC instant before which a note in Trash has expired."""
    cutoff = (now - timedelta(days=retention_days)).astimezone(timezone.utc)
    return cutoff.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def purge_owner_trash(
    db: Any,
    *,
    owner_id: str,
    cutoff: str,
    batch_size: int,
    sync_service: Any | None,
    stop_requested: Callable[[], bool] = lambda: False,
) -> NotesTrashPurgeResult:
    """Purge one owner's expired Trash, a batch at a time, until none is left.

    Batches page by ``(last_modified, id)``, so a note left in Trash (skipped, or
    failed and logged) is not listed again in this run and the notes after it
    still go. It is tried again on the next pass.
    """
    total = NotesTrashPurgeResult()
    after: tuple[Any, str] | None = None
    while not stop_requested():
        candidates = db.note_store.list_trash_purge_candidates(older_than=cutoff, limit=batch_size, after=after)
        if not candidates:
            break
        total.extend(
            purge_trashed_notes(
                db,
                user_id=owner_id,
                candidates=candidates,
                reason="retention_purged",
                sync_service=sync_service,
                # Unattended: a note Sync cannot publish now waits for the next pass.
                defer_unpublished=True,
                stop_requested=stop_requested,
            )
        )
        if len(candidates) < batch_size:
            break
        after = (candidates[-1]["last_modified"], str(candidates[-1]["id"]))
    return total


async def run_notes_trash_purge_pass(
    *,
    now: datetime,
    retention_days: int,
    batch_size: int,
    list_owner_page: OwnerPage,
    open_owner_db: OpenOwnerDatabase,
    resolve_sync_service: ResolveSyncService,
    stop_event: asyncio.Event | None = None,
) -> NotesTrashPurgePassResult:
    """Purge every owner's expired Trash once.

    An owner whose database or Sync lookup fails is skipped and retried on the
    next pass; the others go on. Purging without knowing whether Sync is active
    could leave synced devices holding a note the server no longer has. An
    owner ``open_owner_db`` answers ``None`` for has no notes database and is
    passed over. ``stop_event`` is checked before every owner and every note.
    """
    cutoff = trash_cutoff(now, retention_days)
    owners = purged = published = failed = failed_notes = deferred = 0
    after_id: int | None = None

    def stop_requested() -> bool:
        return stop_event is not None and stop_event.is_set()

    while not stop_requested():
        page = await list_owner_page(after_id, _OWNER_PAGE_SIZE)
        for owner in page:
            if stop_requested():
                break
            owners += 1
            try:
                db = await open_owner_db(owner)
                if db is None:
                    continue
                sync_service = await asyncio.to_thread(resolve_sync_service, str(owner))
                result = await asyncio.to_thread(
                    _purge_and_release,
                    db,
                    owner_id=str(owner),
                    cutoff=cutoff,
                    batch_size=batch_size,
                    sync_service=sync_service,
                    stop_requested=stop_requested,
                )
            except Exception as exc:  # noqa: BLE001 - one owner's failure must not stop the others
                failed += 1
                logger.bind(error_type=type(exc).__name__).warning(
                    "notes_trash_purge: owner skipped; retried on the next pass"
                )
                continue
            purged += len(result.purged_ids)
            published += len(result.published_ids)
            failed_notes += len(result.failed_ids)
            deferred += len(result.deferred_ids)
        if len(page) < _OWNER_PAGE_SIZE:
            break
        after_id = page[-1]
    return NotesTrashPurgePassResult(
        owners=owners,
        purged=purged,
        published=published,
        failed_owners=failed,
        failed_notes=failed_notes,
        deferred=deferred,
    )


async def run_notes_trash_purge_loop(stop_event: asyncio.Event) -> None:
    """Run a pass now and then every ``NOTES_TRASH_PURGE_INTERVAL_SEC`` until stopped."""
    config = load_notes_trash_purge_config()
    if config.retention_days <= 0:
        logger.info("Notes Trash retention is off (NOTES_TRASH_RETENTION_DAYS <= 0)")
        return
    from tldw_Server_API.app.core.Sync.v2.server_origin import get_active_server_origin_sync_service_for_user

    logger.info(
        "Starting Notes Trash retention worker: retention_days={} interval={}s batch={}",
        config.retention_days,
        config.interval_sec,
        config.batch_size,
    )
    # Every process runs this worker and starts a pass at boot, with no jitter (the
    # other cleanup workers in startup_cleanup_workers.py start the same way). Two
    # processes purging the same note is safe: the guarded purge checks the Trash
    # version, and a Sync tombstone builds on the state it read, so the second purge
    # skips the note and publishes nothing (core/Notes/trash_purge.py).
    list_owner_page: OwnerPage | None = None
    while not stop_event.is_set():
        try:
            if list_owner_page is None:
                # Inside the try: AuthNZ may not be ready yet, and the next pass retries.
                list_owner_page = await _authnz_owner_page()
            result = await run_notes_trash_purge_pass(
                now=datetime.now(timezone.utc),
                retention_days=config.retention_days,
                batch_size=config.batch_size,
                list_owner_page=list_owner_page,
                open_owner_db=_open_owner_database,
                resolve_sync_service=get_active_server_origin_sync_service_for_user,
                stop_event=stop_event,
            )
            if result.purged or result.failed_owners or result.failed_notes or result.deferred:
                logger.info(
                    "Notes Trash retention purged={} published={} deferred={} owners={} failed_owners={} "
                    "failed_notes={}",
                    result.purged,
                    result.published,
                    result.deferred,
                    result.owners,
                    result.failed_owners,
                    result.failed_notes,
                )
        except Exception as exc:  # noqa: BLE001 - retry AuthNZ and database outages on the next pass
            logger.bind(error_type=type(exc).__name__).warning("notes_trash_purge: pass failed; retried next pass")
        await _wait_for_next_pass(stop_event, config.interval_sec)


async def _wait_for_next_pass(stop_event: asyncio.Event, interval_sec: int) -> None:
    """Sleep until the next pass, or until the worker is asked to stop."""
    try:
        await asyncio.wait_for(stop_event.wait(), timeout=interval_sec)
    except asyncio.TimeoutError:
        pass


def _purge_and_release(db: Any, **kwargs: Any) -> NotesTrashPurgeResult:
    """Run one owner's purge on this worker thread and release the thread's connection."""
    try:
        return purge_owner_trash(db, **kwargs)
    finally:
        release = getattr(db, "release_context_connection", None)
        if callable(release):
            try:
                release()
            except Exception:  # noqa: BLE001 - releasing a pooled connection is best effort
                logger.debug("notes_trash_purge: connection release skipped")


async def _authnz_owner_page() -> OwnerPage:
    from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo

    users = await AuthnzUsersRepo.from_pool()

    async def page(after_id: int | None, limit: int) -> list[int]:
        rows = await users.list_owner_ids_page(after_id=after_id, limit=limit)
        return [int(row["id"]) for row in rows]

    return page


async def _open_owner_database(owner: int) -> Any | None:
    """Open the owner's ChaChaNotes database, or return ``None`` when the owner has none.

    On SQLite an owner who never used Notes or chats has no ChaChaNotes file, so
    no note is in their Trash. Opening it through ``get_chacha_db_for_user_id``
    would create the file, seed the bundled character and take a slot in the
    instance cache, so such an owner is passed over.

    On PostgreSQL every owner's rows live in one shared database, so the open
    creates no database. It still seeds the bundled character, as any first open
    does. A cheaper check would read the owner's rows from outside the owner's
    session, which the per-owner row-level security policies scope out.
    """
    from tldw_Server_API.app.core.Character_Chat.chacha_db_provider import get_chacha_db_for_user_id

    if await asyncio.to_thread(_sqlite_notes_database_missing, int(owner)):
        return None
    return await get_chacha_db_for_user_id(int(owner), client_id=str(owner))


def _sqlite_notes_database_missing(owner: int) -> bool:
    """On SQLite, whether the owner's ChaChaNotes file does not exist; never creates a directory."""
    from tldw_Server_API.app.core.DB_Management import DB_Manager
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

    if DB_Manager.content_db_settings.backend_type != BackendType.SQLITE:
        return False
    owner_dir = DatabasePaths.resolve_user_base_directory(owner)
    return not (owner_dir / DatabasePaths.CHACHA_DB_NAME).is_file()


__all__ = [
    "NotesTrashPurgePassResult",
    "purge_owner_trash",
    "run_notes_trash_purge_loop",
    "run_notes_trash_purge_pass",
    "trash_cutoff",
]
