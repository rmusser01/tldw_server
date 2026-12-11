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
the #3198 rule; a note Sync cannot publish yet waits for a later pass.

Grace period (owner decision, 2026-12-10). The server records when the job first
ran, in ``Databases/notes_trash_retention.json``, and keeps that date when the
job is turned off and on again. Nothing is purged until the retention window has
passed since then, so notes already in Trash at the upgrade get the full window
from the first run; notes trashed later follow the normal rule. The record is
server-level because ChaChaNotes has no per-owner settings table to hold it, and
the AuthNZ ``admin_settings`` table exists only on SQLite; the ``Databases``
directory is persisted in every deployment, like the Admin ``system_ops.json``
store kept there.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.config_sections.notes import load_notes_trash_purge_config
from tldw_Server_API.app.core.Notes.trash_purge import NotesTrashPurgeResult, purge_trashed_notes

OwnerPage = Callable[[int | None, int], Awaitable[list[int]]]
OpenOwnerDatabase = Callable[[int], Awaitable[Any | None]]
ResolveSyncService = Callable[[str], Any]

_OWNER_PAGE_SIZE = 100
_RETENTION_MARKER_NAME = "notes_trash_retention.json"


@dataclass(frozen=True)
class NotesTrashPurgePassResult:
    """What one pass did across all owners.

    ``owners`` counts the owners with a notes database the pass reached,
    including those that failed; owners without one are not counted.

    ``deferred`` notes wait for Sync to publish their tombstone; ``skipped``
    ones changed while they were purged (restored, edited on a device, or purged
    by another process). Both stay in Trash. ``grace_until`` is set, and nothing
    was purged, while the grace period after the job first ran lasts.
    """

    owners: int
    purged: int
    published: int
    failed_owners: int
    failed_notes: int = 0
    deferred: int = 0
    skipped: int = 0
    grace_until: datetime | None = None


def trash_cutoff(now: datetime, retention_days: int) -> str:
    """Return the ISO 8601 UTC instant before which a note in Trash has expired."""
    cutoff = (now - timedelta(days=retention_days)).astimezone(timezone.utc)
    return cutoff.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def retention_started_at(now: datetime, *, path: Path) -> datetime:
    """Return when Trash retention first ran on this server, recording ``now`` if it never did.

    The record is created once and never rewritten: turning the job off and on
    again, or a restart, keeps the first date. It is written in full to a staged
    file and then hard-linked into place, which fails if the record exists, so
    it only ever appears complete: a reader never sees it half-written, a crash
    leaves no record (and the next pass records one), and when two processes
    start at once the first link wins and the other reads its date.

    Raises:
        ValueError: The record exists but cannot be read; no note is purged until
            it is fixed or removed.
        OSError: The record cannot be created.
    """
    try:
        return _read_retention_marker(path)
    except FileNotFoundError:
        pass
    started = now.astimezone(timezone.utc)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, staged_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    staged = Path(staged_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump({"first_enabled_at": started.isoformat()}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(staged, path)
        except FileExistsError:
            return _read_retention_marker(path)
    finally:
        staged.unlink(missing_ok=True)
    logger.info("Notes Trash retention first ran at {}; notes already in Trash get the full window from then", started)
    return started


def _read_retention_marker(path: Path) -> datetime:
    raw = path.read_text(encoding="utf-8")
    try:
        started = datetime.fromisoformat(str(json.loads(raw)["first_enabled_at"]))
    except (ValueError, KeyError, TypeError) as exc:
        logger.warning("Notes Trash retention: {} cannot be read; nothing is purged until it is fixed or removed", path)
        raise ValueError(f"Unreadable Notes Trash retention record: {path}") from exc
    return started if started.tzinfo is not None else started.replace(tzinfo=timezone.utc)


def _retention_marker_path() -> Path:
    from tldw_Server_API.app.core.Utils.Utils import get_database_dir

    return Path(get_database_dir()) / _RETENTION_MARKER_NAME


def purge_owner_trash(
    db: Any,
    *,
    owner_id: str,
    cutoff: str,
    batch_size: int,
    sync_service: Any | None,
    stop_requested: Callable[[], bool] = lambda: False,
    overdue_before: str | None = None,
) -> NotesTrashPurgeResult:
    """Purge one owner's expired Trash, a batch at a time, until none is left.

    Batches page by ``(last_modified, id)``, so a note left in Trash (skipped, or
    failed and logged) is not listed again in this run and the notes after it
    still go. It is tried again on the next pass.

    A deferred note is logged at INFO by the purge. One that went to Trash
    before ``overdue_before`` (the pass sets twice the retention window) is
    logged once more as a WARNING, since deferral alone never ends.
    """
    total = NotesTrashPurgeResult()
    after: tuple[Any, str] | None = None
    while not stop_requested():
        candidates = db.note_store.list_trash_purge_candidates(older_than=cutoff, limit=batch_size, after=after)
        if not candidates:
            break
        batch = purge_trashed_notes(
            db,
            user_id=owner_id,
            candidates=candidates,
            reason="retention_purged",
            sync_service=sync_service,
            # Unattended: a note Sync cannot publish now waits for the next pass.
            defer_unpublished=True,
            stop_requested=stop_requested,
        )
        if overdue_before is not None and batch.deferred_ids:
            _warn_overdue_deferrals(owner_id, candidates, batch.deferred_ids, overdue_before)
        total.extend(batch)
        if len(candidates) < batch_size:
            break
        after = (candidates[-1]["last_modified"], str(candidates[-1]["id"]))
    return total


def _warn_overdue_deferrals(
    owner_id: str, candidates: list[dict[str, Any]], deferred_ids: list[str], overdue_before: str
) -> None:
    limit = _as_utc(overdue_before)
    trashed_at = {str(candidate["id"]): _as_utc(candidate.get("last_modified")) for candidate in candidates}
    for note_id in deferred_ids:
        went_to_trash = trashed_at.get(note_id)
        if limit is not None and went_to_trash is not None and went_to_trash < limit:
            logger.warning(
                "Notes Trash retention: note {} of owner {} is more than twice the retention window past its "
                "trash time and still waits for Sync to publish its purge; check the owner's Sync dataset "
                "for an unresolved conflict or an envelope that never applied.",
                note_id,
                owner_id,
            )


def _as_utc(value: Any) -> datetime | None:
    """Read a stored ``last_modified`` (ISO text on SQLite, a datetime on PostgreSQL) as aware UTC."""
    if isinstance(value, datetime):
        parsed = value
    else:
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError:
            return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


async def run_notes_trash_purge_pass(
    *,
    now: datetime,
    retention_days: int,
    batch_size: int,
    list_owner_page: OwnerPage,
    open_owner_db: OpenOwnerDatabase,
    resolve_sync_service: ResolveSyncService,
    first_run_at: datetime,
    stop_event: asyncio.Event | None = None,
) -> NotesTrashPurgePassResult:
    """Purge every owner's expired Trash once.

    A note goes when both its ``last_modified`` and ``first_run_at`` (when the
    job first ran, from :func:`retention_started_at`) are older than the cutoff. Until the window has
    passed since the first run, nothing is purged and no owner is opened.

    An owner whose database or Sync lookup fails is skipped and retried on the
    next pass; the others go on. Purging without knowing whether Sync is active
    could leave synced devices holding a note the server no longer has. An
    owner ``open_owner_db`` answers ``None`` for has no notes database and is
    passed over and not counted in ``owners``. ``stop_event`` is checked before
    every owner and every note.
    """
    if first_run_at > now - timedelta(days=retention_days):
        return NotesTrashPurgePassResult(
            owners=0,
            purged=0,
            published=0,
            failed_owners=0,
            grace_until=first_run_at + timedelta(days=retention_days),
        )
    cutoff = trash_cutoff(now, retention_days)
    owners = purged = published = failed = failed_notes = deferred = skipped = 0
    after_id: int | None = None

    def stop_requested() -> bool:
        return stop_event is not None and stop_event.is_set()

    while not stop_requested():
        page = await list_owner_page(after_id, _OWNER_PAGE_SIZE)
        for owner in page:
            if stop_requested():
                break
            try:
                db = await open_owner_db(owner)
            except Exception as exc:  # noqa: BLE001 - one owner's failure must not stop the others
                owners += 1
                failed += 1
                _log_owner_skipped(exc)
                continue
            if db is None:
                continue
            owners += 1
            try:
                sync_service = await asyncio.to_thread(resolve_sync_service, str(owner))
                result = await asyncio.to_thread(
                    _purge_and_release,
                    db,
                    owner_id=str(owner),
                    cutoff=cutoff,
                    overdue_before=trash_cutoff(now, 2 * retention_days),
                    batch_size=batch_size,
                    sync_service=sync_service,
                    stop_requested=stop_requested,
                )
            except Exception as exc:  # noqa: BLE001 - one owner's failure must not stop the others
                failed += 1
                _log_owner_skipped(exc)
                continue
            purged += len(result.purged_ids)
            published += len(result.published_ids)
            failed_notes += len(result.failed_ids)
            deferred += len(result.deferred_ids)
            skipped += len(result.skipped_ids)
        if len(page) < _OWNER_PAGE_SIZE:
            break
        after_id = page[-1]
    return NotesTrashPurgePassResult(
        owners=owners,
        purged=purged,
        published=published,
        failed_owners=failed,
        failed_notes=failed_notes,
        skipped=skipped,
        deferred=deferred,
    )


def _log_owner_skipped(exc: Exception) -> None:
    logger.bind(error_type=type(exc).__name__).warning("notes_trash_purge: owner skipped; retried on the next pass")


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
    marker_path = _retention_marker_path()
    while not stop_event.is_set():
        try:
            now = datetime.now(timezone.utc)
            started_at = await asyncio.to_thread(retention_started_at, now, path=marker_path)
            if list_owner_page is None:
                # Inside the try: AuthNZ may not be ready yet, and the next pass retries.
                list_owner_page = await _authnz_owner_page()
            result = await run_notes_trash_purge_pass(
                now=now,
                first_run_at=started_at,
                retention_days=config.retention_days,
                batch_size=config.batch_size,
                list_owner_page=list_owner_page,
                open_owner_db=_open_owner_database,
                resolve_sync_service=get_active_server_origin_sync_service_for_user,
                stop_event=stop_event,
            )
            if result.grace_until is not None:
                logger.info(
                    "Notes Trash retention: grace period after the first run; purging starts {}",
                    result.grace_until.isoformat(),
                )
            elif result.purged or result.failed_owners or result.failed_notes or result.deferred or result.skipped:
                logger.info(
                    "Notes Trash retention purged={} published={} deferred={} skipped={} owners={} "
                    "failed_owners={} failed_notes={}",
                    result.purged,
                    result.published,
                    result.deferred,
                    result.skipped,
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
    "retention_started_at",
    "run_notes_trash_purge_pass",
    "trash_cutoff",
]
