"""Permanent delete of notes in Trash, and what Sync v2 devices are told about it.

NL-06, decision 28 of #3101 (ADR-142 §5 as amended). A purge removes a trashed
note and its dependent rows for good. ``DELETE /notes/{id}/purge``,
``POST /notes/trash/empty``, the Trash retention job and MCP's permanent delete
all go through :func:`purge_trashed_note`.

With Sync v2 active, devices learn of a purge under the #3198 rule (D7 §5.2 Q8
with §5.4), decided per note:

* **The log already tombstoned the note** (it went to Trash through the log):
  the row is purged and nothing is published. Devices deleted their copies when
  the tombstone arrived; a second one would add nothing.
* **Sync never saw the note** (no head and no object state): the row is purged
  through ``delete_unenrolled_server_origin_objects``, which publishes an id-only
  tombstone, so a device that kept a copy outside Sync deletes it and a device
  that later pushes the id gets a push conflict that blocks nothing.
* **The log holds the note live although its row is in Trash** (trashed outside
  the log): a tombstone is captured as the delete route captures one, then the
  row is purged.

A purge a user asks for never fails because of Sync. While an unresolved
conflict blocks the dataset, for a note another dataset of the owner holds (Q9
of #3299), and when Sync itself fails, the row is purged and nothing is
published then. The unattended retention job passes ``defer_unpublished``: a
note that needs a tombstone Sync cannot take now (blocked dataset, Sync
failure) is left in Trash for its next pass instead. Earlier revisions stay in
the Sync log.

A purge that goes ahead without its tombstone because the dataset is blocked or
Sync failed records the id-only tombstone in the Sync outbox, in the purge's own
transaction (owner decision 35, #3182). The outbox drain publishes it once Sync
can take it, so a device that kept a copy deletes it then. The direct purge of a
note Sync never saw records it every time, because whether Sync takes the
tombstone is known only after the purge commits; when it was published at once,
or another dataset holds the note, the drain drops the record. Nothing is
recorded when waiting cannot help: history that never applied, or a dataset the
server front end may not write.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Iterable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

from loguru import logger

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.legacy_attachment_source import (
    legacy_attachment_base_directory,
    legacy_attachment_note_directory,
)
from tldw_Server_API.app.core.Sync.v2 import server_origin as _server_origin
from tldw_Server_API.app.core.Sync.v2.errors import SyncHeadConflictError, SyncMaterializationPredecessorError
from tldw_Server_API.app.core.Sync.v2.models import SyncDomain, SyncEnvelope, SyncObjectState
from tldw_Server_API.app.core.Sync.v2.server_origin import (
    SERVER_ORIGIN_DEVICE_ID,
    AppliedServerOriginObject,
    SyncServerOriginBaseChangedError,
    SyncServerOriginMutationNotSupportedError,
)

NotePurgeReason = Literal["user_purged", "retention_purged"]

_NOTE_DOMAIN: SyncDomain = "notes.note"
# The routing label of a published tombstone; it also keys an id-only tombstone's envelope.
_SOURCES: dict[str, str] = {"user_purged": "server_api", "retention_purged": "notes_trash_retention"}


@dataclass(frozen=True, slots=True)
class NotePurgeResult:
    """What one purge did.

    Attributes:
        purged: ``False`` when the owner has no note with the id, or when the
            purge was deferred.
        tombstone_published: A Sync tombstone was published for the purge.
        deferred: The note needs a tombstone Sync cannot take now, and the
            caller asked to wait (``defer_unpublished``); it stays in Trash.
        tombstone_queued: The purge went ahead unpublished and recorded its
            tombstone in the Sync outbox, which the drain publishes once Sync
            can take it (decision 35). Not set for a note another dataset of
            the owner holds (Q9): the drain drops that record.
    """

    purged: bool
    tombstone_published: bool
    deferred: bool = False
    tombstone_queued: bool = False


@dataclass(slots=True)
class NotesTrashPurgeResult:
    """What a purge of several notes did.

    Attributes:
        purged_ids: Notes permanently deleted.
        published_ids: Purged notes whose Sync tombstone was published.
        queued_ids: Purged notes whose Sync tombstone waits in the outbox.
        skipped_ids: Notes left alone: gone, restored, or changed since they
            were listed.
        failed_ids: Notes left in Trash because their purge raised. Each is
            logged with the owner and the error type, and the others go on.
        deferred_ids: Notes left in Trash until Sync can publish their
            tombstone (only with ``defer_unpublished``).
    """

    purged_ids: list[str] = field(default_factory=list)
    published_ids: list[str] = field(default_factory=list)
    queued_ids: list[str] = field(default_factory=list)
    skipped_ids: list[str] = field(default_factory=list)
    failed_ids: list[str] = field(default_factory=list)
    deferred_ids: list[str] = field(default_factory=list)

    def extend(self, other: NotesTrashPurgeResult) -> None:
        """Add another run's note ids to this one."""
        self.purged_ids.extend(other.purged_ids)
        self.published_ids.extend(other.published_ids)
        self.queued_ids.extend(other.queued_ids)
        self.skipped_ids.extend(other.skipped_ids)
        self.failed_ids.extend(other.failed_ids)
        self.deferred_ids.extend(other.deferred_ids)


class _NoteGone(Exception):
    """The note disappeared between the Sync check and the purge."""


@dataclass(frozen=True, slots=True)
class _OutboxTombstone:
    """The id-only tombstone a purge records in the Sync outbox, with the purge (decision 35).

    Attributes:
        owner_id: The owner whose outbox holds it.
        payload: The id-only payload, ``deleted_at`` and ``reason``; never the note's content.
    """

    owner_id: str
    payload: dict[str, object]


class _DeferRetention(Exception):
    """Roll back the direct delete when Sync could not publish it."""


class _GuardedPurge:
    """The direct delete ``delete_unenrolled_server_origin_objects`` runs inside its fence.

    It records the note's tombstone in the outbox with the purge: the Sync commit
    that would publish it comes later and may fail.
    """

    def __init__(self, db: CharactersRAGDB, note_id: str, expected_version: int, outbox: _OutboxTombstone) -> None:
        self._db = db
        self._note_id = note_id
        self._expected_version = expected_version
        self._outbox = outbox
        self.called = False
        self.retention_stack: ExitStack | None = None

    def __call__(self, _objects: Sequence[tuple[str, str]]) -> None:
        self.called = True
        if self.retention_stack is not None:
            # Acquire product locks only after the Sync fence. Retention can
            # still roll back the product and outbox if the Sync commit fails.
            self.retention_stack.enter_context(self._db.savepoint_transaction())
        if not _purge_row(self._db, self._note_id, self._expected_version, outbox=self._outbox):
            raise _NoteGone(self._note_id)


def purge_sync_service_for_user(user_id: int | str) -> Any | None:
    """Return the owner's active Sync v2 service for a purge from a request.

    A lookup failure returns ``None``, so the purge goes ahead without publishing:
    a user's purge never fails because of Sync (decision 28, Q8).
    """
    try:
        return _server_origin.get_active_server_origin_sync_service_for_user(str(user_id))
    except Exception as exc:  # noqa: BLE001 - a purge never fails because of Sync
        logger.warning(f"Notes purge: Sync lookup failed; purging without publishing ({type(exc).__name__}).")
        return None


def purge_trashed_note(
    db: CharactersRAGDB,
    *,
    user_id: str,
    note_id: str,
    expected_version: int,
    reason: NotePurgeReason,
    sync_service: Any | None,
    defer_unpublished: bool = False,
) -> NotePurgeResult:
    """Permanently delete one note in Trash and tell Sync v2 devices when they need it.

    Args:
        db: The owner's ChaChaNotes database.
        user_id: The owner.
        note_id: The note to purge.
        expected_version: The note's version in Trash (optimistic lock).
        reason: ``"user_purged"`` or ``"retention_purged"``, recorded in a
            published tombstone.
        sync_service: The owner's active Sync v2 service, or ``None``.
        defer_unpublished: For an unattended caller that runs again later. A
            note that needs a tombstone Sync cannot take now (a blocked
            dataset, a Sync failure) is left in Trash and reported
            ``deferred`` instead of purged unpublished.

    Returns:
        What the purge did. ``purged`` is ``False`` when the owner has no note
        with the id, or when it was deferred.

    Raises:
        ConflictError: The note is not in Trash, ``expected_version`` is stale,
            or the note changed in the Sync log while it was being purged.
        CharactersRAGDBError: The database failed. Sync failures are never raised.
    """

    if sync_service is None:
        result = NotePurgeResult(purged=_purge_row(db, note_id, expected_version), tombstone_published=False)
    else:
        row = db.note_store.get_note_by_id(note_id, include_deleted=True)
        if row is None:
            return NotePurgeResult(purged=False, tombstone_published=False)
        _require_purgeable(row, note_id=note_id, expected_version=expected_version)
        result = _purge_with_sync(
            db,
            sync_service,
            user_id=str(user_id),
            note_id=note_id,
            expected_version=expected_version,
            reason=reason,
            defer_unpublished=defer_unpublished,
        )
    if result.purged:
        cleanup_local_note_attachments(user_id, (note_id,))
    return result


def purge_trashed_notes(
    db: CharactersRAGDB,
    *,
    user_id: str,
    candidates: Iterable[dict[str, Any]],
    reason: NotePurgeReason,
    sync_service: Any | None,
    defer_unpublished: bool = False,
    stop_requested: Callable[[], bool] | None = None,
) -> NotesTrashPurgeResult:
    """Purge each listed note that is still in Trash at the listed version.

    Args:
        db: The owner's ChaChaNotes database.
        user_id: The owner.
        candidates: ``{"id", "version"}`` dicts, as
            ``note_store.list_trash_purge_candidates`` returns them.
        reason: Recorded in a published tombstone.
        sync_service: The owner's active Sync v2 service, or ``None``.
        defer_unpublished: As for :func:`purge_trashed_note`.
        stop_requested: Checked before each note; when it returns ``True`` the
            remaining notes are left for a later run.

    Returns:
        The purged, published, skipped and failed note ids. A note restored or
        changed since it was listed is skipped, not an error. A note whose purge
        raises anything else is recorded as failed and logged (its id, the owner
        and the error type, never its content), and the next note goes on.
    """

    result = NotesTrashPurgeResult()
    for candidate in candidates:
        if stop_requested is not None and stop_requested():
            break
        note_id = str(candidate["id"])
        try:
            outcome = purge_trashed_note(
                db,
                user_id=user_id,
                note_id=note_id,
                expected_version=int(candidate["version"]),
                reason=reason,
                sync_service=sync_service,
                defer_unpublished=defer_unpublished,
            )
        except ConflictError:
            result.skipped_ids.append(note_id)
            logger.info(
                "Notes purge: note {} of owner {} changed while it was purged and stays in Trash.", note_id, user_id
            )
            continue
        except Exception as exc:  # noqa: BLE001 - one note's failure must not stop the others
            result.failed_ids.append(note_id)
            logger.warning(
                "Notes purge: note {} of owner {} failed and stays in Trash ({}).",
                note_id,
                user_id,
                type(exc).__name__,
            )
            continue
        if outcome.deferred:
            result.deferred_ids.append(note_id)
            continue
        if not outcome.purged:
            result.skipped_ids.append(note_id)
            continue
        result.purged_ids.append(note_id)
        if outcome.tombstone_published:
            result.published_ids.append(note_id)
        if outcome.tombstone_queued:
            result.queued_ids.append(note_id)
    return result


def empty_trash(
    db: CharactersRAGDB,
    *,
    user_id: str,
    sync_service: Any | None,
) -> NotesTrashPurgeResult:
    """Permanently delete every note in the owner's Trash.

    Without Sync it is one transaction. With Sync each note is purged on its own,
    so each gets the decision of :func:`purge_trashed_note`.
    """

    if sync_service is None:
        purged_ids: list[str] = []
        db.note_store.empty_notes_trash(purged_ids_out=purged_ids)
        cleanup_local_note_attachments(user_id, purged_ids)
        return NotesTrashPurgeResult(purged_ids=purged_ids)
    return purge_trashed_notes(
        db,
        user_id=user_id,
        candidates=db.note_store.list_trash_purge_candidates(),
        reason="user_purged",
        sync_service=sync_service,
    )


def cleanup_local_note_attachments(user_id: int | str, note_ids: Sequence[str]) -> None:
    """Remove local legacy on-disk attachment directories for purged notes.

    Sync v2 content-addressed blob storage is never deleted here and remains
    governed by Sync v2 retention and GC policy (ADR-038, ADR-142).
    """
    if not note_ids:
        return
    try:
        user_root = DatabasePaths.get_user_base_directory(user_id)
        base_dir = legacy_attachment_base_directory(user_id, user_root=user_root)
        user_root_resolved = user_root.resolve()
        base_dir_resolved = base_dir.resolve()
        base_dir_resolved.relative_to(user_root_resolved)
    except (OSError, ValueError):
        return
    if not base_dir_resolved.exists():
        return
    for note_id in note_ids:
        try:
            note_dir = legacy_attachment_note_directory(
                user_id,
                note_id,
                user_root=base_dir_resolved.parent,
            ).resolve()
            note_dir.relative_to(base_dir_resolved)
            if note_dir != base_dir_resolved and note_dir.is_dir():
                # Another cleanup may take files at the same time; one missing file must not leave the rest.
                shutil.rmtree(note_dir, ignore_errors=True)
                if note_dir.exists():
                    logger.warning(f"Local attachment files remain for purged note '{note_id}'.")
        except (OSError, ValueError) as exc:
            logger.debug(f"Skipping local attachment cleanup for purged note '{note_id}': {exc}")


def remove_files_if_note_purged(db: CharactersRAGDB, *, user_id: int | str, note_id: str) -> bool:
    """Remove files just written for a note that was permanently deleted meanwhile.

    A writer calls this after its last write. A purge here and data-subject
    erasure delete the row before the files, so either their cleanup sees the new
    files or this check sees that the row is gone. A note in Trash keeps its files.

    Returns:
        ``True`` when the note no longer exists.
    """
    if db.get_note_by_id(note_id, include_deleted=True) is not None:
        return False
    # ponytail: a clip saved again under this id right here loses its files, as in a purge; lock per note if it matters.
    cleanup_local_note_attachments(user_id, (note_id,))
    return True


def _purge_with_sync(
    db: CharactersRAGDB,
    sync_service: Any,
    *,
    user_id: str,
    note_id: str,
    expected_version: int,
    reason: NotePurgeReason,
    defer_unpublished: bool,
) -> NotePurgeResult:
    source = _SOURCES[reason]
    payload = _tombstone_payload(sync_service, reason)
    outbox = _OutboxTombstone(owner_id=user_id, payload=payload)
    direct = _GuardedPurge(db, note_id, expected_version, outbox)
    published: list[tuple[SyncDomain, str]] = []
    held_elsewhere: list[tuple[SyncDomain, str]] = []
    unpublishable: Exception | None = None
    try:
        with ExitStack() as stack:
            if defer_unpublished:
                direct.retention_stack = stack
            enrolled = _server_origin.delete_unenrolled_server_origin_objects(
                sync_service,
                user_id=user_id,
                objects=[(_NOTE_DOMAIN, note_id)],
                delete=direct,
                tombstones=[
                    AppliedServerOriginObject(
                        domain=_NOTE_DOMAIN,
                        operation="tombstone",
                        object_id=note_id,
                        payload=payload,
                    )
                ],
                source=source,
                published_out=published,
                refuse_while_blocked=defer_unpublished,
                # Sync commits first. If the product transaction rolls back, the
                # applied tombstone must match the retained row for restore.
                retention_note_version=expected_version if defer_unpublished else None,
                held_elsewhere_out=held_elsewhere,
            )
            if defer_unpublished and not enrolled and not published and not held_elsewhere:
                raise _DeferRetention
    except _DeferRetention:
        return NotePurgeResult(purged=False, tombstone_published=False, deferred=True)
    except _NoteGone:
        return NotePurgeResult(purged=False, tombstone_published=False)
    except Exception as exc:  # noqa: BLE001 - a purge never fails because of Sync (decision 28, Q8)
        if direct.called:
            raise
        # Raised before any delete. A note the log already tombstoned needs no publishing, so
        # read its state before deciding.
        unpublishable = exc
    else:
        if not enrolled:
            # Sync never saw the note: it is purged, and published by id unless that was not possible.
            # Its outbox record was written with the purge; unpublished, it waits for the drain, which
            # drops it for a note another dataset holds (Q9): nothing is queued for that one.
            queued = not published and not held_elsewhere
            return NotePurgeResult(purged=True, tombstone_published=bool(published), tombstone_queued=queued)

    try:
        state = _server_origin.default_dataset_object_state(
            sync_service, user_id=user_id, domain=_NOTE_DOMAIN, object_id=note_id
        )
    except Exception as exc:  # noqa: BLE001 - a purge never fails because of Sync (decision 28, Q8)
        return _purge_unpublished(db, note_id, expected_version, exc, defer=defer_unpublished, outbox=outbox)
    if state is not None and state.deleted:
        # The log tombstoned the note when it went to Trash; devices already deleted it.
        return _purge_at_tombstone(
            db, sync_service, note_id, state.dataset_id, state.latest_server_cursor,
            expected_version, published=False, defer=defer_unpublished,
        )
    if unpublishable is not None or state is None:
        # Sync refused the purge, or holds history that was never applied, which no tombstone can build on.
        queued_outbox: _OutboxTombstone | None = outbox
        if unpublishable is not None and _history_never_applied(
            sync_service, user_id=user_id, note_id=note_id, state=state
        ):
            # Such history may still apply, but a purge must not wait on it, so the purge records
            # nothing in the outbox: the same outcome as an unblocked purge behind such a head (decision 35).
            queued_outbox = None
        return _purge_unpublished(
            db, note_id, expected_version, unpublishable, defer=defer_unpublished, outbox=queued_outbox
        )
    return _tombstone_then_purge(
        db,
        sync_service,
        user_id=user_id,
        note_id=note_id,
        expected_version=expected_version,
        state=state,
        payload=payload,
        source=source,
        defer_unpublished=defer_unpublished,
    )


def _tombstone_then_purge(
    db: CharactersRAGDB,
    sync_service: Any,
    *,
    user_id: str,
    note_id: str,
    expected_version: int,
    state: SyncObjectState,
    payload: dict[str, object],
    source: str,
    defer_unpublished: bool,
) -> NotePurgeResult:
    """The log holds the note live although its row is in Trash: tell devices, as the delete route does, then purge.

    ``state`` was read before the row is checked again here, and the tombstone
    must build on it. A device edit that lands after the first check either
    shows here (the row left Trash) or moves the state on, and the capture then
    refuses to append. So does a second purge of the same note: the first one's
    tombstone moved the state on. Either way this purge answers
    ``ConflictError`` and appends nothing.

    The log's head can also sit ahead of ``state`` with nothing changing
    concurrently: an envelope was accepted but its projection failed (or has
    not run). See :func:`_purge_behind_unapplied_head`.

    Limit: the row check and the tombstone's projection are not one
    transaction, and the projection (``tombstone_note_from_sync``) marks the row
    deleted at the tombstone's revision whatever state it is in. A change made
    outside the Sync log between the two, such as a restore that bypassed Sync,
    would be overwritten and then purged. Nothing does that today: while Sync is
    active for the owner, restores and edits go through the log and move the
    state on, which the capture refuses. A future write path that bypasses Sync
    for an enrolled note must not be added without closing this gap.
    """
    outbox = _OutboxTombstone(owner_id=user_id, payload=payload)
    current = db.note_store.get_note_by_id(note_id, include_deleted=True)
    if current is None:
        return NotePurgeResult(purged=False, tombstone_published=False)
    _require_purgeable(current, note_id=note_id, expected_version=expected_version)
    try:
        head = _server_origin.default_dataset_object_head(
            sync_service, user_id=user_id, domain=_NOTE_DOMAIN, object_id=note_id
        )
    except Exception as exc:  # noqa: BLE001 - a purge never fails because of Sync (decision 28, Q8)
        return _purge_unpublished(db, note_id, expected_version, exc, defer=defer_unpublished, outbox=outbox)
    if head is not None and head.server_cursor != state.latest_server_cursor:
        return _purge_behind_unapplied_head(
            db,
            sync_service,
            note_id=note_id,
            expected_version=expected_version,
            state=state,
            head=head,
            defer_unpublished=defer_unpublished,
        )
    try:
        captured = _server_origin.capture_server_origin_mutation(
            sync_service,
            user_id=user_id,
            domain=_NOTE_DOMAIN,
            operation="tombstone",
            object_id=note_id,
            payload=payload,
            source=source,
            expected_base_server_cursor=state.latest_server_cursor,
        )
    except (SyncServerOriginBaseChangedError, SyncHeadConflictError) as exc:
        return _after_the_head_moved(
            db,
            sync_service,
            user_id=user_id,
            note_id=note_id,
            expected_version=expected_version,
            state=state,
            defer_unpublished=defer_unpublished,
            cause=exc,
            outbox=outbox,
        )
    except Exception as exc:  # noqa: BLE001 - a purge never fails because of Sync (decision 28, Q8)
        return _purge_unpublished(db, note_id, expected_version, exc, defer=defer_unpublished, outbox=outbox)
    envelope = captured.envelope
    if envelope.base_server_cursor != state.latest_server_cursor or envelope.object_revision is None:
        raise _changed_during_purge(note_id)
    return _purge_at_tombstone(
        db, sync_service, note_id, envelope.dataset_id, envelope.server_cursor,
        envelope.object_revision, published=True, defer=defer_unpublished,
    )


def _after_the_head_moved(
    db: CharactersRAGDB,
    sync_service: Any,
    *,
    user_id: str,
    note_id: str,
    expected_version: int,
    state: SyncObjectState,
    defer_unpublished: bool,
    cause: Exception,
    outbox: _OutboxTombstone,
) -> NotePurgeResult:
    """The capture found the log moved past ``state``: a concurrent change, or an envelope that never applied."""
    try:
        now_state = _server_origin.default_dataset_object_state(
            sync_service, user_id=user_id, domain=_NOTE_DOMAIN, object_id=note_id
        )
        head = _server_origin.default_dataset_object_head(
            sync_service, user_id=user_id, domain=_NOTE_DOMAIN, object_id=note_id
        )
    except Exception as exc:  # noqa: BLE001 - a purge never fails because of Sync (decision 28, Q8)
        return _purge_unpublished(db, note_id, expected_version, exc, defer=defer_unpublished, outbox=outbox)
    if (
        now_state is None
        or now_state.latest_server_cursor != state.latest_server_cursor
        or head is None
        or head.server_cursor == state.latest_server_cursor
    ):
        raise _changed_during_purge(note_id) from cause
    return _purge_behind_unapplied_head(
        db,
        sync_service,
        note_id=note_id,
        expected_version=expected_version,
        state=state,
        head=head,
        defer_unpublished=defer_unpublished,
    )


def _purge_behind_unapplied_head(
    db: CharactersRAGDB,
    sync_service: Any,
    *,
    note_id: str,
    expected_version: int,
    state: SyncObjectState,
    head: SyncEnvelope,
    defer_unpublished: bool,
) -> NotePurgeResult:
    """The log's head is ahead of the applied state ``state``; decide from what the head is.

    * Applied: the state moved on after it was read, so a change landed
      meanwhile. ``ConflictError``.
    * A server-origin tombstone built on ``state`` (an earlier purge appended it
      and its projection failed, or has not run yet): its projection is
      completed and the row purged at its revision, so the log and the row
      agree. If it still does not apply, as for any unpublishable purge.
    * Another writer's envelope still pending: it is being applied now.
      ``ConflictError``.
    * Another envelope whose projection failed: no tombstone can build on the
      log until it applies, so as for any unpublishable purge. A purge the user
      asks for goes ahead unpublished (Q8); the job leaves the note for a later
      pass and logs it.

    Nothing is recorded in the outbox here (decision 35): the log already holds
    this purge's tombstone, or history no tombstone can build on.
    """
    if head.apply_status == "applied":
        raise _changed_during_purge(note_id)
    if (
        head.device_id == SERVER_ORIGIN_DEVICE_ID
        and head.operation == "tombstone"
        and head.base_server_cursor == state.latest_server_cursor
        and head.object_revision is not None
    ):
        try:
            applied = _server_origin.complete_server_origin_capture(sync_service, head)
        except SyncServerOriginBaseChangedError as exc:
            raise _changed_during_purge(note_id) from exc
        except Exception as exc:  # noqa: BLE001 - a purge never fails because of Sync (decision 28, Q8)
            return _purge_unpublished(db, note_id, expected_version, exc, defer=defer_unpublished, outbox=None)
        logger.info("Notes purge: completed the Sync tombstone an earlier purge of note {} left unapplied.", note_id)
        return _purge_at_tombstone(
            db, sync_service, note_id, applied.dataset_id, applied.server_cursor,
            applied.object_revision, published=True, defer=defer_unpublished,
        )
    if head.apply_status == "pending":
        raise _changed_during_purge(note_id)
    return _purge_unpublished(db, note_id, expected_version, None, defer=defer_unpublished, outbox=None)


def _history_never_applied(
    sync_service: Any, *, user_id: str, note_id: str, state: SyncObjectState | None
) -> bool:
    """The log holds history of the note that no tombstone can build on, by the outbox drain's own rule.

    That is a head ahead of the applied state ``state`` (an envelope accepted
    but never projected), or a head or state without the other. A note Sync
    never saw has neither, and its tombstone can wait. When the head cannot be
    read (Sync failed), the record waits too, and the drain decides once Sync
    can read the log.
    """
    try:
        head = _server_origin.default_dataset_object_head(
            sync_service, user_id=user_id, domain=_NOTE_DOMAIN, object_id=note_id
        )
    except Exception:  # noqa: BLE001 - a purge never fails because of Sync (decision 28, Q8)
        return False
    if head is None and state is None:
        return False
    return (
        head is None
        or state is None
        or head.apply_status != "applied"
        or head.server_cursor != state.latest_server_cursor
    )


def _purge_at_tombstone(
    db: CharactersRAGDB, service: Any, note_id: str, dataset_id: str,
    cursor: int | None, version: int | None, *, published: bool, defer: bool,
) -> NotePurgeResult:
    """Hold acceptance still through the physical delete, including after completion."""
    if cursor is None or version is None:
        raise _changed_during_purge(note_id)
    attempted = False
    purged: bool | None = None
    try:
        with service.store.projection_fence(dataset_id, [_NOTE_DOMAIN]) as guarded:
            head = guarded.get_current_head(dataset_id, _NOTE_DOMAIN, note_id)
            state = guarded.get_object_state(dataset_id, _NOTE_DOMAIN, note_id)
            if (
                head is None or head.server_cursor != cursor or head.operation != "tombstone"
                or head.apply_status != "applied" or state is None or not state.deleted
                or state.latest_server_cursor != cursor or head.payload_hash != state.object_hash
                or (head.object_revision is not None and head.object_revision != state.object_revision)
            ):
                raise _changed_during_purge(note_id)
            attempted = True
            purged = _purge_row(db, note_id, version)
    except ConflictError:
        raise
    except Exception as exc:  # noqa: BLE001 - manual purge remains best effort on Sync failure
        if purged is not None:
            # The fence was read-only. Its release cannot undo the product commit.
            logger.warning("Notes purge: tombstone fence release failed ({})", type(exc).__name__)
            return NotePurgeResult(purged=purged, tombstone_published=published)
        if attempted:
            raise
        if defer:
            return NotePurgeResult(purged=False, tombstone_published=False, deferred=True)
        logger.warning("Notes purge: tombstone fence unavailable ({})", type(exc).__name__)
        purged = _purge_row(db, note_id, version)
    return NotePurgeResult(purged=purged, tombstone_published=published)


def _purge_unpublished(
    db: CharactersRAGDB,
    note_id: str,
    expected_version: int,
    exc: Exception | None,
    *,
    defer: bool,
    outbox: _OutboxTombstone | None,
) -> NotePurgeResult:
    """Sync cannot take the tombstone the note needs: purge without it, or leave the note for a later pass.

    A dataset whose policy refuses server-origin writes will not accept one
    later either, so waiting cannot help there: the note is purged unpublished.

    A purge that goes ahead because the dataset is blocked or Sync failed (an
    ``exc`` other than that refusal) records ``outbox`` with the purge, and the
    outbox drain publishes it once Sync can take it (decision 35).
    """
    if defer and not isinstance(exc, SyncServerOriginMutationNotSupportedError):
        logger.info(
            "Notes purge: Sync cannot publish the purge of note {} now ({}); it stays in Trash for the next pass.",
            note_id,
            "unapplied history" if exc is None else type(exc).__name__,
        )
        return NotePurgeResult(purged=False, tombstone_published=False, deferred=True)
    waits = exc is not None and not isinstance(exc, SyncServerOriginMutationNotSupportedError)
    queued = outbox if waits else None
    _log_unpublished(note_id, exc, queued=queued is not None)
    purged = _purge_row(db, note_id, expected_version, outbox=queued)
    return NotePurgeResult(purged=purged, tombstone_published=False, tombstone_queued=purged and queued is not None)


def _changed_during_purge(note_id: str) -> ConflictError:
    return ConflictError(
        "The note changed on a synced device while it was being deleted permanently; it was not deleted.",
        entity="notes",
        entity_id=note_id,
    )


def _require_purgeable(row: dict[str, Any], *, note_id: str, expected_version: int) -> None:
    """Refuse, before anything reaches Sync, a note the guarded purge would refuse."""
    if not bool(row.get("deleted")):
        raise ConflictError(
            "Move the note to Trash before permanently deleting it.",
            entity="notes",
            entity_id=note_id,
        )
    current_version = int(row.get("version") or 0)
    if current_version != int(expected_version):
        raise ConflictError(
            f"Permanent delete for Note ID {note_id} failed: version mismatch "
            f"(db has {current_version}, client expected {expected_version}).",
            entity="notes",
            entity_id=note_id,
        )


def _purge_row(
    db: CharactersRAGDB, note_id: str, expected_version: int, *, outbox: _OutboxTombstone | None = None
) -> bool:
    """Purge the row; with ``outbox``, record the note's id-only tombstone in the same transaction."""
    if outbox is None:
        return bool(db.note_store.purge_deleted_note(note_id=note_id, expected_version=int(expected_version)))
    with db.transaction() as conn:
        purged = bool(db.note_store.purge_deleted_note(note_id=note_id, expected_version=int(expected_version)))
        if purged:
            db.sync_outbox.enqueue(
                conn,
                owner_id=outbox.owner_id,
                domain=_NOTE_DOMAIN,
                object_id=note_id,
                tombstone_payload=outbox.payload,
            )
    return purged


def _tombstone_payload(sync_service: Any, reason: NotePurgeReason) -> dict[str, object]:
    """The id-only payload: when and why, and nothing of the note's title or content."""
    deleted_at = None
    try:
        deleted_at = sync_service.clock()
    except Exception:  # noqa: BLE001 - the clock is best effort; the purge does not depend on it
        deleted_at = None
    return {
        "deleted_at": deleted_at or datetime.now(timezone.utc).isoformat(),
        "reason": reason,
    }


def _log_unpublished(note_id: str, exc: Exception | None, *, queued: bool) -> None:
    outcome = "its tombstone waits in the Sync outbox" if queued else "it is not published"
    if exc is None:
        logger.info(
            "Notes purge: Sync holds history of note {} that was never applied; it is purged and {}.",
            note_id,
            outcome,
        )
        return
    if isinstance(exc, SyncMaterializationPredecessorError):
        logger.info(
            "Notes purge: an unresolved Sync conflict blocks the dataset; note {} is purged and {}.",
            note_id,
            outcome,
        )
        return
    logger.warning(
        "Notes purge: Sync could not record the purge of note {}; it is purged and {} ({}).",
        note_id,
        outcome,
        type(exc).__name__,
    )


__all__ = [
    "NotePurgeReason",
    "NotePurgeResult",
    "NotesTrashPurgeResult",
    "cleanup_local_note_attachments",
    "empty_trash",
    "purge_sync_service_for_user",
    "purge_trashed_note",
    "purge_trashed_notes",
    "remove_files_if_note_purged",
]
