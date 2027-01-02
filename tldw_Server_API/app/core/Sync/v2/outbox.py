"""Drain the Sync v2 outbox: publish what an owner saved outside the log (#3182; sync doc §4.2).

A write that cannot go through the log (the unversioned ``/chat/completions``
save, and the direct deletes of owner decision 35) records, in its own
ChaChaNotes transaction, that an object still has to be published
(``db.sync_outbox``). :func:`drain_sync_outbox` publishes an owner's pending
rows, in sequence order, as the envelopes a routed write emits: one
``server-origin`` envelope per object, accepted and already applied, with
object state. The payload is read back from the stored row inside the dataset
projection fence; no materializer runs and no ``sync_v2`` metadata is stamped
on the row (``publish_unpublished_server_origin_objects``).

Three commits are involved: the owner's row with its outbox row, the Sync
record, then the delete of the outbox row. Every gap is covered by publishing
by object id:

* Between the first two, a row the owner deletes is published by its id only,
  never its content (#3198), and a row a routed write published meanwhile is
  dropped.
* A Sync record that is lost leaves the rows pending for the next drain.
* An outbox delete that is lost is cleaned up by the next drain, which finds
  the history and publishes nothing twice. A tombstone that replaces a create
  in between has a new sequence, so the delete cannot reach it: it stays
  pending and is published next, on top of the create.

How each row ends:

* **published**, or **dropped** without publishing (its object already has
  history; another dataset of the owner holds it or its chat, Q9; it is a
  workspace chat; the owner has no active profile; the owner's default
  dataset itself refuses its domain, by a client-private policy or by not
  enrolling it), and its outbox row goes.
* **failed**: it can never be published as it stands (an adapter that
  refuses it, or none that supports it; a missing note create; an unreadable
  payload; an error of its own ten drains in a row on a row queued an hour;
  a database error, publishing it, that has not cleared in a hundred
  attempts over a week). It is logged once, never retried, and kept for
  diagnosis for ``SYNC_OUTBOX_FAILED_RETENTION`` (30 days); a later drain
  then deletes
  it with a warning. Later rows go on. No message goes ahead of its chat: a
  chat create that fails takes its pending message creates with it, and a
  message create whose chat Sync does not hold is refused
  (``PARENT_NOT_PUBLISHED_CODE``). That one is the exception to "never
  retried": a later pass that lists its chat's create reopens it and
  publishes it right after the chat.
* **pending**: Sync cannot take it now (an unresolved conflict blocks the
  dataset, the fence is busy, Sync or ChaChaNotes did not answer, its history
  has not applied yet). Its attempt is counted and the owner's pass stops
  there, so a message never goes ahead of its chat. A database or network
  error is recorded as ``SYNC_OUTBOX_TRANSIENT_ERROR`` and never fails a row
  in an ordinary outage, wherever it happened. But the drain cannot tell
  every such error from a statement that fails the same way every time
  (:func:`_is_infrastructure_failure`), so one met publishing a row fails
  that row once it has repeated ``SYNC_OUTBOX_TRANSIENT_FAIL_AFTER_ATTEMPTS``
  times in a row over ``SYNC_OUTBOX_TRANSIENT_FAIL_AFTER``, with an error
  log: the owner's queue never waits on it for good.
  A save never waits on any of this (decision 20, Q8).
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import (
    AuthorizationDeniedError,
    ConstraintViolationError,
    NotSupportedError,
)
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as BackendDatabaseError
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDBError,
    ConflictError,
    NoteAlreadyExistsError,
)

from .chat_payloads import (
    conversation_sync_payload,
    conversation_tombstone_payload,
    message_sync_payload,
    message_tombstone_payload,
)
from .errors import SyncMaterializationBusyError, SyncMaterializationPredecessorError
from .notes_payloads import note_sync_payload
from .server_origin import (
    CLIENT_PRIVATE_SERVER_FRONTEND_LIMITATION_CODE,
    HISTORY_NOT_APPLIED_CODE,
    PARENT_NOT_PUBLISHED_CODE,
    AppliedServerOriginObject,
    SyncUnpublishedObjectError,
    UnpublishedObjectResult,
    UnpublishedServerOriginObject,
    applied_capture_refusal,
    find_default_personal_dataset,
    publish_unpublished_server_origin_objects,
    selected_server_origin_products,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.chacha.sync_outbox_store import SyncOutboxRow
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    from .models import SyncDataset
    from .service import SyncV2Service

SYNC_OUTBOX_SOURCE = "sync_outbox"
_SETTLED_OUTCOMES = frozenset({"published", "already_published", "held_by_another_dataset", "withheld"})
# Refusals by the owner's default dataset itself (its policy, the domains it enrols): every row of such a domain is
# refused the same way for as long as the dataset stays as it is, so the row is dropped rather than kept as failed.
_DATASET_REFUSALS = frozenset({CLIENT_PRIVATE_SERVER_FRONTEND_LIMITATION_CODE, "sync_domain_not_enrolled"})
# The codes of a row that waits on history Sync has not applied: an unresolved conflict that blocks the dataset,
# or its own object's history. Only a conflict resolution or a projection ends the wait, so a drain soon after
# would only wait again (the exchange backs off, ``outbox_drainer.py``).
SYNC_OUTBOX_WAITING_ON_HISTORY_CODES = frozenset(
    {SyncMaterializationPredecessorError.error_code, HISTORY_NOT_APPLIED_CODE}
)
# How long a failed row is kept for diagnosis before a drain deletes it.
SYNC_OUTBOX_FAILED_RETENTION = timedelta(days=30)
# A row whose own publication fails with the same error this many passes in a row, and that has been queued at
# least SYNC_OUTBOX_FAIL_MIN_AGE, is marked failed so the rows after it go on (see _record_retry).
SYNC_OUTBOX_FAIL_AFTER_ATTEMPTS = 10
SYNC_OUTBOX_FAIL_MIN_AGE = timedelta(hours=1)
# The code an attempt records when the databases or the network failed, as far as the drain can tell, not the row.
SYNC_OUTBOX_TRANSIENT_ERROR = "sync_outbox_transient_error"
# ...which fails the row only once it has failed so, publishing that row, this many attempts in a row over at least
# this long: longer than an ordinary outage, so that an error that never clears cannot hold the owner's queue for good.
SYNC_OUTBOX_TRANSIENT_FAIL_AFTER_ATTEMPTS = 100
SYNC_OUTBOX_TRANSIENT_FAIL_AFTER = timedelta(days=7)
# Errors of the databases, their drivers or the network: as far as the drain can tell, not the row's own
# (see _is_infrastructure_failure)...
_INFRASTRUCTURE_ERRORS: tuple[type[BaseException], ...] = (
    sqlite3.Error,
    BackendDatabaseError,
    CharactersRAGDBError,
    OSError,  # ConnectionError and TimeoutError included
)
# ...unless the chain also holds one of these, which fail the same way every time: the row's own.
_DETERMINISTIC_ERRORS: tuple[type[BaseException], ...] = (
    sqlite3.IntegrityError,
    ConstraintViolationError,
    AuthorizationDeniedError,
    NotSupportedError,
    ConflictError,
)


@dataclass(frozen=True, slots=True)
class SyncOutboxDrainResult:
    """What one drain pass did with the rows it listed.

    Attributes:
        published: Rows whose object this pass recorded in the log.
        dropped: Rows removed without publishing anything new.
        failed: Rows marked ``failed`` by this pass.
        pending: Listed rows left pending: the one Sync could not take now and
            every listed row after it.
    """

    published: int = 0
    dropped: int = 0
    failed: int = 0
    pending: int = 0


def drain_sync_outbox(
    db: CharactersRAGDB,
    *,
    user_id: str | int,
    sync_service: SyncV2Service | None,
    limit: int,
    source: str = SYNC_OUTBOX_SOURCE,
) -> SyncOutboxDrainResult:
    """Publish up to ``limit`` of the owner's pending outbox rows, in sequence order.

    Args:
        db: The owner's ChaChaNotes database.
        user_id: The owner.
        sync_service: The owner's active Sync service. ``None`` means the
            lookup found no active profile, and the rows are dropped; a caller
            whose lookup failed must not call the drain.
        limit: The most rows this pass looks at.
        source: Routing label of the published envelopes; it also keys their ids.

    Returns:
        What happened to the listed rows. Nothing is published twice, however
        often or concurrently the drain runs.

    Raises:
        CharactersRAGDBError: The owner's outbox could not be listed. A Sync
            failure is never raised: it leaves the rows pending. A failure to
            settle the outbox after the Sync commit is logged, not raised; the
            next drain settles those rows.

    Transactions:
        Call it outside any ChaChaNotes transaction. Each outbox write it
        makes (a delete, a ``failed`` mark, an attempt) then commits on its
        own, as soon as it is made. Inside one it joins instead (the outbox
        store's module docstring says exactly when): on SQLite any
        transaction open on the thread's connection, even one a raw
        ``BEGIN`` or ``SAVEPOINT`` opened; on PostgreSQL a
        ``db.transaction()`` block. That transaction then decides. Its
        rollback restores the rows the drain settled, while what the drain
        recorded in the Sync store stays committed, so the next drain finds
        that history and publishes nothing twice.
    """

    owner_id = str(user_id)
    _expire_failed(db, owner_id)
    if not db.sync_outbox.has_pending(owner_id):
        return SyncOutboxDrainResult()
    if sync_service is None:
        return _drop_without_profile(db, owner_id, db.sync_outbox.list_pending(owner_id, limit))
    try:
        dataset = find_default_personal_dataset(sync_service, owner_id)
    except Exception as exc:  # noqa: BLE001 - Sync never fails the caller; the rows wait
        rows = db.sync_outbox.list_pending(owner_id, limit)
        return _leave_pending(db, owner_id, rows, exc) if rows else SyncOutboxDrainResult()

    try:
        products = selected_server_origin_products(sync_service, dataset, owner_id) if dataset else {"chat", "notes"}
    except Exception as exc:  # noqa: BLE001 - no row is eligible for a retry until device selection is known
        logger.warning("Sync outbox: device selection unavailable for owner {} ({}).", owner_id, type(exc).__name__)
        return SyncOutboxDrainResult()

    # The publish-time barrier alone is too late for rows a replacement dataset would drop.
    if "notes" in products and sync_service.notes_deletion_home is not None:
        try:
            sync_service.notes_deletion_home.require_default_selection(owner_id, dataset.dataset_id if dataset else None)
        except Exception as exc:  # noqa: BLE001 - retain Notes rows for recovery without blocking Chat
            logger.warning("Sync outbox: Notes home unavailable for owner {} ({}).", owner_id, type(exc).__name__)
            products.remove("notes")

    def pending() -> list[SyncOutboxRow]:
        if products == {"chat", "notes"}:
            return db.sync_outbox.list_pending(owner_id, limit)
        return db.sync_outbox.list_pending(
            owner_id, limit, include_chat="chat" in products, include_notes="notes" in products
        )

    rows = pending()
    if not rows:
        return SyncOutboxDrainResult()
    if dataset is None:
        return _drop_without_profile(db, owner_id, rows)
    if _reopen_messages_of_listed_chats(db, owner_id, rows):
        rows = pending()

    refused, publishable = _split_unpublishable(sync_service, dataset, _chats_before_their_messages(rows))
    dropped = _drop_refused_by_dataset(db, owner_id, [entry for entry in refused if entry[1] in _DATASET_REFUSALS])
    failed_seqs = _fail(db, owner_id, [entry for entry in refused if entry[1] not in _DATASET_REFUSALS])
    failed = len(failed_seqs)
    publishable = [row for row in publishable if row["seq"] not in failed_seqs]
    if not publishable:
        return SyncOutboxDrainResult(dropped=dropped, failed=failed)
    reader = _StoredRowReader(db, owner_id, publishable)
    try:
        results = publish_unpublished_server_origin_objects(
            sync_service,
            user_id=owner_id,
            source=source,
            objects=[_unpublished_object(row) for row in publishable],
            describe=reader,
        )
    except Exception as exc:  # noqa: BLE001 - Sync never fails the caller; the rows wait
        result = _leave_pending(db, owner_id, publishable, exc)
        return SyncOutboxDrainResult(dropped=dropped + result.dropped, failed=failed + result.failed, pending=result.pending)
    return _settle(db, owner_id, publishable, results, dropped=dropped, failed=failed)


def _is_chat_create(row: SyncOutboxRow) -> bool:
    return row["domain"] == "chat.conversation" and row["kind"] == "create"


def _reopen_messages_of_listed_chats(db: CharactersRAGDB, owner_id: str, rows: Sequence[SyncOutboxRow]) -> int:
    """Reopen the messages failed for want of a chat whose create this pass lists; return how many.

    A message saved into a chat whose own row was lost (a found chat's
    savepoint) is refused under the fence and failed
    (``PARENT_NOT_PUBLISHED_CODE``). Once a later save writes the chat's row,
    the chat can go, and so can they: this pass publishes them right after it
    (:func:`_chats_before_their_messages`), whether it publishes the chat or
    finds Sync already has it. Should the chat fail instead, they fail with it.
    """
    reopened = 0
    for row in rows:
        if not _is_chat_create(row):
            continue
        try:
            count = db.sync_outbox.reopen_failed_messages(
                owner_id, row["object_id"], error_code=PARENT_NOT_PUBLISHED_CODE
            )
        except Exception as exc:  # noqa: BLE001 - the next pass that lists the chat tries again
            logger.warning(
                "Sync outbox: owner {} chat {}'s messages failed for want of it were not reopened ({}).",
                owner_id,
                row["object_id"],
                type(exc).__name__,
            )
            continue
        if count:
            logger.info(
                "Sync outbox: owner {} chat {} can go now, so its {} messages failed for want of it go with it.",
                owner_id,
                row["object_id"],
                count,
            )
        reopened += count
    return reopened


def _chats_before_their_messages(rows: Sequence[SyncOutboxRow]) -> list[SyncOutboxRow]:
    """Order a pass so each chat create goes ahead of the message creates of that chat listed with it.

    Rows go in sequence order, and a chat's row is enqueued before its
    messages' except when it was lost and written by a later save: the
    messages saved before then come first, and would be refused for want of
    their chat. They now follow it, in their own order.
    """
    chats = {row["object_id"] for row in rows if _is_chat_create(row)}
    held: dict[str, list[SyncOutboxRow]] = {}
    ordered: list[SyncOutboxRow] = []
    for row in rows:
        if row["domain"] == "chat.message" and row["kind"] == "create" and row["conversation_id"] in chats:
            held.setdefault(str(row["conversation_id"]), []).append(row)
            continue
        ordered.append(row)
        if _is_chat_create(row):
            chats.discard(row["object_id"])
            ordered.extend(held.pop(row["object_id"], []))
    return ordered


def _unpublished_object(row: SyncOutboxRow) -> UnpublishedServerOriginObject:
    return UnpublishedServerOriginObject(
        domain=row["domain"],
        object_id=row["object_id"],
        parent_id=row["conversation_id"],
        deleted=row["kind"] == "tombstone",
        update=row["kind"] == "update",
        edited_create=row["kind"] == "create" and row["update_generation"] > 0,
    )


def _split_unpublishable(
    service: SyncV2Service, dataset: SyncDataset, rows: Sequence[SyncOutboxRow]
) -> tuple[list[tuple[SyncOutboxRow, str]], list[SyncOutboxRow]]:
    """Set aside the rows the dataset can never take; the rest keep their order."""
    refused: list[tuple[SyncOutboxRow, str]] = []
    publishable: list[SyncOutboxRow] = []
    for row in rows:
        code = applied_capture_refusal(service, dataset, row["domain"])
        if code is None:
            publishable.append(row)
        else:
            refused.append((row, code))
    return refused, publishable


def _settle(
    db: CharactersRAGDB,
    owner_id: str,
    rows: Sequence[SyncOutboxRow],
    results: Sequence[UnpublishedObjectResult],
    *,
    dropped: int,
    failed: int,
) -> SyncOutboxDrainResult:
    """Record in the outbox what the Sync commit decided (the third commit)."""
    published = 0
    settled: list[SyncOutboxRow] = []
    refused: list[tuple[SyncOutboxRow, str]] = []
    held: list[SyncOutboxRow] = []
    for row, result in zip(rows, results, strict=False):
        if result.outcome in _SETTLED_OUTCOMES:
            settled.append(row)
            if result.outcome == "published":
                published += 1
            else:
                dropped += 1
            if result.outcome == "held_by_another_dataset":
                held.append(row)
            elif result.outcome == "withheld":
                logger.info(
                    "Sync outbox: owner {} row {} ({} {}) has nothing to publish and is dropped.",
                    owner_id,
                    row["seq"],
                    row["domain"],
                    row["object_id"],
                )
        elif result.outcome == "refused":
            refused.append((row, result.error_code or "sync_server_origin_refused"))
    if held:
        logger.info(
            "Sync outbox: another dataset of owner {} holds these objects or their chat; "
            "nothing is published into the default dataset. objects={}",
            owner_id,
            [(row["domain"], row["object_id"]) for row in held],
        )
    _delete_settled(db, owner_id, settled)
    failed_seqs = _fail(db, owner_id, refused)
    unlooked = {row["seq"] for row in rows[len(results) :]}
    if results and results[-1].outcome == "blocked":
        blocked_row = rows[len(results) - 1]
        code = results[-1].error_code or "sync_dataset_blocked"
        # A conflict that blocks the whole dataset waits for review however long it takes; any other block is
        # the row's own (an adapter that asks to retry, history that has not applied yet).
        own = code != SyncMaterializationPredecessorError.error_code
        if _record_retry(db, owner_id, blocked_row, code, own_failure=own):
            failed_seqs |= {blocked_row["seq"], *_fail_chat_messages(db, owner_id, [blocked_row])}
        else:
            unlooked.add(blocked_row["seq"])
    failed += len(failed_seqs)
    pending = len(unlooked - failed_seqs)
    return SyncOutboxDrainResult(published=published, dropped=dropped, failed=failed, pending=pending)


def _delete_settled(db: CharactersRAGDB, owner_id: str, rows: Sequence[SyncOutboxRow]) -> None:
    """A later edit may have folded into a listed row without changing its sequence or kind."""
    batches: dict[tuple[str, int], list[int]] = {}
    for row in rows:
        batches.setdefault((row["kind"], row["update_generation"]), []).append(row["seq"])
    for (kind, generation), seqs in batches.items():
        try:
            db.sync_outbox.delete(owner_id, seqs, kind=kind, update_generation=generation)
        except Exception as exc:  # noqa: BLE001 - the next drain settles them again
            logger.warning(
                "Sync outbox: owner {} rows were settled, but their outbox rows were not deleted; "
                "the next drain settles them again. seqs={} error={}",
                owner_id,
                seqs,
                type(exc).__name__,
            )


def _drop_refused_by_dataset(
    db: CharactersRAGDB, owner_id: str, refused: Sequence[tuple[SyncOutboxRow, str]]
) -> int:
    """Drop rows the dataset itself refuses: a client-private policy, or a domain it does not enrol.

    The refusal holds for every such row while the dataset stays as it is, so
    a failed row would only add to a pile no drain ever retries. Rows saved
    before the dataset changes are enrollment's (sync doc §4.3).
    """
    if not refused:
        return 0
    logger.info(
        "Sync outbox: owner {}'s default dataset cannot take these rows ({}); they are dropped unpublished. objects={}",
        owner_id,
        sorted({code for _, code in refused}),
        [(row["domain"], row["object_id"]) for row, _ in refused],
    )
    _delete_settled(db, owner_id, [row for row, _ in refused])
    return len(refused)


def _expire_failed(db: CharactersRAGDB, owner_id: str) -> None:
    """Delete failed rows kept past ``SYNC_OUTBOX_FAILED_RETENTION``; a failure here never stops the drain."""
    try:
        expired = db.sync_outbox.delete_failed_before(
            owner_id, datetime.now(timezone.utc) - SYNC_OUTBOX_FAILED_RETENTION
        )
    except Exception as exc:  # noqa: BLE001 - the next drain tries again
        logger.warning("Sync outbox: owner {} expired failed rows were not deleted ({}).", owner_id, type(exc).__name__)
        return
    if expired:
        logger.warning(
            "Sync outbox: owner {} failed rows kept past {} days are deleted unpublished; by error code: {}",
            owner_id,
            SYNC_OUTBOX_FAILED_RETENTION.days,
            expired,
        )


def _fail(db: CharactersRAGDB, owner_id: str, refused: Sequence[tuple[SyncOutboxRow, str]]) -> set[int]:
    """Mark refused rows failed, a chat create's pending messages with it; return every sequence marked."""
    marked = _mark_failed(db, owner_id, refused)
    return {row["seq"] for row in marked} | _fail_chat_messages(db, owner_id, marked)


def _fail_chat_messages(db: CharactersRAGDB, owner_id: str, rows: Sequence[SyncOutboxRow]) -> set[int]:
    """A chat create that failed takes its pending message creates with it; return their sequences.

    No device could apply a message without its chat. Failing them now keeps
    them with the chat for diagnosis, and retention deletes them together.
    A message saved into the chat later is refused the same way under the
    fence (``PARENT_NOT_PUBLISHED_CODE``).
    """
    failed: set[int] = set()
    for row in rows:
        if row["domain"] != "chat.conversation" or row["kind"] != "create":
            continue
        try:
            seqs = db.sync_outbox.fail_pending_messages(owner_id, row["object_id"], error_code=PARENT_NOT_PUBLISHED_CODE)
        except Exception as exc:  # noqa: BLE001 - the next pass refuses them under the fence instead
            logger.warning(
                "Sync outbox: owner {} chat {}'s pending messages could not be marked failed with it ({}).",
                owner_id,
                row["object_id"],
                type(exc).__name__,
            )
            continue
        if seqs:
            logger.warning(
                "Sync outbox: owner {} chat {} cannot be published, so its {} pending messages are failed with it.",
                owner_id,
                row["object_id"],
                len(seqs),
            )
        failed.update(seqs)
    return failed


def _mark_failed(
    db: CharactersRAGDB, owner_id: str, refused: Sequence[tuple[SyncOutboxRow, str]]
) -> list[SyncOutboxRow]:
    """Mark refused rows failed; return the rows marked."""
    marked: list[SyncOutboxRow] = []
    for row, code in refused:
        logger.warning(
            "Sync outbox: owner {} row {} ({} {}) cannot be published ({}); it is kept as failed and not retried.",
            owner_id,
            row["seq"],
            row["domain"],
            row["object_id"],
            code,
        )
        try:
            if not db.sync_outbox.record_attempt(
                owner_id, row["seq"], error_code=code, failed=True, kind=row["kind"],
                update_generation=row["update_generation"],
            ):
                continue
        except Exception as exc:  # noqa: BLE001 - the row stays pending and is refused again next time
            logger.warning(
                "Sync outbox: owner {} row {} could not be marked failed ({}).", owner_id, row["seq"], type(exc).__name__
            )
            continue
        marked.append(row)
    return marked


def _record_retry(
    db: CharactersRAGDB,
    owner_id: str,
    row: SyncOutboxRow,
    error_code: str,
    *,
    own_failure: bool,
    transient_cause: BaseException | None = None,
) -> bool:
    """Count an attempt on a row Sync could not take now; return whether the row was marked failed instead.

    ``own_failure`` says the error is the row's own: publishing it raised (not
    from the databases or the network), its adapter asked to retry, or its
    history has not applied. Such an error can
    be deterministic, and the pass stops at the row every time, so it would
    hold up the owner's queue for good. After
    ``SYNC_OUTBOX_FAIL_AFTER_ATTEMPTS`` attempts in a row with the same error,
    on a row queued at least ``SYNC_OUTBOX_FAIL_MIN_AGE``, the row is marked
    failed so the rows after it go on. A failure that is not the row's own (Sync
    unreachable, a busy fence, a conflict that blocks the dataset) never fails
    it: it only says the owner's rows wait.

    ``transient_cause`` is a database or network error met publishing this
    row (``SYNC_OUTBOX_TRANSIENT_ERROR``). It may be an outage, or a statement
    that fails the same way every time, which the drain cannot tell apart; so
    it fails the row only after ``SYNC_OUTBOX_TRANSIENT_FAIL_AFTER_ATTEMPTS``
    attempts in a row over at least ``SYNC_OUTBOX_TRANSIENT_FAIL_AFTER``, and
    says so at ERROR.
    """
    stalled = transient_cause is not None and _transient_error_never_cleared(row)
    give_up = stalled or (own_failure and _keeps_failing(row, error_code))
    if stalled and transient_cause is not None:
        logger.error(
            "Sync outbox: owner {} row {} ({} {}) met a database error ({}) in each of {} attempts in a row since {}; "
            "it is marked failed so the rows after it go on. Look for the statement that keeps failing.",
            owner_id,
            row["seq"],
            row["domain"],
            row["object_id"],
            _error_chain_names(transient_cause),
            row["attempts"] + 1,
            row["error_since"],
        )
    elif give_up:
        logger.warning(
            "Sync outbox: owner {} row {} ({} {}) failed {} drains in a row with {}; it is marked failed so the "
            "rows after it go on.",
            owner_id,
            row["seq"],
            row["domain"],
            row["object_id"],
            row["attempts"] + 1,
            error_code,
        )
    else:
        logger.debug(
            "Sync outbox: owner {} row {} ({} {}) waits for Sync ({}).",
            owner_id,
            row["seq"],
            row["domain"],
            row["object_id"],
            error_code,
        )
    try:
        found = db.sync_outbox.record_attempt(
            owner_id, row["seq"], error_code=error_code, failed=give_up, kind=row["kind"],
            update_generation=row["update_generation"],
        )
    except Exception as exc:  # noqa: BLE001 - only the attempt count is lost
        logger.warning(
            "Sync outbox: owner {} row {} attempt was not recorded ({}).", owner_id, row["seq"], type(exc).__name__
        )
        return False
    return give_up and found


def _transient_error_never_cleared(row: SyncOutboxRow) -> bool:
    """Whether this attempt makes a run of database errors long enough, in attempts and in time, to fail the row."""
    if (
        row["last_error_code"] != SYNC_OUTBOX_TRANSIENT_ERROR
        or row["attempts"] + 1 < SYNC_OUTBOX_TRANSIENT_FAIL_AFTER_ATTEMPTS
    ):
        return False
    since = _as_utc(row["error_since"] or row["created_at"])
    return since is None or datetime.now(timezone.utc) - since >= SYNC_OUTBOX_TRANSIENT_FAIL_AFTER


def _as_utc(value: object) -> datetime | None:
    """An ISO 8601 timestamp the store wrote, as an aware UTC datetime; ``None`` when it cannot be read."""
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def _keeps_failing(row: SyncOutboxRow, error_code: str) -> bool:
    """Whether this attempt makes ``SYNC_OUTBOX_FAIL_AFTER_ATTEMPTS`` in a row with ``error_code`` on an old enough row."""
    if row["last_error_code"] != error_code or row["attempts"] + 1 < SYNC_OUTBOX_FAIL_AFTER_ATTEMPTS:
        return False
    queued_at = _as_utc(row["created_at"])
    # The store always writes it; an unreadable one must not keep the row for good.
    return queued_at is None or datetime.now(timezone.utc) - queued_at >= SYNC_OUTBOX_FAIL_MIN_AGE


def _leave_pending(
    db: CharactersRAGDB, owner_id: str, rows: Sequence[SyncOutboxRow], exc: Exception
) -> SyncOutboxDrainResult:
    """Sync failed before it committed anything: the rows wait, and one of them counts an attempt.

    When publishing one object raised (``SyncUnpublishedObjectError``) the
    attempt is that row's, otherwise the first row's. Only an error met
    publishing the row may fail it after repeated attempts (see
    :func:`_record_retry`), and a chat create failed so takes its pending
    messages with it. An error from the databases or the network
    (:func:`_is_infrastructure_failure`) is recorded as
    ``SYNC_OUTBOX_TRANSIENT_ERROR``; it fails the row only after a week and a
    hundred attempts, and never when it did not happen publishing one row.
    """
    infrastructure = _is_infrastructure_failure(exc)
    error_code = (
        SYNC_OUTBOX_TRANSIENT_ERROR if infrastructure else str(getattr(exc, "error_code", None) or type(exc).__name__)
    )
    index = exc.index if isinstance(exc, SyncUnpublishedObjectError) and 0 <= exc.index < len(rows) else None
    if index is not None:
        target = rows[index]
        if target["domain"] == "notes.note" and target["kind"] == "create" and (
            error_code == "notes_note_already_exists"
            or any(isinstance(cause, NoteAlreadyExistsError) for cause in _error_chain(exc))
        ):
            # The fence rolled back the whole pass. Only the duplicate is settled.
            _delete_settled(db, owner_id, [target])
            return SyncOutboxDrainResult(dropped=1, pending=len(rows) - 1)
    # A busy fence is ordinary contention; anything else (an outage, an unreadable row) is worth a warning.
    log = logger.info if isinstance(exc, SyncMaterializationBusyError) else logger.warning
    log(
        "Sync outbox: owner {} rows stay pending; Sync could not take them now ({}, {}).",
        owner_id,
        error_code,
        type(exc.__cause__ or exc).__name__,
    )
    row = rows[index or 0]
    own = index is not None
    if not _record_retry(
        db,
        owner_id,
        row,
        error_code,
        own_failure=own and not infrastructure,
        transient_cause=exc if own and infrastructure else None,
    ):
        return SyncOutboxDrainResult(pending=len(rows))
    failed = {row["seq"], *_fail_chat_messages(db, owner_id, [row])}
    listed = {listed_row["seq"] for listed_row in rows}
    return SyncOutboxDrainResult(failed=len(failed), pending=len(listed - failed))


def _is_infrastructure_failure(exc: BaseException) -> bool:
    """Whether ``exc`` may have come from the databases or the network rather than from the row being published.

    Its chain (each cause, and the context unless suppressed) holds a driver,
    backend, ChaChaNotes, OS, connection or timeout error, and none of the
    errors that fail the same way every time.

    What the drain can tell apart: an integrity violation, a permission or
    row-level security denial, an unsupported operation and a ChaChaNotes
    version conflict are the row's own, and so is any error that is not a
    database or OS error. Contention (``TransientContentionError``) is
    transient. What it cannot: both backends raise every other statement
    error as the same bare ``DatabaseError``, without the driver's error or
    its SQLSTATE, and ChaChaNotes wraps its own as ``CharactersRAGDBError``.
    A syntax, data or adaptation error then looks like a lost connection, a
    full disk or a timeout. All of them count as transient, and
    :func:`_record_retry` bounds how long one may hold a row.
    """
    infrastructure = False
    for error in _error_chain(exc):
        if isinstance(error, _DETERMINISTIC_ERRORS):
            return False
        if isinstance(error, _INFRASTRUCTURE_ERRORS):
            infrastructure = True
    return infrastructure


def _error_chain(exc: BaseException) -> Iterator[BaseException]:
    """``exc`` and the errors behind it, as a traceback chains them."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or (None if current.__suppress_context__ else current.__context__)


def _error_chain_names(exc: BaseException) -> str:
    """The class names along ``exc``'s chain, outermost first: no message, which may hold row content."""
    return " <- ".join(type(error).__name__ for error in _error_chain(exc))


def _drop_without_profile(db: CharactersRAGDB, owner_id: str, rows: Sequence[SyncOutboxRow]) -> SyncOutboxDrainResult:
    """The owner has no active profile any more, so there is nowhere to publish to."""
    logger.info(
        "Sync outbox: owner {} has no active Sync profile; {} rows are dropped unpublished.", owner_id, len(rows)
    )
    _delete_settled(db, owner_id, rows)
    return SyncOutboxDrainResult(dropped=len(rows))


class _StoredRowReader:
    """``describe`` for the drain: what each object's stored row publishes, read inside the fence.

    A live row publishes its create, read back from the row. A row that is gone
    or deleted publishes its id-only tombstone, never its content: the outbox
    row's own payload when it is a tombstone row, otherwise the one the delete
    routes send. A tombstone row whose row is still live, and anything in a
    workspace or linked document chat, publishes nothing.
    """

    def __init__(self, db: CharactersRAGDB, owner_id: str, rows: Sequence[SyncOutboxRow]) -> None:
        self._db = db
        self._owner_id = owner_id
        self._tombstones: dict[tuple[str, str], Mapping[str, Any]] = {
            (row["domain"], row["object_id"]): row["tombstone_payload"]
            for row in rows
            if row["kind"] == "tombstone" and row["tombstone_payload"] is not None
        }
        self._conversations: dict[str, dict[str, Any] | None] = {}
        self._private_chats: set[str] = set()

    def __call__(self, item: UnpublishedServerOriginObject) -> AppliedServerOriginObject | None:
        readers: dict[str, Callable[[UnpublishedServerOriginObject], AppliedServerOriginObject | None]] = {
            "chat.conversation": self._conversation,
            "chat.message": self._message,
            "notes.note": self._note,
        }
        return readers[item.domain](item)

    def _conversation_row(self, conversation_id: str) -> dict[str, Any] | None:
        if conversation_id not in self._conversations:
            store = self._db.conversation_store
            row = store.get_conversation_by_id(conversation_id, include_deleted=True)
            self._conversations[conversation_id] = row
            if row is not None and (
                row.get("scope_type") == "workspace"
                or store.has_document_chat_link(conversation_id, owner_id=self._owner_id)
            ):
                self._private_chats.add(conversation_id)
        return self._conversations[conversation_id]

    def _conversation(self, item: UnpublishedServerOriginObject) -> AppliedServerOriginObject | None:
        row = self._conversation_row(item.object_id)
        if item.object_id in self._private_chats:
            return None
        live = row is not None and not bool(row.get("deleted"))
        if row is not None and live and not item.deleted:
            return AppliedServerOriginObject(
                domain="chat.conversation",
                operation="upsert",
                object_id=item.object_id,
                payload=conversation_sync_payload(row),
            )
        if live or item.update or item.edited_create:
            return None
        return self._tombstone(item, conversation_tombstone_payload(item.object_id, self._owner_id))

    def _message(self, item: UnpublishedServerOriginObject) -> AppliedServerOriginObject | None:
        if item.parent_id is not None:
            self._conversation_row(item.parent_id)
            if item.parent_id in self._private_chats:
                return None
        # None for a deleted message, and for a live message in a deleted chat.
        row = self._db.message_store.get_message_by_id(item.object_id)
        if row is not None and not item.deleted:
            return AppliedServerOriginObject(
                domain="chat.message",
                operation="append",
                object_id=item.object_id,
                parent_id=str(row["conversation_id"]),
                payload=message_sync_payload(row, self._owner_id),
            )
        if row is not None:
            return None
        conversation_id = item.parent_id or ""
        return self._tombstone(
            item,
            message_tombstone_payload(item.object_id, conversation_id, self._owner_id),
            parent_id=item.parent_id,
        )

    def _note(self, item: UnpublishedServerOriginObject) -> AppliedServerOriginObject | None:
        row = self._db.note_store.get_note_by_id(item.object_id, include_deleted=True)
        if row is not None and not bool(row.get("deleted")):
            if item.deleted:
                return None
            return AppliedServerOriginObject(
                domain="notes.note", operation="upsert", object_id=item.object_id, payload=note_sync_payload(row)
            )
        payload = self._tombstones.get((item.domain, item.object_id))
        if payload is None:
            return None
        return self._tombstone(item, dict(payload))

    def _tombstone(
        self, item: UnpublishedServerOriginObject, default_payload: dict[str, object], *, parent_id: str | None = None
    ) -> AppliedServerOriginObject:
        payload = self._tombstones.get((item.domain, item.object_id))
        return AppliedServerOriginObject(
            domain=item.domain,
            operation="tombstone",
            object_id=item.object_id,
            parent_id=parent_id,
            payload=default_payload if payload is None else dict(payload),
        )


__all__ = [
    "SYNC_OUTBOX_FAILED_RETENTION",
    "SYNC_OUTBOX_FAIL_AFTER_ATTEMPTS",
    "SYNC_OUTBOX_FAIL_MIN_AGE",
    "SYNC_OUTBOX_SOURCE",
    "SYNC_OUTBOX_TRANSIENT_ERROR",
    "SYNC_OUTBOX_TRANSIENT_FAIL_AFTER",
    "SYNC_OUTBOX_TRANSIENT_FAIL_AFTER_ATTEMPTS",
    "SYNC_OUTBOX_WAITING_ON_HISTORY_CODES",
    "SyncOutboxDrainResult",
    "drain_sync_outbox",
]
