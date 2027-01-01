"""The Sync v2 outbox in ChaChaNotes (#3182, decision 20; sync doc section 4.2).

A row records, in the transaction that saved an object, that the object still
has to be published to Sync v2. The Sync store is a different database, so the
record lives here: it commits or rolls back with the row it describes. The
drain (Sync v2 ``outbox.py``) lists an owner's pending rows in sequence order,
publishes each as an applied capture, records the attempts that fail and
deletes the rows it published.

The object is the identity, one row per ``(owner_id, domain, object_id)``:

- an update advances only the generation of a pending create or update.
  The drain can settle the generation it read without losing a later edit;
- a create promotes a pending update without losing its generation. Either
  write replaces a failed update or promoted create. An edit also replaces a
  failed plain create, always as an update so it cannot enroll the object;
- a tombstone replaces its object's create or update in the caller's
  transaction under a new sequence, pending with no attempts even if the
  old row failed. A chat deleted after its messages is published after their
  tombstones, and a message tombstone still follows its parent's create;
- a tombstone is never turned back into a create or update, and the first
  tombstone payload stays.

Sequences are never reused (``AUTOINCREMENT`` on SQLite, an identity column
on PostgreSQL). A tombstone can replace a create or update between the drain
publishing it and deleting its row; the drain's ``delete`` and
``record_attempt`` name the old sequence, so they cannot reach the
tombstone, which stays pending for the next drain. Both also take an optional
``kind``, the kind of the row as the drain listed it, as a second guard.

Transactions. ``enqueue`` writes in the caller's transaction ``conn`` and
never commits. Every other write (``delete``, ``record_attempt``,
``delete_failed_before``, and the ``failed`` mark ``list_pending`` puts on an
unreadable row) goes through ``db.transaction()``, which differs by backend:

- **SQLite.** ChaChaNotes connections run in autocommit mode, so a read never
  leaves a transaction open. The write joins any transaction open on the
  thread's connection, whoever opened it: a ``db.transaction()`` block, or a
  raw ``BEGIN`` or ``SAVEPOINT``. That transaction then decides, and a
  rollback takes the write with it. With none open, the write runs in its own
  ``BEGIN IMMEDIATE`` transaction and commits.
- **PostgreSQL.** The write joins only a ``db.transaction()`` block open on
  the handle, which then decides. Otherwise it commits, and that commit also
  ends any implicit transaction the driver had open on the connection. The
  drain's own reads leave one open; joining it instead would leave the write
  uncommitted, lost with an operation's checkout or holding its row locks on a
  thread's connection.

PostgreSQL forces owner row-level security on the table; every query also
filters on ``owner_id``.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal, TypedDict

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as BackendDatabaseError
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError, InputError

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.chacha.context import ChaChaContext

SyncOutboxDomain = Literal["chat.conversation", "chat.message", "notes.note"]
SyncOutboxKind = Literal["create", "update", "tombstone"]
SyncOutboxState = Literal["pending", "failed"]

# The domains the outbox publishes. The table's CHECK constraint lists the same three.
SYNC_OUTBOX_DOMAINS: tuple[str, ...] = ("chat.conversation", "chat.message", "notes.note")
_KINDS: tuple[str, ...] = ("create", "update", "tombstone")
# Keeps each DELETE well under SQLite's bound-parameter limit.
_DELETE_CHUNK = 500
# The last_error_code of a row whose stored tombstone payload is not a JSON object.
SYNC_OUTBOX_PAYLOAD_UNREADABLE = "sync_outbox_payload_unreadable"

# PostgreSQL locks the conflicting row until commit even if WHERE is false
# (rowcount zero). Resolve all other transitions under that lock. A DELETE
# before the insert could miss an uncommitted update and lose a tombstone.
_INSERT_OR_PROMOTE = """
    INSERT INTO sync_outbox (owner_id, object_domain, object_id, conversation_id, kind,
                             tombstone_payload_json, created_at, update_generation)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT (owner_id, object_domain, object_id)
    DO UPDATE SET kind = 'create'
    WHERE excluded.kind = 'create' AND sync_outbox.kind = 'update' AND sync_outbox.state = 'pending'
"""
_COALESCE_UPDATE = """
    UPDATE sync_outbox SET update_generation = update_generation + 1
    WHERE owner_id = ? AND object_domain = ? AND object_id = ?
      AND kind IN ('create', 'update') AND state = 'pending'
"""
_DROP_REPLACED = """
    DELETE FROM sync_outbox
    WHERE owner_id = ? AND object_domain = ? AND object_id = ? AND kind IN ('create', 'update')
      AND (? = 'tombstone' OR (state = 'failed' AND (? = 'update' OR kind = 'update' OR update_generation > 0)))
"""
_LIST_PENDING = """
    SELECT seq, owner_id, object_domain, object_id, conversation_id, kind, update_generation, tombstone_payload_json,
           state, attempts, last_attempt_at, last_error_code, error_since, created_at
    FROM sync_outbox
    WHERE owner_id = ? AND state = 'pending'
      AND ((? AND object_domain IN ('chat.conversation', 'chat.message')) OR (? AND object_domain = 'notes.note'))
    ORDER BY seq
    LIMIT ?
"""
_HAS_PENDING = "SELECT 1 AS pending FROM sync_outbox WHERE owner_id = ? AND state = 'pending' LIMIT 1"
_PEEK_HEAD = """
    SELECT seq, last_error_code, last_attempt_at FROM sync_outbox
    WHERE owner_id = ? AND state = 'pending'
    ORDER BY seq
    LIMIT 1
"""
_OLDEST_PENDING_METADATA = """
    SELECT seq, object_domain AS domain, object_id, created_at, attempts, last_error_code
    FROM sync_outbox
    WHERE owner_id = ? AND state = 'pending'
    ORDER BY seq
    LIMIT 1
"""
_LIST_EXPIRED_FAILED = """
    SELECT seq, last_error_code FROM sync_outbox
    WHERE owner_id = ? AND state = 'failed' AND last_attempt_at < ?
    ORDER BY seq
    LIMIT ?
"""
# attempts counts the attempts in a row that failed with last_error_code, and error_since is when the first of them
# was made; a different error starts both again. Its parameters: _attempt_params(error_code, now).
_RECORD_ATTEMPT = (
    "UPDATE sync_outbox SET attempts = CASE WHEN last_error_code = ? THEN attempts + 1 ELSE 1 END, "
    "error_since = CASE WHEN last_error_code = ? AND error_since IS NOT NULL THEN error_since ELSE ? END, "
    "last_attempt_at = ?, last_error_code = ?"
)
_RECORD_RETRYABLE = _RECORD_ATTEMPT + " WHERE owner_id = ? AND seq = ?"
_RECORD_FAILED = _RECORD_ATTEMPT + ", state = 'failed' WHERE owner_id = ? AND seq = ?"
# A chat's message creates failed with one code, back to pending as if just enqueued; their sequences stay.
_REOPEN_FAILED_MESSAGE_CREATES = """
    UPDATE sync_outbox
    SET state = 'pending', attempts = 0, last_attempt_at = NULL, last_error_code = NULL, error_since = NULL
    WHERE owner_id = ? AND object_domain = 'chat.message' AND conversation_id = ? AND kind = 'create'
      AND state = 'failed' AND last_error_code = ?
"""
_LIST_PENDING_MESSAGE_CREATES = """
    SELECT seq FROM sync_outbox
    WHERE owner_id = ? AND object_domain = 'chat.message' AND conversation_id = ?
      AND kind = 'create' AND state = 'pending'
    ORDER BY seq
"""


class SyncOutboxHead(TypedDict):
    """The owner's next pending row as ``peek_head`` returns it: its sequence and its last attempt."""

    seq: int
    last_error_code: str | None
    last_attempt_at: str | None


class SyncOutboxRow(TypedDict):
    """One outbox row, as ``list_pending`` returns it.

    The keys follow ``enqueue``'s arguments: ``domain`` is the
    ``object_domain`` column, and ``tombstone_payload`` is the decoded
    ``tombstone_payload_json`` (``None`` for a create or update). Timestamps are ISO 8601
    UTC text on both backends.
    """

    seq: int
    owner_id: str
    domain: SyncOutboxDomain
    object_id: str
    conversation_id: str | None
    kind: SyncOutboxKind
    update_generation: int
    tombstone_payload: dict[str, Any] | None
    state: SyncOutboxState
    attempts: int
    last_attempt_at: str | None
    last_error_code: str | None
    error_since: str | None
    created_at: str


def _attempt_params(error_code: str | None, now: str) -> tuple[Any, ...]:
    """The parameters of ``_RECORD_ATTEMPT``, before its ``WHERE`` clause's."""
    return (error_code, error_code, now, now, error_code)


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value:
        raise InputError(f"Sync outbox {name} must be a non-empty string.")
    return value


def _require_kind(kind: str | None) -> None:
    if kind is not None and kind not in _KINDS:
        raise InputError(f"Sync outbox kind must be one of {_KINDS}.")


def _require_seq(seq: object) -> int:
    if isinstance(seq, bool) or not isinstance(seq, int):
        raise InputError("Sync outbox seq must be an integer.")
    return seq


@contextmanager
def _driver_errors(action: str) -> Iterator[None]:
    """Raise the driver's own errors as ``CharactersRAGDBError``, which callers already handle."""
    try:
        yield
    except (sqlite3.Error, BackendDatabaseError) as exc:
        raise CharactersRAGDBError(f"Sync outbox {action} failed: {exc}") from exc


def _decode_payload(payload_json: str | None) -> dict[str, Any] | None:
    """Decode a stored tombstone payload; raise ``ValueError`` when it is not a JSON object."""
    if payload_json is None:
        return None
    payload = json.loads(payload_json)
    if not isinstance(payload, dict):
        raise ValueError("Sync outbox tombstone payload is not a JSON object.")
    return payload


def _decode_row(row: Any) -> SyncOutboxRow:
    return SyncOutboxRow(
        seq=int(row["seq"]),
        owner_id=row["owner_id"],
        domain=row["object_domain"],
        object_id=row["object_id"],
        conversation_id=row["conversation_id"],
        kind=row["kind"],
        update_generation=int(row["update_generation"]),
        tombstone_payload=_decode_payload(row["tombstone_payload_json"]),
        state=row["state"],
        attempts=int(row["attempts"]),
        last_attempt_at=row["last_attempt_at"],
        last_error_code=row["last_error_code"],
        error_since=row["error_since"],
        created_at=row["created_at"],
    )


class SyncOutboxStore:
    """Enqueue, list and settle the objects an owner still has to publish to Sync v2."""

    def __init__(self, ctx: ChaChaContext) -> None:
        self._ctx = ctx

    def enqueue(
        self,
        conn: Any,
        *,
        owner_id: str,
        domain: str,
        object_id: str,
        conversation_id: str | None = None,
        tombstone_payload: Mapping[str, Any] | None = None,
        kind: SyncOutboxKind | None = None,
    ) -> bool:
        """Record an object in the caller's transaction ``conn``.

        Without ``kind``, enqueue a create unless an id-only ``tombstone_payload``
        is supplied. Only conversations and notes accept ``kind="update"``.
        A ``chat.message`` row names its conversation. Return true for a new
        row or a promotion to create, false for a coalesced or ignored write.
        Validation runs before SQL so a refusal leaves the transaction usable.
        """
        if conn is None:
            raise InputError("Sync outbox enqueue needs the caller's transaction connection.")
        _require_text("owner_id", owner_id)
        _require_text("object_id", object_id)
        if domain not in SYNC_OUTBOX_DOMAINS:
            raise InputError(f"Sync outbox domain must be one of {SYNC_OUTBOX_DOMAINS}.")
        if conversation_id is not None:
            _require_text("conversation_id", conversation_id)
        elif domain == "chat.message":
            raise InputError("A chat.message outbox row needs its conversation_id.")
        if tombstone_payload is not None and not isinstance(tombstone_payload, Mapping):
            raise InputError("Sync outbox tombstone_payload must be a mapping.")
        if kind is None:
            kind = "create" if tombstone_payload is None else "tombstone"
        _require_kind(kind)
        if kind == "update" and domain not in ("chat.conversation", "notes.note"):
            message = f"Sync outbox does not support updates for {domain}."
            raise InputError(message)
        if (kind == "tombstone") != (tombstone_payload is not None):
            message = "Sync outbox tombstone_payload must be supplied exactly for tombstones."
            raise InputError(message)
        payload_json = (
            None
            if tombstone_payload is None
            else json.dumps(dict(tombstone_payload), sort_keys=True, separators=(",", ":"))
        )
        identity = (owner_id, domain, object_id)
        params = (*identity, conversation_id, kind, payload_json, self._ctx.utc_now_iso(), int(kind == "update"))
        with _driver_errors("enqueue"):
            if conn.execute(_INSERT_OR_PROMOTE, params).rowcount > 0:
                return True
            if kind == "update" and conn.execute(_COALESCE_UPDATE, identity).rowcount > 0:
                return False
            if conn.execute(_DROP_REPLACED, (*identity, kind, kind)).rowcount > 0:
                return int(conn.execute(_INSERT_OR_PROMOTE, params).rowcount) > 0
            return False

    def list_pending(
        self, owner_id: str, limit: int, *, include_chat: bool = True, include_notes: bool = True
    ) -> list[SyncOutboxRow]:
        """Return up to ``limit`` of the owner's pending rows in sequence order; failed rows are skipped.

        Filter before the limit so a paused product cannot starve another product's queue.

        A row whose stored tombstone payload cannot be read (not a JSON
        object) is marked ``failed`` with ``sync_outbox_payload_unreadable``
        and a warning, and left out, so it never holds up the owner's queue.
        If that mark cannot be written, the row is still left out and is
        tried again by the next listing. Either way fewer than ``limit``
        rows may come back while more are pending.
        """
        _require_text("owner_id", owner_id)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise InputError("Sync outbox limit must be a positive integer.")
        include_chat_flag = bool(include_chat)
        include_notes_flag = bool(include_notes)
        if not include_chat_flag and not include_notes_flag:
            return []
        params = (owner_id, include_chat_flag, include_notes_flag, limit)
        rows = self._ctx.execute_query(_LIST_PENDING, params, read_only=True).fetchall()
        listed: list[SyncOutboxRow] = []
        for row in rows:
            try:
                listed.append(_decode_row(row))
            except ValueError:
                self._fail_unreadable(owner_id, row)
        return listed

    def _fail_unreadable(self, owner_id: str, row: Any) -> None:
        logger.warning(
            "Sync outbox: owner {} row {} ({} {}) has a tombstone payload that cannot be read; "
            "it is marked failed and not published.",
            owner_id,
            row["seq"],
            row["object_domain"],
            row["object_id"],
        )
        try:
            self.record_attempt(
                owner_id, int(row["seq"]), error_code=SYNC_OUTBOX_PAYLOAD_UNREADABLE, failed=True, kind=row["kind"]
            )
        except CharactersRAGDBError as exc:
            logger.warning(
                "Sync outbox: owner {} row {} could not be marked failed ({}); the next listing tries again.",
                owner_id,
                row["seq"],
                type(exc).__name__,
            )

    def peek_head(self, owner_id: str) -> SyncOutboxHead | None:
        """Return the owner's next pending row's sequence and last attempt, or ``None`` when nothing is pending.

        A read only: the payload is not decoded, so a row whose payload cannot
        be read is returned like any other and is not marked failed (the drain
        does that). For a caller that only decides whether to start a drain.
        """
        _require_text("owner_id", owner_id)
        row = self._ctx.execute_query(_PEEK_HEAD, (owner_id,), read_only=True).fetchone()
        if row is None:
            return None
        return SyncOutboxHead(
            seq=int(row["seq"]), last_error_code=row["last_error_code"], last_attempt_at=row["last_attempt_at"]
        )

    def oldest_pending_metadata(self, owner_id: str) -> dict[str, Any] | None:
        """Read warning fields only. A deferred row must not be decoded or marked failed by a health check."""
        _require_text("owner_id", owner_id)
        row = self._ctx.execute_query(_OLDEST_PENDING_METADATA, (owner_id,), read_only=True).fetchone()
        return dict(row) if row is not None else None

    def has_pending(self, owner_id: str) -> bool:
        """Return whether the owner has any pending row."""
        _require_text("owner_id", owner_id)
        return self._ctx.execute_query(_HAS_PENDING, (owner_id,), read_only=True).fetchone() is not None

    def delete(
        self,
        owner_id: str,
        seqs: Iterable[int],
        *,
        kind: str | None = None,
        update_generation: int | None = None,
    ) -> int:
        """Delete the owner's rows with these sequences and return how many went.

        Optional kind and generation guards only settle the version the drain listed.
        """
        _require_text("owner_id", owner_id)
        _require_kind(kind)
        wanted = sorted({_require_seq(seq) for seq in seqs})
        if not wanted:
            return 0
        deleted = 0
        # Not preserve_existing: commit even over a driver-open read (see the module docstring).
        with _driver_errors("delete"), self._ctx.transaction() as conn:
            for chunk in self._ctx.chunk_list(wanted, _DELETE_CHUNK):
                marks = ", ".join("?" for _ in chunk)
                query = f"DELETE FROM sync_outbox WHERE owner_id = ? AND seq IN ({marks})"  # nosec B608 - placeholders only
                params: tuple[Any, ...] = (owner_id, *chunk)
                if kind is not None:
                    query += " AND kind = ?"
                    params += (kind,)
                if update_generation is not None:
                    query += " AND update_generation = ?"
                    params += (update_generation,)
                deleted += max(conn.execute(query, params).rowcount, 0)
        return deleted

    def delete_failed_before(self, owner_id: str, before: datetime, *, limit: int = _DELETE_CHUNK) -> dict[str, int]:
        """Delete up to ``limit`` of the owner's failed rows last attempted before ``before``.

        Returns how many went, per ``last_error_code``. A row's last attempt
        is when it was marked failed, since nothing retries a failed row.
        """
        _require_text("owner_id", owner_id)
        if before.tzinfo is None:
            raise InputError("Sync outbox cutoff must be timezone-aware.")
        cutoff = before.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        expired = self._ctx.execute_query(_LIST_EXPIRED_FAILED, (owner_id, cutoff, limit), read_only=True).fetchall()
        if not expired:
            return {}
        seqs = [int(row["seq"]) for row in expired]
        marks = ", ".join("?" for _ in seqs)
        query = f"DELETE FROM sync_outbox WHERE owner_id = ? AND state = 'failed' AND seq IN ({marks})"  # nosec B608
        with _driver_errors("delete"), self._ctx.transaction() as conn:
            conn.execute(query, (owner_id, *seqs))
        return dict(Counter(str(row["last_error_code"]) for row in expired))

    def fail_pending_messages(self, owner_id: str, conversation_id: str, *, error_code: str) -> list[int]:
        """Mark the owner's pending message creates of one chat ``failed``; return their sequences.

        For a chat whose own create failed: no device could apply its messages
        without it. Each counts an attempt with ``error_code``, as
        ``record_attempt`` does. Message tombstones are left pending: an
        id-only tombstone is how a device that holds a copy outside Sync
        learns of the delete.
        """
        _require_text("owner_id", owner_id)
        _require_text("conversation_id", conversation_id)
        _require_text("error_code", error_code)
        now = self._ctx.utc_now_iso()
        with _driver_errors("failed mark"), self._ctx.transaction() as conn:
            seqs = [
                int(row["seq"])
                for row in conn.execute(_LIST_PENDING_MESSAGE_CREATES, (owner_id, conversation_id)).fetchall()
            ]
            for chunk in self._ctx.chunk_list(seqs, _DELETE_CHUNK):
                marks = ", ".join("?" for _ in chunk)
                conn.execute(
                    f"{_RECORD_ATTEMPT}, state = 'failed' "  # nosec B608 - placeholders only
                    f"WHERE owner_id = ? AND state = 'pending' AND seq IN ({marks})",
                    (*_attempt_params(error_code, now), owner_id, *chunk),
                )
        return seqs

    def reopen_failed_messages(self, owner_id: str, conversation_id: str, *, error_code: str) -> int:
        """Set the owner's message creates of one chat failed with ``error_code`` back to pending; return how many.

        For messages failed for want of their chat, once the chat can be
        published. Each is as if just enqueued (no attempts, no error) and
        keeps its sequence; tombstones, other chats and other errors stay.
        """
        _require_text("owner_id", owner_id)
        _require_text("conversation_id", conversation_id)
        _require_text("error_code", error_code)
        with _driver_errors("reopen"), self._ctx.transaction() as conn:
            cursor = conn.execute(_REOPEN_FAILED_MESSAGE_CREATES, (owner_id, conversation_id, error_code))
            return max(int(cursor.rowcount), 0)

    def record_attempt(
        self,
        owner_id: str,
        seq: int,
        *,
        error_code: str | None,
        failed: bool,
        kind: str | None = None,
        update_generation: int | None = None,
    ) -> bool:
        """Count one failed publication attempt; return whether the row was found.

        ``attempts`` counts the attempts in a row that failed with
        ``last_error_code``, and ``error_since`` is when the first of them was
        made: an attempt with another error code starts them again at 1 and
        now. A retryable failure (``failed=False``) leaves the row
        pending. A non-retryable one marks it ``failed``, which
        ``list_pending`` skips; a later retryable attempt does not reopen it.
        ``kind`` and ``update_generation`` guard the update as they do for ``delete``.
        """
        _require_text("owner_id", owner_id)
        _require_seq(seq)
        _require_kind(kind)
        query = _RECORD_FAILED if failed else _RECORD_RETRYABLE
        params: tuple[Any, ...] = (*_attempt_params(error_code, self._ctx.utc_now_iso()), owner_id, seq)
        if kind is not None:
            query += " AND kind = ?"
            params += (kind,)
        if update_generation is not None:
            query += " AND update_generation = ?"
            params += (update_generation,)
        with _driver_errors("attempt record"), self._ctx.transaction() as conn:
            return int(conn.execute(query, params).rowcount) > 0
