"""Owner-bound selections, operation receipts and sequenced reading decisions."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from functools import partial
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from .backends.base import BackendType, DatabaseBackend
from .watchlist_reader_schema import _begin_upgrade, ensure_reader_operations, next_reader_sequence, reader_ready

if TYPE_CHECKING:
    from .Collections_DB import CollectionsDatabase
    from .Watchlists_DB import ScrapedItemRow, WatchlistsDatabase


class ReaderConflict(ValueError):
    """The caller must refresh a stale selection or provide a fresh operation ID."""


def ensure_reader_state_schema(backend: DatabaseBackend) -> None:
    """Install the decision log without copying article content or changing old reads."""
    with backend.transaction() as conn:
        ensure_reader_operations(backend, conn)
        if _begin_upgrade(backend, conn, "reading_sync") is not None:
            backend.execute(
                """CREATE TABLE reader_preferences (
                   user_id TEXT PRIMARY KEY, mode TEXT NOT NULL, version BIGINT NOT NULL)""",
                connection=conn,
            )
        if _begin_upgrade(backend, conn, "reader_state") is None:
            return
        execute = partial(backend.execute, connection=conn)
        execute("""CREATE TABLE reader_selections (
                user_id TEXT NOT NULL, uid TEXT NOT NULL, expires_at TEXT NOT NULL,
                snapshot TEXT NOT NULL, PRIMARY KEY (user_id, uid))""")
        execute("CREATE INDEX idx_reader_expiry ON reader_selections(user_id, expires_at)")
        execute("""CREATE TABLE reader_decisions (
                user_id TEXT NOT NULL, entry_uid TEXT NOT NULL, seq BIGINT NOT NULL,
                operation_id TEXT NOT NULL, prior_shared BOOLEAN, shared_read BOOLEAN, reviewed BOOLEAN,
                PRIMARY KEY (user_id, entry_uid, seq))""")


class ReaderJournal:
    """Persist decisions with their origin, including an immutable pending delivery."""

    def __init__(self, db: WatchlistsDatabase | CollectionsDatabase, connection: Any) -> None:
        self.owner = db.user_id
        self.execute = partial(db.backend.execute, connection=connection)

    def receipt(self, operation_id: UUID, command: str) -> str | None:
        """Replay only a byte-identical canonical command from the same owner."""
        row = self.execute(
            "SELECT command,result FROM reader_operations WHERE user_id = ? AND operation_id = ?",
            (self.owner, str(operation_id)),
        ).first
        if not row:
            return None
        if row["command"] != command:
            raise ReaderConflict("reader_operation_reused")
        return str(row["result"])

    def record(self, operation_id: UUID, seq: int, command: str, result: str, pending: str | None = None) -> None:
        """Record a Collections decision or the paired Watchlists write."""
        self.execute(
            """INSERT INTO reader_operations(user_id,operation_id,seq,command,result,pending)
            VALUES (?,?,?,?,?,?)""",
            (self.owner, str(operation_id), seq, command, result, pending),
        )

    def finish(self, operation_id: UUID, result: str, pending: str | None = None) -> None:
        """Attach a pending write to the receipt or acknowledge its completion."""
        self.execute(
            "UPDATE reader_operations SET result=?, pending=? WHERE user_id=? AND operation_id=?",
            (result, pending, self.owner, str(operation_id)),
        )

    def pending_ids(self, limit: int) -> list[UUID]:
        """Page outstanding operations in sequence order."""
        rows = self.execute(
            """SELECT operation_id FROM reader_operations WHERE user_id=? AND pending IS NOT NULL
               ORDER BY seq,operation_id LIMIT ?""",
            (self.owner, limit),
        ).rows
        return [UUID(row["operation_id"]) for row in rows]

    def manual_handoffs(self) -> list[dict[str, Any]]:
        """Outstanding origin receipts reserve their frozen counterparts until revalidated."""
        return self.execute(
            """SELECT operation_id,command,result,pending FROM reader_operations
               WHERE user_id=? AND pending IS NOT NULL AND substr(command,1,7)<>'filing:'
               ORDER BY seq,operation_id""",
            (self.owner,),
        ).rows

    def pending(self, operation_id: UUID) -> dict[str, Any] | None:
        """Reread the work under the owner lock before dispatch."""
        return self.execute(
            """SELECT command,result,pending FROM reader_operations
               WHERE user_id=? AND operation_id=? AND pending IS NOT NULL""",
            (self.owner, str(operation_id)),
        ).first


class ReaderState(ReaderJournal):
    """Use a single pinned transaction for authorization, mutations and their receipt."""

    def __init__(self, db: WatchlistsDatabase, connection: Any) -> None:
        super().__init__(db, connection)
        self.db = db
        self.connection = connection

    def preference(self) -> dict[str, Any]:
        """Read the current sync mode without creating an implicit change."""
        return self.execute("SELECT mode,version FROM reader_preferences WHERE user_id=?", (self.owner,)).first or {
            "mode": "unified",
            "version": 0,
        }

    def set_preference(self, mode: str, version: int) -> None:
        """Advance the revision under the owner lock without touching old flags."""
        self.execute(
            """INSERT INTO reader_preferences(user_id,mode,version) VALUES (?,?,?)
               ON CONFLICT(user_id) DO UPDATE SET mode=excluded.mode,version=excluded.version""",
            (self.owner, mode, version),
        )

    def links(self, ids: tuple[UUID, ...], *, from_collections: bool) -> list[dict[str, Any]]:
        """Retrieve only proven, currently owned links, never an inferred URL match."""
        field = "article_uid" if from_collections else "entry_uid"
        marks = ",".join("?" for _ in ids)
        return self.execute(
            f"""SELECT l.entry_uid,l.article_uid,l.article_key,l.version,i.url,s.uid,s.name
                 FROM reader_delivery_links l
                 JOIN reader_items i ON i.owner_id=l.user_id AND i.uid=l.entry_uid
                 JOIN sources s ON s.user_id=l.user_id AND s.uid=i.source_uid
                 WHERE l.user_id=? AND l.{field} IN ({marks})
                   AND i.ingestion_outcome='ingested' AND i.status<>'ignored'
                 ORDER BY l.entry_uid""",  # nosec B608
            (self.owner, *(str(uid) for uid in ids)),
        ).rows

    def lock(self) -> None:
        """Serialize retries before checking receipts, without advancing the sequence."""
        query = "SELECT ready FROM watchlist_reader_owners WHERE user_id = ?"
        if self.db.backend.backend_type == BackendType.POSTGRESQL:
            query += " FOR UPDATE"
        if not self.execute(query, (self.owner,)).scalar:
            raise ReaderConflict("reader_not_ready")

    def save_selection(self, uid: UUID, expires_at: datetime, snapshot: str) -> None:
        """Expire old snapshots for this owner when creating a new selection."""
        self.execute(
            "DELETE FROM reader_selections WHERE user_id = ? AND expires_at <= ?",
            (self.owner, datetime.now(timezone.utc).isoformat()),
        )
        self.execute(
            "INSERT INTO reader_selections(user_id,uid,expires_at,snapshot) VALUES (?,?,?,?)",
            (self.owner, str(uid), expires_at.isoformat(), snapshot),
        )

    def selection(self, uid: UUID) -> str:
        """Return only the authenticated owner's stored intent and target versions."""
        snapshot = self.execute(
            "SELECT snapshot FROM reader_selections WHERE user_id = ? AND uid = ?", (self.owner, str(uid))
        ).scalar
        if snapshot is None:
            raise KeyError("selection_not_found")
        return str(snapshot)

    def preserve_shared(self, uid: str) -> None:
        """Snapshot Shared before the first source-only change."""
        self.execute(
            """INSERT INTO reader_shared(user_id,entry_uid,is_read,version)
               SELECT user_id,uid,is_read,read_version FROM scraped_items WHERE user_id=? AND uid=?
               ON CONFLICT DO NOTHING""",
            (self.owner, uid),
        )

    def shared_read_at(self, uid: UUID, eligible_seq: int) -> bool:
        """Recover Shared just before the next decision, including the initial migration seed."""
        row = self.execute(
            """SELECT COALESCE((
                   SELECT d.prior_shared FROM reader_decisions d
                   WHERE d.user_id = i.owner_id AND d.entry_uid = i.uid
                   AND d.seq > ? AND d.shared_read IS NOT NULL ORDER BY d.seq LIMIT 1
               ), (
                   SELECT d.shared_read FROM reader_decisions d
                   WHERE d.user_id = i.owner_id AND d.entry_uid = i.uid
                   AND d.shared_read IS NOT NULL ORDER BY d.seq DESC LIMIT 1
               ), s.is_read, i.is_read) AS shared_read
               FROM reader_items i LEFT JOIN reader_shared s ON s.user_id=i.owner_id AND s.entry_uid=i.uid
               WHERE i.owner_id = ? AND i.uid = ? AND i.arrival_seq <= ?""",
            (eligible_seq, self.owner, str(uid), eligible_seq),
        ).first
        if not row:
            raise KeyError("item_not_found")
        return bool(row["shared_read"])

    def local(self, folder_uid: UUID, uid: UUID) -> dict[str, Any] | None:
        """Return the private override while the occurrence is retained, including outside scope."""
        return self.execute(
            "SELECT is_read,version FROM smart_folder_local WHERE user_id=? AND folder_uid=? AND entry_uid=?",
            (self.owner, str(folder_uid), str(uid)),
        ).first

    def tracking_change(self, folder_uid: UUID, independent: bool, seq: int) -> None:
        """Discard old overrides and seed already-published members on an explicit switch."""
        key = (self.owner, str(folder_uid))
        self.execute("DELETE FROM smart_folder_local WHERE user_id=? AND folder_uid=?", key)
        if independent:
            self.execute(
                """INSERT INTO smart_folder_local(user_id,folder_uid,entry_uid,is_read,version)
                   SELECT m.user_id,m.folder_uid,m.entry_uid,COALESCE(s.is_read,m.is_read),?
                   FROM smart_folder_memberships m
                   LEFT JOIN reader_shared s ON s.user_id=m.user_id AND s.entry_uid=m.entry_uid
                   WHERE m.user_id=? AND m.folder_uid=?""",
                (seq, *key),
            )

    def apply_flags(
        self,
        rows: list[ScrapedItemRow],
        *,
        is_read: bool | None = None,
        reviewed: bool | None = None,
        status: str | None = None,
        queued_for_briefing: bool | None = None,
        operation_id: UUID | None = None,
        command: str | None = None,
        versions: dict[int, dict[str, Any]] | None = None,
        live_scope: bool = False,
        capped: bool = False,
        local_folder: UUID | None = None,
    ) -> dict[str, list[str]]:
        """Commit explicit decisions even when every requested boolean is already set."""
        if is_read is not None and status == "ignored":
            raise ReaderConflict("ignore_and_read_must_be_separate")
        result: dict[str, list[str]] = {"changed": [], "unchanged": []}
        if is_read is not None:
            self.lock()
        seq = next_reader_sequence(self.db, self.connection, require_ready=is_read is not None)
        # Check readiness under the owner's sequence lock. A legacy writer cannot
        # slip through between the final backfill check and the first reader action.
        if (
            versions is not None
            and (is_read is not None or reviewed is not None)
            and reader_ready(self.db, connection=self.connection)
        ):
            if live_scope and (capped or set(versions) != {row.id for row in rows}):
                raise ReaderConflict("stale_reader_selection")
            for row in rows:
                version = versions.get(row.id, {})
                if (
                    version.get("uid") != row.uid
                    or (is_read is not None and version.get("read_version") != row.read_version)
                    or (reviewed is not None and version.get("review_version") != row.review_writer)
                ):
                    raise ReaderConflict("stale_reader_entry")
        if not rows:
            return result
        operation = str(operation_id or uuid4())
        for row in rows:
            local_change = False
            if local_folder and is_read is not None:
                local = self.local(local_folder, UUID(row.uid))
                if not local:
                    raise ReaderConflict("stale_folder_selection")
                local_change = bool(local["is_read"]) != is_read
                self.execute(
                    """UPDATE smart_folder_local SET is_read=?,version=?
                       WHERE user_id=? AND folder_uid=? AND entry_uid=?""",
                    (is_read, seq, self.owner, str(local_folder), row.uid),
                )
                if not is_read:
                    result["changed" if local_change else "unchanged"].append(row.uid)
                    continue
            prior_shared = None
            if is_read is not None:
                if local_folder:
                    self.preserve_shared(row.uid)
                else:
                    # No override is necessary while Source and Shared coincide.
                    override = self.execute(
                        "DELETE FROM reader_shared WHERE user_id=? AND entry_uid=? RETURNING is_read",
                        (self.owner, row.uid),
                    ).first
                    prior_shared = bool(override["is_read"]) if override else row.is_read
                    local_change = prior_shared != is_read
            changed = self.db._item_patch_changes(
                row, is_read=is_read, reviewed=reviewed, status=status, queued_for_briefing=queued_for_briefing
            )
            result["changed" if changed or local_change else "unchanged"].append(row.uid)
            if not changed and is_read is None and reviewed is None:
                continue
            if is_read is not None and (row.ingestion_outcome != "ingested" or row.status == "ignored"):
                raise ReaderConflict("item_not_readable")
            updated = self.execute(
                """UPDATE scraped_items SET
                       is_read = COALESCE(?, is_read),
                       read_version = COALESCE(?, read_version),
                       read_origin = COALESCE(?, read_origin),
                       reviewed = COALESCE(?, reviewed), review_writer = review_writer + ?,
                       status = COALESCE(?, status), queued_for_briefing = COALESCE(?, queued_for_briefing)
                   WHERE id = ? AND uid = ? AND read_version = ? AND review_writer = ?
                   AND status = ? AND queued_for_briefing = ?
                   AND id IN (SELECT id FROM reader_items WHERE owner_id = ? AND id = ? AND uid = ?)
                   RETURNING id""",
                (
                    is_read,
                    seq if is_read is not None else None,
                    "manual" if is_read is not None else None,
                    int(reviewed) if reviewed is not None else None,
                    int(reviewed is not None),
                    status,
                    int(queued_for_briefing) if queued_for_briefing is not None else None,
                    row.id,
                    row.uid,
                    row.read_version,
                    row.review_writer,
                    row.status,
                    row.queued_for_briefing,
                    self.owner,
                    row.id,
                    row.uid,
                ),
            ).scalar
            if updated is None:
                raise ReaderConflict("stale_reader_entry")
            if is_read is not None or reviewed is not None:
                self.execute(
                    """INSERT INTO reader_decisions
                       (user_id,entry_uid,seq,operation_id,prior_shared,shared_read,reviewed)
                       VALUES (?,?,?,?,?,?,?)""",
                    (
                        self.owner,
                        row.uid,
                        seq,
                        operation,
                        prior_shared,
                        None if local_folder else is_read,
                        reviewed,
                    ),
                )
        if is_read is not None or reviewed is not None:
            if command is None:
                command = json.dumps(
                    {
                        "is_read": is_read,
                        "reviewed": reviewed,
                        "status": status,
                        "queued_for_briefing": queued_for_briefing,
                    }
                )
            self.record(UUID(operation), seq, command, json.dumps(result))
        return result
