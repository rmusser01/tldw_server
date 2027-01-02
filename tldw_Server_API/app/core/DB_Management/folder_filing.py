"""Durable folder decisions and per-target filing provenance, scoped to one reader."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from functools import partial
from typing import TYPE_CHECKING, Any
from uuid import UUID

from .backends.base import BackendType, DatabaseBackend
from .smart_folders import FolderConflict
from .watchlist_reader_schema import _begin_upgrade
from .watchlist_reader_state import ReaderState

if TYPE_CHECKING:
    from .Collections_DB import CollectionsDatabase
    from .Watchlists_DB import WatchlistsDatabase


def apply_filing_article(
    db: CollectionsDatabase, conn: Any, uid: str, version: int, is_read: bool, *, restore_protection: bool = False
) -> None:
    """Use the existing optimistic write, preserving placement and identifying automatic restores."""
    db.apply_article_read(uid, version, is_read, connection=conn)
    if restore_protection:
        return
    db.backend.execute(
        "UPDATE content_items SET filing_version=read_version WHERE user_id=? AND uid=?",
        (db.user_id, uid),
        connection=conn,
    )


def install_filing(backend: DatabaseBackend, conn: Any) -> None:
    """Start with no automatic authority or private overrides on upgraded databases."""
    if _begin_upgrade(backend, conn, "folder_filing") is None:
        _upgrade_targets(backend, conn)
        return
    execute = partial(backend.execute, connection=conn)
    execute("ALTER TABLE smart_folders ADD COLUMN filing_paused INTEGER NOT NULL DEFAULT 0")
    execute("ALTER TABLE smart_folders ADD COLUMN filing_epoch BIGINT NOT NULL DEFAULT 0")
    execute("ALTER TABLE smart_folder_scans ADD COLUMN authored_revision BIGINT")
    execute("ALTER TABLE smart_folder_results ADD COLUMN context_read BOOLEAN")
    # Reconstruct Shared at the content change, even when evaluation finishes
    # after the next explicit decision. The writer already holds the owner lock.
    execute("ALTER TABLE smart_folder_inputs ADD COLUMN changed_seq BIGINT")
    stamp = """UPDATE smart_folder_inputs SET changed_seq=(
        SELECT last_seq FROM watchlist_reader_owners WHERE user_id=NEW.user_id)
        WHERE user_id=NEW.user_id AND entry_uid=NEW.entry_uid"""
    if backend.backend_type == BackendType.POSTGRESQL:
        execute(f"""CREATE FUNCTION folder_stamp() RETURNS trigger AS $$
                     BEGIN {stamp}; RETURN NEW; END; $$ LANGUAGE plpgsql""")
        execute("""CREATE TRIGGER folder_stamp AFTER UPDATE OF content_version ON smart_folder_inputs
                   FOR EACH ROW EXECUTE FUNCTION folder_stamp()""")
    else:
        execute(f"""CREATE TRIGGER folder_stamp AFTER UPDATE OF content_version ON smart_folder_inputs
                    BEGIN {stamp}; END""")
    execute("""CREATE TABLE reader_shared (
        user_id TEXT NOT NULL, entry_uid TEXT NOT NULL, is_read BOOLEAN NOT NULL, version BIGINT NOT NULL,
        PRIMARY KEY(user_id,entry_uid),
        FOREIGN KEY(user_id,entry_uid) REFERENCES scraped_items(user_id,uid) ON DELETE CASCADE)""")
    execute("""CREATE TABLE smart_folder_local (
        user_id TEXT NOT NULL, folder_uid TEXT NOT NULL, entry_uid TEXT NOT NULL,
        is_read BOOLEAN NOT NULL, version BIGINT NOT NULL,
        PRIMARY KEY(user_id,folder_uid,entry_uid),
        FOREIGN KEY(user_id,folder_uid) REFERENCES smart_folders(user_id,uid) ON DELETE CASCADE,
        FOREIGN KEY(user_id,entry_uid) REFERENCES scraped_items(user_id,uid) ON DELETE CASCADE)""")
    execute("CREATE INDEX idx_local_entry ON smart_folder_local(user_id,entry_uid)")
    execute("""CREATE TABLE filing_batches (
        user_id TEXT NOT NULL, uid TEXT NOT NULL, folder_uid TEXT NOT NULL, revision BIGINT NOT NULL,
        scope_version BIGINT NOT NULL, preference_version BIGINT NOT NULL, seq BIGINT NOT NULL,
        created_at TEXT NOT NULL, preview_uid TEXT, undo_uid TEXT, skipped TEXT NOT NULL,
        PRIMARY KEY(user_id,uid), UNIQUE(user_id,preview_uid),
        FOREIGN KEY(user_id,folder_uid) REFERENCES smart_folders(user_id,uid) ON DELETE CASCADE)""")
    execute("CREATE INDEX idx_filing_history ON filing_batches(user_id,folder_uid,seq DESC)")
    execute("""CREATE TABLE filing_targets (
        user_id TEXT NOT NULL, batch_uid TEXT NOT NULL, target_uid TEXT NOT NULL,
        kind TEXT NOT NULL, prior_read BOOLEAN NOT NULL, prior_version BIGINT NOT NULL, prior_origin TEXT,
        applied_version BIGINT NOT NULL, links TEXT NOT NULL, reason TEXT,
        PRIMARY KEY(user_id,batch_uid,target_uid),
        FOREIGN KEY(user_id,batch_uid) REFERENCES filing_batches(user_id,uid) ON DELETE CASCADE)""")
    execute("CREATE INDEX idx_filing_target ON filing_targets(user_id,target_uid,applied_version)")
    execute("""CREATE TABLE filing_deliveries (
        user_id TEXT NOT NULL, folder_uid TEXT NOT NULL, entry_uid TEXT NOT NULL,
        PRIMARY KEY(user_id,folder_uid,entry_uid),
        FOREIGN KEY(user_id,folder_uid) REFERENCES smart_folders(user_id,uid) ON DELETE CASCADE,
        FOREIGN KEY(user_id,entry_uid) REFERENCES scraped_items(user_id,uid) ON DELETE CASCADE)""")
    _upgrade_targets(backend, conn)


_SKIP_TARGET = """INSERT INTO filing_targets(user_id,batch_uid,target_uid,reason,kind,prior_read,
               prior_version,applied_version,links) VALUES(?,?,?,?,'skipped',FALSE,0,0,'[]')"""


def _upgrade_targets(backend: DatabaseBackend, conn: Any) -> None:
    """Normalize previous per-batch skips and pending receipts without replaying any writes."""
    previous = _begin_upgrade(backend, conn, "filing_target_outcomes", target=2)
    if previous is None:
        return
    execute = partial(backend.execute, connection=conn)
    if previous == 1:
        if backend.backend_type == BackendType.POSTGRESQL:
            execute("DROP TRIGGER folder_input_time ON smart_folder_inputs")
            execute("DROP FUNCTION folder_input_time()")
        else:
            execute("DROP TRIGGER folder_input_time")
        _capture_availability(backend, execute)
        return
    execute("ALTER TABLE filing_targets ADD COLUMN pending_uid TEXT")
    # Each field contributes one availability boundary. Later enrichment of
    # a different field must not move the first qualifying match forward.
    execute("""CREATE TABLE smart_folder_input_times (
        user_id TEXT NOT NULL, entry_uid TEXT NOT NULL, version BIGINT NOT NULL,
        seq BIGINT NOT NULL, fields INTEGER NOT NULL, restored INTEGER NOT NULL,
        PRIMARY KEY(user_id,entry_uid,version),
        FOREIGN KEY(user_id,entry_uid) REFERENCES scraped_items(user_id,uid) ON DELETE CASCADE)""")
    _capture_availability(backend, execute)
    execute("""INSERT INTO smart_folder_input_times(user_id,entry_uid,version,seq,fields,restored)
               SELECT user_id,entry_uid,content_version,changed_seq,changed_fields,restored
               FROM smart_folder_inputs WHERE changed_seq IS NOT NULL""")
    for row in execute("SELECT user_id,uid,skipped FROM filing_batches WHERE skipped<>'{}'").rows:
        for key, reason in json.loads(row["skipped"]).items():
            execute(_SKIP_TARGET, (row["user_id"], row["uid"], key, reason))
    execute("UPDATE filing_batches SET skipped='{}' WHERE skipped<>'{}'")
    for row in execute("""SELECT user_id,operation_id,pending FROM reader_operations
           WHERE pending IS NOT NULL AND substr(command,1,7)='filing:'""").rows:
        work = json.loads(row["pending"])
        for key, _, _ in work["writes"]:
            execute(
                """UPDATE filing_targets SET pending_uid=? WHERE user_id=? AND batch_uid=? AND target_uid=?""",
                (row["operation_id"], row["user_id"], work["batch"], key),
            )


def _capture_availability(backend: DatabaseBackend, execute: Any) -> None:
    """Record each missing-to-present transition, independently of cumulative input invalidation."""
    from .smart_folders import SCAN_FIELDS

    available = " + ".join(
        f"CASE WHEN TRIM(COALESCE(OLD.{name},''))='' AND TRIM(COALESCE(NEW.{name},''))<>'' THEN {bit} ELSE 0 END"
        for name, bit in SCAN_FIELDS.items()
    )
    restored = "OLD.status='ignored' AND NEW.status<>'ignored'"
    # The order of AFTER triggers differs between SQLite and PostgreSQL.
    # Use the per-entry transition order, independent of the content trigger.
    stamp = f"""INSERT INTO smart_folder_input_times(user_id,entry_uid,version,seq,fields,restored)
             SELECT NEW.user_id,NEW.uid,COALESCE((SELECT MAX(version) FROM smart_folder_input_times
                    WHERE user_id=NEW.user_id AND entry_uid=NEW.uid),0)+1,last_seq,
                    {available}, CASE WHEN {restored} THEN 1 ELSE 0 END
             FROM watchlist_reader_owners WHERE user_id=NEW.user_id"""  # nosec B608
    condition = f"NEW.user_id IS NOT NULL AND NEW.ingestion_outcome='ingested' AND (({available})>0 OR ({restored}))"
    event = "AFTER UPDATE OF title,summary,content,url,published_at,tags_json,source_uid,status ON scraped_items"
    if backend.backend_type == BackendType.POSTGRESQL:
        execute(f"""CREATE FUNCTION folder_input_time() RETURNS trigger AS $$
                    BEGIN {stamp}; RETURN NEW; END; $$ LANGUAGE plpgsql""")
        execute(f"""CREATE TRIGGER folder_input_time {event}
                    FOR EACH ROW WHEN ({condition}) EXECUTE FUNCTION folder_input_time()""")
    else:
        execute(f"""CREATE TRIGGER folder_input_time {event}
                    WHEN {condition} BEGIN {stamp}; END""")


class FilingStore(ReaderState):
    """Read and write filing evidence within the owner transaction."""

    def __init__(self, db: WatchlistsDatabase, conn: Any) -> None:
        super().__init__(db, conn)
        self.many = partial(db.backend.execute_many, connection=conn)

    def pause(self, folder_uid: UUID, paused: bool, seq: int) -> None:
        """Fence missed deliveries on both suspension and resumption."""
        self.execute(
            """UPDATE smart_folders SET filing_paused=?,filing_epoch=?
               WHERE user_id=? AND uid=? AND filing_paused<>?""",
            (int(paused), seq, self.owner, str(folder_uid), int(paused)),
        )

    def fence_rollout(self, seq: int) -> None:
        """Retire old authority across a rollout gap without changing the user's pause choice."""
        self.execute(
            """UPDATE smart_folders SET filing_epoch=? WHERE user_id=? AND filing_epoch<? AND EXISTS (
               SELECT 1 FROM smart_folder_revisions r WHERE r.user_id=smart_folders.user_id
               AND r.folder_uid=smart_folders.uid AND r.revision=smart_folders.revision
               AND r.filing_from_seq IS NOT NULL)""",
            (seq, self.owner, seq),
        )

    def boundary(self, folder_uid: UUID) -> dict[str, Any]:
        """Read independent filing and processing fences under the owner lock."""
        row = self.execute(
            "SELECT filing_paused,processing_paused,filing_epoch FROM smart_folders WHERE user_id=? AND uid=?",
            (self.owner, str(folder_uid)),
        ).first
        if not row:
            raise KeyError("folder_not_found")
        return row

    def published(self, folder_uid: UUID, *, ids: tuple[UUID, ...] = (), scan_uid: UUID | None = None) -> list[dict]:
        """Authorize only current retained memberships, including the original arrival proofs."""
        query = """SELECT m.*,si.read_origin,l.version AS current_link_version,
             l.article_key,si.url,e.observed_seq,e.is_history AS delayed,s.entered_seq,
             e.original_article_key,fd.entry_uid AS filed,
             EXISTS (SELECT 1 FROM reader_invalidations x WHERE x.user_id=m.user_id
             AND x.target_uid IN (si.uid,si.source_uid,si.monitor_uid) AND x.invalidated_seq>=si.arrival_seq)
             AS invalidated
           FROM smart_folder_memberships m
           JOIN reader_items si ON si.owner_id=m.user_id AND si.uid=m.entry_uid
           JOIN smart_folder_scope s ON s.user_id=m.user_id AND s.folder_uid=m.folder_uid AND s.source_uid=m.source_uid
           LEFT JOIN reader_delivery_links l ON l.user_id=m.user_id AND l.entry_uid=m.entry_uid
           LEFT JOIN reader_delivery_events e ON e.user_id=m.user_id AND e.entry_uid=m.entry_uid
           LEFT JOIN filing_deliveries fd ON fd.user_id=m.user_id AND fd.folder_uid=m.folder_uid AND fd.entry_uid=m.entry_uid
           WHERE m.user_id=? AND m.folder_uid=?"""
        params: tuple[str, ...] = (self.owner, str(folder_uid))
        if ids:
            query += " AND m.entry_uid IN (" + ",".join("?" for _ in ids) + ")"
            params += tuple(map(str, ids))
        if scan_uid:
            query += " AND m.scan_uid=? AND m.is_history=0 AND fd.entry_uid IS NULL"
            params += (str(scan_uid),)
        return self.execute(query + " ORDER BY m.entry_uid", params).rows

    def preview(self, preview_uid: UUID) -> tuple[dict, list[dict]]:
        """Resolve an unconsumed server-issued preview, retaining its observed decisions."""
        scan = self.execute(
            """SELECT a.*,b.uid AS consumed FROM smart_folder_scans a
               LEFT JOIN filing_batches b ON b.user_id=a.user_id AND b.preview_uid=a.snapshot_uid
               WHERE a.user_id=? AND a.snapshot_uid=?""",
            (self.owner, str(preview_uid)),
        ).first
        if not scan:
            raise KeyError("preview_not_found")
        rows = self.execute(
            "SELECT * FROM smart_folder_results WHERE user_id=? AND scan_uid=? AND matched=1 ORDER BY entry_uid",
            (self.owner, scan["scan_uid"]),
        ).rows
        if (
            scan["consumed"]
            or scan["state"] != "ready"
            or scan["staged_count"] != scan["total"]
            or datetime.fromisoformat(scan["expires_at"]) <= datetime.now(timezone.utc)
            or self.execute(
                "SELECT COUNT(*) FROM smart_folder_results WHERE user_id=? AND scan_uid=?",
                (self.owner, scan["scan_uid"]),
            ).scalar
            != scan["total"]
        ):
            raise FolderConflict("stale_folder_preview")
        # Allow read changes, never an added/replaced occurrence or different input.
        if self.execute(
            """SELECT 1 FROM smart_folder_scan_scope s
               JOIN reader_items i ON i.owner_id=s.user_id AND i.source_uid=s.source_uid
               LEFT JOIN smart_folder_inputs h ON h.user_id=s.user_id AND h.entry_uid=i.uid
               LEFT JOIN smart_folder_results r ON r.user_id=s.user_id AND r.scan_uid=s.scan_uid AND r.entry_uid=i.uid
               WHERE s.user_id=? AND s.scan_uid=? AND i.ingestion_outcome='ingested' AND i.status<>'ignored'
               AND (r.entry_uid IS NULL OR r.content_version<>COALESCE(h.content_version,0)) LIMIT 1""",
            (self.owner, scan["scan_uid"]),
        ).first:
            raise FolderConflict("stale_folder_preview")
        return scan, rows

    def create(
        self,
        batch: UUID,
        folder: Any,
        seq: int,
        preview: UUID | None,
        skipped: dict[str, str],
        targets: list[tuple],
        deliveries: list[str],
    ) -> None:
        """Persist the one-shot authority and every target, including overlapping contributions."""
        self.execute(
            """INSERT INTO filing_batches(user_id,uid,folder_uid,revision,scope_version,preference_version,
               seq,created_at,preview_uid,skipped) VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (
                self.owner,
                str(batch),
                str(folder.uid),
                folder.rule_revision,
                folder.scope_version,
                self.preference()["version"],
                seq,
                datetime.now(timezone.utc).isoformat(),
                str(preview) if preview else None,
                "{}",
            ),
        )
        if targets:
            self.many(
                """INSERT INTO filing_targets(user_id,batch_uid,target_uid,kind,prior_read,prior_version,
                        prior_origin,applied_version,links) VALUES(?,?,?,?,?,?,?,?,?)""",
                [(self.owner, str(batch), *target) for target in targets],
            )
        if skipped:
            self.many(_SKIP_TARGET, [(self.owner, str(batch), uid, reason) for uid, reason in skipped.items()])
        if deliveries:
            self.many(
                """INSERT INTO filing_deliveries(user_id,folder_uid,entry_uid)
                         VALUES(?,?,?) ON CONFLICT DO NOTHING""",
                [(self.owner, str(folder.uid), uid) for uid in deliveries],
            )

    def batch(self, uid: UUID, folder_uid: UUID | None = None) -> dict:
        """Address a batch through the signed-in owner and optional route folder."""
        row = self.execute("SELECT * FROM filing_batches WHERE user_id=? AND uid=?", (self.owner, str(uid))).first
        if not row or (folder_uid and row["folder_uid"] != str(folder_uid)):
            raise KeyError("filing_batch_not_found")
        return row

    def history(self, folder_uid: UUID, limit: int, offset: int) -> list[dict]:
        """List just the requested page, newest first."""
        return self.execute(
            "SELECT * FROM filing_batches WHERE user_id=? AND folder_uid=? ORDER BY seq DESC LIMIT ? OFFSET ?",
            (self.owner, str(folder_uid), limit, offset),
        ).rows

    def targets(self, uid: UUID, *, limit: int | None = None, offset: int = 0) -> list[dict]:
        """Retain identities after expiry to explain why an action was skipped."""
        query = "SELECT * FROM filing_targets WHERE user_id=? AND batch_uid=?"
        if limit is None:
            return self.execute(query + " AND kind<>'skipped' ORDER BY target_uid", (self.owner, str(uid))).rows
        return self.execute(query + " ORDER BY target_uid LIMIT ? OFFSET ?", (self.owner, str(uid), limit, offset)).rows

    def affected(self, targets: list[dict], collections: CollectionsDatabase, other: Any) -> list[dict]:
        """Resolve the current labels for one page without retaining article text in history."""
        if not targets:
            return []
        ids = [row["target_uid"] for row in targets]
        params = (self.owner, *ids)
        marks = ",".join("?" for _ in ids)
        entries = self.execute(
            f"""SELECT i.uid,i.title,s.name AS source_name FROM reader_items i
               JOIN sources s ON i.owner_id=s.user_id AND i.source_uid=s.uid
               WHERE i.owner_id=? AND i.ingestion_outcome='ingested' AND i.status<>'ignored'
                 AND i.uid IN ({marks})""",  # nosec B608
            params,
        ).rows
        articles = collections.backend.execute(
            f"SELECT uid,title FROM content_items WHERE user_id=? AND uid IN ({marks})",  # nosec B608
            params,
            connection=other,
        ).rows
        labels = {row["uid"]: {**row, "kind": "source"} for row in entries}
        labels.update({row["uid"]: {**row, "kind": "article"} for row in articles})
        return [labels.get(key, {"uid": key, "kind": "unavailable"}) for key in ids]

    def attributions(self, entries: list[str]) -> list[dict]:
        """Batch resolve active automatic contributions for only the current source versions."""
        if not entries:
            return []
        marks = ",".join("?" for _ in entries)
        return self.execute(
            f"""SELECT t.target_uid,t.applied_version,b.uid AS batch_uid,b.folder_uid,r.definition
               FROM filing_targets t
               JOIN reader_items i ON i.owner_id=t.user_id AND i.uid=t.target_uid
                 AND i.read_version=t.applied_version AND i.read_origin='filing'
               JOIN filing_batches b ON b.user_id=t.user_id AND b.uid=t.batch_uid
               JOIN smart_folders f ON f.user_id=b.user_id AND f.uid=b.folder_uid
               JOIN smart_folder_revisions r ON r.user_id=f.user_id AND r.folder_uid=f.uid AND r.revision=f.revision
               WHERE t.user_id=? AND t.kind='source' AND t.reason IS NULL AND b.undo_uid IS NULL
                 AND t.target_uid IN ({marks}) ORDER BY b.seq DESC""",  # nosec B608
            (self.owner, *entries),
        ).rows

    def article_contributions(self, ids: list[str]) -> list[dict]:
        """Return live, acknowledged article contributions for just this owner's observed page."""
        if not ids:
            return []
        marks = ",".join("?" for _ in ids)
        return self.execute(
            f"""SELECT t.*,b.preference_version,b.folder_uid,r.definition FROM filing_targets t
               JOIN filing_batches b ON b.user_id=t.user_id AND b.uid=t.batch_uid
               JOIN smart_folders f ON f.user_id=b.user_id AND f.uid=b.folder_uid
               JOIN smart_folder_revisions r ON r.user_id=f.user_id AND r.folder_uid=f.uid AND r.revision=f.revision
               WHERE t.user_id=? AND t.kind='article' AND t.reason IS NULL AND t.pending_uid IS NULL
                 AND b.undo_uid IS NULL AND t.target_uid IN ({marks}) ORDER BY b.seq DESC""",  # nosec B608
            (self.owner, *ids),
        ).rows

    def target_counts(self, uid: UUID) -> dict:
        """Report total distinct changes even on the last affected-target page."""
        return self.execute(
            """SELECT COUNT(*) AS targets,COUNT(reason) AS skipped,COUNT(pending_uid) AS pending,
                      COUNT(CASE WHEN kind='source' THEN 1 END) AS sources,
                      COUNT(CASE WHEN kind='article' THEN 1 END) AS articles
               FROM filing_targets WHERE user_id=? AND batch_uid=?""",
            (self.owner, str(uid)),
        ).one

    def contribution(self, uid: str, version: int) -> dict | None:
        """Only an application still at exactly the current decision version may contribute."""
        return self.execute(
            """SELECT t.*,b.preference_version FROM filing_targets t
               JOIN filing_batches b ON b.user_id=t.user_id AND b.uid=t.batch_uid
               WHERE t.user_id=? AND t.target_uid=? AND t.applied_version=? AND t.reason IS NULL
               AND t.pending_uid IS NULL
               AND b.undo_uid IS NULL LIMIT 1""",
            (self.owner, uid, version),
        ).first

    def queue(self, batch: UUID, op: UUID, writes: list[tuple]) -> None:
        """Only these article changes await a counterpart receipt."""
        self.many(
            "UPDATE filing_targets SET pending_uid=? WHERE user_id=? AND batch_uid=? AND target_uid=?",
            [(str(op), self.owner, str(batch), key) for key, _, _ in writes],
        )

    def competing(self, uid: str, version: int) -> list[dict]:
        """Only outstanding automatic clearances of this exact decision can overlap an undo."""
        return self.execute(
            """SELECT t.*,b.folder_uid,b.scope_version,b.revision,b.seq,b.preference_version,b.undo_uid
               FROM filing_targets t JOIN filing_batches b ON b.user_id=t.user_id AND b.uid=t.batch_uid
               WHERE t.user_id=? AND t.kind='article' AND t.target_uid=? AND t.applied_version=?
               AND t.pending_uid=b.uid AND t.reason IS NULL AND b.undo_uid IS NULL""",
            (self.owner, uid, version),
        ).rows

    def join_competitor(self, batch: UUID, uid: str) -> None:
        """Acknowledge this target alone after validating that its clearance is already effective."""
        self.execute(
            """UPDATE filing_targets SET pending_uid=NULL
               WHERE user_id=? AND batch_uid=? AND target_uid=? AND pending_uid=?""",
            (self.owner, str(batch), uid, str(batch)),
        )

    def acknowledge(self, batch: UUID, op: UUID) -> None:
        """An acknowledgement cannot clear work belonging to a different operation."""
        self.execute(
            "UPDATE filing_targets SET pending_uid=NULL WHERE user_id=? AND batch_uid=? AND pending_uid=?",
            (self.owner, str(batch), str(op)),
        )

    def linked_keys(self, target: dict) -> set[str]:
        """Return only frozen keys still attached to the very same article and retained copy."""
        from ..Watchlists.delivery import article_key

        proof = {entry: (version, key) for entry, version, key, *_ in json.loads(target["links"])}
        return {
            link["article_key"]
            for link in self.links(tuple(map(UUID, proof)), from_collections=False)
            if link["article_uid"] == target["target_uid"]
            and proof[link["entry_uid"]] == (link["version"], link["article_key"])
            and link["article_key"] == article_key(link["url"])
        }

    def check_deletion(self, folder: UUID, latest: UUID | None) -> None:
        """The owner lock covers the history observation and every outstanding restoration."""
        head = self.history(folder, limit=1, offset=0)
        if (UUID(head[0]["uid"]) if head else None) != latest:
            raise FolderConflict("filing_history_changed")
        if self.execute(
            """SELECT 1 FROM filing_batches b JOIN filing_targets t
               ON t.user_id=b.user_id AND t.batch_uid=b.uid AND t.pending_uid=b.undo_uid
               WHERE b.user_id=? AND b.folder_uid=? AND b.undo_uid IS NOT NULL LIMIT 1""",
            (self.owner, str(folder)),
        ).scalar:
            raise FolderConflict("filing_undo_pending")

    def keep_decisions(self, folder: UUID) -> None:
        """Only retained, connected decisions survive deletion as another batch's baseline."""
        candidates = self.execute(
            """SELECT t.*,b.preference_version FROM filing_targets t
                 JOIN filing_batches b ON b.user_id=t.user_id AND b.uid=t.batch_uid
                 WHERE b.user_id=? AND b.folder_uid=? AND b.undo_uid IS NULL
                   AND t.pending_uid IS NULL AND t.reason IS NULL AND EXISTS (
                        SELECT 1 FROM filing_targets other WHERE other.user_id=t.user_id
                        AND other.target_uid=t.target_uid AND other.kind=t.kind
                        AND other.batch_uid<>t.batch_uid AND other.applied_version=t.applied_version)""",
            (self.owner, str(folder)),
        ).rows
        pref = self.preference()
        for target in candidates:
            if target["kind"] == "article":
                if (
                    pref["mode"] != "unified"
                    or pref["version"] != target["preference_version"]
                    or not self.linked_keys(target)
                ):
                    continue
            else:
                entry = self.retained(target["target_uid"])
                if not entry or entry["read_version"] != target["applied_version"]:
                    continue
            self.execute(
                """UPDATE filing_targets SET prior_read=TRUE
                   WHERE user_id=? AND target_uid=? AND kind=? AND applied_version=? AND batch_uid<>?""",
                (self.owner, target["target_uid"], target["kind"], target["applied_version"], target["batch_uid"]),
            )

    def end(self, uid: UUID, op: UUID) -> None:
        """Close this contribution before checking whether another one remains."""
        self.acknowledge(uid, uid)
        self.execute("UPDATE filing_batches SET undo_uid=? WHERE user_id=? AND uid=?", (str(op), self.owner, str(uid)))

    def skip(self, batch: UUID, uid: str, reason: str) -> None:
        """Keep the reason with the original affected target."""
        self.execute(
            "UPDATE filing_targets SET reason=? WHERE user_id=? AND batch_uid=? AND target_uid=?",
            (reason, self.owner, str(batch), uid),
        )

    def source(self, uid: str, version: int, seq: int, is_read: bool, origin: str | None) -> None:
        """Clear or restore only the source while preserving Shared even before any folder exists."""
        self.preserve_shared(uid)
        if not self.execute(
            """UPDATE scraped_items SET is_read=?,read_version=?,read_origin=?
               WHERE user_id=? AND uid=? AND read_version=? RETURNING uid""",
            (is_read, seq, origin, self.owner, uid, version),
        ).scalar:
            raise FolderConflict("stale_filing_source")

    def retained(self, uid: str) -> dict | None:
        """Resolve the original stable occurrence without relying on its current folder membership."""
        return self.execute(
            """SELECT read_version,is_read FROM reader_items WHERE owner_id=? AND uid=?
               AND ingestion_outcome='ingested' AND status<>'ignored'""",
            (self.owner, uid),
        ).first
