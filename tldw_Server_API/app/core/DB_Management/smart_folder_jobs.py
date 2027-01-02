"""Durable, owner-local Smart Folder scan outbox and claim checkpoints."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from functools import partial
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from .backends.base import BackendType, DatabaseBackend
from .folder_grants import GrantStore, install_grants
from .smart_folders import FolderConflict, get_folder, resolve_scope
from .watchlist_reader_schema import _begin_upgrade, folder_reader_ready, next_reader_sequence

if TYPE_CHECKING:
    from ...api.v1.schemas.smart_folders import ScanPage, ScanRequest
    from ..Watchlists.folder_scan import WorkerProgress
    from .Watchlists_DB import WatchlistsDatabase


def _now() -> str:
    """Store UTC timestamps for health displays, never as eligibility boundaries."""
    return datetime.now(timezone.utc).isoformat()


def install_folder_jobs(backend: DatabaseBackend, conn: Any) -> None:
    """Journal accepted entries and changed matching inputs in their original transaction."""
    if _begin_upgrade(backend, conn, "smart_folder_jobs") is not None:
        _install_operations(backend, conn)
    install_grants(backend, conn)
    if _begin_upgrade(backend, conn, "smart_folder_coverage") is None:
        return
    execute = partial(backend.execute, connection=conn)
    execute("""CREATE TABLE smart_folder_uncovered (
        user_id TEXT NOT NULL, scan_uid TEXT NOT NULL, entry_uid TEXT NOT NULL,
        PRIMARY KEY(user_id,scan_uid,entry_uid),
        FOREIGN KEY(user_id,scan_uid) REFERENCES smart_folder_operations(user_id,scan_uid) ON DELETE CASCADE,
        FOREIGN KEY(user_id,entry_uid) REFERENCES scraped_items(user_id,uid) ON DELETE CASCADE)""")
    execute("CREATE INDEX idx_uncovered_entry ON smart_folder_uncovered(user_id,entry_uid)")
    # Reconstruct existing gaps once. Ignore drafts and completed work that
    # predates any failure. Normal reader queries never decode private requests.
    rows = execute("""SELECT o.user_id,o.scan_uid,o.folder_uid,o.revision,o.scope_version,o.state,o.request
        FROM smart_folder_operations o WHERE o.mode IN ('incremental','rebuild') AND
        ((o.state<>'completed' AND o.inputs<>'full') OR (o.state='completed' AND EXISTS (
            SELECT 1 FROM smart_folder_operations x WHERE x.user_id=o.user_id AND x.folder_uid=o.folder_uid
            AND x.state IN ('failed','cancelled') AND x.inputs<>'full' AND x.updated_at<o.updated_at)))
        ORDER BY o.updated_at,o.scan_uid""").rows
    for row in rows:
        ids = tuple(UUID(uid) for uid in json.loads(row["request"])["entry_uids"])
        if row["state"] == "completed":
            cover_targets(execute, row, ids)
        else:
            _track_targets(execute, row["user_id"], row["scan_uid"], ids)


def _install_operations(backend: DatabaseBackend, conn: Any) -> None:
    """Create the initial outbox and capture changes to retained entries."""
    execute = partial(backend.execute, connection=conn)
    execute("ALTER TABLE smart_folders ADD COLUMN processing_paused INTEGER NOT NULL DEFAULT 0")
    execute("""CREATE TABLE smart_folder_operations (
        user_id TEXT NOT NULL, scan_uid TEXT NOT NULL, folder_uid TEXT, request TEXT NOT NULL,
        mode TEXT NOT NULL, revision BIGINT, scope_version BIGINT, inputs TEXT NOT NULL,
        job_uid TEXT, generation BIGINT NOT NULL DEFAULT 0,
        lease_id TEXT, state TEXT NOT NULL DEFAULT 'dispatching', reason_code TEXT,
        cursor TEXT, processed BIGINT NOT NULL DEFAULT 0, total BIGINT NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL, updated_at TEXT NOT NULL, PRIMARY KEY (user_id,scan_uid),
        FOREIGN KEY (user_id,folder_uid) REFERENCES smart_folders(user_id,uid) ON DELETE CASCADE)""")
    execute("""CREATE INDEX idx_folder_dispatch ON smart_folder_operations(user_id,created_at)
               WHERE state='dispatching'""")
    execute("""CREATE INDEX idx_folder_operations ON smart_folder_operations(user_id,folder_uid,created_at)""")
    execute("""CREATE TABLE smart_folder_dirty (
        user_id TEXT NOT NULL, entry_uid TEXT NOT NULL, PRIMARY KEY(user_id,entry_uid),
        FOREIGN KEY(user_id,entry_uid) REFERENCES scraped_items(user_id,uid) ON DELETE CASCADE)""")
    # Capture insert, enrichment and ignore/restore once, across poll, push and old writers.
    statement = """INSERT INTO smart_folder_dirty(user_id,entry_uid)
        SELECT NEW.user_id,NEW.entry_uid WHERE EXISTS (
          SELECT 1 FROM smart_folders WHERE user_id=NEW.user_id)
        ON CONFLICT(user_id,entry_uid) DO NOTHING"""
    if backend.backend_type == BackendType.POSTGRESQL:
        execute(f"""CREATE FUNCTION folder_dirty() RETURNS trigger AS $$
            BEGIN {statement}; RETURN NEW; END; $$ LANGUAGE plpgsql""")
        execute("""CREATE TRIGGER folder_dirty AFTER INSERT OR UPDATE OF content_version ON smart_folder_inputs
                   FOR EACH ROW EXECUTE FUNCTION folder_dirty()""")
    else:
        for name, operation in (("insert", "INSERT"), ("change", "UPDATE OF content_version")):
            execute(f"""CREATE TRIGGER folder_dirty_{name} AFTER {operation} ON smart_folder_inputs
                       BEGIN {statement}; END""")
    # A pre-worker database may have had saves or deliveries without dispatch.
    for row in execute(
        """SELECT f.user_id,f.uid,f.scope_version,r.rule_revision FROM smart_folders f
           JOIN smart_folder_revisions r ON r.user_id=f.user_id AND r.folder_uid=f.uid AND r.revision=f.revision"""
    ).rows:
        from ...api.v1.schemas.smart_folders import ScanRequest

        request = ScanRequest(
            mode="rebuild", folder_uid=row["uid"], revision=row["rule_revision"], scope_version=row["scope_version"]
        )
        _insert(execute, row["user_id"], request)


def _track_targets(execute: Any, owner: str, scan_uid: str, ids: tuple[UUID, ...]) -> None:
    """Track the retained entries of a targeted attempt until successfully evaluated."""
    marks = ",".join("?" for _ in ids)
    execute(
        f"""INSERT INTO smart_folder_uncovered(user_id,scan_uid,entry_uid)
            SELECT user_id,?,uid FROM scraped_items WHERE user_id=? AND uid IN ({marks})""",  # nosec B608
        (scan_uid, owner, *map(str, ids)),
    )


def cover_targets(execute: Any, scan: dict[str, Any], ids: tuple[UUID, ...]) -> None:
    """Retire covered failures in the same transaction as publication, including misses."""
    query = """DELETE FROM smart_folder_uncovered WHERE user_id=? AND scan_uid IN (
        SELECT scan_uid FROM smart_folder_operations WHERE user_id=? AND folder_uid=?
        AND revision=? AND scope_version=? AND (scan_uid=? OR state IN ('failed','cancelled')))"""
    if ids:
        query += " AND entry_uid IN (" + ",".join("?" for _ in ids) + ")"
    execute(
        query,
        (
            scan["user_id"],
            scan["user_id"],
            scan["folder_uid"],
            scan["revision"],
            scan["scope_version"],
            scan["scan_uid"],
            *map(str, ids),
        ),
    )


def _target_versions(execute: Any, owner: str, request: ScanRequest) -> str:
    """Bind targeted delivery dispatch to the original entry versions and source periods."""
    if request.mode != "incremental" or not request.entry_uids:
        return "full"
    marks = ",".join("?" for _ in request.entry_uids)
    rows = execute(
        f"""SELECT i.uid,s.period,COALESCE(v.content_version,0) AS version FROM scraped_items i
            JOIN smart_folder_scope s ON s.user_id=i.user_id AND s.source_uid=i.source_uid AND s.left_seq IS NULL
            LEFT JOIN smart_folder_inputs v ON v.user_id=i.user_id AND v.entry_uid=i.uid
            WHERE i.user_id=? AND s.folder_uid=? AND i.uid IN ({marks}) ORDER BY i.uid""",  # nosec B608
        (owner, str(request.folder_uid), *map(str, request.entry_uids)),
    ).rows
    if len(rows) != len(set(request.entry_uids)):
        raise KeyError("item_not_found")
    versions = ",".join(f"{row['uid']}:{row['period']}:{row['version']}" for row in rows)
    return hashlib.sha256(versions.encode()).hexdigest()


def _insert(execute: Any, owner: str, request: ScanRequest, *, exhausted: bool = False) -> None:
    """Record a private request once. Only the opaque scan ID crosses into Jobs."""
    uid = request.draft.uid if request.draft else request.folder_uid
    now = _now()
    inserted = execute(
        """INSERT INTO smart_folder_operations(user_id,scan_uid,folder_uid,request,mode,revision,scope_version,
           inputs,created_at,updated_at,state) VALUES(?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(user_id,scan_uid) DO NOTHING""",
        (
            owner,
            str(request.scan_uid),
            str(uid) if uid else None,
            request.model_dump_json(),
            request.mode,
            request.revision,
            request.scope_version,
            "empty" if exhausted else _target_versions(execute, owner, request),
            now,
            now,
            "completed" if exhausted else "dispatching",
        ),
    )
    if inserted.rowcount and not exhausted and request.mode == "incremental" and request.entry_uids:
        _track_targets(execute, owner, str(request.scan_uid), request.entry_uids)


class ScanOperations:
    """Use the owner's existing transaction and reader lock for every mutable checkpoint."""

    def __init__(self, db: WatchlistsDatabase, conn: Any = None) -> None:
        self.db = db
        self.conn = conn
        self.owner = db.user_id
        self.execute = partial(db.backend.execute, connection=conn)

    def rebuild(self, folder_uid: UUID) -> None:
        """Capture a scope or rule change, including a transition to zero sources."""
        from ...api.v1.schemas.smart_folders import ScanRequest

        folder = get_folder(self.db, folder_uid, connection=self.conn)
        if self.execute(
            "SELECT processing_paused FROM smart_folders WHERE user_id=? AND uid=?", (self.owner, str(folder_uid))
        ).scalar:
            # Edits and scope removals stay live. Resume builds the then-current definition.
            return
        _insert(
            self.execute,
            self.owner,
            ScanRequest(
                mode="rebuild",
                folder_uid=folder.uid,
                revision=folder.rule_revision,
                scope_version=folder.scope_version,
                grant_uid=GrantStore(self.db, self.conn).current(folder.uid, folder.rule_revision),
                semantic=folder.needs_vectors,
            ),
        )
        self.db.request_folder_dispatch()

    def verify(self, request: ScanRequest) -> None:
        """Reject closed periods, revoked folders, paused processing and unowned drafts."""
        if not folder_reader_ready(self.db, connection=self.conn):
            raise FolderConflict("reader_not_ready")
        uid = request.draft.uid if request.draft else request.folder_uid
        if uid:
            folder = get_folder(self.db, uid, connection=self.conn)
            if folder.owner != self.owner:
                raise KeyError("folder_not_found")
            if (request.revision, request.scope_version) != (folder.rule_revision, folder.scope_version):
                raise FolderConflict("stale_folder_scan")
            if request.authored_revision not in (None, folder.revision):
                raise FolderConflict("folder_revision_conflict")
            if self.execute(
                "SELECT processing_paused FROM smart_folders WHERE user_id=? AND uid=?", (self.owner, str(uid))
            ).scalar:
                raise FolderConflict("processing_paused")
        if request.draft:
            resolve_scope(self.db, request.draft.scope, connection=self.conn, require_owned=True)

    def pause_processing(self, folder_uid: UUID, paused: bool) -> None:
        """Invalidate outstanding work across pause and resume, even if no worker observed the gap."""
        seq = next_reader_sequence(self.db, self.conn)
        changed = self.execute(
            """UPDATE smart_folders SET processing_paused=?,scope_version=? WHERE user_id=? AND uid=?
               AND processing_paused<>?""",
            (int(paused), seq, self.owner, str(folder_uid), int(paused)),
        )
        if not changed.rowcount:
            get_folder(self.db, folder_uid, connection=self.conn)
        elif not paused:
            self.rebuild(folder_uid)

    def save(self, request: ScanRequest) -> dict[str, Any]:
        """Idempotently stage an explicit, server-created scan for dispatch."""
        from ...api.v1.schemas.smart_folders import ScanRequest

        self.verify(request)
        _insert(self.execute, self.owner, request)
        row = self.get(request.scan_uid)
        if ScanRequest.model_validate_json(row["request"]) != request:
            raise FolderConflict("scan_id_reused")
        return row

    def retry(self, scan_uid: UUID) -> dict[str, Any]:
        """Narrow an authenticated retry to surviving targets, never reinterpret an empty set as all."""
        from ...api.v1.schemas.smart_folders import ScanRequest

        row = self.get(scan_uid)
        if row["state"] not in {"failed", "cancelled"}:
            raise FolderConflict("scan_not_retryable")
        request = ScanRequest.model_validate_json(row["request"])
        if request.grant_uid and request.mode in {"preview", "sample"}:
            raise FolderConflict("folder_permission_required")
        self.verify(request)
        fresh = request.model_copy(update={"scan_uid": uuid4()})
        if request.mode == "incremental" and request.entry_uids:
            marks = ",".join("?" for _ in request.entry_uids)
            retained = self.execute(
                f"""SELECT i.uid,
                        EXISTS (SELECT 1 FROM smart_folder_exceptions x
                                WHERE x.user_id=s.user_id AND x.folder_uid=s.folder_uid
                                AND x.kind IS NOT NULL AND x.target_uid IN (i.uid,i.source_uid)) AS resolved
                    FROM reader_items i JOIN smart_folder_scope s
                    ON i.owner_id=s.user_id AND i.source_uid=s.source_uid
                    WHERE s.user_id=? AND s.folder_uid=? AND s.left_seq IS NULL
                      AND i.ingestion_outcome='ingested' AND i.uid IN ({marks})""",  # nosec B608
                (self.owner, str(request.folder_uid), *map(str, request.entry_uids)),
            ).rows
            if not retained:
                _insert(self.execute, self.owner, fresh, exhausted=True)
                return self.get(fresh.scan_uid)
            # Exceptions can change without a rule or scope change. Reclassify
            # this batch, but never attach a grant absent from the original.
            semantic = (
                any(not r["resolved"] for r in retained)
                and get_folder(self.db, request.folder_uid, connection=self.conn).needs_vectors
            )
            fresh = fresh.model_copy(
                update={"entry_uids": tuple(UUID(r["uid"]) for r in retained), "semantic": semantic}
            )
        return self.save(fresh)

    def collect(self, limit: int) -> None:
        """Coalesce arrivals into bounded targeted scans under the publication lock.

        A replacement rebuild catches up *all* inputs before activation. Never let
        a targeted job switch a cancelled or incomplete replacement into view.
        """
        from ...api.v1.schemas.smart_folders import ScanRequest

        dirty = self.execute(
            """SELECT entry_uid FROM smart_folder_dirty WHERE user_id=? ORDER BY entry_uid LIMIT ?""",
            (self.owner, limit),
        ).rows
        corrections = self.execute(
            """SELECT folder_uid,entry_uid FROM smart_folder_rechecks
               WHERE user_id=? ORDER BY folder_uid,entry_uid LIMIT ?""",
            (self.owner, limit),
        ).rows
        if not dirty and not corrections:
            return
        rows = self.execute(
            """WITH arrivals AS (SELECT user_id,entry_uid FROM smart_folder_dirty WHERE user_id=?
                                 ORDER BY entry_uid LIMIT ?),
               corrections AS (SELECT user_id,folder_uid,entry_uid FROM smart_folder_rechecks WHERE user_id=?
                               ORDER BY folder_uid,entry_uid LIMIT ?),
               dirty AS (SELECT user_id,NULL AS folder_uid,entry_uid FROM arrivals UNION ALL SELECT * FROM corrections)
               SELECT DISTINCT f.uid,f.active_revision,f.scope_version,d.entry_uid,
                    EXISTS (SELECT 1 FROM smart_folder_exceptions x WHERE x.user_id=f.user_id AND x.folder_uid=f.uid
                            AND x.kind IS NOT NULL AND x.target_uid IN (i.uid,i.source_uid)) AS resolved
               FROM dirty d
               JOIN scraped_items i ON i.user_id=d.user_id AND i.uid=d.entry_uid
               JOIN smart_folder_scope s ON s.user_id=i.user_id AND s.source_uid=i.source_uid AND s.left_seq IS NULL
               JOIN smart_folders f ON s.user_id=f.user_id AND s.folder_uid=f.uid
               JOIN smart_folder_revisions r ON r.user_id=f.user_id AND r.folder_uid=f.uid AND r.revision=f.revision
               WHERE r.rule_revision=f.active_revision AND f.processing_paused=0
                 AND (d.folder_uid IS NULL OR d.folder_uid=f.uid)""",
            (self.owner, limit, self.owner, limit),
        ).rows
        groups: dict[tuple[str, int, int, bool], list[UUID]] = {}
        for row in rows:
            key = row["uid"], row["active_revision"], row["scope_version"], bool(row["resolved"])
            groups.setdefault(key, []).append(UUID(row["entry_uid"]))
        for (uid, revision, scope, resolved), entries in groups.items():
            _insert(
                self.execute,
                self.owner,
                ScanRequest(
                    mode="incremental",
                    semantic=not resolved and get_folder(self.db, UUID(uid), connection=self.conn).needs_vectors,
                    grant_uid=None if resolved else GrantStore(self.db, self.conn).current(UUID(uid), revision),
                    folder_uid=uid,
                    revision=revision,
                    scope_version=scope,
                    entry_uids=tuple(entries),
                ),
            )
        if dirty:
            self.db.backend.execute_many(
                "DELETE FROM smart_folder_dirty WHERE user_id=? AND entry_uid=?",
                [(self.owner, row["entry_uid"]) for row in dirty],
                connection=self.conn,
            )
        if corrections:
            self.db.backend.execute_many(
                "DELETE FROM smart_folder_rechecks WHERE user_id=? AND folder_uid=? AND entry_uid=?",
                [(self.owner, row["folder_uid"], row["entry_uid"]) for row in corrections],
                connection=self.conn,
            )

    def dirty(self) -> bool:
        """Avoid taking a write lock for idle owners."""
        return bool(
            self.execute(
                """SELECT 1 FROM smart_folder_dirty WHERE user_id=?
               UNION ALL SELECT 1 FROM smart_folder_rechecks WHERE user_id=? LIMIT 1""",
                (self.owner, self.owner),
            ).scalar
        )

    def pending(self, limit: int) -> list[dict[str, Any]]:
        """Find dispatches missing their acknowledgement, oldest first."""
        return self.execute(
            """SELECT * FROM smart_folder_operations WHERE user_id=? AND state='dispatching'
               ORDER BY created_at,scan_uid LIMIT ?""",
            (self.owner, limit),
        ).rows

    def get(self, uid: UUID) -> dict[str, Any]:
        """Fetch the private operation by owner and request ID only."""
        row = self.execute(
            "SELECT * FROM smart_folder_operations WHERE user_id=? AND scan_uid=?", (self.owner, str(uid))
        ).first
        if not row:
            raise KeyError("operation_not_found")
        return row

    def latest(self, folder_uid: UUID) -> dict[str, Any] | None:
        """Find the latest membership operation, excluding temporary previews."""
        return self.execute(
            """SELECT * FROM smart_folder_operations WHERE user_id=? AND folder_uid=?
               AND mode IN ('rebuild','incremental') ORDER BY created_at DESC,scan_uid DESC LIMIT 1""",
            (self.owner, str(folder_uid)),
        ).first

    def dispatched(self, uid: UUID, job_uid: str) -> None:
        """Close the outbox only if no faster worker or cancellation already did."""
        self.execute(
            """UPDATE smart_folder_operations SET job_uid=?, state='queued',updated_at=?
               WHERE user_id=? AND scan_uid=? AND state='dispatching'""",
            (job_uid, _now(), self.owner, str(uid)),
        )

    def claim(self, uid: UUID, job_uid: str, lease: str) -> int:
        """Advance the generation on a new Jobs lease. A duplicate handler cannot reuse a lease."""
        generation = self.execute(
            """UPDATE smart_folder_operations SET job_uid=?,lease_id=?,generation=generation+1,updated_at=?,
               state='running',reason_code=NULL WHERE user_id=? AND scan_uid=?
               AND (job_uid IS NULL OR job_uid=?) AND (lease_id IS NULL OR lease_id<>?)
               AND state IN ('dispatching','queued','running','retrying') RETURNING generation""",
            (job_uid, lease, _now(), self.owner, str(uid), job_uid, lease),
        ).scalar
        if not generation:
            raise FolderConflict("folder_claim_lost")
        return int(generation)

    def checkpoint(self, page: ScanPage | WorkerProgress, generation: int) -> None:
        """Store the cursor with the staged rows or publication, never ahead of them."""
        state = {"published": "completed", "pending": "failed"}.get(page.state, "running")
        if page.state == "ready" and self.get(page.scan_uid)["mode"] in {"preview", "sample"}:
            state = "completed"
        changed = self.execute(
            """UPDATE smart_folder_operations SET cursor=?,processed=?,total=?,updated_at=?,state=?,reason_code=?
               WHERE user_id=? AND scan_uid=? AND generation=? AND state='running'""",
            (
                page.next_cursor,
                page.processed,
                page.total,
                _now(),
                state,
                page.reason_code,
                self.owner,
                str(page.scan_uid),
                generation,
            ),
        )
        if not changed.rowcount:
            raise FolderConflict("folder_claim_lost")
        if state in {"completed", "failed"}:
            GrantStore(self.db, self.conn).end_preview(page.scan_uid)

    def stop(self, uid: UUID, state: str, reason: str, generation: int) -> None:
        """Only the current attempt may leave a failure or cancellation receipt."""
        self.execute(
            """UPDATE smart_folder_operations SET state=?,reason_code=?,updated_at=?
               WHERE user_id=? AND scan_uid=? AND generation=? AND state NOT IN ('completed','cancelled')""",
            (state, reason, _now(), self.owner, str(uid), generation),
        )
        if self.get(uid)["state"] in {"cancelled", "failed"}:
            GrantStore(self.db, self.conn).end_preview(uid)

    def open_scans(self, uid: UUID) -> list[UUID]:
        """List outstanding jobs for a deletion without expanding article text."""
        return [
            UUID(row["scan_uid"])
            for row in self.execute(
                """SELECT scan_uid FROM smart_folder_operations WHERE user_id=? AND folder_uid=?
               AND state NOT IN ('completed','cancelled','failed')""",
                (self.owner, str(uid)),
            ).rows
        ]
