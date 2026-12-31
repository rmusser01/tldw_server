"""Owner-locked Smart Folder permissions and versioned article references."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from ...api.v1.schemas.smart_folders import FolderDraft, FolderProvider, Grant, GrantRequest
from .backends.base import BackendType, DatabaseBackend
from .smart_folders import CandidateChanged, FolderConflict, _selectors, get_folder, resolve_scope
from .watchlist_reader_schema import _begin_upgrade, next_reader_sequence

if TYPE_CHECKING:
    from ...api.v1.schemas.smart_folders import Folder, ScanRequest
    from .Watchlists_DB import WatchlistsDatabase

PREVIEW_TTL = timedelta(minutes=15)


def install_grants(backend: DatabaseBackend, conn: Any) -> None:
    """Migrate without granting permission to any earlier operation."""
    if _begin_upgrade(backend, conn, "folder_outbound") is not None:
        backend.execute(
            """CREATE TABLE smart_folder_outbound (
            user_id TEXT PRIMARY KEY, token TEXT NOT NULL, expires BIGINT NOT NULL)""",
            connection=conn,
        )
    version = _begin_upgrade(backend, conn, "smart_folder_grants", target=2)
    if version is None:
        return
    execute = partial(backend.execute, connection=conn)
    if version == 1:
        execute("ALTER TABLE smart_folder_grants ADD COLUMN preview_sources TEXT")
        return
    execute("""CREATE TABLE smart_folder_grants (
        user_id TEXT NOT NULL, uid TEXT NOT NULL, folder_uid TEXT, purpose TEXT NOT NULL,
        approval TEXT NOT NULL, preview_sources TEXT, disclosure TEXT NOT NULL, issued_seq BIGINT NOT NULL,
        scope_version BIGINT, revision BIGINT, sample_uid TEXT, preview_uid TEXT, expires_at TEXT,
        generation BIGINT NOT NULL DEFAULT 1, revoked INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY(user_id,uid),
        FOREIGN KEY(user_id,folder_uid) REFERENCES smart_folders(user_id,uid) ON DELETE CASCADE)""")
    execute("""CREATE UNIQUE INDEX idx_folder_permission ON smart_folder_grants(user_id,folder_uid,revision)
               WHERE revoked=0 AND revision IS NOT NULL AND purpose='ongoing'""")
    execute("CREATE INDEX idx_folder_preview_permission ON smart_folder_grants(user_id,preview_uid)")


class GrantStore:
    """Use the same owner transaction as save, dispatch and terminal receipts."""

    def __init__(self, db: WatchlistsDatabase, conn: Any) -> None:
        self.db = db
        self.owner = db.user_id
        self.conn = conn
        self.execute = partial(db.backend.execute, connection=conn)

    def reserve_transport(self, token: UUID) -> bool:
        """Reserve the only remote request independently of any worker or permission lease."""
        # Use the database clock across processes. The slot outlives the
        # hard HTTP deadline, including if the Jobs lease expires during I/O.
        query = """INSERT INTO smart_folder_outbound(user_id,token,expires)
                 VALUES(?,?,CAST(strftime('%s','now') AS BIGINT)+60)
                 ON CONFLICT(user_id) DO UPDATE SET token=excluded.token,expires=excluded.expires
                 WHERE smart_folder_outbound.expires<=excluded.expires-60 RETURNING token"""
        if self.db.backend.backend_type == BackendType.POSTGRESQL:
            query = query.replace("strftime('%s','now')", "EXTRACT(EPOCH FROM clock_timestamp())")
        reserved = self.execute(query, (self.owner, str(token))).scalar
        return isinstance(reserved, str) and reserved == str(token)

    def owns_transport(self, token: UUID, deadline: int) -> bool:
        """A delayed sender must still own the slot for the entire possible HTTP request."""
        query = """SELECT 1 FROM smart_folder_outbound
                 WHERE user_id=? AND token=? AND expires>CAST(strftime('%s','now') AS BIGINT)+?"""
        if self.db.backend.backend_type == BackendType.POSTGRESQL:
            query = query.replace("strftime('%s','now')", "EXTRACT(EPOCH FROM clock_timestamp())")
        return bool(self.execute(query, (self.owner, str(token), deadline)).scalar)

    def release_transport(self, token: UUID) -> None:
        """A late completion may only free its own request slot."""
        self.execute("DELETE FROM smart_folder_outbound WHERE user_id=? AND token=?", (self.owner, str(token)))

    def issue(self, request: GrantRequest, provider: FolderProvider) -> Grant:
        """Reserve a single-use draft. Bind to a preview or an effective revision later."""
        draft = request.draft
        seq = next_reader_sequence(self.db, self.conn)
        folder = get_folder(self.db, draft.uid, connection=self.conn) if draft.uid else None
        if folder and folder.revision != request.expected_revision:
            raise FolderConflict("folder_revision_conflict")
        selected = resolve_scope(self.db, draft.scope, connection=self.conn, require_owned=True)
        expiry = datetime.now(timezone.utc) + PREVIEW_TTL
        self.execute(
            "DELETE FROM smart_folder_grants WHERE user_id=? AND expires_at<=?",
            (self.owner, datetime.now(timezone.utc).isoformat()),
        )
        uid = uuid4()
        grant = Grant(
            uid=uid,
            purpose=request.purpose,
            provider=provider,
            folder_uid=draft.uid,
            fields=request.fields,
            allow_future=request.allow_future,
            expires_at=expiry,
        )
        self.execute(
            """INSERT INTO smart_folder_grants(user_id,uid,folder_uid,purpose,approval,disclosure,issued_seq,
               scope_version,expires_at,preview_sources) VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (
                self.owner,
                str(uid),
                str(draft.uid) if draft.uid else None,
                request.purpose,
                request.model_dump_json(),
                grant.model_dump_json(),
                seq,
                folder.scope_version if folder else None,
                expiry.isoformat(),
                json.dumps(sorted(map(str, selected))) if request.purpose == "preview" else None,
            ),
        )
        return grant

    def read(self, uid: UUID) -> tuple[dict[str, Any], GrantRequest, FolderProvider]:
        """Reject another owner's reference, expired drafts and all revoked generations."""
        row = self.execute("SELECT * FROM smart_folder_grants WHERE user_id=? AND uid=?", (self.owner, str(uid))).first
        if not row:
            raise KeyError("folder_grant_not_found")
        if row["revoked"] or (
            row["expires_at"] and datetime.fromisoformat(row["expires_at"]) <= datetime.now(timezone.utc)
        ):
            raise FolderConflict("folder_permission_required")
        approval = GrantRequest.model_validate_json(row["approval"])
        # Include grants issued before invalidation began revoking in place.
        targets = [uid for _, uid in _selectors(approval.draft.scope) if uid]
        for start in range(0, len(targets), 400):
            batch = targets[start : start + 400]
            marks = ",".join("?" for _ in batch)
            if self.execute(
                f"""SELECT 1 FROM reader_invalidations WHERE user_id=? AND invalidated_seq>=?
                    AND target_uid IN ({marks}) LIMIT 1""",  # nosec B608
                (self.owner, row["issued_seq"], *batch),
            ).scalar:
                raise FolderConflict("folder_permission_required")
        if approval.purpose == "preview":
            current = resolve_scope(self.db, approval.draft.scope, connection=self.conn, require_owned=True)
            if not row["preview_sources"] or sorted(map(str, current)) != json.loads(row["preview_sources"]):
                raise FolderConflict("stale_draft_scope")
        return (
            row,
            approval,
            Grant.model_validate_json(row["disclosure"]).provider,
        )

    def revoke_selector(self, target: str) -> None:
        """Retire bound and pending direct approvals, leaving dynamic membership intact."""
        rows = self.execute(
            """SELECT uid,approval FROM smart_folder_grants WHERE user_id=? AND revoked=0 AND approval LIKE ?""",
            (self.owner, f"%{target}%"),
        ).rows
        for row in rows:
            approval = GrantRequest.model_validate_json(row["approval"])
            if any(uid == target for _, uid in _selectors(approval.draft.scope)):
                self.revoke(UUID(row["uid"]))

    def revoke(self, uid: UUID) -> None:
        """Invalidate prior attempts without deleting any reader result."""
        result = self.execute(
            """UPDATE smart_folder_grants SET revoked=1,generation=generation+1
               WHERE user_id=? AND uid=?""",
            (self.owner, str(uid)),
        )
        if not result.rowcount:
            raise KeyError("folder_grant_not_found")

    def current(self, uid: UUID, revision: int) -> UUID | None:
        """Keep even a revoked provider pinned. Revocation cannot select a fallback."""
        value = self.execute(
            """SELECT uid FROM smart_folder_grants WHERE user_id=? AND folder_uid=? AND revision=?
               AND purpose='ongoing' ORDER BY revoked,issued_seq DESC LIMIT 1""",
            (self.owner, str(uid), revision),
        ).scalar
        return UUID(value) if value else None

    def same_scoring(self, prior: Folder, uid: UUID) -> bool:
        """A declared model or field change must not file yesterday's misses.

        Only grant disclosures are comparable here. A provider replacing weights
        behind an unchanged model alias does not expose a new revision.
        """
        previous = self.execute(
            """SELECT disclosure FROM smart_folder_grants WHERE user_id=? AND folder_uid=? AND revision=?
               AND purpose='ongoing' AND revoked=0""",
            (self.owner, str(prior.uid), prior.rule_revision),
        ).scalar
        if not previous:
            return False
        old: Grant = Grant.model_validate_json(previous)
        _, new, provider = self.read(uid)
        return old.provider == provider and old.fields == new.fields

    def bind(self, uid: UUID, draft: FolderDraft, folder: Folder, prior: Folder | None) -> None:
        """Pair a pending grant with exactly one save, never a replacement or another folder."""
        row, grant, _ = self.read(uid)
        if (
            grant.purpose != "ongoing"
            or row["revision"] is not None
            or grant.draft != draft
            or grant.expected_revision != (prior.revision if prior else None)
            or row["scope_version"] != (prior.scope_version if prior else None)
        ):
            raise FolderConflict("folder_permission_required")
        self.execute(
            """UPDATE smart_folder_grants SET revoked=1,generation=generation+1
               WHERE user_id=? AND folder_uid=? AND purpose='ongoing' AND revision IS NOT NULL AND revoked=0""",
            (self.owner, str(folder.uid)),
        )
        disclosure = Grant.model_validate_json(row["disclosure"]).model_copy(
            update={"folder_uid": folder.uid, "expires_at": None}
        )
        self.execute(
            """UPDATE smart_folder_grants SET folder_uid=?,revision=?,scope_version=?,expires_at=NULL,disclosure=?
               WHERE user_id=? AND uid=?""",
            (
                str(folder.uid),
                folder.rule_revision,
                folder.scope_version,
                disclosure.model_dump_json(),
                self.owner,
                str(uid),
            ),
        )

    def reserve(self, request: ScanRequest, full: ScanRequest | None = None) -> None:
        """Allow one immediate sample and its optional single full scan, or one saved preview."""
        if request.grant_uid is None:
            raise FolderConflict("folder_permission_required")
        row, grant, _ = self.read(request.grant_uid)
        uid = request.draft.uid if request.draft else request.folder_uid
        folder = get_folder(self.db, uid, connection=self.conn) if uid else None
        draft = request.draft
        if draft is None:
            if folder is None:
                raise FolderConflict("folder_permission_required")
            draft = FolderDraft.model_validate(folder.model_dump(include=set(FolderDraft.model_fields)))
        if (
            grant.purpose != "preview"
            or row["sample_uid"]
            or row["preview_uid"]
            or grant.draft != draft
            or grant.expected_revision != (folder.revision if folder else None)
            or row["scope_version"] != (folder.scope_version if folder else None)
        ):
            raise FolderConflict("folder_permission_required")
        sample = request if request.mode == "sample" else None
        preview = full if sample else request
        self.execute(
            """UPDATE smart_folder_grants SET sample_uid=?,preview_uid=? WHERE user_id=? AND uid=?""",
            (
                str(sample.scan_uid) if sample else None,
                str(preview.scan_uid) if preview else None,
                self.owner,
                str(request.grant_uid),
            ),
        )

    def end_preview(self, scan_uid: UUID) -> None:
        """Close a preview when cancelled, failed, or completed in the current transaction."""
        self.execute(
            """UPDATE smart_folder_grants SET revoked=1,generation=generation+1
               WHERE user_id=? AND preview_uid=? AND revoked=0""",
            (self.owner, str(scan_uid)),
        )

    def end_sample(self, uid: UUID, *, cancel: bool) -> None:
        """An immediate sample cannot run again while a separate full preview is pending."""
        self.execute(
            """UPDATE smart_folder_grants SET sample_uid=NULL,
               revoked=CASE WHEN preview_uid IS NULL OR ?=1 THEN 1 ELSE revoked END
               WHERE user_id=? AND uid=? AND purpose='preview'""",
            (int(cancel), self.owner, str(uid)),
        )

    def entries(
        self, ids: tuple[UUID, ...], folder_uid: UUID | None, *, text: bool = False
    ) -> dict[UUID, dict[str, Any]]:
        """Read retention and versions before resolving article content from original rows."""
        from .Watchlists_DB import _READER_ELIGIBLE

        if not ids:
            return {}
        marks = ",".join("?" for _ in ids)
        fields = (
            "si.title,si.summary,si.content"
            if text
            else (
                "si.source_uid,si.arrival_seq,s.period,si.created_at,COALESCE(i.content_version,0) AS content_version"
            )
        )
        folder = str(folder_uid) if folder_uid else None
        rows = self.execute(
            f"""SELECT si.uid,{fields},
                COALESCE((SELECT MAX(x.changed_seq) FROM smart_folder_exceptions x
                   WHERE x.user_id=si.owner_id AND x.folder_uid=? AND x.target_uid IN (si.uid,si.source_uid)),0)
                   AS exception_seq
                FROM reader_items si LEFT JOIN smart_folder_inputs i
                ON i.user_id=si.owner_id AND i.entry_uid=si.uid
                LEFT JOIN smart_folder_scope s ON s.user_id=si.owner_id AND s.source_uid=si.source_uid
                AND s.folder_uid=? AND s.left_seq IS NULL
                WHERE si.owner_id=? AND si.uid IN ({marks}) AND {_READER_ELIGIBLE}
                AND si.arrival_seq IS NOT NULL AND NOT EXISTS (
                    SELECT 1 FROM smart_folder_exceptions x WHERE x.user_id=si.owner_id AND x.folder_uid=?
                    AND x.target_uid IN (si.uid,si.source_uid) AND x.kind IS NOT NULL)""",  # nosec B608
            (folder, folder, self.owner, *map(str, ids), folder),
        ).rows
        if len(rows) != len(ids):
            raise CandidateChanged("stale_embedding_inputs")
        return {UUID(r["uid"]): r for r in rows}
