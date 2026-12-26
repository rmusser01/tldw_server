"""Owner-scoped import leases and receipts for durable Radar selections."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

from .research_radar import RadarCatalog, evidence_id

HANDOFF_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS radar_imports (
        owner_id TEXT NOT NULL, work_id TEXT NOT NULL, media_id BIGINT, lease TEXT, expires_at TEXT,
        PRIMARY KEY(owner_id,work_id))""",
    """CREATE TABLE IF NOT EXISTS radar_attachments (
        owner_id TEXT NOT NULL, match_id TEXT NOT NULL, observation_id TEXT NOT NULL,
        workspace_id TEXT NOT NULL, media_id BIGINT NOT NULL, source_id TEXT NOT NULL,
        PRIMARY KEY(owner_id,match_id,observation_id,workspace_id))""",
)


@dataclass(frozen=True)
class Claim:
    """A work lease with an exact, authorized observation and optional prior Media hint."""

    match_id: str
    observation_id: str
    work_id: str
    lease: str
    record: dict[str, Any]
    media_id: int | None


class HandoffStore(RadarCatalog):
    """Keep leases short-lived and never hold a database transaction over a download."""

    def observation(
        self, match_id: str, observation_id: str, *, conn: Any = None, require_identity: bool = False
    ) -> dict[str, Any]:
        """Read retained evidence, requiring a registered work identity for external use."""
        row = self._sql(
            conn,
            """SELECT o.work_id,o.evidence_json,o.discovered_at,
                      EXISTS (SELECT 1 FROM radar_aliases a
                              WHERE a.owner_id=m.owner_id AND a.work_id=m.work_id) AS has_identity
               FROM radar_members m
               JOIN radar_links l ON m.owner_id=l.owner_id AND m.id=l.match_id
               JOIN radar_observations o ON o.owner_id=m.owner_id AND o.id=l.observation_id AND o.work_id=m.work_id
               JOIN watchlists w ON w.user_id=m.owner_id AND w.id=m.watchlist_id AND w.deleted_at IS NULL
               WHERE m.owner_id=? AND m.id=? AND o.id=? LIMIT 1""",
            match_id,
            observation_id,
        ).first
        if not row:
            raise KeyError("evidence_unavailable")
        if require_identity and not row["has_identity"]:
            raise KeyError("ambiguous_work")
        record = json.loads(row["evidence_json"])
        if evidence_id(row["work_id"], record) != observation_id:
            raise KeyError("evidence_unavailable")
        return {
            "work_id": row["work_id"],
            "id": observation_id,
            "discovered_at": row["discovered_at"],
            "record": record,
        }

    def claim(self, selection: dict[str, str], at: datetime, *, batch_lease: str | None = None) -> Claim | None:
        """Share a work lease only across selections from the same server-side batch."""
        with self._write() as conn:
            evidence = self.observation(**selection, conn=conn, require_identity=True)
            work_id = evidence["work_id"]
            prior = self._sql(
                conn, "SELECT media_id,expires_at,lease FROM radar_imports WHERE owner_id=? AND work_id=?", work_id
            ).first
            lease = batch_lease or uuid4().hex
            if (
                prior
                and prior["lease"] != lease
                and prior["expires_at"]
                and datetime.fromisoformat(prior["expires_at"]) > at
            ):
                return None
            self._sql(
                conn,
                """INSERT INTO radar_imports(owner_id,work_id,lease,expires_at) VALUES (?,?,?,?)
                ON CONFLICT(owner_id,work_id) DO UPDATE SET lease=excluded.lease,expires_at=excluded.expires_at""",
                work_id,
                lease,
                (at + timedelta(minutes=30)).isoformat(),
            )
            return Claim(
                **selection,
                work_id=work_id,
                lease=lease,
                record=evidence["record"],
                media_id=prior["media_id"] if prior else None,
            )

    def _validate(self, conn: Any, claim: Claim) -> Any:
        """Fence stale writers after takeover, purge or removal of the selected membership."""
        self.observation(claim.match_id, claim.observation_id, conn=conn, require_identity=True)
        receipt = self._sql(
            conn,
            "SELECT media_id,expires_at FROM radar_imports WHERE owner_id=? AND work_id=? AND lease=?",
            claim.work_id,
            claim.lease,
        ).first
        if not receipt or datetime.fromisoformat(receipt["expires_at"]) <= datetime.now(timezone.utc):
            raise KeyError("lease_lost")
        return receipt["media_id"]

    def check_claim(self, claim: Claim) -> None:
        """Recheck a pending lease and exact evidence immediately before an external effect."""
        with self._write() as conn:
            self._validate(conn, claim)

    def save_media(self, claim: Claim, media_id: int) -> None:
        """Record Media before attempting the independent Workspace transaction."""
        with self._write() as conn:
            self._validate(conn, claim)
            self.db.backend.execute(
                "UPDATE radar_imports SET media_id=? WHERE owner_id=? AND work_id=? AND lease=?",
                (media_id, self.owner, claim.work_id, claim.lease),
                connection=conn,
            )

    def save_attachment(self, claim: Claim, workspace_id: str, media_id: int, source_id: str) -> None:
        """Remember provenance without treating a receipt as continuing authorization."""
        with self._write() as conn:
            if self._validate(conn, claim) != media_id:
                raise KeyError("media_changed")
            self._sql(
                conn,
                """INSERT INTO radar_attachments VALUES (?,?,?,?,?,?)
                ON CONFLICT(owner_id,match_id,observation_id,workspace_id)
                DO UPDATE SET media_id=excluded.media_id,source_id=excluded.source_id""",
                claim.match_id,
                claim.observation_id,
                workspace_id,
                media_id,
                source_id,
            )

    def release(self, claim: Claim) -> None:
        """Release only the caller's lease, preserving any completed Media import."""
        with self._write() as conn:
            self._sql(
                conn,
                "UPDATE radar_imports SET lease=NULL,expires_at=NULL WHERE owner_id=? AND work_id=? AND lease=?",
                claim.work_id,
                claim.lease,
            )
