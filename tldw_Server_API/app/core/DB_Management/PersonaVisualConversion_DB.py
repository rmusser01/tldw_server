"""Owner-bound staging and publication receipts for Persona video conversion."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

PERSONA_VIDEO_SOURCE_TTL_SECONDS = 86_400
PERSONA_VIDEO_CONVERSION_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS persona_visual_conversion_sources (
       id TEXT PRIMARY KEY,
       user_id TEXT NOT NULL,
       persona_id TEXT NOT NULL REFERENCES persona_profiles(id) ON DELETE CASCADE,
       checksum TEXT NOT NULL CHECK (length(checksum) = 64),
       byte_size BIGINT NOT NULL CHECK (byte_size > 0 AND byte_size <= 104857600),
       kind TEXT NOT NULL CHECK (kind IN ('video', 'dsh_pet')),
       created_at TEXT NOT NULL,
       expires_at TEXT NOT NULL,
       retained_at TEXT,
       consumed_at TEXT,
       authority_uuid TEXT,
       publication_generation BIGINT NOT NULL DEFAULT 0
    )""",
    """CREATE INDEX IF NOT EXISTS idx_persona_video_source_owner_expiry
       ON persona_visual_conversion_sources (user_id, persona_id, expires_at)""",
    """CREATE TABLE IF NOT EXISTS persona_visual_conversion_publications (
       source_id TEXT NOT NULL REFERENCES persona_visual_conversion_sources(id) ON DELETE CASCADE,
       user_id TEXT NOT NULL,
       persona_id TEXT NOT NULL,
       intent TEXT NOT NULL CHECK (length(intent) = 64),
       authority_uuid TEXT NOT NULL,
       result_json TEXT NOT NULL,
       PRIMARY KEY (source_id, intent)
    )""",
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


class PersonaVideoStore:
    """Store only owner media facts and atomic output receipts in ChaCha."""

    def __init__(self, db: CharactersRAGDB) -> None:
        self.db = db

    def _execute(self, conn: Any, query: str, values: tuple) -> Any:
        statement, args = self.db._prepare_backend_statement(query, values)
        return conn.execute(statement, args)

    def register_source(
        self,
        *,
        source_id: str,
        persona_id: str,
        user_id: str,
        checksum: str,
        byte_size: int,
        kind: str,
    ) -> dict[str, Any]:
        """Insert only if the owner still owns an active target profile."""
        now = _now()
        with self.db.transaction() as conn:
            row = self._execute(
                conn,
                """INSERT INTO persona_visual_conversion_sources
                   (id, user_id, persona_id, checksum, byte_size, kind, created_at, expires_at)
                   SELECT ?, user_id, id, ?, ?, ?, ?, ? FROM persona_profiles
                   WHERE id = ? AND user_id = ? AND deleted = ? RETURNING *""",
                (
                    source_id,
                    checksum,
                    byte_size,
                    kind,
                    now.isoformat(),
                    (now + timedelta(seconds=PERSONA_VIDEO_SOURCE_TTL_SECONDS)).isoformat(),
                    persona_id,
                    user_id,
                    False if self.db.backend_type == BackendType.POSTGRESQL else 0,
                ),
            ).fetchone()
            if row is None:
                raise ValueError("conversion_persona_not_found")
            return dict(row)

    def get_source(
        self,
        source_id: str,
        *,
        persona_id: str,
        user_id: str,
        include_inactive: bool = False,
    ) -> dict[str, Any] | None:
        """Read a single owner-scoped source and enforce its use window."""
        with self.db.transaction() as conn:
            row = self._execute(
                conn,
                """SELECT * FROM persona_visual_conversion_sources
                   WHERE id = ? AND persona_id = ? AND user_id = ?""",
                (source_id, persona_id, user_id),
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        if not include_inactive and (
            result["consumed_at"] is not None
            or (result["retained_at"] is None and result["expires_at"] <= _now().isoformat())
        ):
            return None
        return result

    def consume_source(self, source: dict[str, Any], *, expired_only: bool) -> bool:
        """Fence source reuse before removing its staging directory."""
        now = _now().isoformat()
        with self.db.transaction() as conn:
            row = self._execute(
                conn,
                """UPDATE persona_visual_conversion_sources
                   SET consumed_at = COALESCE(consumed_at, ?)
                   WHERE id = ? AND persona_id = ? AND user_id = ?
                   AND retained_at IS NULL AND (? = 0 OR expires_at <= ? OR consumed_at IS NOT NULL)
                   RETURNING id""",
                (now, source["id"], source["persona_id"], source["user_id"], int(expired_only), now),
            ).fetchone()
            return row is not None

    def publish_once(
        self,
        *,
        source: dict[str, Any],
        intent: str,
        authority_uuid: str,
        generation: int,
        retain_source: bool,
        publish: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        """Bind the pack and output receipt to one domain transaction and generation."""
        identity = (source["id"], source["persona_id"], source["user_id"])
        now = _now().isoformat()
        with self.db.transaction() as conn:
            # Lock the source row first in both databases. Replays after source
            # consumption can still read an already committed receipt.
            locked = self._execute(
                conn,
                """UPDATE persona_visual_conversion_sources SET id = id
                   WHERE id = ? AND persona_id = ? AND user_id = ?
                   RETURNING consumed_at, retained_at, expires_at, authority_uuid, publication_generation""",
                identity,
            ).fetchone()
            if locked is None:
                raise ValueError("conversion_source_not_found")
            row = dict(locked)
            if row["authority_uuid"] not in (None, authority_uuid):
                raise ValueError("conversion_publication_authority_changed")
            receipt = self._execute(
                conn,
                """SELECT result_json FROM persona_visual_conversion_publications
                   WHERE source_id = ? AND persona_id = ? AND user_id = ? AND intent = ?""",
                (*identity, intent),
            ).fetchone()
            if receipt is not None:
                result: dict[str, Any] = json.loads(receipt["result_json"])
                return result
            if generation <= row["publication_generation"]:
                raise ValueError("stale_conversion_publication")
            if row["consumed_at"] is not None or (row["retained_at"] is None and row["expires_at"] <= now):
                raise ValueError("conversion_source_expired")
            result = publish()
            self._execute(
                conn,
                """INSERT INTO persona_visual_conversion_publications
                   (source_id, persona_id, user_id, intent, authority_uuid, result_json)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (*identity, intent, authority_uuid, json.dumps(result)),
            )
            self._execute(
                conn,
                """UPDATE persona_visual_conversion_sources
                   SET authority_uuid = ?, publication_generation = ?, retained_at = COALESCE(retained_at, ?)
                   WHERE id = ? AND persona_id = ? AND user_id = ?""",
                (authority_uuid, generation, now if retain_source else None, *identity),
            )
            return result

    def get_publication(
        self,
        *,
        source: dict[str, Any],
        intent: str,
        authority_uuid: str,
    ) -> dict[str, Any] | None:
        """Fetch a committed output before resuming work that may have cleaned staging."""
        with self.db.transaction() as conn:
            row = self._execute(
                conn,
                """SELECT result_json FROM persona_visual_conversion_publications
                   WHERE source_id = ? AND persona_id = ? AND user_id = ? AND intent = ? AND authority_uuid = ?""",
                (source["id"], source["persona_id"], source["user_id"], intent, authority_uuid),
            ).fetchone()
        return json.loads(row["result_json"]) if row is not None else None
