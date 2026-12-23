"""Durable owner-scoped intent for async Files creation, Jobs admission and publication."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable
from uuid import uuid4

from tldw_Server_API.app.core.DB_Management.backends.pg_rls_policies import COLLECTIONS_LEDGER_OWNER
from tldw_Server_API.app.core.exceptions import FileArtifactsError

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase


FILE_EXPORT_HANDOFF_SCHEMA = """
CREATE TABLE IF NOT EXISTS file_export_handoffs (
    generation TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    request_key TEXT NOT NULL,
    request_digest TEXT NOT NULL,
    file_id BIGINT UNIQUE REFERENCES file_artifacts(id) ON DELETE SET NULL,
    settings_json TEXT NOT NULL,
    published BOOLEAN NOT NULL DEFAULT FALSE,
    retired BOOLEAN NOT NULL DEFAULT FALSE,
    UNIQUE(user_id, request_key)
);
CREATE INDEX IF NOT EXISTS idx_file_export_handoffs_unsettled
    ON file_export_handoffs(user_id, generation) WHERE published = FALSE AND retired = FALSE;
"""


# The migration role's additional policy is read-only. PostgreSQL restores this
# routine-local application name before returning to the caller.
FILE_EXPORT_DISCOVERY_PREDICATE = "current_setting('application_name'::text) = 'tldw_file_export_discovery'::text"
FILE_EXPORT_OWNER_QUERY = """SELECT DISTINCT h.user_id FROM public.file_export_handoffs h
    WHERE (NOT h.published AND NOT h.retired) OR (h.file_id IS NULL AND h.request_key = h.generation)"""
FILE_EXPORT_HANDOFF_PG_ACCESS = f"""
ALTER TABLE public.file_export_handoffs ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.file_export_handoffs FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS file_export_owner ON public.file_export_handoffs;
CREATE POLICY file_export_owner ON public.file_export_handoffs
    USING ({COLLECTIONS_LEDGER_OWNER}) WITH CHECK ({COLLECTIONS_LEDGER_OWNER});

CREATE OR REPLACE FUNCTION public.file_export_pending_owners()
    RETURNS SETOF text LANGUAGE sql STABLE SECURITY DEFINER
    SET search_path = pg_catalog, pg_temp SET application_name = 'tldw_file_export_discovery'
    AS $function${FILE_EXPORT_OWNER_QUERY}$function$;
ALTER FUNCTION public.file_export_pending_owners() OWNER TO CURRENT_USER;
REVOKE ALL ON FUNCTION public.file_export_pending_owners() FROM PUBLIC;
DROP POLICY IF EXISTS file_export_discovery ON public.file_export_handoffs;
CREATE POLICY file_export_discovery ON public.file_export_handoffs FOR SELECT TO CURRENT_USER
    USING ({FILE_EXPORT_DISCOVERY_PREDICATE});
"""


@dataclass(frozen=True)
class FileExportIntent:
    file_id: int
    generation: str
    settings: dict[str, Any]
    job_id: str | None
    published: bool


class FileExportHandoffs:
    """Keep an artifact and its immutable export request on the same Collections commit."""

    def __init__(self, db: CollectionsDatabase):
        self.db = db

    def reserve(
        self,
        artifact: dict[str, Any],
        *,
        request_key: str | None,
        request_digest: str,
        settings: dict[str, Any],
    ) -> FileExportIntent:
        db = self.db
        generation = str(uuid4())
        request_key = request_key or generation
        # First insert serializes concurrent callers, including a previously absent request key.
        with db.transaction() as conn:
            inserted = db.backend.execute(
                "INSERT INTO file_export_handoffs (generation, user_id, request_key, request_digest, settings_json) "
                "VALUES (?, ?, ?, ?, ?) ON CONFLICT (user_id, request_key) DO NOTHING",
                (generation, db.user_id, request_key, request_digest, json.dumps(settings)),
                connection=conn,
            )
            row = db.backend.execute(
                "SELECT generation, file_id, request_digest FROM file_export_handoffs WHERE user_id = ? AND request_key = ?",
                (db.user_id, request_key),
                connection=conn,
            ).first
            if row is None or row["request_digest"] != request_digest or (row["file_id"] is None and not inserted.rowcount):
                raise FileArtifactsError("export_request_conflict")
            file_id = row["file_id"]
            if file_id is None:
                file_id = db.create_file_artifact(
                    **artifact,
                    export_status="pending",
                    export_format=settings["format"],
                    connection=conn,
                ).id
                db.backend.execute(
                    "UPDATE file_export_handoffs SET file_id = ? WHERE generation = ?",
                    (file_id, row["generation"]),
                    connection=conn,
                )
            intent = self.get(file_id, connection=conn)
            if intent is None:
                raise FileArtifactsError("export_request_conflict")
            return intent

    def get(self, file_id: int, *, connection: Any = None) -> FileExportIntent | None:
        row = self.db.backend.execute(
            "SELECT i.file_id, i.generation, i.settings_json, i.published, f.export_job_id FROM file_export_handoffs i "
            "JOIN file_artifacts f ON f.id = i.file_id AND f.user_id = i.user_id "
            "WHERE i.user_id = ? AND i.file_id = ? AND f.deleted = FALSE",
            (self.db.user_id, file_id),
            connection=connection,
        ).first
        if row is None:
            return None
        return FileExportIntent(
            file_id=int(row["file_id"]),
            generation=row["generation"],
            settings=json.loads(row["settings_json"]),
            job_id=row["export_job_id"],
            published=bool(row["published"]),
        )

    def adopt_legacy(
        self, file_id: int, generation: str, job_id: str, settings: dict[str, Any]
    ) -> FileExportIntent | None:
        """Recover historical queued Jobs only if the live artifact names that exact numeric Job."""
        self.db.backend.execute(
            "INSERT INTO file_export_handoffs (generation, user_id, request_key, request_digest, file_id, settings_json) "
            "SELECT ?, user_id, ?, ?, id, ? FROM file_artifacts WHERE id = ? AND user_id = ? AND deleted = FALSE "
            "AND export_status = 'pending' AND export_job_id = ? ON CONFLICT DO NOTHING",
            (generation, generation, generation, json.dumps(settings), file_id, self.db.user_id, job_id),
        )
        return self.get(file_id)

    def attach_job(self, intent: FileExportIntent, job_id: str) -> None:
        """Only fill the numeric Jobs receipt, even when the worker already finished."""
        self.db.backend.execute(
            "UPDATE file_artifacts SET export_job_id = ? WHERE id = ? AND user_id = ? AND deleted = FALSE "
            "AND export_job_id IS NULL AND EXISTS (SELECT 1 FROM file_export_handoffs "
            "WHERE file_id = file_artifacts.id AND generation = ?)",
            (job_id, intent.file_id, self.db.user_id, intent.generation),
        )

    @staticmethod
    def pending_shared_owners(backend: Any) -> list[str]:
        """The worker grant exposes only pending owner IDs, including detached cleanup."""
        rows = backend.execute("SELECT user_id FROM public.file_export_pending_owners() AS user_id").rows
        return [row["user_id"] for row in rows]

    @staticmethod
    def sqlite_has_work(path: Path) -> bool:
        """Probe existing SQLite owners without running bootstrap on unrelated Media databases."""
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            if not conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'file_export_handoffs'"
            ).fetchone():
                return False
            return (
                conn.execute(
                    "SELECT 1 FROM file_export_handoffs WHERE (published = FALSE AND retired = FALSE) "
                    "OR (file_id IS NULL AND request_key = generation) LIMIT 1"
                ).fetchone()
                is not None
            )

    def authorize_registration(self, generation: str, structured_json: str | None = None) -> bool:
        """Check the domain while holding the quota lock and remember the winning image's provenance."""
        predicate = (
            "user_id = ? AND deleted = FALSE AND export_status = 'pending' "
            "AND EXISTS (SELECT 1 FROM file_export_handoffs i WHERE i.file_id = file_artifacts.id "
            "AND i.user_id = file_artifacts.user_id AND i.generation = ? AND i.published = FALSE AND i.retired = FALSE)"
        )
        params = (self.db.user_id, generation)
        if structured_json is None:
            return self.db.backend.execute("SELECT 1 FROM file_artifacts WHERE " + predicate, params).first is not None  # nosec B608 -- fixed predicate
        return (
            self.db.backend.execute(
                "UPDATE file_artifacts SET structured_json = ? WHERE " + predicate,  # nosec B608 -- fixed predicate
                (structured_json, *params),
            ).rowcount
            > 0
        )

    def abandoned(self, after: str = "", limit: int = 50) -> list[tuple[str, dict[str, Any]]]:
        """Select unpublished generations whose owning file was removed or whose Job ended."""
        rows = self.db.backend.execute(
            "SELECT i.generation, i.settings_json FROM file_export_handoffs i "
            "LEFT JOIN file_artifacts f ON f.id = i.file_id AND f.user_id = i.user_id "
            "WHERE i.user_id = ? AND i.generation > ? AND i.published = FALSE AND i.retired = FALSE "
            "AND (f.id IS NULL OR f.deleted = TRUE OR f.export_status <> 'pending') ORDER BY i.generation LIMIT ?",
            (self.db.user_id, after, limit),
        ).rows
        return [(row["generation"], json.loads(row["settings_json"])) for row in rows]

    def needs_retirement(self, generation: str) -> bool:
        return (
            self.db.backend.execute(
                "SELECT 1 FROM file_export_handoffs i LEFT JOIN file_artifacts f ON f.id = i.file_id AND f.user_id = i.user_id "
                "WHERE i.user_id = ? AND i.generation = ? AND i.published = FALSE AND i.retired = FALSE "
                "AND (f.id IS NULL OR f.deleted = TRUE OR f.export_status <> 'pending')",
                (self.db.user_id, generation),
            ).first
            is not None
        )

    def clean_unreferenced_download(self, generation: str, filename: str, remove: Callable[[], None]) -> None:
        """A replacement published under the same physical name keeps its download."""
        with self.db.transaction() as conn:
            self.db.backend.execute(
                "UPDATE file_artifacts SET export_status = export_status WHERE user_id = ? "
                "AND id = (SELECT file_id FROM file_export_handoffs WHERE generation = ? AND user_id = ?)",
                (self.db.user_id, generation, self.db.user_id),
                connection=conn,
            )
            used = self.db.backend.execute(
                "SELECT 1 FROM file_artifacts WHERE user_id = ? AND deleted = FALSE AND export_storage_path = ? LIMIT 1",
                (self.db.user_id, filename),
                connection=conn,
            ).first
            if used is None:
                remove()

    def mark_retired(self, generation: str) -> None:
        self.db.backend.execute(
            "UPDATE file_export_handoffs SET retired = TRUE WHERE generation = ? AND user_id = ? AND published = FALSE "
            "AND NOT EXISTS (SELECT 1 FROM file_artifacts f WHERE f.id = file_export_handoffs.file_id "
            "AND f.user_id = file_export_handoffs.user_id AND f.deleted = FALSE AND f.export_status = 'pending')",
            (generation, self.db.user_id),
        )

    def forget_detached(self) -> None:
        """Discard settled, removed artifacts without a caller-supplied replay key."""
        self.db.backend.execute(
            "DELETE FROM file_export_handoffs WHERE user_id = ? AND file_id IS NULL "
            "AND request_key = generation AND (published = TRUE OR retired = TRUE)",
            (self.db.user_id,),
        )

    def pending_dispatches(self, after_id: int = 0, limit: int = 50) -> list[int]:
        rows = self.db.backend.execute(
            "SELECT i.file_id FROM file_export_handoffs i JOIN file_artifacts f ON f.id = i.file_id "
            "WHERE i.user_id = ? AND i.file_id > ? AND f.user_id = i.user_id AND f.deleted = FALSE "
            "AND f.export_status = 'pending' ORDER BY i.file_id LIMIT ?",
            (self.db.user_id, after_id, limit),
        ).rows
        return [int(row["file_id"]) for row in rows]

    def publish(
        self,
        intent: FileExportIntent,
        *,
        install: Callable[[], None],
        storage_path: str,
        byte_count: int,
        content_type: str | None,
        expires_at: str,
        updated_at: str,
    ) -> bool:
        """Fence publication and its local file install against removal and prior completion."""
        db = self.db
        with db.transaction() as conn:
            # Lock the artifact first, in the same order as a concurrent row/cascade delete.
            claimed = db.backend.execute(
                "UPDATE file_artifacts SET export_status = 'ready', export_format = ?, export_storage_path = ?, "
                "export_bytes = ?, export_content_type = ?, export_expires_at = ?, export_consumed_at = NULL, "
                "export_generation = ?, updated_at = ? "
                "WHERE id = ? AND user_id = ? AND deleted = FALSE AND export_status = 'pending' "
                "AND EXISTS (SELECT 1 FROM file_export_handoffs WHERE file_id = file_artifacts.id "
                "AND generation = ? AND published = FALSE)",
                (
                    intent.settings["format"],
                    storage_path,
                    byte_count,
                    content_type,
                    expires_at,
                    uuid4().hex,
                    updated_at,
                    intent.file_id,
                    db.user_id,
                    intent.generation,
                ),
                connection=conn,
            )
            if not claimed.rowcount:
                return False
            marked = db.backend.execute(
                "UPDATE file_export_handoffs SET published = TRUE WHERE generation = ? AND published = FALSE",
                (intent.generation,),
                connection=conn,
            )
            if not marked.rowcount:
                raise FileArtifactsError("file_artifact_publication_pending")
            db.backend.execute(
                "DELETE FROM file_artifact_export_cleanup WHERE user_id = ? AND storage_path = ?",
                (db.user_id, storage_path),
                connection=conn,
            )
            install()
            return True

    def sync_job_state(
        self,
        intent: FileExportIntent,
        lookup: Callable[[], dict[str, Any] | None],
        *,
        lease_id: str | None = None,
    ) -> bool:
        """Fence a terminal callback or an explicit admin retry against the current Jobs receipt."""
        opening = lease_id is not None
        current_status, next_status = ("none", "pending") if opening else ("pending", "none")
        with self.db.transaction() as conn:
            locked = self.db.backend.execute(
                "UPDATE file_artifacts SET export_status = ? WHERE id = ? AND user_id = ? AND deleted = FALSE "
                "AND export_status = ? AND EXISTS (SELECT 1 FROM file_export_handoffs WHERE file_id = file_artifacts.id "
                "AND generation = ? AND published = FALSE)",
                (current_status, intent.file_id, self.db.user_id, current_status, intent.generation),
                connection=conn,
            )
            if not locked.rowcount:
                return False
            job = lookup()
            if job is None:
                return False
            if opening:
                if job["status"] != "processing" or str(job.get("lease_id")) != lease_id:
                    return False
                self.db.backend.execute(
                    "UPDATE file_export_handoffs SET retired = FALSE WHERE generation = ?",
                    (intent.generation,),
                    connection=conn,
                )
            elif job["status"] not in {"cancelled", "failed", "quarantined"}:
                return False
            self.db.backend.execute(
                "UPDATE file_artifacts SET export_status = ? WHERE id = ? AND user_id = ?",
                (next_status, intent.file_id, self.db.user_id),
                connection=conn,
            )
            return True
