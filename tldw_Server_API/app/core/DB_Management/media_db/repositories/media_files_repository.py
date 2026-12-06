from __future__ import annotations

import uuid
from contextlib import suppress
from datetime import datetime, timezone
from typing import Any

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
from tldw_Server_API.app.core.DB_Management.media_db.runtime.validation import MediaDbLike


class MediaFilesRepository:
    """Repository for MediaFiles rows."""

    def __init__(self, session: MediaDbLike):
        self.session = session

    @classmethod
    def from_legacy_db(cls, db: MediaDbLike) -> MediaFilesRepository:
        return cls(session=db)

    def insert(
        self,
        media_id: int,
        file_type: str,
        storage_path: str,
        *,
        original_filename: str | None = None,
        file_size: int | None = None,
        mime_type: str | None = None,
        checksum: str | None = None,
        replace_original: bool = False,
    ) -> str:
        db = self.session
        new_uuid = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        data: dict[str, Any] = {
            "media_id": media_id,
            "file_type": file_type,
            "storage_path": storage_path,
            "original_filename": original_filename,
            "file_size": file_size,
            "mime_type": mime_type,
            "checksum": checksum,
            "uuid": new_uuid,
            "created_at": now,
            "last_modified": now,
            "version": 1,
            "client_id": db.client_id,
            "deleted": False,
            "prev_version": None,
            "merge_parent_uuid": None,
        }
        placeholders = ", ".join("?" for _ in data)
        columns = ", ".join(data.keys())
        sql = f"INSERT INTO MediaFiles ({columns}) VALUES ({placeholders})"  # nosec B608
        try:
            with db.transaction() as conn:
                if replace_original:
                    if file_type != "original":
                        raise ValueError("Only original files can replace a retained original")
                    self._lock_media(conn, media_id)
                db._execute_with_connection(conn, sql, tuple(data.values()))
                with suppress(Exception):
                    db._log_sync_event(
                        conn,
                        "MediaFiles",
                        new_uuid,
                        "create",
                        1,
                        {
                            "media_id": media_id,
                            "file_type": file_type,
                            "storage_path": storage_path,
                        },
                    )
                if replace_original:
                    self._retire_older_originals(conn, media_id)
        except Exception as exc:
            raise DatabaseError(f"Failed to insert MediaFile: {exc}") from exc  # noqa: TRY003
        return new_uuid

    def _lock_media(self, conn: Any, media_id: int) -> None:
        # SQLite's outer transaction already holds its writer lock. On PostgreSQL
        # lock the parent before allocating the next id, even on the first upload.
        if self.session.backend_type == BackendType.POSTGRESQL:
            self.session._fetchall_with_connection(
                conn, "SELECT id FROM Media WHERE id = ? FOR UPDATE", (media_id,),
            )

    def _retire_older_originals(self, conn: Any, media_id: int) -> int | None:
        """Hide older readable versions, retaining their rows until byte cleanup succeeds."""
        db = self.session
        rows = db._fetchall_with_connection(
            conn, """SELECT id, uuid, version FROM MediaFiles WHERE media_id = ? AND file_type = 'original'
                     AND deleted = 0 ORDER BY id DESC""", (media_id,),
        )
        for row in rows[1:]:
            if not self._mark_deleted(conn, row["id"], row["uuid"], int(row["version"] or 1) + 1):
                raise DatabaseError("Could not retire the previous original file")
        return rows[0]["id"] if rows else None

    def retire_legacy_originals(self, media_id: int) -> int | None:
        """Reconcile latest-first registrations made before atomic replacement."""
        with self.session.transaction() as conn:
            self._lock_media(conn, media_id)
            return self._retire_older_originals(conn, media_id)

    def get_for_media(
        self,
        media_id: int,
        file_type: str = "original",
        *,
        include_deleted: bool = False,
    ) -> dict[str, Any] | None:
        db = self.session
        clauses: list[str] = ["media_id = ?", "file_type = ?"]
        params = (media_id, file_type)
        if not include_deleted:
            clauses.append("deleted = 0")
        where_sql = " AND ".join(clauses)
        # Reuploads keep distinct blobs; serve the latest successfully registered file.
        sql = f"SELECT * FROM MediaFiles WHERE {where_sql} ORDER BY id DESC LIMIT 1"  # nosec B608
        try:
            # execute_query owns its connection; a held request connection would idle in a transaction.
            rows = db.execute_query(sql, params).fetchall()
            return dict(rows[0]) if rows else None
        except Exception as exc:
            raise DatabaseError(f"Failed to get MediaFile for media_id={media_id}: {exc}") from exc  # noqa: TRY003

    def list_for_media(
        self,
        media_id: int,
        *,
        include_deleted: bool = False,
    ) -> list[dict[str, Any]]:
        db = self.session
        clauses: list[str] = ["media_id = ?"]
        params = (media_id,)
        if not include_deleted:
            clauses.append("deleted = 0")
        where_sql = " AND ".join(clauses)
        sql = f"SELECT * FROM MediaFiles WHERE {where_sql} ORDER BY file_type, id"  # nosec B608
        try:
            # execute_query owns its connection, including when called from a worker.
            return [dict(row) for row in db.execute_query(sql, params).fetchall()]
        except Exception as exc:
            raise DatabaseError(f"Failed to list MediaFiles for media_id={media_id}: {exc}") from exc  # noqa: TRY003

    def has_retained_references(self, storage_path: str, excluded_file_ids: set[int]) -> bool:
        """Protect artifacts and originals that have no newer active replacement.

        Superseded originals cannot protect each other during concurrent retirement:
        otherwise both cleaners could discard their rows and leave an untracked blob.
        Deleted originals without an active replacement remain recoverable.
        """
        rows = self.session.execute_query(
            """SELECT ref.id FROM MediaFiles AS ref
               WHERE ref.storage_path = ?
                 AND (ref.file_type <> 'original' OR NOT EXISTS (
                     SELECT 1 FROM MediaFiles AS newer
                     WHERE newer.media_id = ref.media_id
                       AND newer.file_type = 'original'
                       AND newer.deleted = 0
                       AND newer.id > ref.id
                 ))""",
            (storage_path,),
        ).fetchall()
        return any(row["id"] not in excluded_file_ids for row in rows)

    def has_original_file(self, media_id: int) -> bool:
        return self.get_for_media(media_id, "original", include_deleted=False) is not None

    def _mark_deleted(self, conn: Any, file_id: int, file_uuid: str, version: int) -> bool:
        db = self.session
        changed = db._execute_with_connection(
            conn, "UPDATE MediaFiles SET deleted = 1, version = ?, last_modified = ? WHERE id = ?",
            (version, datetime.now(timezone.utc).isoformat(), file_id),
        )
        if changed.rowcount == 0:
            return False
        with suppress(Exception):
            db._log_sync_event(conn, "MediaFiles", file_uuid, "delete", version, {"file_id": file_id})
        return True

    def soft_delete(self, file_id: int, *, hard_delete: bool = False) -> None:
        """Delete one file registration, preserving other files and plaintext history."""
        db = self.session
        try:
            with db.transaction() as conn:
                rows = db._fetchall_with_connection(
                    conn,
                    "SELECT uuid, version FROM MediaFiles WHERE id = ?",
                    (file_id,),
                )
                if not rows:
                    return
                row = rows[0]
                file_uuid = row.get("uuid")
                current_version = int(row.get("version") or 1)
                new_version = current_version + 1
                if hard_delete:
                    cursor = db._execute_with_connection(
                        conn, "DELETE FROM MediaFiles WHERE id = ?", (file_id,),
                    )
                    if cursor.rowcount:
                        db._log_sync_event(
                            conn, "MediaFiles", file_uuid, "delete", new_version,
                            {"file_id": file_id, "hard_delete": True},
                        )
                    return
                self._mark_deleted(conn, file_id, file_uuid, new_version)
        except Exception as exc:
            raise DatabaseError(f"Failed to soft-delete MediaFile id={file_id}: {exc}") from exc  # noqa: TRY003

    def soft_delete_for_media(
        self,
        media_id: int,
        *,
        hard_delete: bool = False,
    ) -> None:
        db = self.session
        try:
            with db.transaction() as conn:
                rows = db._fetchall_with_connection(
                    conn,
                    "SELECT id, uuid, version, deleted FROM MediaFiles WHERE media_id = ?",
                    (media_id,),
                )
                if hard_delete:
                    if not rows:
                        return
                    db._execute_with_connection(
                        conn,
                        "DELETE FROM MediaFiles WHERE media_id = ?",
                        (media_id,),
                    )
                    for row in rows:
                        file_uuid = row.get("uuid")
                        current_version = int(row.get("version") or 1)
                        with suppress(Exception):
                            db._log_sync_event(
                                conn,
                                "MediaFiles",
                                file_uuid,
                                "delete",
                                current_version + 1,
                                {"media_id": media_id, "hard_delete": True},
                            )
                    return

                now = datetime.now(timezone.utc).isoformat()
                for row in rows:
                    if int(row.get("deleted") or 0) == 1:
                        continue
                    file_uuid = row.get("uuid")
                    current_version = int(row.get("version") or 1)
                    new_version = current_version + 1
                    db._execute_with_connection(
                        conn,
                        "UPDATE MediaFiles SET deleted = 1, version = ?, last_modified = ? WHERE uuid = ?",
                        (new_version, now, file_uuid),
                    )
                    with suppress(Exception):
                        db._log_sync_event(
                            conn,
                            "MediaFiles",
                            file_uuid,
                            "delete",
                            new_version,
                            {"media_id": media_id},
                        )
        except Exception as exc:
            raise DatabaseError(f"Failed to delete MediaFiles for media_id={media_id}: {exc}") from exc  # noqa: TRY003
