from __future__ import annotations

import uuid
from contextlib import suppress
from datetime import datetime, timezone
from typing import Any

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.errors import ConflictError, DatabaseError
from tldw_Server_API.app.core.DB_Management.media_db.runtime.row_security_scope import (
    hidden_rows_visible,
    policies_are_canonical,
)
from tldw_Server_API.app.core.DB_Management.media_db.runtime.validation import (
    MediaDbLike,
    media_read_transaction,
)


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
                    source_hash = self._lock_media(conn, media_id)
                    if checksum and source_hash and checksum != source_hash:
                        raise ConflictError("A newer upload replaced the text of this file")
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
        except ConflictError:
            raise
        except Exception as exc:
            raise DatabaseError(f"Failed to insert MediaFile: {exc}") from exc  # noqa: TRY003
        return new_uuid

    def _lock_media(self, conn: Any, media_id: int) -> str | None:
        """Lock the item, and return the hash of the file that its text came from."""
        # SQLite's outer transaction already holds its writer lock. On PostgreSQL
        # lock the parent before allocating the next id, even on the first upload.
        query = "SELECT source_hash FROM Media WHERE id = ?"
        if self.session.backend_type == BackendType.POSTGRESQL:
            query += " FOR UPDATE"
        row = self.session._fetchone_with_connection(conn, query, (media_id,))
        return row["source_hash"] if row else None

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

    def retire_original_of_replaced_text(self, conn: Any, media_id: int, source_hash: str) -> None:
        """Hide an original that is not the new text's file. Its bytes stay until another one replaces it."""
        rows = self.session._fetchall_with_connection(
            conn, """SELECT id, uuid, version FROM MediaFiles WHERE media_id = ? AND file_type = 'original'
                     AND deleted = 0 AND COALESCE(checksum, '') <> ?""", (media_id, source_hash),
        )
        for row in rows:
            self._mark_deleted(conn, row["id"], row["uuid"], int(row["version"] or 1) + 1)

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

    def original_usage_bytes(self, user_id: int, media_id: int) -> tuple[int, int]:
        """Count this owner's active bytes and the subset a replacement retires."""
        # Deleted media is hidden from its owner, but its files still occupy this owner's space.
        with media_read_transaction(self.session) as conn, hidden_rows_visible(self.session, conn):
            row = self.session._fetchone_with_connection(
                conn,
                """SELECT COALESCE(SUM(file_size), 0) AS active_bytes,
                          COALESCE(SUM(CASE WHEN media_id = ? THEN file_size ELSE 0 END), 0) AS replaced_bytes
                   FROM MediaFiles WHERE file_type = 'original' AND deleted = 0
                   AND REPLACE(storage_path, ?, '/') LIKE ?""",
                (media_id, chr(92), f"{int(user_id)}/media/%"),
            )
        return int(row["active_bytes"]), int(row["replaced_bytes"])

    def shared_storage_owner_ids(self, conn: Any) -> set[int]:
        """Discover owners from the shared database, including deleted media."""
        rows = self.session._fetchall_with_connection(
            conn, "SELECT DISTINCT owner_user_id FROM public.media WHERE owner_user_id IS NOT NULL"
        )
        return {int(row["owner_user_id"]) for row in rows}

    def _require_every_registration_visible(self, conn: Any) -> None:
        """Refuse a file table that ``hidden_rows_visible`` could not see all of.

        A path missing from a filtered result is not proof that nothing uses the file.
        """
        if self.session.backend_type != BackendType.POSTGRESQL:
            return
        table = self.session._fetchone_with_connection(
            conn,
            """SELECT pg_catalog.row_security_active('public.mediafiles'::regclass) AS filtered,
                      to_regclass('mediafiles') = 'public.mediafiles'::regclass
                      AND to_regclass('media') = 'public.media'::regclass AS shared""",
        )
        if not table or (
            table["filtered"]
            and not (table["shared"] and policies_are_canonical(self.session, conn, ("mediafiles", "media")))
        ):
            raise DatabaseError("Shared media file registrations unavailable")

    def storage_references(
        self, conn: Any, *, shared_owner: int | None, for_removal: bool
    ) -> set[str]:
        """Read every registration in the owner scope, including recoverable files."""
        if shared_owner is None:
            query = "SELECT storage_path FROM main.MediaFiles"
            params: tuple[int, str] | tuple[()] = ()
        else:
            if for_removal:
                self.session._execute_with_connection(
                    conn, "LOCK TABLE public.media, public.mediafiles IN SHARE MODE"
                )
            with hidden_rows_visible(self.session, conn):
                owner = self.session._fetchone_with_connection(
                    conn, "SELECT 1 FROM public.media WHERE owner_user_id = ? LIMIT 1", (shared_owner,)
                )
            if not owner:
                raise DatabaseError("Shared media owner inventory unavailable")
            self._require_every_registration_visible(conn)
            # A path can also be retained by a registration on another media item.
            query = """SELECT f.storage_path FROM public.mediafiles AS f
                       LEFT JOIN public.media AS m ON m.id = f.media_id
                       WHERE m.owner_user_id = ?
                          OR split_part(replace(f.storage_path, chr(92), '/'), '/', 1) = ?"""
            params = (shared_owner, str(shared_owner))
        with hidden_rows_visible(self.session, conn):
            rows = self.session._fetchall_with_connection(conn, query, params)
        paths = set()
        for row in rows:
            path = row["storage_path"]
            if not isinstance(path, str) or not path.strip():
                raise DatabaseError("Incomplete media storage path")
            parts = path.replace("\\", "/").split("/")
            if any(part in ("", ".", "..") for part in parts):
                raise DatabaseError("Invalid relative media storage path")
            paths.add("/".join(parts))
        return paths

    def has_retained_references(self, storage_path: str, excluded_file_ids: set[int]) -> bool:
        """Protect artifacts and originals that have no newer active replacement.

        Superseded originals cannot protect each other during concurrent retirement:
        otherwise both cleaners could discard their rows and leave an untracked blob.
        Deleted originals without an active replacement remain recoverable.
        """
        # Count registrations the caller cannot see: only the yes or no leaves this method.
        with media_read_transaction(self.session) as conn, hidden_rows_visible(self.session, conn):
            self._require_every_registration_visible(conn)
            rows = self.session._fetchall_with_connection(
                conn,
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
            )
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
