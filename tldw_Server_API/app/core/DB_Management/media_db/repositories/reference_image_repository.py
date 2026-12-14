"""Managed original-image lookups in the current user's media database."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tldw_Server_API.app.core.DB_Management.media_db.runtime.validation import MediaDbLike
from tldw_Server_API.app.core.exceptions import FileArtifactsValidationError


@dataclass(frozen=True)
class ManagedReferenceImageRow:
    """Durable source row resolved from MediaFiles + Media."""

    file_id: int
    media_id: int
    title: str
    storage_path: str
    filename: str | None
    mime_type: str
    file_size: int | None
    created_at: str


class ManagedReferenceImageRepository:
    """Repository seam for durable reference image lookup."""

    def __init__(self, media_db: MediaDbLike, *, user_id: str | int) -> None:
        self._media_db = media_db
        self._user_id = str(user_id)

    def get_candidate_row(self, file_id: int) -> ManagedReferenceImageRow:
        rows = self._query(file_id=file_id, limit=1, before_file_id=None)
        if not rows:
            raise FileArtifactsValidationError("reference_image_not_found")
        return rows[0]

    def list_candidate_rows(self, *, limit: int, before_file_id: int | None = None) -> list[ManagedReferenceImageRow]:
        return self._query(file_id=None, limit=limit, before_file_id=before_file_id)

    def _query(self, *, file_id: int | None, limit: int, before_file_id: int | None) -> list[ManagedReferenceImageRow]:
        query = """
            SELECT
                mf.id AS file_id,
                mf.media_id AS media_id,
                COALESCE(NULLIF(TRIM(m.title), ''), NULLIF(TRIM(mf.original_filename), ''), 'Untitled image') AS title,
                mf.storage_path AS storage_path,
                mf.original_filename AS filename,
                mf.mime_type AS mime_type,
                mf.file_size AS file_size,
                mf.created_at AS created_at
            FROM MediaFiles mf
            INNER JOIN Media m ON m.id = mf.media_id
            WHERE mf.deleted = 0
              AND m.deleted = 0
              AND m.is_trash = 0
              AND lower(m.type) = 'image'
              AND lower(mf.file_type) = 'original'
              AND mf.storage_path IS NOT NULL
              AND TRIM(mf.storage_path) != ''
              AND mf.mime_type IS NOT NULL
              AND lower(mf.mime_type) LIKE 'image/%'
        """
        params: list[Any] = []
        if file_id is not None:
            query += " AND mf.id = ?"
            params.append(file_id)
        if before_file_id is not None:
            query += """
                AND (mf.created_at, mf.id) < (SELECT created_at, id FROM MediaFiles WHERE id = ?)
            """
            params.append(before_file_id)
        query += " ORDER BY mf.created_at DESC, mf.id DESC LIMIT ?"
        params.append(limit)

        cursor = self._media_db.execute_query(query, tuple(params))
        rows = cursor.fetchall()
        return [
            ManagedReferenceImageRow(
                file_id=int(row["file_id"]),
                media_id=int(row["media_id"]),
                title=str(row["title"]),
                storage_path=str(row["storage_path"]),
                filename=row["filename"],
                mime_type=str(row["mime_type"]),
                file_size=int(row["file_size"]) if row["file_size"] is not None else None,
                created_at=str(row["created_at"]),
            )
            for row in rows
        ]
