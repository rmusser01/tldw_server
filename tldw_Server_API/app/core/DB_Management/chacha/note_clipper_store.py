"""Persistence operations for Web Clipper note sidecars."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import BackendType

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


class NoteClipperStore:
    """Focused persistence seam for clipper document locking."""

    def __init__(self, db: CharactersRAGDB) -> None:
        self._db = db

    def lock_note_clipper_state(self, clip_id: str, *, conn: Any) -> tuple[dict, dict] | None:
        """Lock the live owner note before its sidecar, as note delete/restore also do."""
        postgres = self._db.backend_type == BackendType.POSTGRESQL
        owner = "client_id = ? AND " if postgres else ""
        params = (self._db.client_id,) if postgres else ()
        lock = " FOR UPDATE" if postgres else ""
        query = (
            f"SELECT * FROM notes WHERE {owner}deleted = ? AND id = "  # nosec B608 - fixed owner predicate and lock
            f"(SELECT note_id FROM note_clipper_documents WHERE {owner}clip_id = ? AND deleted = ?){lock}"
        )
        live = False if postgres else 0
        note = conn.execute(query, (*params, live, *params, clip_id, live)).fetchone()
        if note is None:
            return None
        # Looked up on the db at call time, so an instance patch of the fetch still lands.
        document = self._db._fetch_note_clipper_document_row(column="clip_id", value=clip_id, conn=conn)
        if document is None or document["note_id"] != note["id"]:
            return None
        return dict(note), document
