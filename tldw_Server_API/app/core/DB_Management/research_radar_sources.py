"""Bounded owner and membership checks inside a Radar source publication transaction."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .backends.base import BackendType

if TYPE_CHECKING:
    from .media_db.runtime.validation import MediaDbLike


def lock_personal_media(media_db: MediaDbLike, media_id: int, owner_id: str) -> dict[str, Any]:
    """Require personal visibility and ownership without fetching the document body.

    Request-scoped defaults also populate org_id and team_id for personal items.
    A legacy item without owner_user_id belongs to its per-user SQLite catalog,
    or to its tenant client_id on shared PostgreSQL.
    """
    postgres = media_db.backend_type == BackendType.POSTGRESQL
    query = """
        SELECT title, type, url FROM Media
        WHERE id=? AND NOT deleted AND NOT is_trash AND system_operation_id IS NULL
          AND COALESCE(visibility, 'personal')='personal'
          AND (CAST(owner_user_id AS TEXT)=? OR (owner_user_id IS NULL AND (? OR client_id=?)))
    """
    if postgres:
        query += " FOR NO KEY UPDATE"
    row = media_db.execute_query(query, (media_id, owner_id, not postgres, owner_id)).fetchone()
    if row is None:
        raise PermissionError("media_unavailable")
    return dict(row)


def source_slot(conn: Any, workspace_id: str, media_id: int) -> tuple[dict[str, Any] | None, int]:
    """Read one matching source or the next position under the owned Workspace lock."""
    existing = conn.execute(
        """SELECT * FROM workspace_sources WHERE workspace_id=? AND media_id=?
           ORDER BY position, added_at, id LIMIT 1""",
        (workspace_id, media_id),
    ).fetchone()
    if existing is not None:
        return dict(existing), existing["position"]
    row = conn.execute(
        "SELECT COALESCE(MAX(position), -1) + 1 AS next_position FROM workspace_sources WHERE workspace_id=?",
        (workspace_id,),
    ).fetchone()
    return None, row["next_position"]
