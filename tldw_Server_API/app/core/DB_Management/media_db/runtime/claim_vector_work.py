"""Atomic edit intent and fenced external projection for Claims."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.Claims_Extraction.claims_embeddings import claim_embedding_ids
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.Utils.claims_owner_identity import is_routable_claims_owner_id_text

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase

_CLAIM = """
    SELECT c.id, c.uuid, c.media_id, c.chunk_index, c.claim_text, c.version, c.deleted,
           m.deleted AS media_deleted, COALESCE(CAST(m.owner_user_id AS TEXT), m.client_id) AS owner_user_id
      FROM Claims c JOIN Media m ON m.id = c.media_id
"""


# An empty owner records an edit whose historical Media identity cannot be routed.
# Only that same Media row can subsequently authorize its destination.
_OWNED_WORK = """(owner_user_id = ? OR (owner_user_id = '' AND EXISTS (
    SELECT 1 FROM Media m JOIN Claims c ON c.media_id = m.id WHERE m.id = claim_vector_work.media_id
      AND c.uuid = claim_vector_work.claim_uuid AND c.chunk_index = claim_vector_work.chunk_index
      AND COALESCE(CAST(m.owner_user_id AS TEXT), m.client_id) = ?)))"""


def lock_media(db: MediaDatabase, conn: Any, media_id: int) -> None:
    """Match the parent-before-claim lock order; SQLite writers already hold BEGIN IMMEDIATE."""
    if db.backend_type == BackendType.POSTGRESQL:
        db._fetchone_with_connection(conn, "SELECT id FROM Media WHERE id = ? FOR UPDATE", (media_id,))


def lock_chunk(db: MediaDatabase, conn: Any, media: int, chunk: int) -> None:
    """Fence existing sibling updates and inserts before publishing or retiring shared IDs."""
    lock_media(db, conn, media)
    if db.backend_type == BackendType.POSTGRESQL:
        db._fetchall_with_connection(
            conn,
            "SELECT id FROM Claims WHERE media_id = ? AND chunk_index = ? ORDER BY id FOR UPDATE",
            (media, chunk),
        )


def locked_claim(db: MediaDatabase, conn: Any, claim_id: int) -> dict[str, Any] | None:
    """Read the authoritative preimage after locking its parent Media row."""
    row = db._fetchone_with_connection(conn, "SELECT media_id FROM Claims WHERE id = ?", (claim_id,))
    if row is None:
        return None
    lock_media(db, conn, int(row["media_id"]))
    return db._fetchone_with_connection(conn, _CLAIM + " WHERE c.id = ?", (claim_id,))


def record_edit(db: MediaDatabase, conn: Any, before: dict[str, Any], text: str | None, deleted: bool | None) -> None:
    """Keep both ID formats for every superseded and potentially published revision."""
    previous = before["claim_text"]
    latest = previous if text is None else text
    if latest == previous and (deleted is None or deleted == bool(before["deleted"])):
        return
    owner, media, chunk = str(before["owner_user_id"]), int(before["media_id"]), int(before["chunk_index"])
    if not is_routable_claims_owner_id_text(owner):
        owner = ""
    candidates = {*claim_embedding_ids(media, chunk, previous), *claim_embedding_ids(media, chunk, latest)}
    db.execute_many(
        "INSERT INTO claim_vector_work (owner_user_id, claim_uuid, media_id, chunk_index, revision, vector_id) "
        "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(owner_user_id, claim_uuid, vector_id) "
        "DO UPDATE SET revision = excluded.revision",
        [
            (owner, before["uuid"], media, chunk, int(before["version"]) + 1, candidate)
            for candidate in sorted(candidates)
        ],
        connection=conn,
        commit=False,
    )


def _missing_work_table(db: MediaDatabase) -> bool:
    return (
        db.backend_type == BackendType.SQLITE
        and not db.execute_query(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='claim_vector_work'"
        ).fetchone()
    )


def pending_claims(db: MediaDatabase, owner: str, after: str = "", limit: int = 32) -> list[str]:
    """Read a stable page of work whose verified destination is this owner."""
    if not is_routable_claims_owner_id_text(owner) or _missing_work_table(db):
        return []
    rows = db.execute_query(
        "SELECT DISTINCT claim_uuid FROM claim_vector_work WHERE " + _OWNED_WORK + " AND claim_uuid > ? "  # nosec B608 - fixed ownership predicate; inputs are bound.
        "ORDER BY claim_uuid LIMIT ?",
        (owner, owner, after, limit),
    ).fetchall()
    return [str(row["claim_uuid"]) for row in rows]


def pending_owners(db: MediaDatabase, after: str = "", limit: int = 100) -> list[str]:
    """Read actual destinations within this Media database, including newly assigned legacy rows."""
    if _missing_work_table(db):
        return []
    rows = db.execute_query(
        "SELECT owner_user_id FROM claim_vector_work WHERE owner_user_id > ? "
        "UNION SELECT COALESCE(CAST(m.owner_user_id AS TEXT), m.client_id) AS owner_user_id "
        "FROM claim_vector_work w JOIN Media m ON m.id = w.media_id JOIN Claims c ON c.media_id = m.id "
        "AND c.uuid = w.claim_uuid AND c.chunk_index = w.chunk_index WHERE w.owner_user_id = '' "
        "AND COALESCE(CAST(m.owner_user_id AS TEXT), m.client_id) > ? ORDER BY owner_user_id LIMIT ?",
        (after, after, limit),
    ).fetchall()
    return [str(row["owner_user_id"]) for row in rows]


def snapshot(
    db: MediaDatabase, conn: Any, owner: str, claim_uuid: str
) -> tuple[int, int, dict[str, Any] | None, set[str]] | None:
    """Capture the owned live source and the full set of IDs the worker is authorized to reconcile."""
    work = db._fetchall_with_connection(
        conn,
        "SELECT media_id, chunk_index, vector_id, revision FROM claim_vector_work "  # nosec B608 - fixed ownership predicate; inputs are bound.
        "WHERE " + _OWNED_WORK + " AND claim_uuid = ? ORDER BY vector_id",
        (owner, owner, claim_uuid),
    )
    if not work:
        return None
    media, chunk = int(work[0]["media_id"]), int(work[0]["chunk_index"])
    prefix = f"claim_{media}_{chunk}_"
    for entry in work:
        vector_id = str(entry["vector_id"])
        digest = vector_id.removeprefix(prefix)
        if (
            int(entry["media_id"]) != media
            or int(entry["chunk_index"]) != chunk
            or vector_id == digest
            or len(digest) != 12
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("Invalid scoped claim vector candidate")
    row = db._fetchone_with_connection(
        conn,
        _CLAIM + " WHERE c.uuid = ? AND c.media_id = ? AND c.chunk_index = ? "
        "AND COALESCE(CAST(m.owner_user_id AS TEXT), m.client_id) = ?",
        (claim_uuid, media, chunk, owner),
    )
    if row and int(row["version"]) < max(int(entry["revision"]) for entry in work):
        raise ValueError("Claim content revision predates its pending vector edit")
    live = dict(row) if row and not row["deleted"] and not row["media_deleted"] else None
    return media, chunk, live, {str(entry["vector_id"]) for entry in work}


def obsolete_ids(
    db: MediaDatabase, conn: Any, owner: str, claim_uuid: str, media: int, chunk: int, candidates: set[str]
) -> list[str]:
    """Respect both live siblings' ID formats and other edits' last-known-good fallbacks."""
    siblings = db._fetchall_with_connection(
        conn,
        "SELECT c.claim_text FROM Claims c JOIN Media m ON m.id = c.media_id "
        "WHERE c.media_id = ? AND c.chunk_index = ? AND c.uuid <> ? AND NOT c.deleted AND NOT m.deleted "
        "AND COALESCE(CAST(m.owner_user_id AS TEXT), m.client_id) = ?",
        (media, chunk, claim_uuid, owner),
    )
    protected = {key for row in siblings for key in claim_embedding_ids(media, chunk, row["claim_text"])}
    others = db._fetchall_with_connection(
        conn,
        "SELECT DISTINCT vector_id FROM claim_vector_work WHERE " + _OWNED_WORK + " "  # nosec B608 - fixed ownership predicate; inputs are bound.
        "AND media_id = ? AND chunk_index = ? AND claim_uuid <> ?",
        (owner, owner, media, chunk, claim_uuid),
    )
    protected.update(row["vector_id"] for row in others)
    return sorted(candidates - protected)


def acknowledge(db: MediaDatabase, conn: Any, owner: str, claim_uuid: str) -> None:
    """Remove the captured work in the same fenced transaction as publication."""
    db._execute_with_connection(
        conn,
        "DELETE FROM claim_vector_work WHERE " + _OWNED_WORK + " AND claim_uuid = ?",  # nosec B608 - fixed predicate
        (owner, owner, claim_uuid),
    )
