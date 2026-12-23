"""Native bookmark ledger and kept-copy revision updates in the caller's transaction."""

from __future__ import annotations

import json
from uuid import uuid4

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.Utils.keyword_identity import casefold_keyword_spelling


class BookmarkConflict(ValueError):
    """The native object changed or cannot represent the requested edit exactly."""


class BookmarkSelectionError(ValueError):
    """The database owner or selected device differs from the request."""


class BookmarkEpochError(ValueError):
    """A request refers to a different Collections database incarnation."""


def ledger_schema(postgres: bool) -> str:
    scan_key = "BIGSERIAL" if postgres else "INTEGER"
    # Only the migration role may establish the store generation. Product roles read the constant.
    seed = f"""INSERT INTO reading_bookmark_store(singleton,generation) SELECT 1,'{uuid4()}'
               WHERE NOT EXISTS (SELECT 1 FROM reading_bookmark_store);"""
    if postgres:
        seed = (
            "ALTER TABLE reading_bookmark_store DISABLE ROW LEVEL SECURITY;"
            + seed
            + "ALTER TABLE reading_bookmark_store ENABLE ROW LEVEL SECURITY;"
            "ALTER TABLE reading_bookmark_store FORCE ROW LEVEL SECURITY;"
            "DROP POLICY IF EXISTS reading_generation_read ON reading_bookmark_store;"
            "CREATE POLICY reading_generation_read ON reading_bookmark_store FOR SELECT USING (TRUE);"
        )
    return f"""
    CREATE TABLE IF NOT EXISTS reading_bookmark_store (
        singleton INTEGER PRIMARY KEY CHECK(singleton=1), generation TEXT NOT NULL
    );
    {seed}
    CREATE TABLE IF NOT EXISTS reading_bookmark_devices (
        user_id TEXT NOT NULL, dataset_id TEXT NOT NULL, device_id TEXT NOT NULL,
        PRIMARY KEY(user_id,dataset_id,device_id)
    );
    CREATE TABLE IF NOT EXISTS reading_bookmark_items (
        scan_id {scan_key} PRIMARY KEY, user_id TEXT NOT NULL, portable_id TEXT NOT NULL,
        native_id BIGINT, revision BIGINT NOT NULL DEFAULT 1,
        UNIQUE(user_id,portable_id), UNIQUE(user_id,native_id)
    );
    CREATE INDEX IF NOT EXISTS idx_reading_bookmark_scan ON reading_bookmark_items(user_id,scan_id);
    CREATE TABLE IF NOT EXISTS reading_bookmark_receipts (
        user_id TEXT NOT NULL, dataset_id TEXT NOT NULL, device_id TEXT NOT NULL, mutation_id TEXT NOT NULL,
        request_hash TEXT NOT NULL, accepted_head TEXT NOT NULL,
        PRIMARY KEY(user_id,dataset_id,device_id,mutation_id)
    );
    """


def writer_barrier(db, conn, *, exclusive=False) -> None:
    """Order first enrollment and device writes against native saves, including cross-origin deduplication."""
    if db.backend_type == BackendType.POSTGRESQL:
        sql = (
            "SELECT pg_advisory_xact_lock(hashtextextended(?,0))"
            if exclusive
            else "SELECT pg_advisory_xact_lock_shared(hashtextextended(?,0))"
        )
        db.backend.execute(sql, ("reading-bookmarks/" + db.user_id,), connection=conn)


def _record(row) -> dict:
    return {
        "url": row.url,
        "canonical_url": row.canonical_url,
        "title": row.title,
        "summary": row.summary,
        "note": row.notes,
        "status": row.status,
        "favorite": row.favorite,
        "tags": sorted(row.tags, key=casefold_keyword_spelling),
        "published_at": row.published_at,
        "read_at": row.read_at,
        "created_at": row.created_at,
    }


def retire_native(db, conn, native_id: int) -> None:
    retire_parent(db, conn, native_id)
    # Release the local INTEGER PRIMARY KEY; SQLite can reuse it for an unrelated item.
    db.backend.execute(
        "UPDATE reading_bookmark_items SET native_id=NULL, revision=revision+1 WHERE user_id=? AND native_id=?",
        (db.user_id, native_id),
        connection=conn,
    )


def capture_native(db, conn, previous, row) -> None:
    if row.origin != "reading":
        if previous is not None and previous.origin == "reading":
            retire_native(db, conn, row.id)
        return
    if previous is not None and previous.origin == "reading":
        if _record(previous) != _record(row):
            db.backend.execute(
                "UPDATE reading_bookmark_items SET revision=revision+1 WHERE user_id=? AND native_id=?",
                (db.user_id, row.id),
                connection=conn,
            )
        return
    db.backend.execute(
        """INSERT INTO reading_bookmark_items(user_id,portable_id,native_id) SELECT ?,?,?
           WHERE EXISTS (SELECT 1 FROM reading_bookmark_devices WHERE user_id=?)
           ON CONFLICT(user_id,native_id) DO NOTHING""",
        (db.user_id, str(uuid4()), row.id, db.user_id),
        connection=conn,
    )


def check_collections_actor(db, conn) -> None:
    """Require the native PostgreSQL transaction to carry the authenticated Collections owner."""
    if (
        db.backend_type == BackendType.POSTGRESQL
        and db.backend.execute("SELECT current_setting('app.current_user_id',true)", connection=conn).scalar
        != db.user_id
    ):
        raise BookmarkSelectionError


def _metadata(raw: str | None) -> dict:
    try:
        parsed = json.loads(raw or "{}")
    except (TypeError, ValueError, RecursionError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def explicit_archive_id(metadata: dict) -> int | None:
    """Identify the native output selected explicitly by this Reading List item."""
    output_id = metadata.get("kept_archive_output_id")
    # Older saves already persisted the explicit choice and the archive it produced.
    if output_id is None and metadata.get("archive_mode") == "always" and metadata.get("has_archive_copy") is True:
        output_id = metadata.get("archive_output_id")
    return output_id if type(output_id) is int and output_id > 0 else None


def _sql(db, conn, text, args=()):
    return db.backend.execute(text, args, connection=conn)


def retire_parent(db, conn, parent):
    """Retire child identities when a native Reading bookmark leaves or is removed."""
    _sql(
        db,
        conn,
        """UPDATE reading_content_items SET native_key=NULL,record_json=NULL,native_hash=NULL,
         pending=0,revision=revision+1 WHERE user_id=? AND parent_id=?""",
        (db.user_id, parent),
    )


def capture_kept_edit(db, conn, previous, current):
    """Advance the kept-copy head on native reselection, including a return to the same bytes."""
    if previous is None or current.origin != "reading" or previous.metadata_json == current.metadata_json:
        return
    old_id = explicit_archive_id(_metadata(previous.metadata_json))
    new_id = explicit_archive_id(_metadata(current.metadata_json))
    if old_id != new_id:
        _sql(
            db,
            conn,
            """UPDATE reading_content_items SET revision=revision+1
             WHERE user_id=? AND kind='kept_copy' AND native_key=?""",
            (db.user_id, str(current.id)),
        )
