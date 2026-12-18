"""SQLite projection of compatibility IDs for the shared audit writer."""

from collections.abc import Callable

import aiosqlite

SHARE_EVENT_FILTER_SQL = (
    "(event_type LIKE 'share.%'"
    " OR event_type IN ('token.created','token.used','token.revoked','token.password_verified','token.password_failed'))"
)
_NEW_SHARE = SHARE_EVENT_FILTER_SQL.replace("event_type", "NEW.event_type")


async def ensure_identity_index(db: aiosqlite.Connection) -> None:
    """Track existing and future Sharing events under the caller's write lock.

    NULL means unprocessed. Empty text means no valid ID. Store canonical
    integer strings so old metadata keeps Python's parsing and integer range.
    """
    async with db.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'share_audit_identity'"
    ) as cursor:
        needs_backfill = await cursor.fetchone() is None
    await db.execute(
        "CREATE TABLE IF NOT EXISTS share_audit_identity (event_id TEXT PRIMARY KEY, compatibility_id TEXT)"
    )
    await db.execute(
        "CREATE INDEX IF NOT EXISTS share_audit_compatibility_idx ON share_audit_identity(compatibility_id)"
    )
    # Older writers may write audit_events without updating the projection.
    # Only the constant Sharing event filter is interpolated into this DDL.
    await db.execute(
        f"""CREATE TRIGGER IF NOT EXISTS share_audit_identity_insert
        AFTER INSERT ON audit_events WHEN {_NEW_SHARE}
        BEGIN
            INSERT OR REPLACE INTO share_audit_identity(event_id) VALUES (NEW.event_id);
        END"""
    )
    await db.execute(
        f"""CREATE TRIGGER IF NOT EXISTS share_audit_identity_update
        AFTER UPDATE OF metadata, event_type, event_id ON audit_events
        BEGIN
            DELETE FROM share_audit_identity WHERE event_id = OLD.event_id;
            INSERT INTO share_audit_identity(event_id) SELECT NEW.event_id WHERE {_NEW_SHARE};
        END"""  # nosec B608
    )
    await db.execute(
        """CREATE TRIGGER IF NOT EXISTS share_audit_identity_delete
        AFTER DELETE ON audit_events
        BEGIN
            DELETE FROM share_audit_identity WHERE event_id = OLD.event_id;
        END"""
    )
    if needs_backfill:
        await db.execute(
            "INSERT INTO share_audit_identity(event_id) "
            f"SELECT event_id FROM audit_events WHERE {SHARE_EVENT_FILTER_SQL}"  # nosec B608
        )


async def record_identity(db: aiosqlite.Connection, event_id: str, compatibility_id: int) -> None:
    """Fill the projection for a newly inserted event in the same transaction."""
    await db.execute(
        "UPDATE share_audit_identity SET compatibility_id = ? WHERE event_id = ?",
        (str(compatibility_id), event_id),
    )


async def refresh_pending_ids(
    db: aiosqlite.Connection,
    parse_id: Callable[[str | None], int | None],
) -> None:
    """Decode only new or changed rows, in bounded batches before a collision check."""
    while True:
        async with db.execute(
            "SELECT i.event_id, a.metadata FROM share_audit_identity i "
            "JOIN audit_events a ON a.event_id = i.event_id "
            "WHERE i.compatibility_id IS NULL LIMIT 256"
        ) as cursor:
            rows = await cursor.fetchall()
        if not rows:
            return
        updates = []
        for event_id, raw in rows:
            value = parse_id(raw)
            updates.append(("" if value is None else str(value), event_id))
        await db.executemany(
            "UPDATE share_audit_identity SET compatibility_id = ? WHERE event_id = ?",
            updates,
        )


async def has_compatibility_id(db: aiosqlite.Connection, candidate: int) -> bool:
    """Look up one canonical compatibility ID inside the chain transaction."""
    async with db.execute(
        "SELECT 1 FROM share_audit_identity WHERE compatibility_id = ? LIMIT 1",
        (str(candidate),),
    ) as cursor:
        return await cursor.fetchone() is not None
