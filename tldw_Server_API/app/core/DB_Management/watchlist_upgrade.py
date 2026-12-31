"""Owner-scoped pre-cutover inventory and explicit recovery of source memberships."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

from ...api.v1.schemas.watchlist_upgrade import GroupDecision, HistoryDecision, UpgradeInventory
from .watchlist_reader_schema import _begin_upgrade, next_reader_sequence
from .watchlist_reader_state import ReaderConflict

if TYPE_CHECKING:
    from .backends.base import DatabaseBackend
    from .Watchlists_DB import WatchlistsDatabase


def install_inventory(backend: DatabaseBackend, conn: Any) -> None:
    """Snapshot candidates once. An old integer pair is never an authorization."""
    execute = partial(backend.execute, connection=conn)
    if _begin_upgrade(backend, conn, "reader_upgrade_watchlists") is not None:
        execute("""CREATE INDEX idx_reader_unresolved_source ON scraped_items(user_id,source_id)
                   WHERE ingestion_outcome='unresolved'""")
        execute("""CREATE TABLE reader_upgrade_watchlists (
            user_id TEXT NOT NULL, source_uid TEXT NOT NULL, watchlist_uid TEXT NOT NULL,
            PRIMARY KEY(user_id,source_uid,watchlist_uid))""")
        execute("""INSERT INTO reader_upgrade_watchlists(user_id,source_uid,watchlist_uid)
            SELECT s.user_id,s.uid,w.uid FROM watchlist_sources ws
            JOIN sources s ON s.id=ws.source_id JOIN watchlists w ON w.id=ws.watchlist_id AND w.user_id=s.user_id
            WHERE ws.source_uid IS NULL OR ws.watchlist_uid IS NULL""")
        execute("""UPDATE watchlist_reader_owners SET ready=0 WHERE user_id IN
            (SELECT user_id FROM reader_upgrade_watchlists)""")
    if _begin_upgrade(backend, conn, "reader_upgrade_inventory") is None:
        return
    execute("""CREATE TABLE reader_upgrade_groups (
        user_id TEXT NOT NULL, source_uid TEXT NOT NULL, group_uid TEXT NOT NULL,
        PRIMARY KEY(user_id,source_uid,group_uid))""")
    execute("""INSERT INTO reader_upgrade_groups(user_id,source_uid,group_uid)
        SELECT s.user_id,s.uid,g.uid FROM source_groups sg
        JOIN sources s ON s.id=sg.source_id JOIN groups g ON g.id=sg.group_id AND g.user_id=s.user_id
        WHERE sg.source_uid IS NULL OR sg.group_uid IS NULL""")
    execute("""CREATE TABLE reader_upgrade_history (
        user_id TEXT NOT NULL, entry_uid TEXT NOT NULL, acknowledged INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY(user_id,entry_uid))""")
    execute("""CREATE INDEX idx_upgrade_pending ON reader_upgrade_history(user_id,acknowledged)""")
    # Only a verified monitor/run chain or a previously established owner may
    # expose a historical row. No mutable status can attest the old outcome.
    execute("""INSERT INTO reader_upgrade_history(user_id,entry_uid)
        SELECT COALESCE(i.user_id,p.user_id),i.uid FROM scraped_items i
        LEFT JOIN reader_legacy_provenance p ON p.id=i.id
        WHERE i.captured_outcome IS NULL AND (p.user_id IS NOT NULL OR
          (i.user_id IS NOT NULL AND i.ingestion_outcome='unresolved' AND i.read_origin='legacy'))""")
    execute("""UPDATE watchlist_reader_owners SET ready=0 WHERE user_id IN
        (SELECT user_id FROM reader_upgrade_groups UNION SELECT user_id FROM reader_upgrade_history)""")


def blocked(db: WatchlistsDatabase, conn: Any = None) -> bool:
    """Check before owner cutover, monitor runs and standalone feed intake."""
    return bool(
        db.backend.execute(
            """SELECT 1 FROM reader_upgrade_groups WHERE user_id=?
           UNION ALL SELECT 1 FROM reader_upgrade_watchlists WHERE user_id=?
           UNION ALL SELECT 1 FROM reader_upgrade_history WHERE user_id=? AND acknowledged=0 LIMIT 1""",
            (db.user_id, db.user_id, db.user_id),
            connection=conn,
        ).scalar
    )


def require_reviewed(db: WatchlistsDatabase, conn: Any = None) -> None:
    """Point affected readers to the recovery API, including when folders are disabled."""
    if blocked(db, conn):
        raise ReaderConflict("Review historical Watchlist records at /api/v1/watchlists/reader-upgrade")


def inventory(db: WatchlistsDatabase, offset: int = 0, limit: int = 50, conn: Any = None) -> UpgradeInventory:
    """Offer bounded inspection even after acknowledgement. Never reassign rows."""
    execute = partial(db.backend.execute, connection=conn)
    page = (db.user_id, limit, offset)
    groups = execute(
        """SELECT u.source_uid,u.group_uid,s.url AS source_url,g.name AS group_name
        FROM reader_upgrade_groups u
        LEFT JOIN sources s ON s.user_id=u.user_id AND s.uid=u.source_uid
        LEFT JOIN groups g ON g.user_id=u.user_id AND g.uid=u.group_uid
        WHERE u.user_id=? ORDER BY u.source_uid,u.group_uid LIMIT ? OFFSET ?""",
        page,
    ).rows
    watchlists = execute(
        """SELECT u.source_uid,u.watchlist_uid,s.url AS source_url,w.name AS watchlist_name
        FROM reader_upgrade_watchlists u
        LEFT JOIN sources s ON s.user_id=u.user_id AND s.uid=u.source_uid
        LEFT JOIN watchlists w ON w.user_id=u.user_id AND w.uid=u.watchlist_uid AND w.deleted_at IS NULL
        WHERE u.user_id=? ORDER BY u.source_uid,u.watchlist_uid LIMIT ? OFFSET ?""",
        page,
    ).rows
    history = execute(
        """SELECT i.uid,i.created_at,i.title,i.url,i.status,i.reviewed
        FROM reader_upgrade_history h JOIN scraped_items i ON i.uid=h.entry_uid
        WHERE h.user_id=? AND (i.user_id IS NULL OR i.user_id=h.user_id)
        ORDER BY i.created_at DESC,i.uid LIMIT ? OFFSET ?""",
        page,
    ).rows
    links = execute("SELECT COUNT(*) FROM reader_upgrade_groups WHERE user_id=?", (db.user_id,)).scalar
    memberships = execute("SELECT COUNT(*) FROM reader_upgrade_watchlists WHERE user_id=?", (db.user_id,)).scalar
    counts = execute(
        """SELECT COUNT(*) AS total,MIN(acknowledged) AS acknowledged FROM reader_upgrade_history
        WHERE user_id=?""",
        (db.user_id,),
    ).first
    pending = counts["acknowledged"] == 0
    return UpgradeInventory(
        blocked=bool(links or memberships or pending),
        unresolved_watchlists=memberships,
        watchlists=watchlists,
        unresolved_groups=links,
        unresolved_items=counts["total"],
        history_acknowledged=not pending,
        groups=groups,
        history=history,
    )


def reconcile(db: WatchlistsDatabase, decision: GroupDecision | HistoryDecision) -> UpgradeInventory:
    """Resolve only the observed UID pair or acknowledge an unchanged archive count."""
    from .smart_folders import refresh_scope

    with db.transaction() as conn:
        seq = next_reader_sequence(db, conn, require_ready=False)
        execute = partial(db.backend.execute, connection=conn)
        if isinstance(decision, HistoryDecision):
            rows = execute(
                """UPDATE reader_upgrade_history SET acknowledged=1
                        WHERE user_id=? AND acknowledged=0""",
                (db.user_id,),
            )
            if rows.rowcount != decision.count:
                raise ReaderConflict("stale_upgrade_inventory")
        elif decision.watchlist_uid:
            pair = (db.user_id, str(decision.source_uid), str(decision.watchlist_uid))
            if not execute(
                """DELETE FROM reader_upgrade_watchlists WHERE user_id=?
                            AND source_uid=? AND watchlist_uid=?""",
                pair,
            ).rowcount:
                raise ReaderConflict("stale_upgrade_inventory")
            if decision.decision == "bind":
                changed = execute(
                    """UPDATE watchlist_sources SET source_uid=?,watchlist_uid=?
                    WHERE (source_uid IS NULL OR watchlist_uid IS NULL)
                    AND source_id=(SELECT id FROM sources WHERE user_id=? AND uid=?)
                    AND watchlist_id=(SELECT id FROM watchlists WHERE user_id=? AND uid=? AND deleted_at IS NULL)""",
                    (pair[1], pair[2], pair[0], pair[1], pair[0], pair[2]),
                )
                if not changed.rowcount:
                    raise ReaderConflict("stale_upgrade_inventory")
                refresh_scope(db, conn, source_uid=pair[1], seq=seq)
        else:
            pair = (db.user_id, str(decision.source_uid), str(decision.group_uid))
            if not execute(
                """DELETE FROM reader_upgrade_groups WHERE user_id=?
                            AND source_uid=? AND group_uid=?""",
                pair,
            ).rowcount:
                raise ReaderConflict("stale_upgrade_inventory")
            if decision.decision == "bind":
                changed = execute(
                    """UPDATE source_groups SET source_uid=?,group_uid=?
                    WHERE (source_uid IS NULL OR group_uid IS NULL)
                    AND source_id=(SELECT id FROM sources WHERE user_id=? AND uid=?)
                    AND group_id=(SELECT id FROM groups WHERE user_id=? AND uid=?)""",
                    (pair[1], pair[2], pair[0], pair[1], pair[0], pair[2]),
                )
                if not changed.rowcount:
                    raise ReaderConflict("stale_upgrade_inventory")
                refresh_scope(db, conn, source_uid=pair[1], seq=seq)
        return inventory(db, conn=conn)
