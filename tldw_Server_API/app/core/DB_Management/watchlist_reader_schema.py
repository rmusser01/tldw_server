"""Versioned reader identity storage and resumable, owner-specific cutover.

The dirty bit is a coalescing change journal on the original row. An old INSERT
defaults to dirty. A legacy review behind the cursor marks its own row dirty
again in the same transaction. No body or review decision is copied elsewhere.
"""

from __future__ import annotations

import re
from functools import partial
from typing import TYPE_CHECKING, Any

from .backends.base import BackendType, DatabaseBackend

if TYPE_CHECKING:
    from .Watchlists_DB import WatchlistsDatabase


# SQLite cannot add a column with a non-constant default to a populated table.
# Use the same RFC 4122 v4 layout for both existing rows and legacy inserts.
_SQLITE_UUID = """lower(hex(randomblob(4)) || '-' || hex(randomblob(2)) ||
    '-4' || substr(hex(randomblob(2)), 2) || '-' ||
    substr('89ab', 1 + (random() & 3), 1) || substr(hex(randomblob(2)), 2) ||
    '-' || hex(randomblob(6)))"""


def _begin_upgrade(backend: DatabaseBackend, conn: Any, component: str, target: int = 1) -> int | None:
    """Serialize startup before inspecting schema state, including the first install."""
    execute = partial(backend.execute, connection=conn)
    if backend.backend_type == BackendType.POSTGRESQL:
        execute("SELECT pg_advisory_xact_lock(15495, 1)")
    # SQLiteBackend.transaction already acquired BEGIN IMMEDIATE.
    execute("""CREATE TABLE IF NOT EXISTS watchlist_reader_schema (
               component TEXT PRIMARY KEY, version INTEGER NOT NULL
           )""")
    version = execute("SELECT version FROM watchlist_reader_schema WHERE component = ?", (component,)).scalar
    if version == target:
        return None
    if version is not None and version != 1:
        raise RuntimeError("unsupported_reader_schema_version")
    # The marker rolls back together with the DDL on any failure.
    execute(
        """INSERT INTO watchlist_reader_schema (component, version) VALUES (?, ?)
           ON CONFLICT(component) DO UPDATE SET version = excluded.version""",
        (component, target),
    )
    return version or 0


def _add_uid(backend: DatabaseBackend, conn: Any, table: str, *, declared: bool = False) -> None:
    """Issue identities for fixed schema tables, including pre-upgrade writers."""
    execute = partial(backend.execute, connection=conn)
    if not declared:
        default = " DEFAULT gen_random_uuid()::text NOT NULL" if backend.backend_type == BackendType.POSTGRESQL else ""
        execute(f"ALTER TABLE {table} ADD COLUMN uid TEXT{default}")
    if backend.backend_type == BackendType.SQLITE:
        execute(f"UPDATE {table} SET uid = {_SQLITE_UUID} WHERE uid IS NULL")  # nosec B608
        execute(f"""CREATE TRIGGER reader_{table}_uid AFTER INSERT ON {table}
                WHEN NEW.uid IS NULL BEGIN
                    UPDATE {table} SET uid = {_SQLITE_UUID} WHERE id = NEW.id;
                END""")  # nosec B608
    execute(f"CREATE UNIQUE INDEX ux_reader_{table}_uid ON {table}(user_id, uid)")


def ensure_collection_reader_schema(backend: DatabaseBackend) -> None:
    """Install Collections identities independently of the Watchlists backend."""
    with backend.transaction() as conn:
        identities = _begin_upgrade(backend, conn, "collections")
        execute = partial(backend.execute, connection=conn)
        reads = _begin_upgrade(backend, conn, "collection_reads", target=2)
        filing = _begin_upgrade(backend, conn, "article_filing")
        # A fresh base table already has these columns, but still needs the
        # reader triggers and owner-scoped index. Inspect it under the upgrade lock.
        if identities is not None or reads is not None or filing is not None:
            columns = {col["name"] for col in backend.get_table_info("content_items", connection=conn)}
            if identities is not None:
                _add_uid(backend, conn, "content_items", declared="uid" in columns)
            if reads is not None and "read_version" not in columns:
                execute("ALTER TABLE content_items ADD COLUMN read_version BIGINT NOT NULL DEFAULT 0")
            if filing is not None and "filing_version" not in columns:
                # An automated restoration to unread is distinct from explicit unread.
                execute("ALTER TABLE content_items ADD COLUMN filing_version BIGINT")
        ensure_reader_operations(backend, conn)
        if reads is not None:
            # Version one backfilled read_at but left read aliases in the placement column.
            execute("""UPDATE content_items SET status = 'saved',
                       read_at = CASE WHEN LOWER(status) = 'read' THEN COALESCE(read_at, updated_at) ELSE read_at END
                       WHERE LOWER(status) IN ('read', 'unread')""")
        if _begin_upgrade(backend, conn, "reader_article_changes") is not None:
            _track_article_changes(backend, conn)


def _track_article_changes(backend: DatabaseBackend, conn: Any) -> None:
    """Invalidate projected read counts even for changes outside the Watchlists database."""
    execute = partial(backend.execute, connection=conn)
    execute("""CREATE TABLE reader_article_changes(user_id TEXT PRIMARY KEY, version BIGINT NOT NULL)""")
    execute("""INSERT INTO reader_article_changes SELECT DISTINCT user_id,0 FROM content_items""")
    seed = """INSERT INTO reader_article_changes(user_id,version)
              VALUES(NEW.user_id,0) ON CONFLICT DO NOTHING"""
    change = """INSERT INTO reader_article_changes(user_id,version) VALUES(OLD.user_id,1)
                ON CONFLICT(user_id) DO UPDATE SET version=reader_article_changes.version+1"""
    modified = """OLD.user_id IS DISTINCT FROM NEW.user_id OR OLD.uid IS DISTINCT FROM NEW.uid
        OR OLD.url IS DISTINCT FROM NEW.url OR OLD.canonical_url IS DISTINCT FROM NEW.canonical_url
        OR OLD.read_version IS DISTINCT FROM NEW.read_version OR OLD.read_at IS DISTINCT FROM NEW.read_at"""
    for name, operation, statement, condition in (
        ("new", "INSERT", seed, ""),
        ("edit", "UPDATE OF uid,user_id,url,canonical_url,read_version,read_at", change, f"WHEN ({modified})"),
        ("delete", "DELETE", change, ""),
    ):
        if backend.backend_type == BackendType.POSTGRESQL:
            execute(f"""CREATE FUNCTION reader_article_{name}() RETURNS trigger AS $$
                     BEGIN {statement}; RETURN NULL; END; $$ LANGUAGE plpgsql""")
            execute(f"""CREATE TRIGGER reader_article_{name} AFTER {operation} ON content_items
                     FOR EACH ROW {condition} EXECUTE FUNCTION reader_article_{name}()""")
        else:
            execute(f"""CREATE TRIGGER reader_article_{name} AFTER {operation} ON content_items
                     {condition} BEGIN {statement}; END""")


def article_change_version(backend: DatabaseBackend, owner: str, conn: Any, *, lock: bool = False) -> int:
    """Check the projection boundary, locking only after the requested article rows."""
    sql = "SELECT version FROM reader_article_changes WHERE user_id=?"
    if lock and backend.backend_type == BackendType.POSTGRESQL:
        sql += " FOR SHARE"
    return backend.execute(sql, (owner,), connection=conn).scalar or 0


def ensure_reader_operations(backend: DatabaseBackend, conn: Any) -> None:
    """Install the receipt and pending-write journal in each participating store once."""
    if _begin_upgrade(backend, conn, "reader_operations") is None:
        return
    execute = partial(backend.execute, connection=conn)
    execute("""CREATE TABLE IF NOT EXISTS reader_operations (
               user_id TEXT NOT NULL, operation_id TEXT NOT NULL, seq BIGINT NOT NULL,
               command TEXT NOT NULL, result TEXT NOT NULL, PRIMARY KEY (user_id, operation_id))""")
    execute("ALTER TABLE reader_operations ADD COLUMN pending TEXT")
    execute("""CREATE INDEX idx_reader_pending ON reader_operations(user_id, seq)
               WHERE pending IS NOT NULL""")


def _allow_push(backend: DatabaseBackend, conn: Any) -> None:
    """Remove mandatory run provenance without losing custom columns or indexes."""
    execute = partial(backend.execute, connection=conn)
    if backend.backend_type == BackendType.POSTGRESQL:
        execute("""ALTER TABLE scraped_items ALTER COLUMN run_id DROP NOT NULL,
               ALTER COLUMN job_id DROP NOT NULL""")
        return
    ddl = execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='scraped_items'").scalar
    relaxed = re.sub(
        r'(\b(?:job_id|run_id)["\]]?\s+(?:BIG)?INT(?:EGER)?)\s+NOT\s+NULL',
        r"\1",
        ddl,
        flags=re.IGNORECASE,
    )
    # Item ids also identify retained content alerts after the occurrence expires.
    relaxed = re.sub(
        r'(\bid["\]]?\s+INTEGER\s+PRIMARY\s+KEY)\b(?!\s+AUTOINCREMENT)',
        r"\1 AUTOINCREMENT",
        relaxed,
        count=1,
        flags=re.IGNORECASE,
    )
    if relaxed == ddl:
        return
    objects = execute("""SELECT sql FROM sqlite_master WHERE tbl_name = 'scraped_items'
           AND type IN ('index','trigger') AND sql IS NOT NULL""").rows
    # Only replay schema SQL from this database. executescript implicitly commits.
    execute("CREATE TABLE reader_item_upgrade " + relaxed[relaxed.index("(") :])
    execute("INSERT INTO reader_item_upgrade SELECT * FROM scraped_items")
    execute("DROP TABLE scraped_items")
    execute("ALTER TABLE reader_item_upgrade RENAME TO scraped_items")
    for obj in objects:
        execute(obj["sql"])


def _install_capture(backend: DatabaseBackend, conn: Any) -> None:
    """Journal review changes until readiness and bind runs from concurrent old pollers."""
    execute = partial(backend.execute, connection=conn)
    if backend.backend_type == BackendType.POSTGRESQL:
        execute("""CREATE FUNCTION watchlist_capture_insert() RETURNS trigger AS $$
               BEGIN
                 IF NEW.user_id IS NULL THEN
                    IF EXISTS (SELECT 1 FROM scrape_jobs j JOIN watchlist_reader_owners o
                               ON o.user_id = j.user_id WHERE j.id = NEW.job_id AND o.ready = 1) THEN
                        RAISE EXCEPTION 'reader_writer_retry';
                    END IF;
                    NEW.captured_outcome := NEW.status;
                 END IF;
                 RETURN NEW;
               END; $$ LANGUAGE plpgsql""")
        execute("""CREATE TRIGGER reader_capture_insert BEFORE INSERT ON scraped_items
               FOR EACH ROW EXECUTE FUNCTION watchlist_capture_insert()""")
        execute("""CREATE FUNCTION watchlist_capture_review() RETURNS trigger AS $$
               BEGIN
                 IF OLD.ingestion_outcome IS NOT NULL AND
                    OLD.ingestion_outcome IS DISTINCT FROM NEW.ingestion_outcome THEN
                    RAISE EXCEPTION 'immutable_ingestion_outcome';
                 END IF;
                 IF NEW.reviewed <> OLD.reviewed THEN
                    IF EXISTS (SELECT 1 FROM watchlist_reader_owners
                               WHERE user_id = NEW.user_id AND ready = 1) THEN
                       IF NEW.review_writer = OLD.review_writer THEN
                          RAISE EXCEPTION 'reader_writer_retry';
                       END IF;
                    ELSIF NEW.read_version = 0 THEN
                       NEW.reader_dirty := 1;
                    END IF;
                 END IF;
                 RETURN NEW;
               END; $$ LANGUAGE plpgsql""")
        execute("""CREATE TRIGGER reader_capture_review BEFORE UPDATE OF reviewed, ingestion_outcome ON scraped_items
               FOR EACH ROW EXECUTE FUNCTION watchlist_capture_review()""")
        execute("""CREATE FUNCTION watchlist_capture_run() RETURNS trigger AS $$
               BEGIN
                 IF NEW.monitor_uid IS NULL THEN
                    SELECT uid, user_id INTO NEW.monitor_uid, NEW.user_id
                    FROM scrape_jobs WHERE id = NEW.job_id AND created_at <= NEW.started_at;
                    IF NEW.user_id IS NOT NULL THEN
                       INSERT INTO watchlist_reader_owners(user_id, last_seq)
                       VALUES (NEW.user_id, 1)
                       ON CONFLICT(user_id) DO UPDATE SET last_seq = watchlist_reader_owners.last_seq + 1
                       RETURNING last_seq INTO NEW.started_seq;
                    END IF;
                 END IF;
                 RETURN NEW;
               END; $$ LANGUAGE plpgsql""")
        execute("""CREATE TRIGGER reader_capture_run BEFORE INSERT ON scrape_runs
               FOR EACH ROW EXECUTE FUNCTION watchlist_capture_run()""")
    else:
        execute("""CREATE TRIGGER reader_capture_insert AFTER INSERT ON scraped_items
               WHEN NEW.user_id IS NULL BEGIN
                 SELECT RAISE(ABORT, 'reader_writer_retry') WHERE EXISTS (
                     SELECT 1 FROM scrape_jobs j JOIN watchlist_reader_owners o
                     ON o.user_id = j.user_id WHERE j.id = NEW.job_id AND o.ready = 1);
                 UPDATE scraped_items SET captured_outcome = NEW.status WHERE id = NEW.id;
               END""")
        execute("""CREATE TRIGGER reader_fence_review BEFORE UPDATE OF reviewed ON scraped_items
               WHEN NEW.reviewed <> OLD.reviewed AND NEW.review_writer = OLD.review_writer
                    AND EXISTS (SELECT 1 FROM watchlist_reader_owners
                                WHERE user_id = NEW.user_id AND ready = 1)
               BEGIN
                 SELECT RAISE(ABORT, 'reader_writer_retry');
               END""")
        execute("""CREATE TRIGGER reader_immutable_outcome BEFORE UPDATE OF ingestion_outcome ON scraped_items
               WHEN OLD.ingestion_outcome IS NOT NULL AND OLD.ingestion_outcome IS NOT NEW.ingestion_outcome
               BEGIN
                 SELECT RAISE(ABORT, 'immutable_ingestion_outcome');
               END""")
        execute("""CREATE TRIGGER reader_capture_review AFTER UPDATE OF reviewed ON scraped_items
               WHEN NEW.reviewed <> OLD.reviewed AND NEW.read_version = 0 AND
                    NOT EXISTS (SELECT 1 FROM watchlist_reader_owners
                                WHERE user_id = NEW.user_id AND ready = 1)
               BEGIN
                 UPDATE scraped_items SET reader_dirty = 1 WHERE id = NEW.id;
               END""")
        execute("""CREATE TRIGGER reader_capture_run AFTER INSERT ON scrape_runs
               WHEN NEW.monitor_uid IS NULL BEGIN
                 INSERT INTO watchlist_reader_owners(user_id, last_seq)
                 SELECT user_id, 1 FROM scrape_jobs WHERE id = NEW.job_id AND created_at <= NEW.started_at
                 ON CONFLICT(user_id) DO UPDATE SET last_seq = watchlist_reader_owners.last_seq + 1;
                 UPDATE scrape_runs SET (monitor_uid, user_id, started_seq) = (
                     SELECT j.uid, j.user_id, o.last_seq FROM scrape_jobs j
                     JOIN watchlist_reader_owners o ON o.user_id = j.user_id
                     WHERE j.id = NEW.job_id AND j.created_at <= NEW.started_at)
                 WHERE id = NEW.id;
               END""")


def _install_identities(backend: DatabaseBackend, conn: Any) -> None:
    """Build the base identity columns for a pre-reader store."""
    execute = partial(backend.execute, connection=conn)
    _allow_push(backend, conn)
    execute("""CREATE TABLE watchlist_reader_owners (
               user_id TEXT PRIMARY KEY, last_seq BIGINT NOT NULL DEFAULT 0,
               ready INTEGER NOT NULL DEFAULT 0
           )""")
    for column in (
        "user_id TEXT",
        "source_uid TEXT",
        "monitor_uid TEXT",
        "delivery_key TEXT",
        "ingestion_outcome TEXT",
        "arrival_seq BIGINT",
        "is_read BOOLEAN NOT NULL DEFAULT FALSE",
        "read_version BIGINT NOT NULL DEFAULT 0",
        "read_origin TEXT",
        "reader_dirty INTEGER NOT NULL DEFAULT 1",
    ):
        execute(f"ALTER TABLE scraped_items ADD COLUMN {column}")
    for table in ("watchlists", "sources", "groups", "scrape_jobs", "scraped_items"):
        _add_uid(backend, conn, table)
    execute("""CREATE UNIQUE INDEX ux_reader_delivery
           ON scraped_items(user_id, source_uid, delivery_key)""")
    execute("""CREATE UNIQUE INDEX ux_reader_arrival ON scraped_items(user_id, arrival_seq)""")
    execute("""CREATE INDEX idx_reader_dirty ON scraped_items(user_id, id)
           WHERE reader_dirty = 1""")
    execute("ALTER TABLE scrape_runs ADD COLUMN monitor_uid TEXT")
    execute("ALTER TABLE scrape_jobs ADD COLUMN watchlist_uid TEXT")
    execute("""UPDATE scrape_jobs SET watchlist_uid = (SELECT w.uid FROM watchlists w
           WHERE w.id = scrape_jobs.watchlist_id AND w.user_id = scrape_jobs.user_id)""")
    execute("ALTER TABLE source_seen_items ADD COLUMN source_uid TEXT")
    execute("ALTER TABLE source_groups ADD COLUMN source_uid TEXT")
    execute("ALTER TABLE source_groups ADD COLUMN group_uid TEXT")
    execute("ALTER TABLE watchlist_sources ADD COLUMN source_uid TEXT")
    execute("ALTER TABLE watchlist_sources ADD COLUMN watchlist_uid TEXT")
    execute("""UPDATE watchlist_sources SET (source_uid, watchlist_uid) = (
            SELECT s.uid, w.uid FROM sources s JOIN watchlists w ON w.user_id = s.user_id
            WHERE s.id = watchlist_sources.source_id AND w.id = watchlist_sources.watchlist_id
            AND s.updated_at <= watchlist_sources.created_at
            AND w.created_at <= watchlist_sources.created_at)""")


def _retire_unverified_links(backend: DatabaseBackend, conn: Any) -> None:
    """Upgrade the first reader schema, retaining original rows for inspection."""
    execute = partial(backend.execute, connection=conn)
    for view in (
        "reader_items",
        "reader_active_runs",
        "reader_legacy_provenance",
        "reader_source_groups",
        "reader_watchlist_sources",
    ):
        execute(f"DROP VIEW IF EXISTS {view}")
    for name in ("reader_seen", "reader_group_source", "reader_watchlist_source"):
        execute(f"DROP INDEX IF EXISTS ux_{name}")
    for trigger in ("capture_run", "capture_insert", "immutable_outcome", "capture_review", "fence_review"):
        table = "scrape_runs" if trigger == "capture_run" else "scraped_items"
        target = f" ON {table}" if backend.backend_type == BackendType.POSTGRESQL else ""
        execute(f"DROP TRIGGER IF EXISTS reader_{trigger}{target}")
    if backend.backend_type == BackendType.POSTGRESQL:
        for function in ("capture_review", "capture_run", "capture_insert"):
            execute(f"DROP FUNCTION IF EXISTS watchlist_{function}()")
    # Version 1 inferred these links from bare integer pairs and mutable status.
    execute("UPDATE source_groups SET group_uid = NULL")
    execute("UPDATE source_seen_items SET source_uid = NULL")
    execute("""UPDATE scraped_items SET source_uid = NULL, ingestion_outcome = 'unresolved'
               WHERE read_origin = 'legacy'""")
    execute("""UPDATE watchlist_sources SET source_uid = NULL WHERE EXISTS (
               SELECT 1 FROM sources s WHERE s.id = watchlist_sources.source_id
               AND s.updated_at > watchlist_sources.created_at)""")


def ensure_reader_schema(backend: DatabaseBackend) -> None:
    """Upgrade the existing Watchlists store once, without admitting reader writes."""
    from .watchlist_upgrade import install_inventory

    with backend.transaction() as conn:
        previous = _begin_upgrade(backend, conn, "watchlists", target=2)
        if previous is None:
            install_inventory(backend, conn)
            return
        execute = partial(backend.execute, connection=conn)
        if previous == 0:
            _install_identities(backend, conn)
        else:
            _retire_unverified_links(backend, conn)
        execute("""CREATE TABLE IF NOT EXISTS reader_invalidations (
                   user_id TEXT NOT NULL, target_uid TEXT NOT NULL, invalidated_seq BIGINT NOT NULL,
                   PRIMARY KEY (user_id, target_uid)
               )""")
        for table, columns in (
            ("reader_invalidations", ("source_id BIGINT",)),
            ("scraped_items", ("captured_outcome TEXT", "review_writer BIGINT NOT NULL DEFAULT 0")),
            ("scrape_runs", ("user_id TEXT", "started_seq BIGINT NOT NULL DEFAULT 0")),
        ):
            existing = {col["name"] for col in backend.get_table_info(table, connection=conn)}
            for column in columns:
                if column.split()[0] not in existing:
                    execute(f"ALTER TABLE {table} ADD COLUMN {column}")
        execute("""UPDATE scrape_runs SET (monitor_uid, user_id) = (SELECT j.uid, j.user_id FROM scrape_jobs j
               WHERE j.id = scrape_runs.job_id AND j.created_at <= scrape_runs.started_at
                 AND (scrape_runs.monitor_uid IS NULL OR j.uid = scrape_runs.monitor_uid))
               WHERE user_id IS NULL""")
        execute("""CREATE VIEW reader_active_runs AS
                   SELECT r.* FROM scrape_runs r
                   JOIN scrape_jobs j ON j.id = r.job_id AND j.uid = r.monitor_uid AND j.user_id = r.user_id
                   WHERE r.status <> 'cancelled' AND r.started_seq > 0
                   AND NOT EXISTS (SELECT 1 FROM reader_invalidations x WHERE x.user_id = r.user_id
                                   AND x.target_uid = r.monitor_uid AND x.invalidated_seq >= r.started_seq)""")
        _install_capture(backend, conn)
        # Pre-upgrade pairs cannot establish endpoint or group identity. Keep
        # the integer pairs intact for inspection, without making them live.
        # A pre-reader GUID suppresses automatic filing only for an unchanged endpoint.
        # Never use a seen key to assign the provenance of an old article.
        execute("""UPDATE source_seen_items SET source_uid=(
            SELECT s.uid FROM sources s WHERE s.id=source_seen_items.source_id
            AND s.created_at<=source_seen_items.first_seen_at AND s.updated_at<=source_seen_items.first_seen_at
            AND NOT EXISTS(SELECT 1 FROM reader_invalidations x WHERE x.user_id=s.user_id AND x.source_id=s.id))
            WHERE source_uid IS NULL""")
        execute("CREATE UNIQUE INDEX ux_reader_seen ON source_seen_items(source_id, source_uid, item_key)")
        execute(
            "CREATE UNIQUE INDEX ux_reader_watchlist_source ON watchlist_sources(watchlist_id, watchlist_uid, source_uid)"
        )
        execute("CREATE UNIQUE INDEX ux_reader_group_source ON source_groups(group_id, group_uid, source_uid)")
        execute("""CREATE VIEW reader_source_groups AS
               SELECT sg.*, s.user_id FROM source_groups sg
               JOIN sources s ON s.id = sg.source_id AND s.uid = sg.source_uid
               JOIN groups g ON g.id = sg.group_id AND g.uid = sg.group_uid AND g.user_id = s.user_id""")
        execute("""CREATE VIEW reader_watchlist_sources AS
               SELECT ws.* FROM watchlist_sources ws
               JOIN sources s ON s.id = ws.source_id AND s.uid = ws.source_uid
               JOIN watchlists w ON w.id = ws.watchlist_id AND w.uid = ws.watchlist_uid
                  AND w.user_id = s.user_id""")
        # An old status is editable and old source IDs alone cannot prove the
        # endpoint. A run/media link corroborates historical provenance only
        # when the source was not edited since the run. Keep uncertain rows.
        execute("""CREATE VIEW reader_legacy_provenance AS
               SELECT i.id, j.user_id, j.uid AS job_uid, s.uid AS feed_uid
               FROM scraped_items i
               JOIN scrape_runs r ON r.id = i.run_id AND r.job_id = i.job_id
               JOIN scrape_jobs j ON j.id = r.job_id AND j.uid = r.monitor_uid AND j.user_id = r.user_id
               LEFT JOIN sources s ON s.id = i.source_id AND s.user_id = j.user_id
                   AND s.created_at <= r.started_at AND r.started_at <= i.created_at
                   AND NOT EXISTS (SELECT 1 FROM reader_invalidations x WHERE x.user_id = j.user_id
                                   AND x.target_uid IN (s.uid, j.uid) AND x.invalidated_seq >= r.started_seq)
                   AND ((i.captured_outcome IS NOT NULL AND r.started_seq > 0 AND r.status <> 'cancelled')
                        OR (s.updated_at <= r.started_at AND EXISTS (
                            SELECT 1 FROM scrape_run_items m WHERE m.run_id = r.id
                            AND m.source_id = s.id AND m.media_id = i.media_id)))
               WHERE i.user_id IS NULL AND i.reader_dirty = 1""")

        execute("""CREATE VIEW reader_items AS
               SELECT i.*, s.user_id AS owner_id, w.id AS owner_watchlist_id
               FROM scraped_items i
               JOIN sources s ON s.id = i.source_id
               LEFT JOIN scrape_jobs j ON j.id = i.job_id AND j.user_id = s.user_id
               LEFT JOIN watchlists w ON w.id = j.watchlist_id AND w.uid = j.watchlist_uid
                  AND w.user_id = s.user_id AND w.deleted_at IS NULL
               LEFT JOIN scrape_runs r ON r.id = i.run_id AND r.job_id = j.id
                  AND r.monitor_uid = j.uid AND r.user_id = j.user_id
               WHERE (
                  i.user_id = s.user_id AND i.source_uid = s.uid
                  AND ((i.job_id IS NULL AND i.run_id IS NULL AND i.monitor_uid IS NULL)
                       OR (j.uid = i.monitor_uid AND r.id IS NOT NULL))
               ) OR (
                  i.user_id IS NULL AND i.reader_dirty = 1 AND r.id IS NOT NULL
                  AND EXISTS (SELECT 1 FROM reader_legacy_provenance p
                              WHERE p.id = i.id AND p.user_id = s.user_id AND p.feed_uid = s.uid)
                  AND NOT EXISTS (SELECT 1 FROM watchlist_reader_owners o
                                  WHERE o.user_id = s.user_id AND o.ready = 1)
               )""")
        install_inventory(backend, conn)


def install_folder_exceptions(backend: DatabaseBackend, conn: Any) -> bool:
    """Keep only identity and the last change boundary after an exception is removed."""
    if _begin_upgrade(backend, conn, "folder_exceptions") is None:
        return False
    execute = partial(backend.execute, connection=conn)
    execute("""CREATE TABLE smart_folder_exceptions (
            user_id TEXT NOT NULL, folder_uid TEXT NOT NULL, target_uid TEXT NOT NULL,
            source_uid TEXT NOT NULL, entry_uid TEXT, kind TEXT, changed_seq BIGINT NOT NULL,
            PRIMARY KEY(user_id,folder_uid,target_uid),
            CHECK ((entry_uid IS NULL AND target_uid=source_uid AND (kind IS NULL OR kind='exclude_source'))
                OR (entry_uid IS NOT NULL AND target_uid=entry_uid AND
                    (kind IS NULL OR kind IN ('include_entry','exclude_entry')))),
            FOREIGN KEY(user_id,folder_uid) REFERENCES smart_folders(user_id,uid) ON DELETE CASCADE,
            FOREIGN KEY(user_id,source_uid) REFERENCES sources(user_id,uid) ON DELETE CASCADE,
            FOREIGN KEY(user_id,entry_uid) REFERENCES scraped_items(user_id,uid) ON DELETE CASCADE)""")
    execute("CREATE INDEX idx_exception_entry ON smart_folder_exceptions(user_id,entry_uid)")
    execute("CREATE INDEX idx_exception_source ON smart_folder_exceptions(user_id,source_uid)")
    execute("""CREATE TABLE smart_folder_rechecks (
            user_id TEXT NOT NULL, folder_uid TEXT NOT NULL, entry_uid TEXT NOT NULL,
            PRIMARY KEY(user_id,folder_uid,entry_uid),
            FOREIGN KEY(user_id,folder_uid) REFERENCES smart_folders(user_id,uid) ON DELETE CASCADE,
            FOREIGN KEY(user_id,entry_uid) REFERENCES scraped_items(user_id,uid) ON DELETE CASCADE)""")
    execute("CREATE INDEX idx_recheck_entry ON smart_folder_rechecks(user_id,entry_uid)")
    execute("ALTER TABLE smart_folder_results ADD COLUMN exception_seq BIGINT NOT NULL DEFAULT 0")
    execute("ALTER TABLE smart_folder_results ADD COLUMN manual_include INTEGER NOT NULL DEFAULT 0")
    return True


def ensure_smart_folder_schema(backend: DatabaseBackend) -> None:
    """Install immutable saves, current selectors and uninterrupted eligibility periods."""
    from .smart_folders import install_scans

    with backend.transaction() as conn:
        if _begin_upgrade(backend, conn, "smart_folders") is None:
            install_scans(backend, conn)
            return
        execute = partial(backend.execute, connection=conn)
        execute("""CREATE TABLE smart_folders (
                user_id TEXT NOT NULL, uid TEXT NOT NULL, revision BIGINT NOT NULL,
                active_revision BIGINT, scope_version BIGINT NOT NULL,
                PRIMARY KEY (user_id, uid))""")
        execute("""CREATE TABLE smart_folder_revisions (
                user_id TEXT NOT NULL, folder_uid TEXT NOT NULL, revision BIGINT NOT NULL,
                saved_seq BIGINT NOT NULL, definition TEXT NOT NULL,
                PRIMARY KEY (user_id, folder_uid, revision),
                FOREIGN KEY (user_id, folder_uid) REFERENCES smart_folders(user_id, uid) ON DELETE CASCADE)""")
        execute("""CREATE TABLE smart_folder_selectors (
                user_id TEXT NOT NULL, folder_uid TEXT NOT NULL, kind TEXT NOT NULL, target_uid TEXT NOT NULL,
                PRIMARY KEY (user_id, folder_uid, kind, target_uid),
                FOREIGN KEY (user_id, folder_uid) REFERENCES smart_folders(user_id, uid) ON DELETE CASCADE)""")
        execute("""CREATE INDEX idx_folder_selector_target
                ON smart_folder_selectors(user_id, kind, target_uid, folder_uid)""")
        execute("""CREATE TABLE smart_folder_scope (
                user_id TEXT NOT NULL, folder_uid TEXT NOT NULL, source_uid TEXT NOT NULL,
                period BIGINT NOT NULL, entered_seq BIGINT NOT NULL, left_seq BIGINT,
                PRIMARY KEY (user_id, folder_uid, source_uid),
                FOREIGN KEY (user_id, folder_uid) REFERENCES smart_folders(user_id, uid) ON DELETE CASCADE)""")
        execute("""CREATE INDEX idx_folder_scope_source ON smart_folder_scope(user_id, source_uid, folder_uid)
                WHERE left_seq IS NULL""")
        install_scans(backend, conn)


def reader_ready(db: WatchlistsDatabase, *, connection: Any = None) -> bool:
    """Return true only after this owner's complete capture and atomic cutover."""
    return bool(
        db.backend.execute(
            "SELECT ready FROM watchlist_reader_owners WHERE user_id = ?",
            (db.user_id,),
            connection=connection,
        ).scalar
    )


def folder_reader_ready(db: WatchlistsDatabase, *, connection: Any = None) -> bool:
    """Require reader cutover and completion of any inherited WebSub history."""
    return bool(
        db.backend.execute(
            """SELECT 1 FROM watchlist_reader_owners o WHERE o.user_id=? AND o.ready=1
               AND NOT EXISTS (SELECT 1 FROM reader_delivery_migration m
                               WHERE m.user_id=o.user_id AND m.complete=0)""",
            (db.user_id,),
            connection=connection,
        ).scalar
    )


def next_reader_sequence(db: WatchlistsDatabase, connection: Any, *, require_ready: bool = True) -> int:
    """Allocate a monotonic sequence number within the caller's write transaction."""
    if not require_ready:
        db.backend.execute(
            "INSERT INTO watchlist_reader_owners(user_id) VALUES (?) ON CONFLICT DO NOTHING",
            (db.user_id,),
            connection=connection,
        )
    result = db.backend.execute(
        """UPDATE watchlist_reader_owners SET last_seq = last_seq + 1
           WHERE user_id = ? AND ready >= ? RETURNING last_seq""",
        (db.user_id, int(require_ready)),
        connection=connection,
    ).scalar
    if result is None:
        raise RuntimeError("reader_not_ready")
    return int(result)


def invalidate_reader_identity(
    db: WatchlistsDatabase, connection: Any, uid: str, *, source_id: int | None = None, seq: int | None = None
) -> None:
    """Fence older work at the caller's locked mutation boundary, allocating one if needed."""
    from .folder_grants import GrantStore

    if seq is None:
        seq = next_reader_sequence(db, connection, require_ready=False)
    GrantStore(db, connection).revoke_selector(uid)
    db.backend.execute(
        """INSERT INTO reader_invalidations(user_id, target_uid, invalidated_seq, source_id)
           VALUES (?, ?, ?, ?) ON CONFLICT (user_id, target_uid) DO UPDATE SET
           invalidated_seq = excluded.invalidated_seq""",
        (db.user_id, uid, seq, source_id),
        connection=connection,
    )


def backfill_reader(db: WatchlistsDatabase, *, limit: int) -> int:
    """Drain one owner batch. Return zero when a locked final check confirms readiness."""
    if limit <= 0:
        raise ValueError("reader_batch_limit_must_be_positive")
    with db.transaction() as conn:
        execute = partial(db.backend.execute, connection=conn)
        # A per-owner row lock serializes batches and sequence allocation.
        ready = execute(
            """INSERT INTO watchlist_reader_owners(user_id) VALUES (?)
               ON CONFLICT(user_id) DO UPDATE SET user_id = excluded.user_id RETURNING ready""",
            (db.user_id,),
        ).scalar
        if ready:
            return 0
        sql = """
            SELECT i.id, i.uid, i.captured_outcome, i.arrival_seq, p.job_uid, p.feed_uid
            FROM scraped_items i
            LEFT JOIN reader_legacy_provenance p ON p.id = i.id AND p.user_id = ?
            WHERE i.reader_dirty = 1 AND (i.user_id = ? OR p.id IS NOT NULL)
            ORDER BY i.id LIMIT ?
        """
        params = (db.user_id, db.user_id, limit)
        postgres = db.backend.backend_type == BackendType.POSTGRESQL
        if postgres:
            sql += " FOR UPDATE OF i"
        batch = execute(sql, params).rows
        if not batch and postgres:
            # Fence old writers only for the final high-water check, never a full scan.
            execute("LOCK TABLE scraped_items IN SHARE ROW EXCLUSIVE MODE")
            batch = execute(sql, params).rows
        if not batch:
            from .watchlist_upgrade import blocked

            if blocked(db, conn):
                return 0
            execute("UPDATE watchlist_reader_owners SET ready = 1 WHERE user_id = ?", (db.user_id,))
            return 0
        for row in batch:
            seq = row["arrival_seq"] or next_reader_sequence(db, conn, require_ready=False)
            outcome = row["captured_outcome"]
            if not row["feed_uid"] or outcome not in {"ingested", "filtered", "duplicate", "error"}:
                outcome = "unresolved"
            execute(
                """UPDATE scraped_items SET user_id = ?,
                       source_uid = COALESCE(source_uid, ?), monitor_uid = COALESCE(monitor_uid, ?),
                       arrival_seq = ?, ingestion_outcome = COALESCE(ingestion_outcome, ?),
                       delivery_key = COALESCE(delivery_key, ?),
                       is_read = CASE WHEN read_version = 0 THEN reviewed <> 0 ELSE is_read END,
                       read_origin = CASE WHEN read_version = 0 THEN 'legacy' ELSE read_origin END,
                       reader_dirty = 0
                   WHERE id = ? AND uid = ? AND (user_id IS NULL OR user_id = ?)""",
                (
                    db.user_id,
                    row["feed_uid"],
                    row["job_uid"],
                    seq,
                    outcome,
                    "legacy:" + row["uid"],
                    row["id"],
                    row["uid"],
                    db.user_id,
                ),
            )
        return len(batch)
