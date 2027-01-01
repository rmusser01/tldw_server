"""Owner-scoped Smart Folder snapshots and live source eligibility."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from loguru import logger

from .backends.base import BackendType, DatabaseBackend
from .watchlist_reader_schema import _begin_upgrade, install_folder_exceptions, next_reader_sequence

if TYPE_CHECKING:
    from ...api.v1.schemas.smart_folders import Folder, ScanRequest, Scope
    from .Watchlists_DB import WatchlistsDatabase


class FolderConflict(ValueError):
    """An interactive edit belongs to a superseded version."""


class CandidateChanged(FolderConflict):
    """A membership page may be retried from its checkpoint with fresh candidate references."""


# The staged pending column is an integer. Preserve 0 (decided) and 1 (unknown)
# from existing scans, and retain a confirmed provider failure until that row
# is re-evaluated or expires. Count unresolved rows, never the sum of codes.
PROVIDER_PENDING = 2


@dataclass(frozen=True)
class Eligibility:
    """A source first became continuously eligible after the indicated sequence."""

    period: int
    entered_seq: int


@dataclass(frozen=True)
class GroupPlan:
    """Transient proposed assignments with the ordered, exact grouping inputs that produced them."""

    threshold: float
    model: str | None
    inputs: list[tuple[Any, ...]]
    clusters: list[list[UUID]]
    indexed: set[UUID]

    @staticmethod
    def evidence(groups: dict[UUID, dict[str, Any]]) -> list[tuple[Any, ...]]:
        """Decisions may change independently, but every head, vector and model must still agree."""
        return [
            (uid, row["scan_uid"], row["entry_uid"], row["model_key"], row["vector_json"])
            for uid, row in groups.items()
        ]


class GroupingRequired(Exception):
    """Roll back provisional heads before doing any local index work."""

    def __init__(self, groups: dict[UUID, dict[str, Any]], current: str | None, threshold: float) -> None:
        super().__init__("folder_grouping_required")
        self.groups = groups
        self.current = current
        self.threshold = threshold

    def prepare(self) -> GroupPlan:
        """Search only the detached, owner-scoped representatives."""
        return ScanStore._plan(self.groups, self.current, self.threshold)


def _selectors(scope: Scope) -> list[tuple[str, str]]:
    """Use a distinct wildcard row so an empty selection has no paths."""
    if scope.mode == "all":
        return [("all", "")]
    return [
        *(("source", str(uid)) for uid in scope.source_uids),
        *(("group", str(uid)) for uid in scope.group_uids),
        *(("watchlist", str(uid)) for uid in scope.watchlist_uids),
    ]


# Choices come from a validated draft or the current selector index. Neither
# monitor membership nor the job responsible for collecting an entry is a path.
_RESOLVED = """
    SELECT c.folder_uid, s.uid AS source_uid FROM choices c
    JOIN sources s ON s.user_id = c.user_id
      AND (c.kind = 'all' OR (c.kind = 'source' AND s.uid = c.target_uid))
    WHERE s.uid = COALESCE(?, s.uid)
    UNION
    SELECT c.folder_uid, g.source_uid FROM choices c
    JOIN reader_source_groups g ON g.user_id = c.user_id AND g.group_uid = c.target_uid
    WHERE c.kind = 'group' AND g.source_uid = COALESCE(?, g.source_uid)
    UNION
    SELECT c.folder_uid, a.source_uid FROM choices c
    JOIN watchlists w ON w.user_id = c.user_id AND w.uid = c.target_uid AND w.deleted_at IS NULL
    JOIN reader_watchlist_sources a ON a.watchlist_id = w.id AND a.watchlist_uid = w.uid
    WHERE c.kind = 'watchlist' AND a.source_uid = COALESCE(?, a.source_uid)
"""


def resolve_scope(
    db: WatchlistsDatabase, scope: Scope, *, connection: Any = None, require_owned: bool = False
) -> set[UUID]:
    """Resolve a draft against current owner-verified paths without saving anything."""
    selectors = _selectors(scope)
    if not selectors:
        return set()
    execute = partial(db.backend.execute, connection=connection)
    sources: set[UUID] = set()
    # Two parameters per selector plus owner and three optional limits.
    for start in range(0, len(selectors), 400):
        batch = selectors[start : start + 400]
        values = ",".join("(?, ?)" for _ in batch)
        query = f"""WITH draft(kind, target_uid) AS (VALUES {values}),
                    choices AS (SELECT CAST(? AS TEXT) AS user_id, '' AS folder_uid, kind, target_uid FROM draft) """  # nosec B608
        params = tuple(part for pair in batch for part in pair) + (db.user_id,)
        if require_owned and execute(query + _MISSING_SELECTOR, params).scalar:
            raise KeyError("folder_selector_not_found")
        sources.update(UUID(row["source_uid"]) for row in execute(query + _RESOLVED, (*params, None, None, None)).rows)
    return sources


_MISSING_SELECTOR = """SELECT 1 FROM choices c WHERE ((c.kind = 'source' AND NOT EXISTS (
                       SELECT 1 FROM sources s WHERE s.user_id = c.user_id AND s.uid = c.target_uid))
                     OR (c.kind = 'group' AND NOT EXISTS (
                       SELECT 1 FROM groups g WHERE g.user_id = c.user_id AND g.uid = c.target_uid))
                     OR (c.kind = 'watchlist' AND NOT EXISTS (
                       SELECT 1 FROM watchlists w WHERE w.user_id = c.user_id AND w.uid = c.target_uid
                       AND w.deleted_at IS NULL))) LIMIT 1"""


def eligibility(db: WatchlistsDatabase, uid: UUID, *, connection: Any = None) -> dict[UUID, Eligibility]:
    """Load current periods. An absent source cannot authorize any work."""
    rows = db.backend.execute(
        """SELECT source_uid, period, entered_seq FROM smart_folder_scope
           WHERE user_id = ? AND folder_uid = ? AND left_seq IS NULL""",
        (db.user_id, str(uid)),
        connection=connection,
    ).rows
    return {UUID(row["source_uid"]): Eligibility(row["period"], row["entered_seq"]) for row in rows}


def refresh_scope(
    db: WatchlistsDatabase,
    connection: Any,
    *,
    source_uid: str | None = None,
    folder_uid: str | None = None,
    seq: int | None = None,
) -> None:
    """Fence departed sources before commit, even when no scan observes the gap.

    A group replacement calls this once after all its links have changed. Diff
    the union so another path to the same source preserves the original period.
    """
    if seq is None:
        seq = next_reader_sequence(db, connection, require_ready=False)
    execute = partial(db.backend.execute, connection=connection)
    if not execute("SELECT 1 FROM smart_folders WHERE user_id = ? LIMIT 1", (db.user_id,)).scalar:
        return
    # _RESOLVED is constant SQL. Owner, folder and source identifiers are bound.
    changes = execute(
        f"""WITH choices AS (
               SELECT * FROM smart_folder_selectors
               WHERE user_id = ? AND folder_uid = COALESCE(?, folder_uid)
           ), desired AS ({_RESOLVED}),
           existing AS (
               SELECT folder_uid, source_uid FROM smart_folder_scope WHERE user_id = ? AND left_seq IS NULL
               AND folder_uid = COALESCE(?, folder_uid) AND source_uid = COALESCE(?, source_uid)
           )
           SELECT d.*, 1 AS joined FROM desired d LEFT JOIN existing e USING (folder_uid, source_uid)
           WHERE e.source_uid IS NULL
           UNION ALL
           SELECT e.*, 0 AS joined FROM existing e LEFT JOIN desired d USING (folder_uid, source_uid)
           WHERE d.source_uid IS NULL""",  # nosec B608
        (db.user_id, folder_uid, source_uid, source_uid, source_uid, db.user_id, folder_uid, source_uid),
    ).rows
    if not changes:
        return
    many = partial(db.backend.execute_many, connection=connection)
    joined = [(db.user_id, r["folder_uid"], r["source_uid"], seq) for r in changes if r["joined"]]
    departed = [(seq, db.user_id, r["folder_uid"], r["source_uid"]) for r in changes if not r["joined"]]
    if departed:
        many(
            """UPDATE smart_folder_scope SET left_seq = ?
               WHERE user_id = ? AND folder_uid = ? AND source_uid = ?""",
            departed,
        )
    if joined:
        many(
            """INSERT INTO smart_folder_scope(user_id, folder_uid, source_uid, entered_seq, period)
               VALUES (?, ?, ?, ?, 1)
               ON CONFLICT (user_id, folder_uid, source_uid) DO UPDATE SET
               period = smart_folder_scope.period + 1, entered_seq = excluded.entered_seq, left_seq = NULL""",
            joined,
        )
    many(
        "UPDATE smart_folders SET scope_version = ? WHERE user_id = ? AND uid = ?",
        [(seq, db.user_id, uid) for uid in {r["folder_uid"] for r in changes}],
    )
    # FolderService.save owns the single rebuild for an authored scope edit.
    if folder_uid is None:
        from .smart_folder_jobs import ScanOperations

        operations = ScanOperations(db, connection)
        for changed in {r["folder_uid"] for r in changes}:
            operations.rebuild(UUID(changed))


def get_folder(db: WatchlistsDatabase, uid: UUID, *, connection: Any = None, revision: int | None = None) -> Folder:
    """Return a specific immutable save or the head with its live publication state."""
    from ...api.v1.schemas.smart_folders import Folder

    row = db.backend.execute(
        """SELECT r.definition, f.active_revision, f.scope_version FROM smart_folders f
           JOIN smart_folder_revisions r ON r.user_id = f.user_id AND r.folder_uid = f.uid
           AND r.revision = COALESCE(?, f.revision) WHERE f.user_id = ? AND f.uid = ?""",
        (revision, db.user_id, str(uid)),
        connection=connection,
    ).first
    if not row:
        raise KeyError("folder_not_found")
    folder: Folder = Folder.model_validate_json(row["definition"])
    if revision is None:
        folder = folder.model_copy(
            update={"active_revision": row["active_revision"], "scope_version": row["scope_version"]}
        )
    return folder


def store_folder(db: WatchlistsDatabase, connection: Any, folder: Folder, seq: int, *, scope_changed: bool) -> None:
    """Append a save under the owner lock, refreshing the selector index only on edits to scope."""
    execute = partial(db.backend.execute, connection=connection)
    key = (db.user_id, str(folder.uid))
    if folder.revision == 1:
        execute(
            "INSERT INTO smart_folders(user_id, uid, revision, scope_version) VALUES (?, ?, 1, ?)",
            (*key, seq),
        )
    else:
        result = execute(
            """UPDATE smart_folders SET revision = ?, scope_version = ?
               WHERE user_id = ? AND uid = ? AND revision = ?""",
            (folder.revision, folder.scope_version, *key, folder.revision - 1),
        )
        if not result.rowcount:
            raise FolderConflict("folder_revision_conflict")
    execute(
        """INSERT INTO smart_folder_revisions(user_id, folder_uid, revision, saved_seq, definition,
           rule_revision, filing_from_seq) VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (*key, folder.revision, seq, folder.model_dump_json(), folder.rule_revision, folder.filing_from_seq),
    )
    if scope_changed:
        execute("DELETE FROM smart_folder_selectors WHERE user_id = ? AND folder_uid = ?", key)
        selectors = _selectors(folder.scope)
        if selectors:
            db.backend.execute_many(
                "INSERT INTO smart_folder_selectors(user_id, folder_uid, kind, target_uid) VALUES (?, ?, ?, ?)",
                [(*key, kind, target) for kind, target in selectors],
                connection=connection,
            )
            choices = "WITH choices AS (SELECT * FROM smart_folder_selectors WHERE user_id=? AND folder_uid=?) "
            missing = execute(choices + _MISSING_SELECTOR, key).scalar
            if missing:
                raise KeyError("folder_selector_not_found")
        refresh_scope(db, connection, folder_uid=str(folder.uid), seq=seq)


class ExceptionStore:
    """Resolve stable targets and retire affected matches under the owner lock."""

    def __init__(self, db: WatchlistsDatabase, conn: Any, uid: UUID) -> None:
        self.db = db
        self.execute = partial(db.backend.execute, connection=conn)
        self.key = (db.user_id, str(uid))

    def current(self, target: UUID) -> dict[str, Any] | None:
        """A dormant correction can still be removed by its original owner."""
        return self.execute(
            """SELECT source_uid,entry_uid,kind FROM smart_folder_exceptions
               WHERE user_id=? AND folder_uid=? AND target_uid=? AND kind IS NOT NULL""",
            (*self.key, str(target)),
        ).first

    def target(self, target: UUID, *, source: bool) -> dict[str, Any] | None:
        """Require an uninterrupted scope path and the retained original identity."""
        from .Watchlists_DB import _READER_ELIGIBLE

        if source:
            return self.execute(
                """SELECT s.source_uid,NULL AS entry_uid FROM smart_folder_scope s
                   JOIN sources i ON i.user_id=s.user_id AND i.uid=s.source_uid
                   WHERE s.user_id=? AND s.folder_uid=? AND s.source_uid=? AND s.left_seq IS NULL""",
                (*self.key, str(target)),
            ).first
        return self.execute(
            f"""SELECT si.source_uid,si.uid AS entry_uid,si.arrival_seq,si.created_at
                FROM reader_items si JOIN smart_folder_scope s
                  ON s.user_id=si.owner_id AND s.source_uid=si.source_uid AND s.left_seq IS NULL
                WHERE s.user_id=? AND s.folder_uid=? AND si.uid=? AND si.arrival_seq IS NOT NULL
                  AND {_READER_ELIGIBLE}""",  # nosec B608
            (*self.key, str(target)),
        ).first

    def page(self, limit: int, offset: int, after: str) -> list[dict[str, Any]]:
        """Resolve live labels only through the owner's current scope and reader projection."""
        from .Watchlists_DB import _READER_ELIGIBLE

        return self.execute(
            f"""SELECT x.target_uid,x.source_uid,x.kind,s.name AS source_name,si.title,si.created_at,si.arrival_seq,
                       CASE WHEN s.uid IS NULL OR (x.entry_uid IS NOT NULL AND si.uid IS NULL) THEN 'unavailable'
                            WHEN x.entry_uid IS NOT NULL AND excluded.target_uid IS NOT NULL THEN 'source_excluded'
                       END AS dormant_reason
                FROM smart_folder_exceptions x
                LEFT JOIN smart_folder_exceptions excluded ON excluded.user_id=x.user_id AND excluded.folder_uid=x.folder_uid
                   AND excluded.target_uid=x.source_uid AND excluded.kind='exclude_source'
                LEFT JOIN smart_folder_scope p ON p.user_id=x.user_id AND p.folder_uid=x.folder_uid
                   AND p.source_uid=x.source_uid AND p.left_seq IS NULL
                LEFT JOIN sources s ON s.user_id=p.user_id AND s.uid=p.source_uid
                LEFT JOIN reader_items si ON si.owner_id=p.user_id AND si.source_uid=p.source_uid
                   AND si.uid=x.entry_uid AND si.arrival_seq IS NOT NULL AND {_READER_ELIGIBLE}
                WHERE x.user_id=? AND x.folder_uid=? AND x.kind IS NOT NULL AND x.target_uid>?
                ORDER BY x.target_uid LIMIT ? OFFSET ?""",  # nosec B608
            (*self.key, after, limit, offset),
        ).rows

    def change(self, target: UUID, row: dict[str, Any], kind: str | None, seq: int, *, recheck: bool) -> None:
        """Retire previous authority immediately, including across removal and restoration."""
        from .Watchlists_DB import _READER_ELIGIBLE

        self.execute(
            """INSERT INTO smart_folder_exceptions(user_id,folder_uid,target_uid,source_uid,entry_uid,kind,changed_seq)
               VALUES(?,?,?,?,?,?,?) ON CONFLICT(user_id,folder_uid,target_uid)
               DO UPDATE SET kind=excluded.kind,changed_seq=excluded.changed_seq""",
            (*self.key, str(target), row["source_uid"], row["entry_uid"], kind, seq),
        )
        key = (*self.key, str(target))
        if kind == "include_entry":
            # An existing match can remain readable until its new evidence
            # publishes, including during pause. Its prior handoff cannot.
            self.execute(
                """UPDATE smart_folder_results SET is_history=1,exception_seq=?
                   WHERE user_id=? AND folder_uid=? AND entry_uid=? AND live=1""",
                (seq, *key),
            )
        elif row["entry_uid"]:
            self.execute(
                "DELETE FROM smart_folder_results WHERE user_id=? AND folder_uid=? AND entry_uid=? AND live=1", key
            )
        else:
            self.execute(
                "DELETE FROM smart_folder_results WHERE user_id=? AND folder_uid=? AND source_uid=? AND live=1", key
            )
        if not recheck:
            return
        if row["entry_uid"]:
            self.execute(
                "INSERT INTO smart_folder_rechecks(user_id,folder_uid,entry_uid) VALUES(?,?,?) ON CONFLICT DO NOTHING",
                key,
            )
        else:
            # The ordinary outbox creates bounded Jobs for a source
            # restoration without dirtying any other folder.
            self.execute(
                f"""INSERT INTO smart_folder_rechecks(user_id,folder_uid,entry_uid)
                    SELECT si.owner_id,?,si.uid FROM reader_items si WHERE si.owner_id=? AND si.source_uid=?
                    AND si.arrival_seq IS NOT NULL AND {_READER_ELIGIBLE}
                    ON CONFLICT DO NOTHING""",  # nosec B608
                (self.key[1], self.key[0], row["source_uid"]),
            )
        self.db.request_folder_dispatch()


# The same bit represents a field at arrival and any later change to it.
# Only field availability is retained here, never the article or its hash.
SCAN_FIELDS = {"title": 1, "summary": 2, "content": 4, "url": 8, "published_at": 16, "tags_json": 32, "source_uid": 64}


def _capture_inputs(backend: DatabaseBackend, connection: Any) -> None:
    """Capture inputs before a delayed consumer, including enrichment and ignore/restore gaps."""
    execute = partial(backend.execute, connection=connection)
    # Early readers may have captured only status and provenance. Missing fields
    # stay unknown. Install nullable columns before any trigger references them.
    existing = {column["name"] for column in backend.get_table_info("scraped_items", connection=connection)}
    for field in SCAN_FIELDS:
        if field not in existing:
            execute(f"ALTER TABLE scraped_items ADD COLUMN {field} TEXT")
    execute("""CREATE TABLE smart_folder_inputs (
        user_id TEXT NOT NULL, entry_uid TEXT NOT NULL,
        original_fields INTEGER NOT NULL, changed_fields INTEGER NOT NULL DEFAULT 0,
        original_read_version BIGINT, preference_version BIGINT, arrival_content_version BIGINT,
        content_version BIGINT NOT NULL DEFAULT 1, restored INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (user_id, entry_uid),
        FOREIGN KEY (user_id, entry_uid) REFERENCES scraped_items(user_id, uid) ON DELETE CASCADE)""")
    present = " + ".join(
        f"CASE WHEN TRIM(COALESCE(NEW.{column}, '')) <> '' THEN {bit} ELSE 0 END" for column, bit in SCAN_FIELDS.items()
    )
    changed = " + ".join(
        f"CASE WHEN OLD.{column} IS DISTINCT FROM NEW.{column} THEN {bit} ELSE 0 END"
        for column, bit in SCAN_FIELDS.items()
    )
    # Interpolated fragments use only the fixed column names and mask constants above.
    arrival = f"""INSERT INTO smart_folder_inputs(user_id, entry_uid, arrival_content_version, original_fields,
                  original_read_version, preference_version) VALUES
                  (NEW.user_id, NEW.uid, 1, {present}, NEW.read_version, COALESCE(
                  (SELECT version FROM reader_preferences WHERE user_id=NEW.user_id), 0))"""  # nosec B608
    # Legacy entries have no original proof. Capture their first change for
    # catch-up, leaving all arrival authorization fields explicitly absent.
    update = f"""INSERT INTO smart_folder_inputs(user_id,entry_uid,original_fields,changed_fields,restored)
                 VALUES (NEW.user_id,NEW.uid,0,{changed},CASE WHEN OLD.status='ignored' THEN 1 ELSE 0 END)
                 ON CONFLICT(user_id,entry_uid) DO UPDATE SET
                 content_version=smart_folder_inputs.content_version+1,
                 changed_fields=smart_folder_inputs.changed_fields | excluded.changed_fields,
                 restored=smart_folder_inputs.restored | excluded.restored"""  # nosec B608
    events = [
        ("arrival", "INSERT", "NEW.ingestion_outcome='ingested' AND NEW.user_id IS NOT NULL", arrival),
        (
            "change",
            "UPDATE OF title,summary,content,url,published_at,tags_json,source_uid,status",
            f"""NEW.user_id IS NOT NULL AND NEW.ingestion_outcome='ingested' AND
             (({changed}) <> 0 OR (OLD.status='ignored') <> (NEW.status='ignored'))""",
            update,
        ),
    ]
    for event, operation, condition, statement in events:
        if backend.backend_type == BackendType.POSTGRESQL:
            execute(f"""CREATE FUNCTION folder_{event}() RETURNS trigger AS $$
                     BEGIN {statement}; RETURN NEW; END; $$ LANGUAGE plpgsql""")
            execute(f"""CREATE TRIGGER folder_{event} AFTER {operation} ON scraped_items
                     FOR EACH ROW WHEN ({condition}) EXECUTE FUNCTION folder_{event}()""")
        else:
            execute(f"""CREATE TRIGGER folder_{event} AFTER {operation} ON scraped_items
                     WHEN {condition} BEGIN {statement}; END""")


def install_scans(backend: DatabaseBackend, connection: Any) -> None:
    """Install snapshots and the live projection, including on pre-scan databases."""
    from .folder_filing import install_filing
    from .smart_folder_jobs import install_folder_jobs

    prior = _begin_upgrade(backend, connection, "folder_scans", target=2)
    if prior == 0:
        _install_scan_tables(backend, connection)
    install_folder_jobs(backend, connection)
    execute = partial(backend.execute, connection=connection)
    if _begin_upgrade(backend, connection, "folder_pages") is not None:
        execute("ALTER TABLE smart_folders ADD COLUMN publication BIGINT NOT NULL DEFAULT 0")
        execute("""CREATE TABLE smart_folder_pages (
            user_id TEXT NOT NULL, folder_uid TEXT NOT NULL, token TEXT NOT NULL,
            expires_at TEXT NOT NULL, snapshot TEXT NOT NULL,
            PRIMARY KEY(user_id,folder_uid,token),
            FOREIGN KEY(user_id,folder_uid) REFERENCES smart_folders(user_id,uid) ON DELETE CASCADE)""")
        execute("CREATE INDEX idx_folder_pages_expiry ON smart_folder_pages(user_id,expires_at)")
    if _begin_upgrade(backend, connection, "folder_preview_progress") is not None:
        # Only a fresh scan can prove how many rows it staged before retention.
        # Existing previews deliberately retain NULL and require a restart.
        execute("ALTER TABLE smart_folder_scans ADD COLUMN staged_count BIGINT")
    if prior is not None:
        execute("ALTER TABLE smart_folder_results ADD COLUMN projection_version BIGINT NOT NULL DEFAULT -2")
        execute("ALTER TABLE smart_folder_results ADD COLUMN linked_uid TEXT")
    groups = _begin_upgrade(backend, connection, "folder_groups", target=2)
    if groups == 0:
        execute("ALTER TABLE smart_folder_results ADD COLUMN group_key TEXT")
        execute("ALTER TABLE smart_folder_results ADD COLUMN ambiguous INTEGER NOT NULL DEFAULT 0")
        execute("""CREATE INDEX idx_folder_group ON smart_folder_results(
                user_id,folder_uid,revision,group_key,arrival_seq DESC,entry_uid) WHERE live=1""")
    elif groups == 1:
        # Old exact keys may have been issued for malformed authorities. Only
        # recompute candidates that could represent more than one occurrence.
        execute("UPDATE smart_folder_results SET group_key=NULL WHERE matched=1 AND group_key<>entry_uid")
    if groups is not None:
        _backfill_groups(backend, connection)
    if _begin_upgrade(backend, connection, "folder_similarity") is not None:
        execute("ALTER TABLE smart_folder_scans ADD COLUMN model_key TEXT")
        execute("ALTER TABLE smart_folder_scans ADD COLUMN grouping_counts TEXT")
        execute("""CREATE TABLE smart_folder_vectors (
            user_id TEXT NOT NULL,scan_uid TEXT NOT NULL,entry_uid TEXT NOT NULL,vector_json TEXT,
            group_uid TEXT,cluster_uid TEXT,representative_uid TEXT,rank_in_cluster INTEGER,
            PRIMARY KEY(user_id,scan_uid,entry_uid),
            FOREIGN KEY(user_id,scan_uid,entry_uid)
              REFERENCES smart_folder_results(user_id,scan_uid,entry_uid) ON DELETE CASCADE)""")
    install_filing(backend, connection)
    exceptions = install_folder_exceptions(backend, connection)
    postgres = backend.backend_type == BackendType.POSTGRESQL
    heads = _begin_upgrade(backend, connection, "folder_heads", target=2 if postgres else 1)
    if heads == 0:
        _install_heads(backend, execute)
    if prior is None and groups != 0 and not exceptions and heads is None:
        return
    if prior != 0:
        # PostgreSQL expands the result columns when a view is created.
        execute("DROP VIEW smart_folder_memberships")
    _install_memberships(execute, postgres=postgres)


def _install_heads(backend: DatabaseBackend, execute: Any) -> None:
    """Index exact heads without copying text, links, decisions or eligibility authority."""
    execute("""CREATE TABLE smart_folder_heads (
        user_id TEXT NOT NULL,bucket TEXT NOT NULL,group_uid TEXT NOT NULL,group_key TEXT NOT NULL,
        revision BIGINT NOT NULL,newest BIGINT NOT NULL,copies BIGINT NOT NULL,unread INTEGER NOT NULL,
        last_read BIGINT NOT NULL,reviews BIGINT NOT NULL,inputs BIGINT NOT NULL,manual_include INTEGER NOT NULL,
        scan_uid TEXT NOT NULL,entry_uid TEXT,head_uid TEXT NOT NULL,
        PRIMARY KEY(user_id,bucket,group_uid),
        FOREIGN KEY(user_id,bucket) REFERENCES smart_folders(user_id,uid) ON DELETE CASCADE,
        FOREIGN KEY(user_id,scan_uid,head_uid) REFERENCES smart_folder_results(user_id,scan_uid,entry_uid)
            ON DELETE CASCADE)""")
    execute("CREATE INDEX idx_head_order ON smart_folder_heads(user_id,bucket,newest DESC,group_uid)")
    execute("CREATE INDEX idx_head_key ON smart_folder_heads(user_id,bucket,group_key)")
    execute("CREATE INDEX idx_head_entry ON smart_folder_heads(user_id,scan_uid,head_uid)")
    execute("""CREATE INDEX idx_match_source ON smart_folder_results(user_id,folder_uid,source_uid)
               WHERE live=1""")
    execute("""CREATE TABLE smart_folder_head_changes (
        user_id TEXT NOT NULL,bucket TEXT NOT NULL,group_key TEXT NOT NULL,
        PRIMARY KEY(user_id,bucket,group_key),
        FOREIGN KEY(user_id,bucket) REFERENCES smart_folders(user_id,uid) ON DELETE CASCADE)""")
    execute("INSERT INTO smart_folder_head_changes SELECT user_id,uid,'' FROM smart_folders")
    execute(
        """CREATE INDEX idx_folder_latest ON smart_folder_operations(user_id,folder_uid,created_at DESC,scan_uid DESC)
               WHERE mode IN ('incremental','rebuild')"""
    )

    def capture(table: str, operation: str, select: str) -> None:
        """Coalesce changes in the originating transaction. An empty key invalidates a whole folder."""
        name = "heads_" + table + "_" + operation.split()[0].lower()
        statement = (
            "INSERT INTO smart_folder_head_changes(user_id,bucket,group_key) " + select + " ON CONFLICT DO NOTHING"
        )
        if backend.backend_type == BackendType.POSTGRESQL:
            execute(f"""CREATE FUNCTION {name}() RETURNS trigger AS $$
                     BEGIN {statement}; RETURN NULL; END; $$ LANGUAGE plpgsql""")
            execute(f"CREATE TRIGGER {name} AFTER {operation} ON {table} FOR EACH ROW EXECUTE FUNCTION {name}()")
        else:
            execute(f"CREATE TRIGGER {name} AFTER {operation} ON {table} BEGIN {statement}; END")

    # New live rows and deleted old rows can change the membership of every
    # other copy of the same normalized URL, including a previously split key.
    capture(
        "smart_folder_results",
        "UPDATE OF live,group_key,ambiguous",
        """SELECT user_id,uid,CASE WHEN OLD.group_key IS DISTINCT FROM NEW.group_key
                      OR NEW.live=0 THEN '' ELSE COALESCE(NEW.group_key,'') END FROM smart_folders
               WHERE user_id=NEW.user_id AND uid=NEW.folder_uid AND (NEW.live=1 OR OLD.live=1)""",
    )
    capture(
        "smart_folder_results",
        "DELETE",
        """SELECT user_id,uid,COALESCE(OLD.group_key,'') FROM smart_folders
               WHERE user_id=OLD.user_id AND uid=OLD.folder_uid AND OLD.live=1""",
    )
    for table, operations, field in (
        (
            "scraped_items",
            ("UPDATE OF status,is_read,read_version,review_writer,source_uid,source_id,monitor_uid,run_id,job_id",),
            "uid",
        ),
        ("smart_folder_inputs", ("UPDATE OF content_version", "INSERT"), "entry_uid"),
        ("reader_delivery_links", ("INSERT", "UPDATE", "DELETE"), "entry_uid"),
        ("reader_shared", ("INSERT", "UPDATE", "DELETE"), "entry_uid"),
        ("smart_folder_local", ("INSERT", "UPDATE", "DELETE"), "entry_uid"),
    ):
        for op in operations:
            row = "OLD" if op == "DELETE" else "NEW"
            # Transition records and columns come only from the fixed table list above.
            capture(
                table,
                op,
                f"""SELECT r.user_id,r.folder_uid,COALESCE(r.group_key,'') FROM smart_folder_results r
                    JOIN smart_folders f ON f.user_id=r.user_id AND f.uid=r.folder_uid
                    WHERE r.user_id={row}.user_id AND r.entry_uid={row}.{field} AND r.live=1""",  # nosec B608
            )
    capture(
        "smart_folders",
        "UPDATE OF scope_version",
        "SELECT NEW.user_id,NEW.uid,'' WHERE NEW.scope_version<>OLD.scope_version",
    )
    # Removing/restoring a monitor or source changes the reader_items join
    # even when no matching input is edited and no folder selector changes.
    for table, fields in (("sources", "uid"), ("scrape_jobs", "uid"), ("scrape_runs", "monitor_uid,job_id")):
        for op, row in (("INSERT", "NEW"), ("DELETE", "OLD"), ("UPDATE OF " + fields, "OLD")):
            if table == "scrape_runs" and op == "INSERT":
                continue
            capture(table, op, f"SELECT user_id,uid,'' FROM smart_folders WHERE user_id={row}.user_id")  # nosec B608


def _backfill_groups(backend: DatabaseBackend, connection: Any) -> None:
    """Upgrade existing matches in batches using their original definition and retained URLs."""
    from ..Watchlists.folder_groups import match_identity

    execute = partial(backend.execute, connection=connection)
    while rows := execute("""SELECT r.user_id,r.scan_uid,r.folder_uid,r.entry_uid,r.linked_uid,a.request,f.definition,
                  si.url,e.observed_seq,l.article_key
           FROM smart_folder_results r
           JOIN smart_folder_scans a ON a.user_id=r.user_id AND a.scan_uid=r.scan_uid
           JOIN reader_items si ON si.owner_id=r.user_id AND si.uid=r.entry_uid
           LEFT JOIN reader_delivery_events e ON e.user_id=r.user_id AND e.entry_uid=r.entry_uid
           LEFT JOIN reader_delivery_links l ON l.user_id=r.user_id AND l.entry_uid=r.entry_uid
           LEFT JOIN smart_folder_revisions f ON f.user_id=r.user_id AND f.folder_uid=r.folder_uid
                AND f.revision=r.revision
           WHERE r.matched=1 AND r.group_key IS NULL LIMIT 200""").rows:
        updates = []
        for row in rows:
            definition = json.loads(row["request"]).get("draft") or json.loads(row["definition"])
            mode = "exact" if definition.get("grouping", "exact") in {"exact", "similar"} else "separate"
            identity = match_identity(
                UUID(row["folder_uid"] or row["scan_uid"]),
                UUID(row["entry_uid"]),
                row["url"],
                mode,
                observed=row["observed_seq"] is not None,
                linked_uid=row["linked_uid"],
                linked_key=row["article_key"],
            )
            updates.append((*identity, row["user_id"], row["scan_uid"], row["entry_uid"]))
        backend.execute_many(
            """UPDATE smart_folder_results SET group_key=?,ambiguous=?
               WHERE user_id=? AND scan_uid=? AND entry_uid=?""",
            updates,
            connection=connection,
        )


def _install_scan_tables(backend: DatabaseBackend, connection: Any) -> None:
    """Create the original version of the scan store before applying any later upgrades."""
    execute = partial(backend.execute, connection=connection)
    _capture_inputs(backend, connection)
    execute("ALTER TABLE smart_folder_revisions ADD COLUMN rule_revision BIGINT")
    execute("ALTER TABLE smart_folder_revisions ADD COLUMN filing_from_seq BIGINT")
    for row in execute("SELECT user_id,folder_uid,revision,definition FROM smart_folder_revisions").rows:
        definition = json.loads(row["definition"])
        execute(
            """UPDATE smart_folder_revisions SET rule_revision=?, filing_from_seq=?
                   WHERE user_id=? AND folder_uid=? AND revision=?""",
            (
                definition["rule_revision"],
                definition["filing_from_seq"],
                row["user_id"],
                row["folder_uid"],
                row["revision"],
            ),
        )
    execute("CREATE INDEX idx_folder_boundary ON smart_folder_revisions(user_id, folder_uid, saved_seq)")
    execute("""CREATE TABLE smart_folder_scans (
        user_id TEXT NOT NULL, scan_uid TEXT NOT NULL, snapshot_uid TEXT NOT NULL,
        folder_uid TEXT, revision BIGINT, scope_version BIGINT, preference_version BIGINT NOT NULL,
        cutoff_seq BIGINT NOT NULL, request TEXT NOT NULL, expires_at TEXT NOT NULL,
        state TEXT NOT NULL, cursor TEXT, before_seq BIGINT, total BIGINT NOT NULL DEFAULT 0,
        page_size INTEGER NOT NULL, published_counts TEXT, PRIMARY KEY (user_id, scan_uid), UNIQUE(user_id,snapshot_uid),
        FOREIGN KEY (user_id, folder_uid) REFERENCES smart_folders(user_id, uid) ON DELETE CASCADE)""")
    execute("CREATE INDEX idx_scan_expiry ON smart_folder_scans(user_id,expires_at)")
    execute("""CREATE TABLE smart_folder_scan_scope (
        user_id TEXT NOT NULL, scan_uid TEXT NOT NULL, source_uid TEXT NOT NULL,
        period BIGINT NOT NULL, entered_seq BIGINT NOT NULL,
        PRIMARY KEY(user_id, scan_uid, source_uid),
        FOREIGN KEY(user_id, scan_uid) REFERENCES smart_folder_scans(user_id, scan_uid) ON DELETE CASCADE)""")
    execute("""CREATE TABLE smart_folder_results (
        user_id TEXT NOT NULL, scan_uid TEXT NOT NULL, folder_uid TEXT, revision BIGINT,
        entry_uid TEXT NOT NULL, source_uid TEXT NOT NULL, period BIGINT NOT NULL,
        arrival_seq BIGINT NOT NULL, content_version BIGINT NOT NULL, original_fields INTEGER NOT NULL,
        original_revision BIGINT, filing_from_seq BIGINT, original_read_version BIGINT,
        original_preference_version BIGINT, read_version BIGINT NOT NULL, link_version BIGINT,
        article_uid TEXT, article_version BIGINT, unread_source INTEGER NOT NULL,
        protected_source INTEGER NOT NULL, unread_article INTEGER NOT NULL, protected_article INTEGER NOT NULL,
        unresolved INTEGER NOT NULL, is_history INTEGER NOT NULL, reasons TEXT NOT NULL,
        matched INTEGER NOT NULL, pending INTEGER NOT NULL, was_member INTEGER NOT NULL,
        in_window INTEGER NOT NULL, live INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY(user_id, scan_uid, entry_uid),
        FOREIGN KEY(user_id, scan_uid) REFERENCES smart_folder_scans(user_id, scan_uid) ON DELETE CASCADE,
        FOREIGN KEY(user_id, entry_uid) REFERENCES scraped_items(user_id, uid) ON DELETE CASCADE)""")
    execute("""CREATE UNIQUE INDEX ux_folder_match
               ON smart_folder_results(user_id, folder_uid, revision, entry_uid, period) WHERE live=1""")
    execute("CREATE INDEX idx_match_entry ON smart_folder_results(user_id, entry_uid, folder_uid)")
    execute("""CREATE INDEX idx_match_order ON smart_folder_results(
            user_id, folder_uid, revision, arrival_seq DESC, entry_uid) WHERE live=1""")


# On a first publication PostgreSQL can estimate one live result and repeat a
# whole-feed scan for each entry. Keep the owner + UID seek inside the reader
# view lookup. OFFSET 0 stops PostgreSQL flattening this parameterized subquery.
_PG_READER = """JOIN LATERAL (
    SELECT item.* FROM reader_items item
    WHERE item.user_id=r.user_id AND item.owner_id=r.user_id AND item.uid=r.entry_uid OFFSET 0
) si ON TRUE"""
_READER = """JOIN reader_items si ON si.user_id=r.user_id AND si.owner_id=r.user_id AND si.uid=r.entry_uid"""


def _install_memberships(execute: Any, *, postgres: bool) -> None:
    """Expose original proof separately from the mutable read projection."""
    from .Watchlists_DB import _READER_ELIGIBLE

    # Active reads always consult live authorization and retention, even between refresh jobs.
    execute(f"""CREATE VIEW smart_folder_memberships AS
        SELECT r.*, i.arrival_content_version, i.changed_fields,
          e.original_article_uid,e.original_article_version,e.original_link_version,
          COALESCE(r.article_uid=e.original_article_uid AND r.article_version=e.original_article_version
             AND r.link_version=e.original_link_version AND l.version=e.original_link_version
             AND l.article_uid=e.original_article_uid AND l.article_key=e.original_article_key
             AND r.original_preference_version=a.preference_version AND r.protected_article=0, FALSE)
             AS original_counterpart,
          (f.active_revision<>head.rule_revision OR f.scope_version<>a.scope_version) AS stale,
          f.publication,si.is_read,si.read_version AS current_read_version,si.review_writer,
          COALESCE(i.content_version,0) AS input_version,l.article_uid AS current_article_uid
        FROM smart_folder_results r
        JOIN smart_folders f ON f.user_id=r.user_id AND f.uid=r.folder_uid AND f.active_revision=r.revision
        JOIN smart_folder_revisions head ON head.user_id=f.user_id AND head.folder_uid=f.uid AND head.revision=f.revision
        JOIN smart_folder_scans a ON a.user_id=r.user_id AND a.scan_uid=r.scan_uid
        JOIN smart_folder_scope s ON s.user_id=r.user_id AND s.folder_uid=r.folder_uid
          AND s.source_uid=r.source_uid AND s.period=r.period AND s.left_seq IS NULL
        {_PG_READER if postgres else _READER} AND si.source_uid=r.source_uid
        LEFT JOIN smart_folder_inputs i ON i.user_id=r.user_id AND i.entry_uid=r.entry_uid
        LEFT JOIN reader_delivery_links l ON l.user_id=r.user_id AND l.entry_uid=r.entry_uid
        LEFT JOIN reader_delivery_events e ON e.user_id=r.user_id AND e.entry_uid=r.entry_uid
        WHERE r.live=1 AND {_READER_ELIGIBLE}
          AND (COALESCE(i.restored,0)=0 OR i.content_version=r.content_version)""")  # nosec B608


# Both previews and the live reader supply owner-filtered, authorized matches.
# One feed supplying different occurrences at the same URL makes the whole key
# ambiguous. Conflicting article links likewise cannot prove a single article.
# Test membership in the conflict set once. A join can repeat the entire
# aggregate for every occurrence when the first publication is underestimated.
_GROUPED = """, conflicts AS (
    SELECT bucket,group_key FROM visible GROUP BY bucket,group_key
    HAVING COUNT(*)>COUNT(DISTINCT source_uid) OR COUNT(DISTINCT linked_uid)>1 OR MAX(ambiguous)>0
), grouped AS (
    SELECT v.*,CASE WHEN v.group_key IS NULL OR (v.bucket,v.group_key) IN (SELECT bucket,group_key FROM conflicts)
                    THEN v.entry_uid ELSE v.group_key END AS group_uid
    FROM visible v
) """

_STAGED_MATCHES = """WITH visible AS (
    SELECT user_id,scan_uid AS bucket,scan_uid,entry_uid,source_uid,linked_uid,group_key,ambiguous,
           arrival_seq,revision,content_version,content_version AS input_version,manual_include,
           0 AS publication,read_version,0 AS review_version,CASE WHEN context_read THEN 0 ELSE 1 END AS unread
    FROM smart_folder_results WHERE user_id=? AND scan_uid=? AND matched=1
)"""
_STAGED = _STAGED_MATCHES + _GROUPED

# An assignment belongs to a particular representative and exact identity. A
# changed head, removed source or split URL immediately loses its old cluster.
_EXACT = """, ranked_groups AS (
    SELECT g.*, ROW_NUMBER() OVER (PARTITION BY bucket,group_uid ORDER BY arrival_seq DESC,entry_uid) AS ordinal
    FROM grouped g
), heads AS (
    SELECT user_id,bucket,group_uid,revision,MAX(arrival_seq) AS newest,COUNT(*) AS copies,MAX(unread) AS unread,
           MAX(group_key) AS group_key, MAX(CASE WHEN ordinal=1 THEN entry_uid END) AS head_uid,
           MAX(publication) AS publication,MAX(read_version) AS last_read,
           SUM(review_version) AS reviews,SUM(input_version) AS inputs,
           MAX(CASE WHEN ordinal=1 THEN scan_uid END) AS scan_uid,
           MAX(CASE WHEN ordinal=1 THEN manual_include END) AS manual_include,
           MAX(CASE WHEN ordinal=1 AND input_version=content_version THEN entry_uid END) AS entry_uid
    FROM ranked_groups GROUP BY user_id,bucket,group_uid,revision
) """

_CLUSTER_TOTALS = """SELECT COUNT(*) AS group_count,COALESCE(SUM(unread),0) AS unread_groups,
    COALESCE(SUM(manual_include),0) AS manual_exact_groups,
    COUNT(DISTINCT cluster_uid) AS cluster_count,
    COUNT(DISTINCT CASE WHEN unread=1 THEN cluster_uid END) AS unread_clusters,
    (COALESCE(MAX(incomplete),0)=1 OR COUNT(DISTINCT model_key)>1) AS grouping_incomplete
    FROM clustered"""


class ScanStore:
    """Read and advance one owner's bounded scans under the same transaction as the worker fence."""

    def __init__(self, db: WatchlistsDatabase, connection: Any, scan_uid: UUID) -> None:
        self.db = db
        self.connection = connection
        self.key = (db.user_id, str(scan_uid))
        self.execute = partial(db.backend.execute, connection=connection)
        self.many = partial(db.backend.execute_many, connection=connection)

    def load(self) -> dict[str, Any] | None:
        """Use only opaque IDs owned by this reader."""
        return self.execute("SELECT * FROM smart_folder_scans WHERE user_id=? AND scan_uid=?", self.key).first

    def _require_scan(self) -> dict[str, Any]:
        """Require a persisted scan when continuing work inside its transaction."""
        row = self.load()
        if row is None:
            raise FolderConflict("missing_scan_checkpoint")
        return row

    def checkpoint(self) -> dict[str, Any]:
        """Read both sides of a worker checkpoint together, even after process restart."""
        row = self.execute(
            """SELECT o.cursor, o.processed, s.cursor AS persisted_cursor, s.state
               FROM smart_folder_operations o LEFT JOIN smart_folder_scans s
               ON s.user_id=o.user_id AND s.scan_uid=o.scan_uid WHERE o.user_id=? AND o.scan_uid=?""",
            self.key,
        ).first
        if not row or row["cursor"] != row["persisted_cursor"] or (not row["state"] and row["processed"]):
            raise FolderConflict("missing_scan_checkpoint")
        return row

    def has_staged_rule_inputs(self) -> bool:
        """Keep the grant fence for staged work that did not resolve by exception alone."""
        return bool(
            self.execute(
                """SELECT 1 FROM smart_folder_results r WHERE r.user_id=? AND r.scan_uid=? AND r.in_window=1
               AND NOT EXISTS (SELECT 1 FROM smart_folder_exceptions x
                 WHERE x.user_id=r.user_id AND x.folder_uid=r.folder_uid AND x.kind IS NOT NULL
                   AND x.target_uid IN (r.entry_uid,r.source_uid)) LIMIT 1""",
                self.key,
            ).scalar
        )

    def verify_draft_scope(self, scope: Scope) -> None:
        """Draft selectors have no persistent eligibility index. Check the frozen union on each page."""
        frozen = self.execute(
            "SELECT source_uid FROM smart_folder_scan_scope WHERE user_id=? AND scan_uid=?", self.key
        ).rows

        current = resolve_scope(self.db, scope, connection=self.connection)
        if current != {UUID(row["source_uid"]) for row in frozen}:
            raise FolderConflict("stale_draft_scope")

    def start(
        self, request: ScanRequest, folder: Folder | None, preference_version: int, expires: datetime, limit: int
    ) -> dict[str, Any]:
        """Freeze the maximum arrival separately from the original folder history boundary."""
        last_seq = self.execute(
            "SELECT last_seq FROM watchlist_reader_owners WHERE user_id=?", (self.db.user_id,)
        ).scalar
        cutoff = last_seq if request.cutoff_seq is None else request.cutoff_seq
        if cutoff > last_seq:
            raise FolderConflict("invalid_scan_cutoff")
        self.execute(
            """DELETE FROM smart_folder_scans WHERE user_id=? AND expires_at<=? AND NOT EXISTS (
               SELECT 1 FROM smart_folder_results r WHERE r.user_id=smart_folder_scans.user_id
               AND r.scan_uid=smart_folder_scans.scan_uid AND r.live=1)""",
            (self.db.user_id, datetime.now(timezone.utc).isoformat()),
        )
        uid = str(folder.uid) if folder else None
        self.execute(
            """INSERT INTO smart_folder_scans(user_id,scan_uid,snapshot_uid,folder_uid,revision,
               scope_version,preference_version,cutoff_seq,request,expires_at,state,page_size,staged_count,authored_revision)
               VALUES(?,?,?,?,?,?,?,?,?,?,'scanning',?,0,?)""",
            (
                *self.key,
                str(uuid4()),
                uid,
                folder.rule_revision if folder else None,
                folder.scope_version if folder else None,
                preference_version,
                cutoff,
                request.model_dump_json(),
                expires.isoformat(),
                limit,
                folder.revision if folder else None,
            ),
        )
        if request.draft is None:
            self.execute(
                """INSERT INTO smart_folder_scan_scope(user_id,scan_uid,source_uid,period,entered_seq)
                   SELECT user_id,?,source_uid,period,entered_seq FROM smart_folder_scope
                   WHERE user_id=? AND folder_uid=? AND left_seq IS NULL""",
                (self.key[1], self.db.user_id, uid),
            )
        else:
            selected = resolve_scope(self.db, request.draft.scope, connection=self.connection, require_owned=True)
            current = eligibility(self.db, folder.uid, connection=self.connection) if folder else {}
            if selected:
                self.many(
                    "INSERT INTO smart_folder_scan_scope(user_id,scan_uid,source_uid,period,entered_seq) VALUES(?,?,?,?,?)",
                    [
                        (
                            *self.key,
                            str(source),
                            current[source].period if source in current else 0,
                            current[source].entered_seq if source in current else cutoff,
                        )
                        for source in selected
                    ],
                )
        row = self._require_scan()
        if request.entry_uids and request.mode == "incremental":
            # Ignored entries still belong to their original reader. Accept
            # those for cleanup, never arbitrary or out-of-scope identifiers.
            marks = ",".join("?" for _ in request.entry_uids)
            owned = self.execute(
                f"""SELECT COUNT(*) FROM reader_items si JOIN smart_folder_scan_scope s
                    ON si.owner_id=s.user_id AND si.source_uid=s.source_uid
                    WHERE s.user_id=? AND s.scan_uid=? AND si.ingestion_outcome='ingested'
                     AND si.uid IN ({marks})""",  # nosec B608
                (*self.key, *map(str, request.entry_uids)),
            ).scalar
            if owned != len(set(request.entry_uids)):
                # Only the previously validated Jobs intent can lose targets
                # to retention. Its FK-backed coverage shrinks with expiry and
                # the original nonempty IN filter remains the upper bound.
                saved = self.execute(
                    """SELECT o.request,COUNT(u.entry_uid) AS remaining FROM smart_folder_operations o
                       LEFT JOIN smart_folder_uncovered u ON u.user_id=o.user_id AND u.scan_uid=o.scan_uid
                       WHERE o.user_id=? AND o.scan_uid=? AND o.state='running' GROUP BY o.request""",
                    self.key,
                ).first
                if not saved or saved["remaining"] != owned or request.model_validate_json(saved["request"]) != request:
                    raise KeyError("item_not_found")
        query, params = self._candidates(request, row)
        total = self.execute("SELECT COUNT(*) " + query, params).scalar  # nosec B608
        if request.mode == "sample" and request.entry_uids and total != len(set(request.entry_uids)):
            raise KeyError("item_not_found")
        self.execute("UPDATE smart_folder_scans SET total=? WHERE user_id=? AND scan_uid=?", (total, *self.key))
        row["total"] = total
        return row

    def _candidates(
        self, request: ScanRequest, scan: dict[str, Any], *, catch_up: bool = False, projection_version: int = -1
    ) -> tuple[str, tuple[Any, ...]]:
        """Keep the initial workload, sample, scan and final catch-up on one reader predicate."""
        from .Watchlists_DB import _READER_ELIGIBLE

        query = f"""FROM smart_folder_scan_scope s
            JOIN reader_items si ON si.user_id=s.user_id AND si.owner_id=s.user_id AND si.source_uid=s.source_uid
            JOIN smart_folder_scans a ON a.user_id=s.user_id AND a.scan_uid=s.scan_uid
            LEFT JOIN smart_folder_inputs i ON i.user_id=s.user_id AND i.entry_uid=si.uid
            LEFT JOIN reader_delivery_events e ON e.user_id=s.user_id AND e.entry_uid=si.uid
            LEFT JOIN reader_delivery_links l ON l.user_id=s.user_id AND l.entry_uid=si.uid
            LEFT JOIN smart_folder_exceptions xs ON xs.user_id=s.user_id AND xs.folder_uid=a.folder_uid
                AND xs.target_uid=si.source_uid
            LEFT JOIN smart_folder_exceptions xi ON xi.user_id=s.user_id AND xi.folder_uid=a.folder_uid
                AND xi.target_uid=si.uid
            LEFT JOIN smart_folder_results b ON b.user_id=s.user_id AND b.scan_uid=s.scan_uid AND b.entry_uid=si.uid
            WHERE s.user_id=? AND s.scan_uid=? AND {_READER_ELIGIBLE} AND si.arrival_seq IS NOT NULL"""
        params: tuple[Any, ...] = self.key
        if request.entry_uids:
            marks = ",".join("?" for _ in request.entry_uids)
            query += f" AND si.uid IN ({marks})"
            params += tuple(map(str, request.entry_uids))
        if catch_up:
            query += " AND (b.entry_uid IS NULL OR " + self._DRIFT + ")"
            params += (projection_version,)
        else:
            query += " AND si.arrival_seq<=?"
            params += (scan["cutoff_seq"],)
            if scan["before_seq"] is not None:
                query += " AND si.arrival_seq<?"
                params += (scan["before_seq"],)
        return query, params

    _INPUT_DRIFT = """b.content_version<>COALESCE(i.content_version,0) OR b.period<>s.period
            OR b.exception_seq<COALESCE(xs.changed_seq,0) OR b.exception_seq<COALESCE(xi.changed_seq,0)"""
    _DRIFT = (
        _INPUT_DRIFT
        + """ OR b.read_version<>si.read_version
            OR b.link_version IS DISTINCT FROM l.version OR b.linked_uid IS DISTINCT FROM l.article_uid
            OR (l.article_uid IS NOT NULL AND b.projection_version<>?)"""
    )

    def verify_preview(self, request: ScanRequest, scan: dict[str, Any], projection_version: int) -> None:
        """All processed identities must still exist in the same eligible population with the same inputs."""
        query, params = self._candidates(request, {**scan, "before_seq": None})
        # Restrict to the original high-water mark. Later deliveries alone do
        # not invalidate the already observed portion of a preview.
        current = self.execute(
            """SELECT COUNT(*) AS total,COUNT(b.entry_uid) AS retained,
                SUM(CASE WHEN b.entry_uid IS NOT NULL AND ("""
            + self._DRIFT
            + """) THEN 1 ELSE 0 END) AS drift """
            + query,
            (projection_version, *params),
        ).one
        if (
            current["total"] != scan["total"]
            or current["retained"] != scan["staged_count"]
            or current["drift"]
            or (scan["state"] == "ready" and scan["staged_count"] != scan["total"])
        ):
            raise FolderConflict("stale_folder_preview")

    def candidates(
        self,
        request: ScanRequest,
        scan: dict[str, Any],
        limit: int,
        *,
        catch_up: bool = False,
        projection_version: int = -1,
    ) -> list[dict[str, Any]]:
        """Return at most a bounded batch of original inputs. A missing arrival record is history."""
        query, params = self._candidates(request, scan, catch_up=catch_up, projection_version=projection_version)
        columns = """SELECT si.uid,si.source_uid,si.arrival_seq,si.created_at,si.title,si.summary,
            si.content,si.url,si.published_at,si.tags_json,si.is_read,si.read_version,si.read_origin,
            s.period,s.entered_seq,i.original_fields,i.changed_fields,i.original_read_version,
            i.preference_version,i.content_version,i.changed_seq,i.restored,e.is_history,e.observed_seq,
            l.article_uid,l.article_key,l.version AS link_version,
            COALESCE(xs.kind,xi.kind) AS exception_kind,
            CASE WHEN COALESCE(xs.changed_seq,0)>COALESCE(xi.changed_seq,0) THEN xs.changed_seq
                 ELSE COALESCE(xi.changed_seq,0) END AS exception_seq,
            (SELECT r.saved_seq FROM smart_folder_revisions r
             WHERE r.user_id=s.user_id AND r.folder_uid=a.folder_uid AND r.revision=a.revision) AS rule_seq,
            (SELECT h.is_read FROM reader_shared h WHERE h.user_id=s.user_id AND h.entry_uid=si.uid) AS shared,
            (SELECT p.is_read FROM smart_folder_local p WHERE p.user_id=s.user_id
             AND p.folder_uid=a.folder_uid AND p.entry_uid=si.uid) AS local_value,
            (SELECT r.rule_revision FROM smart_folder_revisions r
             WHERE r.user_id=s.user_id AND r.folder_uid=a.folder_uid AND r.saved_seq<si.arrival_seq
             ORDER BY r.saved_seq DESC LIMIT 1) AS original_revision,
            (SELECT r.filing_from_seq FROM smart_folder_revisions r
             WHERE r.user_id=s.user_id AND r.folder_uid=a.folder_uid AND r.saved_seq<si.arrival_seq
             ORDER BY r.saved_seq DESC LIMIT 1) AS filing_from_seq,
            EXISTS (SELECT 1 FROM reader_invalidations x WHERE x.user_id=s.user_id
             AND x.target_uid IN (si.uid,si.source_uid,si.monitor_uid) AND x.invalidated_seq>=si.arrival_seq)
             AS invalidated """
        if catch_up:
            # Read and link changes invalidate counts, not the already-authorized
            # article scores. Never reuse results across scans, content or scope.
            columns += f", CASE WHEN b.pending=0 AND NOT ({self._INPUT_DRIFT}) THEN b.reasons END AS prior_reasons"
            columns += """,
                (SELECT v.vector_json FROM smart_folder_vectors v WHERE v.user_id=b.user_id
                 AND v.scan_uid=b.scan_uid AND v.entry_uid=b.entry_uid) AS prior_vector """
        return self.execute(columns + query + " ORDER BY si.arrival_seq DESC LIMIT ?", (*params, limit)).rows

    def input_times(self, entry_uid: str) -> list[dict[str, Any]]:
        """Return just the order in which previously missing inputs first became available."""
        return self.execute(
            """SELECT seq, fields, restored FROM smart_folder_input_times
               WHERE user_id=? AND entry_uid=? ORDER BY version DESC""",
            (self.db.user_id, entry_uid),
        ).rows

    def stage(self, rows: list[tuple[Any, ...]]) -> None:
        """Replace any stale evaluation only within the unpublished snapshot."""
        if not rows:
            return
        self.many(
            "DELETE FROM smart_folder_results WHERE user_id=? AND scan_uid=? AND entry_uid=? AND live=0",
            [(*self.key, row[0]) for row in rows],
        )
        self.many(
            """INSERT INTO smart_folder_results(user_id,scan_uid,entry_uid,source_uid,period,arrival_seq,
               content_version,original_fields,original_revision,filing_from_seq,original_read_version,
               original_preference_version,read_version,link_version,article_uid,article_version,
               unread_source,protected_source,unread_article,protected_article,unresolved,is_history,
               reasons,matched,pending,in_window,projection_version,linked_uid,group_key,ambiguous,context_read,
               exception_seq,manual_include,was_member,folder_uid,revision)
               SELECT user_id, scan_uid, ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,
               0,folder_uid,revision FROM smart_folder_scans WHERE user_id=? AND scan_uid=?""",
            [(*row, *self.key) for row in rows],
        )
        # The forward pass visits each arrival once. Keep its count on the
        # scan, independent of results that cascade away with an expired entry.
        self.execute(
            """UPDATE smart_folder_scans SET staged_count=staged_count+?
               WHERE user_id=? AND scan_uid=? AND state='scanning'""",
            (len(rows), *self.key),
        )

    def advance(self, state: str, before: int | None = None) -> dict[str, Any]:
        """Consume a continuation once. No offset or caller-supplied expansion can move it."""
        cursor = str(uuid4()) if state == "scanning" else None
        return self.execute(
            """UPDATE smart_folder_scans SET state=?,cursor=?,before_seq=?
               WHERE user_id=? AND scan_uid=? RETURNING *""",
            (state, cursor, before, *self.key),
        ).one

    def vectors(self, model_key: str, vectors: dict[str, list[float]]) -> None:
        """Pin preprocessing and dimensions across pages, and store matched inputs only."""
        result = self.execute(
            """UPDATE smart_folder_scans SET model_key=? WHERE user_id=? AND scan_uid=?
               AND (model_key IS NULL OR model_key=?)""",
            (model_key, *self.key, model_key),
        )
        if not result.rowcount:
            raise FolderConflict("stale_embedding_inputs")
        if vectors:
            self.many(
                """INSERT INTO smart_folder_vectors(user_id,scan_uid,entry_uid,vector_json) VALUES(?,?,?,?)""",
                [(*self.key, uid, json.dumps(vector, allow_nan=False)) for uid, vector in vectors.items()],
            )

    def _representatives(self, scan: dict[str, Any], *, live: bool) -> dict[UUID, dict[str, Any]]:
        """Resolve the newest compatible representative in each authorized exact group."""
        query = """
            SELECT h.group_uid,h.entry_uid,h.scan_uid,h.unread,h.manual_include,s.model_key,v.vector_json,
                   v.group_uid AS prior_group,v.cluster_uid,v.representative_uid,v.rank_in_cluster
            FROM heads h JOIN smart_folder_scans s ON s.user_id=h.user_id AND s.scan_uid=h.scan_uid
            LEFT JOIN smart_folder_vectors v ON v.user_id=h.user_id AND v.scan_uid=h.scan_uid AND v.entry_uid=h.entry_uid
            WHERE h.revision IS NOT DISTINCT FROM ? ORDER BY h.newest DESC,h.group_uid"""
        key = (self.db.user_id, scan["folder_uid"]) if live else self.key
        population = _HEADS if live else _STAGED + _EXACT
        rows = self.execute(population + query, (*key, scan["revision"])).rows
        return {UUID(row["group_uid"]): row for row in rows}

    def prepare_groups(self, scan: dict[str, Any], threshold: float) -> GroupPlan:
        """Build a proposal for the staged rebuild without a writer transaction."""
        return self._plan(self._representatives(scan, live=False), scan["model_key"], threshold)

    @staticmethod
    def _plan(groups: dict[UUID, dict[str, Any]], current: str | None, threshold: float) -> GroupPlan:
        """Keep the index local to one compatible set of directions."""
        from ..Watchlists.folder_groups import cluster_ids

        models = {row["model_key"] for row in groups.values() if row["model_key"]}
        if not current and len(models) == 1:
            current = next(iter(models))
        vectors = {
            uid: json.loads(row["vector_json"])
            for uid, row in groups.items()
            if current and row["model_key"] == current and row["vector_json"]
        }
        try:
            clusters = cluster_ids(list(groups), vectors, threshold)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            logger.warning("Folder grouping unavailable ({})", type(exc).__name__)
            vectors.clear()
            clusters = [[uid] for uid in groups]
        return GroupPlan(threshold, current, GroupPlan.evidence(groups), clusters, set(vectors))

    def regroup(self, scan: dict[str, Any], threshold: float, *, live: bool, proposal: GroupPlan | None = None) -> None:
        """Revalidate all live heads before accepting any precomputed assignment."""
        groups = self._representatives(scan, live=live)
        current = self._require_scan()["model_key"]
        if (
            not proposal
            or (current is not None and proposal.model != current)
            or proposal.threshold != threshold
            or proposal.inputs != GroupPlan.evidence(groups)
        ):
            if proposal:
                raise CandidateChanged("stale_embedding_inputs")
            if sum(bool(row["vector_json"]) for row in groups.values()) > 1:
                raise GroupingRequired(groups, current, threshold)
            proposal = self._plan(groups, current, threshold)
        current = proposal.model
        clusters = proposal.clusters
        vectors = proposal.indexed
        updates = []
        for members in clusters:
            for rank, uid in enumerate(members):
                row = groups[uid]
                if not live or not row["vector_json"] or row["model_key"] != current:
                    continue
                assignment = (
                    (str(uid), str(members[0]), groups[members[0]]["entry_uid"], rank)
                    if uid in vectors
                    else (None, None, None, None)
                )
                if assignment != (
                    row["prior_group"],
                    row["cluster_uid"],
                    row["representative_uid"],
                    row["rank_in_cluster"],
                ):
                    updates.append((*assignment, self.db.user_id, row["scan_uid"], row["entry_uid"]))
        if updates:
            self.many(
                """UPDATE smart_folder_vectors SET group_uid=?,cluster_uid=?,representative_uid=?,rank_in_cluster=?
                   WHERE user_id=? AND scan_uid=? AND entry_uid=?""",
                updates,
            )
        if live:
            # Preserve prior assignments when immutable model compatibility
            # cannot be proven. Their vectors must never enter the new index.
            key = (self.db.user_id, scan["folder_uid"])
            counts = self.execute(_READER_CLUSTERS + _CLUSTER_TOTALS, key).first
            if current and current.startswith("v1:scan:"):
                self.execute(
                    "UPDATE smart_folder_vectors SET vector_json=NULL WHERE user_id=? AND scan_uid=?", self.key
                )
        else:
            # A manual head intentionally has no vector. Exact grouping is
            # complete for that head even when other work needs a retry.
            manual = sum(row["manual_include"] for row in groups.values())
            counts = {
                "cluster_count": len(clusters),
                "unread_clusters": sum(any(groups[uid]["unread"] for uid in members) for members in clusters),
                "manual_exact_groups": manual,
                "grouping_incomplete": len(vectors) + manual != len(groups),
            }
        scan["grouping_counts"] = json.dumps(counts)
        self.execute(
            "UPDATE smart_folder_scans SET grouping_counts=? WHERE user_id=? AND scan_uid=?",
            (scan["grouping_counts"], *self.key),
        )
        if not live:
            # Preview receipts need counts only. Never retain a reusable preview vector.
            self.execute("DELETE FROM smart_folder_vectors WHERE user_id=? AND scan_uid=?", self.key)

    def totals(self, scan: dict[str, Any], targets: tuple[UUID, ...]) -> dict[str, int]:
        """Count each verified Collections counterpart once across batches and feeds."""
        published = json.loads(scan["published_counts"]) if scan["published_counts"] else {}
        clustering = json.loads(scan["grouping_counts"]) if scan.get("grouping_counts") else {}
        if "group_count" in published:
            return {**published, **clustering}
        matched = """WITH visible AS (
                 SELECT scan_uid AS bucket,entry_uid,source_uid,linked_uid,group_key,ambiguous,context_read
                 FROM smart_folder_results WHERE user_id=? AND scan_uid=? AND matched=1
               )"""
        group_counts = """SELECT COUNT(DISTINCT group_uid) AS group_count,
                      COUNT(DISTINCT CASE WHEN NOT context_read THEN group_uid END) AS unread_groups
               FROM grouped"""
        groups = self.execute(matched + _GROUPED + group_counts, self.key).one
        if published:
            return {**published, **groups}
        counts = self.execute(
            """SELECT COUNT(*) AS visited, COALESCE(SUM(in_window),0) AS processed,
                COUNT(NULLIF(pending,0)) AS pending, COALESCE(MAX(pending),0) AS pending_kind,
                COALESCE(SUM(matched),0) AS matched,
                COALESCE(SUM(CASE WHEN matched=1 AND EXISTS (
                    SELECT 1 FROM smart_folder_memberships m WHERE m.user_id=r.user_id
                AND m.folder_uid=r.folder_uid AND m.entry_uid=r.entry_uid) THEN 1 ELSE 0 END),0) AS unchanged,
                COALESCE(SUM(matched*unread_source),0) AS unread_sources,
                COALESCE(SUM(matched*protected_source),0) AS protected_sources,
                COALESCE(SUM(matched*unresolved),0) AS unresolved_articles,
                COUNT(DISTINCT CASE WHEN matched*unread_article=1 THEN article_uid END) AS unread_articles,
                COUNT(DISTINCT CASE WHEN matched*protected_article=1 THEN article_uid END) AS protected_articles
                FROM smart_folder_results r WHERE user_id=? AND scan_uid=?""",
            self.key,
        ).one
        counts["added"] = counts["matched"] - counts["unchanged"]
        counts["removed"] = 0
        if scan["folder_uid"] and scan["state"] in {"ready", "catching_up"}:
            query = "SELECT COUNT(*) FROM smart_folder_memberships WHERE user_id=? AND folder_uid=?"
            params: tuple[str | int, ...] = (self.db.user_id, scan["folder_uid"])
            mode = json.loads(scan["request"])["mode"]
            if mode == "sample":
                query += " AND entry_uid IN (SELECT entry_uid FROM smart_folder_results WHERE user_id=? AND scan_uid=?)"
                params += self.key
            elif mode == "preview":
                query += " AND arrival_seq<=?"
                params += (scan["cutoff_seq"],)
            elif targets:
                query += " AND entry_uid IN (" + ",".join("?" for _ in targets) + ")"
                params += tuple(map(str, targets))
            active = self.execute(query, params).scalar
            counts["removed"] = max(0, active - counts["unchanged"])
        return {**counts, **groups, **clustering}

    def activate(self, scan: dict[str, Any], targets: tuple[UUID, ...], *, proposal: GroupPlan | None = None) -> None:
        """Retire just the affected live matches, then switch the effective revision atomically."""
        from .smart_folder_jobs import cover_targets

        cover_targets(self.execute, scan, targets)
        # Probe the same authorized occurrence as the reader. Without the owner
        # key PostgreSQL can buffer the entire feed and rescan it for every result.
        # LIMIT 1 keeps OFFSET 0 portable to SQLite and the lookup correlated.
        self.execute(
            """DELETE FROM smart_folder_results WHERE user_id=? AND scan_uid=?
               AND NOT EXISTS (SELECT 1 FROM reader_items si WHERE si.owner_id=smart_folder_results.user_id
               AND si.user_id=smart_folder_results.user_id AND si.uid=smart_folder_results.entry_uid
               AND si.status<>'ignored' LIMIT 1 OFFSET 0)""",
            self.key,
        )
        # Preserve the observed delta before replacing the old revision. Live
        # matches need neither temporary misses nor a private copy of every source.
        totals = self.totals(scan, targets)
        self.execute("DELETE FROM smart_folder_scan_scope WHERE user_id=? AND scan_uid=?", self.key)
        self.execute("DELETE FROM smart_folder_results WHERE user_id=? AND scan_uid=? AND matched=0", self.key)
        key = (self.db.user_id, scan["folder_uid"])
        query = "DELETE FROM smart_folder_results WHERE user_id=? AND folder_uid=? AND live=1"
        if targets:
            query += " AND entry_uid IN (" + ",".join("?" for _ in targets) + ")"
        retired = self.execute(query, (*key, *map(str, targets))).rowcount
        folder = get_folder(self.db, UUID(scan["folder_uid"]), connection=self.connection)
        # Removing ignored or expired targets cannot publish a new revision.
        publish = not targets or totals["visited"]
        if publish:
            self.execute("UPDATE smart_folder_results SET live=1 WHERE user_id=? AND scan_uid=?", self.key)
            self.execute(
                "UPDATE smart_folders SET active_revision=?,publication=publication+1 WHERE user_id=? AND uid=?",
                (scan["revision"], *key),
            )
            if folder.independent:
                self.execute(
                    """INSERT INTO smart_folder_local(user_id,folder_uid,entry_uid,is_read,version)
                       SELECT user_id,folder_uid,entry_uid,context_read,0 FROM smart_folder_results
                       WHERE user_id=? AND scan_uid=? AND context_read IS NOT NULL ON CONFLICT DO NOTHING""",
                    self.key,
                )
        FolderReader(self.db, self.connection).refresh(folder.uid, rebuild=not targets)
        if folder.similarity_threshold is not None and (publish or folder.active_revision == folder.rule_revision):
            if publish or retired:
                self.regroup(scan, folder.similarity_threshold, live=True, proposal=proposal)
            else:
                # Every original target expired. Observe counts without
                # changing the grouping of any unrelated live entry.
                totals.update(self.execute(_READER_CLUSTERS + _CLUSTER_TOTALS, key).one)
        elif targets:
            # Progress and deltas describe the affected subset. Group totals
            # describe the published reader, including untouched exact copies.
            counts = """SELECT COUNT(*) AS group_count,COALESCE(SUM(unread),0) AS unread_groups FROM heads"""
            totals.update(self.execute(_HEADS + counts, key).one)
        self.execute(
            "UPDATE smart_folder_scans SET published_counts=? WHERE user_id=? AND scan_uid=?",
            (json.dumps(totals), *self.key),
        )

    def members(self, uid: UUID) -> list[dict[str, Any]]:
        """Read the visible projection without touching article content."""
        return self.execute(
            """SELECT entry_uid,source_uid,period,arrival_seq,read_version,is_history,reasons,stale
               FROM smart_folder_memberships WHERE user_id=? AND folder_uid=?
               ORDER BY arrival_seq DESC,entry_uid""",
            (self.db.user_id, str(uid)),
        ).rows


# A reader row gets its decisions from the occurrence, never the historical
# scan projection. No article body is loaded by a page or by target resolution.
_SUMMARY = """si.uid,si.source_uid,s.name AS source_name,si.title,si.url,si.summary,
    si.published_at,si.arrival_seq,COALESCE(h.is_read,si.is_read) AS shared_read,si.reviewed,
    si.read_version,si.is_read AS source_read,si.read_origin,si.review_writer AS review_version"""
_SOURCE = """ JOIN sources s ON s.user_id=si.owner_id AND s.uid=si.source_uid
               LEFT JOIN reader_shared h ON h.user_id=m.user_id AND h.entry_uid=m.entry_uid"""

# Neither article text nor explanations are needed to establish the visible
# groups. Split stale identities until their next evaluation refreshes the key.
_LIVE_MATCHES = """WITH visible AS (
    SELECT m.user_id,m.folder_uid AS bucket,scan_uid,m.entry_uid,source_uid,arrival_seq,
           group_key,linked_uid,period,revision,content_version,input_version,publication,manual_include,
           CASE WHEN p.version>current_read_version THEN p.version ELSE current_read_version END AS read_version,
           review_writer AS review_version,
           CASE WHEN COALESCE(p.is_read,h.is_read,m.is_read) THEN 0 ELSE 1 END AS unread,
           CASE WHEN linked_uid IS DISTINCT FROM current_article_uid
                OR (content_version<>input_version AND (changed_fields & 8)<>0)
                THEN 1 ELSE ambiguous END AS ambiguous
    FROM smart_folder_memberships m
    LEFT JOIN reader_shared h ON h.user_id=m.user_id AND h.entry_uid=m.entry_uid
    LEFT JOIN smart_folder_local p ON p.user_id=m.user_id AND p.folder_uid=m.folder_uid AND p.entry_uid=m.entry_uid
    WHERE m.user_id=? AND m.folder_uid=?"""
_VISIBLE = _LIVE_MATCHES + ")" + _GROUPED


def _visible_keys(keys: str, *, postgres_probes: bool = False) -> str:
    """Restrict live validation to complete URL keys, never a subset of copies within a key."""
    # On PostgreSQL a semi-join can check every live membership before applying
    # the page keys. Resolve bounded pages and small refreshes into index probes.
    # Keep the set query when a refresh can span the entire folder.
    if postgres_probes:
        return _LIVE_MATCHES + " AND m.group_key = ANY(ARRAY(" + keys + ")))" + _GROUPED
    return _LIVE_MATCHES + " AND m.group_key IN (" + keys + "))" + _GROUPED


_ACTIVE_HEADS = """FROM smart_folder_heads h JOIN smart_folders f
    ON f.user_id=h.user_id AND f.uid=h.bucket AND f.active_revision=h.revision
    WHERE h.user_id=?"""
_FOLDER_HEADS = _ACTIVE_HEADS + " AND h.bucket=?"
_HEADS = "WITH heads AS (SELECT h.*,f.publication " + _FOLDER_HEADS + ")"

# Resolve the direct representative through its indexed exact head. Never let
# an expired or changed representative donate a stale similarity assignment.
_ASSIGNMENTS = """, clustered AS (
    SELECT h.*,v.rank_in_cluster,s.model_key,
           CASE WHEN t.model_key IS NULL THEN h.group_uid ELSE r.group_uid END AS cluster_uid,
           CASE WHEN t.model_key IS NULL THEN h.newest ELSE r.newest END AS cluster_newest,
           CASE WHEN t.model_key IS NULL AND h.manual_include=0 THEN 1 ELSE 0 END AS incomplete
    FROM heads h LEFT JOIN smart_folder_vectors v ON v.user_id=h.user_id AND v.scan_uid=h.scan_uid
         AND v.entry_uid=h.entry_uid AND v.group_uid=h.group_uid
    LEFT JOIN smart_folder_scans s ON s.user_id=v.user_id AND s.scan_uid=v.scan_uid
    LEFT JOIN smart_folder_heads r ON r.user_id=h.user_id AND r.bucket=h.bucket AND r.revision=h.revision
         AND r.group_uid=v.cluster_uid AND r.entry_uid=v.representative_uid
    LEFT JOIN smart_folder_vectors w ON w.user_id=r.user_id AND w.scan_uid=r.scan_uid
         AND w.entry_uid=r.entry_uid AND w.group_uid=r.group_uid AND w.rank_in_cluster=0
         AND w.cluster_uid=r.group_uid AND w.representative_uid=r.entry_uid
    LEFT JOIN smart_folder_scans t ON t.user_id=w.user_id AND t.scan_uid=w.scan_uid AND t.model_key=s.model_key
)"""
_READER_CLUSTERS = _HEADS + _ASSIGNMENTS
_INDEX_HEADS = """INSERT INTO smart_folder_heads
    (user_id,bucket,group_uid,group_key,revision,newest,copies,unread,last_read,reviews,inputs,
     manual_include,scan_uid,entry_uid,head_uid)
    SELECT user_id,bucket,group_uid,COALESCE(group_key,group_uid),revision,newest,copies,unread,
           last_read,reviews,inputs,manual_include,scan_uid,entry_uid,head_uid FROM heads"""


class FolderReader:
    """Use the same live projection and owner transaction for pages and selection checks."""

    def __init__(self, db: WatchlistsDatabase, conn: Any) -> None:
        self.owner = db.user_id
        self.execute = partial(db.backend.execute, connection=conn)
        self.postgres = db.backend.backend_type == BackendType.POSTGRESQL
        reader = _PG_READER if self.postgres else _READER
        self.original = reader.replace("r.", "m.") + _SOURCE
        self.refreshed = False

    def refresh(self, uid: UUID | None, *, rebuild: bool = False) -> None:
        """Consume invalidations once under the owner's lock before reading any derived head."""
        if self.refreshed:
            return
        target = str(uid) if uid else None
        pending = self.execute(
            """SELECT bucket, MIN(group_key) AS first_key, COUNT(*) AS dirty_count
               FROM smart_folder_head_changes WHERE user_id=? AND bucket=COALESCE(?,bucket) GROUP BY bucket""",
            (self.owner, target),
        ).rows
        for change in pending:
            key = (self.owner, change["bucket"])
            dirty = "SELECT group_key FROM smart_folder_head_changes WHERE user_id=? AND bucket=?"
            partial_refresh = bool(change["first_key"]) and not rebuild
            retire = "DELETE FROM smart_folder_heads WHERE user_id=? AND bucket=?"
            if partial_refresh:
                retire += " AND group_key IN (" + dirty + ")"
            params = key * 2 if partial_refresh else key
            self.execute(retire, params)
            probe = self.postgres and change["dirty_count"] <= 200
            visible = _visible_keys(dirty, postgres_probes=probe) if partial_refresh else _VISIBLE
            self.execute(visible + _EXACT + _INDEX_HEADS, params)
            self.execute("DELETE FROM smart_folder_head_changes WHERE user_id=? AND bucket=?", key)
        self.refreshed = True

    def selectors(self) -> dict[str, list[dict[str, Any]]]:
        """Return stable IDs and presentation labels for currently selectable paths."""
        return {
            "watchlists": self.execute(
                "SELECT id,uid,name FROM watchlists WHERE user_id=? AND deleted_at IS NULL ORDER BY name,id",
                (self.owner,),
            ).rows,
            "groups": self.execute(
                "SELECT id,uid,name FROM groups WHERE user_id=? ORDER BY name,id", (self.owner,)
            ).rows,
            "sources": self.execute(
                "SELECT id,uid,name FROM sources WHERE user_id=? ORDER BY name,id", (self.owner,)
            ).rows,
        }

    def summaries(self, uid: UUID | None = None) -> list[dict[str, Any]]:
        """Fetch definitions, progress and live badges in one query even on the navigation path."""
        self.refresh(uid)
        target = str(uid) if uid else None
        # A direct bucket predicate lets a single-folder request skip all
        # other folders in both the exact and similarity branches.
        source = _FOLDER_HEADS if uid else _ACTIVE_HEADS
        params = (self.owner, target) if uid else (self.owner,)
        # Readers with no vectors can sum exact heads directly. Avoid five
        # joins and distinct cluster aggregation on every page and badge read.
        summaries = f"""WITH heads AS (
                 SELECT h.*,f.publication {source}
               ){_ASSIGNMENTS}, vectors AS (
                 SELECT 1 FROM smart_folder_vectors WHERE user_id=? LIMIT 1
               ), counts AS (
                 SELECT bucket AS folder_uid,CAST(SUM(copies) AS BIGINT) AS entries,MAX(last_read) AS last_read,
                        (MAX(incomplete)=1 OR COUNT(DISTINCT model_key)>1) AS grouping_incomplete,
                        SUM(manual_include) AS manual_exact_groups,
                        SUM(unread) AS unread_articles,
                        COUNT(DISTINCT CASE WHEN unread=1 THEN cluster_uid END) AS unread
                 FROM clustered WHERE EXISTS (SELECT 1 FROM vectors) GROUP BY bucket
                 UNION ALL
                 SELECT h.bucket,CAST(SUM(h.copies) AS BIGINT),MAX(h.last_read),
                        MIN(h.manual_include)=0,SUM(h.manual_include),SUM(h.unread),SUM(h.unread)
                 {source} AND NOT EXISTS (SELECT 1 FROM vectors)
                 GROUP BY h.bucket
               ), current_work AS (
                 SELECT o.folder_uid,o.scan_uid,o.processed,o.total,o.state,o.reason_code,o.mode,o.created_at,o.updated_at,
                    MAX(CASE WHEN o.state='completed' AND o.mode='rebuild' THEN o.updated_at END)
                        OVER (PARTITION BY o.folder_uid) AS rebuilt_at,
                    ROW_NUMBER() OVER (PARTITION BY o.folder_uid,o.mode,o.inputs
                        ORDER BY o.created_at DESC,o.scan_uid DESC) AS attempt
                 FROM smart_folder_operations o
                 JOIN smart_folders f ON f.user_id=o.user_id AND f.uid=o.folder_uid AND f.scope_version=o.scope_version
                 JOIN smart_folder_revisions r ON r.user_id=f.user_id AND r.folder_uid=f.uid
                    AND r.revision=f.revision AND r.rule_revision=o.revision
                 WHERE o.user_id=? AND o.folder_uid=COALESCE(?,o.folder_uid) AND o.mode IN ('rebuild','incremental')
                   AND (o.state NOT IN ('failed','cancelled') OR o.inputs='full' OR EXISTS (
                        SELECT 1 FROM smart_folder_uncovered u WHERE u.user_id=o.user_id AND u.scan_uid=o.scan_uid))
               ), work AS (
                 SELECT *,ROW_NUMBER() OVER (PARTITION BY folder_uid ORDER BY
                    CASE WHEN mode='rebuild' AND state<>'completed' THEN 0
                         WHEN state<>'completed' THEN 1 ELSE 2 END,created_at DESC,scan_uid DESC) AS position
                 FROM current_work
                 WHERE state NOT IN ('completed','failed','cancelled')
                    OR (attempt=1 AND (mode='rebuild' OR rebuilt_at IS NULL OR updated_at>rebuilt_at))
               )
               SELECT r.definition,f.active_revision,f.scope_version,f.publication,f.processing_paused,f.filing_paused,
                  g.uid AS grant_uid,g.disclosure AS grant_json,
                  (f.filing_epoch>0 AND f.filing_paused=0 AND NOT EXISTS (
                    SELECT 1 FROM filing_batches b WHERE b.user_id=f.user_id AND b.folder_uid=f.uid
                      AND b.preview_uid IS NOT NULL AND b.seq>f.filing_epoch
                  ) AND (w.rebuilt_at IS NULL OR EXISTS (
                    SELECT 1 FROM smart_folder_memberships m WHERE m.user_id=f.user_id AND m.folder_uid=f.uid
                      AND m.arrival_seq<=f.filing_epoch AND NOT EXISTS (
                        SELECT 1 FROM filing_deliveries d WHERE d.user_id=m.user_id AND d.folder_uid=m.folder_uid
                          AND d.entry_uid=m.entry_uid)
                  ))) AS pending_history,
                  COALESCE(c.unread,0) AS unread,c.entries,c.last_read,
                  COALESCE(c.unread_articles,0) AS unread_articles,c.grouping_incomplete,
                  COALESCE(c.manual_exact_groups,0) AS manual_exact_groups,
                  EXISTS (SELECT 1 FROM smart_folder_rechecks x
                          WHERE x.user_id=f.user_id AND x.folder_uid=f.uid) AS corrections_pending,
                  (SELECT MAX(o.updated_at) FROM smart_folder_operations o
                     WHERE o.user_id=f.user_id AND o.folder_uid=f.uid AND o.state='completed'
                       AND o.mode IN ('rebuild','incremental')) AS last_success_at,
                  w.scan_uid,w.processed,w.total,w.state,w.reason_code,w.rebuilt_at
               FROM smart_folders f JOIN smart_folder_revisions r
                 ON r.user_id=f.user_id AND r.folder_uid=f.uid AND r.revision=f.revision
               LEFT JOIN counts c ON c.folder_uid=f.uid
               LEFT JOIN work w ON w.folder_uid=f.uid AND w.position=1
               LEFT JOIN smart_folder_grants g ON g.user_id=f.user_id AND g.folder_uid=f.uid
                    AND g.revision=r.rule_revision AND g.purpose='ongoing' AND g.revoked=0
               WHERE f.user_id=? AND f.uid=COALESCE(?,f.uid) ORDER BY r.saved_seq DESC"""  # nosec B608
        return self.execute(summaries, (*params, self.owner, *params, self.owner, target, self.owner, target)).rows

    def summary(self, uid: UUID) -> dict[str, Any]:
        """Require ownership even for a folder with no published matches."""
        rows = self.summaries(uid)
        if not rows:
            raise KeyError("folder_not_found")
        return rows[0]

    def sample(self, scan_uid: UUID) -> list[dict[str, Any]]:
        """Load titles for the bounded sample only, using retained copies."""
        return self.execute(
            f"""SELECT {_SUMMARY},m.context_read AS is_read,m.reasons,m.period FROM smart_folder_results m {self.original}
                WHERE m.user_id=? AND m.scan_uid=? AND m.in_window=1 AND si.status<>'ignored'
                ORDER BY si.arrival_seq DESC,si.uid LIMIT 50""",  # nosec B608
            (self.owner, str(scan_uid)),
        ).rows

    def heads(
        self,
        uid: UUID,
        *,
        group_uid: UUID | None = None,
        before: tuple[int, str] | None = None,
        unread_only: bool = False,
        similar: bool = True,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Aggregate all eligible copies before filtering and keyset paging by newest arrival."""
        self.refresh(uid)
        params: list[Any] = [self.owner, str(uid)]
        if group_uid:
            group = "SELECT * FROM heads WHERE group_uid=?"
            return self.execute(_HEADS + group, (*params, str(group_uid))).rows
        if not similar:
            # Read the unique folder once. Joining it to the page can make PostgreSQL
            # sort every matching head before LIMIT instead of seeking idx_head_order.
            query = """WITH current_folder AS (
                SELECT active_revision, publication FROM smart_folders WHERE user_id=? AND uid=?
            )
            SELECT h.*, (SELECT publication FROM current_folder) AS publication,
                   h.group_uid AS cluster_uid, h.newest AS cluster_newest
            FROM smart_folder_heads h
            WHERE h.user_id=? AND h.bucket=? AND h.revision=(SELECT active_revision FROM current_folder)"""
            params *= 2
            if before:
                # Seek directly to the boundary in idx_head_order, then break
                # ties in ascending group order within that arrival sequence.
                query += " AND h.newest<=? AND (h.newest<? OR h.group_uid>?)"
                params.extend((before[0], *before))
            if unread_only:
                query += " AND h.unread=1"
            return self.execute(query + " ORDER BY h.newest DESC,h.group_uid LIMIT ?", (*params, limit)).rows
        query = """, windowed AS (
            SELECT cluster_uid, cluster_newest FROM clustered WHERE 1=1"""
        if before:
            query += " AND (cluster_newest<? OR (cluster_newest=? AND cluster_uid>?))"
            params.extend((before[0], *before))
        query += " GROUP BY cluster_uid,cluster_newest"
        if unread_only:
            query += " HAVING MAX(unread)=1"
        query += """ ORDER BY cluster_newest DESC,cluster_uid LIMIT ?)
            SELECT c.* FROM clustered c JOIN windowed w ON w.cluster_uid=c.cluster_uid
            ORDER BY c.cluster_newest DESC,c.cluster_uid,c.rank_in_cluster,c.group_uid"""
        return self.execute(_READER_CLUSTERS + query, (*params, limit)).rows

    def copies(self, uid: UUID, groups: list[str], *, offset: int, limit: int) -> list[dict[str, Any]]:
        """Fetch a bounded slice per group plus each representative, in one detail query."""
        if not groups:
            return []
        marks = ",".join("?" for _ in groups)
        # Only placeholders vary. Keep the entire set of copies for each selected key.
        keys = "SELECT group_key FROM smart_folder_heads WHERE user_id=? AND bucket=?"
        keys += " AND group_uid IN (" + marks + ")"
        return self.execute(
            _visible_keys(keys, postgres_probes=self.postgres)
            + f""", ranked AS (
                SELECT user_id,scan_uid,entry_uid,group_uid,
                       ROW_NUMBER() OVER (PARTITION BY group_uid ORDER BY arrival_seq DESC,entry_uid) AS position
                FROM grouped WHERE group_uid IN ({marks})
            )
            SELECT {_SUMMARY},COALESCE(p.is_read,h.is_read,si.is_read) AS is_read,p.is_read AS local_read,
                   g.group_uid,m.period,m.reasons,
                   (m.stale OR m.content_version<>m.input_version) AS stale
            FROM ranked g JOIN smart_folder_memberships m ON m.user_id=g.user_id
                 AND m.scan_uid=g.scan_uid AND m.entry_uid=g.entry_uid
            {self.original}
            LEFT JOIN smart_folder_local p ON p.user_id=m.user_id AND p.folder_uid=m.folder_uid AND p.entry_uid=m.entry_uid
            WHERE g.position=1 OR (g.position>? AND g.position<=?)
            ORDER BY g.group_uid,g.position""",  # nosec B608
            (self.owner, str(uid), self.owner, str(uid), *groups, *groups, offset, offset + limit),
        ).rows

    def members(
        self, uid: UUID, *, ids: tuple[UUID, ...] = (), groups: tuple[str, ...] = (), unread_only: bool = False
    ) -> list[dict[str, Any]]:
        """Resolve all represented copies, including already-read members of an unread group."""
        query = """SELECT g.entry_uid AS uid,g.group_uid,g.source_uid,s.name AS source_name,g.period,
                   g.revision,g.content_version,g.input_version FROM grouped g
                   JOIN sources s ON s.user_id=g.user_id AND s.uid=g.source_uid WHERE 1=1"""
        params: list[Any] = [self.owner, str(uid)]
        if ids:
            query += " AND g.entry_uid IN (" + ",".join("?" for _ in ids) + ")"
            params.extend(map(str, ids))
        if groups:
            query += " AND g.group_uid IN (" + ",".join("?" for _ in groups) + ")"
            params.extend(groups)
        if unread_only:
            query += " AND g.group_uid IN (SELECT group_uid FROM grouped WHERE unread=1)"
        return self.execute(
            _VISIBLE + query + " ORDER BY g.arrival_seq DESC,g.entry_uid LIMIT 5001", tuple(params)
        ).rows

    def remember(self, uid: UUID, snapshot: dict[str, Any]) -> UUID:
        """Keep just the page boundary, filter and observation versions for ten minutes."""
        now = datetime.now(timezone.utc)
        token = uuid4()
        self.execute("DELETE FROM smart_folder_pages WHERE user_id=? AND expires_at<=?", (self.owner, now.isoformat()))
        self.execute(
            "INSERT INTO smart_folder_pages(user_id,folder_uid,token,expires_at,snapshot) VALUES(?,?,?,?,?)",
            (self.owner, str(uid), str(token), (now + timedelta(minutes=10)).isoformat(), json.dumps(snapshot)),
        )
        return token

    def observed(self, uid: UUID, token: UUID) -> dict[str, Any]:
        """A token is valid only for one owner's original folder."""
        value = self.execute(
            "SELECT snapshot FROM smart_folder_pages WHERE user_id=? AND folder_uid=? AND token=? AND expires_at>?",
            (self.owner, str(uid), str(token), datetime.now(timezone.utc).isoformat()),
        ).scalar
        if not value:
            raise FolderConflict("stale_folder_page")
        snapshot = json.loads(value)
        if not isinstance(snapshot, dict):
            raise FolderConflict("stale_folder_page")
        return snapshot

    def delete(self, uid: UUID, expected_revision: int) -> None:
        """Cascade only folder-owned data. Verified source and article rows survive."""
        result = self.execute(
            "DELETE FROM smart_folders WHERE user_id=? AND uid=? AND revision=?",
            (self.owner, str(uid), expected_revision),
        )
        if not result.rowcount:
            raise FolderConflict("folder_revision_conflict")
