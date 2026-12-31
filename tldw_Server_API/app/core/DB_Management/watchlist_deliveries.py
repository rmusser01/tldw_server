"""Owner-serialized persistence for feed delivery, decision history and source retention."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from ..Utils.keyword_identity import normalize_keyword_identity
from .backends.base import BackendType, DatabaseBackend
from .watchlist_reader_schema import _add_uid, _begin_upgrade, next_reader_sequence

if TYPE_CHECKING:
    from .Collections_DB import CollectionsDatabase
    from .Watchlists_DB import SourceRow, WatchlistsDatabase


async def owner_organization_metadata(pool: Any, owner: int, org_id: int | None) -> Any:
    """Use the owner's active scope, or first active membership for a background callback."""
    if org_id is not None:
        query = "SELECT metadata FROM organizations WHERE id=? AND is_active"
        parameter = org_id
    else:
        query = """SELECT o.metadata FROM organizations o JOIN org_members m ON m.org_id=o.id
                   WHERE m.user_id=? AND m.status='active' AND o.is_active ORDER BY o.id LIMIT 1"""
        parameter = owner
    if pool is None:
        # Synchronous registration cannot borrow or replace the live event loop's
        # pool. Use one short-lived read connection, without initializing schemas.
        import asyncpg

        from ..AuthNZ.settings import get_settings

        connection = await asyncpg.connect(get_settings().DATABASE_URL, timeout=10)
        try:
            row = await connection.fetchrow(query.replace("?", "$1"), parameter, timeout=10)
        finally:
            await connection.close()
    else:
        row = await pool.fetchone(query, parameter)
    return row["metadata"] if row else None


def ensure_delivery_schema(backend: DatabaseBackend) -> None:
    """Install the inbox, outbox and immutable WebSub bindings once."""
    with backend.transaction() as conn:
        execute = partial(backend.execute, connection=conn)
        if _begin_upgrade(backend, conn, "delivery_claims") is not None:
            execute("ALTER TABLE scrape_runs ADD COLUMN delivery_claim BIGINT")
        retention = _begin_upgrade(backend, conn, "delivery_retention", target=2)
        if retention == 0:
            execute("""CREATE TABLE reader_delivery_positions (
                    user_id TEXT NOT NULL,entry_uid TEXT NOT NULL,batch_seq BIGINT NOT NULL,
                    ordinal INTEGER NOT NULL,archive INTEGER NOT NULL,
                    PRIMARY KEY(user_id,entry_uid))""")
        if retention is not None:
            execute("""CREATE TABLE reader_delivery_pending_positions (
                    user_id TEXT NOT NULL,source_uid TEXT NOT NULL,batch_seq BIGINT NOT NULL,
                    entry_uid TEXT NOT NULL,ordinal INTEGER NOT NULL,
                    PRIMARY KEY(user_id,source_uid,batch_seq,entry_uid))""")
        prior = _begin_upgrade(backend, conn, "deliveries", target=2)
        if retention is not None and prior is None:
            execute("CREATE INDEX idx_delivery_batch ON reader_delivery_inbox(user_id,source_uid,batch_seq)")
        if prior != 0:
            _install_delivery_proof(backend, conn)
        if prior is None:
            return
        if prior == 1:
            _install_delivery_order(execute)
            return
        _add_uid(backend, conn, "feed_websub_subscriptions")
        execute("ALTER TABLE feed_websub_subscriptions ADD COLUMN source_uid TEXT")
        execute("""UPDATE feed_websub_subscriptions SET source_uid = (
            SELECT s.uid FROM sources s WHERE s.user_id = feed_websub_subscriptions.user_id
            AND s.id = feed_websub_subscriptions.source_id AND s.url = feed_websub_subscriptions.topic_url
            AND s.created_at <= feed_websub_subscriptions.created_at
            AND NOT EXISTS (SELECT 1 FROM reader_invalidations x WHERE x.user_id=s.user_id
                            AND x.source_id=s.id))""")
        execute("""CREATE TABLE reader_delivery_inbox (
            user_id TEXT NOT NULL, uid TEXT NOT NULL, source_uid TEXT NOT NULL, subscription_uid TEXT,
            monitor_uid TEXT, run_id BIGINT, started_seq BIGINT NOT NULL, monitors TEXT NOT NULL,
            candidate TEXT NOT NULL, origin TEXT NOT NULL, require_include INTEGER NOT NULL,
            expires_at TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(user_id,uid))""")
        execute("CREATE INDEX idx_delivery_inbox ON reader_delivery_inbox(user_id, attempts, started_seq)")
        execute("""CREATE TABLE reader_delivery_decisions (
            user_id TEXT NOT NULL, source_uid TEXT NOT NULL, delivery_key TEXT NOT NULL,
            monitor_uid TEXT NOT NULL, decision TEXT NOT NULL, item_key TEXT NOT NULL,
            observed_seq BIGINT NOT NULL, decided_seq BIGINT NOT NULL, entry_uid TEXT,
            PRIMARY KEY(user_id, source_uid, delivery_key, monitor_uid))""")
        execute("""CREATE INDEX idx_delivery_history ON reader_delivery_decisions(
            user_id,source_uid,monitor_uid,decided_seq)""")
        execute("""CREATE TABLE reader_delivery_runs (
            user_id TEXT NOT NULL, entry_uid TEXT NOT NULL, monitor_uid TEXT NOT NULL,
            run_id BIGINT NOT NULL, PRIMARY KEY(user_id,entry_uid,run_id))""")
        execute("CREATE INDEX idx_delivery_run ON reader_delivery_runs(user_id,run_id)")
        execute("""CREATE TABLE reader_delivery_links (
            user_id TEXT NOT NULL, entry_uid TEXT NOT NULL, article_uid TEXT NOT NULL,
            article_key TEXT NOT NULL, version BIGINT NOT NULL DEFAULT 1, PRIMARY KEY(user_id,entry_uid))""")
        execute("CREATE INDEX idx_delivery_article ON reader_delivery_links(user_id,article_uid)")
        execute("""CREATE TABLE reader_delivery_events (
            user_id TEXT NOT NULL, entry_uid TEXT NOT NULL, uid TEXT NOT NULL, is_history INTEGER NOT NULL,
            observed_seq BIGINT NOT NULL, PRIMARY KEY(user_id,entry_uid))""")
        execute("""CREATE TABLE reader_delivery_migration (
            user_id TEXT PRIMARY KEY, last_id BIGINT NOT NULL DEFAULT 0, unresolved BIGINT NOT NULL DEFAULT 0,
            complete INTEGER NOT NULL DEFAULT 0)""")
        # Record legacy work before exposing reader readiness to folder writers.
        execute("""INSERT INTO reader_delivery_migration(user_id)
            SELECT DISTINCT user_id FROM feed_websub_subscriptions WHERE state='verified'""")
        execute("""CREATE TABLE reader_delivery_expired (
            user_id TEXT NOT NULL, source_uid TEXT NOT NULL, delivery_key TEXT NOT NULL,
            PRIMARY KEY(user_id, source_uid, delivery_key))""")
        execute("""CREATE INDEX idx_delivery_retention ON scraped_items(user_id,source_uid,arrival_seq)""")
        execute("""CREATE VIEW reader_delivery_provenance AS
            SELECT p.user_id,p.entry_uid,j.id AS job_id,p.monitor_uid,p.run_id,j.watchlist_id
            FROM reader_delivery_runs p
            JOIN scrape_jobs j ON j.user_id=p.user_id AND j.uid=p.monitor_uid
            JOIN scrape_runs r ON r.user_id=p.user_id AND r.monitor_uid=p.monitor_uid AND r.id=p.run_id
            JOIN watchlists w ON w.id=j.watchlist_id AND w.uid=j.watchlist_uid AND w.user_id=j.user_id
            WHERE w.deleted_at IS NULL""")
        _install_delivery_order(execute)
        _install_delivery_proof(backend, conn)


def _install_delivery_proof(backend: DatabaseBackend, conn: Any) -> None:
    """Leave older deliveries unproven. A later link cannot establish an earlier decision."""
    if _begin_upgrade(backend, conn, "delivery_proof") is None:
        return
    execute = partial(backend.execute, connection=conn)
    execute("ALTER TABLE reader_delivery_events ADD COLUMN original_article_uid TEXT")
    execute("ALTER TABLE reader_delivery_events ADD COLUMN original_article_version BIGINT")
    execute("ALTER TABLE reader_delivery_events ADD COLUMN original_link_version BIGINT")
    execute("ALTER TABLE reader_delivery_events ADD COLUMN original_article_key TEXT")


def _install_delivery_order(execute: Any) -> None:
    """Keep original feed order and typed archive boundaries across retries and upgrades."""
    execute("ALTER TABLE reader_delivery_decisions ADD COLUMN history_key TEXT")
    execute("ALTER TABLE reader_delivery_expired ADD COLUMN history_key TEXT")
    execute("ALTER TABLE reader_delivery_migration ADD COLUMN retention_cursor BIGINT NOT NULL DEFAULT 0")
    execute("ALTER TABLE reader_delivery_inbox ADD COLUMN batch_seq BIGINT")
    execute("ALTER TABLE reader_delivery_inbox ADD COLUMN ordinal INTEGER NOT NULL DEFAULT 0")
    execute("CREATE INDEX idx_delivery_batch ON reader_delivery_inbox(user_id,source_uid,batch_seq)")
    execute("ALTER TABLE reader_delivery_events ADD COLUMN batch_seq BIGINT")
    execute("ALTER TABLE reader_delivery_events ADD COLUMN ordinal INTEGER NOT NULL DEFAULT 0")
    execute("""CREATE INDEX idx_delivery_legacy ON scraped_items(user_id,source_uid)
               WHERE ingestion_outcome='ingested' AND substr(delivery_key,1,7)='legacy:'""")


class DeliveryRepository:
    """Execute all mutations for a staged candidate on the caller's transaction."""

    def __init__(self, db: WatchlistsDatabase, connection: Any) -> None:
        self.db = db
        self.conn = connection
        self.owner = db.user_id
        self.execute = partial(db.backend.execute, connection=connection)

    def source(self, uid: str, *, retention: bool = False) -> SourceRow | None:
        """Disabled feeds retain their expiry policy but cannot authorize a delivery."""
        from .Watchlists_DB import SourceRow

        row = self.execute(
            """SELECT id,uid,user_id,name,url,source_type,active,settings_json,last_scraped_at,
                           etag,last_modified,defer_until,status,consec_not_modified,consec_errors,created_at,updated_at
                           FROM sources WHERE user_id=? AND uid=? AND (active=1 OR ?=1) AND source_type='rss'""",
            (self.owner, uid, int(retention)),
        ).first
        if not row:
            return None
        tags = self.execute(
            """SELECT t.name FROM tags t JOIN source_tags st ON st.tag_id=t.id
                            WHERE st.source_id=? AND t.user_id=?""",
            (row["id"], self.owner),
        ).rows
        return SourceRow(**row, tags=[t["name"] for t in tags])

    def subscription(self, source_uid: str, uid: str | None = None, *, monitored: bool = False) -> str | None:
        """Recheck the current generation and lease. Only monitored callbacks may precede verification."""
        row = self.execute(
            """SELECT s.uid,s.expires_at FROM feed_websub_subscriptions s
               WHERE s.user_id=? AND s.source_uid=? AND s.uid=COALESCE(?,s.uid)
                 AND (s.state='verified' OR (?=1 AND s.state IN ('pending','subscribe_failed')))
                 AND NOT EXISTS (SELECT 1 FROM feed_websub_subscriptions newer
                     WHERE newer.user_id=s.user_id AND newer.source_id=s.source_id AND newer.id>s.id)""",
            (self.owner, source_uid, uid, int(bool(uid and monitored))),
        ).first
        if row and (
            not row["expires_at"]
            or datetime.fromisoformat(row["expires_at"]).astimezone(timezone.utc) > datetime.now(timezone.utc)
        ):
            return str(row["uid"])
        return None

    def monitors(self, source: SourceRow) -> dict[str, dict[str, Any]]:
        """Resolve direct, group and tag selectors including paused monitors."""
        groups = {
            r["group_id"]
            for r in self.execute(
                """SELECT group_id FROM reader_source_groups
            WHERE user_id=? AND source_uid=?""",
                (self.owner, source.uid),
            ).rows
        }
        tags = {normalize_keyword_identity(tag) for tag in source.tags}
        jobs = self.execute(
            """SELECT j.id,j.uid,j.scope_json,j.active,j.job_filters_json
            FROM scrape_jobs j JOIN watchlists w ON w.user_id=j.user_id AND w.uid=j.watchlist_uid
            AND w.id=j.watchlist_id AND w.deleted_at IS NULL WHERE j.user_id=?""",
            (self.owner,),
        ).rows
        result = {}
        for job in jobs:
            scope = json.loads(job["scope_json"] or "{}")
            required = {normalize_keyword_identity(str(t)) for t in scope.get("tags") or []}
            if (
                str(source.id) in map(str, scope.get("sources") or scope.get("source_ids") or [])
                or any(str(g) in map(str, groups) for g in scope.get("groups") or scope.get("group_ids") or [])
                or (required and required.issubset(tags))
            ):
                result[job["uid"]] = job
        return result

    def stale(self, uid: str, started_seq: int) -> bool:
        """Reject outstanding work even when an identity was restored."""
        return bool(
            self.execute(
                """SELECT 1 FROM reader_invalidations WHERE user_id=? AND target_uid=?
                          AND invalidated_seq>=?""",
                (self.owner, uid, started_seq),
            ).scalar
        )

    def stage(
        self,
        source: SourceRow,
        candidates: list[dict[str, Any]],
        *,
        subscription_uid: str | None,
        monitor_uid: str | None,
        run_id: int | None,
        origin: str,
        require_include: bool,
        validators: dict[str, Any] | None,
    ) -> list[str]:
        """Persist all candidate/monitor obligations before updating conditional headers."""
        from ..Watchlists.folder_access import rollout_enabled
        from .folder_filing import FilingStore
        from .watchlist_upgrade import require_reviewed

        require_reviewed(self.db, self.conn)
        batch_seq = next_reader_sequence(self.db, self.conn, require_ready=False)
        if candidates and not rollout_enabled(self.owner):
            # Record the gap at intake, even if a worker consumes this inbox after re-enablement.
            FilingStore(self.db, self.conn).fence_rollout(batch_seq)
        seq = batch_seq
        live = self.source(source.uid)
        if not live or live.id != source.id:
            raise KeyError("source_not_found")
        jobs = self.monitors(live)
        if subscription_uid:
            if not self.subscription(source.uid, subscription_uid, monitored=bool(jobs)):
                raise KeyError("subscription_not_active")
            self.execute(
                """UPDATE feed_websub_subscriptions SET last_push_at=? WHERE user_id=? AND uid=?""",
                (datetime.now(timezone.utc).isoformat(), self.owner, subscription_uid),
            )
        if run_id is not None:
            if self.db._require_live_run(self.conn, run_id, source_id=source.id, source_uid=source.uid) != monitor_uid:
                raise KeyError("run_not_found")
            seq = self.execute(
                "SELECT started_seq FROM scrape_runs WHERE user_id=? AND id=?", (self.owner, run_id)
            ).scalar
        monitors = [uid for uid, job in jobs.items() if job["active"]]
        if monitor_uid and monitor_uid not in monitors:
            # A manual run may target an explicit source override.
            if run_id is None:
                raise KeyError("monitor_not_found")
            monitors.append(monitor_uid)
        if not jobs and subscription_uid:
            monitors = [""]
        if not monitors:
            monitors = ["paused"]
        ids = []
        expires = (datetime.now(timezone.utc) + timedelta(days=7)).isoformat()
        if len(candidates) > 1:
            self._stage_positions(source.uid, candidates, batch_seq)
        for ordinal, candidate in enumerate(candidates):
            work_uid = str(uuid4())
            self.execute(
                """INSERT INTO reader_delivery_inbox(user_id,uid,source_uid,subscription_uid,
                 monitor_uid,run_id,started_seq,monitors,candidate,origin,require_include,expires_at,batch_seq,ordinal)
                 VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    self.owner,
                    work_uid,
                    source.uid,
                    subscription_uid,
                    monitor_uid,
                    run_id,
                    seq,
                    json.dumps(monitors),
                    json.dumps(candidate),
                    origin,
                    int(require_include),
                    expires,
                    batch_seq,
                    ordinal,
                ),
            )
            ids.append(work_uid)
        if validators is not None:
            self.execute(
                """UPDATE sources SET etag=?,last_modified=?,consec_not_modified=0,consec_errors=0
                            WHERE user_id=? AND uid=?""",
                (validators.get("etag"), validators.get("last_modified"), self.owner, source.uid),
            )
        return ids

    def _clock(self) -> int:
        """Use one shared clock across the poll and recovery processes."""
        if self.db.backend.backend_type == BackendType.POSTGRESQL:
            return int(self.execute("SELECT CAST(EXTRACT(EPOCH FROM clock_timestamp()) AS BIGINT)").scalar)
        return int(self.execute("SELECT CAST(strftime('%s','now') AS BIGINT)").scalar)

    def claim_poll(self, run_id: int, monitor_uid: str, *, release: bool = False) -> None:
        """Protect all pending work on this run until release or heartbeat expiration."""
        self.execute(
            "UPDATE scrape_runs SET delivery_claim=? WHERE user_id=? AND id=? AND monitor_uid=?",
            (None if release else self._clock() + 90, self.owner, run_id, monitor_uid),
        )

    def pending(self, limit: int, source_uid: str | None = None) -> list[str]:
        """Prioritize untried inputs so one failed input cannot starve a queue."""
        return [
            r["uid"]
            for r in self.execute(
                """SELECT uid FROM reader_delivery_inbox WHERE user_id=?
             AND source_uid=COALESCE(?,source_uid) AND NOT EXISTS (
                SELECT 1 FROM scrape_runs r WHERE r.user_id=reader_delivery_inbox.user_id
                AND r.id=reader_delivery_inbox.run_id AND r.monitor_uid=reader_delivery_inbox.monitor_uid
                AND r.status='running' AND r.delivery_claim>?)
             ORDER BY attempts,started_seq,batch_seq,ordinal,uid LIMIT ?""",
                (self.owner, source_uid, self._clock(), limit),
            ).rows
        ]

    @contextmanager
    def take(self, uid: str, *, recovery: bool = False) -> Iterator[dict[str, Any] | None]:
        """Discard unused ranks after the last candidate. Failures roll back the whole transaction."""
        work = self.execute(
            """DELETE FROM reader_delivery_inbox WHERE user_id=? AND uid=?
                AND (?=0 OR NOT EXISTS (
                   SELECT 1 FROM scrape_runs r WHERE r.user_id=reader_delivery_inbox.user_id
                   AND r.id=reader_delivery_inbox.run_id AND r.monitor_uid=reader_delivery_inbox.monitor_uid
                   AND r.status='running' AND r.delivery_claim>?)) RETURNING *""",
            (self.owner, uid, int(recovery), self._clock() if recovery else 0),
        ).first
        yield work
        if work and work["batch_seq"] is not None:
            batch = (self.owner, work["source_uid"], work["batch_seq"])
            if not self.execute(
                "SELECT 1 FROM reader_delivery_inbox WHERE user_id=? AND source_uid=? AND batch_seq=? LIMIT 1", batch
            ).scalar:
                self.execute(
                    "DELETE FROM reader_delivery_pending_positions WHERE user_id=? AND source_uid=? AND batch_seq=?",
                    batch,
                )

    def seen_keys(self, source_uid: str, monitor_uid: str, limit: int) -> list[str]:
        """Only completed decisions of this monitor can form a history boundary."""
        rows = self.execute(
            """SELECT history_key FROM reader_delivery_decisions WHERE user_id=? AND source_uid=?
                 AND history_key IS NOT NULL
                 AND monitor_uid=? AND decision IN ('include','exclude','flag') ORDER BY decided_seq DESC LIMIT ?""",
            (self.owner, source_uid, monitor_uid, limit),
        ).rows
        return [r["history_key"] for r in rows]

    def decide(
        self,
        source_uid: str,
        key: str,
        item_key: str,
        decisions: dict[str, str],
        seq: int,
        observed: int,
        entry_uid: str | None,
        history_key: str | None,
    ) -> None:
        """Preserve earlier acceptance provenance across subsequent diagnostics."""
        for monitor_uid, decision in decisions.items():
            self.execute(
                """INSERT INTO reader_delivery_decisions(user_id,source_uid,delivery_key,monitor_uid,
                 decision,item_key,observed_seq,decided_seq,entry_uid,history_key) VALUES(?,?,?,?,?,?,?,?,?,?)
                 ON CONFLICT(user_id,source_uid,delivery_key,monitor_uid) DO UPDATE SET
                 decision=excluded.decision,decided_seq=excluded.decided_seq,item_key=excluded.item_key,
                 history_key=COALESCE(excluded.history_key,reader_delivery_decisions.history_key),
                 entry_uid=COALESCE(excluded.entry_uid,reader_delivery_decisions.entry_uid)""",
                (
                    self.owner,
                    source_uid,
                    key,
                    monitor_uid,
                    decision,
                    item_key,
                    observed,
                    seq,
                    entry_uid if decision in {"include", "flag"} else None,
                    history_key,
                ),
            )

    def record(
        self,
        source: SourceRow,
        work: dict[str, Any],
        candidate: dict[str, Any],
        *,
        key: str,
        status: str,
        seq: int,
        tags: list[str],
    ) -> dict[str, Any]:
        """Write a job-independent occurrence or a poll-specific diagnostic."""
        run_id = work["run_id"]
        monitor_uid = work["monitor_uid"] if run_id else None
        return self.execute(
            """INSERT INTO scraped_items(user_id,uid,source_uid,source_id,delivery_key,
            ingestion_outcome,arrival_seq,read_origin,reader_dirty,created_at,run_id,monitor_uid,job_id,
            status,url,title,summary,content,published_at,tags_json,media_id,media_uuid)
            VALUES(?,?,?,?,?,?,?, 'initial',0,?,?,?,(SELECT id FROM scrape_jobs WHERE uid=? AND user_id=?),
            ?,?,?,?,?,?,?,?,?) RETURNING id,uid,url""",
            (
                self.owner,
                str(uuid4()),
                source.uid,
                source.id,
                key,
                status,
                seq,
                candidate.get("created_at") or datetime.now(timezone.utc).isoformat(),
                run_id,
                monitor_uid,
                monitor_uid,
                self.owner,
                status,
                candidate.get("url"),
                candidate.get("title"),
                (candidate.get("summary") or "")[:400] or None,
                candidate.get("content") if status == "ingested" else None,
                candidate.get("published"),
                json.dumps(tags),
                candidate.get("media_id"),
                candidate.get("media_uuid"),
            ),
        ).one

    def publish(
        self,
        source: SourceRow,
        entry: dict[str, Any],
        article_uid: str | None,
        article_key: str,
        item_key: str,
        *,
        history: bool,
        observed: int,
        new_entry: bool = True,
        article_version: int | None = None,
        batch_seq: int | None = None,
        ordinal: int = 0,
    ) -> None:
        """Store provenance and the recoverable event before the legacy seen marker."""
        link_version = None
        if article_uid:
            link_version = self.execute(
                """INSERT INTO reader_delivery_links(user_id,entry_uid,article_uid,article_key)
                VALUES(?,?,?,?) ON CONFLICT(user_id,entry_uid) DO UPDATE SET article_uid=excluded.article_uid,
                article_key=excluded.article_key,version=reader_delivery_links.version+1
                WHERE reader_delivery_links.article_uid<>excluded.article_uid RETURNING version""",
                (self.owner, entry["uid"], article_uid, article_key),
            ).scalar
        if new_entry:
            self.execute(
                """INSERT INTO reader_delivery_events(user_id,entry_uid,uid,is_history,observed_seq,batch_seq,ordinal,
                   original_article_uid,original_article_version,original_link_version,original_article_key)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING""",
                (
                    self.owner,
                    entry["uid"],
                    str(uuid4()),
                    int(history),
                    observed,
                    batch_seq,
                    ordinal,
                    article_uid,
                    article_version,
                    link_version,
                    article_key if article_uid else None,
                ),
            )
        now = datetime.now(timezone.utc).isoformat()
        self.execute(
            """INSERT INTO source_seen_items(source_id,source_uid,item_key,first_seen_at,last_seen_at)
            VALUES(?,?,?,?,?) ON CONFLICT(source_id,item_key) DO UPDATE SET
            source_uid=excluded.source_uid,last_seen_at=excluded.last_seen_at""",
            (source.id, source.uid, item_key, now, now),
        )

    def _stage_positions(self, source_uid: str, candidates: list[dict[str, Any]], batch_seq: int) -> None:
        """Remember live neighbors once per batch, even if they finish before a new item."""
        from ..Watchlists.delivery import resolve_delivery

        known = []
        new_items = False
        for ordinal, candidate in enumerate(candidates):
            if candidate.get("is_history"):
                continue
            identity = resolve_delivery(self, source_uid, candidate)
            if not identity or not identity.canonical:
                continue
            neighbor = identity.entry or identity.legacy
            if neighbor:
                known.append((neighbor["uid"], ordinal))
            else:
                new_items = True
        if new_items:
            for uid, ordinal in known:
                self.execute(
                    """INSERT INTO reader_delivery_pending_positions(user_id,source_uid,batch_seq,entry_uid,ordinal)
                       VALUES(?,?,?,?,?) ON CONFLICT DO NOTHING""",
                    (self.owner, source_uid, batch_seq, uid, ordinal),
                )

    def position_new_entry(self, source_uid: str, uid: str, batch_seq: int, ordinal: int, *, archive: bool) -> None:
        """Publish the batch's surviving neighbors only on its first new live acceptance."""
        if not archive:
            neighbors = self.execute(
                """DELETE FROM reader_delivery_pending_positions WHERE user_id=? AND source_uid=? AND batch_seq=?
                   RETURNING entry_uid,ordinal""",
                (self.owner, source_uid, batch_seq),
            ).rows
            for row in neighbors:
                self._save_position(source_uid, row["entry_uid"], batch_seq, row["ordinal"], archive=False)
        self._save_position(source_uid, uid, batch_seq, ordinal, archive=archive)

    def _save_position(self, source_uid: str, uid: str, batch_seq: int, ordinal: int, *, archive: bool) -> None:
        """An expired neighbor or a stale retry cannot replace the latest retained position."""
        self.execute(
            """INSERT INTO reader_delivery_positions(user_id,entry_uid,batch_seq,ordinal,archive)
               SELECT user_id,uid,?,?,? FROM scraped_items
               WHERE user_id=? AND source_uid=? AND uid=? AND ingestion_outcome='ingested'
               ON CONFLICT(user_id,entry_uid) DO UPDATE SET
               batch_seq=excluded.batch_seq,ordinal=excluded.ordinal,archive=excluded.archive
               WHERE excluded.archive=0 AND excluded.batch_seq>reader_delivery_positions.batch_seq""",
            (batch_seq, ordinal, int(archive), self.owner, source_uid, uid),
        )

    def retention_sources(self, *, limit: int, global_limits: bool) -> list[dict[str, Any]]:
        """Round-robin current owner feeds with retained entries, even with an empty inbox."""
        return self.execute(
            """SELECT s.uid,s.id FROM sources s
               JOIN reader_delivery_migration m ON m.user_id=s.user_id AND m.complete=1
               WHERE s.user_id=? AND s.source_type='rss'
               AND (?=1 OR s.settings_json LIKE ?)
               AND EXISTS(SELECT 1 FROM scraped_items i WHERE i.user_id=s.user_id
                          AND i.source_uid=s.uid AND i.ingestion_outcome='ingested')
               ORDER BY CASE WHEN s.id>m.retention_cursor THEN 0 ELSE 1 END,s.id LIMIT ?""",
            (self.owner, int(global_limits), '%"retention"%', limit),
        ).rows

    def retired_sources(self, limit: int) -> list[str]:
        """Find permanently invalidated identities, including retirements before this upgrade."""
        return [
            row["target_uid"]
            for row in self.execute(
                """SELECT x.target_uid FROM reader_invalidations x
                   WHERE x.user_id=? AND x.source_id IS NOT NULL
                   AND NOT EXISTS (SELECT 1 FROM sources s WHERE s.user_id=x.user_id AND s.uid=x.target_uid)
                   AND NOT EXISTS (SELECT 1 FROM deleted_sources d WHERE d.user_id=x.user_id
                       AND d.source_id=x.source_id AND d.expires_at>?)
                   AND (EXISTS (SELECT 1 FROM scraped_items i WHERE i.user_id=x.user_id
                       AND i.source_uid=x.target_uid AND i.ingestion_outcome<>'unresolved')
                       OR EXISTS (SELECT 1 FROM source_seen_items seen
                           WHERE seen.source_id=x.source_id AND seen.source_uid=x.target_uid))
                   ORDER BY x.invalidated_seq LIMIT ?""",
                (self.owner, datetime.now(timezone.utc).isoformat(), limit),
            ).rows
        ]

    def retire(self, source_uid: str, limit: int) -> list[dict[str, Any]]:
        """Remove one bounded batch while holding the same lock as deletion and restore."""
        rows = self.execute(
            """SELECT i.uid,l.article_uid,l.article_key FROM scraped_items i
               LEFT JOIN reader_delivery_links l ON l.user_id=i.user_id AND l.entry_uid=i.uid
               WHERE i.user_id=? AND i.source_uid=? AND i.ingestion_outcome<>'unresolved' LIMIT ?""",
            (self.owner, source_uid, limit),
        ).rows
        self.execute(
            """DELETE FROM source_seen_items WHERE source_uid=? AND source_id=(
                    SELECT source_id FROM reader_invalidations WHERE user_id=? AND target_uid=?)
               AND item_key IN (SELECT item_key FROM source_seen_items WHERE source_uid=? LIMIT ?)""",
            (source_uid, self.owner, source_uid, source_uid, limit),
        )
        self.execute("DELETE FROM reader_delivery_inbox WHERE user_id=? AND source_uid=?", (self.owner, source_uid))
        self.execute(
            "DELETE FROM reader_delivery_pending_positions WHERE user_id=? AND source_uid=?", (self.owner, source_uid)
        )
        return [row for row in rows if self._remove_occurrence(row)]

    def advance_retention(self, source_id: int) -> None:
        """Allow the next batch to visit feeds beyond this page."""
        self.execute(
            "UPDATE reader_delivery_migration SET retention_cursor=? WHERE user_id=?",
            (source_id, self.owner),
        )

    def expire(self, source_uid: str, *, maximum: int, days: int, limit: int = 250) -> list[dict[str, Any]]:
        """Tombstone expired deliveries so a replay cannot resurrect their content."""
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat() if days else ""
        rows = self.execute(
            """SELECT ranked.uid, ranked.delivery_key, ranked.url,l.article_uid,l.article_key FROM (
              SELECT i.uid,i.delivery_key,i.user_id,i.created_at,i.url,ROW_NUMBER() OVER(
                  ORDER BY COALESCE(p.archive,0),
                           CASE WHEN p.archive=1 THEN -p.batch_seq
                                ELSE COALESCE(p.batch_seq,e.batch_seq,i.arrival_seq) END DESC,
                           COALESCE(p.ordinal,e.ordinal,0),i.arrival_seq DESC) AS position
              FROM scraped_items i LEFT JOIN reader_delivery_events e ON e.user_id=i.user_id AND e.entry_uid=i.uid
              LEFT JOIN reader_delivery_positions p ON p.user_id=i.user_id AND p.entry_uid=i.uid
              WHERE i.user_id=? AND i.source_uid=? AND i.ingestion_outcome='ingested'
            ) ranked LEFT JOIN reader_delivery_links l ON l.user_id=ranked.user_id AND l.entry_uid=ranked.uid
            WHERE (? > 0 AND ranked.position>?) OR ranked.created_at<? LIMIT ?""",
            (self.owner, source_uid, maximum, maximum, cutoff, limit),
        ).rows
        orphaned = []
        for row in rows:
            args = (self.owner, row["uid"])
            key = row["delivery_key"]
            if (
                key.startswith("legacy:")
                and row["url"]
                and self.execute(
                    """SELECT 1 FROM reader_items WHERE owner_id=? AND uid=? AND source_uid=?
                   AND run_id IS NOT NULL AND ingestion_outcome='ingested'""",
                    (*args, source_uid),
                ).scalar
            ):
                key = self._legacy_tombstone(row["url"]) or key
            self.execute(
                """INSERT INTO reader_delivery_expired(user_id,source_uid,delivery_key,history_key)
                VALUES(?,?,?,(SELECT history_key FROM reader_delivery_decisions
                    WHERE user_id=? AND entry_uid=? AND history_key IS NOT NULL LIMIT 1))
                    ON CONFLICT DO NOTHING""",
                (self.owner, source_uid, key, *args),
            )
            if self._remove_occurrence(row):
                orphaned.append(row)
        return orphaned

    def _remove_occurrence(self, row: dict[str, Any]) -> bool:
        """Drop dependent records, reporting only the final unlinked Collections copy."""
        args = (self.owner, row["uid"])
        self.execute("DELETE FROM reader_delivery_positions WHERE user_id=? AND entry_uid=?", args)
        self.execute("DELETE FROM reader_delivery_links WHERE user_id=? AND entry_uid=?", args)
        self.execute("DELETE FROM reader_delivery_events WHERE user_id=? AND entry_uid=?", args)
        self.execute("DELETE FROM reader_delivery_runs WHERE user_id=? AND entry_uid=?", args)
        self.execute("DELETE FROM reader_delivery_decisions WHERE user_id=? AND entry_uid=?", args)
        self.execute("DELETE FROM scraped_items WHERE user_id=? AND uid=?", args)
        return bool(
            row["article_uid"]
            and not self.execute(
                "SELECT 1 FROM reader_delivery_links WHERE user_id=? AND article_uid=?",
                (self.owner, row["article_uid"]),
            ).scalar
        )

    def occurrence(self, source_uid: str, key: str) -> dict[str, Any] | None:
        """Find an accepted occurrence for this precise delivery identity."""
        return self.execute(
            """SELECT i.id,i.uid,i.url,i.media_id,l.article_uid,
                      CASE WHEN LENGTH(TRIM(i.content))>0 THEN 1 ELSE 0 END AS has_content
               FROM scraped_items i LEFT JOIN reader_delivery_links l ON l.user_id=i.user_id AND l.entry_uid=i.uid
               WHERE i.user_id=? AND i.source_uid=? AND i.delivery_key=? AND i.ingestion_outcome='ingested'""",
            (self.owner, source_uid, key),
        ).first

    def guid_conflict(self, source_uid: str, key: str, boundary: str) -> bool:
        """Retain the first URL binding even across rejections and expiration."""
        params = (self.owner, source_uid, key, boundary)
        return bool(
            self.execute(
                """SELECT 1 FROM reader_delivery_decisions
            WHERE user_id=? AND source_uid=? AND delivery_key=? AND history_key<>?
            UNION ALL SELECT 1 FROM reader_delivery_expired
            WHERE user_id=? AND source_uid=? AND delivery_key=? AND history_key<>? LIMIT 1""",
                (*params, *params),
            ).scalar
        )

    def legacy_occurrence(self, source_uid: str, url: str) -> dict[str, Any] | None:
        """Find one verified legacy poll without adopting it during batch staging."""
        rows = self.execute(
            """SELECT id,uid,url,run_id,monitor_uid,arrival_seq,media_id,
               CASE WHEN LENGTH(TRIM(content))>0 THEN 1 ELSE 0 END AS has_content FROM reader_items
               WHERE user_id=? AND owner_id=? AND source_uid=? AND url=? AND ingestion_outcome='ingested'
               AND substr(delivery_key,1,7)='legacy:' AND run_id IS NOT NULL LIMIT 2""",
            (self.owner, self.owner, source_uid, url),
        ).rows
        return rows[0] if len(rows) == 1 else None

    def adopt_legacy(self, source_uid: str, key: str, row: dict[str, Any]) -> None:
        """Bind the verified poll on acceptance without changing read or review state."""
        self.execute(
            "UPDATE scraped_items SET delivery_key=? WHERE user_id=? AND source_uid=? AND uid=?",
            (key, self.owner, source_uid, row["uid"]),
        )
        self.execute(
            """INSERT INTO reader_delivery_runs(user_id,entry_uid,monitor_uid,run_id)
               VALUES(?,?,?,?) ON CONFLICT DO NOTHING""",
            (self.owner, row["uid"], row["monitor_uid"], row["run_id"]),
        )

    @staticmethod
    def _legacy_tombstone(url: str | None) -> str | None:
        """Old polls have URL evidence but no trustworthy stored GUID. Keep only a digest."""
        from ..Watchlists.delivery import article_key

        canonical = article_key(url)
        return "legacy-url:" + hashlib.sha256(canonical.encode()).hexdigest() if canonical else None

    def expiry_match(
        self, source_uid: str, key: str, *, url: str | None = None
    ) -> Literal["delivery", "legacy_url"] | None:
        """Prefer an exact delivery match over weaker evidence from an old poll URL."""
        matches = self.execute(
            """SELECT delivery_key FROM reader_delivery_expired WHERE user_id=? AND source_uid=?
                             AND delivery_key IN (?,?)""",
            (self.owner, source_uid, key, self._legacy_tombstone(url)),
        ).rows
        if any(row["delivery_key"] == key for row in matches):
            return "delivery"
        return "legacy_url" if matches else None

    def unresolved_article(self, source: SourceRow, url: str | None) -> bool:
        """Withhold future-only automation for an exact owner archive hit without rebinding it."""
        if not url:
            return False
        return bool(
            self.execute(
                """SELECT 1 FROM scraped_items i JOIN reader_upgrade_history h
               ON h.user_id=i.user_id AND h.entry_uid=i.uid
               WHERE i.user_id=? AND i.source_id=? AND i.ingestion_outcome='unresolved'
               AND (i.source_uid IS NULL OR i.source_uid=?) AND i.created_at>=? AND i.url=? LIMIT 1""",
                (self.owner, source.id, source.uid, source.created_at, url),
            ).scalar
        )

    def seen_item(self, source_uid: str, item_key: str) -> bool:
        """Require evidence for this owner's original source and the candidate's own GUID."""
        return bool(
            self.execute(
                """SELECT 1 FROM source_seen_items i JOIN sources s ON s.id=i.source_id AND s.uid=i.source_uid
               WHERE s.user_id=? AND s.uid=? AND i.item_key=?""",
                (self.owner, source_uid, item_key),
            ).scalar
        )

    def first_observation(self, source_uid: str, key: str) -> int | None:
        """An earlier rejection or missing input makes a later acceptance historical."""
        observed = self.execute(
            """SELECT MIN(observed_seq) FROM reader_delivery_decisions
                            WHERE user_id=? AND source_uid=? AND delivery_key=?""",
            (self.owner, source_uid, key),
        ).scalar
        return int(observed) if observed is not None else None

    def ambiguous(self, source_uid: str, key: str, canonical: str) -> bool:
        """Different GUIDs on a reused article URL cannot prove correspondence."""
        return bool(
            self.execute(
                """SELECT 1 FROM reader_delivery_links l JOIN scraped_items i ON
              i.uid=l.entry_uid AND i.user_id=l.user_id WHERE l.user_id=? AND i.source_uid=?
              AND l.article_key=? AND i.delivery_key<>?""",
                (self.owner, source_uid, canonical, key),
            ).scalar
        )

    def enrich(self, uid: str, candidate: dict[str, Any]) -> None:
        """Only fill missing information, leaving read and review state intact."""
        self.execute(
            """UPDATE scraped_items SET title=COALESCE(NULLIF(title,''),?),
                 summary=COALESCE(NULLIF(summary,''),?),content=COALESCE(NULLIF(content,''),?),
                 media_id=COALESCE(media_id,?),media_uuid=COALESCE(media_uuid,?),
                 published_at=COALESCE(published_at,?) WHERE user_id=? AND uid=?""",
            (
                candidate.get("title"),
                candidate.get("summary"),
                candidate.get("content"),
                candidate.get("media_id"),
                candidate.get("media_uuid"),
                candidate.get("published"),
                self.owner,
                uid,
            ),
        )

    def poll(self, work: dict[str, Any], entry_uid: str, job_id: int) -> bool:
        """Bind one output per monitor. A push does not consume the first poll output."""
        if self.execute(
            """SELECT 1 FROM reader_delivery_runs p
            JOIN reader_delivery_decisions d ON d.user_id=p.user_id AND d.entry_uid=p.entry_uid
                AND d.monitor_uid=p.monitor_uid
            JOIN source_seen_items s ON s.source_uid=d.source_uid AND s.item_key=d.item_key
            WHERE p.user_id=? AND p.entry_uid=? AND p.monitor_uid=?""",
            (self.owner, entry_uid, work["monitor_uid"]),
        ).scalar:
            return False
        inserted = self.execute(
            """INSERT INTO reader_delivery_runs(user_id,entry_uid,monitor_uid,run_id)
                 VALUES(?,?,?,?) ON CONFLICT DO NOTHING RETURNING entry_uid""",
            (self.owner, entry_uid, work["monitor_uid"], work["run_id"]),
        ).scalar
        if inserted:
            self.execute(
                """UPDATE scraped_items SET run_id=?,job_id=?,monitor_uid=?
                 WHERE user_id=? AND uid=? AND run_id IS NULL""",
                (work["run_id"], job_id, work["monitor_uid"], self.owner, entry_uid),
            )
        return bool(inserted)

    def unreported(self, source_uid: str, monitor_uid: str, limit: int) -> list[dict[str, Any]]:
        """Find an accepting monitor's outstanding output when the shared feed returns 304."""
        return self.execute(
            """SELECT i.id,i.uid FROM reader_delivery_decisions d JOIN reader_items i
                 ON i.owner_id=d.user_id AND i.uid=d.entry_uid AND i.source_uid=d.source_uid
                 WHERE d.user_id=? AND d.source_uid=? AND d.monitor_uid=?
                   AND d.decision IN ('include','flag') AND i.ingestion_outcome='ingested'
                   AND NOT EXISTS(SELECT 1 FROM reader_delivery_runs r WHERE r.user_id=d.user_id
                                  AND r.entry_uid=d.entry_uid AND r.monitor_uid=d.monitor_uid)
                   AND NOT EXISTS(SELECT 1 FROM reader_invalidations x WHERE x.user_id=d.user_id
                                  AND x.target_uid IN (d.source_uid,d.monitor_uid)
                                  AND x.invalidated_seq>=d.decided_seq)
                 ORDER BY d.decided_seq LIMIT ?""",
            (self.owner, source_uid, monitor_uid, limit),
        ).rows

    def poll_job(self, work: dict[str, Any], source: SourceRow) -> dict[str, Any] | None:
        """Validate cancellation and source fences, including manually scoped runs."""
        return self.execute(
            """SELECT j.id,j.uid,j.active,j.job_filters_json FROM reader_active_runs r
             JOIN scrape_jobs j ON j.uid=r.monitor_uid AND j.user_id=r.user_id
             WHERE r.user_id=? AND r.id=? AND r.monitor_uid=? AND r.started_seq=?
             AND NOT EXISTS(SELECT 1 FROM reader_invalidations x WHERE x.user_id=r.user_id
             AND x.source_id=? AND x.invalidated_seq>=r.started_seq)""",
            (self.owner, work["run_id"], work["monitor_uid"], work["started_seq"], source.id),
        ).first

    def legacy_batch(self, collections: CollectionsDatabase, connection: Any, limit: int) -> list[dict[str, Any]]:
        """Read only historical WebSub candidates after the saved owner cursor."""
        cursor = self.execute(
            """INSERT INTO reader_delivery_migration(user_id) VALUES(?)
            ON CONFLICT(user_id) DO UPDATE SET user_id=excluded.user_id RETURNING last_id,complete""",
            (self.owner,),
        ).one
        if cursor["complete"]:
            return []
        return collections.backend.execute(
            """SELECT id,uid,url,canonical_url,title,summary,published_at,
              source_id,origin_id,metadata_json,created_at,read_at,status FROM content_items
              WHERE user_id=? AND id>? AND origin='feed' AND origin_type='rss'
              AND metadata_json LIKE ? ORDER BY id LIMIT ?""",
            (self.owner, cursor["last_id"], '%"websub_push"%', limit),
            connection=connection,
        ).rows

    def legacy_source(self, row: dict[str, Any], item_key: str) -> SourceRow | None:
        """Require a matching topic, callback lifetime and independent seen evidence."""
        if not row["source_id"] or row["source_id"] != row["origin_id"]:
            return None
        source_uid = self.execute(
            """SELECT s.uid FROM sources s JOIN feed_websub_subscriptions sub
             ON sub.user_id=s.user_id AND sub.source_uid=s.uid AND sub.source_id=s.id AND sub.topic_url=s.url
             JOIN source_seen_items seen ON seen.source_id=s.id AND seen.item_key=?
             WHERE s.user_id=? AND s.id=? AND s.created_at<=sub.created_at AND sub.created_at<=?
             AND sub.state='verified' AND (sub.expires_at IS NULL OR sub.expires_at>=?)
             AND (seen.source_uid=s.uid OR (seen.source_uid IS NULL AND s.updated_at<=?))
             AND seen.first_seen_at>=sub.created_at AND seen.last_seen_at>=?
             AND NOT EXISTS(SELECT 1 FROM reader_invalidations x WHERE x.user_id=s.user_id AND x.source_id=s.id)
             AND NOT EXISTS(SELECT 1 FROM scraped_items i WHERE i.user_id=s.user_id AND i.source_uid=s.uid AND i.url=?)
             LIMIT 1""",
            (
                item_key,
                self.owner,
                row["source_id"],
                row["created_at"],
                row["created_at"],
                row["created_at"],
                row["created_at"],
                row["url"],
            ),
        ).scalar
        return self.source(source_uid) if source_uid else None

    def historical_read(self, uid: str, is_read: bool) -> None:
        """Carry forward a verified counterpart's read intent without certifying review."""
        self.execute(
            """UPDATE scraped_items SET is_read=?,read_origin='legacy'
                       WHERE uid=? AND user_id=? AND read_version=0""",
            (is_read, uid, self.owner),
        )

    def advance(self, last_id: int, unresolved: int, finished: bool) -> None:
        """Commit the checkpoint and unresolved count with the restored entries."""
        self.execute(
            """UPDATE reader_delivery_migration SET last_id=CASE WHEN ?>last_id THEN ? ELSE last_id END,
                     unresolved=unresolved+?,complete=? WHERE user_id=?""",
            (last_id, last_id, unresolved, int(finished), self.owner),
        )

    def migrated(self) -> bool:
        """Check whether old push-only records have been reconciled for this owner."""
        return bool(
            self.execute("SELECT complete FROM reader_delivery_migration WHERE user_id=?", (self.owner,)).scalar
        )

    def retry(self, uid: str) -> None:
        """Move an unsuccessful inbox record behind other work."""
        self.execute(
            """UPDATE reader_delivery_inbox SET attempts=attempts+1 WHERE user_id=? AND uid=?""", (self.owner, uid)
        )
