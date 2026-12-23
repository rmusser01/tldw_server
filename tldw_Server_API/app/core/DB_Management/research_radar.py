"""Durable, owner-scoped Research Radar state in the Watchlists content database."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

if TYPE_CHECKING:
    from collections.abc import Iterator

    from .backends.base import DatabaseBackend
    from .Watchlists_DB import WatchlistsDatabase


def _encode(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_encode(value).encode()).hexdigest()


def evidence_id(work: str, record: dict[str, Any]) -> str:
    """Name what the evidence says. Providers move update dates without changing any content."""
    metadata = {k: v for k, v in (record.get("metadata") or {}).items() if k not in _BOOKKEEPING}
    return _digest([work, {**{k: v for k, v in record.items() if k not in _BOOKKEEPING}, "metadata": metadata}])


_BOOKKEEPING = {"updated_at", "adapter_version"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS radar_owners (owner_id TEXT PRIMARY KEY)",
    "CREATE TABLE IF NOT EXISTS radar_citation_epochs (owner_id TEXT PRIMARY KEY, epoch TEXT NOT NULL)",
    """CREATE TABLE IF NOT EXISTS radar_monitors (
        owner_id TEXT NOT NULL, id TEXT NOT NULL, job_id BIGINT NOT NULL, watchlist_id BIGINT NOT NULL,
        revision INTEGER NOT NULL, epoch INTEGER NOT NULL, status TEXT NOT NULL, generation TEXT,
        confirmation TEXT NOT NULL, request_hash TEXT NOT NULL, spec_json TEXT NOT NULL, due_at TEXT,
        health_json TEXT NOT NULL, PRIMARY KEY(owner_id,id), UNIQUE(owner_id,job_id), UNIQUE(owner_id,confirmation))""",
    """CREATE TABLE IF NOT EXISTS radar_revisions (
        owner_id TEXT NOT NULL, monitor_id TEXT NOT NULL, revision INTEGER NOT NULL, spec_json TEXT NOT NULL,
        created_at TEXT NOT NULL, PRIMARY KEY(owner_id,monitor_id,revision))""",
    """CREATE TABLE IF NOT EXISTS radar_progress (
        owner_id TEXT NOT NULL, monitor_id TEXT NOT NULL, epoch INTEGER NOT NULL, provider TEXT NOT NULL,
        version INTEGER NOT NULL, state_json TEXT NOT NULL, PRIMARY KEY(owner_id,monitor_id,epoch,provider))""",
    """CREATE TABLE IF NOT EXISTS radar_seen (
        owner_id TEXT NOT NULL, monitor_id TEXT NOT NULL, provider TEXT NOT NULL, record_id TEXT NOT NULL,
        PRIMARY KEY(owner_id,monitor_id,provider,record_id))""",
    """CREATE TABLE IF NOT EXISTS radar_receipts (
        owner_id TEXT NOT NULL, monitor_id TEXT NOT NULL, generation TEXT NOT NULL, slot TEXT NOT NULL,
        trigger_kind TEXT NOT NULL, run_id BIGINT, status TEXT NOT NULL, updated_at TEXT NOT NULL,
        attempts INTEGER NOT NULL DEFAULT 0, overdue_at TEXT, recovered_at TEXT,
        PRIMARY KEY(owner_id,monitor_id,generation,slot), UNIQUE(owner_id,run_id))""",
    """CREATE TABLE IF NOT EXISTS radar_works (
        owner_id TEXT NOT NULL, id TEXT NOT NULL, title TEXT NOT NULL, hint TEXT NOT NULL,
        review INTEGER NOT NULL, PRIMARY KEY(owner_id,id))""",
    "CREATE INDEX IF NOT EXISTS ix_radar_hint ON radar_works(owner_id,hint)",
    """CREATE TABLE IF NOT EXISTS radar_aliases (
        owner_id TEXT NOT NULL, kind TEXT NOT NULL, value TEXT NOT NULL, work_id TEXT NOT NULL,
        PRIMARY KEY(owner_id,kind,value))""",
    "CREATE INDEX IF NOT EXISTS ix_radar_work ON radar_aliases(owner_id,work_id)",
    """CREATE TABLE IF NOT EXISTS radar_observations (
        owner_id TEXT NOT NULL, id TEXT NOT NULL, work_id TEXT NOT NULL, provider TEXT NOT NULL,
        evidence_json TEXT NOT NULL, discovered_at TEXT NOT NULL, PRIMARY KEY(owner_id,id))""",
    """CREATE TABLE IF NOT EXISTS radar_members (
        owner_id TEXT NOT NULL, id TEXT NOT NULL, watchlist_id BIGINT NOT NULL, work_id TEXT NOT NULL,
        triage TEXT NOT NULL, first_seen TEXT NOT NULL, eligible INTEGER NOT NULL,
        PRIMARY KEY(owner_id,id), UNIQUE(owner_id,watchlist_id,work_id))""",
    "CREATE INDEX IF NOT EXISTS ix_radar_members ON radar_members(owner_id,watchlist_id,first_seen,id)",
    """CREATE TABLE IF NOT EXISTS radar_links (
        owner_id TEXT NOT NULL, monitor_id TEXT NOT NULL, revision INTEGER NOT NULL,
        match_id TEXT NOT NULL, observation_id TEXT NOT NULL,
        PRIMARY KEY(owner_id,monitor_id,revision,match_id,observation_id))""",
    # SQLite needs every joined column here. Otherwise it reads all of an owner's links for each paper.
    "DROP INDEX IF EXISTS ix_radar_links",
    """CREATE INDEX IF NOT EXISTS ix_radar_match_links
       ON radar_links(owner_id,match_id,observation_id,monitor_id,revision)""",
    """CREATE TABLE IF NOT EXISTS radar_run_matches (
        owner_id TEXT NOT NULL, monitor_id TEXT NOT NULL, run_id BIGINT NOT NULL,
        match_id TEXT NOT NULL, is_new INTEGER NOT NULL, PRIMARY KEY(owner_id,run_id,match_id))""",
    """CREATE TABLE IF NOT EXISTS radar_feedback (
        owner_id TEXT NOT NULL, match_id TEXT NOT NULL, rating TEXT NOT NULL CHECK (rating IN ('relevant','irrelevant')),
        PRIMARY KEY(owner_id,match_id))""",
    """CREATE TABLE IF NOT EXISTS radar_intents (
        owner_id TEXT NOT NULL, match_id TEXT NOT NULL, observation_id TEXT NOT NULL, created_at TEXT NOT NULL,
        PRIMARY KEY(owner_id,match_id,observation_id))""",
)


def ensure_radar_schema(backend: Any) -> None:
    """Apply additive, portable DDL to an existing content catalog."""
    from .research_radar_briefings import BRIEFING_SCHEMA
    from .research_radar_cards import CARD_SCHEMA
    from .research_radar_handoff import HANDOFF_SCHEMA

    with backend.transaction() as conn:
        for statement in (*_SCHEMA, *CARD_SCHEMA, *BRIEFING_SCHEMA, *HANDOFF_SCHEMA):
            backend.execute(statement, (), connection=conn)


_ACTIVITY = """SELECT
    EXISTS(SELECT 1 FROM radar_monitors WHERE owner_id=?) AS used,
    EXISTS(SELECT 1 FROM radar_monitors m
        JOIN scrape_jobs j ON j.user_id=m.owner_id AND j.id=m.job_id
        JOIN watchlists w ON w.user_id=j.user_id AND w.id=j.watchlist_id
        WHERE m.owner_id=? AND (m.status='pending'
            OR (m.status='active' AND m.due_at<=? AND j.active=1 AND w.status='active'))) AS overdue,
    EXISTS(SELECT 1 FROM radar_briefings WHERE owner_id=? AND state='pending' AND retry_at<=?) AS unsent"""


def radar_activity(owner: int, store: Path | DatabaseBackend, at: datetime) -> tuple[bool, bool]:
    """Report whether an owner uses Radar, and whether a sweep has work to do for them now.

    Every account is asked once a minute. Opening a normal store would keep one connection per
    thread for each of them, so a SQLite file is read here and closed again, without migrating it.
    """
    args = (str(owner), str(owner), at.isoformat(), str(owner), at.isoformat())
    if isinstance(store, Path):
        with closing(sqlite3.connect(f"{store.as_uri()}?mode=ro", uri=True)) as conn:
            names = "SELECT 1 FROM sqlite_master WHERE type='table' AND name='radar_briefings'"
            row = conn.execute(_ACTIVITY, args).fetchone() if conn.execute(names).fetchone() else None
            used, overdue, unsent = row or (False, False, False)
    else:
        if not store.execute("SELECT to_regclass('public.radar_briefings') AS present").rows[0]["present"]:
            return False, False
        found = store.execute(_ACTIVITY, args).rows[0]
        used, overdue, unsent = found["used"], found["overdue"], found["unsent"]
    return bool(used), bool(overdue or unsent)


class RadarCatalog:
    """Serialize mutations per owner. No remote calls inside a transaction."""

    def __init__(self, db: WatchlistsDatabase):
        self.db = db
        self.owner = str(db.user_id)

    def _sql(self, conn: Any, statement: str, *args: Any) -> Any:
        return self.db.backend.execute(statement, (self.owner, *args), connection=conn)

    @contextmanager
    def _write(self) -> Iterator[Any]:
        # PostgreSQL locks this row through commit. SQLite uses BEGIN IMMEDIATE.
        with self.db.transaction() as conn:
            self._sql(
                conn,
                """INSERT INTO radar_owners(owner_id) VALUES (?)
                       ON CONFLICT(owner_id) DO UPDATE SET owner_id=excluded.owner_id""",
            )
            yield conn


class RadarStore(RadarCatalog):
    """Own monitor revisions, provider checkpoints and Watchlist memberships."""

    @staticmethod
    def _public(row: Any) -> dict[str, Any]:
        if not row:
            raise KeyError("monitor_not_found")
        data = dict(row)
        data.pop("confirmation")
        data.pop("request_hash")
        data.pop("owner_id")
        data["spec"] = json.loads(data.pop("spec_json"))
        data["health"] = json.loads(data.pop("health_json"))
        data["next_run_at"] = data.pop("due_at")
        return data

    def get(self, monitor_id: str, conn: Any = None) -> dict[str, Any]:
        """Read a monitor without continuation credentials or confirmation keys."""
        return self._public(self._sql(conn, "SELECT * FROM radar_monitors WHERE owner_id=? AND id=?", monitor_id).first)

    def for_job(self, job_id: int) -> dict[str, Any] | None:
        row = self._sql(None, "SELECT * FROM radar_monitors WHERE owner_id=? AND job_id=?", job_id).first
        return self._public(row) if row else None

    def list_monitors(self, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        """Add each Watchlist's name, and whether its archive or job state lets the monitor run."""
        return [
            self._public(row)
            for row in self._sql(
                None,
                """SELECT m.*, w.name AS watchlist_name,
                       CASE WHEN j.active=1 AND w.status='active' AND w.deleted_at IS NULL
                       THEN 1 ELSE 0 END AS runnable
                   FROM radar_monitors m
                   LEFT JOIN scrape_jobs j ON j.user_id=m.owner_id AND j.id=m.job_id
                   LEFT JOIN watchlists w ON w.user_id=m.owner_id AND w.id=m.watchlist_id
                   WHERE m.owner_id=? ORDER BY m.id LIMIT ? OFFSET ?""",
                limit,
                offset,
            ).rows
        ]

    @staticmethod
    def _schedule(spec: dict[str, Any]) -> dict[str, Any]:
        hour, minute = map(int, spec["schedule"]["local_time"].split(":"))
        return {"schedule_expr": f"{minute} {hour} * * *", "schedule_timezone": spec["schedule"]["timezone"]}

    def citation_epoch(self, conn: Any = None) -> str:
        """Read the owner's latest purge fence without retaining any deleted paper identifiers."""
        row = self._sql(conn, "SELECT epoch FROM radar_citation_epochs WHERE owner_id=?").first
        return row["epoch"] if row else ""

    def confirmed(self, spec: dict[str, Any], key: str) -> dict[str, Any] | None:
        """Return an already verified confirmation even if its proof has since expired."""
        old = self._sql(None, "SELECT * FROM radar_monitors WHERE owner_id=? AND confirmation=?", _digest(key)).first
        if old and old["request_hash"] != _digest(spec):
            raise RuntimeError("confirmation_conflict")
        return self._public(old) if old else None

    def create(
        self, spec: dict[str, Any], key: str | list[str], *, citation_epoch: str | None = None
    ) -> dict[str, Any]:
        """Reserve a single job and confirmation before attaching a schedule."""
        with self._write() as conn:
            old = self._sql(
                conn, "SELECT * FROM radar_monitors WHERE owner_id=? AND confirmation=?", _digest(key)
            ).first
            if old:
                if old["request_hash"] != _digest(spec):
                    raise RuntimeError("confirmation_conflict")
                return self._public(old)
            if spec.get("citation"):
                if citation_epoch != self.citation_epoch(conn):
                    raise ValueError("preview_expired")
                self.require_citation(spec, conn)
            wl = self.db.get_watchlist(spec["watchlist_id"], connection=conn)
            if wl.status != "active":
                raise RuntimeError("inactive_watchlist")
            mid = uuid4().hex
            job = self.db.create_job(
                name=f"Research Radar {mid[:12]}",
                description=None,
                watchlist_id=wl.id,
                scope_json=_encode({"academic_monitor_id": mid}),
                active=True,
                max_concurrency=1,
                per_host_delay_ms=None,
                retry_policy_json=None,
                output_prefs_json=None,
                connection=conn,
                **self._schedule(spec),
            )
            self._sql(
                conn,
                """INSERT INTO radar_monitors
                (owner_id,id,job_id,watchlist_id,revision,epoch,status,confirmation,request_hash,spec_json,health_json)
                VALUES (?,?,?,?,1,1,'pending',?,?,?,'{}')""",
                mid,
                job.id,
                wl.id,
                _digest(key),
                _digest(spec),
                _encode(spec),
            )
            self._sql(conn, "INSERT INTO radar_revisions VALUES (?,?,1,?,?)", mid, _encode(spec), _now())
            return self.get(mid, conn)

    def change(self, mid: str, revision: int, spec: dict[str, Any], status: str) -> dict[str, Any]:
        """Invalidate all in-flight admissions and only reset collection for new criteria."""
        with self._write() as conn:
            old = self.get(mid, conn)
            if old["revision"] != revision or old["watchlist_id"] != spec["watchlist_id"]:
                raise RuntimeError("stale_revision")
            job = self.db.get_job(old["job_id"], connection=conn)
            patch = {**self._schedule(spec), "active": status == "pending"}
            self.db.update_job(job.id, patch, expected_job=job, connection=conn)
            reset = any(old["spec"].get(k) != spec.get(k) for k in ("query", "confirmed_ids"))
            if reset:
                self._sql(conn, "DELETE FROM radar_seen WHERE owner_id=? AND monitor_id=?", mid)
            if status == "deleted":
                from .research_radar_briefings import cover

                cover(self, conn, mid, "cancelled")
            self._sql(
                conn,
                """UPDATE radar_briefings SET state='cancelled'
                WHERE owner_id=? AND monitor_id=? AND state='pending'""",
                mid,
            )
            self.db.backend.execute(
                """UPDATE radar_monitors SET revision=revision+1,epoch=epoch+?,status=?,
                spec_json=?,due_at=NULL,health_json=? WHERE owner_id=? AND id=?""",
                (int(reset), status, _encode(spec), _encode({} if reset else old["health"]), self.owner, mid),
                connection=conn,
            )
            self._sql(conn, "INSERT INTO radar_revisions VALUES (?,?,?,?,?)", mid, revision + 1, _encode(spec), _now())
            return self.get(mid, conn)

    def activate(self, mid: str, revision: int, generation: str, due: str) -> dict[str, Any]:
        """Publish only the generation verified by the attachment reconciler."""
        with self._write() as conn:
            row = self.get(mid, conn)
            job = self.db.get_job(row["job_id"], connection=conn)
            if row["revision"] != revision or job.wf_schedule_id != generation or not job.active:
                raise RuntimeError("stale_attachment")
            self.db.backend.execute(
                """UPDATE radar_monitors SET status='active',generation=?,due_at=?
                WHERE owner_id=? AND id=? AND status='pending'""",
                (generation, due, self.owner, mid),
                connection=conn,
            )
            return self.get(mid, conn)

    def purge(self, mid: str, revision: int) -> dict[str, Any]:
        """Remove only this archived monitor and history without remaining references."""
        with self._write() as conn:
            row = self.get(mid, conn)
            if row["status"] != "deleted" or row["revision"] != revision:
                raise RuntimeError("archive_before_purge")
            # A delayed confirmation must not recreate a deleted monitor or reuse removed evidence.
            self._sql(
                conn,
                """INSERT INTO radar_citation_epochs(owner_id,epoch) VALUES (?,?)
                ON CONFLICT(owner_id) DO UPDATE SET epoch=excluded.epoch""",
                uuid4().hex,
            )
            for statement in (
                "DELETE FROM radar_links WHERE owner_id=? AND monitor_id=?",
                "DELETE FROM radar_coverage WHERE owner_id=? AND monitor_id=?",
                "DELETE FROM radar_briefings WHERE owner_id=? AND monitor_id=?",
                "DELETE FROM radar_run_matches WHERE owner_id=? AND monitor_id=?",
                "DELETE FROM radar_progress WHERE owner_id=? AND monitor_id=?",
                "DELETE FROM radar_seen WHERE owner_id=? AND monitor_id=?",
                "DELETE FROM radar_receipts WHERE owner_id=? AND monitor_id=?",
                "DELETE FROM radar_revisions WHERE owner_id=? AND monitor_id=?",
                "DELETE FROM radar_monitors WHERE owner_id=? AND id=?",
            ):
                self._sql(conn, statement, mid)
            for statement in (
                """DELETE FROM radar_intents WHERE owner_id=? AND NOT EXISTS
                    (SELECT 1 FROM radar_links l WHERE l.owner_id=radar_intents.owner_id
                    AND l.match_id=radar_intents.match_id AND l.observation_id=radar_intents.observation_id)""",
                """DELETE FROM radar_members WHERE owner_id=? AND NOT EXISTS
                    (SELECT 1 FROM radar_links l WHERE l.owner_id=radar_members.owner_id AND l.match_id=radar_members.id)""",
                """DELETE FROM radar_feedback WHERE owner_id=? AND NOT EXISTS
                    (SELECT 1 FROM radar_members m WHERE m.owner_id=radar_feedback.owner_id AND m.id=radar_feedback.match_id)""",
                """DELETE FROM radar_observations WHERE owner_id=? AND NOT EXISTS
                    (SELECT 1 FROM radar_links l WHERE l.owner_id=radar_observations.owner_id
                    AND l.observation_id=radar_observations.id)""",
                """DELETE FROM radar_works WHERE owner_id=? AND NOT EXISTS
                    (SELECT 1 FROM radar_members m WHERE m.owner_id=radar_works.owner_id AND m.work_id=radar_works.id)""",
                """DELETE FROM radar_imports WHERE owner_id=? AND NOT EXISTS
                    (SELECT 1 FROM radar_works w WHERE w.owner_id=radar_imports.owner_id AND w.id=radar_imports.work_id)""",
                """DELETE FROM radar_attachments WHERE owner_id=? AND NOT EXISTS
                    (SELECT 1 FROM radar_links l WHERE l.owner_id=radar_attachments.owner_id
                     AND l.match_id=radar_attachments.match_id AND l.observation_id=radar_attachments.observation_id)""",
                """DELETE FROM radar_aliases WHERE owner_id=? AND NOT EXISTS
                    (SELECT 1 FROM radar_works w WHERE w.owner_id=radar_aliases.owner_id AND w.id=radar_aliases.work_id)""",
            ):
                self._sql(conn, statement)
            from .research_radar_cards import purge_cards

            purge_cards(self, conn)
            self._sql(conn, "DELETE FROM scrape_jobs WHERE user_id=? AND id=? AND active=0", row["job_id"])
            return {"id": mid, "purged": True}

    def citation_seed(self, match_id: str, observation_id: str, conn: Any = None) -> tuple[int, dict[str, str]]:
        """Require the retained OpenAlex observation and its registered, live Watchlist identity."""
        from .research_radar_handoff import HandoffStore

        evidence = HandoffStore(self.db).observation(match_id, observation_id, conn=conn, require_identity=True)
        record = evidence["record"]
        seed = record.get("aliases", {}).get("openalex")
        aliases = self.work_aliases(evidence["work_id"], conn)
        member = self._sql(conn, "SELECT watchlist_id FROM radar_members WHERE owner_id=? AND id=?", match_id).first
        if (
            not member
            or record.get("provider") != "openalex"
            or not isinstance(seed, str)
            or not re.fullmatch(r"W[0-9]{1,20}", seed)
            or aliases.get("openalex") != seed
            or self.db.get_watchlist(member["watchlist_id"], connection=conn).status != "active"
        ):
            raise KeyError("seed_unavailable")
        return member["watchlist_id"], aliases

    def require_citation(self, spec: dict[str, Any], conn: Any = None) -> dict[str, str]:
        """Revalidate the original authorization at dispatch and under the page write lock."""
        target = spec["citation"]
        watchlist, aliases = self.citation_seed(target["match_id"], target["observation_id"], conn)
        if (
            watchlist != spec["watchlist_id"]
            or spec["query"]["providers"] != ["openalex"]
            or aliases["openalex"] != target["openalex_id"]
            or spec["query"].get("cites") != aliases["openalex"]
            or target["depth"] != 1
            or target["direction"] != "citers"
        ):
            raise KeyError("seed_unavailable")
        return aliases

    def work_aliases(self, work_id: str, conn: Any = None) -> dict[str, str]:
        """Return the current owner's registered identifiers for local self-link suppression."""
        rows = self._sql(conn, "SELECT kind,value FROM radar_aliases WHERE owner_id=? AND work_id=?", work_id).rows
        return {row["kind"]: row["value"] for row in rows}

    def _work(self, conn: Any, aliases: dict[str, str], title: str) -> str:
        """Bind exact compatible identifiers. Quarantine contradictory strong identifiers."""
        targets: set[str] = set()
        for kind, value in aliases.items():
            existing = self._sql(
                conn, "SELECT work_id FROM radar_aliases WHERE owner_id=? AND kind=? AND value=?", kind, value
            ).first
            if existing:
                targets.add(existing["work_id"])
        conflict = len(targets) > 1
        hint = " ".join(title.casefold().split())
        if len(targets) == 1:
            work = next(iter(targets))
            prior = self._sql(conn, "SELECT kind,value FROM radar_aliases WHERE owner_id=? AND work_id=?", work).rows
            conflict = any(a["kind"] in aliases and aliases[a["kind"]] != a["value"] for a in prior)
        if conflict or not targets:
            work = _digest(["conflict" if conflict else "new", aliases])
            similar = self._sql(conn, "SELECT id FROM radar_works WHERE owner_id=? AND hint=? LIMIT 1", hint).first
            self._sql(
                conn,
                "INSERT INTO radar_works VALUES (?,?,?,?,?) ON CONFLICT DO NOTHING",
                work,
                title,
                hint,
                int(conflict or bool(similar)),
            )
        if not conflict:
            for kind, value in aliases.items():
                self._sql(conn, "INSERT INTO radar_aliases VALUES (?,?,?,?) ON CONFLICT DO NOTHING", kind, value, work)
        return work

    def _observe(
        self, conn: Any, row: dict[str, Any], run_id: int, record: dict[str, Any], baseline: bool
    ) -> tuple[int, int]:
        """Retain version evidence and per-monitor provenance. Count new alerts and newly stored evidence."""
        work = self._work(conn, record["aliases"], record["title"])
        # Conflicting identifiers create review-only works with no registered aliases.
        # Preserve the citation evidence without issuing a second alert for a known DOI.
        eligible = not baseline and (not row["spec"].get("citation") or bool(self.work_aliases(work, conn)))
        oid = evidence_id(work, record)
        now = _now()
        stored = self._sql(
            conn,
            "INSERT INTO radar_observations VALUES (?,?,?,?,?,?) ON CONFLICT DO NOTHING",
            oid,
            work,
            record["provider"],
            _encode(record),
            now,
        ).rowcount
        match = _digest([self.owner, row["watchlist_id"], work])
        added = self._sql(
            conn,
            "INSERT INTO radar_members VALUES (?,?,?,?,'unread',?,?) ON CONFLICT DO NOTHING",
            match,
            row["watchlist_id"],
            work,
            now,
            int(eligible),
        ).rowcount
        self._sql(
            conn,
            "INSERT INTO radar_links VALUES (?,?,?,?,?) ON CONFLICT DO NOTHING",
            row["id"],
            row["revision"],
            match,
            oid,
        )
        self._sql(
            conn,
            "INSERT INTO radar_run_matches VALUES (?,?,?,?,?) ON CONFLICT DO NOTHING",
            row["id"],
            run_id,
            match,
            int(bool(added) and eligible),
        )
        if row["spec"].get("analysis_enabled", False) and record.get("abstract"):
            self._sql(conn, "INSERT INTO radar_intents VALUES (?,?,?,?) ON CONFLICT DO NOTHING", match, oid, now)
        return int(bool(added) and eligible), int(bool(stored))

    def matches(
        self, *, watchlist_id: int | None, run_id: int | None, limit: int = 50, offset: int = 0
    ) -> list[dict[str, Any]]:
        if watchlist_id is not None:
            self.db.get_watchlist(watchlist_id)
        if run_id is not None:
            self.db.get_run(run_id)
        if (watchlist_id is None) == (run_id is None):
            raise ValueError("one_match_scope_required")
        rows = self._sql(
            None,
            """SELECT m.id,m.watchlist_id,m.work_id,m.triage,m.first_seen,m.eligible,w.title,w.review,f.rating AS feedback,
                   EXISTS (SELECT 1 FROM radar_aliases a WHERE a.owner_id=m.owner_id AND a.work_id=m.work_id) AS feedback_allowed
            FROM radar_members m JOIN radar_works w ON w.owner_id=m.owner_id AND w.id=m.work_id
            LEFT JOIN radar_feedback f ON f.owner_id=m.owner_id AND f.match_id=m.id
            WHERE m.owner_id=? AND (m.watchlist_id=? OR EXISTS (SELECT 1 FROM radar_run_matches r
              WHERE r.owner_id=m.owner_id AND r.match_id=m.id AND r.run_id=?))
            ORDER BY m.first_seen DESC,m.id LIMIT ? OFFSET ?""",
            watchlist_id,
            run_id,
            limit,
            offset,
        ).rows
        return [dict(r) for r in rows]

    def match(self, match_id: str) -> dict[str, Any]:
        """Resolve the live card and its original discovery criteria for this account."""
        from .research_radar_cards import CardStore

        row = self._sql(
            None,
            """SELECT m.id,m.watchlist_id,m.work_id,m.triage,m.first_seen,m.eligible,w.title,w.review,f.rating AS feedback,
                   EXISTS (SELECT 1 FROM radar_aliases a WHERE a.owner_id=m.owner_id AND a.work_id=m.work_id) AS feedback_allowed
            FROM radar_members m JOIN radar_works w ON w.owner_id=m.owner_id AND w.id=m.work_id
            LEFT JOIN radar_feedback f ON f.owner_id=m.owner_id AND f.match_id=m.id
            WHERE m.owner_id=? AND m.id=?""",
            match_id,
        ).first
        if not row:
            raise KeyError("match_not_found")
        self.db.get_watchlist(row["watchlist_id"])
        card = CardStore(self.db).card(match_id)
        source = self._sql(
            None,
            """SELECT l.monitor_id,r.spec_json FROM radar_links l JOIN radar_revisions r
            ON l.owner_id=r.owner_id AND l.monitor_id=r.monitor_id AND l.revision=r.revision
            WHERE l.owner_id=? AND l.match_id=? AND l.observation_id=? ORDER BY r.created_at,l.monitor_id LIMIT 1""",
            match_id,
            card["observation_id"],
        ).first
        if not source:
            raise KeyError("evidence_unavailable")
        records = self._sql(
            None,
            """SELECT o.id,o.evidence_json,o.discovered_at FROM radar_observations o
            WHERE o.owner_id=? AND EXISTS (SELECT 1 FROM radar_links l WHERE l.owner_id=o.owner_id
              AND l.match_id=? AND l.observation_id=o.id) ORDER BY o.discovered_at DESC,o.id LIMIT 100""",
            match_id,
        ).rows
        return {
            **row,
            "card": card,
            "monitor_id": source["monitor_id"],
            "reason": json.loads(source["spec_json"])["query"]["text"],
            "observations": [
                {"id": r["id"], "discovered_at": r["discovered_at"], **json.loads(r["evidence_json"])} for r in records
            ],
        }

    def _live(self, conn: Any, row: dict[str, Any], run_id: int | None = None) -> None:
        """Fence job edits, detach, cancellation and concurrent schedule transitions."""
        current = self.get(row["id"], conn)
        self._sql(conn, "UPDATE scrape_jobs SET active=active WHERE user_id=? AND id=?", row["job_id"])
        job = self.db.get_job(row["job_id"], connection=conn)
        wl = self.db.get_watchlist(row["watchlist_id"], connection=conn)
        if (
            current["revision"] != row["revision"]
            or current["status"] != "active"
            or not job.active
            or wl.status != "active"
            or job.watchlist_id != wl.id
            or job.wf_schedule_id != row["generation"]
            or current["generation"] != row["generation"]
            or not job.wf_schedule_id
            or job.scope_json != _encode({"academic_monitor_id": row["id"]})
            or any(getattr(job, k) != v for k, v in self._schedule(row["spec"]).items())
        ):
            raise RuntimeError("stale_monitor")
        if run_id is not None:
            run = self.db.get_run(run_id, connection=conn, for_update=True)
            if run.job_id != job.id or run.status != "running":
                raise RuntimeError("cancelled")

    def admit(self, row: dict[str, Any], occurrence: dict[str, str], at: datetime) -> tuple[int, dict[str, Any] | None]:
        """Claim one receipt, replay finished work, and reclaim abandoned running leases."""
        mid = row["id"]
        gen = row["generation"]
        slot = occurrence["slot"]
        with self._write() as conn:
            self._live(conn, row)
            if occurrence["generation"] != gen:
                raise RuntimeError("stale_generation")
            prior = self._sql(
                conn,
                """SELECT * FROM radar_receipts
               WHERE owner_id=? AND monitor_id=? AND generation=? AND slot=?""",
                mid,
                gen,
                slot,
            ).first
            expiry = (at - timedelta(minutes=15)).isoformat()
            if (
                prior
                and prior["run_id"]
                and prior["status"] != "overdue"
                and (prior["status"] != "running" or prior["updated_at"] > expiry)
            ):
                run = self.db.get_run(prior["run_id"], connection=conn)
                return run.id, {**json.loads(run.stats_json or "{}"), "run_id": run.id, "status": run.status}
            if (
                occurrence["trigger"] != "manual"
                and occurrence.get("scheduled_for", row["next_run_at"]) != row["next_run_at"]
            ):
                raise RuntimeError("unexpected_slot")
            busy = self._sql(
                conn,
                """SELECT * FROM radar_receipts WHERE owner_id=? AND monitor_id=?
                AND status='running'""",
                mid,
            ).rows
            for receipt in busy:
                if receipt["generation"] == gen and receipt["updated_at"] > expiry:
                    raise RuntimeError("already_running")
                self._cancel(conn, receipt["run_id"])
            old_run = prior["run_id"] if prior else None
            committed = {}
            if old_run:
                abandoned = self.db.get_run(old_run, connection=conn)
                committed = json.loads(abandoned.stats_json or "{}").get("committed", {})
            stats = _encode({"occurrence": occurrence, "revision": row["revision"], "committed": committed})
            result = self.db._execute_insert(
                "INSERT INTO scrape_runs(job_id,status,started_at,stats_json) VALUES (?,'running',?,?)",
                (row["job_id"], at.isoformat(), stats),
                connection=conn,
            )
            run_id = self.db._extract_lastrowid(result)
            if not run_id:
                raise RuntimeError("run_creation_failed")
            if old_run:
                self._sql(
                    conn,
                    """INSERT INTO radar_run_matches(owner_id,monitor_id,run_id,match_id,is_new)
                    SELECT ?,monitor_id,?,match_id,is_new FROM radar_run_matches
                    WHERE owner_id=? AND monitor_id=? AND run_id=?""",
                    run_id,
                    self.owner,
                    mid,
                    old_run,
                )
            self._sql(
                conn,
                """INSERT INTO radar_receipts
                (owner_id,monitor_id,generation,slot,trigger_kind,run_id,status,updated_at)
                VALUES (?,?,?,?,?,?,'running',?) ON CONFLICT(owner_id,monitor_id,generation,slot)
                DO UPDATE SET run_id=excluded.run_id,status='running',updated_at=excluded.updated_at,
                trigger_kind=excluded.trigger_kind""",
                mid,
                gen,
                slot,
                occurrence["trigger"],
                run_id,
                at.isoformat(),
            )
            return run_id, None

    def _cancel(self, conn: Any, run_id: int) -> None:
        run = self.db.get_run(run_id, connection=conn, for_update=True)
        if run.status == "running":
            self.db.update_run(run_id, status="cancelled", finished_at=_now(), connection=conn)
        self._sql(conn, "UPDATE radar_receipts SET status='cancelled' WHERE owner_id=? AND run_id=?", run_id)

    def cancel(self, run_id: int) -> None:
        with self._write() as conn:
            self._cancel(conn, run_id)

    def progress(self, row: dict[str, Any], provider: str, conn: Any = None) -> tuple[int, dict[str, Any]]:
        """Return private progress, including the opaque continuation, to the worker only."""
        current = self._sql(
            conn,
            """SELECT * FROM radar_progress WHERE owner_id=? AND monitor_id=?
            AND epoch=? AND provider=?""",
            row["id"],
            row["epoch"],
            provider,
        ).first
        return (current["version"], json.loads(current["state_json"])) if current else (0, {})

    def committed(self, run_id: int, provider: str) -> dict[str, Any]:
        """Read the occurrence counters copied when reclaiming an abandoned attempt."""
        return dict(json.loads(self.db.get_run(run_id).stats_json or "{}").get("committed", {}).get(provider, {}))

    def save_page(
        self,
        row: dict[str, Any],
        run_id: int,
        provider: str,
        version: int,
        state: dict[str, Any],
        records: list[dict[str, Any]],
        *,
        baseline: bool,
        reset: bool = False,
        coverage: dict[str, Any] | None = None,
    ) -> int:
        """Atomically write the page and resume position, or roll both back."""
        mid = row["id"]
        with self._write() as conn:
            self._live(conn, row, run_id)
            seed = self.require_citation(row["spec"], conn) if row["spec"].get("citation") else {}
            if self.progress(row, provider, conn)[0] != version:
                raise RuntimeError("stale_progress")
            added = retained = 0
            for record in records:
                seen = self._sql(
                    conn,
                    "INSERT INTO radar_seen VALUES (?,?,?,?) ON CONFLICT DO NOTHING",
                    mid,
                    provider,
                    record["record_id"],
                )
                if not seen.rowcount:
                    raise ValueError("duplicate_page")
                # Count self-edges against the page budget without extending the seed's lifetime.
                if any(record["aliases"].get(kind) == value for kind, value in seed.items()):
                    continue
                new, stored = self._observe(conn, row, run_id, record, baseline)
                added += new
                retained += stored
            if coverage is not None:
                stats = json.loads(self.db.get_run(run_id, connection=conn).stats_json or "{}")
                stats.setdefault("committed", {})[provider] = {
                    **coverage,
                    "count": coverage["count"] + len(records),
                    "new_count": coverage["new_count"] + added,
                    "retained": coverage.get("retained", 0) + retained,
                }
                self.db.update_run(run_id, stats_json=_encode(stats), connection=conn)
            if reset:
                self._sql(
                    conn, "DELETE FROM radar_seen WHERE owner_id=? AND monitor_id=? AND provider=?", mid, provider
                )
            self._sql(
                conn,
                """INSERT INTO radar_progress VALUES (?,?,?,?,?,?)
                       ON CONFLICT(owner_id,monitor_id,epoch,provider) DO UPDATE SET
                       version=excluded.version,state_json=excluded.state_json""",
                mid,
                row["epoch"],
                provider,
                version + 1,
                _encode(state),
            )
            return added

    def finish(
        self,
        row: dict[str, Any],
        run_id: int,
        stats: dict[str, Any],
        at: datetime,
        due: str | None,
        preferences: dict[str, Any],
    ) -> None:
        """Publish run coverage under the same job and cancellation fences as a page."""
        with self._write() as conn:
            self._live(conn, row, run_id)
            if row["spec"].get("citation") and stats["status"] != "failed":
                self.require_citation(row["spec"], conn)
            scheduled = stats["occurrence"]["trigger"] != "manual"
            if scheduled:
                from .research_radar_briefings import BriefingStore

                BriefingStore(self.db).freeze(conn, row, stats, preferences, at)
            self.db.update_run(
                run_id, status=stats["status"], finished_at=at.isoformat(), stats_json=_encode(stats), connection=conn
            )
            self.db.backend.execute(
                """UPDATE radar_receipts SET status=?,updated_at=?,
                recovered_at=CASE WHEN overdue_at IS NOT NULL THEN ? ELSE NULL END
                WHERE owner_id=? AND run_id=?""",
                (stats["status"], at.isoformat(), at.isoformat(), self.owner, run_id),
                connection=conn,
            )
            health = self.get(row["id"], conn)["health"]
            if scheduled:
                health.pop("overdue", None)
            health["last_check"] = stats
            if stats["status"] == "succeeded":
                health["last_success"] = at.isoformat()
                # Complete coverage up to today includes every day that was missed.
                health.pop("missed", None)
            self.db.backend.execute(
                """UPDATE radar_monitors SET health_json=?,due_at=COALESCE(?,due_at)
                         WHERE owner_id=? AND id=?""",
                (_encode(health), due, self.owner, row["id"]),
                connection=conn,
            )
            self.db.backend.execute(
                """UPDATE scrape_jobs SET last_run_at=?,next_run_at=COALESCE(?,next_run_at)
                         WHERE user_id=? AND id=?""",
                (at.isoformat(), due, self.owner, row["job_id"]),
                connection=conn,
            )

    def _miss(
        self, conn: Any, row: dict[str, Any], health: dict[str, Any], slots: list[str], reason: str, following: str
    ) -> None:
        """Give up on these slots. Collection still starts at the last complete day, so no paper is lost."""
        for slot in slots:
            self._sql(
                conn,
                """INSERT INTO radar_receipts
                       (owner_id,monitor_id,generation,slot,trigger_kind,status,updated_at,overdue_at)
                       VALUES (?,?,?,?,'catchup','missed',?,?) ON CONFLICT(owner_id,monitor_id,generation,slot)
                       DO UPDATE SET status='missed'""",
                row["id"],
                row["generation"],
                slot,
                _now(),
                _now(),
            )
        health.pop("overdue", None)
        health["missed"] = {"slot": slots[-1], "reason": reason}
        self.db.backend.execute(
            "UPDATE radar_monitors SET health_json=?,due_at=? WHERE owner_id=? AND id=?",
            (_encode(health), following, self.owner, row["id"]),
            connection=conn,
        )
        self.db.backend.execute(
            "UPDATE scrape_jobs SET next_run_at=? WHERE user_id=? AND id=?",
            (following, self.owner, row["job_id"]),
            connection=conn,
        )

    def skip_to(self, row: dict[str, Any], slots: list[str], at: datetime, following: str) -> bool:
        """After a downtime, record every slot before the latest one as missed instead of replaying it."""
        with self._write() as conn:
            self._live(conn, row)
            current = self.get(row["id"], conn)
            if current["next_run_at"] != row["next_run_at"]:
                return False
            prior = self._sql(
                conn,
                "SELECT * FROM radar_receipts WHERE owner_id=? AND monitor_id=? AND generation=? AND slot=?",
                row["id"],
                row["generation"],
                slots[0],
            ).first
            if prior and prior["status"] in ("overdue", "running"):
                if datetime.fromisoformat(prior["updated_at"]) > at - timedelta(minutes=15):
                    return False
                if prior["status"] == "running":
                    self._cancel(conn, prior["run_id"])
            self._miss(conn, row, current["health"], slots, "downtime", following)
            return True

    def reserve_overdue(self, row: dict[str, Any], slot: str, at: datetime, following: str | None = None) -> bool:
        """Record one warning per expected slot and cap submissions even across restarts."""
        with self._write() as conn:
            self._live(conn, row)
            current = self.get(row["id"], conn)
            if current["next_run_at"] != row["next_run_at"]:
                return False
            key = (row["id"], row["generation"], slot)
            prior = self._sql(
                conn, "SELECT * FROM radar_receipts WHERE owner_id=? AND monitor_id=? AND generation=? AND slot=?", *key
            ).first
            if (
                prior
                and prior["status"] != "cancelled"
                and (
                    prior["status"] not in ("overdue", "running", "failed")
                    or datetime.fromisoformat(prior["updated_at"]) > at - timedelta(minutes=15)
                )
            ):
                return False
            if prior and (prior["status"] == "cancelled" or prior["attempts"] >= 3):
                if not following:
                    return False
                if prior["status"] == "running":
                    self._cancel(conn, prior["run_id"])
                reason = "cancelled" if prior["status"] == "cancelled" else "retries_exhausted"
                self._miss(conn, row, current["health"], [slot], reason, following)
                return False
            if prior and prior["status"] == "running":
                self._cancel(conn, prior["run_id"])
            self._sql(
                conn,
                """INSERT INTO radar_receipts
                       (owner_id,monitor_id,generation,slot,trigger_kind,status,attempts,updated_at,overdue_at)
                       VALUES (?,?,?,?,'catchup','overdue',1,?,?) ON CONFLICT(owner_id,monitor_id,generation,slot)
                       DO UPDATE SET attempts=radar_receipts.attempts+1,updated_at=excluded.updated_at,
                       status='overdue',
                       overdue_at=COALESCE(radar_receipts.overdue_at,excluded.overdue_at)""",
                *key,
                at.isoformat(),
                at.isoformat(),
            )
            health = current["health"]
            health.setdefault("overdue", {"slot": slot, "since": at.isoformat()})
            self.db.backend.execute(
                "UPDATE radar_monitors SET health_json=? WHERE owner_id=? AND id=?",
                (_encode(health), self.owner, row["id"]),
                connection=conn,
            )
            return True

    def intent_summary(self) -> dict[str, Any]:
        """Count unresolved collection intents, excluding completed or failed extractions."""
        data = self._sql(
            None,
            """SELECT COUNT(*) AS pending, MIN(i.created_at) AS oldest FROM radar_intents i
               WHERE i.owner_id=? AND NOT EXISTS (
                   SELECT 1 FROM radar_cards c WHERE c.owner_id=i.owner_id
                   AND c.observation_id=i.observation_id AND c.status IN ('ready','failed')
               )""",
        ).first
        return dict(data)
