"""Freeze daily Watchlist selections under the same owner lock as collection."""

from __future__ import annotations

import json
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from typing import Any

from .research_radar import RadarCatalog, _digest, _encode
from .research_radar_cards import HAS_ABSTRACT, CardStore

# Cards start only after collection. Wait this long for them before sending the briefing.
CARD_WAIT = timedelta(minutes=30)

BRIEFING_SCHEMA = (
    """CREATE INDEX IF NOT EXISTS ix_radar_first_match
       ON radar_run_matches(owner_id,monitor_id,is_new,match_id)""",
    """CREATE TABLE IF NOT EXISTS radar_coverage (
        owner_id TEXT NOT NULL, monitor_id TEXT NOT NULL, match_id TEXT NOT NULL, briefing_id TEXT NOT NULL,
        PRIMARY KEY(owner_id,match_id))""",
    "CREATE INDEX IF NOT EXISTS ix_radar_coverage ON radar_coverage(owner_id,briefing_id,match_id)",
    """CREATE TABLE IF NOT EXISTS radar_briefings (
        owner_id TEXT NOT NULL, id TEXT NOT NULL, monitor_id TEXT NOT NULL, slot TEXT NOT NULL,
        watchlist_id BIGINT NOT NULL, run_id BIGINT NOT NULL, snapshot_json TEXT NOT NULL,
        state TEXT NOT NULL, retry_at TEXT NOT NULL, PRIMARY KEY(owner_id,id),
        UNIQUE(owner_id,monitor_id,slot), UNIQUE(owner_id,run_id))""",
)


def cover(store: RadarCatalog, conn: Any, monitor_id: str, briefing_id: str) -> None:
    """The unique first-insert marker is the reservation, including pre-upgrade matches."""
    store._sql(
        conn,
        # Bind the integer marker. The PostgreSQL adapter rewrites literal
        # comparisons on is_* columns to boolean predicates.
        """WITH outstanding AS (
            SELECT r.owner_id,r.monitor_id,r.match_id FROM radar_run_matches r
            WHERE r.owner_id=? AND r.monitor_id=? AND r.is_new=? AND NOT EXISTS
            (SELECT 1 FROM radar_coverage c WHERE c.owner_id=r.owner_id AND c.match_id=r.match_id)
        )
        INSERT INTO radar_coverage (owner_id, monitor_id, match_id, briefing_id)
        SELECT owner_id,monitor_id,match_id,CAST(? AS TEXT) FROM outstanding WHERE 1=1
        ON CONFLICT(owner_id,match_id) DO NOTHING""",
        monitor_id,
        1,
        briefing_id,
    )


def _published(value: str | None) -> float:
    """Normalize date-only and timestamp precision before ranking across providers."""
    try:
        instant = datetime.fromisoformat((value or "").replace("Z", "+00:00"))
        return (instant if instant.tzinfo else instant.replace(tzinfo=timezone.utc)).timestamp()
    except (ValueError, OverflowError, OSError):
        return float("-inf")


class BriefingStore(RadarCatalog):
    """Retain frozen content separately from mutable delivery and retry state."""

    def _selection(self, conn: Any, key: str, monitor: dict[str, Any], limit: int) -> tuple[list[dict[str, Any]], int]:
        """Read the most recent linked version with an abstract, retaining only a bounded top list."""
        best: list[dict[str, Any]] = []
        cursor = ""
        count = 0
        while True:
            rows = self._sql(
                conn,
                """WITH page AS (
                    SELECT owner_id,monitor_id,match_id FROM radar_coverage
                    WHERE owner_id=? AND briefing_id=? AND match_id>? ORDER BY match_id LIMIT 100
                ), ranked AS (
                    SELECT p.owner_id,p.monitor_id,p.match_id,l.revision,o.id,o.discovered_at,o.evidence_json,
                    ROW_NUMBER() OVER(PARTITION BY p.match_id ORDER BY
                        CASE WHEN o.evidence_json LIKE ? THEN 0 ELSE 1 END,o.discovered_at DESC,o.id,l.revision) AS rn
                    FROM page p JOIN radar_links l ON l.owner_id=p.owner_id AND l.match_id=p.match_id
                    AND l.monitor_id=p.monitor_id JOIN radar_observations o
                    ON o.owner_id=p.owner_id AND o.id=l.observation_id
                )
                SELECT r.*,m.work_id,m.first_seen,rev.spec_json FROM ranked r JOIN radar_members m
                ON m.owner_id=r.owner_id AND m.id=r.match_id
                JOIN radar_revisions rev ON rev.owner_id=r.owner_id AND rev.monitor_id=r.monitor_id
                AND rev.revision=r.revision WHERE r.rn=1 ORDER BY r.match_id""",
                key,
                cursor,
                HAS_ABSTRACT,
            ).rows
            for item in rows:
                cursor = item["match_id"]
                record = json.loads(item["evidence_json"])
                best.append(
                    {
                        "id": cursor,
                        "work_id": item["work_id"],
                        "first_seen": item["first_seen"],
                        "monitor_id": monitor["id"],
                        "title": record["title"],
                        "reason": json.loads(item["spec_json"])["query"]["text"],
                        "observation": {**record, "id": item["id"], "discovered_at": item["discovered_at"]},
                    }
                )
            count += len(rows)
            best.sort(key=lambda p: (-_published(p["observation"].get("published_at")), p["id"]))
            del best[limit:]
            if len(rows) < 100:
                break
        cards = CardStore(self.db)
        for paper in best:
            paper["card"] = cards.card(paper["id"], conn, paper["observation"]["id"])
        return best, count - len(best)

    def freeze(
        self, conn: Any, row: dict[str, Any], stats: dict[str, Any], preferences: dict[str, Any], at: datetime
    ) -> None:
        """Seal one selection per local date. A replaced generation cannot drain a second pool."""

        occurrence = stats["occurrence"]
        if occurrence["trigger"] != "scheduled" or stats["status"] not in {"succeeded", "partial"}:
            return
        if not any(p.get("baseline") is False for p in stats["providers"].values()):
            return
        key = _digest([self.owner, row["id"], occurrence["slot"]])
        if self._sql(conn, "SELECT 1 FROM radar_briefings WHERE owner_id=? AND id=?", key).first:
            return
        delivery = row["spec"].get("delivery", {})
        cover(self, conn, row["id"], key)
        selected, omitted = self._selection(conn, key, row, delivery.get("max_items", 10))
        frozen = {
            "id": key,
            "monitor_id": row["id"],
            "job_id": row["job_id"],
            "watchlist_id": row["watchlist_id"],
            "run_id": stats["run_id"],
            "revision": row["revision"],
            "occurrence": occurrence,
            "providers": stats["providers"],
            "selected": selected,
            "omitted_count": omitted,
            "status": stats["status"],
            "output_prefs": preferences,
        }
        if any(paper["card"]["status"] == "pending" for paper in selected):
            frozen["cards_until"] = (at + CARD_WAIT).isoformat()
        self._sql(
            conn,
            "INSERT INTO radar_briefings VALUES (?,?,?,?,?,?,?,'pending','')",
            key,
            row["id"],
            occurrence["slot"],
            row["watchlist_id"],
            stats["run_id"],
            _encode(frozen),
        )
        stats["academic_briefing_id"] = key

    def get(self, briefing_id: str) -> dict[str, Any]:
        """Reauthorize retained evidence. A missing version can never resolve to a newer one."""
        row = self._sql(None, "SELECT snapshot_json FROM radar_briefings WHERE owner_id=? AND id=?", briefing_id).first
        if not row:
            raise KeyError("briefing_not_found")
        frozen: dict[str, Any] = json.loads(row["snapshot_json"])
        self.db.get_watchlist(frozen["watchlist_id"])
        for paper in frozen["selected"]:
            observation = paper["observation"]
            linked = self._sql(
                None,
                """SELECT o.evidence_json FROM radar_links l JOIN radar_observations o
                ON l.owner_id=o.owner_id AND l.observation_id=o.id
                WHERE l.owner_id=? AND l.monitor_id=? AND l.match_id=? AND l.observation_id=? LIMIT 1""",
                frozen["monitor_id"],
                paper["id"],
                observation["id"],
            ).first
            if not linked or json.loads(linked["evidence_json"]) != {
                k: v for k, v in observation.items() if k not in {"id", "discovered_at"}
            }:
                raise KeyError("evidence_unavailable")
        return frozen

    def for_run(self, run_id: int) -> dict[str, Any]:
        """Resolve the original owner-bound run to its frozen selection."""
        row = self._sql(None, "SELECT id FROM radar_briefings WHERE owner_id=? AND run_id=?", run_id).first
        if not row:
            raise KeyError("briefing_not_found")
        return self.get(row["id"])

    def latest(self, monitor_id: str) -> dict[str, Any] | None:
        """Keep delivery failures separate from provider coverage."""
        row = self._sql(
            None,
            """SELECT id,state FROM radar_briefings WHERE owner_id=? AND monitor_id=?
            ORDER BY slot DESC LIMIT 1""",
            monitor_id,
        ).first
        if not row:
            return None
        frozen = self.get(row["id"])
        try:
            receipt = self.db.get_briefing_occurrence_for_run(frozen["run_id"])
        except KeyError:
            return {**frozen, "artifact_status": row["state"]}
        return {
            **frozen,
            "artifact_status": receipt.artifact_status,
            "delivery_status": receipt.delivery_status,
            "output_id": receipt.output_id,
        }

    def pending(self, at: datetime) -> list[str]:
        """Bound each health sweep. Only unfinished handoffs are eligible."""
        return [
            r["id"]
            for r in self._sql(
                None,
                """SELECT id FROM radar_briefings WHERE owner_id=?
            AND state='pending' AND retry_at<=? ORDER BY retry_at,slot,id LIMIT 10""",
                at.isoformat(),
            ).rows
        ]

    def _settle(self, conn: Any, key: str, at: datetime) -> bool:
        """Add cards finished since the cutoff, then seal them for good. The papers never change."""
        row = self._sql(
            conn, "SELECT snapshot_json FROM radar_briefings WHERE owner_id=? AND id=? AND state='pending'", key
        ).first
        frozen = json.loads(row["snapshot_json"]) if row else {}
        until = frozen.pop("cards_until", None)
        if not until:
            return True
        cards = CardStore(self.db)
        for paper in frozen["selected"]:
            # Evidence purged meanwhile fails the later read, which cancels this briefing.
            with suppress(KeyError):
                paper["card"] = cards.card(paper["id"], conn, paper["observation"]["id"])
        if at < datetime.fromisoformat(until) and any(p["card"]["status"] == "pending" for p in frozen["selected"]):
            return False
        self.db.backend.execute(
            "UPDATE radar_briefings SET snapshot_json=? WHERE owner_id=? AND id=?",
            (_encode(frozen), self.owner, key),
            connection=conn,
        )
        return True

    def claim(self, key: str, at: datetime) -> str | None:
        """Lease a handoff once its cards are settled. Watchlists stage receipts fence overlapping attempts."""
        lease = (at + timedelta(minutes=10)).isoformat()
        with self._write() as conn:
            if not self._settle(conn, key, at):
                return None
            updated = self.db.backend.execute(
                """UPDATE radar_briefings SET retry_at=? WHERE owner_id=? AND id=? AND state='pending' AND retry_at<=?""",
                (lease, self.owner, key, at.isoformat()),
                connection=conn,
            )
            return lease if updated.rowcount else None

    def complete(self, key: str, lease: str, status: str) -> None:
        """Only the lease holder can retire this handoff."""
        with self._write() as conn:
            self.db.backend.execute(
                "UPDATE radar_briefings SET state=? WHERE owner_id=? AND id=? AND retry_at=?",
                (status, self.owner, key, lease),
                connection=conn,
            )
