"""Bounded reads of current-revision publications and retained provider windows."""

from __future__ import annotations

import json
from typing import Any

from .backends.base import BackendType
from .research_radar import RadarCatalog

MAX_MONITORS = 50
MAX_OBSERVATIONS = 20000


class TrendStore(RadarCatalog):
    """Read only one owner's selected Watchlist and never return raw provider payloads."""

    def snapshot(self, monitor_id: str) -> list[dict[str, Any]]:
        """Serialize with Radar writers and reject oversized reports instead of sampling."""
        with self.db.transaction() as conn:
            if self.db.backend.backend_type == BackendType.POSTGRESQL:
                self._sql(conn, "SELECT owner_id FROM radar_owners WHERE owner_id=? FOR SHARE")
            target = self._sql(
                conn,
                "SELECT watchlist_id FROM radar_monitors WHERE owner_id=? AND id=? AND status='active'",
                monitor_id,
            ).first
            if not target or self.db.get_watchlist(target["watchlist_id"], connection=conn).status != "active":
                raise KeyError("inactive_topic")
            monitors = self._sql(
                conn,
                """SELECT id,revision,epoch,job_id,spec_json,health_json FROM radar_monitors
                WHERE owner_id=? AND watchlist_id=? AND status='active' ORDER BY id LIMIT ?""",
                target["watchlist_id"],
                MAX_MONITORS + 1,
            ).rows
            if len(monitors) > MAX_MONITORS:
                raise RuntimeError("report_too_large")
            remaining = MAX_OBSERVATIONS
            topics = []
            for monitor in monitors:
                spec = json.loads(monitor["spec_json"])
                if spec.get("citation"):
                    continue
                providers = spec["query"]["providers"]
                papers = self._papers(conn, monitor, target["watchlist_id"], remaining)
                remaining -= len(papers)
                if remaining < 0:
                    raise RuntimeError("report_too_large")
                progress = self._sql(
                    conn,
                    "SELECT provider,state_json FROM radar_progress WHERE owner_id=? AND monitor_id=? AND epoch=?",
                    monitor["id"],
                    monitor["epoch"],
                ).rows
                pending = [p["provider"] for p in progress if "start" in json.loads(p["state_json"])]
                if json.loads(monitor["health_json"]).get("overdue"):
                    pending = providers
                rows = self._sql(
                    conn,
                    """SELECT r.stats_json,r.status FROM radar_receipts a JOIN scrape_runs r ON r.id=a.run_id
                       WHERE a.owner_id=? AND a.monitor_id=? AND r.job_id=? ORDER BY r.id DESC LIMIT 128""",
                    monitor["id"],
                    monitor["job_id"],
                ).rows
                runs = []
                for row in rows:
                    stats = json.loads(row["stats_json"] or "{}")
                    if stats.get("revision") == monitor["revision"]:
                        runs.append(stats.get("providers", {}))
                if rows and rows[0]["status"] != "succeeded":
                    pending = providers
                topics.append(
                    {"id": monitor["id"], "providers": providers, "papers": papers, "pending": pending, "runs": runs}
                )
            if not any(t["id"] == monitor_id for t in topics):
                raise KeyError("inactive_topic")
            return topics

    def _papers(self, conn: Any, monitor: Any, watchlist_id: int, remaining: int) -> list[dict[str, Any]]:
        """Project only publication metadata and retained evidence IDs from the active criteria."""
        # A shared work can retain the first title seen in a different Watchlist.
        # The displayed title and date must describe the linked observation.
        evidence = (
            "CAST(o.evidence_json AS JSON) ->> 'title' AS title, CAST(o.evidence_json AS JSON) ->> 'published_at'"
            if self.db.backend.backend_type == BackendType.POSTGRESQL
            else "json_extract(o.evidence_json, '$.title') AS title, json_extract(o.evidence_json, '$.published_at')"
        )
        query = """SELECT l.match_id,l.observation_id,evidence_fields AS published_at,
                   EXISTS (SELECT 1 FROM radar_aliases a WHERE a.owner_id=m.owner_id AND a.work_id=m.work_id) AS identified
            FROM radar_links l JOIN radar_members m ON m.owner_id=l.owner_id AND m.id=l.match_id
            JOIN radar_observations o ON o.owner_id=l.owner_id AND o.id=l.observation_id AND o.work_id=m.work_id
            WHERE l.owner_id=? AND l.monitor_id=? AND l.revision=? AND m.watchlist_id=? LIMIT ?"""
        rows = self._sql(
            conn,
            query.replace("evidence_fields", evidence),
            monitor["id"],
            monitor["revision"],
            watchlist_id,
            remaining + 1,
        ).rows
        return [dict(row) for row in rows]
