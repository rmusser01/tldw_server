"""Radar card provenance, owner budget and Jobs publication fence in content storage."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

from ..Utils.radar_card_config import PROMPT_VERSION, settings
from .research_radar import RadarStore, _digest, _encode, evidence_id

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from ..Jobs.resource_contracts import ResourceAttempt


CARD_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS radar_card_charges (
        owner_id TEXT NOT NULL, day TEXT NOT NULL, monitor_id TEXT NOT NULL, attempts INTEGER NOT NULL,
        PRIMARY KEY(owner_id,day,monitor_id))""",
    """CREATE TABLE IF NOT EXISTS radar_card_heads (
        owner_id TEXT PRIMARY KEY, authority TEXT NOT NULL, generation BIGINT NOT NULL,
        job_uuid TEXT NOT NULL, lease_digest TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS radar_cards (
        owner_id TEXT NOT NULL, observation_id TEXT NOT NULL, configuration TEXT NOT NULL,
        status TEXT NOT NULL, ordered_at TEXT NOT NULL, result_json TEXT NOT NULL,
        PRIMARY KEY(owner_id,observation_id,configuration))""",
    "CREATE INDEX IF NOT EXISTS ix_radar_observation_links ON radar_links(owner_id,observation_id)",
)


# Marks an observation whose provider supplied a usable abstract, in the compact stored JSON.
HAS_ABSTRACT = '%"abstract_status":"available"%'
# Pauses after each failed model call. The next failure after the last pause is final.
RETRY_PAUSES = (timedelta(minutes=15), timedelta(minutes=30), timedelta(minutes=60))


def now() -> datetime:
    """UTC budget clock, independent of editable local schedules."""
    return datetime.now(timezone.utc)


def purge_cards(store: RadarStore, conn: Any) -> None:
    """Keep aggregate daily spend through deletion. Purge unreferenced evidence."""
    store._sql(
        conn,
        """DELETE FROM radar_cards WHERE owner_id=? AND NOT EXISTS
        (SELECT 1 FROM radar_observations o WHERE o.owner_id=radar_cards.owner_id
        AND o.id=radar_cards.observation_id)""",
    )


class CardStore(RadarStore):
    """Read current immutable evidence and serialize claims under the Radar owner lock."""

    def _rows(
        self,
        conn: Any = None,
        *,
        match: str | None = None,
        observation: str | None = None,
        watchlist: int | None = None,
        pending: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """Select the latest linked observation with an abstract, or an explicitly pinned version."""
        config = settings()
        configuration = _digest([config["provider"], config["model"], PROMPT_VERSION])
        at = now()
        charges = self._sql(
            conn, "SELECT monitor_id,attempts FROM radar_card_charges WHERE owner_id=? AND day=?", at.date().isoformat()
        ).rows
        spent = {row["monitor_id"]: row["attempts"] for row in charges}
        exhausted = sum(spent.values()) >= config["cards_per_day"]
        if pending and exhausted:
            return
        # A queue stops at its first eligible card. A count reads everything, and ranks it again per page.
        size = 100 if pending else 2000
        offset = 0
        while True:
            rows = self._sql(
                conn,
                """
                WITH observations AS (
                    SELECT DISTINCT l.owner_id,l.match_id,o.id,o.discovered_at
                    FROM radar_links l
                    JOIN radar_observations o ON o.owner_id=l.owner_id AND o.id=l.observation_id
                    JOIN radar_members b ON b.owner_id=l.owner_id AND b.id=l.match_id
                    JOIN watchlists w ON w.user_id=b.owner_id AND w.id=b.watchlist_id AND w.deleted_at IS NULL
                    WHERE l.owner_id=? AND l.match_id=COALESCE(?,l.match_id)
                    AND o.id=COALESCE(?,o.id) AND b.watchlist_id=COALESCE(?,b.watchlist_id)
                ), ranked AS (
                    SELECT b.*,ROW_NUMBER() OVER(PARTITION BY b.match_id ORDER BY
                        CASE WHEN e.evidence_json LIKE ? THEN 0 ELSE 1 END,b.discovered_at DESC,b.id) AS rn
                    FROM observations b JOIN radar_observations e ON e.owner_id=b.owner_id AND e.id=b.id
                )
                SELECT r.match_id,o.id AS oid,o.evidence_json,o.work_id,i.created_at,
                    m.id AS mid,m.revision,m.spec_json,original.spec_json AS original_spec,c.status,c.result_json,
                    (SELECT saved.result_json FROM radar_cards saved
                     WHERE saved.owner_id=r.owner_id AND saved.observation_id=r.id AND saved.status='ready'
                     ORDER BY saved.ordered_at DESC LIMIT 1) AS previous_ready
                FROM ranked r
                JOIN radar_observations o ON o.owner_id=r.owner_id AND o.id=r.id
                JOIN radar_links l ON l.owner_id=r.owner_id AND l.match_id=r.match_id AND l.observation_id=r.id
                LEFT JOIN radar_intents i ON i.owner_id=r.owner_id AND i.match_id=r.match_id AND i.observation_id=r.id
                JOIN radar_revisions original ON original.owner_id=l.owner_id AND original.monitor_id=l.monitor_id
                    AND original.revision=l.revision
                LEFT JOIN radar_monitors m ON m.owner_id=l.owner_id AND m.id=l.monitor_id
                    AND m.revision>=l.revision AND m.status='active'
                    AND EXISTS (SELECT 1 FROM scrape_jobs j JOIN watchlists w
                        ON w.user_id=j.user_id AND w.id=j.watchlist_id AND w.status='active'
                        WHERE j.user_id=m.owner_id AND j.id=m.job_id AND j.active=1
                        AND j.watchlist_id=m.watchlist_id AND j.wf_schedule_id=m.generation)
                LEFT JOIN radar_cards c ON c.owner_id=r.owner_id AND c.observation_id=r.id AND c.configuration=?
                WHERE r.rn=1 AND (?=0 OR (m.id IS NOT NULL AND i.created_at IS NOT NULL
                    AND COALESCE(c.status,'pending')='pending'))
                ORDER BY COALESCE(c.ordered_at,i.created_at), r.match_id,l.monitor_id,l.revision DESC
                LIMIT ? OFFSET ?
            """,
                match,
                observation,
                watchlist,
                HAS_ABSTRACT,
                configuration,
                int(pending),
                size,
                offset,
            ).rows
            for row in rows:
                data = dict(row)
                data.update(configuration=configuration, provider=config["provider"], model=config["model"])
                record = json.loads(row["evidence_json"])
                metadata = record.get("metadata") or {}
                abstract = record.get("abstract")
                locator = metadata.get("abstract_locator")
                spec = json.loads(row["spec_json"] or "{}")
                original = json.loads(row["original_spec"])
                target = {"provider": config["provider"], "model": config["model"]}
                same_query = all(original.get(k) == spec.get(k) for k in ("query", "confirmed_ids"))
                if (
                    not isinstance(abstract, str)
                    or not abstract.strip()
                    or len(abstract) > 64_000
                    or metadata.get("abstract_status") != "available"
                    or locator not in ("entry/summary", "abstract_inverted_index")
                ):
                    data.update(status="metadata", reason="abstract_unavailable")
                elif row["status"] in ("ready", "failed"):
                    data.update(json.loads(row["result_json"]))
                elif not (
                    row["created_at"]
                    and same_query
                    and original.get("analysis_enabled")
                    and spec.get("analysis_enabled")
                ):
                    data.update(status="metadata", reason="analysis_disabled")
                elif not all(target.values()) or any(s.get("analysis_target") != target for s in (original, spec)):
                    data.update(status="metadata", reason="analysis_target_unconfirmed")
                elif exhausted or spent.get(row["mid"], 0) >= spec["limits"]["cards_per_day"]:
                    tomorrow = (at + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
                    data.update(status="deferred", reason="daily_budget", next_eligible_at=tomorrow.isoformat())
                else:
                    data.update(status="pending")
                if row["status"] == "pending":
                    data.update(json.loads(row["result_json"]))
                if (
                    data["status"] == "metadata"
                    and data.get("reason") != "abstract_unavailable"
                    and row["previous_ready"]
                    and not pending
                ):
                    data.update(status="ready", reason=None, **json.loads(row["previous_ready"]))
                data.update(abstract=abstract, locator=locator, charge_day=at.date().isoformat())
                yield data
            if len(rows) < size:
                break
            offset += len(rows)

    @staticmethod
    def _public_card(row: dict[str, Any]) -> dict[str, Any]:
        """Never expose internal routing, budget details or private submission inputs."""
        card = {
            k: row.get(k)
            for k in (
                "status",
                "reason",
                "next_eligible_at",
                "version",
                "prompt_version",
                "analyzed_at",
            )
        }
        ready = row["status"] == "ready"
        return {
            **card,
            "observation_id": row["oid"],
            "provider": row["provider"] if ready else None,
            "model": row["model"] if ready else None,
            "claims": row.get("claims", []),
            "suggestions": row.get("suggestions", []),
        }

    def card(self, match_id: str, conn: Any = None, observation_id: str | None = None) -> dict[str, Any]:
        """Project one owner-authorized live or frozen input."""
        rows = self._rows(conn, match=match_id, observation=observation_id)
        best = max(rows, key=lambda r: (r["status"] != "metadata", r["status"] != "deferred"), default=None)
        if not best:
            raise KeyError("match_not_found")
        return self._public_card(best)

    def summary(self, watchlist_id: int) -> dict[str, Any]:
        """Count each visible membership once, with the age anchor for pending work."""
        self.db.get_watchlist(watchlist_id)
        states: dict[str, tuple[str, str]] = {}
        # Without a request for analysis there is no card to count.
        asked = self._sql(None, "SELECT 1 FROM radar_intents WHERE owner_id=? LIMIT 1").first
        for row in self._rows(watchlist=watchlist_id) if asked else ():
            if row["status"] != "metadata" and states.get(row["match_id"], ("",))[0] != "pending":
                states[row["match_id"]] = (row["status"], row["created_at"])
        counts = {
            status: sum(s == status for s, _ in states.values())
            for status in ("pending", "deferred", "failed", "ready")
        }
        oldest = min((t for s, t in states.values() if s in ("pending", "deferred")), default=None)
        return {**counts, "oldest_pending_at": oldest}

    def retry(self, match_id: str) -> dict[str, Any]:
        """Rejoin at the tail. A retry cannot reset daily spend or erase a published card."""
        with self._write() as conn:
            row = next(self._rows(conn, match=match_id), None)
            if not row:
                raise KeyError("match_not_found")
            if row["status"] == "failed":
                self._save(conn, row, "pending", {})
            return self.card(match_id, conn)

    def _save(
        self, conn: Any, row: dict[str, Any], status: str, result: dict[str, Any], ordered_at: str | None = None
    ) -> None:
        self._sql(
            conn,
            """INSERT INTO radar_cards VALUES (?,?,?,?,?,?)
            ON CONFLICT(owner_id,observation_id,configuration) DO UPDATE SET
            status=excluded.status,ordered_at=excluded.ordered_at,result_json=excluded.result_json
            WHERE radar_cards.status<>'ready'""",
            row["oid"],
            row["configuration"],
            status,
            ordered_at or now().isoformat(),
            _encode(result),
        )

    @staticmethod
    def _request(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "match_id": row["match_id"],
            "monitor_id": row["mid"],
            "revision": row["revision"],
            "observation_id": row["oid"],
            "configuration": row["configuration"],
        }

    def candidate(self) -> dict[str, Any] | None:
        """Durable FIFO across all monitors. Admission failure leaves this request recoverable.

        A card waiting after a model error holds the queue, so an outage costs a few attempts
        instead of one for every paper.
        """
        for row in self._rows(pending=True):
            if row["status"] == "pending":
                return None if row.get("retry_at", "") > now().isoformat() else self._request(row)
        return None

    def _current(self, conn: Any, request: dict[str, Any]) -> dict[str, Any] | None:
        """Re-evaluate links, immutable evidence, schedule, permissions and model target."""
        for row in self._rows(conn, match=request["match_id"]):
            if self._request(row) == request and row["status"] in ("pending", "deferred"):
                monitor = self.get(row["mid"], conn)
                self._live(conn, monitor)
                if evidence_id(row["work_id"], json.loads(row["evidence_json"])) == row["oid"]:
                    return row
        return None

    def begin(
        self, request: dict[str, Any], attempt: ResourceAttempt, authorized: Callable[[], bool]
    ) -> dict[str, Any] | None:
        """Atomically spend before egress. Same-generation recovery requires a new Jobs lease."""
        binding = attempt.binding
        if binding.scope.owner_user_id != self.owner:
            return None
        with self._write() as conn:
            row = self._current(conn, request)
            if not row or row["status"] != "pending" or not authorized():
                return None
            head = self._sql(conn, "SELECT * FROM radar_card_heads WHERE owner_id=?").first
            lease = _digest(attempt.lease_id)
            if head and (
                head["authority"] != binding.authority_uuid
                or head["generation"] > binding.generation
                or (
                    head["generation"] == binding.generation
                    and (head["job_uuid"] != attempt.job_uuid or head["lease_digest"] == lease)
                )
            ):
                return None
            self._sql(
                conn,
                """INSERT INTO radar_card_heads VALUES (?,?,?,?,?)
                ON CONFLICT(owner_id) DO UPDATE SET generation=excluded.generation,
                    job_uuid=excluded.job_uuid, lease_digest=excluded.lease_digest""",
                binding.authority_uuid,
                binding.generation,
                attempt.job_uuid,
                lease,
            )
            self._sql(
                conn,
                """INSERT INTO radar_card_charges VALUES (?,?,?,1)
                ON CONFLICT(owner_id,day,monitor_id) DO UPDATE SET attempts=radar_card_charges.attempts+1""",
                row["charge_day"],
                row["mid"],
            )
            self._save(conn, row, "pending", {"attempts": row.get("attempts", 0)})
            return {**request, **{key: row[key] for key in ("abstract", "locator", "provider", "model")}}

    def publish(
        self, request: dict[str, Any], attempt: ResourceAttempt, result: dict[str, Any], authorized: Callable[[], bool]
    ) -> bool:
        """Only the current publication generation and exact attempt can commit once."""
        if attempt.binding.scope.owner_user_id != self.owner:
            return False
        with self._write() as conn:
            head = self._sql(
                conn,
                """SELECT 1 FROM radar_card_heads WHERE owner_id=? AND authority=?
                AND generation=? AND job_uuid=? AND lease_digest=?""",
                attempt.binding.authority_uuid,
                attempt.binding.generation,
                attempt.job_uuid,
                _digest(attempt.lease_id),
            ).first
            if not head or not authorized():
                return False
            row = self._current(conn, request)
            if not row:
                return False
            attempts = row.get("attempts", 0)
            if result.get("reason") == "model_unavailable" and attempts < len(RETRY_PAUSES):
                retry_at = (now() + RETRY_PAUSES[attempts]).isoformat()
                # Return to the original place in the queue rather than the tail.
                self._save(conn, row, "pending", {"attempts": attempts + 1, "retry_at": retry_at}, row["created_at"])
                return True
            success = bool(result.get("claims"))
            if success:
                result = {
                    **result,
                    "provider": row["provider"],
                    "model": row["model"],
                    "prompt_version": PROMPT_VERSION,
                    "analyzed_at": now().isoformat(),
                    "version": _digest([self.owner, row["work_id"], row["oid"], row["configuration"], result]),
                }
            self._save(conn, row, "ready" if success else "failed", result)
            return True
