"""Owner-scoped explicit judgments and bounded ranking inputs for Research Radar."""

from typing import Any

from .research_radar import RadarCatalog


class RankingStore(RadarCatalog):
    """Derive every input from current Watchlist membership. Never persist ranking output."""

    def vote(self, watchlist_id: int, match_id: str, rating: str | None) -> None:
        """Serialize changes with membership removal, including individual erasure."""
        with self._write() as conn:
            watchlist = self.db.get_watchlist(watchlist_id, connection=conn)
            if rating is not None and watchlist.status != "active":
                raise KeyError("inactive_watchlist")
            member = self._sql(
                conn,
                """SELECT EXISTS (SELECT 1 FROM radar_aliases a
                         WHERE a.owner_id=m.owner_id AND a.work_id=m.work_id) AS registered
                   FROM radar_members m WHERE m.owner_id=? AND m.watchlist_id=? AND m.id=?""",
                watchlist_id,
                match_id,
            ).first
            if not member:
                raise KeyError("match_not_found")
            if rating is not None and not member["registered"]:
                raise ValueError("ambiguous_work")
            if rating is None:
                self._sql(conn, "DELETE FROM radar_feedback WHERE owner_id=? AND match_id=?", match_id)
            elif rating in {"relevant", "irrelevant"}:
                self._sql(
                    conn,
                    """INSERT INTO radar_feedback(owner_id,match_id,rating) VALUES (?,?,?)
                    ON CONFLICT(owner_id,match_id) DO UPDATE SET rating=excluded.rating""",
                    match_id,
                    rating,
                )
            else:
                raise ValueError("invalid_rating")

    def reset(self, watchlist_id: int) -> int:
        """Erase only this Watchlist's judgments, keeping shared works and triage intact."""
        with self._write() as conn:
            self.db.get_watchlist(watchlist_id, connection=conn)
            deleted = self._sql(
                conn,
                """DELETE FROM radar_feedback WHERE owner_id=? AND EXISTS (
                SELECT 1 FROM radar_members m WHERE m.owner_id=radar_feedback.owner_id
                AND m.id=radar_feedback.match_id AND m.watchlist_id=?)""",
                watchlist_id,
            )
            return int(deleted.rowcount)

    def imported_media(self, match_ids: list[str]) -> list[int]:
        """Find the owner's Media copies of at most 100 listed papers."""
        if not match_ids:
            return []
        marks = ",".join("?" * len(match_ids))
        rows = self._sql(
            None,
            f"""SELECT DISTINCT i.media_id FROM radar_imports i JOIN radar_members m
            ON m.owner_id=i.owner_id AND m.work_id=i.work_id
            WHERE i.owner_id=? AND i.media_id IS NOT NULL AND m.id IN ({marks}) ORDER BY i.media_id""",  # nosec B608
            *match_ids,
        ).rows
        return [int(row["media_id"]) for row in rows]

    def snapshot(self, watchlist_id: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Take one consistent sample in Updates order, excluding unregistered identity conflicts."""
        if self.db.get_watchlist(watchlist_id).status != "active":
            raise KeyError("inactive_watchlist")
        rows = self._sql(
            None,
            """WITH members AS (
            SELECT m.id,m.first_seen,w.title,f.rating AS feedback,
                   ROW_NUMBER() OVER (PARTITION BY (f.rating IS NULL) ORDER BY m.first_seen DESC,m.id) AS pos
            FROM radar_members m JOIN radar_works w ON w.owner_id=m.owner_id AND w.id=m.work_id
            LEFT JOIN radar_feedback f ON f.owner_id=m.owner_id AND f.match_id=m.id
            WHERE m.owner_id=? AND m.watchlist_id=? AND EXISTS (
                SELECT 1 FROM radar_aliases a WHERE a.owner_id=m.owner_id AND a.work_id=m.work_id)
        ) SELECT id,first_seen,title,feedback FROM members WHERE pos<=50 ORDER BY first_seen DESC,id""",
            watchlist_id,
        ).rows
        return ([dict(r) for r in rows if r["feedback"] is not None], [dict(r) for r in rows if r["feedback"] is None])
