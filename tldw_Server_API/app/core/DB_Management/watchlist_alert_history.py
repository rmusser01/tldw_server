"""Bounded, owner-scoped totals for completed Watchlists rule evaluations."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase

EVALUATION_DDL = """
    CREATE TABLE IF NOT EXISTS watchlist_alert_evaluations (
        user_id TEXT NOT NULL,
        watchlist_id BIGINT NOT NULL,
        run_id BIGINT NOT NULL,
        evaluated_at TEXT NOT NULL,
        checks BIGINT NOT NULL,
        matches BIGINT NOT NULL,
        errors BIGINT NOT NULL,
        notifications_json TEXT NOT NULL,
        PRIMARY KEY (user_id, watchlist_id, run_id)
    );
"""
EVALUATION_RLS_DDL = """
    ALTER TABLE watchlist_alert_evaluations ENABLE ROW LEVEL SECURITY;
    ALTER TABLE watchlist_alert_evaluations FORCE ROW LEVEL SECURITY;
    DROP POLICY IF EXISTS watchlist_evaluation_owner ON watchlist_alert_evaluations;
    CREATE POLICY watchlist_evaluation_owner ON watchlist_alert_evaluations
        USING (user_id = NULLIF(current_setting('app.current_user_id', true), ''))
        WITH CHECK (user_id = NULLIF(current_setting('app.current_user_id', true), ''));
"""
_HISTORY_SIZE = 5


@dataclass
class EvaluationCounts:
    """Count eligible rule/item pairs separately from unique notifications."""

    checks: int = 0
    matches: int = 0
    errors: int = 0
    notifications: dict[str, int] = field(default_factory=dict)

    evaluated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def record_notification(self, outcome: str) -> None:
        """Keep coarse states only, including for unrecognized notifier responses."""
        if outcome not in ("logged", "failed", "skipped", "batched", "error", "snoozed"):
            outcome = "unknown"
        self.notifications[outcome] = self.notifications.get(outcome, 0) + 1


def save_evaluation(db: WatchlistsDatabase, watchlist_id: int, run_id: int, counts: EvaluationCounts) -> None:
    """Store totals once a run finishes. No eligible checks is different from zero matches."""
    if not counts.checks and not counts.errors:
        return
    owner = (db.user_id, watchlist_id)
    with scoped_context(user_id=int(db.user_id)), db.transaction() as conn:
        # SQLite already serializes writes. Lock only this list on PostgreSQL
        # so concurrent runs see the previous writer when pruning older checks.
        if db.backend.backend_type == BackendType.POSTGRESQL:
            db.backend.execute(
                "SELECT id FROM watchlists WHERE user_id = ? AND id = ? FOR UPDATE", owner, connection=conn
            )
        db.backend.execute(
            """INSERT INTO watchlist_alert_evaluations
               (user_id, watchlist_id, run_id, evaluated_at, checks, matches, errors, notifications_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (user_id, watchlist_id, run_id) DO NOTHING""",
            (
                *owner,
                run_id,
                counts.evaluated_at,
                counts.checks,
                counts.matches,
                counts.errors,
                json.dumps(counts.notifications),
            ),
            connection=conn,
        )
        db.backend.execute(
            """DELETE FROM watchlist_alert_evaluations WHERE user_id = ? AND watchlist_id = ?
               AND run_id NOT IN (SELECT run_id FROM watchlist_alert_evaluations
               WHERE user_id = ? AND watchlist_id = ? ORDER BY evaluated_at DESC, run_id DESC LIMIT ?)""",
            (*owner, *owner, _HISTORY_SIZE),
            connection=conn,
        )


def recent_evaluations(db: WatchlistsDatabase, watchlist_id: int) -> list[dict[str, Any]]:
    """Read the latest evaluations across all inbox filters for one authorized Watchlist."""
    with scoped_context(user_id=int(db.user_id)):
        rows = db.backend.execute(
            """SELECT run_id, evaluated_at, checks, matches, errors, notifications_json
               FROM watchlist_alert_evaluations WHERE user_id = ? AND watchlist_id = ?
               ORDER BY evaluated_at DESC, run_id DESC LIMIT ?""",
            (db.user_id, watchlist_id, _HISTORY_SIZE),
        ).rows
    entries = [dict(row) for row in rows]
    for entry in entries:
        entry["notifications"] = json.loads(entry.pop("notifications_json"))
    return entries
