"""Atomic partial updates to the AuthNZ admin alert overlay."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from tldw_Server_API.app.core.DB_Management.transaction_queries import fetch_one

_STATE_FIELDS = (
    "assigned_to_user_id",
    "snoozed_until",
    "escalated_severity",
    "acknowledged_at",
    "dismissed_at",
)

STATE_COLUMNS = ("alert_identity", *_STATE_FIELDS, "updated_by_user_id", "updated_at")
_UPSERT = """
    INSERT INTO admin_alert_state (
        alert_identity, assigned_to_user_id, snoozed_until, escalated_severity,
        acknowledged_at, dismissed_at, updated_by_user_id, updated_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
    ON CONFLICT (alert_identity) DO UPDATE SET
        assigned_to_user_id = CASE WHEN ? THEN excluded.assigned_to_user_id
            ELSE admin_alert_state.assigned_to_user_id END,
        snoozed_until = CASE WHEN ? THEN excluded.snoozed_until
            ELSE admin_alert_state.snoozed_until END,
        escalated_severity = CASE WHEN ? THEN excluded.escalated_severity
            ELSE admin_alert_state.escalated_severity END,
        acknowledged_at = CASE WHEN ? THEN excluded.acknowledged_at
            ELSE admin_alert_state.acknowledged_at END,
        dismissed_at = CASE WHEN ? THEN excluded.dismissed_at
            ELSE admin_alert_state.dismissed_at END,
        updated_by_user_id = excluded.updated_by_user_id,
        updated_at = CURRENT_TIMESTAMP
"""


async def write_alert_state(
    conn: Any,
    *,
    postgres: bool,
    alert_identity: str,
    changes: Mapping[str, object],
    updated_by_user_id: int | None,
) -> dict[str, Any] | None:
    """Preserve omitted fields and use the same transaction as the history event."""
    # Bind presence separately so an explicit NULL can clear a previous value.
    params = (
        alert_identity,
        *(changes.get(field) for field in _STATE_FIELDS),
        updated_by_user_id,
        *(field in changes for field in _STATE_FIELDS),
    )
    if postgres:
        return await fetch_one(conn, True, _UPSERT + " RETURNING *", params, STATE_COLUMNS)
    await conn.execute(_UPSERT, params)
    return await fetch_one(
        conn, False, "SELECT * FROM admin_alert_state WHERE alert_identity = ?", (alert_identity,), STATE_COLUMNS
    )


async def write_alert_event(
    conn: Any, *, postgres: bool, identity: str, action: str, actor: int | None, details: str | None, timestamp: Any
) -> dict[str, Any] | None:
    """Append and read back one event on the owning connection."""
    statement = """
        INSERT INTO admin_alert_events (alert_identity, action, actor_user_id, details_json, created_at)
        VALUES (?, ?, ?, ?, ?)
    """
    columns = ("id", "alert_identity", "action", "actor_user_id", "details_json", "created_at")
    params = (identity, action, actor, details, timestamp)
    if postgres:
        return await fetch_one(conn, True, statement + " RETURNING *", params, columns)
    cursor = await conn.execute(statement, params)
    return await fetch_one(
        conn, False, "SELECT * FROM admin_alert_events WHERE id = ?", (cursor.lastrowid,), columns
    )
