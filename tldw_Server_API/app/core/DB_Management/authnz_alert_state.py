"""Atomic partial updates to the AuthNZ admin alert overlay."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool

_STATE_FIELDS = (
    "assigned_to_user_id",
    "snoozed_until",
    "escalated_severity",
    "acknowledged_at",
    "dismissed_at",
)

# DatabasePool.fetchone converts positional question marks for asyncpg.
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
    pool: DatabasePool,
    *,
    alert_identity: str,
    changes: Mapping[str, object],
    updated_by_user_id: int | None,
) -> Any:
    """Insert missing fields as NULL, preserving omitted fields on conflict."""
    # Bind presence separately so an explicit NULL can clear a previous value.
    params = (
        alert_identity,
        *(changes.get(field) for field in _STATE_FIELDS),
        updated_by_user_id,
        *(field in changes for field in _STATE_FIELDS),
    )
    if pool.pool is not None:
        return await pool.fetchone(_UPSERT + " RETURNING *", *params)

    # Read back on the same write connection, without requiring SQLite RETURNING.
    async with pool.transaction() as conn:
        await conn.execute(_UPSERT, params)
        cursor = await conn.execute(
            "SELECT * FROM admin_alert_state WHERE alert_identity = ?", (alert_identity,),
        )
        return await cursor.fetchone()
