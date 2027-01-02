"""Serialize administrative settings updates across AuthNZ workers."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool


async def read_setting(pool: DatabasePool, key: str) -> str | None:
    """Return the serialized value or None if no worker has written this setting."""
    row = await pool.fetchone("SELECT value_json FROM admin_settings WHERE setting_key = ?", key)
    return row["value_json"] if row else None


async def modify_setting(pool: DatabasePool, key: str, transform: Callable[[str | None], str]) -> str:
    """Apply a synchronous transformation to the latest committed value under a write lock."""
    async with pool.transaction() as conn:
        if pool.pool is not None:
            # A SELECT FOR UPDATE alone cannot lock an absent key. Seed it in this
            # transaction so simultaneous first writes serialize on the primary key,
            # while passing None to transform() when this transaction created the row.
            inserted = await conn.fetchval(
                "INSERT INTO admin_settings (setting_key, value_json, updated_at) VALUES ($1, '{}', $2) "
                "ON CONFLICT (setting_key) DO NOTHING RETURNING 1",
                key,
                datetime.now(timezone.utc).isoformat(),
            )
            previous = await conn.fetchval(
                "SELECT value_json FROM admin_settings WHERE setting_key = $1 FOR UPDATE", key
            )
            value = transform(None if inserted is not None else previous)
            await conn.execute(
                "INSERT INTO admin_settings (setting_key, value_json, updated_at) VALUES ($1, $2, $3) "
                "ON CONFLICT (setting_key) DO UPDATE SET value_json = EXCLUDED.value_json, "
                "updated_at = EXCLUDED.updated_at",
                key,
                value,
                datetime.now(timezone.utc).isoformat(),
            )
        else:
            # DatabasePool starts SQLite write transactions with BEGIN IMMEDIATE.
            cursor = await conn.execute("SELECT value_json FROM admin_settings WHERE setting_key = ?", (key,))
            row = await cursor.fetchone()
            value = transform(row[0] if row else None)
            await conn.execute(
                "INSERT INTO admin_settings (setting_key, value_json, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT (setting_key) DO UPDATE SET value_json = excluded.value_json, "
                "updated_at = excluded.updated_at",
                (key, value, datetime.now(timezone.utc).isoformat()),
            )
    return value
