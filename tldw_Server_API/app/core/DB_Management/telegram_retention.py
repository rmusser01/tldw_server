"""Bounded, write-triggered retention for Telegram's transient AuthNZ records."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING

import asyncpg
from loguru import logger

from tldw_Server_API.app.core.exceptions import DatabaseError

if TYPE_CHECKING:
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool

_BATCH_SIZE = 32


class TelegramRetention(Enum):
    """Fixed statements for the three expiring tables, excluding durable actor links."""

    RECEIPTS = "DELETE FROM telegram_webhook_receipts WHERE id IN (SELECT id FROM telegram_webhook_receipts"
    PAIRING_CODES = "DELETE FROM telegram_pairing_codes WHERE id IN (SELECT id FROM telegram_pairing_codes"
    APPROVALS = "DELETE FROM telegram_pending_approvals WHERE id IN (SELECT id FROM telegram_pending_approvals"

    async def prune_expired(self, pool: DatabasePool, now: datetime) -> None:
        """Attempt one oldest-first batch before the write, retrying on subsequent writes.

        Use a separate statement so a failed cleanup cannot abort a PostgreSQL
        receipt transaction. The same-key replay check remains in that transaction
        even when its expired receipt is beyond this batch.
        """
        cutoff: datetime | str
        if pool.pool is not None:
            cutoff = now if now.tzinfo is None else now.astimezone(timezone.utc).replace(tzinfo=None)
            suffix = " WHERE expires_at <= ? ORDER BY expires_at, id LIMIT ? FOR UPDATE SKIP LOCKED)"
        else:
            cutoff = now.isoformat()
            suffix = " WHERE datetime(expires_at) <= datetime(?) ORDER BY datetime(expires_at), id LIMIT ?)"
        try:
            await pool.execute(self.value + suffix, cutoff, _BATCH_SIZE)
        except (DatabaseError, sqlite3.Error, asyncpg.PostgresError, asyncpg.InterfaceError, OSError, RuntimeError) as exc:
            logger.bind(error_type=type(exc).__name__).warning(
                "Telegram {} cleanup failed, will retry on next write", self.name
            )
