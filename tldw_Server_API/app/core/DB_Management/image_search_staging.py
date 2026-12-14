"""Shared staging reservations, authoritative publication and reclaim accounting."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import Any

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS image_search_staging (
        token_digest TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL,
        request_id TEXT NOT NULL,
        storage_path TEXT NOT NULL UNIQUE,
        mime_type TEXT NOT NULL,
        byte_size BIGINT NOT NULL CHECK(byte_size > 0),
        expires_at DOUBLE PRECISION NOT NULL,
        state TEXT NOT NULL CHECK(state IN ('pending', 'live', 'revoked'))
    )""",
    "CREATE INDEX IF NOT EXISTS image_search_staging_expiry ON image_search_staging(state, expires_at)",
    "CREATE TABLE IF NOT EXISTS image_search_staging_quota_lock (id INTEGER PRIMARY KEY)",
    "INSERT INTO image_search_staging_quota_lock(id) VALUES (1) ON CONFLICT DO NOTHING",
)


def create_sqlite_staging_schema(conn: Any) -> None:
    """Register through AuthNZ's existing SQLite migration transaction."""
    for statement in _SCHEMA:
        conn.execute(statement)


async def create_postgres_staging_schema(conn: Any) -> None:
    """Apply the same schema in the existing PostgreSQL bootstrap transaction."""
    for statement in _SCHEMA:
        await conn.execute(statement)


def _timestamp(value: datetime) -> float:
    """Keep expiry comparisons independent of database timezone coercion."""
    if value.utcoffset() != timedelta(0):
        raise ValueError("Staging timestamps require aware UTC")
    return value.timestamp()


class StagingQuotaExceeded(ValueError):
    """All reserved bytes count until physical reclamation succeeds."""


class StagingDAL:
    """Use the configured asynchronous AuthNZ pool for shared record state."""

    def __init__(self, pool: Any) -> None:
        self.pool = pool

    @property
    def shared_records(self) -> bool:
        """Only the configured PostgreSQL pool proves distributed records."""
        return self.pool.pool is not None

    async def validate_schema(self) -> None:
        """Check that a serving connection can use the owner-provisioned schema."""
        async with self.pool.transaction(read_only=True) as conn:
            await self._rows(
                conn,
                "SELECT token_digest, owner_id, request_id, storage_path, mime_type, byte_size, expires_at, state "
                "FROM image_search_staging LIMIT 0",
            )
            quota_lock = await self._rows(conn, "SELECT id FROM image_search_staging_quota_lock WHERE id = 1")
            has_grants = not self.shared_records or await conn.fetchval(
                "SELECT has_table_privilege('image_search_staging', 'INSERT') "
                "AND has_table_privilege('image_search_staging', 'UPDATE') "
                "AND has_table_privilege('image_search_staging', 'DELETE') "
                "AND has_table_privilege('image_search_staging_quota_lock', 'UPDATE')"
            )
        if not quota_lock:
            raise ValueError("Image staging quota lock is unavailable")
        if not has_grants:
            raise ValueError("PostgreSQL image staging grants are incomplete")

    async def _rows(self, conn: Any, query: str, *args: Any) -> list[dict[str, Any]]:
        if self.shared_records:
            return [dict(row) for row in await conn.fetch(query, *args)]
        cursor = await conn.execute(query, args)
        return [dict(row) for row in await cursor.fetchall()]

    async def reserve_record(
        self,
        token_digest: str,
        owner_id: str,
        request_id: str,
        storage_path: str,
        mime_type: str,
        byte_size: int,
        expires_at: datetime,
        quota_bytes: int,
    ) -> None:
        """Atomically reserve capacity before bytes are written; never publish here."""
        if type(byte_size) is not int or type(quota_bytes) is not int or byte_size < 1 or quota_bytes < 1:
            raise ValueError("Staging sizes require positive integers")
        expiry = _timestamp(expires_at)
        async with self.pool.transaction() as conn:
            # A shared row lock serializes the sum+insert on PostgreSQL; SQLite uses BEGIN IMMEDIATE.
            if not await self._rows(conn, "UPDATE image_search_staging_quota_lock SET id = 1 WHERE id = 1 RETURNING id"):
                raise ValueError("Image staging quota lock is unavailable")
            total = (await self._rows(conn, "SELECT COALESCE(SUM(byte_size), 0) AS used FROM image_search_staging"))[0][
                "used"
            ]
            admitted = total + byte_size <= quota_bytes
            if admitted:
                await self._rows(
                    conn,
                    """INSERT INTO image_search_staging
                    (token_digest, owner_id, request_id, storage_path, mime_type, byte_size, expires_at, state)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, 'pending') RETURNING token_digest""",
                    token_digest,
                    owner_id,
                    request_id,
                    storage_path,
                    mime_type,
                    byte_size,
                    expiry,
                )
        if not admitted:
            raise StagingQuotaExceeded("Transient image quota exhausted")

    async def create_record(
        self,
        token_digest: str,
        owner_id: str,
        request_id: str,
        storage_path: str,
        mime_type: str,
        byte_size: int,
        expires_at: datetime,
    ) -> None:
        """Publish only an existing unchanged, unexpired pending reservation."""
        async with self.pool.transaction() as conn:
            rows = await self._rows(
                conn,
                """UPDATE image_search_staging SET state = 'live'
                WHERE token_digest = $1 AND owner_id = $2 AND request_id = $3
                AND storage_path = $4 AND mime_type = $5 AND byte_size = $6
                AND expires_at = $7 AND state = 'pending' AND expires_at > $8
                RETURNING token_digest""",
                token_digest,
                owner_id,
                request_id,
                storage_path,
                mime_type,
                byte_size,
                _timestamp(expires_at),
                datetime.now(timezone.utc).timestamp(),
            )
        if not rows:
            raise ValueError("Staging reservation is no longer publishable")

    async def get_live_record(self, token_digest: str, now: datetime) -> Mapping[str, Any] | None:
        """Consult authoritative state for every read."""
        row = await self.pool.fetchone(
            "SELECT * FROM image_search_staging WHERE token_digest = ? AND state = 'live' AND expires_at > ?",
            token_digest,
            _timestamp(now),
        )
        return dict(row) if row is not None else None

    async def revoke_record(self, token_digest: str) -> None:
        """Remove read authority before attempting physical deletion."""
        await self.pool.execute(
            "UPDATE image_search_staging SET state = 'revoked' WHERE token_digest = ?", token_digest
        )

    async def get_record(self, token_digest: str) -> Mapping[str, Any] | None:
        """Return cleanup ownership even after publication has been revoked."""
        row = await self.pool.fetchone("SELECT * FROM image_search_staging WHERE token_digest = ?", token_digest)
        return dict(row) if row is not None else None

    async def expired_records(self, now: datetime) -> list[Mapping[str, Any]]:
        """Include revoked deletions and expired pending/crashed reservations."""
        rows = await self.pool.fetchall(
            "SELECT * FROM image_search_staging WHERE state = 'revoked' OR expires_at <= ?",
            _timestamp(now),
        )
        return [dict(row) for row in rows]

    async def retire_record(self, token_digest: str) -> None:
        """Release reserved bytes only after storage confirms complete deletion."""
        await self.pool.execute(
            "DELETE FROM image_search_staging WHERE token_digest = ? AND state = 'revoked'",
            token_digest,
        )
