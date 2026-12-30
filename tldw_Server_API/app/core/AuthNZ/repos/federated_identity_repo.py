from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError
from tldw_Server_API.app.core.AuthNZ.repos._dual_backend import affected_rows, dollar, row_dict
from tldw_Server_API.app.core.DB_Management.federated_identity_writes import BIND_OR_REFRESH_IDENTITY
from tldw_Server_API.app.core.exceptions import FederatedIdentityConflict


def _normalize_status(status: str | None) -> str:
    normalized = (status or "active").strip().lower()
    if not normalized:
        raise ValueError("status must not be empty")
    return normalized


@dataclass
class FederatedIdentityRepo:
    """Repository for links between external subjects and local users."""

    db_pool: DatabasePool

    async def ensure_tables(self) -> None:
        try:
            if getattr(self.db_pool, "pool", None) is not None:
                from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import (
                    ensure_identity_federation_tables_pg,
                )

                ok = await ensure_identity_federation_tables_pg(self.db_pool)
                if not ok:
                    raise RuntimeError("PostgreSQL identity federation schema ensure failed")
                return

            provider_row = await self.db_pool.fetchone(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='identity_providers'"
            )
            identity_row = await self.db_pool.fetchone(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='federated_identities'"
            )
            if not provider_row or not identity_row:
                raise RuntimeError(
                    "SQLite identity federation tables are missing. "
                    "Run the AuthNZ migrations/bootstrap (see "
                    "'python -m tldw_Server_API.app.core.AuthNZ.initialize')."
                )
        except Exception as exc:
            logger.error(f"FederatedIdentityRepo.ensure_tables failed: {exc}")
            raise

    _row_to_dict = staticmethod(row_dict)

    @classmethod
    def _normalize_row(cls, row: Any) -> dict[str, Any]:
        data = cls._row_to_dict(row)
        for key in ("last_seen_at", "created_at", "updated_at"):
            value = data.get(key)
            if isinstance(value, datetime):
                data[key] = value.isoformat()
        return data

    async def upsert_identity(
        self,
        *,
        identity_provider_id: int,
        external_subject: str,
        user_id: int,
        external_username: str | None = None,
        external_email: str | None = None,
        last_claims_hash: str | None = None,
        status: str = "active",
        last_seen_at: datetime | None = None,
        conn: Any | None = None,
    ) -> dict[str, Any]:
        """Bind a subject or refresh the existing owner's claims in a single write.

        Keep the identity-write guard and the upsert on the caller's connection.
        A losing writer gets a domain conflict, including across an outer transaction.
        """
        status_value = _normalize_status(status)
        seen_at = last_seen_at or datetime.now(timezone.utc)
        subject = external_subject.strip()
        if not subject:
            raise ValueError("Federated subject must not be empty")
        params = (
            int(identity_provider_id),
            subject,
            int(user_id),
            external_username,
            external_email,
            last_claims_hash,
        )
        try:
            transaction = self.db_pool.transaction() if conn is None else conn.transaction()
            async with transaction as owned:
                db = owned if conn is None else conn
                if getattr(self.db_pool, "pool", None) is not None:
                    row = await db.fetchrow(dollar(BIND_OR_REFRESH_IDENTITY), *params, seen_at, status_value)
                else:
                    cursor = await db.execute(BIND_OR_REFRESH_IDENTITY, (*params, seen_at.isoformat(), status_value))
                    row = await cursor.fetchone()
        except Exception as exc:
            logger.bind(error_type=type(exc).__name__).error("FederatedIdentityRepo.upsert_identity failed")
            if conn is None or isinstance(exc, DatabaseError):
                raise
            raise DatabaseError("Failed to write the federated identity link") from exc

        if row is None:
            raise FederatedIdentityConflict()
        return self._normalize_row(row)

    async def get_by_provider_subject(
        self,
        *,
        identity_provider_id: int,
        external_subject: str,
    ) -> dict[str, Any] | None:
        try:
            if getattr(self.db_pool, "pool", None) is not None:
                row = await self.db_pool.fetchone(
                    """
                    SELECT id, identity_provider_id, external_subject, user_id, external_username,
                           external_email, last_claims_hash, last_seen_at, status, created_at, updated_at
                    FROM federated_identities
                    WHERE identity_provider_id = $1 AND external_subject = $2
                    """,
                    int(identity_provider_id),
                    external_subject.strip(),
                )
            else:
                row = await self.db_pool.fetchone(
                    """
                    SELECT id, identity_provider_id, external_subject, user_id, external_username,
                           external_email, last_claims_hash, last_seen_at, status, created_at, updated_at
                    FROM federated_identities
                    WHERE identity_provider_id = ? AND external_subject = ?
                    """,
                    (int(identity_provider_id), external_subject.strip()),
                )
            return self._normalize_row(row) if row else None
        except Exception as exc:
            logger.error(f"FederatedIdentityRepo.get_by_provider_subject failed: {exc}")
            raise

    async def list_for_user(self, *, user_id: int) -> list[dict[str, Any]]:
        try:
            if getattr(self.db_pool, "pool", None) is not None:
                rows = await self.db_pool.fetchall(
                    """
                    SELECT id, identity_provider_id, external_subject, user_id, external_username,
                           external_email, last_claims_hash, last_seen_at, status, created_at, updated_at
                    FROM federated_identities
                    WHERE user_id = $1
                    ORDER BY identity_provider_id, external_subject
                    """,
                    int(user_id),
                )
            else:
                rows = await self.db_pool.fetchall(
                    """
                    SELECT id, identity_provider_id, external_subject, user_id, external_username,
                           external_email, last_claims_hash, last_seen_at, status, created_at, updated_at
                    FROM federated_identities
                    WHERE user_id = ?
                    ORDER BY identity_provider_id, external_subject
                    """,
                    (int(user_id),),
                )
            return [self._normalize_row(row) for row in rows]
        except Exception as exc:
            logger.error(f"FederatedIdentityRepo.list_for_user failed: {exc}")
            raise

    async def delete_identity_links_created_since(self, *, user_id: int, since: datetime) -> int:
        """Delete the user's SSO links created after ``since``; return how many (TASK-15679 take-back)."""
        if getattr(self.db_pool, "pool", None) is not None:
            result = await self.db_pool.execute(
                "DELETE FROM federated_identities WHERE user_id = $1 AND created_at > $2::timestamptz",
                int(user_id),
                since,
            )
        else:
            result = await self.db_pool.execute(
                "DELETE FROM federated_identities WHERE user_id = ? AND datetime(created_at) > datetime(?)",
                int(user_id),
                since.isoformat(),
            )
        return affected_rows(result)
