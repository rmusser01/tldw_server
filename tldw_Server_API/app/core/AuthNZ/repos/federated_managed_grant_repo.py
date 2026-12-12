from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.repos._dual_backend import row_dict
from tldw_Server_API.app.core.DB_Management import federated_grants


def _normalize_grant_kind(grant_kind: str) -> str:
    normalized = str(grant_kind or "").strip().lower()
    if normalized not in {"org", "team", "role"}:
        raise ValueError(f"Unsupported grant_kind: {grant_kind}")
    return normalized


def _normalize_target_ref(target_ref: str) -> str:
    normalized = str(target_ref or "").strip()
    if not normalized:
        raise ValueError("target_ref must not be empty")
    return normalized


@dataclass
class FederatedManagedGrantRepo:
    """Repository for provider-managed membership and role provenance."""

    db_pool: DatabasePool

    async def ensure_tables(self) -> None:
        try:
            if getattr(self.db_pool, "pool", None) is not None:
                if await federated_grants.ownership_table_exists(self.db_pool):
                    return
                from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import (
                    ensure_identity_federation_tables_pg,
                )

                ok = await ensure_identity_federation_tables_pg(self.db_pool)
                if not ok:
                    raise RuntimeError("PostgreSQL identity federation schema ensure failed")
                return

            row = await self.db_pool.fetchone(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='federated_managed_grants'"
            )
            if not row:
                raise RuntimeError(
                    "SQLite federated_managed_grants table is missing. "
                    "Run the AuthNZ migrations/bootstrap (see "
                    "'python -m tldw_Server_API.app.core.AuthNZ.initialize')."
                )
        except Exception as exc:
            logger.error(f"FederatedManagedGrantRepo.ensure_tables failed: {exc}")
            raise

    _row_to_dict = staticmethod(row_dict)

    @classmethod
    def _normalize_row(cls, row: Any) -> dict[str, Any]:
        data = cls._row_to_dict(row)
        for key in ("created_at", "updated_at"):
            value = data.get(key)
            if isinstance(value, datetime):
                data[key] = value.isoformat()
        return data

    async def list_for_provider_user(
        self,
        *,
        identity_provider_id: int,
        user_id: int,
    ) -> list[dict[str, Any]]:
        try:
            if getattr(self.db_pool, "pool", None) is not None:
                rows = await self.db_pool.fetchall(
                    """
                    SELECT id, identity_provider_id, user_id, grant_kind, target_ref, created_at, updated_at
                    FROM federated_managed_grants
                    WHERE identity_provider_id = $1 AND user_id = $2
                    ORDER BY grant_kind, target_ref
                    """,
                    int(identity_provider_id),
                    int(user_id),
                )
            else:
                rows = await self.db_pool.fetchall(
                    """
                    SELECT id, identity_provider_id, user_id, grant_kind, target_ref, created_at, updated_at
                    FROM federated_managed_grants
                    WHERE identity_provider_id = ? AND user_id = ?
                    ORDER BY grant_kind, target_ref
                    """,
                    (int(identity_provider_id), int(user_id)),
                )
            return [self._normalize_row(row) for row in rows]
        except Exception as exc:
            logger.error(f"FederatedManagedGrantRepo.list_for_provider_user failed: {exc}")
            raise

    async def upsert_grant(
        self,
        *,
        identity_provider_id: int,
        user_id: int,
        grant_kind: str,
        target_ref: str,
        conn: Any | None = None,
    ) -> dict[str, Any]:
        """Record provenance in the supplied transaction, or a standalone one."""
        args = (
            self.db_pool.pool is not None,
            int(identity_provider_id),
            int(user_id),
            _normalize_grant_kind(grant_kind),
            _normalize_target_ref(target_ref),
        )
        if conn is not None:
            return self._normalize_row(await federated_grants.record_owner(conn, *args))
        async with self.db_pool.transaction() as owned:
            return self._normalize_row(await federated_grants.record_owner(owned, *args))

    async def delete_grant(
        self,
        *,
        identity_provider_id: int,
        user_id: int,
        grant_kind: str,
        target_ref: str,
        conn: Any | None = None,
    ) -> bool:
        """Delete provenance atomically with a revocation when a caller supplies a connection."""
        args = (
            self.db_pool.pool is not None,
            int(identity_provider_id),
            int(user_id),
            _normalize_grant_kind(grant_kind),
            _normalize_target_ref(target_ref),
        )
        if conn is not None:
            return await federated_grants.release_owner(conn, *args)
        async with self.db_pool.transaction() as owned:
            return await federated_grants.release_owner(owned, *args)
