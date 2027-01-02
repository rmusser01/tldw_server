from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from itertools import batched
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.app.core.DB_Management.privilege_trend_history import (
    BASELINE_BATCH_SIZE,
    SNAPSHOT_BATCH_SIZE,
    baseline_sql,
    snapshot_upsert_sql,
)
from tldw_Server_API.app.core.PrivilegeMaps.db_utils import execute_transaction_sql


@dataclass
class TrendBaseline:
    users: int
    endpoints: int
    scopes: int
    generated_at: datetime | None


class PrivilegeTrendStore:
    """Persists privilege summary history to support trend calculations."""

    def __init__(self, pool: DatabasePool | None = None) -> None:
        self._pool = pool
        self._initialized = False

    async def record_snapshot(
        self,
        *,
        scope: str,
        group_by: str,
        catalog_version: str,
        generated_at: datetime,
        buckets: Sequence[dict[str, Any]],
        team_id: str | None = None,
        org_id: str | None = None,
    ) -> None:
        if not buckets:
            return
        pool = await self._get_pool()
        await self._ensure_schema(pool)
        team_bucket = self._normalize_bucket(team_id, default="__none__")
        org_bucket = self._org_bucket(scope, org_id)
        timestamp = self._to_iso(generated_at)

        # PostgreSQL cannot update a conflict key twice in one INSERT. Keep
        # the last normalized value, as sequential replacements did.
        rows: dict[str, tuple[Any, ...]] = {}
        for bucket in buckets:
            key = str(bucket.get("key") or "").strip()
            if not key:
                continue
            metadata = {k: v for k, v in bucket.items() if k not in {"key", "users", "endpoints", "scopes"}}
            rows[key] = (
                scope,
                group_by,
                key,
                team_bucket,
                org_bucket,
                timestamp,
                int(bucket.get("users") or 0),
                int(bucket.get("endpoints") or 0),
                int(bucket.get("scopes") or 0),
                catalog_version,
                json.dumps(metadata, default=str) if metadata else None,
            )

        async with pool.transaction() as conn:
            for batch in batched(rows.values(), SNAPSHOT_BATCH_SIZE):
                params = tuple(value for row in batch for value in row)
                await execute_transaction_sql(pool, conn, snapshot_upsert_sql(len(batch)), params)

    async def compute_trends(
        self,
        *,
        scope: str,
        group_by: str,
        bucket_counts: dict[str, dict[str, int]],
        window_start: datetime,
        window_end: datetime,
        team_id: str | None = None,
        org_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if not bucket_counts:
            return []
        pool = await self._get_pool()
        await self._ensure_schema(pool)
        team_bucket = self._normalize_bucket(team_id, default="__none__")
        org_bucket = self._org_bucket(scope, org_id)
        window_start_iso = self._to_iso(window_start)
        window_end_iso = self._to_iso(window_end)

        baselines = {}
        for keys in batched(bucket_counts, BASELINE_BATCH_SIZE):
            rows = await pool.fetchall(
                baseline_sql(len(keys)),
                (window_start_iso, window_start_iso, scope, group_by, team_bucket, org_bucket, *keys),
            )
            for row in rows:
                record = self._row_to_dict(row)
                baselines[record["bucket_key"]] = TrendBaseline(
                    users=int(record["users"]),
                    endpoints=int(record["endpoints"]),
                    scopes=int(record["scopes"]),
                    generated_at=self._parse_datetime(record["generated_at"]),
                )

        trends: list[dict[str, Any]] = []
        for key, counts in bucket_counts.items():
            baseline = baselines.get(key)
            if baseline is None:
                baseline = TrendBaseline(users=0, endpoints=0, scopes=0, generated_at=None)
            delta_users = int(counts.get("users", 0)) - baseline.users
            delta_endpoints = int(counts.get("endpoints", 0)) - baseline.endpoints
            delta_scopes = int(counts.get("scopes", 0)) - baseline.scopes
            trends.append(
                {
                    "key": key,
                    "window": {
                        "start": baseline.generated_at.isoformat() if baseline.generated_at else window_start_iso,
                        "end": window_end_iso,
                    },
                    "delta_users": delta_users,
                    "delta_endpoints": delta_endpoints,
                    "delta_scopes": delta_scopes,
                }
            )
        return trends

    async def purge_older_than(self, *, cutoff: datetime) -> int:
        """Remove history entries older than the supplied cutoff."""
        pool = await self._get_pool()
        await self._ensure_schema(pool)
        cutoff_iso = self._to_iso(cutoff)
        async with pool.transaction() as conn:
            result = await execute_transaction_sql(
                pool,
                conn,
                "DELETE FROM privilege_trend_history WHERE generated_at < ?",
                (cutoff_iso,),
            )
            try:
                # sqlite3 cursor returns rowcount; asyncpg returns str
                return int(getattr(result, "rowcount", int(str(result).split()[-1])))
            except Exception:
                return 0

    async def _get_pool(self) -> DatabasePool:
        if self._pool is None:
            self._pool = await get_db_pool()
        return self._pool

    async def _ensure_schema(self, pool: DatabasePool) -> None:
        if self._initialized:
            return
        async with pool.transaction() as conn:
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS privilege_trend_history (
                    scope TEXT NOT NULL,
                    group_by TEXT NOT NULL,
                    bucket_key TEXT NOT NULL,
                    team_bucket TEXT NOT NULL,
                    org_bucket TEXT NOT NULL,
                    generated_at TEXT NOT NULL,
                    users INTEGER NOT NULL,
                    endpoints INTEGER NOT NULL,
                    scopes INTEGER NOT NULL,
                    catalog_version TEXT NOT NULL,
                    metadata_json TEXT,
                    PRIMARY KEY (scope, group_by, bucket_key, team_bucket, org_bucket, generated_at)
                )
                """
            )
        try:
            async with pool.transaction() as conn:
                await conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_priv_trend_lookup
                    ON privilege_trend_history(scope, group_by, team_bucket, org_bucket, generated_at)
                    """
                )
        except Exception as exc:
            logger.debug("Privilege trend index creation skipped: {}", exc)
        self._initialized = True

    @staticmethod
    def _org_bucket(scope: str, org_id: str | None) -> str:
        """Keep ambiguous legacy org/global history out of new baselines."""
        raw = str(org_id).strip() if org_id is not None else ""
        if not raw:
            return "__global_v2__" if scope == "org" else "__global__"
        # Preserve existing numeric/ordinary IDs, escaping reserved namespaces.
        return "__org__" + raw if raw.startswith("__") else raw

    @staticmethod
    def _normalize_bucket(value: str | None, *, default: str) -> str:
        raw = str(value).strip() if value else ""
        return raw or default

    @staticmethod
    def _row_to_dict(row: Any) -> dict[str, Any]:
        if row is None:
            return {}
        if isinstance(row, dict):
            return row
        if hasattr(row, "keys"):
            return dict(row)
        if hasattr(row, "_mapping"):
            return dict(row._mapping)
        return {}

    @staticmethod
    def _parse_datetime(value: Any) -> datetime | None:
        if value is None:
            return None
        if isinstance(value, datetime):
            return value
        try:
            return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except Exception:
            return None

    @staticmethod
    def _to_iso(value: datetime) -> str:
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).isoformat()


@lru_cache
def get_privilege_trend_store() -> PrivilegeTrendStore:
    return PrivilegeTrendStore()
