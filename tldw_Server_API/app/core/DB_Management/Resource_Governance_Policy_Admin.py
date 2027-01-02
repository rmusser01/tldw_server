"""AuthNZ-backed storage for Resource Governor policies."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool

__all__ = ["AuthNZPolicyAdmin", "PolicyVersionConflictError", "read_policy_revision"]


async def read_policy_revision(pool: DatabasePool) -> bytes:
    """Return one digest of ordered row identities and revisions, excluding policy bodies.

    A per-row version can change without changing either table maximum. Including
    the IDs and update times also detects deletions and replacement rows.
    """
    async with pool.acquire() as conn:
        if pool.pool is not None:
            digest = await conn.fetchval(
                """
                SELECT sha256(convert_to(COALESCE(
                    json_agg(json_build_array(id, version, updated_at) ORDER BY id)::text, '[]'
                ), 'UTF8')) FROM rg_policies
                """
            )
            return bytes(digest)
        await conn.enable_sha256()
        async with await conn.execute(
            """
            SELECT tldw_sha256(CAST(json_group_array(json_array(id, version, updated_at)) AS BLOB))
            FROM (SELECT id, version, updated_at FROM rg_policies ORDER BY id)
            """
        ) as cursor:
            row = await cursor.fetchone()
            return bytes(row[0])


class PolicyVersionConflictError(Exception):
    """
    Raised when an optimistic-concurrency check for an rg_policies row fails.

    Used by the Resource-Governor admin API to return HTTP 409 when a client
    supplies an expected version that does not match the stored version.
    """

    def __init__(self, policy_id: str, expected: int, actual: int | None):
        self.policy_id = policy_id
        self.expected = expected
        self.actual = actual
        msg = f"rg_policies version conflict for '{policy_id}' (expected={expected}, actual={actual})"
        super().__init__(msg)


class AuthNZPolicyAdmin:
    """
    Admin DAL for Resource Governor policies in the AuthNZ DB (SoT).

    Provides upsert/list/get/delete and tenant config helpers.
    """

    def __init__(self, db_pool: DatabasePool | None = None) -> None:
        self.db_pool = db_pool
        self._initialized = False

    def _is_postgres_backend(self) -> bool:
        """Resolve backend mode from pool/adapter shape without global probes."""
        db_pool = self.db_pool
        if db_pool is None:
            return False

        if isinstance(db_pool, DatabasePool):
            return getattr(db_pool, "pool", None) is not None

        sqlite_hint = getattr(db_pool, "_is_sqlite", None)
        if isinstance(sqlite_hint, bool):
            return not sqlite_hint

        return getattr(db_pool, "pool", None) is not None

    async def initialize(self) -> None:
        if self._initialized:
            return
        if not self.db_pool:
            self.db_pool = await get_db_pool()
        is_pg = self._is_postgres_backend()
        try:
            async with self.db_pool.transaction() as conn:
                if is_pg:
                    await conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS rg_policies (
                          id TEXT PRIMARY KEY,
                          payload JSONB NOT NULL,
                          version INTEGER NOT NULL DEFAULT 1,
                          updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                        )
                        """
                    )
                else:
                    await conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS rg_policies (
                          id TEXT PRIMARY KEY,
                          payload TEXT NOT NULL,
                          version INTEGER NOT NULL DEFAULT 1,
                          updated_at TEXT NOT NULL
                        )
                        """
                    )
            self._initialized = True
        except Exception as e:
            logger.error(f"AuthNZPolicyAdmin.initialize failed: {e}")
            raise

    async def upsert_policy(self, policy_id: str, payload: dict[str, Any], version: int | None = None) -> None:
        """Create a policy or advance the stored version in a single write."""
        if not self._initialized:
            await self.initialize()
        expected = int(version) if version is not None else None
        now = datetime.now(timezone.utc)
        timestamp = now if self._is_postgres_backend() else now.isoformat()
        query = (
            "INSERT INTO rg_policies (id, payload, version, updated_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT (id) DO UPDATE SET payload = excluded.payload, updated_at = excluded.updated_at, "
        )
        if expected is None:
            # Preserve the first automatic version for rows with legacy versions below one.
            query += "version = CASE WHEN rg_policies.version < 1 THEN 1 ELSE rg_policies.version + 1 END"
        else:
            query += "version = rg_policies.version + 1 WHERE rg_policies.version = excluded.version"

        try:
            result = await self.db_pool.execute(
                query, policy_id, json.dumps(payload), expected if expected is not None else 1, timestamp
            )
            if expected is not None and self._affected_rows(result) == 0:
                row = await self.db_pool.fetchone("SELECT version FROM rg_policies WHERE id = ?", policy_id)
                actual = None
                if row is not None:
                    actual = int(row["version"] if isinstance(row, dict) else row[0])
                raise PolicyVersionConflictError(policy_id, expected=expected, actual=actual)
        except Exception as e:
            logger.error(f"AuthNZPolicyAdmin.upsert_policy failed: {e}")
            raise

    async def write_policy_if_current(self, policy_id: str, payload: dict[str, Any], expected: int) -> None:
        """Create when absent (expected zero) or replace the exact existing revision."""
        if not self._initialized:
            await self.initialize()
        updated_at = datetime.now(timezone.utc)
        timestamp = updated_at if self._is_postgres_backend() else updated_at.isoformat()
        if expected == 0:
            result = await self.db_pool.execute(
                "INSERT INTO rg_policies (id, payload, version, updated_at) VALUES (?, ?, 1, ?) "
                "ON CONFLICT(id) DO NOTHING",
                policy_id, json.dumps(payload), timestamp,
            )
        else:
            result = await self.db_pool.execute(
                "UPDATE rg_policies SET payload = ?, version = version + 1, updated_at = ? "
                "WHERE id = ? AND version = ?",
                json.dumps(payload), timestamp, policy_id, expected,
            )
        if self._affected_rows(result) != 1:
            raise PolicyVersionConflictError(policy_id, expected=expected, actual=None)

    @staticmethod
    def _affected_rows(result: Any) -> int | None:
        rowcount = getattr(result, "rowcount", None)
        if isinstance(rowcount, int):
            return rowcount
        text = str(result or "")
        try:
            tail = text.rsplit(" ", 1)[-1]
            if tail.isdigit():
                return int(tail)
        except (IndexError, TypeError, ValueError):
            return None
        return None

    async def get_policy(self, policy_id: str) -> dict[str, Any] | None:
        if not self._initialized:
            await self.initialize()
        try:
            row = await self.db_pool.fetchone("SELECT payload FROM rg_policies WHERE id = ?", policy_id)
            if not row:
                return None
            payload = row["payload"] if isinstance(row, dict) else row[0]
            if isinstance(payload, (bytes, bytearray)):
                payload = payload.decode("utf-8", errors="ignore")
            if isinstance(payload, str):
                try:
                    return json.loads(payload)
                except (TypeError, ValueError, json.JSONDecodeError):
                    return {}
            if isinstance(payload, dict):
                return payload
            return {}
        except Exception as e:
            logger.error(f"AuthNZPolicyAdmin.get_policy failed: {e}")
            raise

    async def get_policy_record(self, policy_id: str) -> dict[str, Any] | None:
        """
        Return full record including id, version, updated_at, and payload.
        """
        if not self._initialized:
            await self.initialize()
        try:
            row = await self.db_pool.fetchone("SELECT id, version, updated_at, payload FROM rg_policies WHERE id = ?", policy_id)
            if not row:
                return None
            if isinstance(row, dict):
                payload = row.get("payload")
                if isinstance(payload, (bytes, bytearray)):
                    payload = payload.decode("utf-8", errors="ignore")
                if isinstance(payload, str):
                    try:
                        payload = json.loads(payload)
                    except (TypeError, ValueError, json.JSONDecodeError):
                        payload = {}
                upd = row.get("updated_at")
                try:
                    # Normalize datetimes to ISO strings for JSON friendliness
                    if hasattr(upd, "isoformat"):
                        upd = upd.isoformat()
                except (AttributeError, TypeError, ValueError):
                    pass
                return {
                    "id": row.get("id"),
                    "version": int(row.get("version") or 1),
                    "updated_at": upd,
                    "payload": payload if isinstance(payload, dict) else {},
                }
            # Row-like (SQLite)
            rid = row[0]
            ver = int(row[1] or 1)
            upd = row[2]
            try:
                if hasattr(upd, "isoformat"):
                    upd = upd.isoformat()
            except (AttributeError, TypeError, ValueError):
                pass
            payload = row[3]
            if isinstance(payload, (bytes, bytearray)):
                payload = payload.decode("utf-8", errors="ignore")
            if isinstance(payload, str):
                try:
                    payload = json.loads(payload)
                except (TypeError, ValueError, json.JSONDecodeError):
                    payload = {}
            return {"id": rid, "version": ver, "updated_at": upd, "payload": payload if isinstance(payload, dict) else {}}
        except Exception as e:
            logger.error(f"AuthNZPolicyAdmin.get_policy_record failed: {e}")
            raise

    async def list_policies(self, *, include_payload: bool = False) -> list[dict[str, Any]]:
        if not self._initialized:
            await self.initialize()
        try:
            query = ("SELECT id, version, updated_at, payload FROM rg_policies ORDER BY id" if include_payload
                     else "SELECT id, version, updated_at FROM rg_policies ORDER BY id")
            rows = await self.db_pool.fetchall(query)
            out: list[dict[str, Any]] = []
            for r in rows:
                rid = r["id"] if isinstance(r, dict) else r[0]
                ver = int(r["version"] if isinstance(r, dict) else r[1] or 1)
                upd = r["updated_at"] if isinstance(r, dict) else r[2]
                try:
                    if hasattr(upd, "isoformat"):
                        upd = upd.isoformat()
                except (AttributeError, TypeError, ValueError):
                    pass
                record = {"id": rid, "version": ver, "updated_at": upd}
                if include_payload:
                    payload = r["payload"] if isinstance(r, dict) else r[3]
                    record["payload"] = json.loads(payload) if isinstance(payload, (str, bytes, bytearray)) else payload
                out.append(record)
            return out
        except Exception as e:
            logger.error(f"AuthNZPolicyAdmin.list_policies failed: {e}")
            raise

    async def delete_policy(self, policy_id: str, version: int | None = None) -> int:
        if not self._initialized:
            await self.initialize()
        try:
            if version is not None:
                expected = int(version)
                res = await self.db_pool.execute(
                    "DELETE FROM rg_policies WHERE id = ? AND version = ?",
                    policy_id,
                    expected,
                )
                # asyncpg returns 'DELETE <n>' string; SQLite returns cursor
                if isinstance(res, str) and res.startswith("DELETE"):
                    deleted = int((res.split(" ")[1] if len(res.split(" ")) > 1 else 0) or 0)
                else:
                    deleted = int(getattr(res, "rowcount", 0) or 0)
                    if deleted < 0:
                        deleted = 0
                if deleted:
                    return deleted

                # Not deleted — distinguish not-found from version conflict.
                row = await self.db_pool.fetchone("SELECT version FROM rg_policies WHERE id = ?", policy_id)
                if row is None:
                    return 0
                current = int(row.get("version") if isinstance(row, dict) else row[0] or 0)
                raise PolicyVersionConflictError(policy_id, expected=expected, actual=current)

            res = await self.db_pool.execute("DELETE FROM rg_policies WHERE id = ?", policy_id)
            if isinstance(res, str) and res.startswith("DELETE"):
                try:
                    return int(res.split(" ")[1])
                except (IndexError, TypeError, ValueError):
                    return 0
            deleted = int(getattr(res, "rowcount", 0) or 0)
            return max(0, deleted)
        except Exception as e:
            logger.error(f"AuthNZPolicyAdmin.delete_policy failed: {e}")
            raise

    async def set_tenant_config(self, tenant_payload: dict[str, Any], version: int | None = None) -> None:
        await self.upsert_policy("tenant", tenant_payload, version)

    async def get_tenant_config(self) -> dict[str, Any] | None:
        return await self.get_policy("tenant")
