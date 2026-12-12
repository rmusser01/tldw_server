"""AuthNZ-owned retained-byte reservations; legacy counters never include these bytes."""

from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject
from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError, StorageError
from tldw_Server_API.app.core.AuthNZ.native_quota_erasure_schema import require_native_quota_erasure_catalog
from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import (
    NativeReservationErased,
    NativeStorageUnavailable,
    original_quota_json,
)
from tldw_Server_API.app.core.AuthNZ.transaction_bound_pool import TransactionBoundPool
from tldw_Server_API.app.core.DB_Management.chacha.native_erasure_types import ErasedAssetIdentity
from tldw_Server_API.app.core.DB_Management.vn_generated_files_queries import VNGeneratedFilesQueries
from tldw_Server_API.app.core.exceptions import SchemaReadinessError

if TYPE_CHECKING:
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool


def native_quota_schema_statements(*, postgres: bool) -> tuple[str, ...]:
    """Return additive schema shared by packaged and runtime AuthNZ bootstrap."""
    integer = "BIGINT" if postgres else "INTEGER"
    return (
        f"""CREATE TABLE IF NOT EXISTS native_chat_quota_reservations (
            user_id {integer} NOT NULL,
            user_uuid TEXT NOT NULL,
            owner_key TEXT NOT NULL,
            candidate_key TEXT NOT NULL,
            scope_type TEXT NOT NULL CHECK (scope_type IN ('global', 'workspace')),
            workspace_id TEXT,
            org_id {integer},
            team_id {integer},
            size_bytes {integer} NOT NULL CHECK (size_bytes >= 0),
            state TEXT NOT NULL CHECK (state IN ('active', 'released')),
            PRIMARY KEY (user_id, candidate_key),
            CHECK (team_id IS NULL OR org_id IS NOT NULL),
            CHECK ((scope_type = 'global' AND workspace_id IS NULL) OR (scope_type = 'workspace' AND workspace_id IS NOT NULL))
        )""",
        "CREATE INDEX IF NOT EXISTS native_chat_quota_user ON native_chat_quota_reservations(user_id, user_uuid, state)",
        "CREATE INDEX IF NOT EXISTS native_chat_quota_org ON native_chat_quota_reservations(org_id, state)",
        "CREATE INDEX IF NOT EXISTS native_chat_quota_team ON native_chat_quota_reservations(team_id, state)",
    )


class NativeQuotaConflictError(StorageError):
    """Original owner/scope/size identity conflicts with the retained allocation."""


class NativeQuotaUnavailableError(StorageError):
    """Unavailable retained usage cannot be reported as an empty native ledger."""


@dataclass(frozen=True)
class NativeQuotaOwner:
    """Authenticated destination identity, never request-supplied quota selectors."""

    user_id: int
    owner_key: str
    user_uuid: str
    scope_type: str = "global"
    workspace_id: str | None = None
    org_id: int | None = None
    team_id: int | None = None

    def __post_init__(self) -> None:
        """Reject ambiguous IDs before any quota query."""
        from tldw_Server_API.app.core.Chat.native_fork_schemas import NativeScopeV1

        scope = {"kind": self.scope_type}
        if self.workspace_id is not None:
            scope["workspace_id"] = self.workspace_id
        NativeScopeV1.model_validate(scope)
        if (
            type(self.user_id) is not int
            or self.user_id < 1
            or not isinstance(self.owner_key, str)
            or not 1 <= len(self.owner_key) <= 256
            or not isinstance(self.user_uuid, str)
            or not 1 <= len(self.user_uuid) <= 64
            or any(value is not None and (type(value) is not int or value < 1) for value in (self.org_id, self.team_id))
            or self.team_id is not None
            and self.org_id is None
        ):
            raise ValueError("native_quota_owner_required")


@dataclass(frozen=True)
class NativeQuotaReservation:
    """Immutable original allocation; released keys remain terminal."""

    owner: NativeQuotaOwner
    candidate_key: str
    size_bytes: int
    state: str


class NativeQuotaReservationStore:
    """Queries run on the existing AuthNZ pool or its owning transaction connection."""

    def __init__(self, db_pool: DatabasePool) -> None:
        self.db_pool = db_pool

    @staticmethod
    def require_key(candidate_key: str) -> None:
        """Keep original candidate identity bounded and exact."""
        if not isinstance(candidate_key, str) or not 1 <= len(candidate_key) <= 256:
            raise ValueError("native_quota_candidate_required")

    @asynccontextmanager
    async def transaction(
        self, owner: NativeQuotaOwner, *, candidate_key: str | None = None,
    ) -> AsyncIterator[NativeQuotaReservationStore]:
        """Take the original key lock before the shared quota counter locks."""
        from tldw_Server_API.app.core.AuthNZ.repos.generated_files_repo import _TransactionBoundPool

        async with self.db_pool.transaction() as conn:
            postgres = getattr(self.db_pool, "pool", None) is not None
            if postgres and candidate_key is not None:
                lock_key = int.from_bytes(
                    hashlib.sha256(f"native_quota_reservation:{owner.user_id}:{candidate_key}".encode()).digest()[:8],
                    "big",
                    signed=True,
                )
                await conn.fetchval("SELECT pg_advisory_xact_lock($1)", lock_key)
            await VNGeneratedFilesQueries(conn, postgres=postgres).lock_quota_scopes(
                user_id=owner.user_id,
                org_id=owner.org_id,
                team_id=owner.team_id,
            )
            yield NativeQuotaReservationStore(_TransactionBoundPool(conn, postgres=postgres))

    async def user(self, owner: NativeQuotaOwner) -> dict[str, Any]:
        """Bind an allocation to the current account incarnation without cascade release."""
        row = await self.db_pool.fetchone(
            "SELECT uuid, is_active, storage_used_mb FROM users WHERE id = ?", owner.user_id
        )
        if row is None or str(row.get("uuid") or "") != owner.user_uuid:
            raise NativeQuotaConflictError("native_quota_user_unavailable")
        return row

    async def validate_scope(self, owner: NativeQuotaOwner) -> None:
        """Require active authenticated membership in every applicable destination pool."""
        if owner.org_id is not None:
            row = await self.db_pool.fetchone(
                "SELECT o.id FROM organizations o JOIN org_members m ON m.org_id = o.id "
                "WHERE o.id = ? AND m.user_id = ? AND o.is_active = ? AND COALESCE(m.status, 'active') = 'active'",
                owner.org_id,
                owner.user_id,
                True,
            )
            if row is None:
                raise NativeQuotaConflictError("native_quota_scope_unavailable")
        if owner.team_id is not None:
            row = await self.db_pool.fetchone(
                "SELECT t.id FROM teams t JOIN team_members m ON m.team_id = t.id "
                "WHERE t.id = ? AND t.org_id = ? AND m.user_id = ? AND t.is_active = ? "
                "AND COALESCE(m.status, 'active') = 'active'",
                owner.team_id,
                owner.org_id,
                owner.user_id,
                True,
            )
            if row is None:
                raise NativeQuotaConflictError("native_quota_scope_unavailable")

    async def resolve(self, owner: NativeQuotaOwner, candidate_key: str) -> NativeQuotaReservation | None:
        """Resolve only the exact key; differing frozen scope is a conflict."""
        row = await self._reservation_row(owner, candidate_key)
        if row is None:
            return None
        return NativeQuotaReservation(owner, candidate_key, int(row["size_bytes"]), row["state"])

    async def _reservation_row(self, owner: NativeQuotaOwner, candidate_key: str) -> dict[str, Any] | None:
        self.require_key(candidate_key)
        row = await self.db_pool.fetchone(
            "SELECT r.*,e.user_id IS NOT NULL AS erased FROM (SELECT 1) AS singleton "
            "LEFT JOIN native_chat_quota_erased_reservations e ON e.user_id=? AND e.candidate_key=? "
            "LEFT JOIN native_chat_quota_reservations r ON r.user_id=? AND r.candidate_key=?",
            owner.user_id,
            candidate_key,
            owner.user_id,
            candidate_key,
        )
        if row is not None and row["erased"]:
            raise NativeReservationErased("native_reservation_erased")
        if row is None or row["user_id"] is None:
            return None
        if (
            row["owner_key"] != owner.owner_key
            or row["user_uuid"] != owner.user_uuid
            or row["org_id"] != owner.org_id
            or row["team_id"] != owner.team_id
            or row["scope_type"] != owner.scope_type
            or row["workspace_id"] != owner.workspace_id
        ):
            raise NativeQuotaConflictError("native_quota_identity_conflict")
        return row

    @staticmethod
    def require_registration_stamp(owner: NativeQuotaOwner, subject: FrozenChatSubject, stamp: str) -> None:
        """Verify the canonical original pool list retained for a registered transfer."""
        try:
            if not isinstance(stamp, str) or len(stamp) > 1024 or owner.user_id != subject.user_id:
                raise ValueError
            pools = json.loads(stamp)["pool_ids"]
            if (
                not isinstance(pools, list) or len(pools) != 1 + (owner.org_id is not None) + (owner.team_id is not None)
                or any(not isinstance(pool, str) or not 1 <= len(pool) <= 128 for pool in pools)
                or len(set(pools)) != len(pools) or pools[0] != subject.user_pool_id
                or stamp != original_quota_json(subject.owner_namespace_id, subject.user_pool_id, tuple(pools))
            ):
                raise ValueError
        except (ValueError, TypeError, KeyError):
            raise NativeQuotaConflictError("native_quota_original_identity_mismatch") from None

    async def resolve_registered(
        self, owner: NativeQuotaOwner, candidate_key: str, subject: FrozenChatSubject,
    ) -> tuple[NativeQuotaReservation, str] | None:
        """Verify the quota catalog and read the original allocation on the same snapshot."""
        self.require_key(candidate_key)
        if isinstance(self.db_pool, TransactionBoundPool):
            raise NativeQuotaConflictError("native_quota_requires_committed_authority")
        try:
            async with self.db_pool.transaction(read_only=True) as conn:
                postgres = self.db_pool.pool is not None
                await require_native_quota_erasure_catalog(conn, postgres=postgres)
                bound = NativeQuotaReservationStore(TransactionBoundPool(conn, postgres=postgres))
                row = await bound._reservation_row(owner, candidate_key)
        except (DatabaseError, SchemaReadinessError):
            raise NativeStorageUnavailable("native_quota_erasure_catalog_unqualified") from None
        if row is None:
            return None
        stamp = row["original_quota_json"]
        self.require_registration_stamp(owner, subject, stamp)
        return NativeQuotaReservation(owner, candidate_key, int(row["size_bytes"]), row["state"]), stamp

    async def require_not_erased(self, user_id: int, candidate_key: str) -> None:
        """Reject burned original keys even before current account locks or checks."""
        self.require_key(candidate_key)
        if await self.db_pool.fetchone(
            "SELECT 1 FROM native_chat_quota_erased_reservations WHERE user_id=? AND candidate_key=?",
            user_id, candidate_key,
        ) is not None:
            raise NativeReservationErased("native_reservation_erased")

    async def require_original_subject(
        self, owner: NativeQuotaOwner, candidate_key: str, subject: FrozenChatSubject,
    ) -> None:
        row = await self.db_pool.fetchone(
            "SELECT original_quota_json FROM native_chat_quota_reservations WHERE user_id=? AND candidate_key=?",
            owner.user_id, candidate_key,
        )
        if row is None or row["original_quota_json"] is None or not isinstance(subject, FrozenChatSubject):
            raise NativeQuotaConflictError("native_quota_original_identity_mismatch")
        original = json.loads(row["original_quota_json"])
        if (
            subject.user_id != owner.user_id
            or original.get("user_pool_id") != subject.user_pool_id
            or original.get("owner_namespace_id") != subject.owner_namespace_id
        ):
            raise NativeQuotaConflictError("native_quota_original_identity_mismatch")

    async def freeze_original(self, owner: NativeQuotaOwner, subject: FrozenChatSubject) -> str:
        """Freeze the current owning pool rows within the existing quota scope locks."""
        if not isinstance(subject, FrozenChatSubject) or subject.user_id != owner.user_id:
            raise NativeQuotaConflictError("native_quota_original_identity_mismatch")
        from tldw_Server_API.app.core.AuthNZ.dsr_execution_schema import require_chat_pool_catalog
        from tldw_Server_API.app.core.AuthNZ.repos.generated_files_repo import _TransactionBoundPool

        if not isinstance(self.db_pool, _TransactionBoundPool):
            raise NativeQuotaConflictError("native_quota_requires_committed_authority")
        postgres = self.db_pool.pool is not None
        async with self.db_pool.acquire() as conn:
            await require_chat_pool_catalog(conn, postgres=postgres)
            await require_native_quota_erasure_catalog(conn, postgres=postgres)
        row = await self.db_pool.fetchone(
            "SELECT pool_id FROM native_storage_pools WHERE kind='user' AND user_id=? AND original_entity_id=? "
            "AND retired_at IS NULL AND chat_owner_namespace_id=?",
            owner.user_id, owner.user_id, subject.owner_namespace_id,
        )
        if row is None or row["pool_id"] != subject.user_pool_id:
            raise NativeQuotaConflictError("native_quota_original_identity_mismatch")
        pool_ids = [subject.user_pool_id]
        for kind, entity_id, column in (("org", owner.org_id, "org_id"), ("team", owner.team_id, "team_id")):
            if entity_id is None:
                continue
            shared = await self.db_pool.fetchone(
                f"SELECT pool_id FROM native_storage_pools WHERE kind=? AND {column}=? AND retired_at IS NULL",  # nosec B608 # fixed column
                kind, entity_id,
            )
            if shared is None:
                pool_id = uuid4().hex
                await self.db_pool.execute(
                    f"INSERT INTO native_storage_pools(pool_id,kind,original_entity_id,{column}) VALUES (?, ?, ?, ?)",  # nosec B608 # fixed column
                    pool_id, kind, entity_id, entity_id,
                )
            else:
                pool_id = shared["pool_id"]
            pool_ids.append(pool_id)
        return original_quota_json(subject.owner_namespace_id, subject.user_pool_id, tuple(pool_ids))

    async def insert(
        self, owner: NativeQuotaOwner, candidate_key: str, size_bytes: int, *, original_json: str | None = None,
    ) -> NativeQuotaReservation:
        """Allocate once after the caller has checked its serialized current budget."""
        return await self._insert(owner, candidate_key, size_bytes, original_json=original_json, state="active")

    async def _insert(
        self, owner: NativeQuotaOwner, candidate_key: str, size_bytes: int, *,
        original_json: str | None, state: Literal["active", "released"],
    ) -> NativeQuotaReservation:
        await self.db_pool.execute(
            "INSERT INTO native_chat_quota_reservations "
            "(user_id,user_uuid,owner_key,candidate_key,scope_type,workspace_id,org_id,team_id,size_bytes,state,original_quota_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            owner.user_id,
            owner.user_uuid,
            owner.owner_key,
            candidate_key,
            owner.scope_type,
            owner.workspace_id,
            owner.org_id,
            owner.team_id,
            size_bytes,
            state,
            original_json,
        )
        return NativeQuotaReservation(owner, candidate_key, size_bytes, state)

    async def release_verified_original(
        self, owner: NativeQuotaOwner, identity: ErasedAssetIdentity, size_bytes: int,
        *, expected_stamp: str | None = None,
    ) -> NativeQuotaReservation:
        """Release or create a released row for a candidate already proved physically removed."""
        from tldw_Server_API.app.core.AuthNZ.dsr_execution_schema import require_chat_pool_catalog
        from tldw_Server_API.app.core.AuthNZ.repos.generated_files_repo import _TransactionBoundPool

        if not isinstance(self.db_pool, _TransactionBoundPool):
            raise NativeQuotaConflictError("native_quota_requires_committed_authority")
        async with self.db_pool.acquire() as conn:
            postgres = self.db_pool.pool is not None
            await require_chat_pool_catalog(conn, postgres=postgres)
            await require_native_quota_erasure_catalog(conn, postgres=postgres)
        scopes = [("user", owner.user_id)]
        scopes.extend((kind, entity) for kind, entity in (("org", owner.org_id), ("team", owner.team_id)) if entity is not None)
        mismatch = "native_quota_original_identity_mismatch"
        if (
            identity.client_id != str(owner.user_id)
            or identity.candidate_id != identity.quota_reservation_key
            or identity.pool_ids[0] != identity.user_pool_id
            or len(identity.pool_ids) != len(scopes)
        ):
            raise NativeQuotaConflictError(mismatch)
        for pool_id, (kind, entity) in zip(identity.pool_ids, scopes, strict=True):
            row = await self.db_pool.fetchone(
                "SELECT user_id,chat_owner_namespace_id FROM native_storage_pools "
                "WHERE pool_id=? AND kind=? AND original_entity_id=?",
                pool_id, kind, entity,
            )
            if row is None:
                raise NativeQuotaConflictError(mismatch)
            if kind == "user":
                if row["chat_owner_namespace_id"] != identity.owner_namespace_id:
                    raise NativeQuotaConflictError(mismatch)
                if row["user_id"] is not None:
                    await self.user(owner)

        key = identity.quota_reservation_key
        original = original_quota_json(identity.owner_namespace_id, identity.user_pool_id, identity.pool_ids)
        if expected_stamp is not None and expected_stamp != original:
            raise NativeQuotaConflictError(mismatch)
        existing = await self.resolve(owner, key)
        if existing is None:
            if expected_stamp is not None:
                raise NativeQuotaConflictError(mismatch)
            return await self._insert(owner, key, size_bytes, original_json=original, state="released")
        stamped = await self.db_pool.fetchone(
            "SELECT original_quota_json FROM native_chat_quota_reservations WHERE user_id=? AND candidate_key=?",
            owner.user_id, key,
        )
        if stamped is None or stamped["original_quota_json"] != original or existing.size_bytes != size_bytes:
            raise NativeQuotaConflictError(mismatch)
        if existing.state == "released":
            return existing
        released = await self.release(owner, key)
        if released is None or released.state != "released":
            raise NativeQuotaConflictError(mismatch)
        return released

    async def release(self, owner: NativeQuotaOwner, candidate_key: str) -> NativeQuotaReservation | None:
        """Keep terminal identity; an absent allocation remains unknown."""
        await self.db_pool.execute(
            "UPDATE native_chat_quota_reservations SET state = 'released' "
            "WHERE user_id = ? AND owner_key = ? AND candidate_key = ? AND state = 'active'",
            owner.user_id,
            owner.owner_key,
            candidate_key,
        )
        return await self.resolve(owner, candidate_key)

    async def org_member_usage(self, org_id: int) -> int:
        """Preserve Billing's active-member user aggregation independently of pool attribution."""
        try:
            row = await self.db_pool.fetchone(
                "SELECT COALESCE(SUM(n.size_bytes),0) AS bytes FROM native_chat_quota_reservations n "
                "JOIN users u ON u.id = n.user_id AND CAST(u.uuid AS TEXT) = n.user_uuid "
                "JOIN org_members m ON m.user_id = u.id "
                "WHERE m.org_id = ? AND m.status = 'active' AND n.state = 'active'",
                org_id,
            )
            if (
                row is None
                or type(row.get("bytes")) not in (int, Decimal)
                or row["bytes"] < 0
                or int(row["bytes"]) != row["bytes"]
            ):
                raise ValueError("invalid_native_quota_usage")
            return int(row["bytes"])
        except Exception as exc:
            raise NativeQuotaUnavailableError("Native retained storage usage is unavailable") from exc

    async def usage(
        self, *, user_id: int | None = None, org_id: int | None = None, team_id: int | None = None
    ) -> dict[str, int]:
        """Read fresh active bytes; SQL/read failure is never treated as zero."""
        if user_id is not None:
            query = (
                "SELECT COALESCE(SUM(n.size_bytes),0) AS bytes, COUNT(*) AS count "
                "FROM native_chat_quota_reservations n JOIN users u ON u.id = n.user_id AND CAST(u.uuid AS TEXT) = n.user_uuid "
                "WHERE u.id = ? AND n.state = 'active'"
            )
            identity = user_id
        elif org_id is not None or team_id is not None:
            column, identity = ("org_id", org_id) if org_id is not None else ("team_id", team_id)
            postgres = getattr(self.db_pool, "pool", None) is not None
            schema = "public" if postgres else "main"
            pool_match = (
                "n.original_quota_json::jsonb->'pool_ids' @> jsonb_build_array(p.pool_id)" if postgres
                else "p.pool_id IN (SELECT value FROM json_each(n.original_quota_json, '$.pool_ids'))"
            )
            query = f"""SELECT COALESCE(SUM(n.size_bytes),0) AS bytes, COUNT(*) AS count
                FROM {schema}.native_chat_quota_reservations n
                WHERE n.{column} = ? AND n.state = 'active'
                  AND (n.original_quota_json IS NULL OR EXISTS (
                      SELECT 1 FROM {schema}.native_storage_pools p WHERE p.{column}=n.{column}
                        AND p.retired_at IS NULL AND {pool_match}
                  ))"""  # nosec B608 - fixed backend-specific identifiers and predicates.
        else:
            raise ValueError("native_quota_owner_required")
        try:
            row = await self.db_pool.fetchone(query, identity)
            if (
                row is None
                or type(row.get("bytes")) not in (int, Decimal)
                or type(row.get("count")) is not int
                or row["bytes"] < 0
                or int(row["bytes"]) != row["bytes"]
            ):
                raise ValueError("invalid_native_quota_usage")
            return {"bytes": int(row["bytes"]), "count": row["count"]}
        except Exception as exc:
            raise NativeQuotaUnavailableError("Native retained storage usage is unavailable") from exc


async def native_storage_system_stats(conn: Any, *, postgres: bool) -> dict[str, Any]:
    """Read user aggregate storage on the current admin connection without raw-L totals."""
    from tldw_Server_API.app.core.AuthNZ.repos.generated_files_repo import _TransactionBoundPool

    try:
        row = await _TransactionBoundPool(conn, postgres=postgres).fetchone(
            """SELECT SUM(u.storage_used_mb + COALESCE(n.bytes, 0) / 1048576.0) AS total_used_mb,
                       AVG(u.storage_used_mb + COALESCE(n.bytes, 0) / 1048576.0) AS avg_used_mb,
                       MAX(u.storage_used_mb + COALESCE(n.bytes, 0) / 1048576.0) AS max_used_mb
                FROM users u LEFT JOIN (
                    SELECT user_id, user_uuid, SUM(size_bytes) AS bytes
                    FROM native_chat_quota_reservations WHERE state = 'active'
                    GROUP BY user_id, user_uuid
                ) n ON n.user_id = u.id AND n.user_uuid = CAST(u.uuid AS TEXT)
                WHERE u.is_active = ?""",
            True,
        )
    except Exception as exc:
        raise NativeQuotaUnavailableError("Native retained storage usage is unavailable") from exc
    if row is None or not {"total_used_mb", "avg_used_mb", "max_used_mb"}.issubset(row):
        raise NativeQuotaUnavailableError("Native retained storage usage is unavailable")
    return row
