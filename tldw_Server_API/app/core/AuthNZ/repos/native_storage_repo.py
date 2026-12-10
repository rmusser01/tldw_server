"""Permanent original AuthNZ identities for configured chat stores."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.dsr_execution_schema import require_chat_pool_catalog
from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject, execution_json
from tldw_Server_API.app.core.AuthNZ.native_quota_erasure_schema import require_native_quota_erasure_catalog
from tldw_Server_API.app.core.DB_Management.chacha.native_erasure_types import ErasedAssetIdentity, ErasedAssetReceipt
from tldw_Server_API.app.core.exceptions import TransactionPassthroughError

from ._dual_backend import execute, fetch_all


class NativeStorageUnavailable(RuntimeError):
    """An original pool cannot be verified in the current AuthNZ store."""


class NativeReservationErased(NativeStorageUnavailable, TransactionPassthroughError):
    """A retained terminal key refuses all attempts to recreate its allocation."""


def original_quota_json(owner_namespace_id: str, user_pool_id: str, pool_ids: tuple[str, ...]) -> str:
    """Canonical original quota binding, shared by reserve and terminal replay."""
    return execution_json({
        "owner_namespace_id": owner_namespace_id,
        "user_pool_id": user_pool_id,
        "pool_ids": list(pool_ids),
    })


class _NativeConflict(ValueError, TransactionPassthroughError):
    """Preserve fixed identity conflict codes across rollback."""


@dataclass
class AuthnzNativeStorageRepo:
    """Resolve, bind and enumerate permanent erasure subjects."""

    db_pool: DatabasePool

    @property
    def _postgres(self) -> bool:
        return self.db_pool.pool is not None

    async def _rows(self, conn: Any, query: str, *args: Any) -> list[dict[str, Any]]:
        return await fetch_all(conn, self._postgres, query, args, ())

    async def _row(self, conn: Any, query: str, *args: Any, lock: bool = False) -> dict[str, Any] | None:
        if lock and self._postgres:
            query += " FOR NO KEY UPDATE"
        rows = await self._rows(conn, query, *args)
        return rows[0] if rows else None

    async def _execute(self, conn: Any, query: str, *args: Any) -> None:
        await execute(conn, self._postgres, query, args)

    @asynccontextmanager
    async def _transaction(self) -> AsyncIterator[Any]:
        try:
            async with self.db_pool.transaction() as conn:
                yield conn
        except _NativeConflict:
            raise
        except Exception as exc:
            raise NativeStorageUnavailable("native_storage_transaction_unavailable") from exc

    async def subject_pool_identity(self, user_id: int) -> str:
        """Resolve only the current attached incarnation; inactive users remain eligible."""
        if type(user_id) is not int or not 1 <= user_id <= 2**63 - 1:
            raise _NativeConflict("native_subject_pool_missing")
        async with self._transaction() as conn:
            await require_chat_pool_catalog(conn, postgres=self._postgres)
            rows = await self._rows(
                conn,
                """SELECT p.pool_id,p.original_entity_id,p.retired_at
                FROM native_storage_pools p JOIN users u ON u.id=p.user_id
                WHERE p.kind='user' AND p.user_id=?""",
                user_id,
            )
            if len(rows) != 1 or rows[0]["original_entity_id"] != user_id or rows[0]["retired_at"] is not None:
                raise _NativeConflict("native_subject_pool_missing")
            pool_id: str = rows[0]["pool_id"]
            return pool_id

    async def resolve_original_chat_subject(self, *, client_id: str, owner_namespace_id: str) -> FrozenChatSubject:
        """Resolve only an immutable retained binding, including retired original owners."""
        if (
            type(client_id) is not str
            or re.fullmatch(r"[1-9][0-9]*", client_id) is None
            or len(client_id) > 19
            or int(client_id) > 2**63 - 1
            or type(owner_namespace_id) is not str
            or re.fullmatch(r"[0-9a-f]{32}", owner_namespace_id) is None
        ):
            raise _NativeConflict("native_chat_original_subject_unavailable")
        async with self._transaction() as conn:
            await require_chat_pool_catalog(conn, postgres=self._postgres)
            rows = await self._rows(
                conn,
                "SELECT original_entity_id,pool_id,chat_owner_namespace_id FROM native_storage_pools "
                "WHERE kind='user' AND chat_owner_namespace_id=? LIMIT 2",
                owner_namespace_id,
            )
            if len(rows) != 1 or rows[0]["original_entity_id"] != int(client_id):
                raise _NativeConflict("native_chat_original_subject_unavailable")
            return FrozenChatSubject(int(client_id), rows[0]["pool_id"], client_id, owner_namespace_id)

    async def bind_chat_store_namespace(
        self, *, user_pool_id: str, owner_namespace_id: str, expected_user_uuid: str | None = None,
    ) -> None:
        """Bind once, with optional validation of the current account before writer admission."""
        # Validate namespace shape before entering the authority transaction.
        FrozenChatSubject(1, user_pool_id, "1", owner_namespace_id)
        async with self._transaction() as conn:
            await require_chat_pool_catalog(conn, postgres=self._postgres)
            row = await self._row(conn, "SELECT * FROM native_storage_pools WHERE pool_id=?", user_pool_id, lock=True)
            if row is None or row["kind"] != "user":
                raise _NativeConflict("native_subject_pool_missing")
            namespace = row["chat_owner_namespace_id"]
            if namespace == owner_namespace_id and expected_user_uuid is None:
                return
            if namespace is not None and namespace != owner_namespace_id:
                raise _NativeConflict("native_chat_namespace_conflict")
            if row["retired_at"] is not None or row["user_id"] != row["original_entity_id"]:
                raise _NativeConflict("native_subject_pool_retired")
            account = await self._row(conn, "SELECT uuid FROM users WHERE id=?", row["user_id"])
            if account is None or expected_user_uuid is not None and str(account["uuid"]) != expected_user_uuid:
                raise _NativeConflict("native_subject_pool_missing")
            if namespace == owner_namespace_id:
                return
            if await self._row(
                conn, "SELECT pool_id FROM native_storage_pools WHERE chat_owner_namespace_id=?", owner_namespace_id
            ):
                raise _NativeConflict("native_chat_namespace_conflict")
            await self._execute(
                conn,
                "UPDATE native_storage_pools SET chat_owner_namespace_id=? WHERE pool_id=?",
                owner_namespace_id,
                user_pool_id,
            )

    async def list_chat_cleanup_subjects(self, *, after_pool_id: str, limit: int) -> tuple[FrozenChatSubject, ...]:
        """Bounded discovery uses original identities, including inactive and detached pools."""
        if type(after_pool_id) is not str or type(limit) is not int or not 1 <= limit <= 1000:
            raise _NativeConflict("native_invalid_cleanup_page")
        async with self._transaction() as conn:
            await require_chat_pool_catalog(conn, postgres=self._postgres)
            rows = await self._rows(
                conn,
                """SELECT original_entity_id,pool_id,chat_owner_namespace_id
                FROM native_storage_pools WHERE kind='user' AND chat_owner_namespace_id IS NOT NULL
                AND pool_id>? ORDER BY pool_id LIMIT ?""",
                after_pool_id,
                limit,
            )
            return tuple(
                FrozenChatSubject(
                    row["original_entity_id"],
                    row["pool_id"],
                    str(row["original_entity_id"]),
                    row["chat_owner_namespace_id"],
                )
                for row in rows
            )

    @staticmethod
    def _erased_reservation_scope(identity: ErasedAssetIdentity) -> tuple[int, str, str]:
        if not isinstance(identity, ErasedAssetIdentity):
            raise NativeStorageUnavailable("native_reservation_identity_mismatch")
        try:
            subject = FrozenChatSubject(
                int(identity.client_id), identity.user_pool_id, identity.client_id, identity.owner_namespace_id
            )
            if identity.candidate_id != identity.quota_reservation_key or identity.pool_ids[0] != subject.user_pool_id:
                raise ValueError
        except ValueError:
            raise NativeStorageUnavailable("native_reservation_identity_mismatch") from None
        return (
            subject.user_id,
            original_quota_json(subject.owner_namespace_id, subject.user_pool_id, identity.pool_ids),
            execution_json(asdict(identity)),
        )

    async def _erased_reservation(
        self, conn: Any, identity: ErasedAssetIdentity, user_id: int, original_json: str, identity_json: str,
    ) -> ErasedAssetReceipt | None:
        row = await self._row(
            conn,
            "SELECT original_quota_json,identity_json,receipt_version FROM native_chat_quota_erased_reservations "
            "WHERE user_id=? AND candidate_key=?",
            user_id,
            identity.quota_reservation_key,
        )
        if row is None:
            return None
        if (row["original_quota_json"], row["identity_json"], row["receipt_version"]) != (
            original_json, identity_json, "native-erased-v1",
        ):
            raise _NativeConflict("native_reservation_erased")
        return ErasedAssetReceipt(identity, physical_erased=True, quota_erased=True)

    async def resolve_erased_reservation(self, identity: ErasedAssetIdentity) -> ErasedAssetReceipt | None:
        """Resolve only the exact original content-free terminal reservation."""
        user_id, original_json, identity_json = self._erased_reservation_scope(identity)
        try:
            async with self._transaction() as conn:
                await require_native_quota_erasure_catalog(conn, postgres=self._postgres)
                return await self._erased_reservation(conn, identity, user_id, original_json, identity_json)
        except _NativeConflict as exc:
            raise NativeStorageUnavailable(str(exc)) from None

    async def erase_released_reservation(
        self, identity: ErasedAssetIdentity, *, physical_ack: ErasedAssetReceipt,
    ) -> ErasedAssetReceipt:
        """Transfer an exact released allocation to permanent content-free authority."""
        if physical_ack != ErasedAssetReceipt(identity, physical_erased=True, quota_erased=False):
            raise NativeStorageUnavailable("native_physical_erasure_unconfirmed")
        user_id, original_json, identity_json = self._erased_reservation_scope(identity)
        key = identity.quota_reservation_key
        try:
            async with self._transaction() as conn:
                await require_native_quota_erasure_catalog(conn, postgres=self._postgres)
                allocation = await self._row(
                    conn,
                    "SELECT original_quota_json,state FROM native_chat_quota_reservations "
                    "WHERE user_id=? AND candidate_key=?",
                    user_id,
                    key,
                    lock=True,
                )
                if allocation is None:
                    terminal = await self._erased_reservation(conn, identity, user_id, original_json, identity_json)
                    if terminal is not None:
                        return terminal
                    raise _NativeConflict("native_reservation_identity_mismatch")
                if allocation["original_quota_json"] != original_json:
                    raise _NativeConflict("native_reservation_identity_mismatch")
                if allocation["state"] != "released":
                    raise _NativeConflict("native_reservation_not_released")
                await self._execute(
                    conn,
                    "INSERT INTO native_chat_quota_erased_reservations "
                    "(user_id,candidate_key,original_quota_json,identity_json,receipt_version,erased_at) "
                    "VALUES (?, ?, ?, ?, 'native-erased-v1', ?)",
                    user_id, key, original_json, identity_json, datetime.now(UTC).isoformat(),
                )
                deleted = await self._row(
                    conn,
                    "DELETE FROM native_chat_quota_reservations WHERE user_id=? AND candidate_key=? "
                    "AND state='released' AND original_quota_json=? RETURNING candidate_key",
                    user_id, key, original_json,
                )
                if deleted is None or deleted["candidate_key"] != key:
                    raise _NativeConflict("native_reservation_identity_mismatch")
                return ErasedAssetReceipt(identity, physical_erased=True, quota_erased=True)
        except _NativeConflict as exc:
            raise NativeStorageUnavailable(str(exc)) from None
