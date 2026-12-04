"""Permanent original AuthNZ identities for configured chat stores."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.dsr_execution_schema import require_chat_pool_catalog
from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject
from tldw_Server_API.app.core.exceptions import TransactionPassthroughError

from ._dual_backend import execute, fetch_all


class NativeStorageUnavailable(RuntimeError):
    """An original pool cannot be verified in the current AuthNZ store."""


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

    async def bind_chat_store_namespace(self, *, user_pool_id: str, owner_namespace_id: str) -> None:
        """Bind once before intake/preparation; exact retained binding can replay after retirement."""
        # Validate namespace shape before entering the authority transaction.
        FrozenChatSubject(1, user_pool_id, "1", owner_namespace_id)
        async with self._transaction() as conn:
            await require_chat_pool_catalog(conn, postgres=self._postgres)
            row = await self._row(conn, "SELECT * FROM native_storage_pools WHERE pool_id=?", user_pool_id, lock=True)
            if row is None or row["kind"] != "user":
                raise _NativeConflict("native_subject_pool_missing")
            namespace = row["chat_owner_namespace_id"]
            if namespace == owner_namespace_id:
                return
            if namespace is not None:
                raise _NativeConflict("native_chat_namespace_conflict")
            if row["retired_at"] is not None or row["user_id"] != row["original_entity_id"]:
                raise _NativeConflict("native_subject_pool_retired")
            if await self._row(conn, "SELECT id FROM users WHERE id=?", row["user_id"]) is None:
                raise _NativeConflict("native_subject_pool_missing")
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
