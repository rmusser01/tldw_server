from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.repos._dual_backend import affected_rows, execute, fetch_one, row_dict
from tldw_Server_API.app.core.DB_Management.backends.postgresql_locks import acquire_schema_lock
from tldw_Server_API.app.core.DB_Management.provider_credential_scope import bind_scope, callback_scope, scoped
from tldw_Server_API.app.core.Provider_Credentials.user_provider_secrets import normalize_provider_name


def _as_utc(value: datetime) -> datetime:
    """Bind absolute instants to the TIMESTAMPTZ columns, treating naive input as UTC."""
    return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)


@dataclass
class AuthnzByokOAuthStateRepo:
    """Repository for BYOK OAuth state records used during provider callback flows."""

    db_pool: DatabasePool

    async def ensure_tables(self) -> None:
        """Ensure byok_oauth_state schema exists."""
        try:
            if getattr(self.db_pool, "pool", None) is not None:
                from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import (
                    ensure_byok_oauth_state_pg,
                )

                ok = await ensure_byok_oauth_state_pg(self.db_pool)
                if not ok:
                    raise RuntimeError("PostgreSQL byok_oauth_state schema ensure failed")
                return

            row = await self.db_pool.fetchone(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='byok_oauth_state'"
            )
            if not row:
                raise RuntimeError(
                    "SQLite byok_oauth_state table is missing. "
                    "Run the AuthNZ migrations/bootstrap (see "
                    "'python -m tldw_Server_API.app.core.AuthNZ.initialize')."
                )
        except Exception as exc:
            logger.error(f"AuthnzByokOAuthStateRepo.ensure_tables failed: {exc}")
            raise

    _row_to_dict = staticmethod(row_dict)

    @staticmethod
    def _command_touched_rows(result: Any) -> bool:
        if isinstance(result, str):
            parts = result.split()
            if parts and parts[-1].isdigit():
                return int(parts[-1]) > 0
            return True
        rowcount = getattr(result, "rowcount", None)
        if isinstance(rowcount, int):
            return rowcount != 0
        return True

    @asynccontextmanager
    async def _owner_transaction(self, user_id: int) -> AsyncIterator[Any]:
        """Open a write transaction limited to one user's states."""
        owner = scoped(self.db_pool, f"oauth:{user_id}")
        async with self.db_pool.transaction() as conn:
            if getattr(self.db_pool, "pool", None) is not None:
                # Make the slot DELETE see the prior lock holder's commit even on
                # servers whose default isolation takes a transaction-wide snapshot.
                # PostgreSQL refuses this after the first query, and binding the scope is one.
                await conn.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
            if owner is not self.db_pool:
                await bind_scope(conn, owner.scope)
            yield conn

    async def create_state(
        self,
        *,
        state: str,
        user_id: int,
        provider: str,
        auth_session_id: str,
        redirect_uri: str,
        pkce_verifier_encrypted: str,
        expires_at: datetime,
        return_path: str | None = None,
        created_at: datetime | None = None,
        max_outstanding: int | None = None,
    ) -> dict[str, Any]:
        """Issue a state and reserve its slot in the same write transaction."""
        provider_norm = normalize_provider_name(provider)
        created = created_at or datetime.now(timezone.utc)
        pg = getattr(self.db_pool, "pool", None) is not None
        uid = int(user_id)
        async with self._owner_transaction(uid) as conn:
            if max_outstanding is not None and max_outstanding > 0:
                await self._reserve_slot(
                    conn,
                    pg,
                    uid,
                    provider_norm,
                    max_outstanding,
                    created,
                    replacing=state,
                )
            await execute(
                conn,
                pg,
                """
                INSERT INTO byok_oauth_state (
                    state, user_id, provider, auth_session_id, redirect_uri,
                    pkce_verifier_encrypted, created_at, expires_at, consumed_at, return_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                ON CONFLICT (state, user_id) DO UPDATE SET
                    provider = excluded.provider,
                    auth_session_id = excluded.auth_session_id,
                    redirect_uri = excluded.redirect_uri,
                    pkce_verifier_encrypted = excluded.pkce_verifier_encrypted,
                    created_at = excluded.created_at,
                    expires_at = excluded.expires_at,
                    consumed_at = NULL,
                    return_path = excluded.return_path
                """,
                (
                    state,
                    uid,
                    provider_norm,
                    auth_session_id,
                    redirect_uri,
                    pkce_verifier_encrypted,
                    _as_utc(created) if pg else created.isoformat(),
                    _as_utc(expires_at) if pg else expires_at.isoformat(),
                    return_path,
                ),
            )
            row = await fetch_one(
                conn,
                pg,
                """
                SELECT state, user_id, provider, auth_session_id, redirect_uri,
                       pkce_verifier_encrypted, created_at, expires_at, consumed_at, return_path
                FROM byok_oauth_state
                WHERE state = ? AND user_id = ? AND provider = ?
                """,
                (state, uid, provider_norm),
                (
                    "state",
                    "user_id",
                    "provider",
                    "auth_session_id",
                    "redirect_uri",
                    "pkce_verifier_encrypted",
                    "created_at",
                    "expires_at",
                    "consumed_at",
                    "return_path",
                ),
            )
            if row is None:
                raise RuntimeError("OAuth state was not persisted")
            return row

    async def fetch_state(
        self,
        *,
        state: str,
        provider: str,
        now: datetime | None = None,
        include_consumed: bool = False,
        include_expired: bool = False,
    ) -> dict[str, Any] | None:
        provider_norm = normalize_provider_name(provider)
        lookup_time = now or datetime.now(timezone.utc)
        try:
            if getattr(self.db_pool, "pool", None) is not None:
                params: list[Any] = [state, provider_norm]
                where = ["state = $1", "provider = $2"]
                idx = 3
                if not include_consumed:
                    where.append("consumed_at IS NULL")
                if not include_expired:
                    where.append(f"expires_at > ${idx}")
                    params.append(_as_utc(lookup_time))
                    idx += 1
                where_clause = " AND ".join(where)
                fetch_state_sql_template = """
                    SELECT state, user_id, provider, auth_session_id, redirect_uri,
                           pkce_verifier_encrypted, created_at, expires_at, consumed_at, return_path
                    FROM byok_oauth_state
                    WHERE {where_clause}
                    ORDER BY created_at DESC
                    LIMIT 1
                    """
                fetch_state_sql = fetch_state_sql_template.format_map(locals())  # nosec B608
                row = await scoped(self.db_pool, callback_scope(state, provider_norm)).fetchone(
                    fetch_state_sql,
                    *params,
                )
                return self._row_to_dict(row) if row else None

            params_sqlite: list[Any] = [state, provider_norm]
            where_sqlite = ["state = ?", "provider = ?"]
            if not include_consumed:
                where_sqlite.append("consumed_at IS NULL")
            if not include_expired:
                where_sqlite.append("datetime(expires_at) > datetime(?)")
                params_sqlite.append(lookup_time.isoformat())
            where_clause = " AND ".join(where_sqlite)
            fetch_state_sql_template = """
                SELECT state, user_id, provider, auth_session_id, redirect_uri,
                       pkce_verifier_encrypted, created_at, expires_at, consumed_at, return_path
                FROM byok_oauth_state
                WHERE {where_clause}
                ORDER BY created_at DESC
                LIMIT 1
                """
            fetch_state_sql = fetch_state_sql_template.format_map(locals())  # nosec B608
            row = await scoped(self.db_pool, callback_scope(state, provider_norm)).fetchone(
                fetch_state_sql,
                tuple(params_sqlite),
            )
            return self._row_to_dict(row) if row else None
        except Exception as exc:
            logger.error(f"AuthnzByokOAuthStateRepo.fetch_state failed: {exc}")
            raise

    async def consume_state(
        self,
        *,
        state: str,
        provider: str,
        consumed_at: datetime | None = None,
    ) -> dict[str, Any] | None:
        provider_norm = normalize_provider_name(provider)
        consume_ts = consumed_at or datetime.now(timezone.utc)
        try:
            if getattr(self.db_pool, "pool", None) is not None:
                consume_pg = _as_utc(consume_ts)
                async with scoped(self.db_pool, callback_scope(state, provider_norm)).transaction() as conn:
                    row = await conn.fetchrow(
                        """
                        SELECT state, user_id, provider, auth_session_id, redirect_uri,
                               pkce_verifier_encrypted, created_at, expires_at, consumed_at, return_path
                        FROM byok_oauth_state
                        WHERE state = $1
                          AND provider = $2
                          AND consumed_at IS NULL
                          AND expires_at > $3
                        ORDER BY created_at DESC
                        LIMIT 1
                        FOR UPDATE
                        """,
                        state,
                        provider_norm,
                        consume_pg,
                    )
                    if not row:
                        return None

                    result = await conn.execute(
                        """
                        UPDATE byok_oauth_state
                        SET consumed_at = $1
                        WHERE state = $2
                          AND user_id = $3
                          AND provider = $4
                          AND consumed_at IS NULL
                        """,
                        consume_pg,
                        row["state"],
                        int(row["user_id"]),
                        provider_norm,
                    )
                    if not self._command_touched_rows(result):
                        return None

                    item = self._row_to_dict(row)
                    item["consumed_at"] = consume_pg
                    return item

            async with scoped(self.db_pool, callback_scope(state, provider_norm)).transaction() as conn:
                cursor = await conn.execute(
                    """
                    SELECT state, user_id, provider, auth_session_id, redirect_uri,
                           pkce_verifier_encrypted, created_at, expires_at, consumed_at, return_path
                    FROM byok_oauth_state
                    WHERE state = ?
                      AND provider = ?
                      AND consumed_at IS NULL
                      AND datetime(expires_at) > datetime(?)
                    ORDER BY created_at DESC
                    LIMIT 1
                    """,
                    (state, provider_norm, consume_ts.isoformat()),
                )
                row = await cursor.fetchone()
                if not row:
                    return None

                update_cursor = await conn.execute(
                    """
                    UPDATE byok_oauth_state
                    SET consumed_at = ?
                    WHERE state = ?
                      AND user_id = ?
                      AND provider = ?
                      AND consumed_at IS NULL
                    """,
                    (
                        consume_ts.isoformat(),
                        row["state"],
                        int(row["user_id"]),
                        provider_norm,
                    ),
                )
                if not self._command_touched_rows(update_cursor):
                    return None

                item = self._row_to_dict(row)
                item["consumed_at"] = consume_ts.isoformat()
                return item
        except Exception as exc:
            logger.error(f"AuthnzByokOAuthStateRepo.consume_state failed: {exc}")
            raise

    async def count_outstanding(
        self,
        *,
        user_id: int,
        provider: str,
        now: datetime | None = None,
    ) -> int:
        provider_norm = normalize_provider_name(provider)
        lookup_time = now or datetime.now(timezone.utc)
        try:
            if getattr(self.db_pool, "pool", None) is not None:
                row = await scoped(self.db_pool, f"oauth:{int(user_id)}").fetchone(
                    """
                    SELECT COUNT(*) AS count
                    FROM byok_oauth_state
                    WHERE user_id = $1
                      AND provider = $2
                      AND consumed_at IS NULL
                      AND expires_at > $3
                    """,
                    int(user_id),
                    provider_norm,
                    _as_utc(lookup_time),
                )
            else:
                row = await scoped(self.db_pool, f"oauth:{int(user_id)}").fetchone(
                    """
                    SELECT COUNT(*) AS count
                    FROM byok_oauth_state
                    WHERE user_id = ?
                      AND provider = ?
                      AND consumed_at IS NULL
                      AND datetime(expires_at) > datetime(?)
                    """,
                    (int(user_id), provider_norm, lookup_time.isoformat()),
                )
            if not row:
                return 0
            value = row["count"] if isinstance(row, dict) else row[0]
            try:
                parsed = int(value)
            except (TypeError, ValueError):
                return 0
            return parsed if parsed > 0 else 0
        except Exception as exc:
            logger.error(f"AuthnzByokOAuthStateRepo.count_outstanding failed: {exc}")
            raise

    @staticmethod
    async def _reserve_slot(
        conn: Any,
        pg: bool,
        user_id: int,
        provider: str,
        cap: int,
        now: datetime,
        *,
        replacing: str | None = None,
    ) -> int:
        """Keep the newest cap - 1 other active attempts, breaking ties by state.

        SQLite holds the immediate writer transaction. PostgreSQL needs a
        scope lock even when the first two attempts find no rows to lock.
        """
        if pg:
            await acquire_schema_lock(conn.execute, "byok_oauth_state", f"{user_id}:{provider}")
            result = await conn.execute(
                """
                WITH stale AS (
                    SELECT state, user_id FROM byok_oauth_state
                    WHERE user_id = $1 AND provider = $2
                      AND consumed_at IS NULL AND expires_at > $3
                      AND state IS DISTINCT FROM $4
                    ORDER BY created_at DESC NULLS LAST, state COLLATE "C" DESC
                    OFFSET $5 FOR UPDATE
                )
                DELETE FROM byok_oauth_state target USING stale
                WHERE target.state = stale.state AND target.user_id = stale.user_id
                """,
                user_id,
                provider,
                _as_utc(now),
                replacing,
                cap - 1,
            )
        else:
            result = await conn.execute(
                """
                DELETE FROM byok_oauth_state WHERE rowid IN (
                    SELECT rowid FROM byok_oauth_state
                    WHERE user_id = ? AND provider = ?
                      AND consumed_at IS NULL AND datetime(expires_at) > datetime(?)
                      AND state IS NOT ?
                    ORDER BY created_at DESC, state DESC
                    LIMIT -1 OFFSET ?
                )
                """,
                (user_id, provider, now.isoformat(), replacing, cap - 1),
            )
        return affected_rows(result)

    async def enforce_outstanding_cap(
        self,
        *,
        user_id: int,
        provider: str,
        max_outstanding: int,
        now: datetime | None = None,
    ) -> int:
        """Trim existing states only. Issuers pass max_outstanding to create_state."""
        cap = int(max_outstanding)
        if cap <= 0:
            return 0
        async with self._owner_transaction(int(user_id)) as conn:
            return await self._reserve_slot(
                conn, getattr(self.db_pool, "pool", None) is not None,
                int(user_id), normalize_provider_name(provider), cap, now or datetime.now(timezone.utc),
            )

    async def purge_expired(self, *, now: datetime | None = None) -> int:
        purge_time = now or datetime.now(timezone.utc)
        try:
            if getattr(self.db_pool, "pool", None) is not None:
                purge_pg = _as_utc(purge_time)
                async with scoped(self.db_pool, "purge").transaction() as conn:
                    result = await conn.execute(
                        """
                        DELETE FROM byok_oauth_state
                        WHERE consumed_at IS NOT NULL OR expires_at < $1
                        """,
                        purge_pg,
                    )
                    return affected_rows(result)

            async with scoped(self.db_pool, "purge").transaction() as conn:
                cursor = await conn.execute(
                    """
                    DELETE FROM byok_oauth_state
                    WHERE consumed_at IS NOT NULL OR datetime(expires_at) < datetime(?)
                    """,
                    (purge_time.isoformat(),),
                )
                rowcount = getattr(cursor, "rowcount", 0)
                if isinstance(rowcount, int) and rowcount >= 0:
                    return rowcount
                changes_cursor = await conn.execute("SELECT changes()")
                change_row = await changes_cursor.fetchone()
                return int(change_row[0]) if change_row else 0
        except Exception as exc:
            logger.error(f"AuthnzByokOAuthStateRepo.purge_expired failed: {exc}")
            raise
