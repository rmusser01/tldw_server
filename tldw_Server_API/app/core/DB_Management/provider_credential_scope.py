"""Transaction-local authorization boundaries for PostgreSQL provider repositories."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, _convert_question_mark_to_dollar, _flatten_params


def callback_scope(state: str, provider: str) -> str:
    """Only bind a digest, never the OAuth state itself, to the callback transaction."""
    return f"callback:{provider}:{sha256(state.encode()).hexdigest()}"


def inventory_scope(kind: str | None, scope_id: int | None) -> str:
    """Reserve read-only inventory scope for the existing cross-parent listing."""
    if scope_id is not None:
        return f"shared:{kind}:{int(scope_id)}"
    return f"inventory:{kind}" if kind else "inventory"


async def bind_scope(conn: Any, scope: str) -> None:
    """Limit the credential grant to the active transaction, even with pool reuse."""
    await conn.execute("SELECT set_config('app.provider_scope', $1, true)", scope)


@dataclass(frozen=True)
class _ScopedPool:
    """Keep a statement and its authorization on a single PostgreSQL checkout."""

    pool: Any
    scope: str

    @asynccontextmanager
    async def transaction(self, **options: Any) -> AsyncIterator[Any]:
        """Preserve the pool's timeout and rollback behavior."""
        async with self.pool.transaction(**options) as conn:
            await bind_scope(conn, self.scope)
            yield conn

    async def execute(self, query: str, *args: Any) -> Any:
        """Execute a scoped mutation using the AuthNZ parameter convention."""
        params = _flatten_params(args)
        async with self.transaction() as conn:
            return await conn.execute(_convert_question_mark_to_dollar(query, params), *params)

    async def fetchall(self, query: str, *args: Any) -> list[dict[str, Any]]:
        """Read a scoped result set."""
        params = _flatten_params(args)
        async with self.transaction() as conn:
            return [dict(r) for r in await conn.fetch(_convert_question_mark_to_dollar(query, params), *params)]

    async def fetchone(self, query: str, *args: Any) -> dict[str, Any] | None:
        """Read a single scoped row."""
        params = _flatten_params(args)
        async with self.transaction() as conn:
            row = await conn.fetchrow(_convert_question_mark_to_dollar(query, params), *params)
            return dict(row) if row else None


def scoped(pool: Any, scope: str) -> Any:
    """Keep SQLite on the existing owner-filtered repository path."""
    if (
        isinstance(pool, DatabasePool) or getattr(type(pool), "supports_provider_scope", False)
    ) and pool.pool is not None:
        return _ScopedPool(pool, scope)
    return pool


# PostgreSQL renders implicit text coercions and parentheses explicitly in pg_policies.
# Match the complete expression for the simple equality rather than a substring.
_USER_POLICY_SQL = """
SELECT c.relrowsecurity, c.relforcerowsecurity, p.policyname, p.cmd,
       p.permissive, p.roles, p.qual, p.with_check
FROM pg_catalog.pg_class AS c
LEFT JOIN pg_catalog.pg_policies AS p
    ON p.schemaname = 'public' AND p.tablename = c.relname
WHERE c.oid = to_regclass('public.user_provider_secrets')
"""
_USER_POLICY_EXPRESSION = "(current_setting('app.provider_scope'::text, true) = ('user:'::text || (user_id)::text))"


async def validate_user_policy(conn: Any) -> None:
    """Require the forced private credential policy without issuing owner DDL."""
    from tldw_Server_API.app.core.exceptions import SchemaReadinessError

    rows = await conn.fetch(_USER_POLICY_SQL)
    if len(rows) == 1:
        policy = rows[0]
        if (
            policy["relrowsecurity"]
            and policy["relforcerowsecurity"]
            and policy["policyname"] == "credential_scope"
            and policy["cmd"] == "ALL"
            and policy["permissive"] == "PERMISSIVE"
            and policy["roles"] == ["public"]
            and policy["qual"] == _USER_POLICY_EXPRESSION
            and policy["with_check"] == _USER_POLICY_EXPRESSION
        ):
            return
    raise SchemaReadinessError("PostgreSQL provider credential policy requires owner migration")


async def ensure_provider_policy(pool: Any, table: str) -> None:
    """Install forced RLS only as the schema owner. Reject unknown policies."""
    from .provider_credential_policies import PROVIDER_DDL

    ddl = PROVIDER_DDL[table]
    async with pool.transaction() as conn:
        await conn.execute("SELECT pg_advisory_xact_lock(hashtext($1))", "provider-policy:" + table)
        rows = await conn.fetch(
            """
            SELECT c.relrowsecurity, c.relforcerowsecurity, p.polname,
                   pg_has_role(current_user,c.relowner,'USAGE') AS can_migrate
            FROM pg_class c LEFT JOIN pg_policy p ON p.polrelid = c.oid
            WHERE c.relnamespace = current_schema()::regnamespace AND c.relname = $1
            """,
            table,
        )
        expected = {statement.split()[2] for statement in ddl[2:]}
        actual = {r["polname"] for r in rows if r["polname"]}
        if not rows or actual - expected:
            raise RuntimeError("Unexpected provider credential schema or policies")
        if actual == expected and rows[0]["relrowsecurity"] and rows[0]["relforcerowsecurity"]:
            return
        if not rows[0]["can_migrate"]:
            raise RuntimeError("Provider credential policies require schema owner migration")
        for statement in ddl:
            if statement.startswith("CREATE POLICY") and statement.split()[2] in actual:
                continue
            await conn.execute(statement)
