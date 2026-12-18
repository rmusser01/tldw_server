"""Shared SQLite and PostgreSQL checks for authorization state issuance."""

import asyncio
import sqlite3
from datetime import datetime, timedelta, timezone

import asyncpg
import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError
from tldw_Server_API.app.core.AuthNZ.repos._dual_backend import dollar
from tldw_Server_API.app.core.Provider_Credentials.repos.byok_oauth_state_repo import AuthnzByokOAuthStateRepo
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user


async def check_oauth_admission(pool: DatabasePool) -> None:
    """Exercise contention, equal timestamps, rollback and expiry with real transactions."""
    repo = AuthnzByokOAuthStateRepo(pool)
    await repo.ensure_tables()
    owner = await ensure_test_user(pool, "state_owner")
    other = await ensure_test_user(pool, "other_owner")
    now = datetime.now(timezone.utc).replace(microsecond=0)
    future = now + timedelta(minutes=10)

    async def issue(
        state: str,
        *,
        user: int = owner,
        provider: str = "openai",
        cap: int = 1,
        expires: datetime = future,
        session: str | None = "session",
    ) -> None:
        row = await repo.create_state(
            state=state,
            user_id=user,
            provider=provider,
            max_outstanding=cap,
            auth_session_id=session,
            redirect_uri="https://example.test/callback",
            pkce_verifier_encrypted="fixture",
            created_at=now,
            expires_at=expires,
        )
        assert row["state"] == state

    async def exists(state: str, provider: str = "openai") -> bool:
        return (
            await repo.fetch_state(
                state=state,
                provider=provider,
                now=now,
                include_consumed=True,
                include_expired=True,
            )
            is not None
        )

    await issue("other-user", user=other)
    await issue("other-provider", provider="second")
    await issue("expired", expires=now - timedelta(minutes=1))
    await issue("boundary", expires=now)
    await issue("spent")
    assert await repo.consume_state(state="spent", provider="openai", consumed_at=now)
    await asyncio.gather(issue("first"), issue("second", provider=" OpenAI "))
    assert sum([await exists("first"), await exists("second")]) == 1
    assert await exists("expired") and await exists("boundary") and await exists("spent")
    assert await repo.purge_expired(now=now) == 2
    assert await repo.purge_expired(now=now) == 0
    assert await exists("boundary")
    assert await exists("other-provider", provider="second") and await exists("other-user")

    await issue("b")
    await issue("a", cap=2)
    await issue("c", cap=2)
    assert await exists("b") and await exists("c") and not await exists("a")
    # Replacing one existing attempt must not evict another valid attempt.
    await issue("b", cap=2)
    with pytest.raises((sqlite3.IntegrityError, asyncpg.NotNullViolationError, DatabaseError)):
        await issue("invalid", session=None)
    assert await exists("b") and await exists("c") and not await exists("invalid")
    await asyncio.gather(*(issue(f"active-{i}", cap=3) for i in range(6)))
    assert await repo.count_outstanding(user_id=owner, provider="openai", now=now) == 3
    assert await repo.purge_expired(now=future + timedelta(seconds=1)) == 6

    # Seed a real backlog in one transaction and retain the cutoff row.
    async with pool.transaction() as conn:
        pg = pool.pool is not None

        sql = """
            INSERT INTO byok_oauth_state
                (state, user_id, provider, auth_session_id, redirect_uri, pkce_verifier_encrypted, expires_at)
            VALUES (?, ?, 'openai', 'batch', 'https://example.test', 'fixture', ?)
        """
        await conn.executemany(
            dollar(sql) if pg else sql,
            [
                (f"batch-{i}", owner, expiry if pg else expiry.isoformat())
                for i, expiry in enumerate([now] * 256 + [future])
            ],
        )
    deleted = await repo.purge_expired(now=future.astimezone(timezone(timedelta(hours=5))))
    assert deleted == 256, deleted
    assert await repo.purge_expired(now=future) == 0
    assert await repo.purge_expired(now=future + timedelta(seconds=1)) == 1
