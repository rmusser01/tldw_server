"""PostgreSQL AuthNZ session timing on native UTC and non-UTC connections."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

import asyncpg
import pytest
from cryptography.fernet import Fernet

from tldw_Server_API.app.core.AuthNZ import session_manager
from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_authnz_core_tables_pg
from tldw_Server_API.app.core.AuthNZ.repos.sessions_repo import SESSION_CAP_REVOKE_REASON, AuthnzSessionsRepo
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


@pytest.fixture(params=["UTC", "America/Los_Angeles", "Asia/Tokyo"], ids=["utc", "los-angeles", "tokyo"])
async def native_session_store(request, pg_temp_db, monkeypatch, fresh_services):
    """Use the normal schema owner bootstrap and a fixed TimeZone on every pool connection."""
    zone = request.param
    dsn = str(pg_temp_db["dsn"])
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", dsn)
    if zone != "UTC":
        # Production pins both pools to UTC. Exercise the repository on native
        # non-UTC connections too, without changing the normal UTC control.
        create_pool = asyncpg.create_pool

        async def zoned_pool(*args: Any, **kwargs: Any) -> asyncpg.Pool:
            """Override only the time zone on this test's real PostgreSQL pools."""
            kwargs["server_settings"] = {**kwargs.get("server_settings", {}), "TimeZone": zone}
            return await create_pool(*args, **kwargs)

        monkeypatch.setattr(asyncpg, "create_pool", zoned_pool)
    monkeypatch.setenv("SESSION_ENCRYPTION_KEY", Fernet.generate_key().decode())
    monkeypatch.setenv("REDIS_URL", "")
    reset_settings()

    pool = await session_manager.get_db_pool()
    assert await ensure_authnz_core_tables_pg(pool)
    assert await pool.fetchval("SELECT current_setting('TimeZone')") == zone
    assert await pool.fetchval(
        "SELECT pg_typeof((SELECT expires_at FROM sessions LIMIT 1))::text"
    ) == "timestamp without time zone"
    assert await pool.fetchval(
        "SELECT pg_typeof((SELECT refresh_expires_at FROM sessions LIMIT 1))::text"
    ) == "timestamp without time zone"
    users = UsersDB(pool)
    await users.initialize()
    user = await users.create_user(
        username="session_clock",
        email="session_clock@example.test",
        password_hash=uuid4().hex,
        role="user",
        is_active=True,
        is_superuser=False,
        storage_quota_mb=5120,
    )
    return pool, AuthnzSessionsRepo(pool), int(user["id"])


def _session_fields(
    user_id: int,
    expires_at: datetime,
    refresh_expires_at: datetime | None,
) -> dict:
    """Build fixture values for the two repository insertion paths."""
    return {
        "user_id": user_id,
        "token_hash": uuid4().hex,
        "refresh_token_hash": uuid4().hex,
        "encrypted_token": uuid4().hex,
        "encrypted_refresh": uuid4().hex,
        "expires_at": expires_at,
        "refresh_expires_at": refresh_expires_at,
        "ip_address": "127.0.0.1",
        "user_agent": "pytest",
        "device_id": "clock-fixture",
        "access_jti": str(uuid4()),
        "refresh_jti": str(uuid4()),
    }


async def test_presence_distinguishes_refresh_expiry_and_legacy_access_expiry(native_session_store) -> None:
    _pool, repo, owner = native_session_store
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    recent = now - timedelta(minutes=30)
    soon = now + timedelta(minutes=30)
    idle = await repo.create_session_record(**_session_fields(owner, recent, soon))
    legacy_live = await repo.create_session_record(**_session_fields(owner, soon, None))
    await repo.create_session_record(**_session_fields(owner, recent, recent))
    await repo.create_session_record(**_session_fields(owner, recent, None))

    manager = await session_manager.get_session_manager()
    assert {row["id"] for row in await manager.get_active_sessions(owner, strict=True)} == {idle, legacy_live}


async def test_expired_sessions_do_not_consume_postgres_cap(native_session_store) -> None:
    _pool, repo, owner = native_session_store
    now = datetime.now(timezone.utc)
    expired = now - timedelta(minutes=30)
    live = now + timedelta(minutes=30)
    await repo.create_session_record(**_session_fields(owner, expired, expired))
    await repo.create_session_record(**_session_fields(owner, expired, None))

    new_id, evicted = await repo.create_session_record_with_cap(
        **_session_fields(owner, live, live),
        max_live_sessions=1,
    )

    assert not evicted
    assert [row["id"] for row in await repo.get_active_sessions_for_user(owner)] == [new_id]


@pytest.mark.parametrize("is_live", [False, True], ids=["expired", "live"])
async def test_postgres_access_and_refresh_lookup_use_the_same_utc_clock(native_session_store, is_live: bool) -> None:
    _pool, repo, owner = native_session_store
    delta = timedelta(minutes=30 if is_live else -30)
    expires = datetime.now(timezone.utc) + delta
    values = _session_fields(owner, expires, expires)
    sid = await repo.create_session_record(**values)

    by_id = await repo.fetch_session_for_validation_by_id(sid)
    by_access = await repo.fetch_session_for_validation_by_token_hash(values["token_hash"])
    by_refresh = await repo.find_active_session_by_refresh_hash_candidates([values["refresh_token_hash"]])
    assert [(row["id"] if row else None) for row in (by_id, by_access, by_refresh)] == [sid if is_live else None] * 3


async def _rotate(
    repo: AuthnzSessionsRepo, sid: int, values: dict, expiry: datetime,
) -> bool:
    return await repo.update_session_tokens_for_refresh(
        session_id=sid,
        expected_access_hash=values["token_hash"],
        expected_refresh_hash=values["refresh_token_hash"],
        new_access_hash=uuid4().hex,
        access_jti=str(uuid4()),
        expires_at=expiry,
        encrypted_access_token=uuid4().hex,
        refresh_hash_update=uuid4().hex,
        refresh_jti=str(uuid4()),
        refresh_expires_at=expiry,
        encrypted_refresh_token=uuid4().hex,
    )


@pytest.mark.parametrize("is_live", [False, True], ids=["expired", "live"])
async def test_postgres_refresh_update_checks_expiry_at_write_time(native_session_store, is_live: bool) -> None:
    _pool, repo, owner = native_session_store
    now = datetime.now(timezone.utc)
    expires = now + timedelta(minutes=30 if is_live else -30)
    values = _session_fields(owner, expires, expires)
    sid = await repo.create_session_record(**values)

    assert await _rotate(repo, sid, values, now + timedelta(hours=1)) is is_live


async def test_postgres_expiry_writes_preserve_non_utc_instants(native_session_store) -> None:
    pool, repo, owner = native_session_store
    future = datetime.now(timezone.utc) + timedelta(days=2)
    local = timezone(timedelta(hours=5, minutes=30))
    initial = future.astimezone(local)
    values = _session_fields(owner, initial, initial)
    sid = await repo.create_session_record(**values)

    async def stored_expiries() -> tuple[datetime, datetime]:
        row = await pool.fetchone("SELECT expires_at, refresh_expires_at FROM sessions WHERE id = $1", sid)
        return row["expires_at"], row["refresh_expires_at"]

    first = await stored_expiries()
    after_creation = initial + timedelta(minutes=1)
    assert await repo.update_session_tokens_after_creation(
        session_id=sid,
        access_token_hash=values["token_hash"],
        refresh_token_hash=values["refresh_token_hash"],
        access_jti=values["access_jti"],
        refresh_jti=values["refresh_jti"],
        access_expires_at=after_creation,
        refresh_expires_at=after_creation,
        encrypted_access_token=values["encrypted_token"],
        encrypted_refresh_token=values["encrypted_refresh"],
    ) == owner
    second = await stored_expiries()
    refreshed = after_creation + timedelta(minutes=1)
    assert await _rotate(repo, sid, values, refreshed)
    third = await stored_expiries()

    expected = [value.astimezone(timezone.utc).replace(tzinfo=None) for value in (initial, after_creation, refreshed)]
    assert [first, second, third] == [(value, value) for value in expected]


async def test_cleanup_uses_utc_expiry_and_retains_recent_cap_rows(native_session_store) -> None:
    pool, repo, owner = native_session_store
    now = datetime.now(timezone.utc)
    old = now - timedelta(days=1, minutes=5)
    recent = now - timedelta(days=1) + timedelta(minutes=5)
    future = now + timedelta(days=1)
    old_legacy = await repo.create_session_record(**_session_fields(owner, old, None))
    recent_legacy = await repo.create_session_record(**_session_fields(owner, recent, None))
    old_refresh = await repo.create_session_record(**_session_fields(owner, old, old))
    retained_refresh = await repo.create_session_record(**_session_fields(owner, old, future))
    old_logout = await repo.create_session_record(**_session_fields(owner, old, future))
    recent_cap = await repo.create_session_record(**_session_fields(owner, old, future))

    await repo.revoke_session_record(session_id=old_logout, revoked_by=None, reason="User logout")
    await repo.revoke_session_record(session_id=recent_cap, revoked_by=None, reason=SESSION_CAP_REVOKE_REASON)

    await repo.cleanup_expired_sessions(session_cap_retention=timedelta(hours=1))
    remaining = {row["id"] for row in await pool.fetch("SELECT id FROM sessions WHERE user_id = $1", owner)}
    assert remaining.isdisjoint({old_legacy, old_refresh, old_logout})
    assert remaining == {recent_legacy, retained_refresh, recent_cap}


async def test_revocation_cleanup_ages_real_repository_timestamps(native_session_store) -> None:
    pool, repo, owner = native_session_store
    expiry = datetime.now(timezone.utc) + timedelta(days=1)
    keep_ids = set()
    for reason, retention in ((SESSION_CAP_REVOKE_REASON, timedelta(hours=1)), ("User logout", timedelta(days=7))):
        for age in (retention - timedelta(minutes=5), retention + timedelta(minutes=5)):
            sid = await repo.create_session_record(**_session_fields(owner, expiry, expiry))
            await repo.revoke_session_record(session_id=sid, revoked_by=None, reason=reason)
            await pool.execute("UPDATE sessions SET revoked_at = revoked_at - $1::interval WHERE id = $2", age, sid)
            if age < retention:
                keep_ids.add(sid)

    await repo.cleanup_expired_sessions(session_cap_retention=timedelta(hours=1))
    assert {row["id"] for row in await pool.fetch("SELECT id FROM sessions WHERE user_id = $1", owner)} == keep_ids


async def test_admin_system_session_count_uses_access_expiry(native_session_store, monkeypatch) -> None:
    from tldw_Server_API.app.services import admin_acp_sessions_service, admin_system_service

    pool, repo, owner = native_session_store
    monkeypatch.setattr(
        admin_acp_sessions_service,
        "get_acp_session_store",
        AsyncMock(side_effect=RuntimeError("ACP stats unavailable in this fixture")),
    )
    now = datetime.now(timezone.utc)
    past = now - timedelta(minutes=30)
    future = now + timedelta(minutes=30)
    await repo.create_session_record(**_session_fields(owner, future, future))
    await repo.create_session_record(**_session_fields(owner, past, future))
    revoked = await repo.create_session_record(**_session_fields(owner, future, future))
    await repo.revoke_session_record(session_id=revoked, revoked_by=None, reason="User logout")

    async with pool.acquire() as conn:
        stats = await admin_system_service.get_system_stats(conn)

    assert stats.sessions.model_dump() == {"active": 1, "unique_users": 1}
