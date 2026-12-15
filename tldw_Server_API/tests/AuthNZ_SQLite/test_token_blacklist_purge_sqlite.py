"""The AuthNZ scheduler deletes token_blacklist rows that are past their expiry (TASK-15642)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from tldw_Server_API.app.core.AuthNZ import token_blacklist
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.repos.token_blacklist_repo import AuthnzTokenBlacklistRepo
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.app.services.authnz_scheduler import AuthNZScheduler

pytestmark = pytest.mark.asyncio


@pytest.fixture
async def authnz_pool(tmp_path, monkeypatch, fresh_services):
    """The process pool on a fresh SQLite AuthNZ database, and no blacklist service left by an earlier test."""
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'users.db'}")
    reset_settings()
    pool = await get_db_pool()
    ensure_authnz_tables(Path(pool.db_path))
    monkeypatch.setattr(token_blacklist, "_token_blacklist", None)
    yield pool
    reset_settings()


async def test_purge_deletes_only_rows_past_their_expiry(authnz_pool) -> None:
    repo = AuthnzTokenBlacklistRepo(authnz_pool)
    await repo.ensure_schema()
    now = datetime.now(timezone.utc).replace(tzinfo=None)  # naive UTC, as revoke_token stores an expiry
    for jti, expires_at in (("past", now - timedelta(hours=1)), ("future", now + timedelta(hours=1))):
        await repo.insert_blacklisted_token(
            jti=jti,
            user_id=None,
            token_type="access",
            expires_at=expires_at,
            reason=None,
            revoked_by=None,
            ip_address=None,
        )
    await AuthNZScheduler()._cleanup_expired_blacklist_tokens()
    rows = await authnz_pool.fetchall("SELECT jti FROM token_blacklist")
    assert [row["jti"] for row in rows] == ["future"]


async def test_start_registers_the_purge(authnz_pool) -> None:
    scheduler = AuthNZScheduler()
    await scheduler.start()
    try:
        job = scheduler.scheduler.get_job("token_blacklist_cleanup")
        registered = (job.func, job.trigger.interval, job.max_instances) if job else None
    finally:
        await scheduler.stop()
    hours = scheduler.settings.SESSION_CLEANUP_INTERVAL_HOURS
    assert registered == (scheduler._cleanup_expired_blacklist_tokens, timedelta(hours=hours), 1)
