"""Shared HTTP and scheduled cleanup contract for SQLite and PostgreSQL."""

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.repos.sessions_repo import AuthnzSessionsRepo
from tldw_Server_API.app.core.AuthNZ.session_manager import get_session_manager
from tldw_Server_API.app.services.authnz_scheduler import AuthNZScheduler


async def _exercise_cleanup(username: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Age a real login and seed controls around the retention cutoffs on the app loop."""
    pool = await get_db_pool()
    repo = AuthnzSessionsRepo(pool)
    login = await pool.fetchone(
        "SELECT s.id, s.user_id FROM sessions s JOIN users u ON u.id = s.user_id WHERE u.username = ?",
        (username,),
    )
    uid = login["user_id"]
    # One fixed reference for all rows. The database uses its own clock during
    # DELETE, so keep even the nearest control twelve hours from the cutoff.
    now = datetime.now(timezone.utc).replace(microsecond=0)
    past = now - timedelta(days=2)
    future = now + timedelta(days=4)
    recent = now - timedelta(hours=12)
    await pool.execute(
        "UPDATE sessions SET expires_at = ? WHERE id = ?",
        (past.replace(tzinfo=None) if pool.pool is not None else past.isoformat(), login["id"]),
    )

    async def seed(tag: str, access: datetime, refresh: datetime | None, revoked: bool = False) -> int:
        sid = await repo.create_session_record(
            user_id=uid, token_hash=f"h-{tag}", refresh_token_hash=f"r-{tag}",
            encrypted_token=tag, encrypted_refresh=tag, expires_at=access, refresh_expires_at=refresh,
            ip_address="127.0.0.1", user_agent="pytest", device_id=tag,
            access_jti=f"a-{tag}", refresh_jti=f"r-{tag}",
        )
        if revoked:
            await repo.revoke_session_record(session_id=sid, revoked_by=None, reason="User logout")
        return sid

    await seed("dead", past, past)
    await seed("legacy-old", past, None)
    await seed("logout-old", past, future, revoked=True)
    grace = await seed("grace", past, recent)
    legacy = await seed("legacy", recent, None)
    logout = await seed("logout", recent, future, revoked=True)
    manager = await get_session_manager()
    cleanup = manager.cleanup_expired_sessions
    counts = []

    async def record_count() -> int:
        result = await cleanup()
        counts.append(result)
        return result

    monkeypatch.setattr(manager, "cleanup_expired_sessions", record_count)
    scheduler = AuthNZScheduler()
    await scheduler._cleanup_expired_sessions()
    await scheduler._cleanup_expired_sessions()
    assert counts == [3, 0]
    rows = await pool.fetchall("SELECT id FROM sessions WHERE user_id = ?", (uid,))
    assert {row["id"] for row in rows} == {login["id"], grace, legacy, logout}


def verify_refresh_after_cleanup(
    client: TestClient, username: str, password: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use the actual issued refresh token after the scheduled job runs twice."""
    login = client.post("/api/v1/auth/login", data={"username": username, "password": password})
    assert login.status_code == 200
    client.portal.call(_exercise_cleanup, username, monkeypatch)
    refreshed = client.post("/api/v1/auth/refresh", json={"refresh_token": login.json()["refresh_token"]})
    assert refreshed.status_code == 200
    assert refreshed.json()["access_token"]
