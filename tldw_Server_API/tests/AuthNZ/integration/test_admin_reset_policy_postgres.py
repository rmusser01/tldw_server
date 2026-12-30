"""Exercise the administrative reset through the PostgreSQL-backed mounted routes."""

import secrets

import pyotp
import pytest

from tldw_Server_API.app.core.AuthNZ import mfa_service
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.password_service import hash_password
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.tests.AuthNZ_SQLite._sessions_http_fixtures import SessionsCtx, bearer, login
from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import create_authnz_test_user
from tldw_Server_API.tests.AuthNZ_SQLite.test_admin_reset_policy import NEW, PROFILE, RESET, TEMP, _reset

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
async def test_reset_requires_mfa_and_revokes_old_access(isolated_test_environment, monkeypatch):
    client, _ = isolated_test_environment
    monkeypatch.setattr(mfa_service, "_mfa_service", None)
    monkeypatch.setenv("TOTP_ENCRYPTION_KEY", "")
    secret = pyotp.random_base32()
    backup = secrets.token_hex(5)

    async def create_accounts():
        pool = await get_db_pool()
        ids = []
        for name, role in (("alice", "user"), ("bob", "admin")):
            uid = await create_authnz_test_user(
                pool, username=name, email=f"{name}@example.com", password_hash=hash_password(NEW), is_verified=True
            )
            await AuthnzUsersRepo(pool).assign_role_if_missing(user_id=uid, role_name=role)
            ids.append(uid)
        return SessionsCtx(client, *ids, NEW)

    ctx = client.portal.call(create_accounts)
    old = login(client, "alice", NEW)
    admin = login(client, "bob", NEW)

    async def enroll():
        service = mfa_service.get_mfa_service()
        await service.initialize()
        assert await service.enable_mfa(ctx.alice_id, secret, [backup])

    client.portal.call(enroll)
    assert _reset(ctx, bearer(admin)).status_code == 200
    assert client.get(PROFILE, headers=bearer(old)).status_code == 401
    assert client.post("/api/v1/auth/refresh", json={"refresh_token": old["refresh_token"]}).status_code == 401
    assert client.get(PROFILE, headers=bearer(admin)).status_code == 200
    first = client.post("/api/v1/auth/login", data={"username": "alice", "password": TEMP})
    assert first.status_code == 202 and first.json()["mfa_required"]
    assert "reset_token" not in first.json()
    second = client.post(
        "/api/v1/auth/mfa/login",
        json={"session_token": first.json()["session_token"], "mfa_token": pyotp.TOTP(secret).now()},
    )
    assert second.status_code == 202
    assert second.json()["password_change_required"] is True
    assert "access_token" not in second.json()
    assert client.post(RESET, json={"token": second.json()["reset_token"], "new_password": NEW}).status_code == 200
    after = client.post("/api/v1/auth/login", data={"username": "alice", "password": NEW})
    assert after.status_code == 202 and after.json()["mfa_required"]
    assert (
        client.post(
            "/api/v1/auth/mfa/login",
            json={"session_token": after.json()["session_token"], "mfa_token": backup},
        ).status_code
        == 200
    )
