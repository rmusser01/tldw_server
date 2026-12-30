"""Administrative reset, restricted password replacement and the ordinary sign-in path."""

import json
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.AuthNZ import token_blacklist
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.tests.AuthNZ_SQLite import _account_lock_fixtures, test_account_lock_admin_sqlite
from tldw_Server_API.tests.AuthNZ_SQLite._sessions_http_fixtures import SessionsCtx, bearer, login

admin_client = test_account_lock_admin_sqlite.admin_client
lockable = _account_lock_fixtures.lockable
pytestmark = pytest.mark.asyncio
PROFILE = "/api/v1/users/me/profile"
RESET = "/api/v1/auth/reset-password"
TEMP = "Fixture-A7!temp-change"
TEMP_SECOND = "Fixture-B9!temp-second"
NEW = "Fixture-K8!replacement"


def _reset(ctx: SessionsCtx, headers: dict, force: bool = True, temporary_password: str = TEMP):
    return ctx.client.post(
        f"/api/v1/admin/users/{ctx.alice_id}/reset-password",
        headers=headers,
        json={
            "reason": "owner requested help",
            "admin_password": ctx.password,
            "temporary_password": temporary_password,
            "force_password_change": force,
        },
    )


def _change_only(ctx: SessionsCtx, password: str = TEMP) -> str:
    response = ctx.client.post("/api/v1/auth/login", data={"username": "alice", "password": password})
    assert response.status_code == 202
    body = response.json()
    assert body["password_change_required"] is True
    assert not {"access_token", "refresh_token"}.intersection(body)
    assert response.headers["cache-control"] == "no-store"
    return body["reset_token"]


async def _metadata(ctx: SessionsCtx) -> dict:
    pool = await get_db_pool()
    return json.loads(await pool.fetchval("SELECT metadata FROM users WHERE id = ?", ctx.alice_id) or "{}")


@pytest.mark.parametrize("force", [True, False])
async def test_reset_signs_out_target_only_and_honors_flag(admin_client, force):
    ctx = admin_client
    before = [login(ctx.client, "alice", ctx.password) for _ in range(2)]
    admin = login(ctx.client, "bob", ctx.password)
    reset = _reset(ctx, bearer(admin), force)
    assert reset.status_code == 200, reset.text
    assert reset.json()["force_password_change"] is force
    for tokens in before:
        assert ctx.client.get(PROFILE, headers=bearer(tokens)).status_code == 401
        assert (
            ctx.client.post("/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]}).status_code == 401
        )
    assert ctx.client.get(PROFILE, headers=bearer(admin)).status_code == 200
    assert ctx.client.post("/api/v1/auth/refresh", json={"refresh_token": admin["refresh_token"]}).status_code == 200
    if force:
        _change_only(ctx)
    else:
        assert login(ctx.client, "alice", TEMP)["access_token"]


async def test_durable_challenge_clears_only_on_distinct_successful_replacement(admin_client):
    ctx = admin_client
    assert _reset(ctx, bearer(login(ctx.client, "bob", ctx.password))).status_code == 200
    first, second = _change_only(ctx), _change_only(ctx)
    assert ctx.client.get(PROFILE, headers={"Authorization": f"Bearer {first}"}).status_code == 401
    for invalid in (TEMP, "all-lowercase"):
        assert ctx.client.post(RESET, json={"token": first, "new_password": invalid}).status_code == 400
    assert (await _metadata(ctx))["force_password_change"] is True
    assert ctx.client.post(RESET, json={"token": first, "new_password": NEW}).status_code == 200
    for spent in (first, second):
        assert ctx.client.post(RESET, json={"token": spent, "new_password": TEMP}).status_code == 400
    metadata = await _metadata(ctx)
    assert not metadata.get("force_password_change")
    assert metadata["password_reset_at"]
    assert ctx.client.get(PROFILE, headers=bearer(login(ctx.client, "alice", NEW))).status_code == 200


async def test_email_recovery_clears_an_outstanding_requirement(admin_client, lockable):
    ctx = admin_client
    assert _reset(ctx, bearer(login(ctx.client, "bob", ctx.password))).status_code == 200
    ctx.client.post("/api/v1/auth/forgot-password", json={"email": "alice@example.com"})
    token = _account_lock_fixtures.unlock_token_from(lockable, "alice@example.com")
    assert ctx.client.post(RESET, json={"token": token, "new_password": NEW}).status_code == 200
    assert not (await _metadata(ctx)).get("force_password_change")
    assert login(ctx.client, "alice", NEW)["access_token"]


async def test_failed_revocation_rolls_back_before_retry(admin_client, monkeypatch):
    ctx = admin_client
    admin = bearer(login(ctx.client, "bob", ctx.password))
    old = login(ctx.client, "alice", ctx.password)
    previous = await _metadata(ctx)
    with monkeypatch.context() as patch:
        patch.setattr(
            token_blacklist.get_token_blacklist(), "revoke_all_user_tokens", AsyncMock(side_effect=RuntimeError)
        )
        assert _reset(ctx, admin).status_code == 500
    assert await _metadata(ctx) == previous
    assert ctx.client.get(PROFILE, headers=bearer(old)).status_code == 200
    assert login(ctx.client, "alice", ctx.password)["access_token"]
    assert _reset(ctx, admin).status_code == 200
    _change_only(ctx)


async def test_fresh_connection_and_repeated_reset_reject_the_prior_challenge(admin_client):
    from tldw_Server_API.app.core.AuthNZ.database import reset_db_pool

    ctx = admin_client
    admin = bearer(login(ctx.client, "bob", ctx.password))
    assert _reset(ctx, admin).status_code == 200
    await reset_db_pool()
    prior = _change_only(ctx)
    assert _reset(ctx, admin, temporary_password=TEMP_SECOND).status_code == 200
    assert ctx.client.post(RESET, json={"token": prior, "new_password": NEW}).status_code == 400
    assert (await _metadata(ctx))["force_password_change"] is True
    assert _change_only(ctx, password=TEMP_SECOND) != prior


async def test_rejected_admin_step_up_leaves_password_and_session_unchanged(admin_client):
    ctx = admin_client
    old = login(ctx.client, "alice", ctx.password)
    admin = bearer(login(ctx.client, "bob", ctx.password))
    response = ctx.client.post(
        f"/api/v1/admin/users/{ctx.alice_id}/reset-password",
        headers=admin,
        json={"reason": "owner requested help", "temporary_password": TEMP},
    )
    assert response.status_code == 400
    assert not (await _metadata(ctx)).get("force_password_change")
    assert ctx.client.get(PROFILE, headers=bearer(old)).status_code == 200
    assert login(ctx.client, "alice", ctx.password)["access_token"]


async def test_password_replacement_invalidates_pending_mfa_completion(admin_client, monkeypatch):
    import pyotp

    from tldw_Server_API.tests.AuthNZ_SQLite._account_lock_fixtures import enable_mfa_for

    ctx = admin_client
    assert _reset(ctx, bearer(login(ctx.client, "bob", ctx.password))).status_code == 200
    secret = await enable_mfa_for(ctx.alice_id, monkeypatch)
    challenges = [
        ctx.client.post("/api/v1/auth/login", data={"username": "alice", "password": TEMP}).json()["session_token"]
        for _ in range(2)
    ]
    first = ctx.client.post(
        "/api/v1/auth/mfa/login", json={"session_token": challenges[0], "mfa_token": pyotp.TOTP(secret).now()}
    )
    assert first.status_code == 202
    assert ctx.client.post(RESET, json={"token": first.json()["reset_token"], "new_password": NEW}).status_code == 200
    late = ctx.client.post(
        "/api/v1/auth/mfa/login", json={"session_token": challenges[1], "mfa_token": pyotp.TOTP(secret).now()}
    )
    assert late.status_code == 400


async def test_session_insert_checks_requirement_even_without_a_password_login(admin_client):
    import time
    from types import SimpleNamespace

    from tldw_Server_API.app.core.AuthNZ.account_lock_errors import StaleCredentialError
    from tldw_Server_API.tests.AuthNZ_SQLite.test_account_lock_schema_sqlite import _capped_session

    ctx = admin_client
    assert _reset(ctx, bearer(login(ctx.client, "bob", ctx.password))).status_code == 200
    account = SimpleNamespace(pool=await get_db_pool(), user_id=ctx.alice_id)
    with pytest.raises(StaleCredentialError):
        await _capped_session(account, "blocked", checked_at=int(time.time()) + 1)


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        (None, None),
        ("{}", None),
        ('{"force_password_change":false}', None),
        (json.loads('{"force_password_change":true}'), "legacy"),
        ('{"force_password_change":true,"password_reset_at":"event"}', "event"),
    ],
)
async def test_requirement_accepts_native_and_serialized_user_metadata(stored, expected):
    from tldw_Server_API.app.core.AuthNZ.password_change import required_change_id

    assert required_change_id(stored) == expected


async def test_magic_link_refused_without_consuming_while_password_change_required(admin_client):
    from tldw_Server_API.app.core.AuthNZ.jwt_service import get_jwt_service

    ctx = admin_client
    assert _reset(ctx, bearer(login(ctx.client, "bob", ctx.password))).status_code == 200
    link = get_jwt_service().create_magic_link_token(
        email="alice@example.com", user_id=ctx.alice_id, expires_in_minutes=5
    )
    blocked = ctx.client.post("/api/v1/auth/magic-link/verify", json={"token": link})
    assert blocked.status_code == 401
    reset_token = _change_only(ctx)
    assert ctx.client.post(RESET, json={"token": reset_token, "new_password": NEW}).status_code == 200
    allowed = ctx.client.post("/api/v1/auth/magic-link/verify", json={"token": link})
    assert allowed.status_code == 200, allowed.text
    assert allowed.json()["access_token"]


async def test_change_password_via_api_key_clears_forced_reset_and_invalidates_challenges(admin_client):
    from tldw_Server_API.app.core.AuthNZ.api_key_manager import get_api_key_manager

    ctx = admin_client
    mgr = await get_api_key_manager()
    created = await mgr.create_api_key(user_id=ctx.alice_id, name="surviving-key")
    api_headers = {"X-API-KEY": created["key"]}

    assert _reset(ctx, bearer(login(ctx.client, "bob", ctx.password))).status_code == 200
    prior = _change_only(ctx)

    same = ctx.client.post(
        "/api/v1/users/change-password",
        headers=api_headers,
        json={"current_password": TEMP, "new_password": TEMP},
    )
    assert same.status_code in (400, 422)
    assert (await _metadata(ctx))["force_password_change"] is True

    changed = ctx.client.post(
        "/api/v1/users/change-password",
        headers=api_headers,
        json={"current_password": TEMP, "new_password": NEW},
    )
    assert changed.status_code == 200, changed.text
    assert not (await _metadata(ctx)).get("force_password_change")
    assert ctx.client.post(RESET, json={"token": prior, "new_password": NEW}).status_code == 400
    assert login(ctx.client, "alice", NEW)["access_token"]


async def test_magic_link_racing_admin_reset_returns_401_not_500(admin_client, monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import auth as auth_endpoints
    from tldw_Server_API.app.core.AuthNZ.jwt_service import get_jwt_service

    ctx = admin_client
    link = get_jwt_service().create_magic_link_token(
        email="alice@example.com", user_id=ctx.alice_id, expires_in_minutes=5
    )
    real_consume = auth_endpoints._auth_service.consume_magic_link

    async def _consume_then_admin_reset(db, *args, **kwargs):
        claimed = await real_consume(db, *args, **kwargs)
        meta = json.dumps({"force_password_change": True, "password_reset_at": "2026-12-30T00:00:00+00:00"})
        await db.execute("UPDATE users SET metadata = ? WHERE id = ?", (meta, ctx.alice_id))
        return claimed

    monkeypatch.setattr(auth_endpoints._auth_service, "consume_magic_link", _consume_then_admin_reset)
    response = ctx.client.post("/api/v1/auth/magic-link/verify", json={"token": link})
    assert response.status_code == 401
    assert response.json()["detail"] == "Password change required before sign-in"


async def test_take_back_clears_forced_password_change_and_signs_owner_in(admin_client, lockable):
    from tldw_Server_API.app.core.AuthNZ.account_lock import UNLOCK_PURPOSE
    from tldw_Server_API.app.core.AuthNZ.jwt_service import get_jwt_service

    ctx = admin_client
    alice = bearer(login(ctx.client, "alice", ctx.password))
    moved = ctx.client.put(
        "/api/v1/users/me",
        headers=alice,
        json={"email": "moved@example.com", "current_password": ctx.password},
    )
    assert moved.status_code == 200, moved.text
    admin = bearer(login(ctx.client, "bob", ctx.password))
    assert _reset(ctx, admin).status_code == 200
    assert (await _metadata(ctx))["force_password_change"] is True

    take_back_link = get_jwt_service().create_magic_link_token(
        email="alice@example.com",
        user_id=ctx.alice_id,
        expires_in_minutes=5,
        additional_claims={"purpose": UNLOCK_PURPOSE, "restore_email": True},
    )
    redeemed = ctx.client.post("/api/v1/auth/magic-link/verify", json={"token": take_back_link})
    assert redeemed.status_code == 200, redeemed.text
    assert redeemed.json()["access_token"]
    assert not (await _metadata(ctx)).get("force_password_change")
    pool = await get_db_pool()
    assert await pool.fetchval("SELECT email FROM users WHERE id = ?", ctx.alice_id) == "alice@example.com"
