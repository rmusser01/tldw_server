"""Each TOTP code signs in once, over HTTP (F4).

Everything goes through the API and nothing reads the database, so the PostgreSQL module imports these tests.
"""

from __future__ import annotations

import time

import pyotp
import pytest

from tldw_Server_API.app.core.AuthNZ import mfa_service as mfa_module
from tldw_Server_API.app.core.AuthNZ.jwt_service import get_jwt_service
from tldw_Server_API.tests.AuthNZ_SQLite._sessions_http_fixtures import bearer, login

pytestmark = pytest.mark.asyncio


def _turn_mfa_on(ctx) -> tuple[str, str, list[str]]:
    """Turn MFA on for alice: (the secret, the code that turned it on, the backup codes)."""
    alice = bearer(login(ctx.client, "alice", ctx.password))
    setup = ctx.client.post("/api/v1/auth/mfa/setup", headers=alice)
    assert setup.status_code == 200, setup.text
    secret = setup.json()["secret"]
    enrol = pyotp.TOTP(secret).now()
    response = ctx.client.post(
        "/api/v1/auth/mfa/verify", headers=alice, json={"token": enrol, "current_password": ctx.password}
    )
    assert response.status_code == 200, response.text
    return secret, enrol, response.json()["backup_codes"]


def _challenge(ctx) -> str:
    """The password step of a sign-in for alice: its MFA session token."""
    response = ctx.client.post("/api/v1/auth/login", data={"username": "alice", "password": ctx.password})
    assert response.status_code == 202, response.text
    return response.json()["session_token"]


def _complete(ctx, token: str, code: str):
    return ctx.client.post("/api/v1/auth/mfa/login", json={"session_token": token, "mfa_token": code})


async def test_a_totp_code_signs_in_once(two_user_client, monkeypatch):
    monkeypatch.setattr(mfa_module, "_mfa_service", None)  # dev's singleton can hold an earlier test's pool
    ctx = two_user_client
    secret, _enrol, backup = _turn_mfa_on(ctx)
    code = pyotp.TOTP(secret).at(int(time.time()) + 30)  # a later step than the turn-on code's, inside the window

    first = _complete(ctx, _challenge(ctx), code)
    assert first.status_code == 200 and first.json()["access_token"], first.text
    again = _complete(ctx, _challenge(ctx), code)
    assert (again.status_code, again.json()) == (401, {"detail": "Invalid MFA token"})

    link = get_jwt_service().create_magic_link_token(
        email="alice@example.com", user_id=ctx.alice_id, expires_in_minutes=5
    )
    reused = ctx.client.post("/api/v1/auth/magic-link/verify", json={"token": link, "mfa_token": code})
    assert (reused.status_code, reused.json()["detail"]["code"]) == (401, "mfa_invalid"), reused.text
    rescued = ctx.client.post("/api/v1/auth/magic-link/verify", json={"token": link, "mfa_token": backup[0]})
    assert rescued.status_code == 200 and rescued.json()["access_token"], rescued.text  # the refusal left it unspent


async def test_the_code_that_turned_mfa_on_does_not_sign_in(two_user_client, monkeypatch):
    monkeypatch.setattr(mfa_module, "_mfa_service", None)
    ctx = two_user_client
    secret, enrol, _ = _turn_mfa_on(ctx)
    token = _challenge(ctx)

    refused = _complete(ctx, token, enrol)
    assert (refused.status_code, refused.json()) == (401, {"detail": "Invalid MFA token"})
    signed_in = _complete(ctx, token, pyotp.TOTP(secret).at(int(time.time()) + 30))
    assert signed_in.status_code == 200 and signed_in.json()["access_token"], signed_in.text  # the challenge survives
