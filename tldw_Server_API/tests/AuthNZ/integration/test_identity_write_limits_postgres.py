"""TASK-15641 on PostgreSQL.

The limit tests are the SQLite module's, imported below and run here through this module's ``two_user_client``
(the counter's statements and the row lock of the identity-write guard differ per backend).
"""

from __future__ import annotations

import pyotp
import pytest

from tldw_Server_API.tests.AuthNZ_SQLite._sessions_http_fixtures import SessionsCtx, bearer, login
from tldw_Server_API.tests.AuthNZ_SQLite.test_identity_write_limits_sqlite import (  # noqa: F401 - collected here
    test_admin_email_change_to_an_address_in_use_answers_409,
    test_admin_profile_patch_to_an_address_in_use_answers_409,
    test_eleventh_mfa_code_is_refused_without_the_resource_governor,
    test_email_change_to_an_address_in_use_is_refused_on_every_route,
    test_sixth_wrong_password_on_change_password_is_refused,
    test_third_email_change_in_a_day_is_refused,
    test_wrong_passwords_count_across_the_profile_routes_and_change_password,
)

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

PASSWORD = "Kq7#vLm2$Zp9wRt"


@pytest.fixture
async def two_user_client(isolated_test_environment):
    """alice and bob, registered through the API on PostgreSQL."""
    client, _db_name = isolated_test_environment
    ids = {}
    for name in ("alice", "bob"):
        registered = client.post(
            "/api/v1/auth/register", json={"username": name, "email": f"{name}@example.com", "password": PASSWORD}
        )
        assert registered.status_code in (200, 201), registered.text
        ids[name] = client.get("/api/v1/users/me", headers=bearer(login(client, name, PASSWORD))).json()["id"]
    return SessionsCtx(client, ids["alice"], ids["bob"], PASSWORD)


async def test_mfa_disable_with_the_password_works_postgres(two_user_client):
    """MFA turned on through the API, then off with the password. The write must join the request's transaction:
    on a connection of its own it would wait for the row the request's identity-write guard holds."""
    ctx = two_user_client
    alice = bearer(login(ctx.client, "alice", ctx.password))
    secret = ctx.client.post("/api/v1/auth/mfa/setup", headers=alice).json()["secret"]
    enabled = ctx.client.post(
        "/api/v1/auth/mfa/verify", headers=alice, json={"token": pyotp.TOTP(secret).now(), "current_password": PASSWORD}
    )
    disabled = ctx.client.post("/api/v1/auth/mfa/disable", headers=alice, data={"password": PASSWORD})
    assert enabled.json()["message"] == "MFA has been enabled successfully", enabled.text
    assert (disabled.status_code, disabled.json()) == (200, {"message": "MFA has been disabled"}), disabled.text
