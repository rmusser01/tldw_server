"""The auth mail routes send their mail with no write lock held (TASK-15682, B1 and B2)."""

from __future__ import annotations

import pytest

from tldw_Server_API.app.api.v1.endpoints import auth
from tldw_Server_API.app.core.AuthNZ import account_lock
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.email_service import EmailService
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB
from tldw_Server_API.tests.AuthNZ_SQLite._account_lock_fixtures import lockable  # noqa: F401 - fixture
from tldw_Server_API.tests.AuthNZ_SQLite._second_connection_guard import holds_write_transaction
from tldw_Server_API.tests.AuthNZ_SQLite._sessions_http_fixtures import bearer, login

pytestmark = pytest.mark.asyncio

FORGOT = "/api/v1/auth/forgot-password"
FORGOT_ANSWER = {"message": "If the email exists, a reset link has been sent"}


async def _reset_tokens(user_id: int) -> int:
    return await (await get_db_pool()).fetchval(
        "SELECT COUNT(*) FROM password_reset_tokens WHERE user_id = ?", user_id
    )


async def test_forgot_password_mails_after_the_token_is_committed(
    two_user_client, lockable, monkeypatch  # noqa: F811 - lockable is a fixture
) -> None:
    """A reset mail that fails leaves the answer and the stored token; every mail leaves after the commit."""
    ctx = two_user_client
    smtp_down = [ConnectionError("smtp down")]
    reset_mails: list[tuple[bool, int]] = []

    async def reset_mail(self, **_kwargs) -> bool:
        if smtp_down:
            raise smtp_down.pop()
        held = holds_write_transaction()
        reset_mails.append((held, await _reset_tokens(ctx.alice_id)))
        return True

    unlock_mails: list[bool] = []

    async def unlock_mail(self, **_kwargs) -> bool:
        unlock_mails.append(holds_write_transaction())
        return True

    monkeypatch.setattr(EmailService, "send_password_reset_email", reset_mail)
    monkeypatch.setattr(EmailService, "send_account_locked_email", unlock_mail)

    failed = ctx.client.post(FORGOT, json={"email": "alice@example.com"})
    assert (failed.status_code, failed.json()) == (200, FORGOT_ANSWER)
    assert await _reset_tokens(ctx.alice_id) == 1
    sent = ctx.client.post(FORGOT, json={"email": "alice@example.com"})
    assert (sent.status_code, sent.json()) == (200, FORGOT_ANSWER)

    await account_lock.set_lock(ctx.bob_id)
    locked = ctx.client.post(FORGOT, json={"email": "bob@example.com"})
    assert (locked.status_code, locked.json()) == (200, FORGOT_ANSWER)
    assert await _reset_tokens(ctx.bob_id) == 0
    assert (reset_mails, unlock_mails) == ([(False, 2)], [False])


async def test_mail_routes_send_without_the_write_lock(
    two_user_client, lockable, monkeypatch  # noqa: F811 - lockable is a fixture
) -> None:
    """magic-link request, resend-verification and admin reauth request: each mail is sent with no lock held."""
    ctx = two_user_client
    pool = await get_db_pool()
    await UsersDB(pool).update_user(ctx.alice_id, is_verified=False)
    await AuthnzUsersRepo(pool).assign_role_if_missing(user_id=ctx.bob_id, role_name="admin")
    admin = bearer(login(ctx.client, "bob", ctx.password))
    held: dict[str, list[bool]] = {}

    def recorder(name: str):
        async def send(self, **_kwargs) -> bool:
            held.setdefault(name, []).append(holds_write_transaction())
            return True

        return send

    async def admitted(*_args, **_kwargs) -> tuple[bool, None]:
        return True, None

    # Verification mail needs a working rate limiter, which this app does not start.
    monkeypatch.setattr(auth, "_reserve_auth_rg_requests", admitted)

    mails = ("send_magic_link_email", "send_verification_email", "send_admin_reauth_email")
    for name in mails:
        monkeypatch.setattr(EmailService, name, recorder(name))

    link = ctx.client.post("/api/v1/auth/magic-link/request", json={"email": "alice@example.com"})
    verification = ctx.client.post("/api/v1/auth/resend-verification", json={"email": "alice@example.com"})
    reauth = ctx.client.post("/api/v1/auth/admin/reauth/request", headers=admin)

    assert (link.status_code, link.json()) == (
        200,
        {"message": "If the account exists, a sign-in link has been sent", "details": None},
    )
    assert (verification.status_code, verification.json()) == (
        200,
        {"message": "If the account exists and needs verification, an email has been sent"},
    )
    assert (reauth.status_code, reauth.json()) == (200, {"message": "Admin reauthentication link sent", "details": None})
    assert held == {name: [False] for name in mails}
