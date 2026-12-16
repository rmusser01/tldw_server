"""Mounted account operations should make progress while an Argon2 call is pending."""

import asyncio
import threading

import pytest
from argon2 import PasswordHasher

from tldw_Server_API.app.core.AuthNZ import account_lock
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.password_service import PasswordService, fetch_password_hash
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.services import admin_users_service
from tldw_Server_API.tests.AuthNZ_SQLite._account_lock_fixtures import (
    lockable,  # noqa: F401 - the test mailbox captures reset messages
    unlock_token_from,
)
from tldw_Server_API.tests.AuthNZ_SQLite._sessions_http_fixtures import bearer, login

pytestmark = pytest.mark.asyncio
_NEW_VALUE = "New-Tidal-Quartz-59!"


def _watch_hashing(ctx, monkeypatch):
    """Only the request loop can release the controlled hash or verification."""
    loop = ctx.client.portal.call(asyncio.get_running_loop)
    observations = []

    def watch(operation):
        def controlled(*args, **kwargs):
            heartbeat = threading.Event()
            loop.call_soon_threadsafe(heartbeat.set)
            observations.append((operation.__name__, heartbeat.wait(timeout=1)))
            return operation(*args, **kwargs)

        return controlled

    for name in ("verify_password", "hash_password"):
        monkeypatch.setattr(PasswordService, name, watch(getattr(PasswordService, name)))
    return observations


async def test_sign_in_rehash_keeps_the_request_loop_responsive(two_user_client, monkeypatch):
    ctx = two_user_client
    pool = await get_db_pool()
    service = PasswordService()
    # A valid older Argon2 encoding with a different digest length.
    old = await asyncio.to_thread(PasswordHasher(hash_len=24).hash, ctx.password)
    async with pool.transaction() as db:
        await service.set_password(ctx.bob_id, old, db, is_postgres=False)

    calls = _watch_hashing(ctx, monkeypatch)
    login(ctx.client, "bob", ctx.password)
    async with pool.transaction() as db:
        current = await fetch_password_hash(db, ctx.bob_id, is_postgres=False)
    assert current and not service.hasher.check_needs_rehash(current)
    assert calls == [("verify_password", True), ("hash_password", True)]


async def test_reset_keeps_the_request_loop_responsive(two_user_client, lockable, monkeypatch):
    ctx = two_user_client
    assert ctx.client.post("/api/v1/auth/forgot-password", json={"email": "bob@example.com"}).status_code == 200
    token = unlock_token_from(lockable, "bob@example.com")
    calls = _watch_hashing(ctx, monkeypatch)
    response = ctx.client.post(
        "/api/v1/auth/reset-password", json={"token": token, "new_password": _NEW_VALUE}
    )
    assert response.status_code == 200
    assert calls == [("hash_password", True)]


async def test_password_change_keeps_one_guarded_writer_and_a_responsive_loop(two_user_client, monkeypatch):
    ctx = two_user_client
    headers = bearer(login(ctx.client, "bob", ctx.password))
    calls = _watch_hashing(ctx, monkeypatch)
    guarded = []
    original_guard = account_lock.assert_identity_write_allowed
    original_set = PasswordService.set_password

    async def guard(db, *args, **kwargs):
        await original_guard(db, *args, **kwargs)
        guarded.append(db)

    async def save(self, user_id, digest, db, **kwargs):
        assert guarded == [db]
        assert db.in_transaction
        return await original_set(self, user_id, digest, db, **kwargs)

    monkeypatch.setattr(account_lock, "assert_identity_write_allowed", guard)
    monkeypatch.setattr(PasswordService, "set_password", save)
    response = ctx.client.post(
        "/api/v1/users/change-password",
        headers=headers,
        json={"current_password": ctx.password, "new_password": _NEW_VALUE},
    )
    assert response.status_code == 200
    assert calls == [("verify_password", True), ("hash_password", True)]


@pytest.mark.parametrize("issuance", ["temporary", "tenant"])
async def test_admin_issuance_keeps_the_request_loop_responsive(two_user_client, monkeypatch, issuance):
    ctx = two_user_client
    await AuthnzUsersRepo(await get_db_pool()).assign_role_if_missing(user_id=ctx.bob_id, role_name="admin")
    headers = bearer(login(ctx.client, "bob", ctx.password))
    calls = _watch_hashing(ctx, monkeypatch)
    if issuance == "tenant":
        url = "/api/v1/admin/provisioning/tenants"
        data = {
            "username": "testowner",
            "email": "testowner@example.com",
            "password": _NEW_VALUE,
            "org_name": "Test Org",
        }
        expected = [("hash_password", True)]
    else:
        url = f"/api/v1/admin/users/{ctx.alice_id}/reset-password"
        data = {
            "reason": "Support request for test",
            "admin_password": ctx.password,
            "temporary_password": _NEW_VALUE,
        }
        expected = [("verify_password", True), ("hash_password", True)]
    assert ctx.client.post(url, headers=headers, json=data).status_code == 200
    assert calls == expected


async def test_admin_reset_rolls_back_after_audit_failure(two_user_client, monkeypatch):
    ctx = two_user_client
    pool = await get_db_pool()
    await AuthnzUsersRepo(pool).assign_role_if_missing(user_id=ctx.bob_id, role_name="admin")
    headers = bearer(login(ctx.client, "bob", ctx.password))
    async with pool.transaction() as db:
        original = await fetch_password_hash(db, ctx.alice_id, is_postgres=False)

    audit_called = threading.Event()

    async def fail_audit(**kwargs):
        audit_called.set()
        raise RuntimeError("synthetic audit failure after the write")

    monkeypatch.setattr(admin_users_service, "_emit_admin_account_audit_event", fail_audit)
    response = ctx.client.post(
        f"/api/v1/admin/users/{ctx.alice_id}/reset-password",
        headers=headers,
        json={
            "reason": "Support request for test",
            "admin_password": ctx.password,
            "temporary_password": _NEW_VALUE,
        },
    )
    assert audit_called.is_set()
    assert response.status_code == 500
    async with pool.transaction() as db:
        stored = await fetch_password_hash(db, ctx.alice_id, is_postgres=False)
    assert stored == original
