"""Password-reset claim, credential write and rollback on the request transaction."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

import pytest

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_db_transaction
from tldw_Server_API.app.core.AuthNZ import database
from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError
from tldw_Server_API.app.core.AuthNZ.jwt_service import get_jwt_service
from tldw_Server_API.app.core.AuthNZ.password_service import get_password_service
from tldw_Server_API.app.services.auth_service import store_password_reset_token
from tldw_Server_API.tests.AuthNZ_SQLite.test_password_reset_sqlite import NEW_PASSWORD, RESET

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]

_REPLAY = (400, {"detail": "This reset token has already been used"})
_SUCCESS = (200, {"message": "Password has been reset successfully"})
_STATE = """
    SELECT r.used_at, u.password_hash FROM password_reset_tokens AS r
    JOIN users AS u ON u.id = r.user_id WHERE r.user_id = $1
    ORDER BY r.id DESC LIMIT 1
"""


async def _issue_legacy_link(user_id: int) -> str:
    """Exercise a valid signed link stored with a non-primary hash candidate."""
    jwt = get_jwt_service()
    token = jwt.create_password_reset_token(user_id=user_id, email="alice@example.com", expires_in_hours=1)
    hashes = jwt.hash_password_reset_token_candidates(token)
    assert hashes[0] != hashes[-1]
    async with (await database.get_db_pool()).transaction() as conn:
        await store_password_reset_token(
            conn,
            user_id=user_id,
            token_hash=hashes[-1],
            expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
            ip_address="127.0.0.1",
        )
    return token


async def _state(user_id: int) -> tuple[object, str]:
    row = await (await database.get_db_pool()).fetchone(_STATE, user_id)
    return row["used_at"], row["password_hash"]


def _redeem(client, token: str, password: str):
    response = client.post(RESET, json={"token": token, "new_password": password})
    return response.status_code, response.json()


async def test_two_reset_requests_commit_only_the_winning_password(two_user_client, monkeypatch):
    """Start both handlers before either can start its real request transaction.

    On SQLite, BEGIN IMMEDIATE serializes the two requests, so the loser stops at the early
    used_at check and never contends for the conditional claim. The claim race itself is pinned
    on both backends by test_a_reset_token_read_unused_by_two_redemptions_is_applied_once
    (AuthNZ_SQLite/test_account_lock_schema_sqlite.py) and
    test_two_redemptions_of_one_reset_token_at_once_apply_once_pg (AuthNZ/integration).
    """
    client, user_id = two_user_client.client, two_user_client.alice_id
    token = client.portal.call(_issue_legacy_link, user_id)
    barrier = asyncio.Barrier(2)
    arrivals = []

    async def simultaneous_transactions():
        arrivals.append(await asyncio.wait_for(barrier.wait(), timeout=10))
        async with asynccontextmanager(get_db_transaction)() as connection:
            yield connection

    passwords = (NEW_PASSWORD, "Second-Str0ng-Pass!2026")
    with monkeypatch.context() as patch:
        patch.setitem(client.app.dependency_overrides, get_db_transaction, simultaneous_transactions)
        results = await asyncio.gather(*(asyncio.to_thread(_redeem, client, token, password) for password in passwords))

    assert sorted(arrivals) == [0, 1]
    assert sorted(results) == [_SUCCESS, _REPLAY]
    spent, stored = client.portal.call(_state, user_id)
    assert spent is not None
    for password, result in zip(passwords, results, strict=True):
        assert get_password_service().verify_password(password, stored)[0] is (result == _SUCCESS)


async def test_credential_write_failure_rolls_back_claim_then_allows_one_retry(two_user_client, monkeypatch):
    """Observe the spent token and unchanged password together before aborting the credential write."""
    client, user_id = two_user_client.client, two_user_client.alice_id
    token = client.portal.call(_issue_legacy_link, user_id)
    before = client.portal.call(_state, user_id)
    assert before[0] is None
    postgres = client.portal.call(database.is_postgres_backend)
    driver = database._GuardedAsyncpgConnection if postgres else database._GuardedSQLiteConnection
    execute = driver.execute
    observed = []

    async def fail_password_write(conn, query, *args, **kwargs):
        if "UPDATE USERS SET PASSWORD_HASH" in " ".join(query.upper().split()):
            if postgres:
                row = await conn.fetchrow(_STATE, user_id)
            else:
                cursor = await execute(conn, _STATE, user_id)
                row = await cursor.fetchone()
            observed.append((row["used_at"] is not None, row["password_hash"] == before[1]))
            raise DatabaseError("simulated credential write failure")
        return await execute(conn, query, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(driver, "execute", fail_password_write)
        failed = _redeem(client, token, NEW_PASSWORD)
    assert failed == (500, {"detail": "Failed to reset password"})
    assert observed == [(True, True)]
    assert client.portal.call(_state, user_id) == before
    assert _redeem(client, token, NEW_PASSWORD) == _SUCCESS
    after = client.portal.call(_state, user_id)
    assert after[0] is not None and get_password_service().verify_password(NEW_PASSWORD, after[1])[0]
    assert _redeem(client, token, NEW_PASSWORD) == _REPLAY
    assert client.portal.call(_state, user_id) == after
