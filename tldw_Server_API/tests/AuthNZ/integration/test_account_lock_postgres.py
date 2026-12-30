"""TASK-15679: the account-lock columns and the lock rule on PostgreSQL.

The state tests are the SQLite module's, imported below and run here against PostgreSQL through
this module's ``lock_db`` fixture (the versioned writer and the timestamp comparisons differ per backend).
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from types import SimpleNamespace

import asyncpg
import pytest

from tldw_Server_API.app.core.AuthNZ.account_lock import AccountSecurityLockedError
from tldw_Server_API.tests.AuthNZ.integration.test_admin_step_up_token_postgres import (  # noqa: F401 - fixture
    two_user_client,
)
from tldw_Server_API.tests.AuthNZ_SQLite._account_lock_fixtures import (  # noqa: F401 - lockable and take_back_stores_in_tmp are fixtures
    lock_user,
    lockable,
    take_back_stores_in_tmp,
    unlock_token_from,
    unlock_user,
)
from tldw_Server_API.tests.AuthNZ_SQLite._sessions_http_fixtures import bearer, login
from tldw_Server_API.tests.AuthNZ_SQLite.test_account_lock_api_keys_sqlite import (  # noqa: F401 - collected here
    test_a_key_write_checked_before_a_take_back_is_refused,
    test_an_administrator_cannot_give_a_locked_user_a_key,
    test_org_and_team_key_of_a_locked_owner_is_invalid,
)
from tldw_Server_API.tests.AuthNZ_SQLite.test_account_lock_endpoint_sqlite import (  # noqa: F401 - collected here
    test_lock_holds_when_mail_fails,
)
from tldw_Server_API.tests.AuthNZ_SQLite.test_account_lock_enforcement_sqlite import (  # noqa: F401 - collected here
    test_an_account_created_during_a_links_registration_is_not_signed_in,
    test_household_invite_answers_registration_refusals_as_register_does,
    test_impersonation_token_minted_before_a_take_back_completed_is_refused,
    test_registration_and_magic_link_refuse_an_address_another_account_just_released,
    test_virtual_key_minted_by_a_request_checked_before_a_take_back_is_refused,
)
from tldw_Server_API.tests.AuthNZ_SQLite.test_account_lock_schema_sqlite import (  # noqa: F401 - collected here
    OLD,
    OWNER_PASSWORD,
    test_a_locked_owners_queued_job_is_claimed_only_after_the_unlock,
    test_a_reset_token_read_unused_by_two_redemptions_is_applied_once,
    test_a_second_take_back_to_the_restored_address_still_replaces_the_password,
    test_a_take_back_cancelled_during_its_wait_stays_unlocked,
    test_address_in_use_is_refused_in_any_letter_case,
    test_blocked_owner_ids_lists_locked_and_deactivated_users,
    test_capped_insert_refuses_a_credential_checked_before_a_take_back,
    test_capped_insert_refuses_a_sign_in_that_read_the_account_while_the_take_backs_lock_crossed_a_second,
    test_clear_lock_on_an_unlocked_account_does_nothing,
    test_clear_lock_suspends_only_keys_created_in_the_last_seven_days,
    test_email_change_back_to_your_own_previous_address_is_allowed,
    test_email_change_to_an_address_another_account_just_released_is_refused,
    test_email_change_to_an_address_released_eight_days_ago_is_allowed,
    test_email_in_use_check_ignores_letter_case,
    test_lookup_failure_keeps_the_last_set_and_logs,
    test_mfa_enrolment_after_a_committed_take_back_is_refused_on_the_new_hash,
    test_off_the_loop_reads_run_in_the_refresh_thread_and_see_a_lock_set_just_before,
    test_on_the_event_loop_the_read_runs_in_a_background_thread,
    test_owner_blocked_reads_ids_given_as_int_or_digit_string,
    test_plain_unlock_keeps_mfa,
    test_plain_unlock_racing_a_take_back_of_a_locked_account_does_not_win,
    test_plain_unlock_that_wins_during_a_take_back_leaves_the_intruder_nothing,
    test_plain_unlock_valid_after_is_after_the_unlocks_own_second,
    test_previous_address_lookup_refuses_an_ambiguous_match,
    test_previous_address_lookup_uses_the_previous_email_index,
    test_recently_released_address_is_refused_in_any_letter_case,
    test_set_lock_is_first_writer_wins,
    test_sign_in_rehash_keeps_a_password_a_take_back_voided,
    test_sign_in_rehash_writes_while_the_hash_is_unchanged,
    test_sso_link_write_checked_before_a_take_back_is_refused_after_it,
    test_take_back_after_a_chain_of_email_changes_counts_from_the_first,
    test_take_back_clears_mfa,
    test_take_back_fails_closed_when_mfa_cannot_be_cleared,
    test_take_back_fails_closed_when_the_sso_links_cannot_be_dropped,
    test_take_back_is_refused_and_the_lock_kept_when_another_user_holds_the_address,
    test_take_back_is_refused_and_the_lock_kept_when_the_address_is_taken_while_it_runs,
    test_take_back_of_an_unlocked_account_leaves_nothing_made_while_it_ran,
    test_take_back_on_an_already_unlocked_account_still_suspends_keys_and_drops_new_sso_links,
    test_take_back_removes_sso_links_made_since_the_week_before_the_email_change_even_if_the_email_moved_again,
    test_take_back_removes_telegram_links_bound_since_its_window,
    test_take_back_restores_the_address_and_kills_the_password,
    test_take_back_that_cannot_restore_the_address_leaves_mfa_as_it_was,
    test_take_back_that_never_wins_its_compare_and_set_gives_up_with_the_account_locked,
    test_take_back_that_restores_nothing_is_refused_and_keeps_the_lock,
    test_take_back_whose_password_hash_fails_leaves_the_sso_links,
    test_two_unlocks_of_one_lock_only_one_wins,
    test_unlock_and_take_back_whose_session_rows_cannot_be_revoked_leave_the_account_locked,
    test_unlock_is_seen_after_the_next_read,
    test_unlock_returns_only_after_valid_after_has_begun_even_when_the_sleep_wakes_early,
    test_valid_after_is_strictly_later_than_the_lock_second_and_already_begun,
)
from tldw_Server_API.tests.AuthNZ_SQLite.test_take_back_sweep_sqlite import (  # noqa: F401 - collected here
    test_a_workspace_attached_from_a_link_follows_its_link,
    test_take_back_pauses_schedules_definitions_and_triggers,
    test_take_back_revokes_share_links_made_in_its_window,
    test_take_back_revokes_workspace_shares_made_in_its_window,
)

pytestmark = pytest.mark.integration


@pytest.fixture
async def lock_db(isolated_test_environment):
    """The owner (email ``OLD``, password ``OWNER_PASSWORD``) on PostgreSQL, and a way to age stored times."""
    from tldw_Server_API.app.core.AuthNZ.database import _convert_question_mark_to_dollar, get_db_pool
    from tldw_Server_API.app.core.AuthNZ.password_service import hash_password
    from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_authnz_core_tables_pg
    from tldw_Server_API.app.core.Utils.app_services import app_services
    from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import create_authnz_test_user
    from tldw_Server_API.tests.helpers.pg_env import get_pg_env

    _client, db_name = isolated_test_environment
    pool = await get_db_pool()
    # registered=False: another caller replaced the process pool while this fixture held it (TASK-15684).
    assert await ensure_authnz_core_tables_pg(pool), (
        f"core tables not ensured: pool.pool={pool.pool!r} pool._loop={getattr(pool, '_loop', None)!r} "
        f"running loop={asyncio.get_running_loop()!r} registered={app_services().db_pool is pool}"
    )
    user_id = await create_authnz_test_user(
        pool, username="owner", email=OLD, password_hash=hash_password(OWNER_PASSWORD)
    )

    async def connect() -> asyncpg.Connection:
        pg = get_pg_env()
        return await asyncpg.connect(
            host=pg.host, port=int(pg.port), user=pg.user, password=pg.password, database=db_name
        )

    async def age(table: str, column: str, row_id: int, delta: timedelta) -> None:
        """Move a stored time back by ``delta``, outside the AuthNZ write guard, as time passing would."""
        conn = await connect()
        try:
            await conn.execute(
                f"UPDATE {table} SET {column} = {column} - $1::interval WHERE id = $2",  # nosec B608 - test constants
                delta,
                row_id,
            )
        finally:
            await conn.close()

    async def plan(sql: str, params: tuple) -> str:
        """The query plan of ``sql``, read on a raw connection: the pool's SQL guard refuses ``EXPLAIN``.

        Sequential scans are switched off, so the planner takes an index whenever one serves the query, whatever the
        table's size.
        """
        conn = await connect()
        try:
            async with conn.transaction():
                await conn.execute("SET LOCAL enable_seqscan = off")
                rows = await conn.fetch("EXPLAIN " + _convert_question_mark_to_dollar(sql, params), *params)
        finally:
            await conn.close()
        return "\n".join(row[0] for row in rows)

    return SimpleNamespace(pool=pool, user_id=user_id, backend="postgres", age=age, plan=plan, db_name=db_name)

FORGOT, RESET = "/api/v1/auth/forgot-password", "/api/v1/auth/reset-password"
NEW_PASSWORD = "N3w-Str0ng-Pass!2026"
TAKEN_BACK_PASSWORD = "Taken-Back-Pass-2026!"
_LOCK_COLUMNS = (("users", "security_locked_at"), ("users", "credentials_valid_after"), ("api_keys", "suspended_at"))


@pytest.mark.asyncio
async def test_lock_columns_exist_and_are_timestamptz_pg(isolated_test_environment) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_authnz_core_tables_pg

    pool = await get_db_pool()
    assert await ensure_authnz_core_tables_pg(pool)
    for table, column in _LOCK_COLUMNS:
        row = await pool.fetchrow(
            "SELECT data_type, is_nullable, column_default FROM information_schema.columns "
            "WHERE table_schema = 'public' AND table_name = $1 AND column_name = $2",
            table,
            column,
        )
        assert row is not None, (table, column)
        assert (row["data_type"], row["is_nullable"], row["column_default"]) == (
            "timestamp with time zone",
            "YES",
            None,
        )


@pytest.mark.asyncio
async def test_raw_update_of_lock_columns_passes_the_users_write_guard_pg(isolated_test_environment) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_authnz_core_tables_pg
    from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import create_authnz_test_user

    pool = await get_db_pool()
    assert await ensure_authnz_core_tables_pg(pool)
    user_id = await create_authnz_test_user(pool, username="locktest", email="locktest@example.com")
    await pool.execute("UPDATE users SET security_locked_at = now() WHERE id = $1", user_id)
    await pool.execute("UPDATE users SET credentials_valid_after = now() WHERE id = $1", user_id)
    row = await pool.fetchrow("SELECT security_locked_at, credentials_valid_after FROM users WHERE id = $1", user_id)
    assert row["security_locked_at"] is not None
    assert row["credentials_valid_after"] is not None


# --- enforcement (Task 3) ------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mfa_challenge_started_before_an_unlock_is_refused_pg(isolated_test_environment, monkeypatch) -> None:
    """A challenge cached before the lock carries an ``issued_at`` older than the unlock's valid_after."""
    import pyotp

    from tldw_Server_API.app.core.AuthNZ import mfa_service as mfa_module
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.password_service import hash_password
    from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import create_authnz_test_user

    client, _db_name = isolated_test_environment
    monkeypatch.setenv("TOTP_ENCRYPTION_KEY", "")
    monkeypatch.setattr(mfa_module, "_mfa_service", None)  # a previous test's service holds its pool
    secret = pyotp.random_base32()

    async def _mfa_user() -> int:
        """The user and its TOTP, written on the app's loop (the pool is bound to it)."""
        user_id = await create_authnz_test_user(
            await get_db_pool(),
            username="mfa-owner",
            email="mfa-owner@example.com",
            password_hash=hash_password(OWNER_PASSWORD),
            is_verified=True,
        )
        mfa = mfa_module.get_mfa_service()
        await mfa.initialize()
        assert await mfa.enable_mfa(user_id, secret, ["backup-code-1"])
        return user_id

    user_id = client.portal.call(_mfa_user)
    challenge = client.post("/api/v1/auth/login", data={"username": "mfa-owner", "password": OWNER_PASSWORD})
    assert challenge.status_code == 202 and challenge.json()["mfa_required"] is True, challenge.text
    client.portal.call(lock_user, user_id)
    client.portal.call(unlock_user, user_id)

    response = client.post(
        "/api/v1/auth/mfa/login",
        json={"session_token": challenge.json()["session_token"], "mfa_token": pyotp.TOTP(secret).now()},
    )
    assert response.status_code == 400 and response.json()["detail"] == "MFA session expired or invalid"


@pytest.mark.asyncio
async def test_emailed_link_of_an_mfa_account_needs_the_code_pg(isolated_test_environment, monkeypatch) -> None:
    """The code step of an emailed link on PostgreSQL (TASK-15680): the strict status read, the spent check and
    the service built on the request's pool all run on asyncpg here."""
    import pyotp

    from tldw_Server_API.app.core.AuthNZ import mfa_service as mfa_module
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.jwt_service import get_jwt_service
    from tldw_Server_API.app.core.AuthNZ.password_service import hash_password
    from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import create_authnz_test_user

    client, _db_name = isolated_test_environment
    monkeypatch.setenv("TOTP_ENCRYPTION_KEY", "")
    monkeypatch.setattr(mfa_module, "_mfa_service", None)  # a previous test's service holds its pool
    secret = pyotp.random_base32()

    async def _mfa_user() -> int:
        """The user and its TOTP, written on the app's loop (the pool is bound to it)."""
        user_id = await create_authnz_test_user(
            await get_db_pool(),
            username="mfa-link",
            email="mfa-link@example.com",
            password_hash=hash_password(OWNER_PASSWORD),
            is_verified=True,
        )
        mfa = mfa_module.get_mfa_service()
        await mfa.initialize()
        assert await mfa.enable_mfa(user_id, secret, ["backup-code-1"])
        return user_id

    user_id = client.portal.call(_mfa_user)
    token = get_jwt_service().create_magic_link_token(
        email="mfa-link@example.com", user_id=user_id, expires_in_minutes=5
    )
    verify = "/api/v1/auth/magic-link/verify"
    no_code = client.post(verify, json={"token": token})
    wrong = client.post(verify, json={"token": token, "mfa_token": "000000"})
    signed_in = client.post(verify, json={"token": token, "mfa_token": pyotp.TOTP(secret).now()})
    reused = client.post(verify, json={"token": token, "mfa_token": pyotp.TOTP(secret).now()})
    assert (no_code.status_code, no_code.json()["detail"]["code"]) == (401, "mfa_required"), no_code.text
    assert (wrong.status_code, wrong.json()["detail"]["code"]) == (401, "mfa_invalid"), wrong.text
    assert signed_in.status_code == 200 and signed_in.json()["access_token"], signed_in.text
    assert (reused.status_code, reused.json()) == (400, {"detail": "Invalid magic link token"}), reused.text


@pytest.mark.asyncio
async def test_sign_in_waits_for_an_uncommitted_lock_and_is_refused_pg(lock_db) -> None:
    """Under READ COMMITTED a plain read would see no lock and insert the session; FOR SHARE waits for it."""
    from tldw_Server_API.app.core.AuthNZ.session_manager import get_session_manager
    from tldw_Server_API.tests.helpers.pg_env import get_pg_env

    pg = get_pg_env()
    locker = await asyncpg.connect(
        host=pg.host, port=int(pg.port), user=pg.user, password=pg.password, database=lock_db.db_name
    )
    sign_in = None
    try:
        lock_tx = locker.transaction()
        await lock_tx.start()
        await locker.execute("UPDATE users SET security_locked_at = now() WHERE id = $1", lock_db.user_id)
        manager = await get_session_manager()
        sign_in = asyncio.create_task(
            manager.create_session(user_id=lock_db.user_id, access_token="a", refresh_token="r")
        )
        await asyncio.sleep(0.3)
        assert not sign_in.done()
        await lock_tx.commit()
        with pytest.raises(AccountSecurityLockedError):
            await sign_in
    finally:
        if sign_in is not None:  # a failed assert above leaves it waiting on the uncommitted lock
            sign_in.cancel()
            await asyncio.gather(sign_in, return_exceptions=True)
        await locker.close()
    assert await lock_db.pool.fetchval("SELECT COUNT(*) FROM sessions WHERE user_id = $1", lock_db.user_id) == 0


async def _apps_db(lock_db) -> SimpleNamespace:
    """``lock_db`` on the pool of the running loop. Run on the app's loop (``client.portal.call``): its
    background pollers recreate a pool bound to another loop, which would close one in use."""
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool

    return SimpleNamespace(pool=await get_db_pool(), user_id=lock_db.user_id, backend="postgres")


@pytest.mark.asyncio
async def test_take_back_waits_for_an_in_flight_identity_write_and_then_overrides_it_pg(
    isolated_test_environment, lock_db
) -> None:
    """The intruder's email and password change passed its checks before the owner's take-back began; the
    newer address had unlocked first, so the account is not locked. A pool transaction plays that request."""
    from tldw_Server_API.app.core.AuthNZ.account_lock import assert_identity_write_allowed, clear_lock
    from tldw_Server_API.app.core.AuthNZ.password_service import PasswordService, hash_password
    from tldw_Server_API.app.core.DB_Management.user_profile_writes import update_user_email
    from tldw_Server_API.tests.AuthNZ_SQLite.test_account_lock_schema_sqlite import (
        NEW,
        _move_email,
        _password_verifies,
        _row,
    )

    client, _db_name = isolated_test_environment
    intruder_password = "Intruder-Pass-2026!"

    async def _race() -> tuple:
        db = await _apps_db(lock_db)
        await _move_email(db, NEW)  # OLD is the previous address for 7 days
        take_back = None
        try:
            async with db.pool.transaction() as request:
                await assert_identity_write_allowed(request, db.user_id, is_postgres=True)
                take_back = asyncio.create_task(clear_lock(db.user_id, take_back=OLD))
                await asyncio.sleep(0.5)
                waited = not take_back.done()
                await update_user_email(request, backend="postgres", user_id=db.user_id, email="third@example.com")
                await PasswordService().set_password(
                    db.user_id, hash_password(intruder_password), request, is_postgres=True
                )
            valid_after = await take_back
        finally:
            if take_back is not None:
                take_back.cancel()
                await asyncio.gather(take_back, return_exceptions=True)
        return await _row(db), await _password_verifies(db, intruder_password), waited, valid_after

    row, intruder_password_works, waited, valid_after = client.portal.call(_race)
    assert (row["email"], row["security_locked_at"]) == (OLD, None)
    assert intruder_password_works is False
    assert waited is True and valid_after is not None


@pytest.mark.asyncio
async def test_take_back_waits_for_an_in_flight_key_write_and_then_suspends_the_key_pg(
    isolated_test_environment, lock_db, monkeypatch
) -> None:
    """The owner's take-back begins while a key create holds the guard's row lock (TASK-16135). It waits for the
    key to commit and then suspends it; unguarded, it would finish first and the key would survive it."""
    from tldw_Server_API.app.core.AuthNZ.account_lock import clear_lock
    from tldw_Server_API.app.core.AuthNZ.api_key_manager import APIKeyManager
    from tldw_Server_API.app.core.AuthNZ.repos.api_keys_repo import AuthnzApiKeysRepo
    from tldw_Server_API.tests.AuthNZ_SQLite.test_account_lock_schema_sqlite import NEW, _move_email

    client, _db_name = isolated_test_environment
    real_insert = AuthnzApiKeysRepo.create_api_key_row

    async def _race() -> tuple:
        db = await _apps_db(lock_db)
        await _move_email(db, NEW)  # OLD is the previous address for 7 days
        state: dict = {}  # what the patched insert creates, for the finally and the return
        # Not the get_api_key_manager() singleton: it can hold another test's pool.
        manager = APIKeyManager(db_pool=db.pool)
        await manager.initialize()

        async def _take_back_during_the_write(self, *args, **kwargs):
            state["take_back"] = asyncio.create_task(clear_lock(db.user_id, take_back=OLD))
            state["waited"] = not (await asyncio.wait({state["take_back"]}, timeout=5))[0]
            return await real_insert(self, *args, **kwargs)

        monkeypatch.setattr(AuthnzApiKeysRepo, "create_api_key_row", _take_back_during_the_write)
        try:
            created = await manager.create_api_key(user_id=db.user_id, name="in-flight")
            valid_after = await state["take_back"]
        finally:
            if state.get("take_back") is not None:
                state["take_back"].cancel()
                await asyncio.gather(state["take_back"], return_exceptions=True)
        suspended_at = await db.pool.fetchval("SELECT suspended_at FROM api_keys WHERE id = $1", created["id"])
        return state["waited"], valid_after, suspended_at

    waited, valid_after, suspended_at = client.portal.call(_race)
    assert waited is True and valid_after is not None and suspended_at is not None


@pytest.mark.asyncio
async def test_take_back_waits_for_an_in_flight_mfa_enrolment_and_then_clears_it_pg(
    isolated_test_environment, lock_db
) -> None:
    """The intruder is turning MFA on (``/auth/mfa/verify`` holds the user's row and has passed its password
    check) when the owner's take-back begins. A pool transaction plays that request (TASK-15680)."""
    from datetime import datetime, timezone

    from tldw_Server_API.app.core.AuthNZ.account_lock import assert_identity_write_allowed, clear_lock
    from tldw_Server_API.app.core.AuthNZ.repos.mfa_repo import AuthnzMfaRepo
    from tldw_Server_API.tests.AuthNZ_SQLite.test_account_lock_schema_sqlite import NEW, _move_email, _row

    client, _db_name = isolated_test_environment

    async def _race() -> tuple:
        db = await _apps_db(lock_db)
        await _move_email(db, NEW)  # OLD is the previous address for 7 days
        take_back = None
        try:
            async with db.pool.transaction() as request:
                await assert_identity_write_allowed(request, db.user_id, is_postgres=True)
                take_back = asyncio.create_task(clear_lock(db.user_id, take_back=OLD))
                await asyncio.sleep(0.5)  # the take-back reaches its first write and waits for this row
                await AuthnzMfaRepo(db.pool).set_mfa_config(
                    user_id=db.user_id,
                    encrypted_secret="intruder",
                    backup_codes_json="[]",
                    updated_at=datetime.now(timezone.utc),
                    conn=request,
                )
            valid_after = await take_back
        finally:
            if take_back is not None:
                take_back.cancel()
                await asyncio.gather(take_back, return_exceptions=True)
        return await _row(db), valid_after

    row, valid_after = client.portal.call(_race)
    assert valid_after is not None
    # Had the take-back not waited, the enrolment would have committed after its clear and MFA would be on.
    assert (row["email"], bool(row["two_factor_enabled"]), row["totp_secret"]) == (OLD, False, None)


@pytest.mark.asyncio
async def test_identity_write_guard_lets_a_session_revoke_on_another_connection_through_pg(
    isolated_test_environment, lock_db
) -> None:
    """A session revoke on another connection while a request holds the guard's row lock. The blacklist rows'
    foreign key takes KEY SHARE on the users row, which FOR UPDATE would block until the request commits: the
    request would wait on itself. The password reset revoked this way until TASK-15682 moved it onto the
    request's connection; the guard must still let such a writer through."""
    from tldw_Server_API.app.core.AuthNZ.account_lock import assert_identity_write_allowed
    from tldw_Server_API.app.core.AuthNZ.token_blacklist import get_token_blacklist
    from tldw_Server_API.tests.AuthNZ_SQLite.test_account_lock_schema_sqlite import _live_session_count, _session

    client, _db_name = isolated_test_environment

    async def _reset_with_inline_revoke() -> tuple[int, int]:
        db = await _apps_db(lock_db)
        await _session(db, "before-the-reset")
        async with db.pool.transaction() as request:
            await assert_identity_write_allowed(request, db.user_id, is_postgres=True)
            await asyncio.wait_for(get_token_blacklist().revoke_all_user_tokens(db.user_id, "Password reset"), 5)
        blacklisted = await db.pool.fetchval("SELECT COUNT(*) FROM token_blacklist WHERE user_id = $1", db.user_id)
        return blacklisted, await _live_session_count(db)

    assert client.portal.call(_reset_with_inline_revoke) == (2, 0)


async def _pg_key(lock_db) -> tuple[dict, "APIKeyManager"]:
    from tldw_Server_API.app.core.AuthNZ.api_key_manager import APIKeyManager

    manager = APIKeyManager(lock_db.pool)
    await manager.initialize()
    return await manager.create_api_key(user_id=lock_db.user_id, name="pg-lock"), manager


async def test_key_lookup_carries_owner_state_pg(lock_db) -> None:
    from tldw_Server_API.app.core.AuthNZ.account_lock import set_lock
    from tldw_Server_API.app.core.AuthNZ.repos.api_keys_repo import AuthnzApiKeysRepo

    created, _manager = await _pg_key(lock_db)
    repo = AuthnzApiKeysRepo(db_pool=lock_db.pool)
    identifier = created["key"].removeprefix("tldw_").split(".")[0]
    first = await repo.fetch_active_by_key_id(identifier)
    by_hash_before = await repo.fetch_active_by_hash_candidates([first["key_hash"]])
    await set_lock(lock_db.user_id)
    by_id_after = await repo.fetch_active_by_key_id(identifier)
    by_hash_after = await repo.fetch_active_by_hash_candidates([first["key_hash"]])
    for before in (first, by_hash_before):
        assert before["owner_security_locked_at"] is None and before["owner_is_active"] is True
        assert before["suspended_at"] is None
    for after in (by_id_after, by_hash_after):
        assert after["owner_security_locked_at"] is not None


async def test_suspended_key_is_invalid_pg(lock_db) -> None:
    from tldw_Server_API.app.core.AuthNZ.account_lock import set_lock

    created, manager = await _pg_key(lock_db)
    info = await manager.validate_api_key(created["key"])
    assert info["user_id"] == lock_db.user_id
    assert "owner_is_active" not in info and "owner_security_locked_at" not in info
    await set_lock(lock_db.user_id)
    assert await manager.validate_api_key(created["key"]) is None
    await unlock_user(lock_db.user_id)
    assert await manager.validate_api_key(created["key"]) is None
    suspended = await lock_db.pool.fetchval("SELECT suspended_at FROM api_keys WHERE id = $1", int(created["id"]))
    assert suspended is not None


# --- unlock through the mailed link (Task 6), at the account_lock level -----------------------------


@pytest.fixture
def unlock_audit(monkeypatch) -> list[tuple]:
    """The ``(event type, metadata)`` of every account audit event ``redeem_unlock`` writes."""
    from tldw_Server_API.app.core.AuthNZ import account_lock

    written: list[tuple] = []

    async def _record(event_type, **kwargs) -> None:
        written.append((event_type.value, kwargs.get("metadata")))

    monkeypatch.setattr(account_lock, "write_account_audit", _record)
    return written


async def _pg_user(lock_db) -> dict:
    from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo

    return await AuthnzUsersRepo(lock_db.pool).get_user_by_id(lock_db.user_id)


def _unlock_claims(email: str, *, restores: bool) -> dict:
    """The claims of an unlock link as ``send_lock_mail`` mints them."""
    return {"email": email, "purpose": "account_unlock", "restore_email": restores}


async def _redeem(lock_db, claims: dict) -> bool:
    from tldw_Server_API.app.core.AuthNZ.account_lock import redeem_unlock

    return await redeem_unlock(await _pg_user(lock_db), claims, via="magic_link", ip_address=None, user_agent=None)


async def test_unlock_link_signs_in_with_one_session_and_clears_the_lock_pg(lock_db, unlock_audit) -> None:
    from tldw_Server_API.app.core.AuthNZ.account_lock import magic_link_email_allowed, magic_link_email_current
    from tldw_Server_API.app.core.AuthNZ.session_manager import get_session_manager
    from tldw_Server_API.tests.AuthNZ_SQLite.test_account_lock_schema_sqlite import _live_session_count, _session

    await _session(lock_db, "before-the-lock")
    await lock_user(lock_db.user_id)
    owner = _unlock_claims(OLD, restores=False)
    assert await magic_link_email_allowed(await _pg_user(lock_db), owner) is True
    assert await _redeem(lock_db, owner) is True
    await (await get_session_manager()).create_session(user_id=lock_db.user_id, access_token="a", refresh_token="r")
    row = await _pg_user(lock_db)
    assert row["security_locked_at"] is None and row["credentials_valid_after"] is not None
    assert await _live_session_count(lock_db) == 1
    assert await magic_link_email_current(lock_db.user_id, owner) is True
    assert unlock_audit == [
        ("auth.account.unlocked", {"via": "magic_link", "took_back_address": False, "mfa_turned_off": False})
    ]


async def test_link_to_previous_address_takes_the_account_back_pg(lock_db, unlock_audit) -> None:
    from tldw_Server_API.app.core.AuthNZ.account_lock import magic_link_email_allowed, magic_link_email_current
    from tldw_Server_API.tests.AuthNZ_SQLite.test_account_lock_schema_sqlite import NEW, _move_email, _password_verifies

    await _move_email(lock_db, NEW)
    await lock_user(lock_db.user_id)
    owner, intruder = _unlock_claims(OLD, restores=True), _unlock_claims(NEW, restores=False)
    locked = await _pg_user(lock_db)
    assert await magic_link_email_allowed(locked, owner) is True
    assert await magic_link_email_allowed(locked, intruder) is True
    assert await _redeem(lock_db, owner) is True
    row = await _pg_user(lock_db)
    assert (row["email"], row["previous_email"], row["security_locked_at"]) == (OLD, None, None)
    assert await _password_verifies(lock_db) is False
    assert await magic_link_email_allowed(row, intruder) is False  # the newer address's link is dead
    assert await magic_link_email_current(lock_db.user_id, owner) is True
    assert await magic_link_email_current(lock_db.user_id, intruder) is False
    (event, metadata), = unlock_audit
    assert event == "auth.account.unlocked" and metadata.pop("since")  # the window the sweep used
    swept_nothing = {"paused": {}, "paused_counts": {}, "removed": {}, "not_checked": []}  # nothing to pause
    assert metadata == {"via": "magic_link", "took_back_address": True, "mfa_turned_off": True, **swept_nothing}


async def test_take_back_after_the_newer_address_unlocked_first_leaves_the_intruder_nothing_pg(
    lock_db, unlock_audit
) -> None:
    from tldw_Server_API.app.core.AuthNZ.repos.api_keys_repo import AuthnzApiKeysRepo
    from tldw_Server_API.app.core.AuthNZ.session_manager import get_session_manager
    from tldw_Server_API.tests.AuthNZ_SQLite.test_account_lock_schema_sqlite import (
        NEW,
        _live_session_count,
        _move_email,
    )

    await _move_email(lock_db, NEW)
    recent, keys = await _pg_key(lock_db)  # made in the week before the lock: the unlock suspends it
    await lock_user(lock_db.user_id)
    assert await _redeem(lock_db, _unlock_claims(NEW, restores=False)) is True
    # The intruder signs in, makes a key and lifts the suspension of the recent one.
    await (await get_session_manager()).create_session(user_id=lock_db.user_id, access_token="a", refresh_token="r")
    created = await keys.create_api_key(user_id=lock_db.user_id, name="intruder")
    repo = AuthnzApiKeysRepo(db_pool=lock_db.pool)
    assert await repo.unsuspend_key_for_user(key_id=int(recent["id"]), user_id=lock_db.user_id) is True

    assert await _redeem(lock_db, _unlock_claims(OLD, restores=True)) is True
    assert (await _pg_user(lock_db))["email"] == OLD
    assert await _live_session_count(lock_db) == 0
    assert await keys.validate_api_key(created["key"]) is None
    assert await keys.validate_api_key(recent["key"]) is None
    assert [took_back["took_back_address"] for _event, took_back in unlock_audit] == [False, True]


@pytest.mark.parametrize("locked_again", [False, True], ids=["unlocked", "locked-again"])
async def test_take_back_link_wins_after_the_intruder_unlocked_and_reverted_the_email_pg(
    lock_db, unlock_audit, locked_again
) -> None:
    """The intruder unlocks first, changes the email back to the owner's address (the stored previous address
    is then the email too) and makes a key and an SSO link; the owner's take-back link still wins."""
    from tldw_Server_API.app.core.AuthNZ.session_manager import get_session_manager
    from tldw_Server_API.tests.AuthNZ_SQLite.test_account_lock_schema_sqlite import (
        NEW,
        _identity_links,
        _link_identity,
        _live_session_count,
        _move_email,
        _password_verifies,
    )

    await _move_email(lock_db, NEW)
    await lock_user(lock_db.user_id)
    assert await _redeem(lock_db, _unlock_claims(NEW, restores=False)) is True
    await (await get_session_manager()).create_session(user_id=lock_db.user_id, access_token="a", refresh_token="r")
    await _move_email(lock_db, OLD)  # inside 7 days, so previous_email stays OLD
    assert (await _pg_user(lock_db))["previous_email"] == OLD
    created, keys = await _pg_key(lock_db)
    await _link_identity(lock_db, "intruder")
    if locked_again:
        await lock_user(lock_db.user_id)

    assert await _redeem(lock_db, _unlock_claims(OLD, restores=True)) is True
    row = await _pg_user(lock_db)
    assert (row["email"], row["previous_email"], row["security_locked_at"]) == (OLD, None, None)
    assert await _password_verifies(lock_db) is False
    assert await _live_session_count(lock_db) == 0
    assert await keys.validate_api_key(created["key"]) is None
    assert await _identity_links(lock_db) == []
    assert [took_back["took_back_address"] for _event, took_back in unlock_audit] == [False, True]


async def test_list_users_carries_the_lock_pg(lock_db) -> None:
    from tldw_Server_API.app.core.AuthNZ.account_lock import set_lock
    from tldw_Server_API.app.core.AuthNZ.password_service import hash_password
    from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
    from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import create_authnz_test_user

    other_id = await create_authnz_test_user(
        lock_db.pool, username="other", email="other@example.com", password_hash=hash_password(OWNER_PASSWORD)
    )
    await set_lock(lock_db.user_id)
    users, total = await AuthnzUsersRepo(lock_db.pool).list_users(offset=0, limit=10)
    by_id = {u["id"]: u for u in users}
    assert total == 2
    assert by_id[lock_db.user_id]["security_locked_at"] is not None
    assert by_id[other_id]["security_locked_at"] is None


async def _app_owner(username: str, email: str) -> int:
    """A verified user with OWNER_PASSWORD on the app's pool, core tables ensured. Run with client.portal.call."""
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.password_service import hash_password
    from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_authnz_core_tables_pg
    from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import create_authnz_test_user

    pool = await get_db_pool()
    assert await ensure_authnz_core_tables_pg(pool)
    return await create_authnz_test_user(
        pool, username=username, email=email, password_hash=hash_password(OWNER_PASSWORD), is_verified=True
    )


async def _reset_token_used_at(user_id: int):
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool

    return await (await get_db_pool()).fetchval(
        "SELECT used_at FROM password_reset_tokens WHERE user_id = $1", user_id
    )


@pytest.mark.asyncio
async def test_reset_token_table_is_created_by_the_startup_ensure_pg(isolated_test_environment) -> None:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_authnz_core_tables_pg
    from tldw_Server_API.tests.helpers.pg_env import get_pg_env

    _client, db_name = isolated_test_environment
    pool = await get_db_pool()
    assert await ensure_authnz_core_tables_pg(pool)
    pg = get_pg_env()  # an install from before TASK-15678; the pool's write guard refuses DDL
    conn = await asyncpg.connect(host=pg.host, port=int(pg.port), user=pg.user, password=pg.password, database=db_name)
    try:
        await conn.execute("DROP TABLE IF EXISTS password_reset_tokens")
    finally:
        await conn.close()
    assert await ensure_authnz_core_tables_pg(pool)
    rows = await pool.fetch(
        "SELECT column_name, data_type FROM information_schema.columns "
        "WHERE table_schema = 'public' AND table_name = 'password_reset_tokens'"
    )
    tz = "timestamp with time zone"
    assert {r["column_name"]: r["data_type"] for r in rows} == {
        "id": "integer",
        "user_id": "integer",
        "token_hash": "text",
        "expires_at": tz,
        "used_at": tz,
        "ip_address": "text",
        "created_at": tz,
    }


@pytest.mark.asyncio
async def test_forgot_and_reset_password_work_on_postgres_pg(isolated_test_environment, lockable) -> None:
    client, _db_name = isolated_test_environment
    user_id = client.portal.call(_app_owner, "reset-pg", "reset-pg@example.com")
    forgot = client.post(FORGOT, json={"email": "reset-pg@example.com"})
    assert forgot.json() == {"message": "If the email exists, a reset link has been sent"}
    token = unlock_token_from(lockable, "reset-pg@example.com")
    reset = client.post(RESET, json={"token": token, "new_password": NEW_PASSWORD})
    assert reset.json() == {"message": "Password has been reset successfully"}
    assert login(client, "reset-pg", NEW_PASSWORD)["access_token"]
    assert client.portal.call(_reset_token_used_at, user_id) is not None


# --- reset-password's inline revoke and the guard-before-credential order (TASK-15681) ------------------


async def _stored_reset_token(user_id: int, email: str) -> str:
    """A reset token and its row, as forgot-password stores them (run with client.portal.call)."""
    from datetime import datetime

    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.jwt_service import get_jwt_service
    from tldw_Server_API.app.services.auth_service import store_password_reset_token

    jwt_service = get_jwt_service()
    token = jwt_service.create_password_reset_token(user_id=user_id, email=email, expires_in_hours=1)
    async with (await get_db_pool()).transaction() as conn:
        await store_password_reset_token(
            conn,
            user_id=user_id,
            token_hash=jwt_service.hash_password_reset_token(token),
            expires_at=datetime.utcnow() + timedelta(hours=1),
            ip_address="127.0.0.1",
        )
    return token


async def _stored_identity(user_id: int) -> tuple[str, str]:
    """The user's email and password hash, read on the app's pool (run with client.portal.call)."""
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool

    row = await (await get_db_pool()).fetchrow("SELECT email, password_hash FROM users WHERE id = $1", user_id)
    return row["email"], row["password_hash"]


def _verifies(password: str, password_hash: str) -> bool:
    from tldw_Server_API.app.core.AuthNZ.password_service import PasswordService

    return PasswordService().verify_password(password, password_hash)[0]


async def _until_blocked_by(watcher: asyncpg.Connection, blocker_pid: int, count: int = 1) -> None:
    """Return once ``count`` requests wait in the identity-write guard's ``FOR NO KEY UPDATE``.

    ``watcher`` is in autocommit: inside one transaction PostgreSQL keeps its first ``pg_stat_activity``
    snapshot. Only the guard's statement counts: a poller's advisory lock, or DDL on ``users`` waiting on the
    blocker's table lock, would end the wait before the request reached the guard. The first request waits on
    the blocker, and each later one waits on the request ahead of it (a tuple lock), so only the first lists
    the blocker: any waiter counts. ``datname`` keeps it to this test's database, because the Docker cluster is
    shared.
    """
    for _ in range(200):  # 10 s
        if await watcher.fetchval(
            "SELECT count(*) >= $2 FROM pg_stat_activity WHERE datname = current_database() AND pid <> $1 "
            "AND cardinality(pg_blocking_pids(pid)) > 0 AND query LIKE '%FOR NO KEY UPDATE%'",
            blocker_pid,
            count,
        ):
            return
        await asyncio.sleep(0.05)
    raise AssertionError("the request never waited on the users row")


@pytest.mark.asyncio
async def test_reset_password_revokes_inside_the_request_so_a_failed_revoke_rolls_it_back_pg(
    isolated_test_environment, monkeypatch
) -> None:
    """A token of the user's session that cannot be listed fails the sign-out, which rolls the reset back: the old
    password stays and the reset token is unspent, so it works once the blacklist does (TASK-15682)."""
    from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError
    from tldw_Server_API.app.core.AuthNZ.repos.token_blacklist_repo import AuthnzTokenBlacklistRepo
    from tldw_Server_API.app.core.AuthNZ.token_blacklist import get_token_blacklist

    client, _db_name = isolated_test_environment
    user_id = client.portal.call(_app_owner, "reset-owner", "reset-owner@example.com")
    signed_in = login(client, "reset-owner", OWNER_PASSWORD)
    token = client.portal.call(_stored_reset_token, user_id, "reset-owner@example.com")

    async def _insert_fails(self, *args, **kwargs):
        raise DatabaseError("insert failed (test)")

    with monkeypatch.context() as patched:
        patched.setattr(AuthnzTokenBlacklistRepo, "insert_blacklisted_token", _insert_fails)
        response = client.post(RESET, json={"token": token, "new_password": NEW_PASSWORD})
    assert response.status_code == 500 and response.json() == {"detail": "Failed to reset password"}
    assert client.portal.call(_reset_token_used_at, user_id) is None
    assert _verifies(OWNER_PASSWORD, client.portal.call(_stored_identity, user_id)[1])
    # The rows, not an HTTP check: the failed attempt already listed the tokens in the cache (and Redis, if running).
    assert client.portal.call(_sessions_revoked, user_id) == [False]
    reset = client.post(RESET, json={"token": token, "new_password": NEW_PASSWORD})
    assert reset.status_code == 200, reset.text
    assert client.portal.call(_sessions_revoked, user_id) == [True]
    get_token_blacklist()._local_cache.clear()
    assert client.get("/api/v1/auth/sessions", headers=bearer(signed_in)).status_code == 401


async def _sessions_revoked(user_id: int) -> list[bool]:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool

    rows = await (await get_db_pool()).fetch(
        "SELECT COALESCE(is_revoked, FALSE) AS revoked FROM sessions WHERE user_id = $1 ORDER BY id", user_id
    )
    return [row["revoked"] for row in rows]


@pytest.mark.parametrize("route", ["change-password", "reset-password", "email-change"])
@pytest.mark.asyncio
async def test_identity_write_reads_the_credential_only_after_the_lock_guard_pg(
    isolated_test_environment, route
) -> None:
    """Another connection holds an uncommitted change to the user's row, as a take-back in flight does. The
    request waits on the guard's FOR NO KEY UPDATE, reads its credential once the change commits, and refuses.
    Had it read the credential before the guard, it would have checked the old one and written."""
    from tldw_Server_API.app.core.AuthNZ.password_service import hash_password
    from tldw_Server_API.tests.helpers.pg_env import get_pg_env

    client, db_name = isolated_test_environment
    email = f"{route}@example.com"
    user_id = client.portal.call(_app_owner, route, email)
    if route == "reset-password":
        token = client.portal.call(_stored_reset_token, user_id, email)
        change_sql, change_value = "UPDATE users SET email = $1 WHERE id = $2", "restored@example.com"

        def send():
            return client.post(RESET, json={"token": token, "new_password": NEW_PASSWORD})

    else:
        headers = bearer(login(client, route, OWNER_PASSWORD))
        change_sql = "UPDATE users SET password_hash = $1 WHERE id = $2"
        change_value = hash_password(TAKEN_BACK_PASSWORD)
        if route == "change-password":

            def send(password: str = OWNER_PASSWORD):
                body = {"current_password": password, "new_password": NEW_PASSWORD}
                return client.post("/api/v1/users/change-password", json=body, headers=headers)

        else:

            def send(password: str = OWNER_PASSWORD):
                updates = [{"key": "identity.email", "value": "third@example.com"}]
                body = {"updates": updates, "current_password": password}
                return client.patch("/api/v1/users/me/profile", json=body, headers=headers)

        # The first bearer request creates the users database, whose DDL on users would wait on the blocker's
        # table lock before the guard runs. A refused attempt does that now and changes nothing.
        warm_up = send("Wrong-Pass-2026!")
        assert warm_up.status_code == {"change-password": 401, "email-change": 403}[route], warm_up.text

    pg = get_pg_env()
    dsn = {"host": pg.host, "port": int(pg.port), "user": pg.user, "password": pg.password, "database": db_name}
    blocker, watcher = await asyncpg.connect(**dsn), await asyncpg.connect(**dsn)
    request = None
    try:
        tx = blocker.transaction()
        await tx.start()
        await blocker.execute(change_sql, change_value, user_id)
        request = asyncio.create_task(asyncio.to_thread(send))
        await _until_blocked_by(watcher, blocker.get_server_pid())
        await tx.commit()
    finally:
        await blocker.close()  # rolls back an open transaction, which releases a waiting request
        await watcher.close()
        if request is not None:  # never leave the request's thread using the client during teardown
            await asyncio.wait({request}, timeout=30)
    response = request.result()

    stored_email, stored_hash = client.portal.call(_stored_identity, user_id)
    if route == "change-password":
        assert (response.status_code, response.json()) == (401, {"detail": "Current password is incorrect"})
        assert _verifies(TAKEN_BACK_PASSWORD, stored_hash)
    elif route == "email-change":
        assert (response.status_code, response.json().get("error_code")) == (403, "current_password_invalid")
        assert stored_email == email
    else:
        assert (response.status_code, response.json()) == (400, {"detail": "Invalid or expired reset token"})
        assert _verifies(OWNER_PASSWORD, stored_hash)


@pytest.mark.asyncio
async def test_two_redemptions_of_one_reset_token_at_once_apply_once_pg(isolated_test_environment) -> None:
    """Both requests read the token unused, then wait on the user's row. Once it is released, the first spends the
    token and the second finds it spent and writes nothing (TASK-15685). Without the compare-and-set both answered 200.
    """
    from tldw_Server_API.tests.helpers.pg_env import get_pg_env

    client, db_name = isolated_test_environment
    email = "reset-race@example.com"
    user_id = client.portal.call(_app_owner, "reset-race", email)
    token = client.portal.call(_stored_reset_token, user_id, email)

    pg = get_pg_env()
    dsn = {"host": pg.host, "port": int(pg.port), "user": pg.user, "password": pg.password, "database": db_name}
    blocker, watcher = await asyncpg.connect(**dsn), await asyncpg.connect(**dsn)
    sent = []
    try:
        tx = blocker.transaction()
        await tx.start()
        await blocker.execute("SELECT 1 FROM users WHERE id = $1 FOR UPDATE", user_id)
        sent = [
            (p, asyncio.create_task(asyncio.to_thread(client.post, RESET, json={"token": token, "new_password": p})))
            for p in (NEW_PASSWORD, "Other-Str0ng-Pass!2026")
        ]
        await _until_blocked_by(watcher, blocker.get_server_pid(), count=2)
        await tx.commit()
    finally:
        await blocker.close()  # rolls back an open transaction, which releases the waiting requests
        await watcher.close()
        if sent:  # never leave a request's thread using the client during teardown
            await asyncio.wait({task for _p, task in sent}, timeout=30)
    answers = [(p, task.result().status_code, task.result().json()) for p, task in sent]

    assert sorted((s, b) for _p, s, b in answers) == [
        (200, {"message": "Password has been reset successfully"}),
        (400, {"detail": "This reset token has already been used"}),
    ]
    winner = next(p for p, s, _b in answers if s == 200)
    assert _verifies(winner, client.portal.call(_stored_identity, user_id)[1])
    assert client.portal.call(_reset_token_used_at, user_id) is not None
