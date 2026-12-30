"""TASK-15679: the account-lock columns (migration 109, users write guard) and the lock rule; TASK-15851: the
blocked-owner cache that pauses a locked or deactivated account's background work.

The state tests (those taking ``lock_db``) also run against PostgreSQL: test_account_lock_postgres.py
imports them and supplies its own ``lock_db``.
"""

import asyncio
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from loguru import logger

from tldw_Server_API.app.core.Audit.unified_audit_service import AuditEventType
from tldw_Server_API.app.core.AuthNZ import account_lock, api_key_audit, blocked_owners, migrations, session_manager
from tldw_Server_API.app.core.AuthNZ.blocked_owners import blocked_owner_ids, blocked_owner_keys, owner_blocked_async
from tldw_Server_API.app.core.AuthNZ.account_lock import (
    AccountSecurityLockedError,
    StaleCredentialError,
    TakeBackUnavailableError,
    assert_account_not_locked,
    clear_lock,
    is_security_locked,
    is_user_security_locked,
    security_mail_recipients,
    set_lock,
    take_back_address,
    write_account_audit,
)
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.email_change import EmailChangeRefused, authorize_own_email_change
from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError, TransactionError
from tldw_Server_API.app.core.AuthNZ.federation.provisioning_service import FederationProvisioningService
from tldw_Server_API.app.core.AuthNZ.migrations import migration_109_add_account_lock_columns
from tldw_Server_API.app.core.AuthNZ.password_service import PasswordService, hash_password
from tldw_Server_API.app.core.AuthNZ.repos.api_keys_repo import AuthnzApiKeysRepo
from tldw_Server_API.app.core.AuthNZ.repos.federated_identity_repo import FederatedIdentityRepo
from tldw_Server_API.app.core.AuthNZ.repos.identity_provider_repo import IdentityProviderRepo
from tldw_Server_API.app.core.AuthNZ.repos.mfa_repo import AuthnzMfaRepo
from tldw_Server_API.app.core.AuthNZ.repos.sessions_repo import AuthnzSessionsRepo
from tldw_Server_API.app.core.AuthNZ.repos.telegram_runtime_repo import TelegramRuntimeRepo
from tldw_Server_API.app.core.AuthNZ.repos import users_repo
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.core.AuthNZ.session_manager import get_session_manager
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.DB_Management.user_profile_writes import update_user_email
from tldw_Server_API.app.core.exceptions import ServiceInitializationError
from tldw_Server_API.app.services.auth_service import (
    apply_password_reset,
    fetch_password_reset_token_record,
    store_password_reset_token,
    update_user_password_hash,
)
from tldw_Server_API.app.core.Utils.iso_datetime import parse_iso_utc
from tldw_Server_API.tests.AuthNZ_SQLite._account_lock_fixtures import lock_user, unlock_user
from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import create_authnz_test_user

OLD, NEW = "old@example.com", "new@example.com"
OWNER_PASSWORD = "Owner-Pass-2026!"


def _db(tmp_path) -> sqlite3.Connection:
    conn = sqlite3.connect(tmp_path / "users.db")
    conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT NOT NULL)")
    conn.execute("CREATE TABLE api_keys (id INTEGER PRIMARY KEY, user_id INTEGER)")
    return conn


def _names(conn: sqlite3.Connection, table: str) -> list[str]:
    return [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]


def test_migration_109_adds_the_lock_columns(tmp_path) -> None:
    db = _db(tmp_path)
    migration_109_add_account_lock_columns(db)
    assert {"security_locked_at", "credentials_valid_after"} <= set(_names(db, "users"))
    assert "suspended_at" in _names(db, "api_keys")


def test_migration_109_is_idempotent(tmp_path) -> None:
    db = _db(tmp_path)
    migration_109_add_account_lock_columns(db)
    migration_109_add_account_lock_columns(db)
    assert _names(db, "users").count("security_locked_at") == 1
    assert _names(db, "api_keys").count("suspended_at") == 1


def test_migration_109_skips_missing_tables(tmp_path) -> None:
    """Synthetic databases migrate without a users or api_keys table (cf. migrations 100, 107 and 108)."""
    with sqlite3.connect(tmp_path / "synthetic.db") as conn:
        migration_109_add_account_lock_columns(conn)
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert not tables & {"users", "api_keys"}


def test_migration_109_is_registered() -> None:
    assert 109 in [m.version for m in migrations.get_authnz_migrations()]


def test_migration_112_indexes_previous_email_and_skips_a_database_without_users(tmp_path) -> None:
    with sqlite3.connect(tmp_path / "synthetic.db") as conn:
        migrations.migration_112_add_users_previous_email_index(conn)
        assert conn.execute("SELECT name FROM sqlite_master").fetchall() == []
    db = _db(tmp_path)
    migrations.migration_108_add_users_email_change_columns(db)
    migrations.migration_112_add_users_previous_email_index(db)
    migrations.migration_112_add_users_previous_email_index(db)
    assert [row[1] for row in db.execute("PRAGMA index_list(users)")].count("idx_users_previous_email_lower") == 1


@pytest.fixture
async def owner_db(tmp_path, monkeypatch, fresh_services):
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'users.db'}")
    monkeypatch.setenv("JWT_SECRET_KEY", "synthetic-signing-key-for-regression-tests-only")
    monkeypatch.setenv("REDIS_URL", "")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_databases"))
    reset_settings()
    pool = await get_db_pool()
    user_id = await create_authnz_test_user(
        pool, username="owner", email=OLD, password_hash=hash_password(OWNER_PASSWORD)
    )
    try:
        yield SimpleNamespace(pool=pool, user_id=user_id)
    finally:
        reset_settings()


@pytest.fixture
def lock_db(owner_db):
    """The owner (email ``OLD``, password ``OWNER_PASSWORD``) on SQLite, and a way to age stored times."""

    async def age(table: str, column: str, row_id: int, delta: timedelta) -> None:
        """Move a stored time back by ``delta``, outside the AuthNZ write guard, as time passing would."""
        with sqlite3.connect(owner_db.pool.db_path) as conn:
            conn.execute(
                f"UPDATE {table} SET {column} = datetime({column}, ?) WHERE id = ?",  # nosec B608 - test constants
                (f"-{int(delta.total_seconds())} seconds", row_id),
            )

    async def plan(sql: str, params: tuple) -> str:
        """The query plan of ``sql``, read on a raw connection: the pool's SQL guard refuses ``EXPLAIN``."""
        with sqlite3.connect(owner_db.pool.db_path) as conn:
            return "\n".join(row[3] for row in conn.execute("EXPLAIN QUERY PLAN " + sql, params))

    return SimpleNamespace(pool=owner_db.pool, user_id=owner_db.user_id, backend="sqlite", age=age, plan=plan)


@pytest.mark.asyncio
async def test_raw_update_of_lock_columns_passes_the_users_write_guard(owner_db) -> None:
    await owner_db.pool.execute(
        "UPDATE users SET security_locked_at = CURRENT_TIMESTAMP, credentials_valid_after = CURRENT_TIMESTAMP "
        "WHERE id = ?",
        owner_db.user_id,
    )
    row = dict(
        await owner_db.pool.fetchone(
            "SELECT security_locked_at, credentials_valid_after FROM users WHERE id = ?", owner_db.user_id
        )
    )
    assert row["security_locked_at"] is not None
    assert row["credentials_valid_after"] is not None


# --- the rule, as pure functions ----------------------------------------------------------


def test_locked_user_raises_423_with_the_code() -> None:
    with pytest.raises(AccountSecurityLockedError) as exc:
        assert_account_not_locked({"security_locked_at": "2026-11-26 10:00:00"})
    assert exc.value.status_code == 423 and exc.value.detail["code"] == "account_locked"


def test_an_unreadable_lock_value_still_counts_as_locked() -> None:
    assert is_security_locked({"security_locked_at": "not a date"}) is True


@pytest.mark.parametrize(
    "stored",
    ["2026-11-26 10:00:00", "2026-11-26T10:00:00+00:00", datetime(2026, 11, 26, 10, tzinfo=timezone.utc)],
)
def test_token_issued_before_unlock_is_stale(stored) -> None:
    user = {"security_locked_at": None, "credentials_valid_after": stored}
    at = int(datetime(2026, 11, 26, 10, tzinfo=timezone.utc).timestamp())
    with pytest.raises(StaleCredentialError):
        assert_account_not_locked(user, token_iat=at - 1)
    assert_account_not_locked(user, token_iat=at)  # the same second passes (Decision 10)
    assert_account_not_locked(user)  # no token, nothing to compare


def test_mail_goes_to_the_previous_address_for_seven_days_only() -> None:
    now = datetime(2026, 11, 26, tzinfo=timezone.utc)
    recent = {"email": NEW, "previous_email": OLD, "email_changed_at": now - timedelta(days=6)}
    stale = {**recent, "email_changed_at": now - timedelta(days=8)}
    assert security_mail_recipients(recent, now=now) == [(NEW, False), (OLD, True)]
    assert security_mail_recipients(stale, now=now) == [(NEW, False)]
    assert take_back_address(recent, {"email": OLD, "restore_email": True}, now=now) == OLD
    assert take_back_address(recent, {"email": NEW, "restore_email": True}, now=now) is None
    assert take_back_address(stale, {"email": OLD, "restore_email": True}, now=now) is None


# --- the state, on a real database (also collected by test_account_lock_postgres.py) ------


async def _row(db, user_id: int | None = None) -> dict:
    return dict(await db.pool.fetchone("SELECT * FROM users WHERE id = ?", user_id or db.user_id))


async def _user(db, username: str, email: str) -> int:
    return await create_authnz_test_user(
        db.pool, username=username, email=email, password_hash=hash_password(OWNER_PASSWORD)
    )


async def _move_email(db, email: str, user_id: int | None = None) -> None:
    async with db.pool.transaction() as conn:
        await update_user_email(conn, backend=db.backend, user_id=user_id or db.user_id, email=email)


async def _key(db, name: str) -> int:
    return await AuthnzApiKeysRepo(db.pool).create_api_key_row(
        user_id=db.user_id, key_hash=uuid.uuid4().hex, key_identifier=None, key_prefix="tldw_", name=name,
        description=None, scope="read", expires_at=None, rate_limit=None, allowed_ips=None, metadata=None,
    )


async def _suspended_ids(db) -> set[int]:
    rows = await db.pool.fetchall("SELECT id FROM api_keys WHERE user_id = ? AND suspended_at IS NOT NULL", db.user_id)
    return {int(row["id"]) for row in rows}


async def _unsuspended_active_keys(db) -> list[int]:
    rows = await db.pool.fetchall(
        "SELECT id FROM api_keys WHERE user_id = ? AND status = 'active' AND suspended_at IS NULL", db.user_id
    )
    return [int(row["id"]) for row in rows]


async def _identity_provider(db, subject: str) -> dict:
    providers = IdentityProviderRepo(db.pool)
    await providers.ensure_tables()
    return await providers.create_provider(
        slug=f"idp-{subject}", provider_type="oidc", owner_scope_type="global", owner_scope_id=None, enabled=True,
        issuer=f"https://{subject}.example.com", claim_mapping={}, provisioning_policy={},
    )


async def _link_identity(db, subject: str) -> int:
    provider = await _identity_provider(db, subject)
    links = FederatedIdentityRepo(db.pool)
    await links.ensure_tables()
    link = await links.upsert_identity(identity_provider_id=provider["id"], external_subject=subject, user_id=db.user_id)
    return int(link["id"])


async def _identity_links(db) -> list[dict]:
    return await FederatedIdentityRepo(db.pool).list_for_user(user_id=db.user_id)


async def _session(db, tag: str) -> int:
    now = datetime.now(timezone.utc)
    return await AuthnzSessionsRepo(db.pool).create_session_record(
        user_id=db.user_id, token_hash=f"h-{tag}", refresh_token_hash=f"r-{tag}", encrypted_token="enc",
        encrypted_refresh="enc", expires_at=now + timedelta(hours=1), refresh_expires_at=now + timedelta(days=7),
        ip_address="127.0.0.1", user_agent="pytest", device_id=None, access_jti=f"aj-{tag}", refresh_jti=f"rj-{tag}",
    )


async def _capped_session(db, tag: str, *, checked_at: int) -> int:
    """A session through the capped insert, for a sign-in that read the account at ``checked_at``."""
    now = datetime.now(timezone.utc)
    session_id, _evicted = await AuthnzSessionsRepo(db.pool).create_session_record_with_cap(
        user_id=db.user_id, token_hash=f"h-{tag}", refresh_token_hash=f"r-{tag}", encrypted_token="enc",
        encrypted_refresh="enc", expires_at=now + timedelta(hours=1), refresh_expires_at=now + timedelta(days=7),
        ip_address="127.0.0.1", user_agent="pytest", device_id=None, access_jti=f"aj-{tag}", refresh_jti=f"rj-{tag}",
        max_live_sessions=4, credential_checked_at=checked_at,
    )
    return session_id


async def _live_session_count(db) -> int:
    return len(await AuthnzSessionsRepo(db.pool).get_active_sessions_for_user(db.user_id))


async def test_set_lock_is_first_writer_wins(lock_db) -> None:
    first, second = await set_lock(lock_db.user_id), await set_lock(lock_db.user_id)
    assert first is not None and second is None
    assert await is_user_security_locked(lock_db.user_id) is True
    assert await is_user_security_locked(lock_db.user_id + 1000) is False


async def test_clear_lock_suspends_only_keys_created_in_the_last_seven_days(lock_db) -> None:
    keys = {}
    for name, age in (("ten_days", timedelta(days=10)), ("six_days", timedelta(days=6)), ("one_hour", timedelta(hours=1))):
        keys[name] = await _key(lock_db, name)
        await lock_db.age("api_keys", "created_at", keys[name], age)
    await set_lock(lock_db.user_id)
    await clear_lock(lock_db.user_id)
    row = await _row(lock_db)
    assert await _suspended_ids(lock_db) == {keys["six_days"], keys["one_hour"]}
    assert row["security_locked_at"] is None and parse_iso_utc(row["credentials_valid_after"]) is not None


async def test_clear_lock_on_an_unlocked_account_does_nothing(lock_db) -> None:
    assert await clear_lock(lock_db.user_id) is None
    assert (await _row(lock_db))["credentials_valid_after"] is None


async def test_valid_after_is_strictly_later_than_the_lock_second_and_already_begun(lock_db) -> None:
    locked_at = await set_lock(lock_db.user_id)
    valid_after = await clear_lock(lock_db.user_id)
    assert int(valid_after.timestamp()) > int(locked_at.timestamp()) and valid_after <= datetime.now(timezone.utc)


async def test_plain_unlock_valid_after_is_after_the_unlocks_own_second(lock_db) -> None:
    """The lock is in an earlier second than the unlock: valid_after is the second after the unlock's own, not the
    second after the lock's (TASK-15681)."""
    await set_lock(lock_db.user_id)
    await asyncio.sleep(1.01 - time.time() % 1)  # the next second has just begun
    before = int(time.time())
    valid_after = await clear_lock(lock_db.user_id)
    assert valid_after is not None and int(valid_after.timestamp()) > before


async def test_unlock_returns_only_after_valid_after_has_begun_even_when_the_sleep_wakes_early(
    lock_db, monkeypatch
) -> None:
    """An event loop with a coarse clock can wake a sleep early; the unlock checks the clock again (TASK-15681)."""
    real_sleep = asyncio.sleep

    async def _wakes_early(delay, *args, **kwargs):
        await real_sleep(delay / 10, *args, **kwargs)

    await set_lock(lock_db.user_id)
    monkeypatch.setattr(account_lock.asyncio, "sleep", _wakes_early)
    valid_after = await clear_lock(lock_db.user_id)
    assert valid_after is not None and datetime.now(timezone.utc) >= valid_after


async def test_a_take_back_cancelled_during_its_wait_stays_unlocked(lock_db, monkeypatch) -> None:
    """The take-back has won its compare-and-set; a cancellation while it waits for valid_after to begin leaves the
    account as the completed take-back left it, not locked again (TASK-15685 criterion 8)."""
    waited = []

    async def _cancelled_while_waiting(valid_after):
        waited.append(valid_after)  # clear_lock waits only after its compare-and-set has won
        raise asyncio.CancelledError()

    await _move_email(lock_db, NEW)
    await set_lock(lock_db.user_id)
    monkeypatch.setattr(account_lock, "_wait_until_begun", _cancelled_while_waiting)
    with pytest.raises(asyncio.CancelledError):
        await clear_lock(lock_db.user_id, take_back=OLD)
    row = await _row(lock_db)
    assert waited and row["security_locked_at"] is None and row["email"] == OLD
    assert parse_iso_utc(row["credentials_valid_after"]) is not None


async def test_two_unlocks_of_one_lock_only_one_wins(lock_db) -> None:
    await set_lock(lock_db.user_id)
    results = await asyncio.gather(clear_lock(lock_db.user_id), clear_lock(lock_db.user_id))
    assert sum(result is not None for result in results) == 1


async def test_take_back_restores_the_address_and_kills_the_password(lock_db) -> None:
    await _move_email(lock_db, NEW)
    await set_lock(lock_db.user_id)
    await clear_lock(lock_db.user_id, take_back=OLD)
    row = await _row(lock_db)
    assert row["email"] == OLD and row["previous_email"] is None and row["security_locked_at"] is None
    assert PasswordService().verify_password(OWNER_PASSWORD, row["password_hash"])[0] is False


async def test_take_back_on_an_already_unlocked_account_still_suspends_keys_and_drops_new_sso_links(lock_db) -> None:
    uid = lock_db.user_id
    await _move_email(lock_db, NEW)
    first, second = await _key(lock_db, "first"), await _key(lock_db, "second")
    await set_lock(uid)
    await clear_lock(uid)  # the intruder's unlock, through the link mailed to the newer address
    assert await AuthnzApiKeysRepo(lock_db.pool).unsuspend_key_for_user(key_id=first, user_id=uid) is True
    third = await _key(lock_db, "third")
    await _link_identity(lock_db, "intruder")
    await clear_lock(uid, take_back=OLD)
    assert await _suspended_ids(lock_db) == {first, second, third}
    assert await _identity_links(lock_db) == []
    assert (await _row(lock_db))["email"] == OLD


async def test_take_back_is_refused_and_the_lock_kept_when_another_user_holds_the_address(lock_db) -> None:
    await _move_email(lock_db, NEW)
    await _user(lock_db, "holder", OLD)
    await set_lock(lock_db.user_id)
    with pytest.raises(TakeBackUnavailableError):
        await clear_lock(lock_db.user_id, take_back=OLD)
    row = await _row(lock_db)
    assert row["email"] == NEW and row["security_locked_at"] is not None


async def test_take_back_of_an_unlocked_account_leaves_nothing_made_while_it_ran(lock_db, monkeypatch) -> None:
    """The intruder unlocked first; a key made while the take-back runs is caught by its second sweep,
    and a sign-in attempted meanwhile is refused (the take-back locked the account again first).
    """
    uid = lock_db.user_id
    await _move_email(lock_db, NEW)
    await set_lock(uid)
    await clear_lock(uid)
    sweep = AuthnzApiKeysRepo.suspend_keys_created_since
    made: dict[str, int] = {}

    async def _intruder_makes_a_key_after_the_first_sweep(self, **kwargs):
        suspended = await sweep(self, **kwargs)
        if not made:
            made["key"] = await _key(lock_db, "made-while-taking-back")
            with pytest.raises(AccountSecurityLockedError):
                await (await get_session_manager()).create_session(user_id=uid, access_token="a", refresh_token="r")
        return suspended

    monkeypatch.setattr(AuthnzApiKeysRepo, "suspend_keys_created_since", _intruder_makes_a_key_after_the_first_sweep)
    await clear_lock(uid, take_back=OLD)
    row = await _row(lock_db)
    assert "key" in made and await _unsuspended_active_keys(lock_db) == []
    assert row["security_locked_at"] is None and row["email"] == OLD


async def test_plain_unlock_racing_a_take_back_of_a_locked_account_does_not_win(lock_db, monkeypatch) -> None:
    """The other link read the lock before the take-back wrote its fresh one, and tries to clear it meanwhile."""
    uid = lock_db.user_id
    await _move_email(lock_db, NEW)
    await _session(lock_db, "intruder")
    assert await _live_session_count(lock_db) == 1
    await set_lock(uid)
    sweep = AuthnzApiKeysRepo.suspend_keys_created_since
    plain_has_read, take_back_has_locked = asyncio.Event(), asyncio.Event()
    calls = 0

    async def _interleave(self, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:  # the plain unlock's first sweep: it has read the original lock
            plain_has_read.set()
            await take_back_has_locked.wait()
        elif calls == 2:  # the take-back's first sweep: its fresh lock is written; let the plain unlock finish
            take_back_has_locked.set()
            await plain
        return await sweep(self, **kwargs)

    monkeypatch.setattr(AuthnzApiKeysRepo, "suspend_keys_created_since", _interleave)
    plain = asyncio.create_task(clear_lock(uid))
    await plain_has_read.wait()
    await clear_lock(uid, take_back=OLD)
    plain_unlock_result = await plain
    row = await _row(lock_db)
    assert plain_unlock_result is None
    assert row["email"] == OLD and row["security_locked_at"] is None and await _live_session_count(lock_db) == 0


async def test_take_back_removes_sso_links_made_since_the_week_before_the_email_change_even_if_the_email_moved_again(
    lock_db,
) -> None:
    uid = lock_db.user_id
    await _move_email(lock_db, NEW)
    await lock_db.age("users", "email_changed_at", uid, timedelta(days=2))
    link = await _link_identity(lock_db, "intruder")
    await lock_db.age("federated_identities", "created_at", link, timedelta(days=1))
    await _move_email(lock_db, "newer@example.com")  # inside 7 days, so previous_email stays OLD
    await lock_db.age("users", "email_changed_at", uid, timedelta(hours=1))
    await clear_lock(uid, take_back=OLD)
    assert await _identity_links(lock_db) == []


async def test_take_back_after_a_chain_of_email_changes_counts_from_the_first(lock_db) -> None:
    """A change inside the 7 days keeps the first change's time with its previous address, so the take-back removes
    what was made since the week before the first change, not the latest (TASK-15685 #7)."""
    uid = lock_db.user_id
    await _move_email(lock_db, NEW)
    await lock_db.age("users", "email_changed_at", uid, timedelta(days=6))
    link, key = await _link_identity(lock_db, "chain"), await _key(lock_db, "chain")
    await lock_db.age("federated_identities", "created_at", link, timedelta(days=10))
    await lock_db.age("api_keys", "created_at", key, timedelta(days=10))
    await _move_email(lock_db, "newer@example.com")
    row = await _row(lock_db)
    assert row["previous_email"] == OLD
    assert parse_iso_utc(row["email_changed_at"]) < datetime.now(timezone.utc) - timedelta(days=5)
    assert await clear_lock(uid, take_back=OLD) is not None
    assert await _identity_links(lock_db) == []
    assert key in await _suspended_ids(lock_db)


async def test_email_change_to_an_address_another_account_just_released_is_refused(lock_db) -> None:
    await _move_email(lock_db, NEW)  # the owner releases OLD
    await lock_db.age("users", "email_changed_at", lock_db.user_id, timedelta(days=1))
    other_user_id = await _user(lock_db, "other", "other@example.com")
    async with lock_db.pool.transaction() as conn:
        with pytest.raises(EmailChangeRefused) as refused:
            await authorize_own_email_change(
                db_conn=conn, is_postgres=lock_db.backend == "postgres", user_id=other_user_id,
                new_emails=(OLD,), current_password=OWNER_PASSWORD,
            )
    assert refused.value.code == "email_recently_released"


async def test_previous_address_lookup_refuses_an_ambiguous_match(lock_db) -> None:
    repo = AuthnzUsersRepo(lock_db.pool)
    week_ago = datetime.now(timezone.utc) - timedelta(days=7)
    await _move_email(lock_db, NEW)
    second = await _user(lock_db, "second", OLD)
    await _move_email(lock_db, "second-new@example.com", user_id=second)
    await set_lock(lock_db.user_id)
    assert (await repo.find_locked_user_by_previous_email(OLD, since=week_ago))["id"] == lock_db.user_id
    await set_lock(second)
    assert await repo.find_locked_user_by_previous_email(OLD, since=week_ago) is None


async def test_previous_address_lookup_uses_the_previous_email_index(lock_db) -> None:
    since = AuthnzUsersRepo(lock_db.pool)._bind_time(datetime.now(timezone.utc) - timedelta(days=7))
    plan = await lock_db.plan(users_repo.LOCKED_USER_BY_PREVIOUS_EMAIL_SQL[lock_db.backend], (OLD, since))
    assert "idx_users_previous_email_lower" in plan, plan


async def _password_verifies(db, password: str = OWNER_PASSWORD) -> bool:
    return PasswordService().verify_password(password, (await _row(db))["password_hash"])[0]


async def test_sign_in_rehash_keeps_a_password_a_take_back_voided(lock_db) -> None:
    verified = (await _row(lock_db))["password_hash"]  # what the sign-in checked
    await _move_email(lock_db, NEW)
    assert await clear_lock(lock_db.user_id, take_back=OLD) is not None  # replaces the password
    async with lock_db.pool.acquire_statement_autocommit() as db:  # the sign-in's connection
        await update_user_password_hash(db, lock_db.user_id, hash_password(OWNER_PASSWORD), verified_hash=verified)
    assert await _password_verifies(lock_db) is False


async def test_sign_in_rehash_writes_while_the_hash_is_unchanged(lock_db) -> None:
    verified, rehashed = (await _row(lock_db))["password_hash"], hash_password(OWNER_PASSWORD)
    async with lock_db.pool.acquire_statement_autocommit() as db:
        await update_user_password_hash(db, lock_db.user_id, rehashed, verified_hash=verified)
    assert (await _row(lock_db))["password_hash"] == rehashed


FIRST, SECOND = "Former-Reset-2026!", "Second-Reset-2026!"


async def test_a_reset_token_read_unused_by_two_redemptions_is_applied_once(lock_db) -> None:
    """Two resets that both read the token unused: the first spends it, the second writes nothing (TASK-15685)."""
    uid = lock_db.user_id
    async with lock_db.pool.transaction() as conn:
        await store_password_reset_token(
            conn, user_id=uid, token_hash="once", expires_at=datetime.utcnow() + timedelta(hours=1),
            ip_address="127.0.0.1",
        )
    async with lock_db.pool.transaction() as conn:
        record_id, used_at = await fetch_password_reset_token_record(conn, user_id=uid, hash_candidates=["once"])
    assert used_at is None
    async with lock_db.pool.transaction() as conn:
        first = await apply_password_reset(
            conn, user_id=uid, new_password_hash=hash_password(FIRST), token_record_id=record_id,
            now_utc=datetime.utcnow(),
        )
    async with lock_db.pool.transaction() as conn:
        second = await apply_password_reset(
            conn, user_id=uid, new_password_hash=hash_password(SECOND), token_record_id=record_id,
            now_utc=datetime.utcnow(),
        )
    assert first is True
    assert second is False
    assert await _password_verifies(lock_db, FIRST)
    row = await lock_db.pool.fetchone("SELECT used_at FROM password_reset_tokens WHERE id = ?", record_id)
    assert row["used_at"] is not None


async def test_capped_insert_refuses_a_credential_checked_before_a_take_back(lock_db) -> None:
    checked_at = int(time.time())  # the sign-in reads the account
    await _move_email(lock_db, NEW)
    valid_after = await clear_lock(lock_db.user_id, take_back=OLD)
    assert valid_after is not None
    with pytest.raises(StaleCredentialError):
        await _capped_session(lock_db, "straddled", checked_at=checked_at)
    assert await _live_session_count(lock_db) == 0
    # A sign-in that read the account in the take-back's valid_after second: no wall clock involved.
    await _capped_session(lock_db, "after", checked_at=int(valid_after.timestamp()))
    assert await _live_session_count(lock_db) == 1


async def test_sso_link_write_checked_before_a_take_back_is_refused_after_it(lock_db) -> None:
    """An SSO callback that read the account before a take-back cannot link afterwards (TASK-15685 #12)."""
    uid = lock_db.user_id
    provider = await _identity_provider(lock_db, "sso")
    service = FederationProvisioningService(db_pool=lock_db.pool)
    await _move_email(lock_db, NEW)
    checked = int(time.time())  # the callback reads the account
    await service.upsert_identity_link(
        provider=provider, user_id=uid, mapped_claims={"subject": "before"}, raw_claims={},
        credential_checked_at=checked,
    )
    assert [link["external_subject"] for link in await _identity_links(lock_db)] == ["before"]
    assert await clear_lock(uid, take_back=OLD) is not None
    with pytest.raises(StaleCredentialError):
        await service.upsert_identity_link(
            provider=provider, user_id=uid, mapped_claims={"subject": "after"}, raw_claims={},
            credential_checked_at=checked,
        )
    assert await _identity_links(lock_db) == []
    await set_lock(uid)  # the lock refusal passes the link transaction too (PostgreSQL's passthrough differs)
    with pytest.raises(AccountSecurityLockedError):
        await service.upsert_identity_link(
            provider=provider, user_id=uid, mapped_claims={"subject": "locked"}, raw_claims={},
        )
    assert await _identity_links(lock_db) == []


async def test_capped_insert_refuses_a_sign_in_that_read_the_account_while_the_take_backs_lock_crossed_a_second(
    lock_db, monkeypatch
) -> None:
    """The take-back stamps its lock in second B-1 and the write lands in second B (it waited, as it does on a
    concurrent insert's FOR SHARE or SQLite's write lock); a sign-in reads the still-unlocked account in second B just
    before it lands, and the clear runs in second B too."""
    force = AuthnzUsersRepo.force_security_lock
    sign_in: list = []

    async def _lock_lands_in_the_next_second(self, user_id, *, now):
        if not sign_in:
            await asyncio.sleep(1.01 - time.time() % 1)  # `now` stays in the previous second
            checked_at = int(time.time())  # the sign-in reads the account
            sign_in.append((checked_at, (await _row(lock_db))["security_locked_at"]))
        await force(self, user_id, now=now)

    monkeypatch.setattr(AuthnzUsersRepo, "force_security_lock", _lock_lands_in_the_next_second)
    await _move_email(lock_db, NEW)
    assert await clear_lock(lock_db.user_id, take_back=OLD) is not None
    checked_at, lock_seen_by_the_sign_in = sign_in[0]
    assert lock_seen_by_the_sign_in is None  # its own lock check passed
    with pytest.raises(StaleCredentialError):
        await _capped_session(lock_db, "boundary", checked_at=checked_at)
    assert await _live_session_count(lock_db) == 0


async def test_plain_unlock_that_wins_during_a_take_back_leaves_the_intruder_nothing(lock_db, monkeypatch) -> None:
    """The other link runs to completion inside the take-back's first sweep and clears its fresh lock; the
    intruder then makes a key, an SSO link and a session just before the take-back's compare-and-set."""
    uid = lock_db.user_id
    await _move_email(lock_db, NEW)
    await set_lock(uid)
    sweep = AuthnzApiKeysRepo.suspend_keys_created_since
    compare_and_set = AuthnzUsersRepo.clear_security_lock
    plain: dict[str, object] = {}
    cas_calls = 0

    async def _plain_unlock_runs_in_the_first_sweep(self, **kwargs):
        if "result" not in plain:
            plain["result"] = None
            plain["result"] = await clear_lock(uid)
        return await sweep(self, **kwargs)

    async def _intruder_acts_before_the_take_backs_compare_and_set(self, user_id, **kwargs):
        nonlocal cas_calls
        cas_calls += 1
        if cas_calls == 2:  # 1 is the plain unlock's, 2 the take-back's first
            await _key(lock_db, "made-in-the-window")
            await _link_identity(lock_db, "intruder")
            await _session(lock_db, "intruder")
        return await compare_and_set(self, user_id, **kwargs)

    monkeypatch.setattr(AuthnzApiKeysRepo, "suspend_keys_created_since", _plain_unlock_runs_in_the_first_sweep)
    monkeypatch.setattr(AuthnzUsersRepo, "clear_security_lock", _intruder_acts_before_the_take_backs_compare_and_set)
    await clear_lock(uid, take_back=OLD)
    row = await _row(lock_db)
    assert plain["result"] is not None  # the other link did win its own compare-and-set
    assert await _unsuspended_active_keys(lock_db) == []
    assert await _identity_links(lock_db) == []
    assert await _live_session_count(lock_db) == 0
    assert row["email"] == OLD and row["security_locked_at"] is None
    assert await _password_verifies(lock_db) is False


async def test_take_back_that_never_wins_its_compare_and_set_gives_up_with_the_account_locked(
    lock_db, monkeypatch
) -> None:
    uid = lock_db.user_id
    await _move_email(lock_db, NEW)
    await set_lock(uid)
    compare_and_set = AuthnzUsersRepo.clear_security_lock
    attempts = 0

    async def _another_link_unlocks_first(self, user_id, **kwargs):
        """A plain unlock wins first every time: the account is left unlocked, so only the take-back's own
        final lock can leave it locked."""
        nonlocal attempts
        attempts += 1
        await self.db_pool.execute("UPDATE users SET security_locked_at = NULL WHERE id = ?", user_id)
        return await compare_and_set(self, user_id, **kwargs)

    monkeypatch.setattr(AuthnzUsersRepo, "clear_security_lock", _another_link_unlocks_first)
    result = await clear_lock(uid, take_back=OLD)
    assert result is None and attempts == 3
    assert (await _row(lock_db))["security_locked_at"] is not None


async def test_take_back_that_restores_nothing_is_refused_and_keeps_the_lock(lock_db) -> None:
    await _move_email(lock_db, NEW)
    await set_lock(lock_db.user_id)
    with pytest.raises(TakeBackUnavailableError):
        await clear_lock(lock_db.user_id, take_back="stranger@example.com")
    row = await _row(lock_db)
    assert row["email"] == NEW and row["security_locked_at"] is not None


async def test_take_back_is_refused_and_the_lock_kept_when_the_address_is_taken_while_it_runs(
    lock_db, monkeypatch
) -> None:
    await _move_email(lock_db, NEW)
    await set_lock(lock_db.user_id)
    sweep = AuthnzApiKeysRepo.suspend_keys_created_since
    taken: dict[str, int] = {}

    async def _someone_registers_the_address_during_the_first_sweep(self, **kwargs):
        if not taken:
            taken["by"] = await _user(lock_db, "late-holder", OLD)
        return await sweep(self, **kwargs)

    monkeypatch.setattr(AuthnzApiKeysRepo, "suspend_keys_created_since", _someone_registers_the_address_during_the_first_sweep)
    with pytest.raises(TakeBackUnavailableError):
        await clear_lock(lock_db.user_id, take_back=OLD)
    row = await _row(lock_db)
    assert "by" in taken and row["email"] == NEW and row["security_locked_at"] is not None


async def test_take_back_fails_closed_when_the_sso_links_cannot_be_dropped(lock_db, monkeypatch) -> None:
    """Nothing else removes an intruder's SSO link, so the take-back fails and the account ends locked, also
    when another link cleared the take-back's lock just before. The address is not restored yet, so the
    next link to it runs the whole take-back again (TASK-15679)."""
    uid = lock_db.user_id
    await _move_email(lock_db, NEW)
    await set_lock(uid)

    async def _another_unlock_wins_then_the_cleanup_fails(self) -> None:
        await self.db_pool.execute("UPDATE users SET security_locked_at = NULL WHERE id = ?", uid)
        raise RuntimeError("PostgreSQL identity federation schema ensure failed")

    monkeypatch.setattr(FederatedIdentityRepo, "ensure_tables", _another_unlock_wins_then_the_cleanup_fails)
    with pytest.raises(RuntimeError):
        await clear_lock(uid, take_back=OLD)
    row = await _row(lock_db)
    assert row["security_locked_at"] is not None
    assert (row["email"], row["previous_email"]) == (NEW, OLD)


async def test_take_back_whose_password_hash_fails_leaves_the_sso_links(lock_db, monkeypatch) -> None:
    """The replacement password is hashed before the SSO links are deleted, so hashing adds nothing to the window
    between the delete and the compare-and-set, and a hash that fails has deleted nothing (TASK-15685 #9)."""
    uid = lock_db.user_id
    await _move_email(lock_db, NEW)
    link = await _link_identity(lock_db, "hash")

    def _hash_fails(self, _password: str) -> str:
        raise RuntimeError("hash failed")

    monkeypatch.setattr(PasswordService, "hash_password", _hash_fails)
    with pytest.raises(RuntimeError, match="hash failed"):
        await clear_lock(uid, take_back=OLD)
    row = await _row(lock_db)
    assert [found["id"] for found in await _identity_links(lock_db)] == [link]
    assert row["security_locked_at"] is not None
    assert (row["email"], row["previous_email"]) == (NEW, OLD)


async def test_unlock_and_take_back_whose_session_rows_cannot_be_revoked_leave_the_account_locked(
    lock_db, monkeypatch
) -> None:
    """The session rows are revoked before the unlock completes: a failure raises with the account locked. The
    rows go through the repo and the cache and the blacklist stay best effort, so an unlock without a session
    manager, as at the console reset (the recovery path, which may run without the server's session key file),
    still revokes the rows and completes (TASK-15685 #16)."""
    uid = lock_db.user_id
    await _move_email(lock_db, NEW)
    await set_lock(uid)

    async def _revoke_fails(self, **_kwargs) -> int:
        raise DatabaseError("revoke failed")

    with monkeypatch.context() as patched:
        patched.setattr(AuthnzSessionsRepo, "revoke_all_sessions_for_user", _revoke_fails)
        with pytest.raises(DatabaseError):
            await clear_lock(uid)
        row = await _row(lock_db)
        assert row["security_locked_at"] is not None and row["credentials_valid_after"] is None
        with pytest.raises(DatabaseError):
            await clear_lock(uid, take_back=OLD)
        row = await _row(lock_db)
        assert row["security_locked_at"] is not None
        assert (row["email"], row["previous_email"]) == (NEW, OLD)

    async def _no_key_file():
        raise RuntimeError("no key file")

    monkeypatch.setattr(session_manager, "get_session_manager", _no_key_file)
    session_id = await _session(lock_db, "c")
    assert isinstance(await clear_lock(uid), datetime)
    assert (await _row(lock_db))["security_locked_at"] is None
    assert await _live_session_count(lock_db) == 0
    stored = await lock_db.pool.fetchone("SELECT is_revoked, revoke_reason FROM sessions WHERE id = ?", session_id)
    assert (bool(stored["is_revoked"]), stored["revoke_reason"]) == (True, "account_restored")


# Two-factor authentication and the take-back (TASK-15680; owner decision of 2026-11-29): the authenticator may
# be the intruder's, so a take-back turns MFA off. A plain unlock leaves it alone.


async def _mfa_on(db) -> None:
    await AuthnzMfaRepo(db.pool).set_mfa_config(
        user_id=db.user_id, encrypted_secret="synthetic", backup_codes_json="[]", updated_at=datetime.now(timezone.utc)
    )


async def test_take_back_clears_mfa(lock_db) -> None:
    await _mfa_on(lock_db)
    await _move_email(lock_db, NEW)
    await set_lock(lock_db.user_id)
    await clear_lock(lock_db.user_id, take_back=OLD)
    row = await _row(lock_db)
    assert (bool(row["two_factor_enabled"]), row["totp_secret"], row["backup_codes"]) == (False, None, None)


async def test_plain_unlock_keeps_mfa(lock_db) -> None:
    await _mfa_on(lock_db)
    await set_lock(lock_db.user_id)
    await clear_lock(lock_db.user_id)
    row = await _row(lock_db)
    assert (bool(row["two_factor_enabled"]), row["totp_secret"]) == (True, "synthetic")


async def test_take_back_fails_closed_when_mfa_cannot_be_cleared(lock_db, monkeypatch) -> None:
    """Nothing else removes an intruder's authenticator, so the take-back fails with the account locked and the
    address not restored yet: the next link to it runs the whole take-back again."""
    uid = lock_db.user_id
    await _mfa_on(lock_db)
    await _move_email(lock_db, NEW)
    await set_lock(uid)

    async def _cannot_clear(self, **_kwargs) -> None:
        raise RuntimeError("database is down")

    monkeypatch.setattr(AuthnzMfaRepo, "clear_mfa_config", _cannot_clear)
    # MFA is turned off inside the transaction that restores the address. On both backends the transaction wrapper
    # reports this stub's RuntimeError as its own TransactionError; a real failure is a DatabaseError and passes
    # through unwrapped.
    with pytest.raises((RuntimeError, TransactionError)):
        await clear_lock(uid, take_back=OLD)
    row = await _row(lock_db)
    assert row["security_locked_at"] is not None and bool(row["two_factor_enabled"])
    assert (row["email"], row["previous_email"]) == (NEW, OLD)  # the restore was rolled back with it


async def test_take_back_that_cannot_restore_the_address_leaves_mfa_as_it_was(lock_db, monkeypatch) -> None:
    """MFA is turned off in the transaction that restores the address. A take-back that is refused there (another
    account took the address while it ran) changes nothing, so it must not leave the account, with the newer
    address and the old password still on it, without its second factor."""
    await _mfa_on(lock_db)
    await _move_email(lock_db, NEW)
    await set_lock(lock_db.user_id)
    sweep = AuthnzApiKeysRepo.suspend_keys_created_since
    taken: dict[str, int] = {}

    async def _someone_registers_the_address_during_the_first_sweep(self, **kwargs):
        if not taken:
            taken["by"] = await _user(lock_db, "late-holder", OLD)
        return await sweep(self, **kwargs)

    monkeypatch.setattr(
        AuthnzApiKeysRepo, "suspend_keys_created_since", _someone_registers_the_address_during_the_first_sweep
    )
    with pytest.raises(TakeBackUnavailableError):
        await clear_lock(lock_db.user_id, take_back=OLD)
    row = await _row(lock_db)
    assert "by" in taken and row["security_locked_at"] is not None
    assert (row["email"], bool(row["two_factor_enabled"]), row["totp_secret"]) == (NEW, True, "synthetic")


async def test_mfa_enrolment_after_a_committed_take_back_is_refused_on_the_new_hash(lock_db) -> None:
    """What ``/auth/mfa/verify`` runs on its transaction: after a take-back the account is unlocked, so the row
    guard passes, and the password the intruder knows no longer matches."""
    from tldw_Server_API.app.core.AuthNZ.password_service import current_password_refusal

    uid, is_pg = lock_db.user_id, lock_db.backend == "postgres"
    await _move_email(lock_db, NEW)
    await set_lock(uid)
    await clear_lock(uid, take_back=OLD)
    async with lock_db.pool.transaction() as conn:
        await account_lock.assert_identity_write_allowed(conn, uid, is_postgres=is_pg)
        assert await current_password_refusal(conn, uid, OWNER_PASSWORD, is_postgres=is_pg) == "current_password_invalid"
        assert await current_password_refusal(conn, uid, "  ", is_postgres=is_pg) == "current_password_required"


async def test_a_second_take_back_to_the_restored_address_still_replaces_the_password(lock_db) -> None:
    uid = lock_db.user_id
    await _move_email(lock_db, NEW)
    await set_lock(uid)
    await clear_lock(uid, take_back=OLD)
    async with lock_db.pool.transaction() as conn:  # a password set again after the first take-back
        await PasswordService().set_password(
            uid, hash_password(OWNER_PASSWORD), conn, is_postgres=lock_db.backend == "postgres"
        )
    await _mfa_on(lock_db)  # and an authenticator enrolled with it
    assert await _password_verifies(lock_db) is True
    assert await clear_lock(uid, take_back=OLD) is not None  # the second link mailed to the same address
    row = await _row(lock_db)
    assert row["email"] == OLD and row["security_locked_at"] is None
    assert await _password_verifies(lock_db) is False
    assert (bool(row["two_factor_enabled"]), row["totp_secret"]) == (False, None)


async def _email_change_refusal(db, user_id: int, address: str) -> str | None:
    """The refusal code of a self-service change to ``address`` with the right password; None when allowed."""
    async with db.pool.transaction() as conn:
        try:
            await authorize_own_email_change(
                db_conn=conn, is_postgres=db.backend == "postgres", user_id=user_id,
                new_emails=(address,), current_password=OWNER_PASSWORD,
            )
        except EmailChangeRefused as refused:
            return refused.code
    return None


async def test_email_change_to_an_address_released_eight_days_ago_is_allowed(lock_db) -> None:
    await _move_email(lock_db, NEW)
    await lock_db.age("users", "email_changed_at", lock_db.user_id, timedelta(days=8))
    other_user_id = await _user(lock_db, "other", "other@example.com")
    assert await _email_change_refusal(lock_db, other_user_id, OLD) is None


async def test_email_change_back_to_your_own_previous_address_is_allowed(lock_db) -> None:
    await _move_email(lock_db, NEW)
    assert await _email_change_refusal(lock_db, lock_db.user_id, OLD) is None


async def test_recently_released_address_is_refused_in_any_letter_case(lock_db) -> None:
    await _move_email(lock_db, NEW)
    other_user_id = await _user(lock_db, "other", "other@example.com")
    assert await _email_change_refusal(lock_db, other_user_id, "Old@Example.COM") == "email_recently_released"


async def test_address_in_use_is_refused_in_any_letter_case(lock_db) -> None:
    """Another account's address, stored in another letter case, is refused as in use (TASK-16023)."""
    other = await _user(lock_db, "other", "other@example.com")
    await _move_email(lock_db, "Taken@Example.COM", user_id=other)  # stored as given, as an administrator's write may
    assert await _email_change_refusal(lock_db, lock_db.user_id, "taken@example.com") == "email_in_use"


async def test_email_in_use_check_ignores_letter_case(lock_db) -> None:
    repo = AuthnzUsersRepo(lock_db.pool)
    other_user_id = await _user(lock_db, "other", "other@example.com")
    assert await repo.email_in_use_by_another_user("Old@Example.COM", user_id=other_user_id) is True
    assert await repo.email_in_use_by_another_user("Old@Example.COM", user_id=lock_db.user_id) is False


# --- the blocked-owner cache (TASK-15851) -------------------------------------------------
# The first five tests, and the first of the off-the-loop tests further down, run on PostgreSQL too
# (test_account_lock_postgres.py imports them). The others stay
# SQLite-only: they exercise a first read that fails, the settings, the mode, the deadline, the fork, a reset, an
# invalidation and a thread that cannot start, none of which depends on the backend. They replace the clock and join
# threads; the off-the-loop tests further down also use real time (a 0.3 s timer, a 0.1 s wait, two upper bounds).


def _down(*_args, **_kwargs):
    raise OSError("down")


def _warnings():
    found = []
    return found, logger.add(lambda m: found.append(str(m)), level="WARNING")


def _refresh_threads():
    return [t for t in threading.enumerate() if t.name == blocked_owners.REFRESH_THREAD_NAME]


def _join_refreshes(skip=None):
    """Wait for every refresh thread except ``skip``; no test leaves one running."""
    for thread in _refresh_threads():
        if thread is not skip:
            thread.join(5)
            assert not thread.is_alive()


def _fake_clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(blocked_owners, "_monotonic", lambda: now[0])
    return now


async def test_blocked_owner_ids_lists_locked_and_deactivated_users(lock_db) -> None:
    for gone in (9, 10):  # as strings "10" sorts before "9"; the claim's keys are a string sort
        await create_authnz_test_user(
            lock_db.pool, username=f"gone{gone}", email=f"gone{gone}@example.com", is_active=False, user_id=gone
        )
    bystander = await create_authnz_test_user(lock_db.pool, username="here", email="here@example.com")
    assert await set_lock(lock_db.user_id) is not None
    ids = await asyncio.to_thread(blocked_owner_ids)
    assert ids == {lock_db.user_id, 9, 10} and bystander not in ids
    assert await asyncio.to_thread(blocked_owner_keys) == ("1", "10", "9")  # the owner is the first user, id 1


async def test_unlock_is_seen_after_the_next_read(lock_db) -> None:
    await lock_user(lock_db.user_id)
    assert await owner_blocked_async(lock_db.user_id)
    await unlock_user(lock_db.user_id)
    blocked_owners.invalidate()
    assert not await owner_blocked_async(lock_db.user_id)


async def test_a_locked_owners_queued_job_is_claimed_only_after_the_unlock(lock_db, tmp_path) -> None:
    jobs = JobManager(tmp_path / "jobs.db", backend="sqlite")  # pinned: the manager honours JOBS_DB_URL
    other = await create_authnz_test_user(lock_db.pool, username="here", email="here@example.com")
    common = {"domain": "acquire", "queue": "default", "job_type": "work", "payload": {}}
    held = jobs.create_job(owner_user_id=lock_db.user_id, **common)  # the older job
    free = jobs.create_job(owner_user_id=other, **common)
    await lock_user(lock_db.user_id)

    async def claim():
        return await asyncio.to_thread(
            jobs.acquire_next_job, domain="acquire", queue="default", lease_seconds=30, worker_id="w"
        )

    assert (await claim())["id"] == free["id"]
    assert await claim() is None
    row = jobs.get_job(held["id"])
    assert (row["status"], row["retry_count"]) == ("queued", 0)
    await unlock_user(lock_db.user_id)
    blocked_owners.invalidate()
    assert (await claim())["id"] == held["id"]


async def test_owner_blocked_reads_ids_given_as_int_or_digit_string(lock_db) -> None:
    await lock_user(lock_db.user_id)
    for value in (lock_db.user_id, str(lock_db.user_id), f" {lock_db.user_id} "):
        assert await owner_blocked_async(value)
    for value in (None, "system", "", "99999999999", "²", "1" * 5000):
        assert not await owner_blocked_async(value)


async def test_lookup_failure_keeps_the_last_set_and_logs(lock_db, monkeypatch) -> None:
    await lock_user(lock_db.user_id)
    assert await owner_blocked_async(lock_db.user_id)
    found, sink = _warnings()
    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", _down)
    blocked_owners.invalidate()
    try:
        assert await owner_blocked_async(lock_db.user_id)
        _join_refreshes()  # the refresh thread logs after it has woken the caller
    finally:
        logger.remove(sink)
    assert any("not refreshed" in w and "OSError" in w for w in found)


async def test_on_the_event_loop_the_read_runs_in_a_background_thread(lock_db, monkeypatch) -> None:
    await lock_user(lock_db.user_id)
    loop_thread, threads = threading.get_ident(), []
    real = users_repo.read_blocked_user_ids_sync

    def _recording(*args, **kwargs):
        threads.append(threading.get_ident())
        return real(*args, **kwargs)

    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", _recording)
    blocked_owners.reset()  # on PostgreSQL the app's lifespan (tests/AuthNZ/conftest.py:1404) may have read already
    assert blocked_owner_keys() is None  # the first read for this key, asked on the loop
    _join_refreshes()
    assert blocked_owner_keys() == (str(lock_db.user_id),)
    assert threads and loop_thread not in threads


async def test_first_lookup_failure_pauses_nothing_and_logs(lock_db, monkeypatch) -> None:
    await lock_user(lock_db.user_id)
    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", _down)
    found, sink = _warnings()
    try:
        assert await asyncio.to_thread(blocked_owner_ids) == frozenset()
        _join_refreshes()  # the refresh thread logs after it has woken the caller
    finally:
        logger.remove(sink)
    assert any("Background pause off" in w and "OSError" in w for w in found)


async def test_settings_that_do_not_load_pause_nothing_and_log(lock_db, monkeypatch) -> None:
    def _no_settings():
        raise ValueError("JWT_SECRET_KEY must be set")

    monkeypatch.setattr(blocked_owners, "get_settings", _no_settings)
    found, sink = _warnings()
    try:
        assert await asyncio.to_thread(blocked_owner_ids) == frozenset()
        assert blocked_owner_keys() == ()  # on the loop: never None, so a claim is not held
    finally:
        logger.remove(sink)
    assert any("ValueError" in w for w in found)


async def test_single_user_mode_reads_nothing(lock_db, monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", lambda *a, **k: calls.append(1) or frozenset({1}))
    monkeypatch.setenv("AUTH_MODE", "single_user")
    reset_settings()
    assert await asyncio.to_thread(blocked_owner_ids) == frozenset()
    assert await asyncio.to_thread(blocked_owner_keys) == ()
    assert blocked_owner_keys() == ()  # called on the loop: not None, so single-user claims never back off
    assert not calls


def _hung_reader(release: threading.Event, then, entered: threading.Event | None = None):
    """A reader that sets ``entered`` when called, then hangs until ``release``."""
    def _read(*args, **kwargs):
        if entered is not None:
            entered.set()
        release.wait(10)
        return then(*args, **kwargs)

    return _read


async def test_a_hung_first_read_stops_holding_claims_after_its_deadline(lock_db, monkeypatch) -> None:
    await lock_user(lock_db.user_id)
    release, now = threading.Event(), _fake_clock(monkeypatch)
    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", _hung_reader(release, users_repo.read_blocked_user_ids_sync))
    found, sink = _warnings()
    try:
        assert blocked_owner_keys() is None
        now[0] += blocked_owners.READ_DEADLINE_SECONDS + 0.1
        assert blocked_owner_keys() == () and blocked_owner_keys() == ()
    finally:
        release.set()
        _join_refreshes()
        logger.remove(sink)
    assert sum("Background pause not applied yet" in w for w in found) == 1


async def test_a_caller_off_the_loop_warns_once_when_its_wait_on_the_first_read_times_out(lock_db, monkeypatch) -> None:
    await lock_user(lock_db.user_id)
    release = threading.Event()
    _fake_clock(monkeypatch)  # stands still: the hung read is never abandoned
    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", _hung_reader(release, lambda *_a, **_k: frozenset()))
    monkeypatch.setattr(blocked_owners, "READ_DEADLINE_SECONDS", 0.01)  # the wait's own timeout, in real time
    found, sink = _warnings()
    try:
        assert blocked_owner_keys() is None  # on the loop: the first read starts in a thread, and hangs
        for _ in range(2):  # off the loop: each call waits for the hung read, times out, and goes on unblocked
            assert await asyncio.to_thread(blocked_owner_ids) == frozenset()
    finally:
        release.set()
        _join_refreshes()
        logger.remove(sink)
    assert sum("Background pause not applied yet" in w for w in found) == 1


async def test_a_late_first_read_applies_when_it_finishes(lock_db, monkeypatch) -> None:
    await lock_user(lock_db.user_id)
    first_release, now = threading.Event(), _fake_clock(monkeypatch)
    entered = threading.Event()
    real = users_repo.read_blocked_user_ids_sync
    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", _hung_reader(first_release, real, entered))
    assert blocked_owner_keys() is None
    [first] = _refresh_threads()
    try:
        assert entered.wait(5)  # the first thread is in its read
        now[0] += blocked_owners.READ_DEADLINE_SECONDS + 0.1
        assert blocked_owner_keys() == ()  # past the deadline: claims go on with nothing blocked
        assert len(_refresh_threads()) == 1  # and no second refresh: a hung one is replaced only after 30 s
        first_release.set()
        first.join(5)
        assert blocked_owner_keys() == (str(lock_db.user_id),)  # the first read finished late and still applied
    finally:
        first_release.set()
        _join_refreshes()


async def test_a_refresh_after_a_hung_one_applies(lock_db, monkeypatch) -> None:
    await lock_user(lock_db.user_id)
    release, entered, now = threading.Event(), threading.Event(), _fake_clock(monkeypatch)
    real = users_repo.read_blocked_user_ids_sync
    hung_reader = _hung_reader(release, lambda *_a, **_k: frozenset(), entered)
    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", hung_reader)
    assert blocked_owner_keys() is None
    [hung] = _refresh_threads()
    try:
        assert entered.wait(5)  # the hung thread holds the hung reader before the real one replaces it
        now[0] += blocked_owners.BLOCKED_OWNER_CACHE_SECONDS
        monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", real)
        assert blocked_owner_keys() == ()  # 30 s on: the hung refresh is abandoned and a second one starts
        _join_refreshes(skip=hung)
        assert blocked_owner_keys() == (str(lock_db.user_id),)  # the second refresh stored while the first hangs
    finally:
        release.set()
        hung.join(5)
    assert blocked_owner_keys() == (str(lock_db.user_id),)  # the hung refresh's late frozenset() was dropped


async def test_a_forked_child_starts_its_own_refresh(lock_db, monkeypatch) -> None:
    await lock_user(lock_db.user_id)
    release, entered = threading.Event(), threading.Event()
    real = users_repo.read_blocked_user_ids_sync
    hung_reader = _hung_reader(release, lambda *_a, **_k: frozenset(), entered)
    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", hung_reader)
    assert blocked_owner_keys() is None  # a refresh is now running in a thread the "child" will not have
    [parent] = _refresh_threads()
    try:
        assert entered.wait(5)  # the parent's thread holds the hung reader before the real one replaces it
        blocked_owners._after_fork_in_child()
        monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", real)
        blocked_owner_keys()  # the parent's mark is gone, so this starts the child's own refresh
        _join_refreshes(skip=parent)
        assert blocked_owner_keys() == (str(lock_db.user_id),)
    finally:
        release.set()
        parent.join(5)
    assert blocked_owner_keys() == (str(lock_db.user_id),)  # the parent's refresh, released late, stored nothing


@pytest.mark.parametrize("drop", ["reset", "_after_fork_in_child"])
async def test_a_refresh_started_before_a_reset_never_stores(lock_db, monkeypatch, drop) -> None:
    await lock_user(lock_db.user_id)
    first_release, second_release, entered = threading.Event(), threading.Event(), threading.Event()
    _fake_clock(monkeypatch)
    real = users_repo.read_blocked_user_ids_sync
    first_reader = _hung_reader(first_release, lambda *_a, **_k: frozenset(), entered)
    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", first_reader)
    assert blocked_owner_keys() is None
    [first] = _refresh_threads()
    try:
        assert entered.wait(5)  # the first thread holds the first reader before the second replaces it
        getattr(blocked_owners, drop)()
        monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", _hung_reader(second_release, real))
        assert blocked_owner_keys() is None  # the first read after the reset starts, and hangs
        first_release.set()
        first.join(5)
        assert blocked_owner_keys() is None  # the earlier refresh's late frozenset() was dropped: still pending
    finally:
        first_release.set()
        second_release.set()
        _join_refreshes()
    assert blocked_owner_keys() == (str(lock_db.user_id),)


@pytest.mark.parametrize("held_read_fails", [False, True], ids=["read-stores", "read-fails"])
async def test_an_invalidation_during_a_refresh_makes_the_next_call_read_again(
    lock_db, monkeypatch, held_read_fails
) -> None:
    has_read, release, reads = threading.Event(), threading.Event(), []
    _fake_clock(monkeypatch)
    real = users_repo.read_blocked_user_ids_sync

    def _held_after_reading(*args, **kwargs):
        ids = real(*args, **kwargs)
        reads.append(ids)
        has_read.set()
        release.wait(10)
        if held_read_fails and len(reads) == 1:
            raise OSError("down")  # a failed read invalidated meanwhile starts no 30-second back-off
        return ids

    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", _held_after_reading)
    try:
        assert blocked_owner_keys() is None
        assert has_read.wait(5)  # the refresh has read the set from before the lock
        assert await set_lock(lock_db.user_id) is not None  # set_lock invalidates while that refresh is held
        release.set()
        _join_refreshes()
        assert blocked_owner_keys() == ()  # the pre-lock set is stored but stale: this call starts a second read
    finally:
        release.set()
        _join_refreshes()
    assert blocked_owner_keys() == (str(lock_db.user_id),)
    assert len(reads) == 2


async def test_a_refresh_thread_that_cannot_start_raises_nothing_and_leaves_no_mark(lock_db, monkeypatch) -> None:
    await lock_user(lock_db.user_id)
    now = _fake_clock(monkeypatch)

    def _cannot_start(_thread):
        raise RuntimeError("can't start new thread")

    found, sink = _warnings()
    try:
        with monkeypatch.context() as patched:
            patched.setattr(threading.Thread, "start", _cannot_start)
            assert blocked_owner_keys() is None  # nothing raised into the caller; the first read is still pending
            assert blocked_owner_keys() is None  # within 30 s: no second attempt, so no second warning
    finally:
        logger.remove(sink)
    assert sum("did not start" in w and "RuntimeError" in w for w in found) == 1
    assert blocked_owner_keys() is None and not _refresh_threads()  # still backing off
    now[0] += blocked_owners.BLOCKED_OWNER_CACHE_SECONDS
    assert blocked_owner_keys() == ()  # no running mark was left: the retry starts (the first read is past due)
    _join_refreshes()
    assert blocked_owner_keys() == (str(lock_db.user_id),)


# Off the event loop (TASK-15852): the read still never runs on the caller's thread. The caller waits for the
# refresh thread, for the rest of the deadline at most, and not at all for a read that is already hung.


async def test_off_the_loop_reads_run_in_the_refresh_thread_and_see_a_lock_set_just_before(lock_db, monkeypatch) -> None:
    names, has_read, release = [], threading.Event(), threading.Event()
    real = users_repo.read_blocked_user_ids_sync

    def _recording_and_held_once(*args, **kwargs):
        names.append(threading.current_thread().name)
        ids = real(*args, **kwargs)
        if len(names) == 1:  # the first read is held after it has read the set from before the lock
            has_read.set()
            release.wait(10)
        return ids

    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", _recording_and_held_once)
    monkeypatch.setattr(blocked_owners, "READ_DEADLINE_SECONDS", 60.0)  # a slow runner must not run out the wait
    blocked_owners.reset()  # on PostgreSQL the app's lifespan may have read already
    try:
        assert blocked_owner_keys() is None  # the first read starts, and is held after reading
        assert has_read.wait(5)
        assert await set_lock(lock_db.user_id) is not None  # invalidates while that read is in flight
        threading.Timer(0.3, release.set).start()  # lets the callers below reach their wait first
        # Two callers: both waited for the stale read; one starts the second read and the other joins it.
        assert await asyncio.gather(
            owner_blocked_async(lock_db.user_id), owner_blocked_async(lock_db.user_id)
        ) == [True, True]
    finally:
        release.set()
        _join_refreshes()
    assert len(names) == 2 and set(names) == {blocked_owners.REFRESH_THREAD_NAME}


async def test_callers_off_the_loop_return_at_once_while_a_refresh_hangs(lock_db, monkeypatch) -> None:
    release, now = threading.Event(), _fake_clock(monkeypatch)
    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", _hung_reader(release, lambda *_a, **_k: frozenset()))
    try:
        assert blocked_owner_keys() is None
        now[0] += blocked_owners.READ_DEADLINE_SECONDS + 0.1
        started = time.perf_counter()
        assert await asyncio.to_thread(blocked_owner_ids) == frozenset()
        assert time.perf_counter() - started < 4.0  # before the change this caller ran the hung read itself: 10 s
        assert len(_refresh_threads()) == 1
    finally:
        release.set()
        _join_refreshes()


async def test_an_off_loop_caller_waits_only_for_the_rest_of_the_deadline(lock_db, monkeypatch) -> None:
    release, now = threading.Event(), _fake_clock(monkeypatch)
    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", _hung_reader(release, lambda *_a, **_k: frozenset()))
    try:
        assert blocked_owner_keys() is None
        now[0] += blocked_owners.READ_DEADLINE_SECONDS - 0.1  # 0.1 s of the read's deadline is left
        started = time.perf_counter()
        assert await asyncio.to_thread(blocked_owner_ids) == frozenset()
        assert time.perf_counter() - started < 4.0  # before the change it waited the whole 5 s again
    finally:
        release.set()
        _join_refreshes()


async def test_a_hung_refresh_is_replaced_at_most_once_per_cache_period(lock_db, monkeypatch) -> None:
    release, now = threading.Event(), _fake_clock(monkeypatch)
    start = now[0]
    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", _hung_reader(release, lambda *_a, **_k: frozenset()))
    try:
        blocked_owner_keys()
        for offset, threads in ((5.1, 1), (29.9, 1), (30.0, 2), (59.9, 2), (60.0, 3)):
            now[0] = start + offset
            blocked_owner_keys()
            assert len(_refresh_threads()) == threads, offset
    finally:
        release.set()
        _join_refreshes()


async def test_off_the_loop_a_refresh_thread_that_cannot_start_reads_nothing(lock_db, monkeypatch) -> None:
    await lock_user(lock_db.user_id)
    reads, original_start = [], threading.Thread.start
    monkeypatch.setattr(users_repo, "read_blocked_user_ids_sync", lambda *a, **k: reads.append(1) or frozenset({1}))

    def _start(thread):  # only the refresh thread fails; the executor's own threads still start
        if thread.name == blocked_owners.REFRESH_THREAD_NAME:
            raise RuntimeError("can't start new thread")
        return original_start(thread)

    found, sink = _warnings()
    try:
        with monkeypatch.context() as patched:
            patched.setattr(threading.Thread, "start", _start)
            assert await asyncio.to_thread(blocked_owner_ids) == frozenset()
    finally:
        logger.remove(sink)
    assert reads == [] and any("did not start" in w for w in found)


# --- the audit write (SQLite only: tests/AuthNZ/conftest.py stubs audit for PostgreSQL tests) ------


async def test_audit_service_that_cannot_start_does_not_fail_the_caller(owner_db, monkeypatch) -> None:
    async def _cannot_start(user_id: int):
        raise ServiceInitializationError("audit service unavailable")

    monkeypatch.setattr(api_key_audit, "_get_or_create_audit_service", _cannot_start)
    assert await write_account_audit(AuditEventType.AUTH_ACCOUNT_LOCKED, user_id=owner_db.user_id) is None


@pytest.mark.real_audit
async def test_audit_event_is_written_and_reads_back(owner_db, real_audit_service) -> None:
    await write_account_audit(
        AuditEventType.AUTH_ACCOUNT_LOCKED, user_id=owner_db.user_id, session_id=41, metadata={"via": "test"}
    )
    service = await api_key_audit._get_or_create_audit_service(owner_db.user_id)
    events = await service.query_events(user_id=str(owner_db.user_id), event_types=[AuditEventType.AUTH_ACCOUNT_LOCKED])
    assert [(event["event_type"], event["context_session_id"]) for event in events] == [("auth.account.locked", "41")]


async def test_take_back_removes_telegram_links_bound_since_its_window(lock_db) -> None:
    repo = TelegramRuntimeRepo(db_pool=lock_db.pool)
    await repo.ensure_tables()
    await repo.upsert_actor_link(scope_type="org", scope_id=1, telegram_user_id=11, auth_user_id=lock_db.user_id)
    await repo.upsert_actor_link(
        scope_type="org", scope_id=1, telegram_user_id=12, auth_user_id=lock_db.user_id,
        now=datetime.now(timezone.utc) - timedelta(days=30),
    )
    await repo.upsert_actor_link(scope_type="org", scope_id=1, telegram_user_id=13, auth_user_id=lock_db.user_id + 1000)
    await repo.create_pairing_code(
        pairing_code="ABCD1234", scope_type="org", scope_id=1, auth_user_id=lock_db.user_id,
        expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
    )
    removed = await repo.delete_actor_links_for_user_since(
        auth_user_id=lock_db.user_id, since=datetime.now(timezone.utc) - timedelta(days=8)
    )
    links = await repo.list_actor_links(scope_type="org", scope_id=1)
    assert removed == 1 and sorted(link["telegram_user_id"] for link in links) == [12, 13]
    assert await repo.consume_pairing_code("ABCD1234", scope_type="org", scope_id=1) is None
