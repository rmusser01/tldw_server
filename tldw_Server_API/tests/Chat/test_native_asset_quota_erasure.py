"""Original quota terminals preserve unrelated charge and prohibit old key reuse."""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import closing
from dataclasses import asdict, replace
from datetime import UTC, datetime
from urllib.parse import quote
from uuid import uuid4

import aiosqlite
import asyncpg
import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import execution_json
from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError
from tldw_Server_API.app.core.AuthNZ.migrations import apply_authnz_migrations
from tldw_Server_API.app.core.AuthNZ.native_quota_erasure_schema import require_native_quota_erasure_catalog
from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import (
    AuthnzNativeStorageRepo,
    NativeStorageUnavailable,
    original_quota_json,
)
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.DB_Management.chacha.native_erasure_types import ErasedAssetIdentity, ErasedAssetReceipt
from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import (
    NativeQuotaConflictError,
    NativeQuotaOwner,
    NativeQuotaReservationStore,
)
from tldw_Server_API.app.services.storage_quota_service import StorageQuotaService
from tldw_Server_API.tests.Chat.test_native_asset_erasure_metadata import _identity
from tldw_Server_API.tests.DB_Management.test_native_erasure_epochs import sqlite_receipt_setup as sqlite_receipt_setup
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user, unmanaged_authnz_pg_connection

pytestmark = pytest.mark.integration


def test_sqlite_quota_upgrade_preserves_114_and_legacy_rows(tmp_path):
    path = tmp_path / "authnz.db"
    apply_authnz_migrations(path, target_version=114)
    with closing(sqlite3.connect(path)) as conn, conn:
        predecessor = conn.execute("SELECT * FROM schema_migrations WHERE version IN (113,114) ORDER BY version").fetchall()
        assert len(predecessor) == 2
        conn.execute(
            "INSERT INTO native_chat_quota_reservations "
            "(user_id,user_uuid,owner_key,candidate_key,scope_type,size_bytes,state) VALUES (?,?,?,?,?,?,?)",
            (23, "older-account", "native:older", "older-candidate", "global", 57, "active"),
        )

    apply_authnz_migrations(path, target_version=115)
    apply_authnz_migrations(path, target_version=115)
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT * FROM schema_migrations WHERE version IN (113,114) ORDER BY version").fetchall() == predecessor
        assert conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone() == (115,)
        assert conn.execute(
            "SELECT user_uuid,owner_key,size_bytes,state,original_quota_json FROM native_chat_quota_reservations "
            "WHERE user_id=23 AND candidate_key='older-candidate'",
        ).fetchone() == ("older-account", "native:older", 57, "active", None)


@pytest.mark.asyncio
async def test_sqlite_memory_preserves_existing_native_reservation_service():
    pool = DatabasePool(get_settings().model_copy(update={"DATABASE_URL": "sqlite:///:memory:"}))
    try:
        await pool.initialize()
        user_id = await ensure_test_user(pool, "memory-quota", "memory-quota@example.test")
        user = await pool.fetchone("SELECT uuid FROM users WHERE id = ?", user_id)
        owner = NativeQuotaOwner(user_id, "native:memory", str(user["uuid"]))
        quota = StorageQuotaService(pool)

        created = await quota.reserve_native_bytes(owner, "memory-candidate", 57)
        assert await quota.resolve_native_reservation(owner, "memory-candidate") == created
        assert (await quota.release_native_bytes(owner, "memory-candidate")).state == "released"
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_sqlite_existing_ledger_refuses_to_serve_without_terminal_guards(sqlite_receipt_setup):
    established = sqlite_receipt_setup["pool"]
    with closing(sqlite3.connect(established.db_path)) as conn, conn:
        conn.execute("DROP TRIGGER native_quota_erased_delete")

    pool = DatabasePool(established.settings)
    try:
        with pytest.raises(DatabaseError):
            await pool.initialize()
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_sqlite_registered_quota_read_refuses_missing_guard(sqlite_receipt_setup):
    pool = sqlite_receipt_setup["pool"]
    subject = await AuthnzNativeStorageRepo(pool).resolve_original_chat_subject(
        client_id=str(sqlite_receipt_setup["user_id"]),
        owner_namespace_id=sqlite_receipt_setup["db"].capture_chat_write_admission().owner_namespace_id,
    )

    async def remove_guard():
        with closing(sqlite3.connect(pool.db_path)) as conn, conn:
            conn.execute("DROP TRIGGER native_quota_erased_delete")

    await _assert_registered_quota_read_requires_guard(pool, subject, remove_guard)


@pytest.mark.asyncio
async def test_postgres_registered_quota_read_refuses_missing_guard(pg_database_config):
    pool = _postgres_quota_pool(pg_database_config)
    try:
        await pool.initialize()
        subject, _ = await _postgres_quota_identity(pool)

        async def remove_guard():
            async with unmanaged_authnz_pg_connection(pg_database_config.pg_database) as conn:
                await conn.execute("DROP TRIGGER native_quota_erased_delete ON public.native_chat_quota_erased_reservations")

        await _assert_registered_quota_read_requires_guard(pool, subject, remove_guard)
    finally:
        await pool.close()


async def _assert_registered_quota_read_requires_guard(pool, subject, remove_guard):
    user_uuid = await pool.fetchval("SELECT uuid FROM users WHERE id = ?", subject.user_id)
    owner = NativeQuotaOwner(subject.user_id, "native:original", str(user_uuid))
    key = "candidate-one"
    original = await StorageQuotaService(pool).reserve_native_bytes(owner, key, 13, chat_subject=subject)
    ledger = NativeQuotaReservationStore(pool)
    stamp = original_quota_json(subject.owner_namespace_id, subject.user_pool_id, (subject.user_pool_id,))
    assert await ledger.resolve_registered(owner, key, subject) == (original, stamp)

    # Damage the already-initialized disposable catalog after the original allocation exists.
    await remove_guard()
    with pytest.raises(NativeStorageUnavailable, match="native_quota_erasure_catalog_unqualified"):
        await ledger.resolve_registered(owner, key, subject)
    assert await ledger.resolve(owner, key) == original


@pytest.mark.asyncio
@pytest.mark.parametrize("statement", [
    "CREATE TEMP TABLE NATIVE_CHAT_QUOTA_ERASED_RESERVATIONS (user_id INTEGER)",
    "CREATE TEMP VIEW Native_Chat_Quota_Reservations AS SELECT 1 AS user_id",
])
async def test_sqlite_quota_catalog_rejects_case_insensitive_temp_shadow(sqlite_receipt_setup, statement):
    async with aiosqlite.connect(sqlite_receipt_setup["pool"].db_path) as conn:
        await require_native_quota_erasure_catalog(conn, postgres=False)
        await conn.execute(statement)
        with pytest.raises(RuntimeError, match="native_quota_erasure_catalog_unqualified"):
            await require_native_quota_erasure_catalog(conn, postgres=False)


@pytest.mark.asyncio
async def test_postgres_quota_terminal_catalog_installs_on_official_store(pg_database_config):
    """Use the official disposable backend to qualify PG's installed guard bodies."""
    from tldw_Server_API.app.core.AuthNZ.native_quota_erasure_schema import install_native_quota_erasure_pg
    from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import native_quota_schema_statements

    config = pg_database_config
    connection = await asyncpg.connect(
        host=config.pg_host, port=config.pg_port, user=config.pg_user, password=config.pg_password,
        database=config.pg_database,
    )
    try:
        async with connection.transaction():
            for statement in native_quota_schema_statements(postgres=True):
                await connection.execute(statement)
            await install_native_quota_erasure_pg(connection)
            await install_native_quota_erasure_pg(connection)
    finally:
        await connection.close()


@pytest.mark.asyncio
async def test_original_quota_terminal_refuses_reuse_and_keeps_unrelated_charge(sqlite_receipt_setup, monkeypatch):
    pool = sqlite_receipt_setup["pool"]
    db = sqlite_receipt_setup["db"]
    user_id = sqlite_receipt_setup["user_id"]
    native = AuthnzNativeStorageRepo(pool)
    namespace = db.capture_chat_write_admission().owner_namespace_id
    subject = await native.resolve_original_chat_subject(client_id=str(user_id), owner_namespace_id=namespace)
    identity = replace(
        _identity(db, 1),
        client_id=str(user_id),
        user_pool_id=subject.user_pool_id,
        pool_ids=(subject.user_pool_id,),
    )
    await _assert_quota_terminal(pool, subject, identity, monkeypatch=monkeypatch)


@pytest.mark.asyncio
async def test_sqlite_verified_cleanup_releases_before_reserve(sqlite_receipt_setup):
    pool = sqlite_receipt_setup["pool"]
    db = sqlite_receipt_setup["db"]
    user_id = sqlite_receipt_setup["user_id"]
    native = AuthnzNativeStorageRepo(pool)
    namespace = db.capture_chat_write_admission().owner_namespace_id
    subject = await native.resolve_original_chat_subject(client_id=str(user_id), owner_namespace_id=namespace)
    identity = replace(
        _identity(db, 1),
        client_id=str(user_id),
        user_pool_id=subject.user_pool_id,
        pool_ids=(subject.user_pool_id,),
    )
    await _assert_verified_release_before_reserve(pool, subject, identity)


@pytest.mark.asyncio
async def test_sqlite_terminal_requires_original_allocation_absent(sqlite_receipt_setup):
    pool = sqlite_receipt_setup["pool"]
    db = sqlite_receipt_setup["db"]
    native = AuthnzNativeStorageRepo(pool)
    token = db.capture_chat_write_admission()
    subject = await native.resolve_original_chat_subject(
        client_id=token.client_id, owner_namespace_id=token.owner_namespace_id,
    )
    identity = replace(
        _identity(db, 1), client_id=subject.client_id, user_pool_id=subject.user_pool_id,
        pool_ids=(subject.user_pool_id,),
    )
    await _assert_incomplete_terminal_is_refused(pool, subject, identity)


@pytest.mark.asyncio
async def test_postgres_terminal_requires_original_allocation_absent(pg_database_config):
    pool = _postgres_quota_pool(pg_database_config)
    try:
        await pool.initialize()
        subject, identity = await _postgres_quota_identity(pool)
        await _assert_incomplete_terminal_is_refused(
            pool, subject, identity, pg_database=pg_database_config.pg_database,
        )
    finally:
        await pool.close()


async def _assert_incomplete_terminal_is_refused(pool, subject, identity, *, pg_database=None):
    native = AuthnzNativeStorageRepo(pool)
    quota = StorageQuotaService(pool)
    user_uuid = await pool.fetchval("SELECT uuid FROM users WHERE id=?", subject.user_id)
    owner = NativeQuotaOwner(subject.user_id, "native:original", str(user_uuid))
    key = identity.quota_reservation_key
    await quota.reserve_native_bytes(owner, key, 13, chat_subject=subject)
    await quota.release_native_bytes(owner, key)
    stamp = original_quota_json(subject.owner_namespace_id, subject.user_pool_id, identity.pool_ids)
    # Commit a deliberately incomplete terminal transition in the disposable ledger.
    statement = (
        "INSERT INTO native_chat_quota_erased_reservations "
        "(user_id,candidate_key,original_quota_json,identity_json,receipt_version,erased_at) "
        "VALUES (?,?,?,?,'native-erased-v1',?)"
    )
    args = (
        subject.user_id, key, stamp, execution_json(asdict(identity)), datetime.now(UTC).isoformat(),
    )
    if pg_database is None:
        await pool.execute(statement, *args)
    else:
        async with unmanaged_authnz_pg_connection(pg_database) as conn:
            await native._execute(conn, statement, *args)
    with pytest.raises(NativeStorageUnavailable, match="native_reservation_identity_mismatch"):
        await native.resolve_erased_reservation(identity)
    assert await pool.fetchval(
        "SELECT size_bytes FROM native_chat_quota_reservations WHERE user_id=? AND candidate_key=?",
        subject.user_id, key,
    ) == 13


@pytest.mark.asyncio
async def test_postgres_verified_cleanup_releases_before_reserve(pg_database_config):
    pool = _postgres_quota_pool(pg_database_config)
    try:
        await pool.initialize()
        subject, identity = await _postgres_quota_identity(pool)
        await _assert_verified_release_before_reserve(pool, subject, identity)
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_sqlite_reused_scope_excludes_retired_pool_charges(sqlite_receipt_setup):
    pool = sqlite_receipt_setup["pool"]
    subject = await AuthnzNativeStorageRepo(pool).resolve_original_chat_subject(
        client_id=str(sqlite_receipt_setup["user_id"]),
        owner_namespace_id=sqlite_receipt_setup["db"].capture_chat_write_admission().owner_namespace_id,
    )
    await _assert_reused_scope_excludes_retired_pool_charges(pool, subject)


@pytest.mark.asyncio
async def test_postgres_reused_scope_excludes_retired_pool_charges(pg_database_config):
    pool = _postgres_quota_pool(pg_database_config)
    try:
        await pool.initialize()
        subject, _ = await _postgres_quota_identity(pool)
        await _assert_reused_scope_excludes_retired_pool_charges(pool, subject)
    finally:
        await pool.close()


async def _assert_reused_scope_excludes_retired_pool_charges(pool, subject):
    from tldw_Server_API.app.core.AuthNZ.membership_writer import TrustedMembershipReason, TrustedMembershipWriteContext
    from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo

    user_id = subject.user_id
    user_uuid = await pool.fetchval("SELECT uuid FROM users WHERE id = ?", user_id)
    quota = StorageQuotaService(pool)
    ledger = NativeQuotaReservationStore(pool)
    memberships = AuthnzOrgsTeamsRepo(pool)
    context = TrustedMembershipWriteContext(TrustedMembershipReason.BOOTSTRAP)
    org_id = (await memberships.create_organization(name="Retired quota organization"))["id"]
    team_id = (await memberships.create_team(org_id=org_id, name="Retired quota team"))["id"]
    await memberships.add_org_member(org_id=org_id, user_id=user_id, context=context)
    await memberships.add_team_member(team_id=team_id, user_id=user_id, context=context)
    owner = NativeQuotaOwner(user_id, "native:scoped", str(user_uuid), org_id=org_id, team_id=team_id)

    await quota.reserve_native_bytes(owner, "original-scope", 13, chat_subject=subject)
    await quota.reserve_native_bytes(owner, "legacy-scope", 3)
    assert await ledger.usage(org_id=org_id) == await ledger.usage(team_id=team_id) == {"bytes": 16, "count": 2}
    await pool.execute(
        "UPDATE native_storage_pools SET org_id = NULL, team_id = NULL, retired_at = ? WHERE org_id = ? OR team_id = ?",
        datetime.now(UTC).isoformat(), org_id, team_id,
    )
    # The old bindings have detached. A new stamped allocation for the same
    # numeric scope IDs gets fresh pool identities on the real reserve path.
    await quota.reserve_native_bytes(owner, "replacement-scope", 5, chat_subject=subject)

    assert await ledger.usage(org_id=org_id) == await ledger.usage(team_id=team_id) == {"bytes": 8, "count": 2}
    assert await quota.native_usage(user_id) == {"bytes": 21, "count": 3}


async def _assert_verified_release_before_reserve(pool, subject, identity):
    quota = StorageQuotaService(pool)
    user_uuid = await pool.fetchval("SELECT uuid FROM users WHERE id = ?", subject.user_id)
    owner = NativeQuotaOwner(subject.user_id, "native:original", str(user_uuid))
    key = identity.quota_reservation_key
    physical_ack = ErasedAssetReceipt(identity, physical_erased=True, quota_erased=False)
    expected_stamp = original_quota_json(subject.owner_namespace_id, subject.user_pool_id, identity.pool_ids)
    assert await quota.release_native_bytes(owner, key) is None

    with pytest.raises(NativeStorageUnavailable, match="native_physical_erasure_unconfirmed"):
        await quota.release_verified_native_bytes(
            owner, 13, identity, physical_ack=replace(physical_ack, physical_erased=False),
        )
    false_pool = replace(identity, user_pool_id=uuid4().hex)
    false_pool = replace(false_pool, pool_ids=(false_pool.user_pool_id,))
    with pytest.raises(NativeQuotaConflictError, match="native_quota_original_identity_mismatch"):
        await quota.release_verified_native_bytes(
            owner, 13, false_pool, physical_ack=replace(physical_ack, identity=false_pool),
        )
    with pytest.raises(NativeQuotaConflictError, match="native_quota_original_identity_mismatch"):
        await quota.release_verified_native_bytes(
            owner, 13, identity, physical_ack=physical_ack, expected_stamp=expected_stamp,
        )
    assert await quota.resolve_native_reservation(owner, key) is None

    released = await quota.release_verified_native_bytes(owner, 13, identity, physical_ack=physical_ack)
    assert released.state == "released"
    assert await quota.reserve_native_bytes(owner, key, 13, chat_subject=subject) == released
    assert await quota.release_verified_native_bytes(
        owner, 13, identity, physical_ack=physical_ack, expected_stamp=expected_stamp,
    ) == released
    assert await quota.native_usage(subject.user_id) == {"bytes": 0, "count": 0}
    settled = await quota.erase_released_reservation(identity, physical_ack=physical_ack)
    assert settled == ErasedAssetReceipt(identity, physical_erased=True, quota_erased=True)

    surviving = replace(identity, candidate_id="older-unknown", quota_reservation_key="older-unknown")
    await quota.reserve_native_bytes(owner, surviving.quota_reservation_key, 13)
    with pytest.raises(NativeQuotaConflictError, match="native_quota_original_identity_mismatch"):
        await quota.release_verified_native_bytes(
            owner, 13, surviving, physical_ack=replace(physical_ack, identity=surviving),
        )
    assert (await quota.resolve_native_reservation(owner, surviving.quota_reservation_key)).state == "active"
    assert await quota.native_usage(subject.user_id) == {"bytes": 13, "count": 1}


@pytest.mark.asyncio
async def test_postgres_quota_terminal_retains_original_attribution(pg_database_config):
    pool = _postgres_quota_pool(pg_database_config)
    try:
        await pool.initialize()
        assert pool.pool is not None
        subject, identity = await _postgres_quota_identity(pool)
        await _assert_quota_terminal(pool, subject, identity)
    finally:
        await pool.close()


@pytest.mark.asyncio
async def test_postgres_quota_insert_cannot_reuse_key_after_waiting_for_terminal_commit(pg_database_config):
    """Exercise the final uniqueness wait after an INSERT took its first MVCC snapshot."""
    config = pg_database_config
    pool = _postgres_quota_pool(config)
    try:
        await pool.initialize()
        subject, identity = await _postgres_quota_identity(pool)
        user_uuid = await pool.fetchval("SELECT uuid FROM users WHERE id = ?", subject.user_id)
        owner = NativeQuotaOwner(subject.user_id, "native:original", str(user_uuid))
        quota = StorageQuotaService(pool)
        key = identity.quota_reservation_key
        await quota.reserve_native_bytes(owner, key, 13, chat_subject=subject)
        await quota.release_native_bytes(owner, key)

        waiting = None
        async with (
            unmanaged_authnz_pg_connection(config.pg_database) as terminal,
            unmanaged_authnz_pg_connection(config.pg_database) as writer,
            unmanaged_authnz_pg_connection(config.pg_database) as observer,
        ):
            try:
                async with terminal.transaction(isolation="read_committed"):
                    native = AuthnzNativeStorageRepo(pool)
                    user_id, original_json, identity_json = native._erased_reservation_scope(identity)
                    await terminal.execute(
                        "INSERT INTO native_chat_quota_erased_reservations "
                        "(user_id,candidate_key,original_quota_json,identity_json,receipt_version,erased_at) "
                        "VALUES ($1,$2,$3,$4,'native-erased-v1',$5)",
                        user_id, key, original_json, identity_json, datetime.now(UTC).isoformat(),
                    )
                    await terminal.execute(
                        "DELETE FROM native_chat_quota_reservations WHERE user_id=$1 AND candidate_key=$2",
                        user_id, key,
                    )
                    waiting = asyncio.create_task(writer.execute(
                        "INSERT INTO native_chat_quota_reservations "
                        "(user_id,user_uuid,owner_key,candidate_key,scope_type,size_bytes,state) "
                        "VALUES ($1,$2,$3,$4,'global',13,'active')",
                        user_id, str(user_uuid), owner.owner_key, key,
                    ))
                    async with asyncio.timeout(10):
                        while terminal.get_server_pid() not in await observer.fetchval(
                            "SELECT pg_blocking_pids($1)", writer.get_server_pid(),
                        ):
                            if waiting.done():
                                pytest.fail("The writer did not wait on the reservation's unique key")
                            await asyncio.sleep(0.01)
                    await quota.reserve_native_bytes(owner, "unrelated", 19)
                with pytest.raises(asyncpg.RaiseError, match="native_reservation_erased"):
                    await asyncio.wait_for(waiting, timeout=10)
            finally:
                if waiting is not None:
                    if not waiting.done():
                        waiting.cancel()
                    await asyncio.gather(waiting, return_exceptions=True)
        assert (await quota.resolve_erased_reservation(identity)).quota_erased
        assert (await quota.native_usage(subject.user_id)) == {"bytes": 19, "count": 1}
    finally:
        await pool.close()


def _postgres_quota_pool(config):
    dsn = (
        f"postgresql://{quote(config.pg_user, safe='')}:{quote(config.pg_password, safe='')}"
        f"@{config.pg_host}:{config.pg_port}/{config.pg_database}"
    )
    return DatabasePool(get_settings().model_copy(update={"DATABASE_URL": dsn}))


async def _postgres_quota_identity(pool):
    user_id = await ensure_test_user(pool, "quota-terminal", "quota-terminal@example.test")
    native = AuthnzNativeStorageRepo(pool)
    namespace = uuid4().hex
    pool_id = await native.subject_pool_identity(user_id)
    await native.bind_chat_store_namespace(user_pool_id=pool_id, owner_namespace_id=namespace)
    subject = await native.resolve_original_chat_subject(client_id=str(user_id), owner_namespace_id=namespace)
    identity = ErasedAssetIdentity(
        client_id=str(user_id),
        owner_namespace_id=namespace,
        candidate_id="candidate-one",
        attempt_generation=1,
        quota_reservation_key="candidate-one",
        user_pool_id=pool_id,
        pool_ids=(pool_id,),
        authority_id="original-authority",
        root_generation="original-root",
        host_id="original-host",
        namespace_id=uuid4().hex,
        upload_id="upload-one",
    )
    return subject, identity


async def _assert_quota_terminal(pool, subject, identity, *, monkeypatch=None):
    user_id = subject.user_id
    user = await pool.fetchone("SELECT uuid FROM users WHERE id = ?", user_id)
    quota = StorageQuotaService(pool)
    quota_owner = NativeQuotaOwner(user_id, "native:original", str(user["uuid"]))
    physical_ack = ErasedAssetReceipt(identity, physical_erased=True, quota_erased=False)
    await quota.reserve_native_bytes(quota_owner, "unrelated", 19)
    with pytest.raises(NativeQuotaConflictError, match="native_quota_original_identity_mismatch"):
        await quota.reserve_native_bytes(quota_owner, "unrelated", 19, chat_subject=subject)
    legacy = await pool.fetchone(
        "SELECT original_quota_json FROM native_chat_quota_reservations WHERE user_id=? AND candidate_key=?",
        user_id, "unrelated",
    )
    assert legacy["original_quota_json"] is None
    await quota.reserve_native_bytes(quota_owner, identity.quota_reservation_key, 13, chat_subject=subject)

    with pytest.raises(NativeStorageUnavailable, match="native_reservation_not_released"):
        await quota.erase_released_reservation(identity, physical_ack=physical_ack)
    assert (await quota.native_usage(user_id))["bytes"] == 32

    await quota.release_native_bytes(quota_owner, identity.quota_reservation_key)
    if pool.pool is None:
        async with pool.acquire() as connection:
            with pytest.raises(sqlite3.IntegrityError, match="native_quota_identity_immutable"):
                await connection.execute(
                    "DELETE FROM native_chat_quota_reservations WHERE user_id=? AND candidate_key=?",
                    (user_id, identity.quota_reservation_key),
                )
    with pytest.raises(NativeStorageUnavailable, match="native_physical_erasure_unconfirmed"):
        await quota.erase_released_reservation(identity, physical_ack=replace(physical_ack, physical_erased=False))
    assert await quota.resolve_erased_reservation(identity) is None
    different_candidate = replace(identity, candidate_id="different-candidate")
    with pytest.raises(NativeStorageUnavailable, match="native_reservation_identity_mismatch"):
        await quota.erase_released_reservation(
            different_candidate, physical_ack=replace(physical_ack, identity=different_candidate),
        )
    with pytest.raises(NativeStorageUnavailable, match="native_reservation_identity_mismatch"):
        await quota.resolve_erased_reservation(different_candidate)

    if monkeypatch is not None:
        current = AuthnzNativeStorageRepo._row

        async def interrupt_before_delete(repo, conn, query, *args, **kwargs):
            if query.startswith("DELETE FROM native_chat_quota_reservations"):
                raise RuntimeError("interrupted before reservation delete")
            return await current(repo, conn, query, *args, **kwargs)

        with monkeypatch.context() as attempt:
            attempt.setattr(AuthnzNativeStorageRepo, "_row", interrupt_before_delete)
            with pytest.raises(NativeStorageUnavailable, match="native_storage_transaction_unavailable"):
                await quota.erase_released_reservation(identity, physical_ack=physical_ack)
        assert await quota.resolve_erased_reservation(identity) is None
        assert (await quota.resolve_native_reservation(quota_owner, identity.quota_reservation_key)).state == "released"

    settled = await quota.erase_released_reservation(identity, physical_ack=physical_ack)
    assert settled == ErasedAssetReceipt(identity, physical_erased=True, quota_erased=True)
    assert await quota.resolve_erased_reservation(identity) == settled
    assert await quota.erase_released_reservation(identity, physical_ack=physical_ack) == settled
    assert (await quota.native_usage(user_id))["bytes"] == 19
    with pytest.raises(NativeStorageUnavailable, match="native_reservation_erased"):
        await quota.reserve_native_bytes(quota_owner, identity.quota_reservation_key, 13)
    with pytest.raises(NativeStorageUnavailable, match="native_reservation_erased"):
        await quota.resolve_native_reservation(replace(quota_owner, owner_key="different"), identity.quota_reservation_key)
    with pytest.raises(NativeStorageUnavailable, match="native_reservation_erased"):
        await quota.release_native_bytes(quota_owner, identity.quota_reservation_key)
    assert await pool.fetchone(
        "SELECT state FROM native_chat_quota_reservations WHERE user_id=? AND candidate_key=?",
        user_id,
        identity.quota_reservation_key,
    ) is None
