from __future__ import annotations

import pytest

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
async def test_authnz_data_subject_requests_repo_idempotent_postgres(
    isolated_test_environment,
):
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.repos.data_subject_requests_repo import (
        AuthnzDataSubjectRequestsRepo,
    )
    from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB

    client, _db_name = isolated_test_environment
    assert client is not None

    pool = await get_db_pool()
    users_db = UsersDB(pool)
    await users_db.initialize()

    requested_by = await users_db.create_user(
        username="dsr_admin_pg",
        email="dsr_admin_pg@example.com",
        password_hash="hash",
        role="admin",
        is_active=True,
        is_superuser=False,
        storage_quota_mb=5120,
    )
    subject = await users_db.create_user(
        username="dsr_subject_pg",
        email="dsr_subject_pg@example.com",
        password_hash="hash",
        role="user",
        is_active=True,
        is_superuser=False,
        storage_quota_mb=5120,
    )

    repo = AuthnzDataSubjectRequestsRepo(db_pool=pool)
    await repo.ensure_schema()

    first = await repo.create_or_get_request(
        client_request_id="pg-dsr-1",
        requester_identifier="dsr_subject_pg@example.com",
        resolved_user_id=int(subject["id"]),
        request_type="access",
        status="recorded",
        selected_categories=["media_records", "chat_messages"],
        preview_summary=[
            {"key": "media_records", "count": 4},
            {"key": "chat_messages", "count": 9},
        ],
        coverage_metadata={"supported": ["media_records", "chat_messages"]},
        requested_by_user_id=int(requested_by["id"]),
        notes="repo integration",
    )
    second = await repo.create_or_get_request(
        client_request_id="pg-dsr-1",
        requester_identifier="dsr_subject_pg@example.com",
        resolved_user_id=int(subject["id"]),
        request_type="access",
        status="recorded",
        selected_categories=["media_records", "chat_messages"],
        preview_summary=[
            {"key": "media_records", "count": 4},
            {"key": "chat_messages", "count": 9},
        ],
        coverage_metadata={"supported": ["media_records", "chat_messages"]},
        requested_by_user_id=int(requested_by["id"]),
        notes="repo integration",
    )

    assert first["id"] == second["id"]
    rows, total = await repo.list_requests(limit=10, offset=0)
    assert total == 1
    assert rows[0]["client_request_id"] == "pg-dsr-1"


import pytest_asyncio

from tldw_Server_API.tests.Admin import test_dsr_execution_receipts as receipt_cases


@pytest_asyncio.fixture
async def dsr_repo(isolated_test_environment):
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.repos.data_subject_requests_repo import AuthnzDataSubjectRequestsRepo
    from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import AuthnzNativeStorageRepo
    from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

    client, database_name = isolated_test_environment
    assert client is not None
    pool = await get_db_pool()
    repo = AuthnzDataSubjectRequestsRepo(pool)
    repo._test_database_name = database_name
    await repo.ensure_schema()
    user_id = await ensure_test_user(pool, "receipt-subject", "receipt-subject@example.test")
    native = AuthnzNativeStorageRepo(pool)
    pool_id = await native.subject_pool_identity(user_id)
    await native.bind_chat_store_namespace(user_pool_id=pool_id, owner_namespace_id="a" * 32)
    yield repo, user_id, pool_id


# Each imported behavior receives this module's official PostgreSQL fixture.
test_acknowledged_category_survives_resume = receipt_cases.test_acknowledged_category_survives_resume
test_receipt_commits_before_executing_status = receipt_cases.test_receipt_commits_before_executing_status
test_rollback_never_publishes_executing = receipt_cases.test_rollback_never_publishes_executing
test_same_key_same_authority_replays_receipt = receipt_cases.test_same_key_same_authority_replays_receipt
test_changed_immutable_authority_conflicts = receipt_cases.test_changed_immutable_authority_conflicts
test_inactive_subject_reads_original_pool = receipt_cases.test_inactive_subject_reads_original_pool
test_reused_user_identifiers_never_retarget_frozen_receipt = (
    receipt_cases.test_reused_user_identifiers_never_retarget_frozen_receipt
)
test_namespace_binding_is_permanent_and_retired_roster_is_discoverable = (
    receipt_cases.test_namespace_binding_is_permanent_and_retired_roster_is_discoverable
)
test_concurrent_claims_admit_one_category_execution = receipt_cases.test_concurrent_claims_admit_one_category_execution
test_legacy_missing_receipt_is_manual_blocker = receipt_cases.test_legacy_missing_receipt_is_manual_blocker
test_nonchat_running_discovery_and_start_preserve_observed_success = (
    receipt_cases.test_nonchat_running_discovery_and_start_preserve_observed_success
)
test_explicit_unknown_nonchat_block_remains_manual = receipt_cases.test_explicit_unknown_nonchat_block_remains_manual
test_failed_chat_retains_original_verified_acknowledgment = (
    receipt_cases.test_failed_chat_retains_original_verified_acknowledgment
)
test_chat_running_can_resume_with_original_identity = receipt_cases.test_chat_running_can_resume_with_original_identity
test_complete_refuses_missing_acknowledgment = receipt_cases.test_complete_refuses_missing_acknowledgment
test_block_category_preserves_other_acknowledgments = receipt_cases.test_block_category_preserves_other_acknowledgments
test_errors_and_outcomes_remain_content_free = receipt_cases.test_errors_and_outcomes_remain_content_free
test_existing_erasure_intake_replay_rejects_changed_immutable_fields = (
    receipt_cases.test_existing_erasure_intake_replay_rejects_changed_immutable_fields
)
test_malformed_authority_refuses_execution = receipt_cases.test_malformed_authority_refuses_execution
test_damaged_receipt_catalog_refuses_execution = receipt_cases.test_damaged_receipt_catalog_refuses_execution
test_chat_acknowledgment_requires_complete_bounded_proof = (
    receipt_cases.test_chat_acknowledgment_requires_complete_bounded_proof
)
test_legacy_request_winning_intake_race_cannot_gain_fresh_authority = (
    receipt_cases.test_legacy_request_winning_intake_race_cannot_gain_fresh_authority
)

test_concurrent_protocol_intake_replays_one_execution = (
    receipt_cases.test_concurrent_protocol_intake_replays_one_execution
)
test_legacy_status_update_cannot_bypass_receipt_cas = receipt_cases.test_legacy_status_update_cannot_bypass_receipt_cas
test_missing_native_pool_never_allocates_during_subject_lookup = (
    receipt_cases.test_missing_native_pool_never_allocates_during_subject_lookup
)
test_namespace_and_receipt_database_guards_reject_replacement = (
    receipt_cases.test_namespace_and_receipt_database_guards_reject_replacement
)

test_weakened_quoted_receipt_guard_is_rejected = receipt_cases.test_weakened_quoted_receipt_guard_is_rejected


@pytest.mark.asyncio
async def test_postgres_receipt_readiness_reports_real_catalog(isolated_test_environment, monkeypatch):
    """Retain real server/catalog evidence while executing the actual strict validator."""
    import json

    from tldw_Server_API.app.core.AuthNZ import dsr_execution_schema as schema
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_dsr_execution_schema_pg

    pool = await get_db_pool()
    original = schema._require_pg_catalog

    async def inspect_catalog(conn, *, receipt):
        constraints = await conn.fetch(
            "SELECT c.conname,pg_get_constraintdef(c.oid) AS definition FROM pg_constraint c WHERE c.conrelid IN ('public.native_storage_pools'::regclass,'public.dsr_execution_receipts'::regclass) ORDER BY c.conname"
        )
        print(
            "TASK1_PG_CATALOG="
            + json.dumps(
                {
                    "version": await conn.fetchval("SELECT current_setting('server_version')"),
                    "constraints": [dict(row) for row in constraints],
                }
            )
        )
        await original(conn, receipt=receipt)

    monkeypatch.setattr(schema, "_require_pg_catalog", inspect_catalog)
    await ensure_dsr_execution_schema_pg(pool)


test_damaged_permanent_pool_catalog_refuses_authority = (
    receipt_cases.test_damaged_permanent_pool_catalog_refuses_authority
)


@pytest.mark.asyncio
@pytest.mark.parametrize("table,column", [("dsr_execution_receipts", "state"), ("native_storage_pools", "kind")])
async def test_postgres_unvalidated_not_null_refuses_retained_authority(dsr_repo, table, column):
    repo, _, _ = dsr_repo
    receipt = await receipt_cases.recorded(dsr_repo)
    version = await repo.db_pool.fetchval("SELECT current_setting('server_version_num')::int")
    if version < 180000:
        pytest.skip("PostgreSQL pre-18 has no retained NOT NULL constraint validation metadata")
    await receipt_cases.sql_write(repo, f"ALTER TABLE public.{table} ALTER COLUMN {column} DROP NOT NULL")
    await receipt_cases.sql_write(
        repo, f"ALTER TABLE public.{table} ADD CONSTRAINT task1_unvalidated_nn NOT NULL {column} NOT VALID"
    )
    with pytest.raises(ValueError, match="dsr_execution_catalog_unavailable"):
        await repo.start_execution(receipt.request_id, expected_revision=0)
    assert (await repo.get_request_by_id(receipt.request_id))["status"] == "recorded"


@pytest.mark.asyncio
@pytest.mark.parametrize("damage", ["check_not_enforced", "foreign_key_not_valid"])
async def test_postgres_unqualified_check_or_fk_refuses_retained_authority(dsr_repo, damage):
    repo, _, _ = dsr_repo
    receipt = await receipt_cases.recorded(dsr_repo)
    if damage == "check_not_enforced":
        version = await repo.db_pool.fetchval("SELECT current_setting('server_version_num')::int")
        if version < 180000:
            pytest.skip("PostgreSQL pre-18 cannot retain NOT ENFORCED CHECK metadata")
        await receipt_cases.sql_write(
            repo, "ALTER TABLE public.dsr_execution_receipts DROP CONSTRAINT dsr_execution_receipts_version_check"
        )
        await receipt_cases.sql_write(
            repo,
            "ALTER TABLE public.dsr_execution_receipts ADD CONSTRAINT dsr_execution_receipts_version_check CHECK (version=1) NOT ENFORCED",
        )
    else:
        await receipt_cases.sql_write(
            repo, "ALTER TABLE public.native_storage_pools DROP CONSTRAINT native_storage_pools_user_id_fkey"
        )
        await receipt_cases.sql_write(
            repo,
            "ALTER TABLE public.native_storage_pools ADD CONSTRAINT native_storage_pools_user_id_fkey FOREIGN KEY (user_id) REFERENCES public.users(id) ON DELETE SET NULL DEFERRABLE INITIALLY DEFERRED NOT VALID",
        )
    with pytest.raises(ValueError, match="dsr_execution_catalog_unavailable"):
        await repo.start_execution(receipt.request_id, expected_revision=0)
    assert (await repo.get_request_by_id(receipt.request_id))["status"] == "recorded"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "table,column,guard",
    [
        ("dsr_execution_receipts", "state", "dsr_execution_receipts_update_guard"),
        ("native_storage_pools", "chat_owner_namespace_id", "native_storage_pools_update_chat_namespace_guard"),
    ],
)
@pytest.mark.parametrize("damage", ["when_false", "update_of"])
async def test_pg_guard_firing_scope_must_remain_unconditional(dsr_repo, table, column, guard, damage):
    repo, _, _ = dsr_repo
    receipt = await receipt_cases.recorded(dsr_repo)
    await receipt_cases.sql_write(repo, f"DROP TRIGGER {guard} ON public.{table}")
    event = f"UPDATE OF {column}" if damage == "update_of" else "UPDATE"
    predicate = "WHEN (false) " if damage == "when_false" else ""
    await receipt_cases.sql_write(
        repo,
        f"CREATE TRIGGER {guard} BEFORE {event} ON public.{table} FOR EACH ROW {predicate}EXECUTE FUNCTION public.{guard}()",
    )
    with pytest.raises(ValueError, match="dsr_execution_catalog_unavailable"):
        await repo.start_execution(receipt.request_id, expected_revision=0)
    assert (await repo.get_request_by_id(receipt.request_id))["status"] == "recorded"


@pytest.mark.asyncio
async def test_pg_mixed_replay_and_observed_acknowledgment_do_not_deadlock(dsr_repo, monkeypatch):
    """Hold real first row locks on two writers; observe blocking before release."""
    import asyncio

    from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import DsrExecutionReceipt
    from tldw_Server_API.app.core.AuthNZ.repos import data_subject_requests_repo as module

    repo, _, _ = dsr_repo
    receipt = await receipt_cases.recorded(dsr_repo)
    receipt = await repo.start_execution(receipt.request_id, expected_revision=0)
    receipt = await repo.claim_category(receipt.request_id, "notes", expected_revision=receipt.revision)
    names = ("task1-replay", "task1-ack")
    held = {name: asyncio.Event() for name in names}
    attempted = {name: asyncio.Event() for name in names}
    release = asyncio.Event()
    pids = {}
    original = module.fetch_one

    async def observed(conn, postgres, sql, args=(), columns=()):
        name = asyncio.current_task().get_name()
        first = name in held and not attempted[name].is_set() and "FOR UPDATE" in sql
        if first:
            pids[name] = await conn.fetchval("SELECT pg_backend_pid()")
            attempted[name].set()
        row = await original(conn, postgres, sql, args, columns)
        if first:
            held[name].set()
            await release.wait()
        return row

    monkeypatch.setattr(module, "fetch_one", observed)
    tasks = []
    try:
        tasks.append(asyncio.create_task(receipt_cases.recorded(dsr_repo), name=names[0]))
        await asyncio.wait_for(held[names[0]].wait(), 10)
        # The non-chat handler has already returned this known result once.
        tasks.append(
            asyncio.create_task(
                repo.acknowledge_category(
                    receipt.request_id,
                    "notes",
                    expected_revision=receipt.revision,
                    outcome={"status": "completed", "deleted_count": 2},
                ),
                name=names[1],
            )
        )
        await asyncio.wait_for(attempted[names[1]].wait(), 10)

        async def wait_for_second_first_lock_or_db_wait():
            while not held[names[1]].is_set():
                if await repo.db_pool.fetchval("SELECT pg_blocking_pids($1)", pids[names[1]]):
                    return

        await asyncio.wait_for(wait_for_second_first_lock_or_db_wait(), 10)
        release.set()
        results = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 10)
        assert all(isinstance(result, DsrExecutionReceipt) for result in results), results
        retained = await repo.get_execution(receipt.request_id)
        assert retained.outcomes["notes"] == {"state": "acknowledged", "status": "completed", "deleted_count": 2}
        assert (await repo.get_request_by_id(receipt.request_id))["status"] == "executing"
    finally:
        release.set()
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
async def test_postgres_additive_receipt_migration_preserves_history_or_rolls_back(
    isolated_test_environment, monkeypatch, fail
):
    """Start from populated December DSR/retained quota and prove DDL plus backfill atomicity."""
    import asyncpg

    from tldw_Server_API.app.core.AuthNZ import dsr_execution_schema
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.native_storage_schema import (
        chat_pool_namespace_statements,
        native_storage_schema_statements,
    )
    from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_dsr_execution_schema_pg
    from tldw_Server_API.app.core.AuthNZ.exceptions import TransactionError
    from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user, unmanaged_authnz_pg_connection

    _, database_name = isolated_test_environment
    pool = await get_db_pool()
    user_id = await ensure_test_user(pool, "upgrade-subject", "upgrade-subject@example.test")
    async with unmanaged_authnz_pg_connection(database_name) as conn:
        async with conn.transaction():
            await conn.execute("DROP TABLE public.dsr_execution_receipts, public.native_storage_pools")
            statements = (
                chat_pool_namespace_statements(postgres=True)
                + native_storage_schema_statements(postgres=True)
                + dsr_execution_schema.dsr_execution_schema_statements(postgres=True)
            )
            for statement in statements:
                if statement.startswith("CREATE OR REPLACE FUNCTION "):
                    function = statement.split()[4]
                    await conn.execute(f"DROP FUNCTION {function}")
            await conn.execute(
                """INSERT INTO public.data_subject_requests(client_request_id,requester_identifier,
                resolved_user_id,request_type,status) VALUES ('prior','prior',$1,'erasure','failed')""",
                user_id,
            )
            await conn.execute(
                """INSERT INTO public.native_chat_quota_reservations(user_id,user_uuid,owner_key,
                candidate_key,scope_type,size_bytes,state) VALUES ($1,'old','owner','candidate','global',31,'active')""",
                user_id,
            )
        prior_requests = await conn.fetch("SELECT * FROM public.data_subject_requests ORDER BY id")
        prior_charges = await conn.fetch(
            "SELECT * FROM public.native_chat_quota_reservations ORDER BY user_id,candidate_key"
        )
        if fail:
            original = dsr_execution_schema.dsr_execution_schema_statements
            monkeypatch.setattr(
                dsr_execution_schema,
                "dsr_execution_schema_statements",
                lambda *, postgres: original(postgres=postgres) + ("INVALID TASK1 DDL",),
            )
            with pytest.raises((TransactionError, asyncpg.PostgresError)):
                await ensure_dsr_execution_schema_pg(pool)
        else:
            await ensure_dsr_execution_schema_pg(pool)
        assert await conn.fetch("SELECT * FROM public.data_subject_requests ORDER BY id") == prior_requests
        assert (
            await conn.fetch("SELECT * FROM public.native_chat_quota_reservations ORDER BY user_id,candidate_key")
            == prior_charges
        )
        assert await conn.fetchval("SELECT to_regclass('public.native_storage_pools') IS NOT NULL") == (not fail)
        assert await conn.fetchval("SELECT to_regclass('public.dsr_execution_receipts') IS NOT NULL") == (not fail)
        if not fail:
            pool_id = await conn.fetchval("SELECT pool_id FROM public.native_storage_pools WHERE user_id=$1", user_id)
            assert len(pool_id) == 32
            await ensure_dsr_execution_schema_pg(pool)
            assert (
                await conn.fetchval("SELECT pool_id FROM public.native_storage_pools WHERE user_id=$1", user_id)
                == pool_id
            )
            assert await conn.fetchval("SELECT count(*) FROM public.dsr_execution_receipts") == 0


test_resolve_original_chat_subject_uses_retired_binding = (
    receipt_cases.test_resolve_original_chat_subject_uses_retired_binding
)
test_sync_account_creation_owns_pool_insert_and_rollback = (
    receipt_cases.test_sync_account_creation_owns_pool_insert_and_rollback
)
test_partial_catalog_rolls_back_new_account = receipt_cases.test_partial_catalog_rolls_back_new_account


@pytest.mark.asyncio
async def test_installed_postgres_dsr_readiness_uses_readonly_transaction(isolated_test_environment):
    from contextlib import asynccontextmanager

    from tldw_Server_API.app.core.AuthNZ.repos.data_subject_requests_repo import AuthnzDataSubjectRequestsRepo
    from tldw_Server_API.tests.helpers.authnz_seed import unmanaged_authnz_pg_connection

    _, database_name = isolated_test_environment
    async with unmanaged_authnz_pg_connection(database_name) as conn:

        class ReadOnlyPool:
            pool = conn

            @asynccontextmanager
            async def transaction(self):
                async with conn.transaction(readonly=True):
                    yield conn

        await AuthnzDataSubjectRequestsRepo(ReadOnlyPool()).ensure_schema()


test_installed_pool_index_required_before_account_commit = (
    receipt_cases.test_installed_pool_index_required_before_account_commit
)
test_unconfirmed_pool_insert_rolls_back_account = receipt_cases.test_unconfirmed_pool_insert_rolls_back_account
