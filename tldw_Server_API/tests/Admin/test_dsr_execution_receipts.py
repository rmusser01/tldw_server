"""Real frozen DSR receipt transactions and permanent subject authority."""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from unittest.mock import patch

import asyncpg
import pytest
import pytest_asyncio

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
from tldw_Server_API.app.core.AuthNZ.exceptions import TransactionError
from tldw_Server_API.app.core.AuthNZ.repos.data_subject_requests_repo import AuthnzDataSubjectRequestsRepo
from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import AuthnzNativeStorageRepo
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import NativeStorageUnavailable
from tldw_Server_API.tests.Admin.test_data_subject_requests_repo import _setup_env
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user


@pytest_asyncio.fixture
async def dsr_repo(tmp_path):
    with patch.dict(os.environ):
        _setup_env(tmp_path)
        await reset_db_pool()
        reset_settings()
        pool = await get_db_pool()
        try:
            user_id = await ensure_test_user(pool, "receipt-subject", "receipt-subject@example.test")
            native = AuthnzNativeStorageRepo(pool)
            pool_id = await native.subject_pool_identity(user_id)
            await native.bind_chat_store_namespace(user_pool_id=pool_id, owner_namespace_id="a" * 32)
            repo = AuthnzDataSubjectRequestsRepo(db_pool=pool)
            await repo.ensure_schema()
            yield repo, user_id, pool_id
        finally:
            await reset_db_pool()
            reset_settings()


def request_values(user_id, *, key="mixed-1", categories=None):
    return {
        "client_request_id": key,
        "requester_identifier": "subject",
        "resolved_user_id": user_id,
        "request_type": "erasure",
        "status": "recorded",
        "selected_categories": categories or ["notes", "chat_messages"],
        "preview_summary": [],
        "coverage_metadata": {},
        "requested_by_user_id": None,
        "notes": None,
    }


@pytest.mark.asyncio
async def test_acknowledged_category_survives_resume(dsr_repo):
    from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject

    repo, user_id, pool_id = dsr_repo
    subject = FrozenChatSubject(user_id, pool_id, str(user_id), "a" * 32)
    receipt = await repo.record_erasure_request(request_values=request_values(user_id), subject=subject)
    receipt = await repo.start_execution(receipt.request_id, expected_revision=receipt.revision)
    receipt = await repo.claim_category(receipt.request_id, "notes", expected_revision=receipt.revision)
    receipt = await repo.acknowledge_category(
        receipt.request_id,
        "notes",
        expected_revision=receipt.revision,
        outcome={"status": "completed", "deleted_count": 2},
    )
    resumed = await repo.get_execution(receipt.request_id)
    assert resumed.outcomes["notes"] == {"state": "acknowledged", "status": "completed", "deleted_count": 2}


async def recorded(dsr_repo, *, categories=None, key="mixed-1"):
    from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject

    repo, user_id, pool_id = dsr_repo
    return await repo.record_erasure_request(
        request_values=request_values(user_id, key=key, categories=categories),
        subject=FrozenChatSubject(user_id, pool_id, str(user_id), "a" * 32),
    )


@pytest.mark.asyncio
async def test_receipt_commits_before_executing_status(dsr_repo):
    repo, _, _ = dsr_repo
    receipt = await recorded(dsr_repo)
    assert (await repo.get_request_by_id(receipt.request_id))["status"] == "recorded"
    assert (await repo.get_execution(receipt.request_id)).revision == 0
    started = await repo.start_execution(receipt.request_id, expected_revision=0)
    assert started.state == "executing"
    assert (await repo.get_request_by_id(receipt.request_id))["status"] == "executing"


@pytest.mark.asyncio
async def test_rollback_never_publishes_executing(dsr_repo, monkeypatch):
    from tldw_Server_API.app.core.AuthNZ.repos import data_subject_requests_repo as module

    repo, _, _ = dsr_repo
    receipt = await recorded(dsr_repo)
    original = module.execute

    async def fail_status(conn, postgres, sql, args=()):
        if sql.startswith("UPDATE data_subject_requests SET status"):
            raise RuntimeError("injected_status_failure")
        await original(conn, postgres, sql, args)

    monkeypatch.setattr(module, "execute", fail_status)
    with pytest.raises(TransactionError):
        await repo.start_execution(receipt.request_id, expected_revision=0)
    assert (await repo.get_execution(receipt.request_id)).state == "recorded"
    assert (await repo.get_request_by_id(receipt.request_id))["status"] == "recorded"


@pytest.mark.asyncio
async def test_same_key_same_authority_replays_receipt(dsr_repo):
    first = await recorded(dsr_repo)
    repo, _, _ = dsr_repo
    first = await repo.start_execution(first.request_id, expected_revision=0)
    assert await recorded(dsr_repo) == first


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["subject", "pool", "namespace", "type", "categories"])
async def test_changed_immutable_authority_conflicts(dsr_repo, change):
    from dataclasses import replace

    await recorded(dsr_repo)
    repo, user_id, _ = dsr_repo
    receipt = await repo.get_execution(1)
    subject = receipt.subject
    values = request_values(user_id)
    if change == "subject":
        subject = replace(subject, user_id=user_id + 1, client_id=str(user_id + 1))
        values["resolved_user_id"] = user_id + 1
    elif change == "pool":
        subject = replace(subject, user_pool_id="b" * 32)
    elif change == "namespace":
        subject = replace(subject, owner_namespace_id="b" * 32)
    elif change == "type":
        values["request_type"] = "export"
    else:
        values["selected_categories"] = ["chat_messages"]
    with pytest.raises(ValueError, match="dsr_"):
        await repo.record_erasure_request(request_values=values, subject=subject)


async def sql_write(repo, sql, args=()):
    """Inject test state/corruption on the official isolated DB, retaining real DB guards.

    Runtime profile SQL admission intentionally rejects DDL and direct users updates;
    these tests inject damaged catalogs as the existing native migration tests do.
    """
    from tldw_Server_API.app.core.AuthNZ.repos._dual_backend import dollar

    if repo._is_postgres_backend():
        from tldw_Server_API.tests.helpers.authnz_seed import unmanaged_authnz_pg_connection

        async with unmanaged_authnz_pg_connection(repo._test_database_name) as conn:
            async with conn.transaction():
                await conn.execute(dollar(sql), *args)
    else:
        import sqlite3

        from tldw_Server_API.app.core.DB_Management.sqlite_policy import configure_sqlite_connection

        path = repo.db_pool._sqlite_fs_path or repo.db_pool.db_path
        with sqlite3.connect(path) as conn:
            configure_sqlite_connection(conn)
            conn.execute(sql, args)


@pytest.mark.asyncio
async def test_inactive_subject_reads_original_pool(dsr_repo):
    repo, user_id, pool_id = dsr_repo
    await sql_write(repo, "UPDATE users SET is_active=? WHERE id=?", (False, user_id))
    assert await AuthnzNativeStorageRepo(repo.db_pool).subject_pool_identity(user_id) == pool_id


@pytest.mark.asyncio
async def test_reused_user_identifiers_never_retarget_frozen_receipt(dsr_repo):
    repo, user_id, pool_id = dsr_repo
    frozen = await recorded(dsr_repo)
    await sql_write(repo, "DELETE FROM users WHERE id=?", (user_id,))
    assert (await repo.get_request_by_id(frozen.request_id))["resolved_user_id"] is None
    # Same numeric ID, email, username; the new pool is a different incarnation.
    from tldw_Server_API.app.core.AuthNZ.profile_version import VersionedUserWriteGateway

    gateway = VersionedUserWriteGateway("postgres" if repo._is_postgres_backend() else "sqlite")
    async with repo.db_pool.transaction() as conn:
        await gateway.insert_user(
            conn,
            values={
                "id": user_id,
                "uuid": "d" * 32,
                "username": "receipt-subject",
                "email": "receipt-subject@example.test",
                "password_hash": "hash",
                "is_active": True,
            },
        )
    native = AuthnzNativeStorageRepo(repo.db_pool)
    new_pool = await native.subject_pool_identity(user_id)
    assert new_pool != pool_id
    assert await native.subject_pool_identity(user_id) == new_pool
    with pytest.raises(ValueError):
        await native.bind_chat_store_namespace(user_pool_id=new_pool, owner_namespace_id="a" * 32)
    await native.bind_chat_store_namespace(user_pool_id=new_pool, owner_namespace_id="b" * 32)
    assert await recorded(dsr_repo) == frozen
    from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject

    new_receipt = await repo.record_erasure_request(
        request_values=request_values(user_id, key="fresh-incarnation"),
        subject=FrozenChatSubject(user_id, new_pool, str(user_id), "b" * 32),
    )
    assert new_receipt.subject.user_pool_id == new_pool
    assert (await repo.get_execution(frozen.request_id)).subject.user_pool_id == pool_id


@pytest.mark.asyncio
async def test_namespace_binding_is_permanent_and_retired_roster_is_discoverable(dsr_repo):
    repo, user_id, pool_id = dsr_repo
    native = AuthnzNativeStorageRepo(repo.db_pool)
    await native.bind_chat_store_namespace(user_pool_id=pool_id, owner_namespace_id="a" * 32)
    with pytest.raises(ValueError):
        await native.bind_chat_store_namespace(user_pool_id=pool_id, owner_namespace_id="b" * 32)
    await sql_write(
        repo, "UPDATE native_storage_pools SET user_id=NULL,retired_at=? WHERE pool_id=?", ("retired", pool_id)
    )
    await native.bind_chat_store_namespace(user_pool_id=pool_id, owner_namespace_id="a" * 32)
    with pytest.raises((sqlite3.IntegrityError, asyncpg.PostgresError)):
        await sql_write(
            repo, "UPDATE native_storage_pools SET chat_owner_namespace_id=NULL WHERE pool_id=?", (pool_id,)
        )
    roster = await native.list_chat_cleanup_subjects(after_pool_id="", limit=10)
    assert [(s.user_id, s.user_pool_id, s.owner_namespace_id) for s in roster] == [(user_id, pool_id, "a" * 32)]
    assert await native.list_chat_cleanup_subjects(after_pool_id=pool_id, limit=10) == ()
    with pytest.raises(ValueError):
        await native.subject_pool_identity(user_id)


@pytest.mark.asyncio
async def test_concurrent_claims_admit_one_category_execution(dsr_repo):
    import asyncio

    repo, _, _ = dsr_repo
    receipt = await recorded(dsr_repo)
    receipt = await repo.start_execution(receipt.request_id, expected_revision=0)
    barrier = asyncio.Event()
    calls = []

    async def worker():
        await barrier.wait()
        claimed = await repo.claim_category(receipt.request_id, "notes", expected_revision=receipt.revision)
        calls.append(claimed.execution_id)
        return claimed

    tasks = [asyncio.create_task(worker()) for _ in range(2)]
    barrier.set()
    results = await asyncio.gather(*tasks, return_exceptions=True)
    assert len(calls) == 1
    assert sum(isinstance(value, ValueError) for value in results) == 1


@pytest.mark.asyncio
async def test_legacy_missing_receipt_is_manual_blocker(dsr_repo):
    from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject

    repo, user_id, pool_id = dsr_repo
    legacy = await repo.create_or_get_request(**request_values(user_id))
    assert await repo.get_execution(legacy["id"]) is None
    with pytest.raises(ValueError, match="dsr_legacy_receipt_missing"):
        await recorded(dsr_repo)
    with pytest.raises(ValueError, match="dsr_legacy_receipt_missing"):
        await repo.start_execution(legacy["id"], expected_revision=0)
    with pytest.raises(ValueError, match="dsr_legacy_receipt_missing"):
        await repo.record_erasure_request(
            request_values=request_values(user_id), subject=FrozenChatSubject(user_id, pool_id, str(user_id), "a" * 32)
        )


@pytest.mark.asyncio
async def test_nonchat_running_discovery_and_start_preserve_observed_success(dsr_repo):
    repo, _, _ = dsr_repo
    receipt = await recorded(dsr_repo)
    receipt = await repo.start_execution(receipt.request_id, expected_revision=0)
    receipt = await repo.claim_category(receipt.request_id, "notes", expected_revision=receipt.revision)
    (recovered,) = await repo.list_recoverable_executions(after_request_id=0, limit=10)
    assert recovered == receipt
    assert await repo.start_execution(receipt.request_id, expected_revision=receipt.revision) == receipt
    with pytest.raises(ValueError, match="dsr_category_not_claimable"):
        await repo.claim_category(receipt.request_id, "notes", expected_revision=receipt.revision)
    acknowledged = await repo.acknowledge_category(
        receipt.request_id,
        "notes",
        expected_revision=receipt.revision,
        outcome={"status": "ok", "deleted_count": 2},
    )
    assert acknowledged.outcomes["notes"] == {"state": "acknowledged", "status": "ok", "deleted_count": 2}
    assert acknowledged.outcomes["chat_messages"] == {"state": "pending"}


@pytest.mark.asyncio
async def test_explicit_unknown_nonchat_block_remains_manual(dsr_repo):
    repo, _, _ = dsr_repo
    receipt = await recorded(dsr_repo)
    receipt = await repo.start_execution(receipt.request_id, expected_revision=0)
    receipt = await repo.claim_category(receipt.request_id, "notes", expected_revision=receipt.revision)
    receipt = await repo.block_category(
        receipt.request_id, "notes", expected_revision=receipt.revision, code="dsr_category_outcome_unknown"
    )
    (recovered,) = await repo.list_recoverable_executions(after_request_id=0, limit=10)
    assert recovered == receipt
    assert recovered.state == "failed"
    assert recovered.outcomes["chat_messages"] == {"state": "pending"}
    with pytest.raises(ValueError, match="dsr_category_not_claimable"):
        await repo.claim_category(receipt.request_id, "notes", expected_revision=receipt.revision)
    with pytest.raises(ValueError, match="dsr_category_not_running"):
        await repo.acknowledge_category(
            receipt.request_id,
            "notes",
            expected_revision=receipt.revision,
            outcome={"status": "completed", "deleted_count": 2},
        )


@pytest.mark.asyncio
async def test_chat_running_can_resume_with_original_identity(dsr_repo):
    repo, _, _ = dsr_repo
    receipt = await recorded(dsr_repo, categories=["chat_messages"])
    receipt = await repo.start_execution(receipt.request_id, expected_revision=0)
    receipt = await repo.claim_category(receipt.request_id, "chat_messages", expected_revision=receipt.revision)
    (recovered,) = await repo.list_recoverable_executions(after_request_id=0, limit=10)
    assert recovered == receipt
    assert await repo.claim_category(receipt.request_id, "chat_messages", expected_revision=receipt.revision) == receipt


@pytest.mark.asyncio
async def test_complete_refuses_missing_acknowledgment(dsr_repo):
    repo, _, _ = dsr_repo
    receipt = await recorded(dsr_repo)
    receipt = await repo.start_execution(receipt.request_id, expected_revision=0)
    for category in receipt.categories:
        with pytest.raises(ValueError, match="dsr_categories_incomplete"):
            await repo.complete_execution(receipt.request_id, expected_revision=receipt.revision)
        receipt = await repo.claim_category(receipt.request_id, category, expected_revision=receipt.revision)
        receipt = await repo.acknowledge_category(
            receipt.request_id,
            category,
            expected_revision=receipt.revision,
            outcome=(
                {"status": "completed", "deleted_count": 0}
                | ({"closed_epoch": 1, "completion_id": "c" * 32} if category == "chat_messages" else {})
            ),
        )
    receipt = await repo.complete_execution(receipt.request_id, expected_revision=receipt.revision)
    assert receipt.state == "completed"
    assert (await repo.get_request_by_id(receipt.request_id))["status"] == "completed"
    assert await repo.list_recoverable_executions(after_request_id=0, limit=10) == ()


@pytest.mark.asyncio
async def test_block_category_preserves_other_acknowledgments(dsr_repo):
    repo, _, _ = dsr_repo
    receipt = await recorded(dsr_repo)
    receipt = await repo.start_execution(receipt.request_id, expected_revision=0)
    receipt = await repo.claim_category(receipt.request_id, "notes", expected_revision=receipt.revision)
    receipt = await repo.acknowledge_category(
        receipt.request_id,
        "notes",
        expected_revision=receipt.revision,
        outcome={"status": "completed", "deleted_count": 1},
    )
    receipt = await repo.claim_category(receipt.request_id, "chat_messages", expected_revision=receipt.revision)
    receipt = await repo.block_category(
        receipt.request_id, "chat_messages", expected_revision=receipt.revision, code="chat_cleanup_blocked"
    )
    assert receipt.state == "failed"
    assert receipt.outcomes["notes"]["state"] == "acknowledged"
    assert (await repo.get_request_by_id(receipt.request_id))["status"] == "failed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome",
    [
        {"status": "completed", "deleted_count": True},
        {"status": "completed", "deleted_count": "2"},
        {"status": "completed", "deleted_count": -1},
        {"status": "completed", "deleted_count": 0, "path": "/secret/path"},
        {"status": "/secret/path", "deleted_count": 0},
    ],
)
async def test_errors_and_outcomes_remain_content_free(dsr_repo, outcome):
    repo, _, _ = dsr_repo
    receipt = await recorded(dsr_repo)
    receipt = await repo.start_execution(receipt.request_id, expected_revision=0)
    receipt = await repo.claim_category(receipt.request_id, "notes", expected_revision=receipt.revision)
    with pytest.raises(ValueError) as error:
        await repo.acknowledge_category(
            receipt.request_id, "notes", expected_revision=receipt.revision, outcome=outcome
        )
    assert str(error.value) == "dsr_invalid_outcome"
    with pytest.raises(ValueError) as error:
        await repo.block_category(receipt.request_id, "notes", expected_revision=receipt.revision, code="/secret/path")
    assert str(error.value) == "dsr_invalid_blocker"


@pytest.mark.asyncio
async def test_existing_erasure_intake_replay_rejects_changed_immutable_fields(dsr_repo):
    repo, user_id, _ = dsr_repo
    values = request_values(user_id)
    await repo.create_or_get_request(**values)
    for updates in ({"resolved_user_id": user_id + 1}, {"request_type": "export"}, {"selected_categories": ["notes"]}):
        with pytest.raises(ValueError, match="dsr_replay_conflict"):
            await repo.create_or_get_request(**(values | updates))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "column,value",
    [
        ("version", 2),
        ("subject_json", "null"),
        ("subject_json", "{}"),
        ("categories_json", "[]"),
        ("categories_json", '["unknown"]'),
        ("outcomes_json", "{}"),
        ("outcomes_json", "null"),
        (
            "outcomes_json",
            '{"notes":{"state":"acknowledged","status":"completed","deleted_count":true},"chat_messages":{"state":"pending"}}',
        ),
    ],
)
async def test_malformed_authority_refuses_execution(dsr_repo, column, value):
    repo, _, _ = dsr_repo
    receipt = await recorded(dsr_repo)
    # Drop the immutable guard only for raw corruption injection; runtime readiness must refuse too.
    if repo._is_postgres_backend():
        await sql_write(
            repo, "ALTER TABLE public.dsr_execution_receipts DISABLE TRIGGER dsr_execution_receipts_update_guard"
        )
        if column == "version":
            await sql_write(
                repo, "ALTER TABLE public.dsr_execution_receipts DROP CONSTRAINT dsr_execution_receipts_version_check"
            )
    else:
        await sql_write(repo, "DROP TRIGGER dsr_execution_receipts_update_guard")
        if column == "version":
            import sqlite3

            with sqlite3.connect(repo.db_pool._sqlite_fs_path) as conn:
                conn.execute("PRAGMA ignore_check_constraints=ON")
                conn.execute("UPDATE dsr_execution_receipts SET version=2 WHERE request_id=?", (receipt.request_id,))
    if column != "version" or repo._is_postgres_backend():
        await sql_write(
            repo, f"UPDATE dsr_execution_receipts SET {column}=? WHERE request_id=?", (value, receipt.request_id)
        )
    with pytest.raises(ValueError, match="dsr_"):
        await repo.start_execution(receipt.request_id, expected_revision=0)


@pytest.mark.asyncio
async def test_damaged_receipt_catalog_refuses_execution(dsr_repo):
    repo, _, _ = dsr_repo
    receipt = await recorded(dsr_repo)
    if repo._is_postgres_backend():
        await sql_write(
            repo, "ALTER TABLE public.dsr_execution_receipts DISABLE TRIGGER dsr_execution_receipts_update_guard"
        )
    else:
        await sql_write(repo, "DROP TRIGGER dsr_execution_receipts_update_guard")
    with pytest.raises(ValueError, match="dsr_execution_catalog_unavailable"):
        await repo.start_execution(receipt.request_id, expected_revision=0)
    assert (await repo.get_request_by_id(receipt.request_id))["status"] == "recorded"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "proof",
    [
        {},
        {"closed_epoch": 1},
        {"completion_id": "c" * 32},
        {"closed_epoch": True, "completion_id": "c" * 32},
        {"closed_epoch": 1, "completion_id": "/secret/path"},
    ],
)
async def test_chat_acknowledgment_requires_complete_bounded_proof(dsr_repo, proof):
    repo, _, _ = dsr_repo
    receipt = await recorded(dsr_repo, categories=["chat_messages"])
    receipt = await repo.start_execution(receipt.request_id, expected_revision=0)
    receipt = await repo.claim_category(receipt.request_id, "chat_messages", expected_revision=receipt.revision)
    with pytest.raises(ValueError, match="dsr_invalid_outcome"):
        await repo.acknowledge_category(
            receipt.request_id,
            "chat_messages",
            expected_revision=receipt.revision,
            outcome={"status": "completed", "deleted_count": 0} | proof,
        )


@pytest.mark.parametrize(
    "subject",
    [
        (True, "pool", "True", "a" * 32),
        ("1", "pool", "1", "a" * 32),
        (1, "pool", "01", "a" * 32),
        (1, "pool", "1", "A" * 32),
    ],
)
def test_subject_authority_rejects_coercions_and_noncanonical_identity(subject):
    from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject

    with pytest.raises(ValueError):
        FrozenChatSubject(*subject)


@pytest.mark.parametrize(
    "field,value",
    [
        ("version", 2),
        ("subject_json", "null"),
        ("subject_json", "{}"),
        ("subject_json", '{"user_id":1,"user_id":2}'),
        ("categories_json", "[]"),
        ("categories_json", '["unknown"]'),
        ("categories_json", '["notes","notes"]'),
        ("outcomes_json", "{}"),
        ("outcomes_json", "null"),
        ("outcomes_json", '{"notes":{"state":"acknowledged","status":"completed","deleted_count":true}}'),
    ],
)
def test_receipt_decoder_fails_closed_on_malformed_authority(field, value):
    import json

    from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import execution_receipt_from_row

    row = {
        "request_id": 1,
        "execution_id": "b" * 32,
        "version": 1,
        "revision": 0,
        "state": "recorded",
        "subject_json": json.dumps(
            {"user_id": 1, "user_pool_id": "pool", "client_id": "1", "owner_namespace_id": "a" * 32}
        ),
        "categories_json": '["notes"]',
        "outcomes_json": '{"notes":{"state":"pending"}}',
    }
    with pytest.raises(ValueError, match="dsr_"):
        execution_receipt_from_row(row | {field: value})


@pytest.mark.asyncio
async def test_legacy_request_winning_intake_race_cannot_gain_fresh_authority(dsr_repo, monkeypatch):
    repo, user_id, _ = dsr_repo
    original = repo._create_request_on_connection

    async def legacy_wins(conn, values):
        await original(conn, values)
        return await original(conn, values)

    monkeypatch.setattr(repo, "_create_request_on_connection", legacy_wins)
    with pytest.raises(ValueError, match="dsr_legacy_receipt_missing"):
        await recorded(dsr_repo)
    rows, count = await repo.list_requests(limit=10, offset=0)
    assert count == 0  # The whole intake transaction rolls back.


@pytest.mark.asyncio
async def test_concurrent_protocol_intake_replays_one_execution(dsr_repo):
    import asyncio

    barrier = asyncio.Event()

    async def intake():
        await barrier.wait()
        return await recorded(dsr_repo)

    tasks = [asyncio.create_task(intake()) for _ in range(2)]
    barrier.set()
    first, second = await asyncio.gather(*tasks)
    assert first == second
    repo, _, _ = dsr_repo
    assert (await repo.list_requests(limit=10, offset=0))[1] == 1


@pytest.mark.asyncio
async def test_legacy_status_update_cannot_bypass_receipt_cas(dsr_repo):
    repo, _, _ = dsr_repo
    receipt = await recorded(dsr_repo)
    with pytest.raises(ValueError, match="dsr_execution_cas_required"):
        await repo.update_request_status(receipt.request_id, "completed")
    assert (await repo.get_request_by_id(receipt.request_id))["status"] == "recorded"


@pytest.mark.asyncio
async def test_missing_native_pool_never_allocates_during_subject_lookup(dsr_repo):
    repo, user_id, pool_id = dsr_repo
    await sql_write(
        repo, "UPDATE native_storage_pools SET user_id=NULL,retired_at=? WHERE pool_id=?", ("retired", pool_id)
    )
    with pytest.raises(ValueError):
        await AuthnzNativeStorageRepo(repo.db_pool).subject_pool_identity(user_id)
    assert [
        s.user_pool_id
        for s in await AuthnzNativeStorageRepo(repo.db_pool).list_chat_cleanup_subjects(after_pool_id="", limit=10)
    ] == [pool_id]


@pytest.mark.asyncio
async def test_namespace_and_receipt_database_guards_reject_replacement(dsr_repo):
    repo, _, pool_id = dsr_repo
    receipt = await recorded(dsr_repo)
    with pytest.raises((sqlite3.IntegrityError, asyncpg.PostgresError)):
        await sql_write(repo, "DELETE FROM dsr_execution_receipts WHERE request_id=?", (receipt.request_id,))
    with pytest.raises((sqlite3.IntegrityError, asyncpg.PostgresError)):
        await sql_write(
            repo,
            "UPDATE dsr_execution_receipts SET subject_json='{}',revision=revision+1 WHERE request_id=?",
            (receipt.request_id,),
        )
    with pytest.raises((sqlite3.IntegrityError, asyncpg.PostgresError)):
        await sql_write(
            repo, "UPDATE native_storage_pools SET chat_owner_namespace_id=? WHERE pool_id=?", ("b" * 32, pool_id)
        )
    assert (await repo.get_execution(receipt.request_id)).subject.user_pool_id == pool_id


@pytest.mark.asyncio
@pytest.mark.parametrize("literal", ["com pleted", "comIF NOT EXISTSpleted"])
async def test_weakened_quoted_receipt_guard_is_rejected(dsr_repo, literal):
    from tldw_Server_API.app.core.AuthNZ.dsr_execution_schema import dsr_execution_schema_statements

    repo, _, _ = dsr_repo
    receipt = await recorded(dsr_repo)
    statements = dsr_execution_schema_statements(postgres=repo._is_postgres_backend())
    guard = next(s for s in statements if s.startswith("CREATE") and "receipts_update_guard" in s)
    guard = guard.replace("OLD.state='completed'", f"OLD.state='{literal}'")
    if not repo._is_postgres_backend():
        await sql_write(repo, "DROP TRIGGER dsr_execution_receipts_update_guard")
    await sql_write(repo, guard)
    with pytest.raises(ValueError, match="dsr_execution_catalog_unavailable"):
        await repo.start_execution(receipt.request_id, expected_revision=0)
    assert (await repo.get_request_by_id(receipt.request_id))["status"] == "recorded"


def test_pg_bootstrap_whitelist_accepts_only_exact_task1_guards():
    from tldw_Server_API.app.core.AuthNZ import profile_user_write_guard as guard
    from tldw_Server_API.app.core.AuthNZ.dsr_execution_schema import dsr_execution_schema_statements
    from tldw_Server_API.app.core.AuthNZ.native_storage_schema import (
        chat_pool_namespace_statements,
        native_storage_schema_statements,
    )

    lock = "LOCK TABLE public.users IN SHARE ROW EXCLUSIVE MODE"
    assert guard._guard_sql(lock, backend="postgres", connection_identity=object(), operation="execute") == lock
    with pytest.raises(guard.ProfileUserWriteRejected):
        guard._guard_sql(lock + "; SELECT 1", backend="postgres", connection_identity=object(), operation="execute")
    for statement in (
        native_storage_schema_statements(postgres=True)
        + chat_pool_namespace_statements(postgres=True)
        + dsr_execution_schema_statements(postgres=True)
    ):
        if statement.startswith(("CREATE OR REPLACE FUNCTION", "CREATE TRIGGER", "DROP TRIGGER")):
            identity = object()
            assert (
                guard._guard_sql(statement, backend="postgres", connection_identity=identity, operation="execute")
                == statement
            )
            for changed in (statement + " ", statement + "; SELECT 1"):
                with pytest.raises(guard.ProfileUserWriteRejected):
                    guard._guard_sql(changed, backend="postgres", connection_identity=identity, operation="execute")


@pytest.mark.asyncio
@pytest.mark.parametrize("damage", ["namespace_index", "pool_guard", "pool_fk"])
async def test_damaged_permanent_pool_catalog_refuses_authority(dsr_repo, damage):
    repo, user_id, _ = dsr_repo
    if damage == "namespace_index":
        await sql_write(repo, "DROP INDEX native_storage_chat_namespace")
    elif damage == "pool_guard":
        if repo._is_postgres_backend():
            await sql_write(
                repo, "ALTER TABLE public.native_storage_pools DISABLE TRIGGER native_storage_pools_update_guard"
            )
        else:
            await sql_write(repo, "DROP TRIGGER native_storage_pools_update_guard")
    elif repo._is_postgres_backend():
        await sql_write(
            repo, "ALTER TABLE public.native_storage_pools DROP CONSTRAINT native_storage_pools_user_id_fkey"
        )
    else:
        import sqlite3

        # Actual table definition damage on the isolated DB, preserving its data.
        with sqlite3.connect(repo.db_pool._sqlite_fs_path) as conn:
            conn.execute("PRAGMA writable_schema=ON")
            conn.execute(
                "UPDATE sqlite_master SET sql=replace(sql,'REFERENCES users(id) ON DELETE SET NULL','') WHERE type='table' AND name='native_storage_pools'"
            )
            conn.execute("PRAGMA writable_schema=OFF")
    with pytest.raises(NativeStorageUnavailable):
        await AuthnzNativeStorageRepo(repo.db_pool).subject_pool_identity(user_id)
    with pytest.raises(ValueError, match="dsr_execution_catalog_unavailable"):
        await recorded(dsr_repo)


@pytest.mark.asyncio
async def test_unhashable_request_categories_fail_with_fixed_error(dsr_repo):
    from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject

    repo, user_id, pool_id = dsr_repo
    with pytest.raises(ValueError, match="dsr_invalid_categories"):
        await repo.record_erasure_request(
            request_values=request_values(user_id, categories=[[]]),
            subject=FrozenChatSubject(user_id, pool_id, str(user_id), "a" * 32),
        )
    assert (await repo.list_requests(limit=10, offset=0))[1] == 0


@pytest.mark.parametrize(
    "state,outcomes",
    [
        ([], {"notes": {"state": "pending"}}),
        ("failed", {"notes": {"state": "blocked_unknown", "code": []}}),
        ("executing", {"notes": {"state": []}}),
    ],
)
def test_unhashable_receipt_values_fail_with_fixed_error(state, outcomes):
    from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import DsrExecutionReceipt, FrozenChatSubject

    with pytest.raises(ValueError, match="dsr_"):
        DsrExecutionReceipt(1, "b" * 32, FrozenChatSubject(1, "pool", "1", "a" * 32), ("notes",), 0, state, outcomes)


@pytest.mark.asyncio
@pytest.mark.parametrize("notes_state", ["pending", "blocked_unknown", "running"])
async def test_failed_chat_retains_original_verified_acknowledgment(dsr_repo, notes_state):
    repo, _, _ = dsr_repo
    receipt = await recorded(dsr_repo)
    receipt = await repo.start_execution(receipt.request_id, expected_revision=0)
    if notes_state != "pending":
        receipt = await repo.claim_category(receipt.request_id, "notes", expected_revision=receipt.revision)
    receipt = await repo.claim_category(receipt.request_id, "chat_messages", expected_revision=receipt.revision)
    if notes_state == "blocked_unknown":
        receipt = await repo.block_category(
            receipt.request_id, "notes", expected_revision=receipt.revision, code="dsr_category_outcome_unknown"
        )
    else:
        receipt = await repo.block_category(
            receipt.request_id, "chat_messages", expected_revision=receipt.revision, code="chat_cleanup_blocked"
        )
    assert receipt.state == "failed"
    original_subject = receipt.subject
    with pytest.raises(ValueError, match="dsr_category_not_claimable"):
        await repo.claim_category(receipt.request_id, "chat_messages", expected_revision=receipt.revision)
    for proof in [{"closed_epoch": 1}, {"completion_id": "c" * 32}, {"closed_epoch": True, "completion_id": "c" * 32}]:
        with pytest.raises(ValueError):
            await repo.acknowledge_category(
                receipt.request_id,
                "chat_messages",
                expected_revision=receipt.revision,
                outcome={"status": "completed", "deleted_count": 0, **proof},
            )
    proof = {"status": "completed", "deleted_count": 0, "closed_epoch": 1, "completion_id": "c" * 32}
    with pytest.raises(ValueError, match="dsr_revision_conflict"):
        await repo.acknowledge_category(
            receipt.request_id,
            "chat_messages",
            expected_revision=receipt.revision - 1,
            outcome=proof,
        )
    if notes_state == "running":
        receipt = await repo.acknowledge_category(
            receipt.request_id,
            "notes",
            expected_revision=receipt.revision,
            outcome={"status": "completed", "deleted_count": 2},
        )
        assert receipt.state == "failed"
    receipt = await repo.acknowledge_category(
        receipt.request_id,
        "chat_messages",
        expected_revision=receipt.revision,
        outcome=proof,
    )
    assert receipt.subject == original_subject
    assert receipt.outcomes["chat_messages"] == {"state": "acknowledged", **proof}
    assert receipt.state == ("failed" if notes_state == "blocked_unknown" else "executing")
    assert (await repo.get_request_by_id(receipt.request_id))["status"] == receipt.state
    assert receipt.outcomes["notes"]["state"] == ("acknowledged" if notes_state == "running" else notes_state)
    if notes_state == "running":
        receipt = await repo.complete_execution(receipt.request_id, expected_revision=receipt.revision)
        assert receipt.state == "completed"
    else:
        with pytest.raises(ValueError, match="dsr_categories_incomplete"):
            await repo.complete_execution(receipt.request_id, expected_revision=receipt.revision)


@pytest.mark.parametrize("fail", [False, True])
def test_sqlite_additive_receipt_migration_preserves_history_or_rolls_back(tmp_path, monkeypatch, fail):
    from tldw_Server_API.app.core.AuthNZ.migrations import apply_authnz_migrations

    path = tmp_path / "upgrade.db"
    apply_authnz_migrations(path, target_version=113)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(
            "INSERT INTO users(id,username,email,password_hash) VALUES (7,'prior','prior@example.invalid','unused')"
        )
        conn.execute(
            """INSERT INTO data_subject_requests(client_request_id,requester_identifier,resolved_user_id,
            request_type,status,selected_categories) VALUES ('legacy','subject',7,'erasure','failed','["notes"]')"""
        )
        conn.execute(
            """INSERT INTO native_chat_quota_reservations(user_id,user_uuid,owner_key,candidate_key,scope_type,
            size_bytes,state) VALUES (7,'prior','owner','candidate','global',31,'active')"""
        )
        conn.commit()
        requests = conn.execute("SELECT * FROM data_subject_requests").fetchall()
        charges = conn.execute("SELECT * FROM native_chat_quota_reservations").fetchall()
    if fail:
        from tldw_Server_API.app.core.AuthNZ import dsr_execution_schema

        original = dsr_execution_schema.dsr_execution_schema_statements
        monkeypatch.setattr(
            dsr_execution_schema,
            "dsr_execution_schema_statements",
            lambda *, postgres: original(postgres=postgres) + ("INVALID TASK1 DDL",),
        )
        with pytest.raises(sqlite3.OperationalError):
            apply_authnz_migrations(path, target_version=114)
    else:
        apply_authnz_migrations(path, target_version=114)
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT max(version) FROM schema_migrations").fetchone()[0] == (113 if fail else 114)
        assert conn.execute("SELECT * FROM data_subject_requests").fetchall() == requests
        assert conn.execute("SELECT * FROM native_chat_quota_reservations").fetchall() == charges
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert ("native_storage_pools" in tables) == (not fail)
        assert ("dsr_execution_receipts" in tables) == (not fail)
        if not fail:
            assert conn.execute(
                """SELECT kind,original_entity_id,length(pool_id),chat_owner_namespace_id FROM native_storage_pools
                WHERE user_id=7"""
            ).fetchall() == [("user", 7, 32, None)]
            assert conn.execute("SELECT COUNT(*) FROM dsr_execution_receipts").fetchone()[0] == 0


@pytest.mark.asyncio
async def test_resolve_original_chat_subject_uses_retired_binding(dsr_repo):
    from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject

    repo, user_id, pool_id = dsr_repo
    native = AuthnzNativeStorageRepo(repo.db_pool)
    await sql_write(repo, "DELETE FROM users WHERE id=?", (user_id,))
    subject = await native.resolve_original_chat_subject(client_id=str(user_id), owner_namespace_id="a" * 32)
    assert subject == FrozenChatSubject(user_id, pool_id, str(user_id), "a" * 32)
    with pytest.raises(ValueError, match="native_chat_original_subject_unavailable"):
        await native.resolve_original_chat_subject(client_id=str(user_id + 1), owner_namespace_id="a" * 32)


@pytest.mark.asyncio
async def test_sync_account_creation_owns_pool_insert_and_rollback(dsr_repo):
    from tldw_Server_API.app.core.AuthNZ.profile_version import VersionedUserWriteGateway

    repo, _, _ = dsr_repo
    postgres = repo._is_postgres_backend()
    raw, backend = _sync_account_backend(repo)
    gateway = VersionedUserWriteGateway("postgres" if postgres else "sqlite")
    values = {"username": "sync-port", "email": "sync@example.test", "password_hash": "hash"}
    try:
        with pytest.raises(RuntimeError, match="interrupt"):
            with backend.transaction() as conn:
                result = gateway.insert_user_sync(backend, conn, values=values)
                assert len(result.affected_user_ids) == 1
                assert (
                    len(
                        backend.execute(
                            "SELECT pool_id FROM native_storage_pools WHERE user_id=" + ("%s" if postgres else "?"),
                            result.affected_user_ids,
                            connection=conn,
                        ).rows
                    )
                    == 1
                )
                raise RuntimeError("interrupt")
        with backend.transaction() as conn:
            result = gateway.insert_user_sync(backend, conn, values=values)
            replay = gateway.insert_user_sync(backend, conn, values=values, ignore_conflict=True)
            assert replay.affected_user_ids == ()
        pool_id = await AuthnzNativeStorageRepo(repo.db_pool).subject_pool_identity(result.affected_user_ids[0])
        assert len(pool_id) == 32
    finally:
        raw.get_pool().close_all()


@pytest.mark.asyncio
async def test_partial_catalog_rolls_back_new_account(dsr_repo):
    from tldw_Server_API.app.core.AuthNZ.profile_version import VersionedUserWriteGateway

    repo, _, _ = dsr_repo
    postgres = repo._is_postgres_backend()
    await sql_write(repo, "DROP TABLE dsr_execution_receipts")
    gateway = VersionedUserWriteGateway("postgres" if postgres else "sqlite")
    with pytest.raises(TransactionError):
        async with repo.db_pool.transaction() as conn:
            await gateway.insert_user(
                conn, values={"username": "partial", "email": "partial@example.test", "password_hash": "hash"}
            )
    assert await repo.db_pool.fetchval("SELECT count(*) FROM users WHERE username='partial'") == 0


def _sync_account_backend(repo):
    from tldw_Server_API.app.core.AuthNZ.profile_user_sync_boundary import _guard_authnz_sync_backend
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
    from tldw_Server_API.app.core.DB_Management.backends.postgresql_backend import PostgreSQLBackend
    from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend

    postgres = repo._is_postgres_backend()
    if postgres:
        from urllib.parse import urlparse

        url = os.environ["DATABASE_URL"]
        assert urlparse(url).path.lstrip("/") == repo._test_database_name
        raw = PostgreSQLBackend(DatabaseConfig(backend_type=BackendType.POSTGRESQL, connection_string=url))
    else:
        raw = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=repo.db_pool._sqlite_fs_path))
    return raw, _guard_authnz_sync_backend(raw)


@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [False, True])
async def test_installed_pool_index_required_before_account_commit(dsr_repo, sync):
    from tldw_Server_API.app.core.AuthNZ.profile_version import VersionedUserWriteGateway

    repo, _, _ = dsr_repo
    await sql_write(repo, "DROP INDEX native_storage_live_user")
    gateway = VersionedUserWriteGateway("postgres" if repo._is_postgres_backend() else "sqlite")
    values = {"username": "index-test", "email": "index@example.test", "password_hash": "hash"}
    if sync:
        raw, backend = _sync_account_backend(repo)
        try:
            with pytest.raises(ValueError, match="dsr_execution_catalog_unavailable"):
                with backend.transaction() as conn:
                    gateway.insert_user_sync(backend, conn, values=values)
        finally:
            raw.get_pool().close_all()
    else:
        with pytest.raises(ValueError, match="dsr_execution_catalog_unavailable"):
            async with repo.db_pool.transaction() as conn:
                await gateway.insert_user(conn, values=values)
    assert await repo.db_pool.fetchval("SELECT count(*) FROM users WHERE username='index-test'") == 0


def test_sqlite_114_rejects_preexisting_damaged_guard(tmp_path):
    from tldw_Server_API.app.core.AuthNZ.migrations import apply_authnz_migrations
    from tldw_Server_API.app.core.AuthNZ.native_storage_schema import native_storage_schema_statements

    path = tmp_path / "colliding-guard.db"
    apply_authnz_migrations(path, target_version=113)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(native_storage_schema_statements(postgres=False)[0])
        conn.execute(
            "CREATE TRIGGER native_storage_pools_update_guard BEFORE UPDATE ON native_storage_pools BEGIN SELECT 1; END"
        )
        conn.commit()
    with pytest.raises(ValueError, match="dsr_execution_catalog_unavailable"):
        apply_authnz_migrations(path, target_version=114)
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT max(version) FROM schema_migrations").fetchone() == (113,)
        assert conn.execute("SELECT 1 FROM sqlite_master WHERE name='dsr_execution_receipts'").fetchone() is None


@pytest.mark.asyncio
async def test_sqlite_installed_receipt_readiness_refuses_damaged_guard(dsr_repo):
    repo, _, _ = dsr_repo
    await sql_write(repo, "DROP TRIGGER dsr_execution_receipts_update_guard")
    with pytest.raises(ValueError, match="dsr_execution_catalog_unavailable"):
        await repo.ensure_schema()


@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("effect", ["absent", "wrong"])
async def test_unconfirmed_pool_insert_rolls_back_account(dsr_repo, sync, effect):
    """Independently exercise the returned-row check after a real catalog inspection."""
    from tldw_Server_API.app.core.AuthNZ.profile_user_write_guard import _profile_user_connection_identity
    from tldw_Server_API.app.core.AuthNZ.profile_version import VersionedUserWriteGateway

    repo, _, _ = dsr_repo
    postgres = repo._is_postgres_backend()
    gateway = VersionedUserWriteGateway("postgres" if postgres else "sqlite")
    values = {"username": "unconfirmed", "email": "unconfirmed@example.test", "password_hash": "hash"}
    replacement = "SELECT pool_id,kind,original_entity_id,user_id FROM native_storage_pools" + (
        " WHERE 1=0" if effect == "absent" else " LIMIT 1"
    )

    def inserts_pool(sql):
        return type(sql) is str and sql.lstrip().startswith(
            ("INSERT INTO main.native_storage_pools", "INSERT INTO public.native_storage_pools")
        )

    if sync:
        raw, backend = _sync_account_backend(repo)

        class SuppressPoolInsert:
            def execute(self, sql, params=(), *, connection):
                if inserts_pool(sql):
                    return backend.execute(replacement, (), connection=connection)
                return backend.execute(sql, params, connection=connection)

        try:
            with pytest.raises(ValueError, match="native_subject_pool_write_failed"):
                with backend.transaction() as conn:
                    gateway.insert_user_sync(SuppressPoolInsert(), conn, values=values)
        finally:
            raw.get_pool().close_all()
    else:
        with pytest.raises(ValueError, match="native_subject_pool_write_failed"):
            async with repo.db_pool.transaction() as conn:

                class SuppressPoolInsert:
                    _authnz_profile_user_guard_identity = _profile_user_connection_identity(conn)

                    def __getattr__(self, key):
                        return getattr(conn, key)

                    async def execute(self, sql, *args):
                        if inserts_pool(sql):
                            return await conn.execute(replacement, *(() if postgres else ((),)))
                        return await conn.execute(sql, *args)

                    async def fetch(self, sql, *args):
                        if inserts_pool(sql):
                            return await conn.fetch(replacement)
                        return await conn.fetch(sql, *args)

                await gateway.insert_user(SuppressPoolInsert(), values=values)
    assert await repo.db_pool.fetchval("SELECT count(*) FROM users WHERE username='unconfirmed'") == 0


@pytest.mark.asyncio
async def test_sqlite_full_pool_reopen_refuses_damaged_catalog(dsr_repo):
    repo, _, _ = dsr_repo
    await sql_write(repo, "DROP INDEX native_storage_chat_namespace")
    with pytest.raises(ValueError, match="dsr_execution_catalog_unavailable"):
        await repo.db_pool._create_sqlite_schema()
