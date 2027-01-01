"""A bulk preview must report the whole target's rollback on a persisted email collision."""

from contextlib import AsyncExitStack
from uuid import uuid4

import aiosqlite
import asyncpg
import pytest

from tldw_Server_API.app.core.AuthNZ.profile_version import VersionedUserWriteGateway
from tldw_Server_API.app.core.UserProfiles.version_gateway import ProfileVersionGateway
from tldw_Server_API.tests.UserProfile import test_bulk_membership_preview
from tldw_Server_API.tests.UserProfile.test_profile_role_update_validation import _bulk_receipt

membership_db = test_bulk_membership_preview.membership_db


@pytest.mark.asyncio
async def test_bulk_email_collision_discards_earlier_receipt_entries_for_only_that_target(
    membership_db,
    monkeypatch,
):
    pool, actor, target = membership_db
    backend = "postgres" if pool.pool is not None else "sqlite"
    email = "receipt-owner@example.com"
    async with pool.transaction() as conn:
        created = await VersionedUserWriteGateway(backend).insert_user(
            conn,
            values={
                "username": "receipt-owner",
                "email": email,
                "uuid": str(uuid4()),
                "password_hash": uuid4().hex,
                "is_active": True,
            },
        )
    owner = created.affected_user_ids[0]
    gateway = ProfileVersionGateway(pool)
    before_target = await gateway.read(target)
    before_owner = await gateway.read(owner)
    updates = [("identity.email", "free@example.com"), ("identity.email", email.upper())]
    for dry_run in (True, False):
        response, audit = await _bulk_receipt(monkeypatch, {"actor": actor}, [target, owner], updates, dry_run=dry_run)
        by_user = {item.user_id: item for item in response.results}
        failed, accepted = by_user[target], by_user[owner]
        assert (failed.applied, failed.diffs, failed.error) == ([], [], "update_failed")
        assert accepted.applied == ["identity.email", "identity.email"]
        assert (audit["updated"], audit["failed"]) == (1, 1)
        assert await gateway.read(target) == before_target
        assert (await gateway.read(owner) == before_owner) == dry_run
        assert await pool.fetchval("SELECT email FROM users WHERE id = ?", target) == "preview-target@example.com"
        assert await pool.fetchval("SELECT email FROM users WHERE id = ?", owner) == email


@pytest.mark.asyncio
async def test_only_first_target_can_claim_an_initially_free_bulk_email(membership_db, monkeypatch):
    pool, actor, first = membership_db
    async with pool.transaction() as conn:
        created = await VersionedUserWriteGateway("postgres" if pool.pool else "sqlite").insert_user(
            conn,
            values={
                "username": "second-target",
                "email": "second@example.com",
                "uuid": str(uuid4()),
                "password_hash": uuid4().hex,
                "is_active": True,
            },
        )
    second = created.affected_user_ids[0]
    key = "identity.email"
    for dry_run in (True, False):
        response, audit = await _bulk_receipt(
            monkeypatch, {"actor": actor}, [first, second], [(key, "FREE@EXAMPLE.COM")], dry_run=dry_run
        )
        assert [(r.user_id, r.applied, r.error) for r in response.results] == [
            (first, [key], None),
            (second, [], "update_failed"),
        ]
        assert (audit["updated"], audit["failed"]) == (1, 1)
        assert await pool.fetchval("SELECT email FROM users WHERE id = ?", first) == (
            "preview-target@example.com" if dry_run else "free@example.com"
        )
        assert await pool.fetchval("SELECT email FROM users WHERE id = ?", second) == "second@example.com"


@pytest.mark.asyncio
async def test_profile_email_owner_reads_the_same_users_table_as_the_writer(membership_db, request):
    from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
    from tldw_Server_API.app.core.AuthNZ.transaction_bound_pool import TransactionBoundPool

    pool, _, target = membership_db
    postgres = pool.pool is not None
    # Construct a connection already containing a shadow table. The production
    # transaction wrapper rightly refuses to create this fixture itself.
    async with AsyncExitStack() as stack:
        if postgres:
            conn = await asyncpg.connect(request.getfixturevalue("pg_temp_db")["dsn"])
            stack.push_async_callback(conn.close)
        else:
            conn = await stack.enter_async_context(aiosqlite.connect(pool.db_path))
        db = TransactionBoundPool(conn, postgres=postgres)
        await db.execute("CREATE TEMP TABLE users (id INTEGER, email TEXT)")
        email = "preview-target@example.com"
        assert await db.fetchone("SELECT id FROM users WHERE email = ?", email) is None
        assert await AuthnzUsersRepo(db).profile_email_owner(email) == target
