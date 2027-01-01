"""Ordinary share links remain attached to the source token and recipient."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from tldw_Server_API.app.core.Sharing.share_token_service import ShareTokenService


@pytest.mark.asyncio
async def test_failed_redemption_rolls_back_the_workspace_handle_and_does_not_charge(repo, sharing_db):
    sharing_db.commit()
    sharing_db.execute("PRAGMA foreign_keys=ON")
    token = await ShareTokenService(repo).generate_token(
        resource_type="workspace", resource_id="retry", owner_user_id=1, max_uses=1
    )
    with pytest.raises(sqlite3.IntegrityError):
        await repo.redeem_library_token(token["id"], 32190)
    assert (await repo.get_token(token["id"]))["use_count"] == 0
    assert sharing_db.execute("SELECT COUNT(*) FROM shared_workspaces").fetchone()[0] == 0
    assert await repo.redeem_library_token(token["id"], 2) == "created"


def test_upgrade_retains_workspace_handles_indexes_and_sequence_across_rerun():
    from tldw_Server_API.app.core.AuthNZ.migrations import (
        migration_001_create_users_table,
        migration_077_create_sharing_tables,
        migration_111_create_share_library_links,
    )

    with sqlite3.connect(":memory:") as conn:
        migration_001_create_users_table(conn)
        migration_077_create_sharing_tables(conn)
        conn.execute("CREATE INDEX local_share_name ON shared_workspaces(workspace_id)")
        conn.execute("""INSERT INTO shared_workspaces(id, workspace_id, owner_user_id, share_scope_type, share_scope_id, created_by)
                        VALUES (37, 'old', 7, 'org', 11, 7)""")
        conn.execute("UPDATE sqlite_sequence SET seq=60 WHERE name='shared_workspaces'")
        conn.execute("CREATE TABLE share_token_recipients(incomplete INTEGER)")
        with pytest.raises(sqlite3.OperationalError, match="no such column"):
            migration_111_create_share_library_links(conn)
        original = conn.execute("SELECT sql FROM sqlite_master WHERE name='shared_workspaces'").fetchone()[0]
        assert "'token'" not in original
        assert conn.execute("SELECT id FROM shared_workspaces").fetchall() == [(37,)]
        conn.execute("DROP TABLE share_token_recipients")
        for _ in range(2):
            migration_111_create_share_library_links(conn)
        assert conn.execute("SELECT id, share_scope_type FROM shared_workspaces").fetchall() == [(37, "org")]
        assert conn.execute("SELECT seq FROM sqlite_sequence WHERE name='shared_workspaces'").fetchone() == (60,)
        assert conn.execute("SELECT 1 FROM sqlite_master WHERE name='local_share_name'").fetchone() == (1,)


def test_a_database_without_sharing_tables_is_left_alone():
    """Like the migrations before it, this one skips a database that never had the tables it extends."""
    from tldw_Server_API.app.core.AuthNZ.migrations import migration_111_create_share_library_links

    with sqlite3.connect(":memory:") as conn:
        migration_111_create_share_library_links(conn)
        assert conn.execute("SELECT name FROM sqlite_master").fetchall() == []


@pytest.mark.asyncio
async def test_workspace_redemption_uses_one_slot_and_keeps_explicit_share_independent(repo, sharing_db):
    sharing_db.execute(
        "INSERT INTO users (id, username, email, password_hash) VALUES (3, 'sam', 'sam@test.com', 'hash')"
    )
    sharing_db.commit()
    tokens = ShareTokenService(repo)
    token = await tokens.generate_token(
        resource_type="workspace",
        resource_id="source",
        owner_user_id=1,
        access_level="view_chat",
        allow_clone=False,
        max_uses=1,
    )
    grant = await repo.create_share(
        workspace_id="source", owner_user_id=1, share_scope_type="team", share_scope_id=10, created_by=1
    )
    assert await repo.redeem_library_token(token["id"], 2) == "created"
    assert await repo.redeem_library_token(token["id"], 2) == "existing"
    assert await repo.redeem_library_token(token["id"], 3) is None
    assert (await repo.get_token(token["id"]))["use_count"] == 1
    listed = await repo.list_active_shares_for_user(2)
    linked = next(row for row in listed if row["id"] != grant["id"])
    assert linked["workspace_id"] == "source" and not linked["allow_clone"]
    assert (await repo.get_active_share_for_user(linked["id"], 2))["share_scope_type"] == "token"
    assert await repo.get_active_share_for_user(linked["id"], 3) is None
    await repo.revoke_token(token["id"])
    assert await repo.redeem_library_token(token["id"], 2) is None
    assert await repo.get_active_share_for_user(linked["id"], 2) is None
    assert [row["id"] for row in await repo.list_active_shares_for_user(2)] == [grant["id"]]


@pytest.mark.asyncio
async def test_chatbook_link_follows_token_expiry_for_only_its_recipient(repo, sharing_db):
    tokens = ShareTokenService(repo)
    token = await tokens.generate_token(
        resource_type="chatbook",
        resource_id="owner-export",
        owner_user_id=1,
        expires_at=(datetime.now(timezone.utc) + timedelta(days=1)).isoformat(),
    )
    assert await repo.redeem_library_token(token["id"], 2) == "created"
    assert await repo.list_library_chatbooks(1) == []
    [link] = await repo.list_library_chatbooks(2)
    assert link["resource_id"] == "owner-export"
    assert (await repo.get_library_chatbook(link["link_id"], 2))["owner_user_id"] == 1
    assert await repo.get_library_chatbook(link["link_id"], 1) is None
    sharing_db.execute(
        "UPDATE share_tokens SET expires_at = ? WHERE id = ?",
        ((datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(), token["id"]),
    )
    sharing_db.commit()
    assert await repo.redeem_library_token(token["id"], 2) is None
    assert await repo.list_library_chatbooks(2) == []
    assert await repo.get_library_chatbook(link["link_id"], 2) is None


@pytest.mark.asyncio
async def test_existing_iso_compact_expiry_can_be_redeemed_and_remains_readable(repo):
    future = (datetime.now(timezone.utc) + timedelta(days=1)).strftime("%Y%m%dT%H%M%S+0000")
    tokens = ShareTokenService(repo)
    token = await tokens.generate_token(
        resource_type="chatbook", resource_id="dated", owner_user_id=1, expires_at=future
    )
    assert await tokens.validate_token(token["raw_token"]) is not None
    assert await repo.redeem_library_token(token["id"], 2) == "created"
    assert (await repo.get_library_chatbook(token["id"], 2))["resource_id"] == "dated"
