"""Run the prototype session update contract against PostgreSQL timestamp and row types."""

from datetime import datetime, timedelta, timezone

import pytest
import pytest_asyncio

from tldw_Server_API.app.core.AuthNZ.repos.prototype_workspaces_repo import PrototypeWorkspacesRepo
from tldw_Server_API.tests.helpers.authnz_seed import unmanaged_authnz_pg_connection

pytestmark = [pytest.mark.asyncio, pytest.mark.postgres]


@pytest_asyncio.fixture
async def session_repo(test_db_pool):
    # The shipped prototype migration is SQLite-only. Exercise the adapter with equivalent native types.
    async with unmanaged_authnz_pg_connection() as seed:
        await seed.execute(
            """
            CREATE TABLE prototype_sessions (
                id TEXT PRIMARY KEY, prototype_workspace_id TEXT, base_snapshot_id TEXT,
                actor_user_id INTEGER, actor_shared_actor_id TEXT, actor_type TEXT, share_link_id INTEGER,
                acp_session_id TEXT, sandbox_session_id TEXT, sandbox_run_id TEXT, runtime_status TEXT,
                preview_handle TEXT, preview_status TEXT, last_saved_snapshot_id TEXT,
                last_activity_at TIMESTAMPTZ, expires_at TIMESTAMPTZ, revoked_at TIMESTAMPTZ,
                created_at TIMESTAMPTZ, updated_at TIMESTAMPTZ
            );
            CREATE TABLE prototype_preview_handles (
                id TEXT PRIMARY KEY, preview_scope TEXT, scope_id TEXT, prototype_workspace_id TEXT,
                prototype_session_id TEXT, actor_key TEXT, target_ref TEXT, runtime_policy_profile TEXT,
                metadata_json TEXT, is_active BOOLEAN, created_at TIMESTAMPTZ, revoked_at TIMESTAMPTZ
            )
            """
        )
        try:
            yield PrototypeWorkspacesRepo(test_db_pool)
        finally:
            await seed.execute("DROP TABLE prototype_preview_handles, prototype_sessions")


async def test_partial_and_guarded_prototype_session_update(session_repo):
    async with session_repo.transaction() as writer:
        now = datetime.now(timezone.utc)
        await writer.db_pool.execute(
            "INSERT INTO prototype_sessions (id, actor_user_id, expires_at) VALUES (?, ?, ?)",
            ("session", 1, now + timedelta(days=1)),
        )
        updated = await writer.update_session_state(
            "session", require_active=True, last_saved_snapshot_id="head", last_activity_at=now.isoformat()
        )
        assert updated["last_activity_at"] == now
        updated = await writer.update_session_state("session", preview_status="ready", require_active=True)
        assert (updated["last_saved_snapshot_id"], updated["preview_status"]) == ("head", "ready")
        assert updated["last_activity_at"] == updated["updated_at"]
        await writer.db_pool.execute(
            "INSERT INTO prototype_preview_handles (id, preview_scope, scope_id, prototype_session_id, is_active) "
            "VALUES (?, ?, ?, ?, ?)",
            ("handle", "session", "scope", "session", False),
        )
        restored = await writer.restore_preview_handle_record_if_scope_unclaimed("handle")
        assert restored["is_active"]
        await writer.revoke_preview_handle_record("handle", revoked_at=now)
        await writer.update_session_state("session", revoked_at=now.isoformat())
        assert await writer.restore_preview_handle_record_if_scope_unclaimed("handle") is None
        assert await writer.update_session_state("session", require_active=True, preview_status="queued") is None
        assert await writer.update_session_state("missing") is None
        persisted = await writer.get_session("session")
        assert persisted["is_revoked"] and persisted["preview_status"] == "ready"
