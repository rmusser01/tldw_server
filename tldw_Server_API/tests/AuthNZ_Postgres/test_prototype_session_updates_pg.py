"""Run the prototype session update contract against PostgreSQL timestamp and row types."""

from datetime import datetime, timedelta, timezone

import pytest

from tldw_Server_API.app.core.AuthNZ.repos.prototype_workspaces_repo import PrototypeWorkspacesRepo
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

pytestmark = [pytest.mark.asyncio, pytest.mark.postgres]


async def test_partial_and_guarded_prototype_session_update(test_db_pool):
    """Use the production bootstrap and real workspace-scoped references."""
    repo = PrototypeWorkspacesRepo(test_db_pool)
    await repo.ensure_tables()
    owner = await ensure_test_user(test_db_pool, "prototype-session-owner")
    workspace = await repo.create_workspace(owner_user_id=owner, title="Sample", creation_source="prompt")
    wid = workspace["id"]
    await repo.create_snapshot(prototype_workspace_id=wid, snapshot_id="base", created_by_user_id=owner)
    async with repo.transaction() as writer:
        now = datetime.now(timezone.utc)
        session = await writer.create_session(
            prototype_workspace_id=wid, base_snapshot_id="base", actor_type="owner",
            actor_user_id=owner, expires_at=(now + timedelta(days=1)).isoformat(),
        )
        sid = session["id"]
        updated = await writer.update_session_state(
            sid, require_active=True, last_saved_snapshot_id="head", last_activity_at=now.isoformat()
        )
        assert updated["last_activity_at"] == now
        updated = await writer.update_session_state(sid, preview_status="ready", require_active=True)
        assert (updated["last_saved_snapshot_id"], updated["preview_status"]) == ("head", "ready")
        assert updated["last_activity_at"] == updated["updated_at"]
        await writer.replace_active_preview_handle_record(
            preview_handle="handle", preview_scope="session", scope_id="scope",
            prototype_workspace_id=wid, prototype_session_id=sid, actor_key="owner",
            target_ref="base", runtime_policy_profile="owner",
        )
        assert await writer.revoke_preview_handle_record("handle", revoked_at=now.isoformat())
        restored = await writer.restore_preview_handle_record_if_scope_unclaimed("handle")
        assert restored["is_active"]
        await writer.revoke_preview_handle_record("handle", revoked_at=now)
        await writer.update_session_state(sid, revoked_at=now.isoformat())
        assert await writer.restore_preview_handle_record_if_scope_unclaimed("handle") is None
        assert await writer.update_session_state(sid, require_active=True, preview_status="queued") is None
        assert await writer.update_session_state("missing") is None
        persisted = await writer.get_session(sid)
        assert persisted["is_revoked"] and persisted["preview_status"] == "ready"
