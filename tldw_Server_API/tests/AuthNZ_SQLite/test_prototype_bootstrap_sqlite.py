"""Exercise prototype storage through application setup and real request dependencies."""

import sqlite3
from datetime import datetime, timedelta, timezone
from functools import partial

import asyncpg
import pytest

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.initialize import setup_database
from tldw_Server_API.app.core.AuthNZ.repos.prototype_workspaces_repo import PrototypeWorkspacesRepo
from tldw_Server_API.app.core.Prototype_Workspaces.access import PrototypeAccessService
from tldw_Server_API.app.core.Prototype_Workspaces.service import PrototypeWorkspaceService
from tldw_Server_API.tests.AuthNZ_SQLite._sessions_http_fixtures import bearer, login

pytestmark = pytest.mark.asyncio

_BASE = "/api/v1/prototype"
_INDEXES = {
    "workspaces_owner_updated", "workspaces_archived_at_cleanup", "snapshots_workspace_created",
    "shared_actors_workspace", "shared_actors_active_lookup", "shared_actors_expires_revoked_cleanup",
    "shared_actors_share_link_revoked", "sessions_workspace_updated", "sessions_workspace_active_updated",
    "sessions_active_lookup", "sessions_revoked_at_cleanup", "sessions_expires_at_cleanup",
    "preview_handles_workspace", "preview_handles_session", "preview_handles_scope_active",
    "preview_handles_active_scope", "preview_handles_inactive_revoked_cleanup",
    "promotion_requests_workspace_status", "promotion_requests_workspace_status_updated",
}


async def _bootstrap() -> PrototypeWorkspacesRepo:
    """Check all six relations and the named lookup and retention indexes."""
    assert await setup_database()
    pool = await get_db_pool()
    repo = PrototypeWorkspacesRepo(pool)
    await repo.ensure_tables()
    query = (
        "SELECT indexname AS name FROM pg_indexes WHERE schemaname = 'public' AND indexname LIKE 'idx_prototype_%'"
        if pool.pool is not None else
        "SELECT name FROM sqlite_master WHERE type = 'index' AND name LIKE 'idx_prototype_%'"
    )
    indexes = {row["name"] for row in await pool.fetchall(query)}
    assert {"idx_prototype_" + suffix for suffix in _INDEXES} <= indexes
    return repo


async def _check_constraints(repo, workspace, session_id, handle):
    """Database constraints protect scope even when callers bypass repository validation."""
    pool = repo.db_pool
    conflict = asyncpg.UniqueViolationError if pool.pool else sqlite3.IntegrityError
    invalid = asyncpg.CheckViolationError if pool.pool else sqlite3.IntegrityError
    foreign = asyncpg.ForeignKeyViolationError if pool.pool else sqlite3.IntegrityError
    with pytest.raises(conflict):
        await pool.execute(
            """INSERT INTO prototype_preview_handles
               (id, preview_scope, scope_id, prototype_workspace_id, prototype_session_id,
                actor_key, target_ref, runtime_policy_profile)
               SELECT 'another', preview_scope, scope_id, prototype_workspace_id, prototype_session_id,
                      actor_key, target_ref, runtime_policy_profile
               FROM prototype_preview_handles WHERE id = ?""", handle,
        )
    with pytest.raises(invalid):
        await pool.execute(
            "INSERT INTO prototype_snapshots (id, prototype_workspace_id) VALUES ('anonymous', ?)", workspace["id"],
        )
    with pytest.raises(invalid):
        await pool.execute(
            "UPDATE prototype_sessions SET actor_user_id = ? WHERE id = ?", workspace["owner_user_id"], session_id,
        )
    with pytest.raises(invalid):
        await pool.execute(
            "UPDATE prototype_promotion_requests SET status = 'unknown' WHERE prototype_session_id = ?", session_id,
        )
    other = await PrototypeWorkspaceService(repo=repo).create_workspace(
        owner_user_id=workspace["owner_user_id"], title="Another scope", creation_source="template",
    )
    actor = await repo.create_shared_actor(
        prototype_workspace_id=other["id"], share_link_id=44, display_name="Another",
        runtime_policy_profile="external",
    )
    with pytest.raises(foreign):
        await pool.execute(
            "UPDATE prototype_sessions SET actor_shared_actor_id = ? WHERE id = ?", actor["id"], session_id,
        )
    with pytest.raises(foreign):
        await pool.execute(
            "UPDATE prototype_sessions SET base_snapshot_id = ? WHERE id = ?", other["canonical_snapshot_id"], session_id,
        )
    with pytest.raises(foreign):
        await pool.execute(
            "UPDATE prototype_preview_handles SET prototype_workspace_id = ? WHERE id = ?", other["id"], handle,
        )
    with pytest.raises(foreign):
        await pool.execute(
            "UPDATE prototype_promotion_requests SET candidate_snapshot_id = ? WHERE prototype_session_id = ?",
            other["canonical_snapshot_id"], session_id,
        )


async def test_prototype_lifecycle_after_bootstrap(two_user_client, tmp_path, monkeypatch):
    """Exercise public routes plus the worker operations that have no corresponding HTTP routes."""
    ctx = two_user_client
    client = ctx.client
    call = client.portal.call
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "prototype-jobs.db"))
    repo = call(_bootstrap)
    service = PrototypeWorkspaceService(repo=repo)
    headers = bearer(login(client, "alice", ctx.password))
    policy = {"nested": {"enabled": True, "title": "Résumé"}}
    created = client.post(
        f"{_BASE}-workspaces", headers=headers,
        json={"title": "Bootstrap", "creation_source": "prompt", "prompt": "Create",
              "preview_policy": policy, "designated_promoter_ids": [ctx.bob_id]},
    )
    assert created.status_code == 201
    workspace = created.json()
    wid = workspace["id"]
    path = f"{_BASE}-workspaces/{wid}"
    expiry = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    actor = call(partial(
        PrototypeAccessService(repo).exchange_external_collaborator,
        prototype_workspace_id=wid, share_link_id=43, display_name="Reviewer",
        resume_cookie_value=None, expires_at=expiry,
    ))
    started = client.post(f"{_BASE}-sessions", json={"session_token": actor.session_token})
    assert started.status_code == 202
    sid = started.json()["prototype_session_id"]
    snapshot = call(partial(
        service.save_session_snapshot, prototype_session_id=sid,
        storage_ref="prototype://revision", diff_summary={"added": ["index.html"]},
    ))
    revision = snapshot["snapshot_id"]
    assert snapshot["parent_snapshot_id"] == workspace["canonical_snapshot_id"]
    grant = call(partial(
        service.boot_preview, prototype_workspace_id=wid, prototype_session_id=sid,
        snapshot_id=revision, runtime_target_url="runtime://revision",
    ))
    handle = grant["preview_handle"]
    assert client.post(f"{_BASE}-previews/{handle}/renew", headers=headers, json={}).status_code == 200
    promotion = client.post(
        f"{_BASE}-promotions",
        json={"prototype_workspace_id": wid, "prototype_session_id": sid,
              "candidate_snapshot_id": revision, "session_token": actor.session_token},
    )
    assert promotion.status_code == 201
    review = client.post(
        f"{_BASE}-promotions/{promotion.json()['id']}/review", headers=headers, json={"decision": "approve"},
    )
    assert review.status_code == 200
    assert review.json()["status"] == "promoted"
    repo = call(_bootstrap)
    call(_check_constraints, repo, workspace, sid, handle)
    detail = client.get(path, headers=headers).json()
    assert detail["canonical_snapshot_id"] == revision
    assert detail["preview_policy"] == policy
    assert detail["designated_promoter_ids"] == [ctx.bob_id]
    assert detail["promotion_requests"][0]["status"] == "promoted"
    assert detail["sessions"][0]["last_saved_snapshot_id"] == revision
    assert len(detail["snapshots"]) == 2
    assert call(repo.get_shared_actor, actor.shared_actor_id)["display_name"] == "Reviewer"
    call(partial(repo.archive_workspace, wid, archived_at=datetime.now(timezone.utc).isoformat()))
    assert client.get(path, headers=headers).json()["is_archived"]

    removed = call(partial(repo.cleanup_retained_state, archived_workspace_before=expiry))
    assert removed["archived_workspaces_deleted"] == 1
    assert call(repo.get_session, sid) is None
    assert call(repo.get_shared_actor, actor.shared_actor_id) is None
    assert call(repo.get_snapshot, revision) is None
    assert call(repo.get_preview_handle_record, handle) is None
    assert call(repo.get_promotion_request, promotion.json()["id"]) is None
