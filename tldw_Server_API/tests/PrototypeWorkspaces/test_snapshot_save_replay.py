"""A redelivered prototype save reads its original snapshot without moving the branch."""

import pytest

from tldw_Server_API.app.core.exceptions import PrototypeTerminalRuntimeError
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Prototype_Workspaces.jobs import PrototypeWorkspaceJobs
from tldw_Server_API.app.core.Prototype_Workspaces.jobs_worker import handle_prototype_job
from tldw_Server_API.app.core.Prototype_Workspaces.service import PrototypeWorkspaceService


@pytest.mark.asyncio
@pytest.mark.parametrize("branch_state", ["active", "archived", "revoked_session", "revoked_actor"])
async def test_redelivered_save_preserves_newer_head_and_activity(repo, tmp_path, branch_state):
    service = PrototypeWorkspaceService(repo=repo)
    workspace = await service.create_workspace(owner_user_id=1, title="Draft", creation_source="prompt")
    actor = await repo.create_shared_actor(
        prototype_workspace_id=workspace["id"],
        share_link_id=7,
        display_name="Editor",
        runtime_policy_profile="locked_collab",
    )
    branch = await service.create_or_reuse_branch_session(
        prototype_workspace_id=workspace["id"],
        actor_type="external_collaborator",
        actor_shared_actor_id=actor["id"],
        share_link_id=actor["share_link_id"],
    )
    session_id = branch["session"]["id"]
    manager = JobManager(db_path=tmp_path / "jobs.sqlite", backend="sqlite")
    jobs = PrototypeWorkspaceJobs(repo=repo, jobs_manager=manager)
    deliveries = []
    for name in ("A", "B", "C"):
        queued = await jobs.enqueue_snapshot_save(
            prototype_session_id=session_id,
            save_request_id=name,
            storage_ref=f"prototype://{name}",
            diff_summary={"revision": name},
        )
        deliveries.append(manager.get_job(queued["id"], owner_user_id="1"))
    first, second, third = deliveries
    first_result = await handle_prototype_job(first, service=service)
    second_result = await handle_prototype_job(second, service=service)
    saved = await repo.get_snapshot(first_result["snapshot_id"])
    if branch_state == "archived":
        await repo.archive_workspace(workspace["id"])
    elif branch_state == "revoked_session":
        await repo.update_session_state(session_id, revoked_at="2025-01-01T00:00:00+00:00")
    elif branch_state == "revoked_actor":
        await repo.revoke_shared_actor(actor["id"])

    before = await repo.get_session(session_id)
    snapshots = await repo.list_snapshots_for_workspace(workspace["id"])
    replayed = await handle_prototype_job(first, service=PrototypeWorkspaceService(repo=repo))
    receipt = await service.save_session_snapshot(
        prototype_session_id=session_id, snapshot_id=first_result["snapshot_id"]
    )
    assert replayed == first_result and receipt == saved  # nosec B101
    assert await repo.get_session(session_id) == before  # nosec B101
    assert await repo.list_snapshots_for_workspace(workspace["id"]) == snapshots  # nosec B101
    assert before["last_saved_snapshot_id"] == second_result["snapshot_id"]  # nosec B101
    if branch_state == "active":
        result = await handle_prototype_job(third, service=service)
        newest = await repo.get_snapshot(result["snapshot_id"])
        assert newest["parent_snapshot_id"] == second_result["snapshot_id"]  # nosec B101
        assert (await repo.get_session(session_id))["last_saved_snapshot_id"] == newest["snapshot_id"]  # nosec B101
    else:
        with pytest.raises(PrototypeTerminalRuntimeError, match="archived|revoked") as failure:
            await handle_prototype_job(third, service=service)
        assert not failure.value.retryable  # nosec B101
        assert await repo.get_session(session_id) == before  # nosec B101
        assert await repo.get_snapshot(third["payload"]["snapshot_id"]) is None  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("separate_workspace", [False, True])
async def test_snapshot_owned_by_another_branch_still_rejects_the_save(repo, separate_workspace):
    service = PrototypeWorkspaceService(repo=repo)
    workspace = await service.create_workspace(owner_user_id=1, title="First", creation_source="prompt")
    original = await service.create_or_reuse_branch_session(
        prototype_workspace_id=workspace["id"],
        actor_type="owner",
        actor_user_id=1,
    )
    record = await service.save_session_snapshot(prototype_session_id=original["session"]["id"], snapshot_id="owned")
    if separate_workspace:
        workspace = await service.create_workspace(owner_user_id=2, title="Second", creation_source="prompt")
    contender = await service.create_or_reuse_branch_session(
        prototype_workspace_id=workspace["id"],
        actor_type="internal_collaborator",
        actor_user_id=2,
    )
    session = contender["session"]
    with pytest.raises(ValueError, match="already belongs to a different prototype save"):
        await service.save_session_snapshot(prototype_session_id=session["id"], snapshot_id=record["snapshot_id"])
    assert await repo.get_session(session["id"]) == session  # nosec B101
    assert await repo.get_snapshot("owned") == record  # nosec B101
