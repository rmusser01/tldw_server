"""Task 4 coverage for candidate promotion and publish validation."""
from __future__ import annotations

import asyncio
import importlib
import sqlite3
from contextlib import closing
from datetime import datetime
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.repos.prototype_workspaces_repo import PrototypeWorkspacesRepo
from tldw_Server_API.app.core.exceptions import PrototypeTerminalRuntimeError
from tldw_Server_API.app.core.Prototype_Workspaces.jobs import PrototypeWorkspaceJobs
from tldw_Server_API.app.core.Prototype_Workspaces.jobs_worker import handle_prototype_job
from tldw_Server_API.app.core.Prototype_Workspaces.service import PrototypeWorkspaceService

pytestmark = pytest.mark.unit


def _load_attr(module: Any, *names: str) -> Any:
    for name in names:
        if hasattr(module, name):
            return getattr(module, name)
    raise AttributeError(f"Module {module.__name__} does not define any of: {', '.join(names)}")


class _AlwaysFailingPublishValidator:
    async def validate(self, **kwargs: Any) -> dict[str, Any]:
        return {"ok": False, "reason": "synthetic publish validation failure"}

    async def validate_publish_candidate(self, **kwargs: Any) -> dict[str, Any]:
        return await self.validate(**kwargs)

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        return await self.validate(**kwargs)


class _AlwaysPassingPublishValidator:
    async def validate(self, **kwargs: Any) -> dict[str, Any]:
        return {"ok": True}

    async def validate_publish_candidate(self, **kwargs: Any) -> dict[str, Any]:
        return await self.validate(**kwargs)

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        return await self.validate(**kwargs)


@pytest.fixture
def promotion_service(repo):
    module = importlib.import_module("tldw_Server_API.app.core.Prototype_Workspaces.service")
    service_cls = _load_attr(module, "PrototypePromotionService", "PrototypeWorkspaceService")
    return service_cls(repo=repo, publish_validator=_AlwaysFailingPublishValidator())


@pytest.fixture
def passing_promotion_service(repo):
    module = importlib.import_module("tldw_Server_API.app.core.Prototype_Workspaces.service")
    service_cls = _load_attr(module, "PrototypePromotionService", "PrototypeWorkspaceService")
    return service_cls(repo=repo, publish_validator=_AlwaysPassingPublishValidator())


async def _seed_promotable_workspace(
    repo,
    prototype_db,
    *,
    designated_promoter_ids: list[int] | None = None,
):
    workspace = await repo.create_workspace(
        owner_user_id=1,
        title="Task 4 Promotion",
        creation_source="prompt",
        runtime_policy={"external_collaborator_profile": "locked_collab"},
        designated_promoter_ids=designated_promoter_ids,
    )
    base_snapshot = await repo.create_snapshot(
        prototype_workspace_id=workspace["id"],
        snapshot_id="snap_base",
        created_by_user_id=1,
    )
    session = await repo.create_session(
        prototype_workspace_id=workspace["id"],
        base_snapshot_id=base_snapshot["snapshot_id"],
        actor_type="internal_collaborator",
        actor_user_id=2,
    )
    candidate = await repo.create_snapshot(
        prototype_workspace_id=workspace["id"],
        snapshot_id="snap_candidate",
        parent_snapshot_id=base_snapshot["snapshot_id"],
        created_from_session_id=session["id"],
        created_by_user_id=2,
    )
    prototype_db.execute(
        """
        UPDATE prototype_workspaces
        SET canonical_snapshot_id = ?, last_known_good_snapshot_id = ?, canonical_preview_status = ?, publish_validation_status = ?
        WHERE id = ?
        """,
        (base_snapshot["snapshot_id"], base_snapshot["snapshot_id"], "ready", "validated", workspace["id"]),
    )
    prototype_db.commit()
    return workspace, base_snapshot, session, candidate


async def _seed_promotion_request(repo, prototype_db, **workspace_kwargs: Any):
    workspace, base_snapshot, session, candidate = await _seed_promotable_workspace(
        repo,
        prototype_db,
        **workspace_kwargs,
    )
    promotion_request = await repo.create_promotion_request(
        prototype_workspace_id=workspace["id"],
        prototype_session_id=session["id"],
        candidate_snapshot_id=candidate["snapshot_id"],
        requested_by_user_id=2,
    )
    return workspace, base_snapshot, session, candidate, promotion_request


def test_build_promote_idempotency_key_uses_workspace_candidate_and_canonical_snapshot_ids() -> None:
    jobs_module = importlib.import_module("tldw_Server_API.app.core.Prototype_Workspaces.jobs")
    assert jobs_module.build_promote_idempotency_key(
        prototype_workspace_id="pw_1",
        candidate_snapshot_id="snap_candidate",
        canonical_snapshot_id="snap_canonical",
    ) == "prototype:promote:pw_1:snap_candidate:snap_canonical"


@pytest.mark.asyncio
async def test_create_workspace_rolls_back_partial_workspace_when_seed_snapshot_fails(
    repo,
    prototype_db,
    monkeypatch,
):
    module = importlib.import_module("tldw_Server_API.app.core.Prototype_Workspaces.service")
    repo_module = importlib.import_module(
        "tldw_Server_API.app.core.AuthNZ.repos.prototype_workspaces_repo"
    )
    service_cls = _load_attr(module, "PrototypeWorkspaceService")
    service = service_cls(repo=repo)

    async def fail_create_snapshot(self: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("seed snapshot failed")

    monkeypatch.setattr(repo_module.PrototypeWorkspacesRepo, "create_snapshot", fail_create_snapshot)

    with pytest.raises(RuntimeError, match="seed snapshot failed"):
        await service.create_workspace(
            owner_user_id=1,
            title="Partial seed failure",
            creation_source="prompt",
        )

    row = prototype_db.execute(
        "SELECT archived_at FROM prototype_workspaces WHERE title = ?",
        ("Partial seed failure",),
    ).fetchone()
    assert row is None


@pytest.mark.asyncio
async def test_save_session_snapshot_deletes_snapshot_when_session_state_update_fails(
    repo,
    prototype_db,
    monkeypatch,
):
    module = importlib.import_module("tldw_Server_API.app.core.Prototype_Workspaces.service")
    repo_module = importlib.import_module(
        "tldw_Server_API.app.core.AuthNZ.repos.prototype_workspaces_repo"
    )
    service_cls = _load_attr(module, "PrototypeWorkspaceService")
    service = service_cls(repo=repo)
    workspace, base_snapshot, session, _candidate = await _seed_promotable_workspace(repo, prototype_db)

    async def fail_update_session_state(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("session state update failed")

    async def fail_delete_snapshot(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("snapshot delete compensation should not be needed")

    monkeypatch.setattr(repo_module.PrototypeWorkspacesRepo, "update_session_state", fail_update_session_state)
    monkeypatch.setattr(repo_module.PrototypeWorkspacesRepo, "delete_snapshot", fail_delete_snapshot)

    with pytest.raises(RuntimeError, match="session state update failed"):
        await service.save_session_snapshot(
            prototype_session_id=session["id"],
            snapshot_id="snap_orphaned_save",
            storage_ref="prototype://failed-save",
        )

    assert await repo.get_snapshot("snap_orphaned_save") is None
    updated_workspace = await repo.get_workspace(workspace["id"])
    assert updated_workspace["canonical_snapshot_id"] == base_snapshot["snapshot_id"]


@pytest.mark.asyncio
async def test_promote_candidate_requires_validation(repo, prototype_db, promotion_service):
    workspace, base_snapshot, _session, candidate = await _seed_promotable_workspace(repo, prototype_db)

    result = await promotion_service.promote_candidate(
        prototype_workspace_id=workspace["id"],
        candidate_snapshot_id=candidate["snapshot_id"],
        reviewer_user_id=1,
    )

    updated_workspace = await repo.get_workspace(workspace["id"])

    assert result["status"] == "failed"
    assert result["failure_code"] == "publish_validation_failed"
    assert updated_workspace["canonical_snapshot_id"] == base_snapshot["snapshot_id"]
    assert updated_workspace["last_known_good_snapshot_id"] == base_snapshot["snapshot_id"]


@pytest.mark.asyncio
async def test_review_promotion_request_owner_rejects_request(
    repo,
    prototype_db,
    passing_promotion_service,
):
    workspace, base_snapshot, _session, candidate, promotion_request = await _seed_promotion_request(
        repo,
        prototype_db,
    )

    result = await passing_promotion_service.review_promotion_request(
        promotion_request_id=promotion_request["id"],
        reviewer_user_id=1,
        decision="reject",
        review_notes="Not ready",
    )
    updated_request = await repo.get_promotion_request(promotion_request["id"])

    assert result == {
        "status": "rejected",
        "prototype_workspace_id": workspace["id"],
        "candidate_snapshot_id": candidate["snapshot_id"],
        "canonical_snapshot_id": base_snapshot["snapshot_id"],
        "details": {"review_notes": "Not ready"},
    }
    assert updated_request["status"] == "rejected"
    assert updated_request["reviewed_by_user_id"] == 1
    assert updated_request["review_notes"] == "Not ready"


@pytest.mark.asyncio
async def test_review_promotion_request_designated_promoter_rejects_request(
    repo,
    prototype_db,
    passing_promotion_service,
):
    _workspace, _base_snapshot, _session, _candidate, promotion_request = await _seed_promotion_request(
        repo,
        prototype_db,
        designated_promoter_ids=[2],
    )

    result = await passing_promotion_service.review_promotion_request(
        promotion_request_id=promotion_request["id"],
        reviewer_user_id=2,
        decision="reject",
        review_notes="Needs polish",
    )
    updated_request = await repo.get_promotion_request(promotion_request["id"])

    assert result["status"] == "rejected"
    assert result["details"] == {"review_notes": "Needs polish"}
    assert updated_request["reviewed_by_user_id"] == 2
    assert updated_request["review_notes"] == "Needs polish"


@pytest.mark.asyncio
async def test_review_promotion_request_rejects_non_promoter(
    repo,
    prototype_db,
    passing_promotion_service,
):
    _workspace, _base_snapshot, _session, _candidate, promotion_request = await _seed_promotion_request(
        repo,
        prototype_db,
    )

    with pytest.raises(PermissionError, match="prototype.promote"):
        await passing_promotion_service.review_promotion_request(
            promotion_request_id=promotion_request["id"],
            reviewer_user_id=2,
            decision="reject",
            review_notes="Cannot decide",
        )

    updated_request = await repo.get_promotion_request(promotion_request["id"])
    assert updated_request["status"] == "pending"
    assert updated_request["reviewed_by_user_id"] is None
    assert updated_request["review_notes"] is None


@pytest.mark.asyncio
async def test_review_promotion_request_rejects_non_pending_request(
    repo,
    prototype_db,
    passing_promotion_service,
):
    _workspace, _base_snapshot, _session, _candidate, promotion_request = await _seed_promotion_request(
        repo,
        prototype_db,
    )
    await repo.update_promotion_request(
        promotion_request["id"],
        status="rejected",
        reviewed_by_user_id=1,
        review_notes="Already decided",
    )

    with pytest.raises(ValueError, match="not pending"):
        await passing_promotion_service.review_promotion_request(
            promotion_request_id=promotion_request["id"],
            reviewer_user_id=1,
            decision="approve",
            review_notes="Second pass",
        )

    updated_request = await repo.get_promotion_request(promotion_request["id"])
    assert updated_request["status"] == "rejected"
    assert updated_request["review_notes"] == "Already decided"


@pytest.mark.asyncio
async def test_review_promotion_request_missing_request_raises_value_error(
    passing_promotion_service,
):
    with pytest.raises(ValueError, match="Prototype promotion request not found"):
        await passing_promotion_service.review_promotion_request(
            promotion_request_id="ppr_missing",
            reviewer_user_id=1,
            decision="reject",
        )


@pytest.mark.asyncio
async def test_review_promotion_request_approve_returns_promotion_result(
    repo,
    prototype_db,
    passing_promotion_service,
):
    workspace, _base_snapshot, _session, candidate, promotion_request = await _seed_promotion_request(
        repo,
        prototype_db,
    )

    result = await passing_promotion_service.review_promotion_request(
        promotion_request_id=promotion_request["id"],
        reviewer_user_id=1,
        decision="approve",
        review_notes="Ship it",
    )
    updated_request = await repo.get_promotion_request(promotion_request["id"])

    assert result["status"] == "promoted"
    assert result["prototype_workspace_id"] == workspace["id"]
    assert result["candidate_snapshot_id"] == candidate["snapshot_id"]
    assert result["canonical_snapshot_id"] == candidate["snapshot_id"]
    assert result["preview_handle"]
    assert updated_request["status"] == "promoted"
    assert updated_request["review_notes"] == "Ship it"


@pytest.mark.asyncio
async def test_stale_candidate_blocks_canonical_advance(repo, prototype_db, passing_promotion_service):
    workspace, base_snapshot, _session, candidate = await _seed_promotable_workspace(repo, prototype_db)
    newer_canonical = await repo.create_snapshot(
        prototype_workspace_id=workspace["id"],
        snapshot_id="snap_newer_canonical",
        created_by_user_id=1,
    )
    prototype_db.execute(
        """
        UPDATE prototype_workspaces
        SET canonical_snapshot_id = ?, last_known_good_snapshot_id = ?, publish_validation_status = ?
        WHERE id = ?
        """,
        (newer_canonical["snapshot_id"], newer_canonical["snapshot_id"], "validated", workspace["id"]),
    )
    prototype_db.commit()

    result = await passing_promotion_service.promote_candidate(
        prototype_workspace_id=workspace["id"],
        candidate_snapshot_id=candidate["snapshot_id"],
        reviewer_user_id=1,
    )

    updated_workspace = await repo.get_workspace(workspace["id"])

    assert result["status"] == "stale"
    assert result["failure_code"] == "stale_candidate"
    assert updated_workspace["canonical_snapshot_id"] == newer_canonical["snapshot_id"]
    assert updated_workspace["last_known_good_snapshot_id"] == newer_canonical["snapshot_id"]


@pytest.mark.asyncio
async def test_failed_publish_validation_preserves_last_known_good_snapshot_id(
    repo,
    prototype_db,
    promotion_service,
):
    workspace, base_snapshot, _session, candidate = await _seed_promotable_workspace(repo, prototype_db)
    prior_good = await repo.create_snapshot(
        prototype_workspace_id=workspace["id"],
        snapshot_id="snap_prior_good",
        created_by_user_id=1,
    )
    prototype_db.execute(
        """
        UPDATE prototype_workspaces
        SET canonical_snapshot_id = ?, last_known_good_snapshot_id = ?, publish_validation_status = ?
        WHERE id = ?
        """,
        (base_snapshot["snapshot_id"], prior_good["snapshot_id"], "validated", workspace["id"]),
    )
    prototype_db.commit()

    # The candidate must descend from the current canonical to reach validation.
    jobs = PrototypeWorkspaceJobs(repo=repo, jobs_manager=SimpleNamespace(create_job=lambda **job: job))
    queued = await jobs.enqueue_publish_validate_and_promote(
        prototype_workspace_id=workspace["id"], candidate_snapshot_id=candidate["snapshot_id"], reviewer_user_id=1
    )
    assert queued["payload"]["review_baseline_snapshot_id"] == base_snapshot["snapshot_id"]
    result = await promotion_service.promote_candidate(
        prototype_workspace_id=workspace["id"],
        candidate_snapshot_id=candidate["snapshot_id"],
        reviewer_user_id=1,
    )

    updated_workspace = await repo.get_workspace(workspace["id"])

    assert result["status"] == "failed"
    assert result["failure_code"] == "publish_validation_failed"
    assert updated_workspace["last_known_good_snapshot_id"] == prior_good["snapshot_id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["workspace", "request"])
async def test_failed_promotion_keeps_previous_preview_and_pending_request(
    repo, prototype_db, passing_promotion_service, monkeypatch, failure
):
    """Fail after the handle replacement and verify both durable state and actual grant use."""
    workspace, base, _, candidate, request = await _seed_promotion_request(repo, prototype_db)
    broker = passing_promotion_service._preview_broker
    previous = await broker.issue_preview_grant(
        prototype_workspace_id=workspace["id"], snapshot_id=base["snapshot_id"], runtime_target_url="runtime://old"
    )
    handles = []
    replace = PrototypeWorkspacesRepo.replace_active_preview_handle_record
    update = PrototypeWorkspacesRepo.update_workspace_state

    async def observe(writer, **kwargs):
        row = await replace(writer, **kwargs)
        handles.append(kwargs["preview_handle"])
        return row

    async def fail_workspace(writer, workspace_id, **kwargs):
        if kwargs.get("canonical_snapshot_id"):
            return None
        return await update(writer, workspace_id, **kwargs)

    async def fail_request(*args, **kwargs):
        raise RuntimeError("promotion request update failed")

    monkeypatch.setattr(PrototypeWorkspacesRepo, "replace_active_preview_handle_record", observe)
    if failure == "workspace":
        monkeypatch.setattr(PrototypeWorkspacesRepo, "update_workspace_state", fail_workspace)
    else:
        monkeypatch.setattr(PrototypeWorkspacesRepo, "update_promotion_request", fail_request)
    with pytest.raises(RuntimeError, match="failed to persist canonical|promotion request update failed"):
        await passing_promotion_service.promote_candidate(
            prototype_workspace_id=workspace["id"],
            candidate_snapshot_id=candidate["snapshot_id"],
            reviewer_user_id=1,
            promotion_request_id=request["id"],
        )

    current = await repo.get_workspace(workspace["id"])
    assert current["canonical_snapshot_id"] == current["last_known_good_snapshot_id"] == base["snapshot_id"]
    assert (await repo.get_promotion_request(request["id"]))["status"] == "pending"
    assert len(handles) == 1
    assert not (await broker.get_preview_record_async(handles[0]) or {}).get("is_active")
    assert not (broker.get_preview_record(handles[0]) or {}).get("is_active")
    active = await broker.resolve_preview_target(
        preview_handle=previous["preview_handle"],
        token=previous["token"],
        exp=int(datetime.fromisoformat(previous["expires_at"]).timestamp()),
        actor_key=f"workspace:{workspace['id']}",
    )
    assert active and active["runtime_target_url"] == "runtime://old"


@pytest.mark.asyncio
@pytest.mark.parametrize("validation_ok", [True, False])
async def test_intervening_promotion_protects_winner_from_old_baseline(
    repo, prototype_db, passing_promotion_service, validation_ok
):
    """An older publication cannot change the winner, even when its validator fails."""
    workspace, base, _, candidate, request = await _seed_promotion_request(repo, prototype_db)
    other = await repo.create_snapshot(
        prototype_workspace_id=workspace["id"],
        snapshot_id="winner",
        parent_snapshot_id=base["snapshot_id"],
        created_by_user_id=1,
    )
    winner = {}

    async def advance(**kwargs):
        winner.update(
            await passing_promotion_service.promote_candidate(
                prototype_workspace_id=workspace["id"], candidate_snapshot_id=other["snapshot_id"], reviewer_user_id=1
            )
        )
        return {"ok": validation_ok}

    pending = PrototypeWorkspaceService(repo=repo, publish_validator=advance)
    result = await pending.review_promotion_request(
        promotion_request_id=request["id"], reviewer_user_id=1, decision="approve"
    )
    replay = await handle_prototype_job(
        {
            "job_type": "publish_validate_and_promote",
            "payload": {
                "prototype_workspace_id": workspace["id"],
                "candidate_snapshot_id": candidate["snapshot_id"],
                "reviewer_user_id": 1,
                "review_baseline_snapshot_id": base["snapshot_id"],
            },
        },
        service=passing_promotion_service,
    )
    assert replay["retryable"] is False
    for response in (result, replay):
        assert (response["status"], response["canonical_snapshot_id"]) == ("stale", "winner")
    assert (await repo.get_promotion_request(request["id"]))["status"] == "stale"
    current = await repo.get_workspace(workspace["id"])
    assert current["canonical_snapshot_id"] == current["last_known_good_snapshot_id"] == "winner"
    assert current["publish_validation_status"] == "validated"
    assert (await repo.get_preview_handle_record(winner["preview_handle"]))["is_active"]


@pytest.mark.asyncio
async def test_rejection_while_approval_validates_is_final(repo, prototype_db, passing_promotion_service):
    workspace, base, _, _, request = await _seed_promotion_request(repo, prototype_db)

    async def reject(**kwargs):
        await passing_promotion_service.review_promotion_request(
            promotion_request_id=request["id"], reviewer_user_id=1, decision="reject", review_notes="no"
        )
        return {"ok": True}

    pending = PrototypeWorkspaceService(repo=repo, publish_validator=reject)
    with pytest.raises(ValueError, match="not pending"):
        await pending.review_promotion_request(
            promotion_request_id=request["id"], reviewer_user_id=1, decision="approve"
        )
    review = await repo.get_promotion_request(request["id"])
    assert (review["status"], review["review_notes"]) == ("rejected", "no")
    assert (await repo.get_workspace(workspace["id"]))["canonical_snapshot_id"] == base["snapshot_id"]


@pytest.mark.asyncio
async def test_simultaneous_publications_from_two_connections_have_one_winner(repo, prototype_db, tmp_path):
    workspace, base, _, candidate = await _seed_promotable_workspace(repo, prototype_db)
    other = await repo.create_snapshot(
        prototype_workspace_id=workspace["id"],
        snapshot_id="second",
        parent_snapshot_id=base["snapshot_id"],
        created_by_user_id=1,
    )
    path = tmp_path / "publish.db"
    with closing(sqlite3.connect(path)) as database:
        prototype_db.backup(database)
    barrier = asyncio.Barrier(2)

    async def synchronized(**kwargs):
        await asyncio.wait_for(barrier.wait(), timeout=5)
        return {"ok": True}

    async def publish(snapshot):
        pool = DatabasePool(settings=SimpleNamespace())
        pool.db_path = str(path)
        pool._initialized = True
        service = PrototypeWorkspaceService(repo=PrototypeWorkspacesRepo(pool), publish_validator=synchronized)
        return await service.promote_candidate(
            prototype_workspace_id=workspace["id"], candidate_snapshot_id=snapshot["snapshot_id"], reviewer_user_id=1
        )

    results = await asyncio.gather(publish(candidate), publish(other))
    assert sorted(r["status"] for r in results) == ["promoted", "stale"]
    winner = next(r for r in results if r["status"] == "promoted")
    assert all(r["canonical_snapshot_id"] == winner["candidate_snapshot_id"] for r in results)
    with closing(sqlite3.connect(path)) as database:
        assert database.execute("SELECT id FROM prototype_preview_handles WHERE is_active").fetchall() == [
            (winner["preview_handle"],)
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("replace", [False, True], ids=["deleted", "replaced"])
async def test_queued_promotion_requires_the_validated_snapshot_at_commit(repo, prototype_db, replace):
    workspace, base, session, candidate = await _seed_promotable_workspace(repo, prototype_db)

    async def change_candidate(**kwargs):
        await repo.delete_snapshot(candidate["snapshot_id"])
        if replace:
            await repo.create_snapshot(
                prototype_workspace_id=workspace["id"],
                snapshot_id=candidate["snapshot_id"],
                parent_snapshot_id=base["snapshot_id"],
                created_from_session_id=session["id"],
                created_by_user_id=2,
                storage_ref="different-artifact",
            )
        return {"ok": True}

    service = PrototypeWorkspaceService(repo=repo, publish_validator=change_candidate)
    previous = await service.boot_preview(
        prototype_workspace_id=workspace["id"], snapshot_id=base["snapshot_id"], runtime_target_url="runtime://old"
    )
    jobs = PrototypeWorkspaceJobs(repo=repo, jobs_manager=SimpleNamespace(create_job=lambda **job: job))
    queued = await jobs.enqueue_publish_validate_and_promote(
        prototype_workspace_id=workspace["id"], candidate_snapshot_id=candidate["snapshot_id"], reviewer_user_id=1
    )
    before = await repo.get_workspace(workspace["id"])

    result = await handle_prototype_job(queued, service=service)

    assert result["status"] == "stale" and result["failure_code"] == "stale_candidate"
    assert result["retryable"] is False
    assert await repo.get_workspace(workspace["id"]) == before
    renewed = await service.renew_preview_grant(preview_handle=previous["preview_handle"])
    assert renewed["snapshot_id"] == base["snapshot_id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["  ", "", None])
async def test_blank_validation_target_cannot_advance_the_workspace(repo, prototype_db, target):
    workspace, base, _, candidate, request = await _seed_promotion_request(repo, prototype_db)
    service = PrototypeWorkspaceService(
        repo=repo, publish_validator=lambda **kwargs: {"ok": True, "runtime_target_url": target}
    )
    with pytest.raises(ValueError, match="runtime_target_url is required"):
        await service.promote_candidate(
            prototype_workspace_id=workspace["id"],
            candidate_snapshot_id=candidate["snapshot_id"],
            reviewer_user_id=1,
            promotion_request_id=request["id"],
        )
    assert (await repo.get_workspace(workspace["id"]))["canonical_snapshot_id"] == base["snapshot_id"]
    assert (await repo.get_promotion_request(request["id"]))["status"] == "pending"


@pytest.mark.asyncio
async def test_delayed_canonical_preview_boot_cannot_replace_promoted_preview(
    repo, prototype_db, passing_promotion_service
):
    workspace, base, _, candidate, request = await _seed_promotion_request(repo, prototype_db)
    jobs = PrototypeWorkspaceJobs(repo=repo, jobs_manager=SimpleNamespace(create_job=lambda **job: job))
    queued = await jobs.enqueue_preview_boot(
        prototype_workspace_id=workspace["id"],
        snapshot_id=base["snapshot_id"],
        runtime_target_url="runtime://previous",
    )
    winner = await passing_promotion_service.review_promotion_request(
        promotion_request_id=request["id"], reviewer_user_id=1, decision="approve"
    )

    with pytest.raises(PrototypeTerminalRuntimeError, match="stale") as error:
        await handle_prototype_job(queued, service=passing_promotion_service)
    assert error.value.retryable is False
    assert (await repo.get_workspace(workspace["id"]))["canonical_snapshot_id"] == candidate["snapshot_id"]
    assert (await repo.get_promotion_request(request["id"]))["status"] == "promoted"
    renewed = await passing_promotion_service.renew_preview_grant(preview_handle=winner["preview_handle"])
    assert renewed["snapshot_id"] == candidate["snapshot_id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["status", "signing"])
async def test_canonical_preview_boot_rolls_back_on_failure(
    repo, prototype_db, passing_promotion_service, monkeypatch, failure
):
    workspace, _, _, candidate, request = await _seed_promotion_request(repo, prototype_db)
    winner = await passing_promotion_service.review_promotion_request(
        promotion_request_id=request["id"], reviewer_user_id=1, decision="approve"
    )
    if failure == "status":
        await repo.update_workspace_state(workspace["id"], canonical_preview_status="starting")
        prototype_db.execute(
            """CREATE TRIGGER fail_preview_status BEFORE UPDATE OF canonical_preview_status ON prototype_workspaces
               BEGIN SELECT RAISE(ABORT, 'preview status write failed'); END"""
        )
    else:

        def fail_signing(**kwargs):
            raise RuntimeError("preview signing failed")

        monkeypatch.setattr(passing_promotion_service._preview_broker, "_mint_grant_token", fail_signing)

    with pytest.raises((sqlite3.IntegrityError, RuntimeError), match="preview .* failed"):
        await passing_promotion_service.boot_preview(
            prototype_workspace_id=workspace["id"],
            snapshot_id=candidate["snapshot_id"],
            runtime_target_url="runtime://replacement",
        )
    restarted = PrototypeWorkspaceService(repo=repo)
    renewed = await restarted.renew_preview_grant(preview_handle=winner["preview_handle"])
    assert prototype_db.execute("SELECT id FROM prototype_preview_handles").fetchall() == [(winner["preview_handle"],)]
    assert renewed["snapshot_id"] == candidate["snapshot_id"]


@pytest.mark.asyncio
async def test_canonical_preview_retry_reuses_handle_without_rewriting_workspace(
    repo, prototype_db, passing_promotion_service
):
    workspace, base, _, _ = await _seed_promotable_workspace(repo, prototype_db)
    jobs = PrototypeWorkspaceJobs(repo=repo, jobs_manager=SimpleNamespace(create_job=lambda **job: job))
    queued = await jobs.enqueue_preview_boot(
        prototype_workspace_id=workspace["id"],
        snapshot_id=base["snapshot_id"],
        runtime_target_url="runtime://canonical",
        runtime_profile_version="v2",
    )
    await repo.update_workspace_state(workspace["id"], canonical_preview_status="starting")
    first = await handle_prototype_job(queued, service=passing_promotion_service)
    before = await repo.get_workspace(workspace["id"])
    assert before["canonical_preview_status"] == "ready"
    replay = await handle_prototype_job(queued, service=passing_promotion_service)
    assert replay["preview_handle"] == first["preview_handle"]
    assert await repo.get_workspace(workspace["id"]) == before
    preview = await repo.get_preview_handle_record(replay["preview_handle"])
    assert preview["metadata"]["runtime_profile_version"] == "v2"
