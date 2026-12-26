"""Task 4 coverage for prototype runtime job orchestration."""
from __future__ import annotations

import asyncio
import importlib
import os
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.unit


def _load_attr(module: Any, *names: str) -> Any:
    for name in names:
        if hasattr(module, name):
            return getattr(module, name)
    raise AttributeError(f"Module {module.__name__} does not define any of: {', '.join(names)}")


@pytest.fixture
def prototype_jobs(repo):
    module = importlib.import_module("tldw_Server_API.app.core.Prototype_Workspaces.jobs")
    jobs_cls = _load_attr(module, "PrototypeWorkspaceJobs", "PrototypeRuntimeJobs")
    return jobs_cls(repo=repo)


class _PromoteService:
    def __init__(self) -> None:
        self.called = False

    async def promote_candidate(self, **_kwargs: Any) -> dict[str, Any]:
        self.called = True
        return {"status": "promoted"}


class _FailedPromotionService:
    async def promote_candidate(self, **_kwargs: Any) -> dict[str, Any]:
        return {
            "status": "failed",
            "failure_code": "publish_validation_failed",
            "canonical_snapshot_id": "snap_original",
            "retryable": True,
        }


class _RetryablePreviewFailureService:
    async def boot_preview(self, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("preview runtime temporarily unavailable")


class _RuntimeStatePreviewFailureService:
    async def boot_preview(self, **_kwargs: Any) -> dict[str, Any]:
        raise ValueError("prototype workspace not found")


class _ProgrammingBugPreviewFailureService:
    async def boot_preview(self, **_kwargs: Any) -> dict[str, Any]:
        raise TypeError("unexpected preview argument")


class _PreviewMetadataCaptureService:
    def __init__(self) -> None:
        self.kwargs: dict[str, Any] | None = None

    async def boot_preview(self, **kwargs: Any) -> dict[str, Any]:
        self.kwargs = kwargs
        return {
            "preview_handle": "pph_metadata",
            "preview_url": "http://127.0.0.1/preview/pph_metadata",
        }


class _NoopService:
    pass


async def _seed_branch_workspace(repo, prototype_db):
    workspace = await repo.create_workspace(
        owner_user_id=1,
        title="Task 4 Runtime",
        creation_source="prompt",
        runtime_policy={"external_collaborator_profile": "locked_collab"},
        share_policy={"allow_browser_session_resume": True},
    )
    canonical = await repo.create_snapshot(
        prototype_workspace_id=workspace["id"],
        snapshot_id="snap_canonical",
        created_by_user_id=1,
    )
    prototype_db.execute(
        """
        UPDATE prototype_workspaces
        SET canonical_snapshot_id = ?, last_known_good_snapshot_id = ?, canonical_preview_status = ?, publish_validation_status = ?
        WHERE id = ?
        """,
        ("snap_canonical", "snap_canonical", "ready", "validated", workspace["id"]),
    )
    prototype_db.commit()
    return workspace, canonical


def test_jobs_module_exports_expected_task_types() -> None:
    module = importlib.import_module("tldw_Server_API.app.core.Prototype_Workspaces.jobs")
    assert {
        "branch_session_bootstrap",
        "preview_boot",
        "snapshot_save",
        "publish_validate_and_promote",
    }.issubset(set(getattr(module, "PROTOTYPE_JOB_TYPES", set())))


def test_default_jobs_manager_is_shared_for_same_environment(repo, tmp_path, monkeypatch) -> None:
    module = importlib.import_module("tldw_Server_API.app.core.Prototype_Workspaces.jobs")
    jobs_cls = _load_attr(module, "PrototypeWorkspaceJobs", "PrototypeRuntimeJobs")
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "prototype_jobs.db"))
    monkeypatch.setattr(module, "_DEFAULT_JOBS_MANAGER", None, raising=False)
    monkeypatch.setattr(module, "_DEFAULT_JOBS_MANAGER_KEY", None, raising=False)

    first = jobs_cls(repo=repo)
    second = jobs_cls(repo=repo)

    assert first._jobs_manager is second._jobs_manager


@pytest.mark.asyncio
async def test_publish_job_requires_reviewer_user_id_before_service_call() -> None:
    worker_module = importlib.import_module(
        "tldw_Server_API.app.core.Prototype_Workspaces.jobs_worker"
    )
    service = _PromoteService()

    with pytest.raises(ValueError, match="reviewer_user_id is required") as exc_info:
        await worker_module.handle_prototype_job(
            {
                "job_type": "publish_validate_and_promote",
                "payload": {
                    "prototype_workspace_id": "pw_1",
                    "candidate_snapshot_id": "snap_candidate",
                },
            },
            service=service,
        )

    assert service.called is False
    assert getattr(exc_info.value, "retryable", True) is False
    assert getattr(exc_info.value, "failure_code", None) == "invalid_job_payload"


@pytest.mark.asyncio
async def test_preview_boot_transient_runtime_failure_is_retryable_for_worker() -> None:
    worker_module = importlib.import_module(
        "tldw_Server_API.app.core.Prototype_Workspaces.jobs_worker"
    )

    with pytest.raises(RuntimeError, match="temporarily unavailable") as exc_info:
        await worker_module.handle_prototype_job(
            {
                "job_type": "preview_boot",
                "payload": {
                    "prototype_workspace_id": "pw_1",
                    "prototype_session_id": "session_1",
                    "snapshot_id": "snap_1",
                    "runtime_target_url": "http://127.0.0.1:9101",
                },
            },
            service=_RetryablePreviewFailureService(),
        )

    assert getattr(exc_info.value, "retryable", False) is True
    assert getattr(exc_info.value, "failure_code", None) == "runtime_retryable"


@pytest.mark.asyncio
async def test_preview_boot_runtime_state_valueerror_is_terminal_for_worker() -> None:
    worker_module = importlib.import_module(
        "tldw_Server_API.app.core.Prototype_Workspaces.jobs_worker"
    )

    with pytest.raises(RuntimeError, match="prototype workspace not found") as exc_info:
        await worker_module.handle_prototype_job(
            {
                "job_type": "preview_boot",
                "payload": {
                    "prototype_workspace_id": "pw_missing",
                    "prototype_session_id": "session_1",
                    "snapshot_id": "snap_1",
                    "runtime_target_url": "http://127.0.0.1:9101",
                },
            },
            service=_RuntimeStatePreviewFailureService(),
        )

    assert getattr(exc_info.value, "retryable", True) is False
    assert getattr(exc_info.value, "failure_code", None) == "runtime_terminal"


@pytest.mark.asyncio
async def test_preview_boot_programming_error_is_terminal_for_worker() -> None:
    worker_module = importlib.import_module(
        "tldw_Server_API.app.core.Prototype_Workspaces.jobs_worker"
    )

    with pytest.raises(RuntimeError, match="unexpected preview argument") as exc_info:
        await worker_module.handle_prototype_job(
            {
                "job_type": "preview_boot",
                "payload": {
                    "prototype_workspace_id": "pw_1",
                    "prototype_session_id": "session_1",
                    "snapshot_id": "snap_1",
                    "runtime_target_url": "http://127.0.0.1:9101",
                },
            },
            service=_ProgrammingBugPreviewFailureService(),
        )

    assert getattr(exc_info.value, "retryable", True) is False
    assert getattr(exc_info.value, "failure_code", None) == "worker_terminal"


@pytest.mark.asyncio
async def test_preview_boot_worker_propagates_top_level_runtime_profile_version() -> None:
    worker_module = importlib.import_module(
        "tldw_Server_API.app.core.Prototype_Workspaces.jobs_worker"
    )
    service = _PreviewMetadataCaptureService()

    result = await worker_module.handle_prototype_job(
        {
            "job_type": "preview_boot",
            "payload": {
                "prototype_workspace_id": "pw_1",
                "prototype_session_id": "session_1",
                "snapshot_id": "snap_1",
                "runtime_target_url": "http://127.0.0.1:9101",
                "metadata": {"runtime_profile_version": "v1", "caller": "test"},
                "runtime_profile_version": "v2",
            },
        },
        service=service,
    )

    assert result["preview_handle"] == "pph_metadata"
    assert service.kwargs is not None
    assert service.kwargs["metadata"]["caller"] == "test"
    assert service.kwargs["metadata"]["runtime_profile_version"] == "v2"


@pytest.mark.asyncio
async def test_publish_validation_failure_returns_terminal_job_result() -> None:
    worker_module = importlib.import_module(
        "tldw_Server_API.app.core.Prototype_Workspaces.jobs_worker"
    )

    result = await worker_module.handle_prototype_job(
        {
            "job_type": "publish_validate_and_promote",
            "payload": {
                "prototype_workspace_id": "pw_1",
                "candidate_snapshot_id": "snap_candidate",
                "reviewer_user_id": 7,
                "review_baseline_snapshot_id": "snap_original",
            },
        },
        service=_FailedPromotionService(),
    )

    assert result["status"] == "failed"
    assert result["failure_code"] == "publish_validation_failed"
    assert result["canonical_snapshot_id"] == "snap_original"
    assert result["job_type"] == "publish_validate_and_promote"
    assert result["retryable"] is False


@pytest.mark.asyncio
async def test_runtime_jobs_worker_stops_when_stop_event_is_set(monkeypatch) -> None:
    worker_module = importlib.import_module(
        "tldw_Server_API.app.core.Prototype_Workspaces.jobs_worker"
    )
    captured: dict[str, Any] = {}

    class FakeWorkerSDK:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            self.stop_called = False
            self._stopped = asyncio.Event()
            captured["sdk"] = self

        def stop(self) -> None:
            self.stop_called = True
            self._stopped.set()

        async def run(self, **_kwargs: Any) -> None:
            await asyncio.wait_for(self._stopped.wait(), timeout=1)

    monkeypatch.setattr(worker_module, "WorkerSDK", FakeWorkerSDK)
    monkeypatch.setattr(worker_module, "_jobs_manager", lambda: object())
    stop_event = asyncio.Event()
    worker_task = asyncio.create_task(
        worker_module.run_prototype_jobs_worker(service=_NoopService(), stop_event=stop_event)
    )

    await asyncio.sleep(0)
    stop_event.set()
    await asyncio.wait_for(worker_task, timeout=1)

    assert captured["sdk"].stop_called is True


@pytest.mark.asyncio
async def test_branch_session_bootstrap_is_idempotent_for_same_request_nonce(
    repo,
    prototype_db,
    prototype_jobs,
):
    workspace, canonical = await _seed_branch_workspace(repo, prototype_db)

    first = await prototype_jobs.enqueue_branch_session_bootstrap(
        prototype_workspace_id=workspace["id"],
        actor_type="internal_collaborator",
        actor_user_id=2,
        request_nonce="retry-token",
    )
    second = await prototype_jobs.enqueue_branch_session_bootstrap(
        prototype_workspace_id=workspace["id"],
        actor_type="internal_collaborator",
        actor_user_id=2,
        request_nonce="retry-token",
    )

    assert first["id"] == second["id"]
    assert first["job_type"] == "branch_session_bootstrap"
    assert first["idempotency_key"] == second["idempotency_key"]
    assert first["payload"]["prototype_workspace_id"] == workspace["id"]
    assert first["payload"]["base_snapshot_id"] == canonical["snapshot_id"]
    assert first["payload"]["request_nonce"] == "retry-token"


@pytest.mark.asyncio
async def test_branch_session_bootstrap_does_not_reuse_expired_session(
    repo,
    prototype_db,
):
    workspace, canonical = await _seed_branch_workspace(repo, prototype_db)
    expired = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    existing = await repo.create_session(
        prototype_workspace_id=workspace["id"],
        base_snapshot_id=canonical["snapshot_id"],
        actor_type="internal_collaborator",
        actor_user_id=2,
        expires_at=expired,
    )

    service_module = importlib.import_module("tldw_Server_API.app.core.Prototype_Workspaces.service")
    service_cls = _load_attr(service_module, "PrototypeWorkspaceService", "PrototypePromotionService")
    service = service_cls(repo=repo)

    result = await service.create_or_reuse_branch_session(
        prototype_workspace_id=workspace["id"],
        actor_type="internal_collaborator",
        actor_user_id=2,
        request_nonce="fresh-after-expiry",
    )

    assert result["created"] is True
    assert result["session"]["id"] != existing["id"]


@pytest.mark.asyncio
async def test_preview_boot_idempotency_distinguishes_runtime_target_url(
    repo,
    prototype_db,
    prototype_jobs,
):
    workspace, canonical = await _seed_branch_workspace(repo, prototype_db)
    session = await repo.create_session(
        prototype_workspace_id=workspace["id"],
        base_snapshot_id=canonical["snapshot_id"],
        actor_type="internal_collaborator",
        actor_user_id=2,
    )

    first = await prototype_jobs.enqueue_preview_boot(
        prototype_workspace_id=workspace["id"],
        prototype_session_id=session["id"],
        snapshot_id=canonical["snapshot_id"],
        runtime_target_url="http://127.0.0.1:9101",
    )
    second = await prototype_jobs.enqueue_preview_boot(
        prototype_workspace_id=workspace["id"],
        prototype_session_id=session["id"],
        snapshot_id=canonical["snapshot_id"],
        runtime_target_url="http://127.0.0.1:9102",
    )

    assert first["id"] != second["id"]
    assert first["idempotency_key"] != second["idempotency_key"]
    assert first["payload"]["metadata"]["runtime_profile_version"] == "v1"


@pytest.mark.asyncio
async def test_preview_boot_idempotency_distinguishes_runtime_profile_version(
    repo,
    prototype_db,
    prototype_jobs,
):
    workspace, canonical = await _seed_branch_workspace(repo, prototype_db)
    session = await repo.create_session(
        prototype_workspace_id=workspace["id"],
        base_snapshot_id=canonical["snapshot_id"],
        actor_type="internal_collaborator",
        actor_user_id=2,
    )

    first = await prototype_jobs.enqueue_preview_boot(
        prototype_workspace_id=workspace["id"],
        prototype_session_id=session["id"],
        snapshot_id=canonical["snapshot_id"],
        runtime_target_url="http://127.0.0.1:9101",
        runtime_profile_version="v1",
    )
    second = await prototype_jobs.enqueue_preview_boot(
        prototype_workspace_id=workspace["id"],
        prototype_session_id=session["id"],
        snapshot_id=canonical["snapshot_id"],
        runtime_target_url="http://127.0.0.1:9101",
        runtime_profile_version="v2",
    )

    assert first["id"] != second["id"]
    assert first["idempotency_key"] != second["idempotency_key"]
    assert second["payload"]["metadata"]["runtime_profile_version"] == "v2"


@pytest.mark.asyncio
async def test_snapshot_save_job_derives_stable_snapshot_id_when_missing(
    repo,
    prototype_db,
    prototype_jobs,
):
    workspace, canonical = await _seed_branch_workspace(repo, prototype_db)
    session = await repo.create_session(
        prototype_workspace_id=workspace["id"],
        base_snapshot_id=canonical["snapshot_id"],
        actor_type="internal_collaborator",
        actor_user_id=2,
    )

    first = await prototype_jobs.enqueue_snapshot_save(
        prototype_session_id=session["id"],
        save_request_id="retry-save",
        storage_ref="prototype://retry-save",
    )
    second = await prototype_jobs.enqueue_snapshot_save(
        prototype_session_id=session["id"],
        save_request_id="retry-save",
        storage_ref="prototype://retry-save",
    )

    assert first["id"] == second["id"]
    assert first["payload"]["snapshot_id"] == second["payload"]["snapshot_id"]
    assert first["payload"]["snapshot_id"].startswith("psnap_")


@pytest.mark.asyncio
async def test_revoked_external_collaborator_cannot_reuse_branch_session(
    repo,
    prototype_db,
):
    workspace, canonical = await _seed_branch_workspace(repo, prototype_db)
    actor = await repo.create_shared_actor(
        prototype_workspace_id=workspace["id"],
        share_link_id=51,
        display_name="Revoked Stakeholder",
        runtime_policy_profile="locked_collab",
    )
    await repo.create_session(
        prototype_workspace_id=workspace["id"],
        base_snapshot_id=canonical["snapshot_id"],
        actor_type="external_collaborator",
        actor_shared_actor_id=actor["id"],
        share_link_id=51,
    )
    await repo.revoke_shared_actor(
        actor["id"],
        revoked_at=datetime.now(timezone.utc).isoformat(),
    )

    service_module = importlib.import_module("tldw_Server_API.app.core.Prototype_Workspaces.service")
    service_cls = _load_attr(service_module, "PrototypeWorkspaceService", "PrototypePromotionService")
    service = service_cls(repo=repo)

    with pytest.raises(RuntimeError, match="revoked") as exc_info:
        await service.create_or_reuse_branch_session(
            prototype_workspace_id=workspace["id"],
            actor_type="external_collaborator",
            actor_shared_actor_id=actor["id"],
            request_nonce="after-revoke",
        )

    assert getattr(exc_info.value, "retryable", True) is False
    assert getattr(exc_info.value, "failure_code", None) == "runtime_terminal"


@pytest.mark.asyncio
async def test_expired_session_cannot_save_snapshot(
    repo,
    prototype_db,
):
    workspace, canonical = await _seed_branch_workspace(repo, prototype_db)
    session = await repo.create_session(
        prototype_workspace_id=workspace["id"],
        base_snapshot_id=canonical["snapshot_id"],
        actor_type="internal_collaborator",
        actor_user_id=2,
        expires_at=(datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat(),
    )

    service_module = importlib.import_module("tldw_Server_API.app.core.Prototype_Workspaces.service")
    service_cls = _load_attr(service_module, "PrototypeWorkspaceService", "PrototypePromotionService")
    service = service_cls(repo=repo)

    with pytest.raises(RuntimeError, match="expired") as exc_info:
        await service.save_session_snapshot(
            prototype_session_id=session["id"],
            snapshot_id="snap_should_not_save",
        )

    assert getattr(exc_info.value, "retryable", True) is False
    assert getattr(exc_info.value, "failure_code", None) == "runtime_terminal"


@pytest.mark.asyncio
async def test_inactive_head_update_rolls_back_new_snapshot(repo, prototype_db, monkeypatch):
    from tldw_Server_API.app.core.exceptions import PrototypeTerminalRuntimeError
    from tldw_Server_API.app.core.Prototype_Workspaces.service import PrototypeWorkspaceService

    workspace, base = await _seed_branch_workspace(repo, prototype_db)
    session = await repo.create_session(
        prototype_workspace_id=workspace["id"],
        base_snapshot_id=base["id"],
        actor_type="owner",
        actor_user_id=1,
    )

    async def rejected_update(writer, session_id, *, require_active, **fields):
        assert require_active and session_id == session["id"]
        assert await writer.get_snapshot(fields["last_saved_snapshot_id"])
        return None

    monkeypatch.setattr(type(repo), "update_session_state", rejected_update)
    with pytest.raises(PrototypeTerminalRuntimeError, match="missing or inactive"):
        await PrototypeWorkspaceService(repo=repo).save_session_snapshot(
            prototype_session_id=session["id"], snapshot_id="candidate"
        )
    assert await repo.get_snapshot("candidate") is None
    assert (await repo.get_session(session["id"]))["last_saved_snapshot_id"] is None


@pytest.mark.asyncio
async def test_branch_session_reports_rejected_queue_transition(repo, prototype_db):
    from tldw_Server_API.app.core.exceptions import PrototypeTerminalRuntimeError
    from tldw_Server_API.app.core.Prototype_Workspaces.service import PrototypeWorkspaceService

    workspace, _base = await _seed_branch_workspace(repo, prototype_db)
    with pytest.raises(PrototypeTerminalRuntimeError, match="missing or inactive"):
        await PrototypeWorkspaceService(repo=repo).create_or_reuse_branch_session(
            prototype_workspace_id=workspace["id"],
            actor_type="owner",
            actor_user_id=1,
            expires_at="2000-01-01T00:00:00+00:00",
        )
    assert await repo.list_sessions_for_workspace(workspace["id"]) == []


@pytest.mark.asyncio
async def test_save_session_snapshot_reuses_existing_snapshot_for_same_snapshot_id(
    repo,
    prototype_db,
):
    workspace, canonical = await _seed_branch_workspace(repo, prototype_db)
    session = await repo.create_session(
        prototype_workspace_id=workspace["id"],
        base_snapshot_id=canonical["snapshot_id"],
        actor_type="internal_collaborator",
        actor_user_id=2,
    )
    service_module = importlib.import_module("tldw_Server_API.app.core.Prototype_Workspaces.service")
    service_cls = _load_attr(service_module, "PrototypeWorkspaceService", "PrototypePromotionService")
    service = service_cls(repo=repo)

    first = await service.save_session_snapshot(
        prototype_session_id=session["id"],
        snapshot_id="snap_retry_safe",
        storage_ref="prototype://retry-safe",
        diff_summary={"step": 1},
    )
    second = await service.save_session_snapshot(
        prototype_session_id=session["id"],
        snapshot_id="snap_retry_safe",
        storage_ref="prototype://retry-safe",
        diff_summary={"step": 1},
    )
    persisted_snapshot = await repo.get_snapshot("snap_retry_safe")
    refreshed_session = await repo.get_session(session["id"])

    assert first["snapshot_id"] == "snap_retry_safe"
    assert second["snapshot_id"] == "snap_retry_safe"
    assert persisted_snapshot is not None
    assert persisted_snapshot["snapshot_id"] == "snap_retry_safe"
    assert persisted_snapshot["created_from_session_id"] == session["id"]
    assert refreshed_session["last_saved_snapshot_id"] == "snap_retry_safe"


@pytest.mark.asyncio
async def test_archived_workspace_blocks_branch_session_creation(
    repo,
    prototype_db,
):
    workspace, _canonical = await _seed_branch_workspace(repo, prototype_db)
    prototype_db.execute(
        "UPDATE prototype_workspaces SET archived_at = ? WHERE id = ?",
        (datetime.now(timezone.utc).isoformat(), workspace["id"]),
    )
    prototype_db.commit()

    service_module = importlib.import_module("tldw_Server_API.app.core.Prototype_Workspaces.service")
    service_cls = _load_attr(service_module, "PrototypeWorkspaceService", "PrototypePromotionService")
    service = service_cls(repo=repo)

    with pytest.raises(RuntimeError, match="archived"):
        await service.create_or_reuse_branch_session(
            prototype_workspace_id=workspace["id"],
            actor_type="internal_collaborator",
            actor_user_id=2,
            request_nonce="archived-block",
        )


@pytest.mark.asyncio
async def test_archived_workspace_blocks_snapshot_save(
    repo,
    prototype_db,
):
    workspace, canonical = await _seed_branch_workspace(repo, prototype_db)
    session = await repo.create_session(
        prototype_workspace_id=workspace["id"],
        base_snapshot_id=canonical["snapshot_id"],
        actor_type="internal_collaborator",
        actor_user_id=2,
    )
    prototype_db.execute(
        "UPDATE prototype_workspaces SET archived_at = ? WHERE id = ?",
        (datetime.now(timezone.utc).isoformat(), workspace["id"]),
    )
    prototype_db.commit()

    service_module = importlib.import_module("tldw_Server_API.app.core.Prototype_Workspaces.service")
    service_cls = _load_attr(service_module, "PrototypeWorkspaceService", "PrototypePromotionService")
    service = service_cls(repo=repo)

    with pytest.raises(RuntimeError, match="archived"):
        await service.save_session_snapshot(
            prototype_session_id=session["id"],
            snapshot_id="snap_archived_block",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("external", [False, True], ids=["owner", "external"])
async def test_simultaneous_branch_requests_share_one_queued_session(
    repo, prototype_db, tmp_path, monkeypatch, external
):
    """Hold SQLite's writer until both independent connections attempt their first write."""
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace

    from tldw_Server_API.app.core.AuthNZ import database
    from tldw_Server_API.app.core.AuthNZ.repos.prototype_workspaces_repo import PrototypeWorkspacesRepo
    from tldw_Server_API.app.core.Prototype_Workspaces.service import PrototypeWorkspaceService

    workspace, _ = await _seed_branch_workspace(repo, prototype_db)
    args = {"prototype_workspace_id": workspace["id"], "request_nonce": "same-request"}
    if external:
        actor = await repo.create_shared_actor(
            prototype_workspace_id=workspace["id"],
            share_link_id=71,
            display_name="External reviewer",
            runtime_policy_profile="locked_collab",
        )
        args.update(actor_type="external_collaborator", actor_shared_actor_id=actor["id"], share_link_id=71)
    else:
        args.update(actor_type="owner", actor_user_id=1)
    path = tmp_path / "branch.db"
    with closing(sqlite3.connect(path)) as seed:
        prototype_db.backup(seed)

    writes = asyncio.Queue()
    loop = asyncio.get_running_loop()
    configure = database.configure_sqlite_connection_async

    async def observe_connection(conn, **kwargs):
        await configure(conn, **kwargs)

        def trace(sql):
            if sql.lstrip().upper().startswith(("BEGIN IMMEDIATE", "INSERT INTO PROTOTYPE_SESSIONS")):
                loop.call_soon_threadsafe(writes.put_nowait, id(conn))

        await conn.set_trace_callback(trace)

    async def request():
        pool = database.DatabasePool(settings=SimpleNamespace())
        pool.db_path = str(path)
        pool._initialized = True
        service = PrototypeWorkspaceService(repo=PrototypeWorkspacesRepo(pool))
        return await service.create_or_reuse_branch_session(**args)

    monkeypatch.setattr(database, "configure_sqlite_connection_async", observe_connection)
    with closing(sqlite3.connect(path)) as lock:
        lock.execute("PRAGMA journal_mode=WAL")
        lock.execute("BEGIN IMMEDIATE")
        requests = [asyncio.create_task(request()) for _ in range(2)]
        try:
            attempts = {await asyncio.wait_for(writes.get(), 5) for _ in range(2)}
        finally:
            lock.rollback()
        results = await asyncio.gather(*requests)
        assert len(attempts) == 2
        assert sorted(row["created"] for row in results) == [False, True]
        first, second = (row["session"] for row in results)
        assert first["id"] == second["id"]
        assert lock.execute("SELECT id, runtime_status FROM prototype_sessions").fetchall() == [(first["id"], "queued")]


@pytest.mark.asyncio
@pytest.mark.parametrize("inactive", ["closed", "failed", "revoked", "expired"])
async def test_pinned_bootstrap_rejects_inactive_session_and_replacement_gets_new_job(
    repo, prototype_db, prototype_jobs, inactive
):
    from tldw_Server_API.app.core.exceptions import PrototypeTerminalRuntimeError
    from tldw_Server_API.app.core.Prototype_Workspaces.jobs_worker import handle_prototype_job
    from tldw_Server_API.app.core.Prototype_Workspaces.service import PrototypeWorkspaceService

    workspace, base = await _seed_branch_workspace(repo, prototype_db)
    service = PrototypeWorkspaceService(repo=repo)
    args = {
        "prototype_workspace_id": workspace["id"],
        "actor_type": "owner",
        "actor_user_id": 1,
        "request_nonce": "retry-session",
    }

    async def request():
        session = (await service.create_or_reuse_branch_session(**args))["session"]
        job = await prototype_jobs.enqueue_branch_session_bootstrap(
            **args, prototype_session_id=session["id"], base_snapshot_id=base["id"]
        )
        return session["id"], job

    original, first = await request()
    repeated, second = await request()
    assert (original, first["id"]) == (repeated, second["id"])
    if inactive == "revoked":
        await repo.update_session_state(original, revoked_at=datetime.now(timezone.utc).isoformat())
    elif inactive == "expired":
        await repo.update_session_expiry(original, expires_at="2000-01-01T00:00:00Z")
    else:
        await repo.update_session_state(original, runtime_status=inactive)
    replacement, third = await request()
    assert original != replacement
    assert first["id"] != third["id"]
    with pytest.raises(PrototypeTerminalRuntimeError) as exc:
        await handle_prototype_job(first, service=service)
    assert exc.value.retryable is False
    assert (await handle_prototype_job(third, service=service))["session_id"] == replacement
    assert len(await repo.list_sessions_for_workspace(workspace["id"], include_revoked=True)) == 2


@pytest.mark.asyncio
async def test_legacy_bootstrap_retains_original_base_and_reuses_on_retry(repo, prototype_db):
    from tldw_Server_API.app.core.Prototype_Workspaces.jobs_worker import handle_prototype_job
    from tldw_Server_API.app.core.Prototype_Workspaces.service import PrototypeWorkspaceService

    workspace, base = await _seed_branch_workspace(repo, prototype_db)
    service = PrototypeWorkspaceService(repo=repo)
    job = {
        "job_type": "branch_session_bootstrap",
        "payload": {
            "prototype_workspace_id": workspace["id"],
            "actor_type": "owner",
            "actor_user_id": 1,
            "base_snapshot_id": base["id"],
            "request_nonce": "historic",
        },
    }
    later = await repo.create_snapshot(
        prototype_workspace_id=workspace["id"],
        snapshot_id="new-base",
        created_by_user_id=1,
    )
    await repo.update_workspace_state(workspace["id"], canonical_snapshot_id=later["id"])
    first = await handle_prototype_job(job, service=service)
    second = await handle_prototype_job(job, service=service)
    assert first["created"] and not second["created"]
    assert first["session_id"] == second["session_id"]
    assert (await repo.get_session(first["session_id"]))["base_snapshot_id"] == base["id"]
    current = await service.create_or_reuse_branch_session(
        prototype_workspace_id=workspace["id"], actor_type="owner", actor_user_id=1
    )
    assert current["created"] and current["session"]["base_snapshot_id"] == later["id"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mismatch",
    [
        {"prototype_session_id": None},
        {"prototype_session_id": " "},
        {"prototype_session_id": "missing-session"},
        {"actor_user_id": None},
        {"actor_user_id": True},
        {"actor_user_id": 1.5},
        {"actor_type": "internal_collaborator", "actor_user_id": 2},
        {"share_link_id": 71},
        {"base_snapshot_id": None},
        {"base_snapshot_id": "other-base"},
    ],
)
async def test_pinned_job_cannot_select_another_branch_or_create_one(repo, prototype_db, mismatch):
    from tldw_Server_API.app.core.exceptions import PrototypeJobPayloadError, PrototypeTerminalRuntimeError
    from tldw_Server_API.app.core.Prototype_Workspaces.jobs_worker import handle_prototype_job
    from tldw_Server_API.app.core.Prototype_Workspaces.service import PrototypeWorkspaceService

    workspace, base = await _seed_branch_workspace(repo, prototype_db)
    service = PrototypeWorkspaceService(repo=repo)
    owner = await service.create_or_reuse_branch_session(
        prototype_workspace_id=workspace["id"], actor_type="owner", actor_user_id=1
    )
    reviewer = await service.create_or_reuse_branch_session(
        prototype_workspace_id=workspace["id"], actor_type="internal_collaborator", actor_user_id=2
    )
    assert owner["session"]["id"] != reviewer["session"]["id"]
    job = {
        "job_type": "branch_session_bootstrap",
        "payload": {
            "prototype_workspace_id": workspace["id"],
            "prototype_session_id": owner["session"]["id"],
            "actor_type": "owner",
            "actor_user_id": 1,
            "base_snapshot_id": base["id"],
            **mismatch,
        },
    }
    with pytest.raises((PrototypeTerminalRuntimeError, PrototypeJobPayloadError)) as exc:
        await handle_prototype_job(job, service=service)
    assert exc.value.retryable is False
    rows = await repo.list_sessions_for_workspace(workspace["id"], include_revoked=True)
    assert {row["id"] for row in rows} == {owner["session"]["id"], reviewer["session"]["id"]}


@pytest.mark.asyncio
async def test_pinned_external_job_does_not_round_share_link_id(repo, prototype_db):
    from tldw_Server_API.app.core.exceptions import PrototypeJobPayloadError
    from tldw_Server_API.app.core.Prototype_Workspaces.jobs_worker import handle_prototype_job
    from tldw_Server_API.app.core.Prototype_Workspaces.service import PrototypeWorkspaceService

    workspace, base = await _seed_branch_workspace(repo, prototype_db)
    actor = await repo.create_shared_actor(
        prototype_workspace_id=workspace["id"],
        share_link_id=71,
        display_name="External reviewer",
        runtime_policy_profile="locked_collab",
    )
    service = PrototypeWorkspaceService(repo=repo)
    identity = {
        "prototype_workspace_id": workspace["id"],
        "actor_type": "external_collaborator",
        "actor_shared_actor_id": actor["id"],
        "share_link_id": 71,
    }
    branch = await service.create_or_reuse_branch_session(**identity)
    job = {
        "job_type": "branch_session_bootstrap",
        "payload": {
            **identity,
            "prototype_session_id": branch["session"]["id"],
            "base_snapshot_id": base["id"],
            "share_link_id": 71.5,
        },
    }
    with pytest.raises(PrototypeJobPayloadError, match="share_link_id") as exc:
        await handle_prototype_job(job, service=service)
    assert exc.value.retryable is False


@pytest.mark.parametrize("configured_queue", [None, "  prototype-private  "])
@pytest.mark.asyncio
async def test_standalone_worker_consumes_owner_branch_and_stops(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    repo: Any,
    prototype_db: sqlite3.Connection,
    configured_queue: str | None,
) -> None:
    """Run the deployed worker command with a file-backed AuthNZ and Jobs store."""
    from tldw_Server_API.app.core.Jobs.worker_utils import jobs_manager_from_env
    from tldw_Server_API.app.core.Prototype_Workspaces.jobs import PrototypeWorkspaceJobs

    workspace, _ = await _seed_branch_workspace(repo, prototype_db)
    auth_path = tmp_path / "users.db"
    with closing(sqlite3.connect(auth_path)) as file_db:
        prototype_db.backup(file_db)

    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{auth_path}")
    monkeypatch.setenv("PROTOTYPE_PREVIEW_SIGNING_SECRET", os.urandom(32).hex())
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.db"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    if configured_queue is None:
        monkeypatch.delenv("PROTOTYPE_WORKSPACE_JOBS_QUEUE", raising=False)
    else:
        monkeypatch.setenv("JOBS_ALLOWED_QUEUES_PROTOTYPE_WORKSPACES", "prototype-private")
        monkeypatch.setenv("PROTOTYPE_WORKSPACE_JOBS_QUEUE", configured_queue)
    producer = PrototypeWorkspaceJobs(repo=repo)
    submitted = await producer.enqueue_branch_session_bootstrap(
        prototype_workspace_id=workspace["id"],
        actor_type="owner",
        actor_user_id=1,
        request_nonce="standalone-owner",
    )
    assert submitted["queue"] == (configured_queue or "default").strip()
    manager = jobs_manager_from_env()
    module = "tldw_Server_API.app.core.Prototype_Workspaces.jobs_worker"
    with (tmp_path / "worker.log").open("wb") as output:
        child = await asyncio.create_subprocess_exec(
            sys.executable, "-m", module, stdout=output, stderr=asyncio.subprocess.STDOUT
        )
        try:
            async with asyncio.timeout(40):
                while True:
                    if child.returncode is not None:
                        pytest.fail(f"Worker exited before completion (exit {child.returncode})")
                    job = manager.get_job(submitted["id"], owner_user_id="1")
                    assert job
                    if job["status"] not in {"queued", "processing", "running", "pending"}:
                        break
                    await asyncio.sleep(0.1)
            assert job["status"] == "completed"
            assert job["result"]["created"] is True
            with closing(sqlite3.connect(auth_path)) as reader:
                rows = reader.execute(
                    "SELECT id, actor_user_id FROM prototype_sessions WHERE prototype_workspace_id = ?",
                    (workspace["id"],),
                ).fetchall()
            assert rows == [(job["result"]["session_id"], 1)]
        finally:
            if child.returncode is None:
                child.terminate()
                try:
                    await asyncio.wait_for(child.wait(), timeout=10)
                except TimeoutError:
                    child.kill()
                    await child.wait()
                    raise
        if sys.platform != "win32":
            assert child.returncode == 0


def test_queue_override_takes_precedence_and_blanks_use_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit clients retain their queue choice even when a deployment customizes it."""
    from tldw_Server_API.app.core.Prototype_Workspaces.jobs import resolve_prototype_queue

    monkeypatch.setenv("PROTOTYPE_WORKSPACE_JOBS_QUEUE", "high")
    assert resolve_prototype_queue("low") == "low"
    assert resolve_prototype_queue() == "high"
    monkeypatch.setenv("PROTOTYPE_WORKSPACE_JOBS_QUEUE", "  ")
    assert resolve_prototype_queue() == "default"


@pytest.mark.asyncio
async def test_standalone_worker_releases_pool_on_startup_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Even a failed initialization restores the caller's signal handlers and closes the pool."""
    import signal
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.core.AuthNZ import database
    from tldw_Server_API.app.core.Prototype_Workspaces import jobs_worker

    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    pool = AsyncMock()
    pool.initialize.side_effect = RuntimeError("storage unavailable")
    monkeypatch.setattr(database, "DatabasePool", lambda: pool)
    with pytest.raises(RuntimeError, match="storage unavailable"):
        await jobs_worker._run_standalone()
    pool.close.assert_awaited_once()
    assert all(signal.getsignal(sig) == handler for sig, handler in previous.items())
