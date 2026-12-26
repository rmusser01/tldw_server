"""Workspace vector queue isolation and recovery through the embedded ingest worker."""

import asyncio

import pytest

from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.operations.contracts import AdmissionRejectionReason
from tldw_Server_API.app.core.workspace_vector_contract import DOMAIN, vector_queue
from tldw_Server_API.tests.Jobs.test_jobs_resource_admission_sqlite import sql
from tldw_Server_API.tests.Jobs.workspace_vector_helpers import DEPLOYMENT, acquire, admit
from tldw_Server_API.tests.Jobs.workspace_vector_helpers import vector_manager as vector_manager

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]
USE_SHARED_JOBS_POSTGRES = True
pytestmark = pytest.mark.integration

BASE = "other"
QUEUE = vector_queue(BASE)


@pytest.mark.parametrize("state", ["absent", "stale", "paused"])
def test_custom_queue_recovers_original_reservation(
    vector_manager: JobManager,
    monkeypatch: pytest.MonkeyPatch,
    state: str,
) -> None:
    """A healthy default queue cannot substitute for the configured consumer."""
    manager = vector_manager
    monkeypatch.setenv("MEDIA_INGEST_JOBS_QUEUE", BASE)
    original = admit(manager, base=BASE).job
    assert original is not None and original["queue"] == QUEUE
    if state == "absent":
        manager.withdraw_vector_worker(worker_id="indexer", queue=QUEUE)
    elif state == "stale":
        sql(manager, "UPDATE workspace_vector_capabilities SET heartbeat_at='2000-01-01' WHERE queue=?", (QUEUE,))
    else:
        manager.set_queue_control(DOMAIN, QUEUE, "pause")

    assert manager.vector_worker_available(queue=vector_queue("default"), deployment_id=DEPLOYMENT)
    rejected = admit(manager, base=BASE, owner_user_id="2")
    assert rejected.kind == "rejected" and rejected.rejection is not None
    expected = (
        AdmissionRejectionReason.QUEUE_PAUSED if state == "paused" else AdmissionRejectionReason.DEPENDENCY_BLOCKED
    )
    assert rejected.rejection.admission_rejection_reason == expected
    assert manager.acquire_vector_job(worker_id="indexer", queue=QUEUE, deployment_id=DEPLOYMENT) is None
    assert manager.get_job(original["id"])["status"] == "queued"

    if state == "paused":
        manager.set_queue_control(DOMAIN, QUEUE, "resume")
    else:
        manager.register_vector_worker(worker_id="indexer", queue=QUEUE, deployment_id=DEPLOYMENT)
    assert acquire(manager, base=BASE).job_uuid == original["uuid"]
    assert admit(manager, base=BASE, owner_user_id="2").kind == "created"


def test_old_queue_wide_consumer_only_claims_ordinary_ingest(
    vector_manager: JobManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise an unfiltered base-queue claim with both kinds of work pending."""
    manager = vector_manager
    monkeypatch.setenv("MEDIA_INGEST_JOBS_QUEUE", BASE)
    reserved = admit(manager, base=BASE).job
    assert reserved is not None and reserved["queue"] == QUEUE
    ordinary = manager.create_job(domain=DOMAIN, queue=BASE, job_type="ordinary", payload={}, owner_user_id="2")
    claim = {"domain": DOMAIN, "queue": BASE, "worker_id": "legacy", "lease_seconds": 60}
    claimed = manager.acquire_next_job(**claim)
    assert claimed is not None and claimed["uuid"] == ordinary["uuid"]
    assert manager.acquire_next_job(**claim) is None
    assert acquire(manager, base=BASE).job_uuid == reserved["uuid"]


@pytest.mark.asyncio
async def test_embedded_ingest_replaces_absent_custom_consumer(
    vector_manager: JobManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the embedded worker can advertise and dispatch this pending reservation."""
    from tldw_Server_API.app.core.Workspaces import vector_execution, vector_policy
    from tldw_Server_API.app.services import media_ingest_jobs_worker, startup_content_jobs_pollers

    manager = vector_manager
    monkeypatch.setenv("MEDIA_INGEST_JOBS_QUEUE", BASE)
    original = admit(manager, base=BASE).job
    assert original is not None
    manager.withdraw_vector_worker(worker_id="indexer", queue=QUEUE)
    assert not manager.vector_worker_available(queue=QUEUE, deployment_id=DEPLOYMENT)

    stop = asyncio.Event()
    owners: list[int] = []

    async def revoked(owner: int) -> None:
        """Stop at authorization, before reading any Media or contacting a provider."""
        owners.append(owner)
        raise PermissionError

    monkeypatch.setattr(media_ingest_jobs_worker, "_jobs_manager", lambda: manager)
    monkeypatch.setattr(vector_policy, "vector_deployment_id", lambda: DEPLOYMENT)
    monkeypatch.setattr(vector_execution, "vector_deployment_id", lambda: DEPLOYMENT)
    monkeypatch.setattr(vector_policy, "_live_owner", revoked)
    worker = asyncio.create_task(startup_content_jobs_pollers._run_media_ingest_jobs_worker_service(stop))
    try:
        async with asyncio.timeout(10):
            while manager.get_job(original["id"])["status"] != "failed":
                await asyncio.sleep(0.05)
        assert owners == [1]
        assert manager.get_job(original["id"])["error_code"] == "workspace_vector_permission_denied"
        assert manager.vector_worker_available(queue=QUEUE, deployment_id=DEPLOYMENT)
    finally:
        stop.set()
        await asyncio.wait_for(worker, timeout=10)
    assert not manager.vector_worker_available(queue=QUEUE, deployment_id=DEPLOYMENT)
