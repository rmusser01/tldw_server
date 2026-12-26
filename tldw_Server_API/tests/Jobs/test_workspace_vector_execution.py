"""Task 4: exact vector publication, cancellation and queue ownership."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

import pytest

from tldw_Server_API.app.core.Jobs.manager import JobCancellationTooLate, JobManager

from tldw_Server_API.app.core.workspace_vector_contract import JOB_TYPE
from tldw_Server_API.tests.Jobs.test_jobs_resource_admission_sqlite import snapshot, sql
from tldw_Server_API.tests.Jobs.workspace_vector_helpers import DEPLOYMENT, acquire, admit
from tldw_Server_API.tests.Jobs.workspace_vector_helpers import vector_manager as vector_manager

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]
USE_SHARED_JOBS_POSTGRES = True
ROUTE = "workspace-vector-v1-default"


def test_generic_worker_cannot_claim_a_reserved_queue(tmp_path, monkeypatch):
    """A queue-wide consumer must not even enter the claim tick."""
    manager = JobManager(tmp_path / "ordinary.db", backend="sqlite")
    monkeypatch.setattr(manager, "_connect", lambda: pytest.fail("entered ordinary claim"))
    assert manager.acquire_next_job(
        domain="media_ingest", queue=ROUTE, worker_id="generic", lease_seconds=60,
    ) is None


def test_worker_route_and_identity_must_match(vector_manager):
    jm = vector_manager
    job = admit(jm).job
    for queue in ("default", ROUTE):
        assert not jm.acquire_next_jobs(
            domain="media_ingest", queue=queue, worker_id="indexer", lease_seconds=60, job_type=JOB_TYPE,
        )
    assert jm.acquire_vector_job(worker_id="unknown", queue=ROUTE, deployment_id=DEPLOYMENT) is None
    assert jm.acquire_vector_job(worker_id="indexer", queue=ROUTE, deployment_id="c" * 64) is None
    jm.register_vector_worker(worker_id="indexer", queue=ROUTE, deployment_id="c" * 64)
    assert jm.acquire_vector_job(worker_id="indexer", queue=ROUTE, deployment_id="c" * 64) is None
    assert jm.get_job(job["id"])["status"] == "queued"
    jm.register_vector_worker(worker_id="indexer", queue=ROUTE, deployment_id=DEPLOYMENT)
    assert acquire(jm).job_uuid == job["uuid"]


def test_publishing_cutoff_requires_dispatch_and_exact_live_lease(vector_manager):
    jm = vector_manager
    admit(jm)
    attempt = acquire(jm)
    assert not jm.begin_vector_publication(attempt)
    for stale in (
        replace(attempt, lease_id="wrong"),
        replace(attempt, worker_id="other"),
        replace(attempt, job_uuid="3e6f7eae-4e89-4bf9-a1cb-1cce6a38c889"),
        replace(attempt, binding=replace(attempt.binding, generation=17)),
    ):
        assert not jm.mark_vector_dispatched(stale)
    assert jm.mark_vector_dispatched(attempt)
    assert not jm.mark_vector_dispatched(attempt)
    assert jm.begin_vector_publication(attempt)
    assert not jm.begin_vector_publication(attempt)
    with pytest.raises(JobCancellationTooLate):
        jm.cancel_job(attempt.job_id, expected_uuid=attempt.job_uuid)
    assert not jm.settle_vector_attempt(replace(attempt, lease_id="wrong"), published=True)
    assert jm.settle_vector_attempt(attempt, published=True)
    assert not jm.settle_vector_attempt(attempt, published=False)
    assert jm.get_job(attempt.job_id)["status"] == "completed"
    row = jm.read_vector_attempts(owner_user_id="1", workspace_id="w1", source_ids=["s1"])["s1"]
    assert row["phase"] == "settled"
    assert row["status"] == "completed"


def test_expired_lease_cannot_publish(vector_manager):
    jm = vector_manager
    admit(jm)
    attempt = acquire(jm)
    assert jm.mark_vector_dispatched(attempt)
    sql(jm, "UPDATE jobs SET leased_until='2001-01-01 00:00:00' WHERE uuid=?", (attempt.job_uuid,))
    assert not jm.begin_vector_publication(attempt)


def test_cancel_and_publish_have_exactly_one_winner(vector_manager):
    jm = vector_manager
    admit(jm)
    attempt = acquire(jm)
    assert jm.mark_vector_dispatched(attempt)
    barrier = Barrier(2)

    def cancel():
        barrier.wait(timeout=10)
        try:
            return jm.cancel_job(attempt.job_id, expected_uuid=attempt.job_uuid)
        except JobCancellationTooLate:
            return False

    with ThreadPoolExecutor(1) as executor:
        pending = executor.submit(cancel)
        barrier.wait(timeout=10)
        publishing = jm.begin_vector_publication(attempt)
        cancelled = pending.result(timeout=15)
    assert publishing != cancelled
    if publishing:
        assert jm.settle_vector_attempt(attempt, published=False)
    assert jm.get_job(attempt.job_id)["status"] == ("cancelled" if cancelled else "failed")


@pytest.mark.parametrize("action", ["pause", "drain"])
def test_pause_blocks_new_not_exact_replay(vector_manager, action):
    jm = vector_manager
    job = admit(jm).job
    jm.set_queue_control("media_ingest", ROUTE, action)
    assert admit(jm, media_generation=102).job["uuid"] == job["uuid"]
    assert jm.acquire_vector_job(worker_id="indexer", queue=ROUTE, deployment_id=DEPLOYMENT) is None
    assert jm.cancel_job(job["id"])
    assert admit(jm, action="retry", predecessor_uuid=job["uuid"], media_generation=103).kind == "rejected"


def test_recovery_compatible_worker_cannot_claim_paid_work_after_rotation(vector_manager):
    """Sharing a journal is never enough to claim a paid lease."""
    manager = vector_manager
    original = admit(manager).job
    rotated = DEPLOYMENT[:-1] + ("0" if DEPLOYMENT[-1] != "0" else "1")
    worker = dict(worker_id="indexer", queue=ROUTE, deployment_id=rotated)
    manager.register_vector_worker(**worker)
    assert manager.acquire_vector_job(**worker) is None
    assert manager.acquire_vector_reconciliation(**worker) is None
    assert manager.get_job(original["id"])["status"] == "queued"


def test_unavailable_earlier_attempt_does_not_starve_other_owners(vector_manager):
    jm = vector_manager
    stale = admit(jm).job
    jm.register_vector_worker(worker_id="indexer", queue=ROUTE, deployment_id="c" * 64)
    removed = admit(jm, owner_user_id="2", deployment_id="c" * 64).job
    assert jm.mark_vector_removed(
        owner_user_id="2", workspace_id="w1", source_id="s1", job_uuid=removed["uuid"]
    )
    current = admit(jm, owner_user_id="3", deployment_id="c" * 64).job
    job = jm.acquire_vector_job(worker_id="indexer", queue=ROUTE, deployment_id="c" * 64)
    assert job is not None and job["uuid"] == current["uuid"]
    assert jm.get_job(stale["id"])["status"] == jm.get_job(removed["id"])["status"] == "queued"


def test_ordinary_completion_cannot_replace_verified_settlement(vector_manager):
    jm = vector_manager
    admit(jm)
    attempt = acquire(jm)
    identity = dict(worker_id=attempt.worker_id, lease_id=attempt.lease_id, expected_uuid=attempt.job_uuid)
    assert not jm.complete_job(attempt.job_id, **identity)
    assert jm.mark_vector_dispatched(attempt)
    assert jm.batch_complete_jobs([dict(job_id=attempt.job_id, **identity)]) == 0
    assert jm.get_job(attempt.job_id)["status"] == "processing"


def test_retryable_failure_after_dispatch_needs_reconciliation(vector_manager):
    jm = vector_manager
    admit(jm)
    attempt = acquire(jm)
    assert jm.mark_vector_dispatched(attempt)
    assert not jm.fail_job(
        attempt.job_id, error="ambiguous", retryable=True, worker_id=attempt.worker_id,
        lease_id=attempt.lease_id, expected_uuid=attempt.job_uuid,
    )
    assert jm.get_job(attempt.job_id)["status"] == "processing"


def test_dispatch_rechecks_compatible_presence_after_claim(vector_manager):
    jm = vector_manager
    admit(jm)
    attempt = acquire(jm)
    jm.withdraw_vector_worker(worker_id="indexer", queue=ROUTE)
    assert not jm.mark_vector_dispatched(attempt)
    jm.register_vector_worker(worker_id="indexer", queue=ROUTE, deployment_id=DEPLOYMENT)
    sql(jm, "UPDATE workspace_vector_capabilities SET heartbeat_at='2000-01-01' WHERE queue=?", (ROUTE,))
    assert not jm.mark_vector_dispatched(attempt)
    jm.register_vector_worker(worker_id="indexer", queue=ROUTE, deployment_id=DEPLOYMENT)
    jm.register_vector_worker(worker_id="other", queue=ROUTE, deployment_id=DEPLOYMENT, version=2)
    assert not jm.mark_vector_dispatched(attempt)
    jm.withdraw_vector_worker(worker_id="other", queue=ROUTE)
    assert jm.mark_vector_dispatched(attempt)


def test_settlement_revalidates_head_and_reservation(vector_manager):
    jm = vector_manager
    admit(jm)
    attempt = acquire(jm)
    assert jm.mark_vector_dispatched(attempt)
    assert jm.begin_vector_publication(attempt)
    sql(jm, "UPDATE workspace_vector_attempts SET media_generation=102")
    before = snapshot(jm)
    for published in (True, False):
        assert not jm.settle_vector_attempt(attempt, published=published)
        assert snapshot(jm) == before
    sql(jm, "UPDATE workspace_vector_attempts SET media_generation=101")
    sql(jm, "UPDATE job_resource_heads SET generation=generation+1")
    before = snapshot(jm)
    assert not jm.settle_vector_attempt(attempt, published=True)
    assert snapshot(jm) == before
    assert sql(jm, "SELECT phase FROM workspace_vector_attempts", rows=True) == [{"phase": "publishing"}]
