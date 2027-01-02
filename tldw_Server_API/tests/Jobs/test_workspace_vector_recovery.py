"""Lease expiry and reconciliation for workspace vector attempts."""

import asyncio
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

import pytest
from starlette.requests import Request

from tldw_Server_API.app.api.v1.endpoints import jobs_admin
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Jobs import admin_operations
from tldw_Server_API.app.core.Jobs.audit_bridge import shutdown_jobs_audit_bridge
from tldw_Server_API.app.core.Jobs.poller_claims import PollerClaims, count_live_poller_claims, current_poller_claims
from tldw_Server_API.app.core.workspace_vector_contract import vector_queue
from tldw_Server_API.tests.Jobs.test_jobs_resource_admission_sqlite import sql
from tldw_Server_API.tests.Jobs.workspace_vector_helpers import (
    DEPLOYMENT,
    acquire,
    admit,
)

pytest_plugins = [
    "tldw_Server_API.tests._plugins.authnz_isolated_fixtures",
    "tldw_Server_API.tests.Jobs.workspace_vector_helpers",
]
USE_SHARED_JOBS_POSTGRES = True


def _expire(manager, attempt):
    """Simulate worker loss without relying on wall-clock sleeps."""
    sql(manager, "UPDATE jobs SET leased_until='2000-01-01' WHERE uuid=?", (attempt.job_uuid,))


def _recover(manager, worker="indexer", deployment=DEPLOYMENT, base="default"):
    return manager.acquire_vector_reconciliation(
        worker_id=worker, queue=vector_queue(base), deployment_id=deployment,
    )


@pytest.fixture
def stored_audit(monkeypatch, tmp_path):
    """Read what the real audit bridge stored, once it has written everything it accepted."""
    path = tmp_path / "jobs_audit.db"
    shutdown_jobs_audit_bridge()
    monkeypatch.setenv("JOBS_AUDIT_ENABLED", "true")
    monkeypatch.setenv("JOBS_AUDIT_DB_PATH", str(path))

    def read():
        shutdown_jobs_audit_bridge()
        with sqlite3.connect(path) as database:
            rows = database.execute("SELECT resource_id, metadata FROM audit_events ORDER BY rowid").fetchall()
        return [(job_id, json.loads(metadata)) for job_id, metadata in rows]

    yield read
    shutdown_jobs_audit_bridge()


def test_missing_attempt_cannot_authorize_redelivery(vector_manager):
    """A missing pointer is not evidence that dispatch never happened."""
    manager = vector_manager
    admit(manager)
    attempt = acquire(manager)
    assert manager.mark_vector_dispatched(attempt)
    _expire(manager, attempt)
    sql(manager, "DELETE FROM workspace_vector_attempts WHERE job_uuid=?", (attempt.job_uuid,))
    assert not manager.recover_expired_lease(attempt.job_id, attempt.lease_id)
    assert _recover(manager) is None
    assert manager.get_job(attempt.job_id)["status"] == "processing"


@pytest.mark.pg_jobs
@pytest.mark.parametrize("vector_manager", ["postgres"], indirect=True)
def test_restricted_expiry_skips_vectors_but_recovers_ordinary_jobs(vector_manager, _workflow_pg_case_factory):
    """A Jobs-only role can see the Job but cannot establish reservation authority."""
    manager = vector_manager
    admit(manager)
    reserved = acquire(manager)
    manager.create_job(domain="media_ingest", queue="default", job_type="ordinary", payload={}, owner_user_id="1")
    ordinary = manager.acquire_next_job(domain="media_ingest", queue="default", worker_id="worker", lease_seconds=60)
    _expire(manager, reserved)
    sql(manager, "UPDATE jobs SET leased_until='2001-01-01' WHERE uuid=?", (ordinary["uuid"],))

    # Provision the restricted login only after the short-lived worker has claimed.
    runtime = _workflow_pg_case_factory()
    restricted = runtime.manager
    with runtime.owner_scope("1"):
        assert restricted.get_job(reserved.job_id)["lease_id"] == reserved.lease_id
        assert not restricted.recover_expired_lease(reserved.job_id, reserved.lease_id)
        assert restricted._recover_expired_processing_jobs() == 1
        assert restricted.get_job(ordinary["id"])["status"] == "queued"
        assert restricted.get_job(reserved.job_id)["lease_id"] == reserved.lease_id

    assert manager._recover_expired_processing_jobs(domain="media_ingest", queue=vector_queue("default")) == 1
    assert manager.get_job(reserved.job_id)["retry_count"] == 1


def test_shutdown_waits_for_a_reconciliation_and_admits_no_new_one(vector_manager, monkeypatch):
    """A drain counts this process's reconciliation lease like any other claim."""
    manager = vector_manager
    monkeypatch.setattr(type(manager), "_ACQUIRE_GATE_ENABLED", False)
    admit(manager)
    attempt = acquire(manager)
    assert manager.mark_vector_dispatched(attempt)
    claims = PollerClaims()
    token = current_poller_claims.set(claims)
    try:
        assert _recover(manager) is None  # Nothing has expired, and no pending marker may remain.
        assert claims.snapshot() == (0, [])
        _expire(manager, attempt)
        manager.set_acquire_gate(True)
        assert _recover(manager) is None
        assert count_live_poller_claims([claims]) == 0
        manager.set_acquire_gate(False)
        recovered = _recover(manager)
        assert recovered is not None
        assert count_live_poller_claims([claims]) == 1
        sql(manager, "UPDATE jobs SET leased_until='2000-01-01' WHERE uuid=?", (recovered["uuid"],))
        assert count_live_poller_claims([claims]) == 0
    finally:
        current_poller_claims.reset(token)


def test_reserved_expiry_redelivers_only_once(vector_manager, monkeypatch):
    manager = vector_manager
    admit(manager)
    first = acquire(manager)
    _expire(manager, first)
    assert _recover(manager) is None
    assert manager.recover_expired_lease(first.job_id, first.lease_id)
    second = acquire(manager)
    assert second.binding == first.binding and second.job_uuid == first.job_uuid
    assert second.lease_id != first.lease_id
    _expire(manager, second)
    # Turning the feature off must not strand what it left behind.
    monkeypatch.delenv("WORKSPACE_VECTOR_INDEX_ENABLED")
    assert manager._recover_expired_processing_jobs() == 1
    failed = manager.get_job(first.job_id)
    assert (failed["status"], failed["retry_count"]) == ("failed", 1)


@pytest.mark.parametrize("publishing,published", [(False, False), (True, False), (True, True)])
def test_expired_dispatch_settlement_preserves_charge_warning(vector_manager, publishing, published):
    """A missing publication cannot prove that an expired worker did not spend provider quota."""
    manager = vector_manager
    admit(manager)
    original = acquire(manager)
    assert manager.mark_vector_dispatched(original)
    if publishing:
        assert manager.begin_vector_publication(original)
    _expire(manager, original)

    recovery = _recover(manager)
    assert recovery["uuid"] == original.job_uuid and recovery["vector_phase"] == "reconciling"
    current = replace(original, lease_id=recovery["lease_id"])
    assert manager.settle_vector_attempt(current, published=published)

    attempt = manager.read_vector_attempts(owner_user_id="1", workspace_id="w1", source_ids=["s1"])["s1"]
    assert (attempt["job_uuid"], attempt["phase"]) == (original.job_uuid, "settled")
    assert attempt["status"] == ("completed" if published else "failed")
    assert attempt["error_code"] == (None if published else "workspace_vector_dispatch_uncertain")


@pytest.mark.parametrize("publishing", [False, True])
def test_recovery_skips_protected_before_limit_and_rotates_only_reconcile_leases(
    vector_manager, monkeypatch, publishing,
):
    manager = vector_manager
    monkeypatch.setenv("JOBS_EXPIRED_RECOVERY_BATCH_SIZE", "1")
    admit(manager)
    old = acquire(manager)
    assert manager.mark_vector_dispatched(old)
    if publishing:
        assert manager.begin_vector_publication(old)
    admit(manager, owner_user_id="2")
    reserved = acquire(manager)
    assert _recover(manager) is None
    _expire(manager, old)
    _expire(manager, reserved)
    assert manager._recover_expired_processing_jobs() == 1
    assert manager.get_job(reserved.job_id)["status"] == "queued"
    assert not manager.recover_expired_lease(old.job_id, old.lease_id)
    assert acquire(manager).job_uuid == reserved.job_uuid

    barrier = Barrier(2)

    def race(worker):
        barrier.wait(timeout=10)
        return _recover(manager, worker)

    manager.register_vector_worker(worker_id="backup", queue=vector_queue("default"), deployment_id=DEPLOYMENT)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(race, ("backup", "indexer")))
    (job,) = [row for row in results if row is not None]
    assert (job["uuid"], job["status"], job["vector_phase"]) == (old.job_uuid, "processing", "reconciling")
    assert job["payload"]["media_generation"] == 101
    assert job["lease_id"] != old.lease_id and job["retry_count"] == 0
    current = replace(old, worker_id=job["worker_id"], lease_id=job["lease_id"])
    assert manager.validate_resource_attempt(current)
    assert not manager.settle_vector_attempt(old, published=True)
    assert not manager.mark_vector_dispatched(current)
    assert not manager.begin_vector_publication(current)
    assert _recover(manager) is None

    _expire(manager, current)
    assert not manager.recover_expired_lease(current.job_id, current.lease_id)
    again = _recover(manager)
    assert again["vector_phase"] == "reconciling" and again["lease_id"] != current.lease_id
    assert not manager.settle_vector_attempt(current, published=False)
    assert manager.settle_vector_attempt(replace(old, lease_id=again["lease_id"]), published=publishing)
    assert manager.get_job(old.job_id)["status"] == ("completed" if publishing else "failed")


def test_oldest_bad_reservation_does_not_starve_next_owner(vector_manager, monkeypatch):
    """A corrupt Media generation must not monopolize the reconciliation queue."""
    manager = vector_manager
    admit(manager)
    first = acquire(manager)
    assert manager.mark_vector_dispatched(first)
    admit(manager, owner_user_id="2", media_generation=202)
    second = acquire(manager)
    assert manager.mark_vector_dispatched(second)
    assert manager.begin_vector_publication(second)
    _expire(manager, first)
    sql(manager, "UPDATE jobs SET leased_until='2001-01-01' WHERE uuid=?", (second.job_uuid,))
    sql(manager, "UPDATE workspace_vector_attempts SET media_generation=999 WHERE job_uuid=?", (first.job_uuid,))

    job = _recover(manager)
    assert job is not None
    assert (job["uuid"], job["owner_user_id"], job["vector_phase"]) == (second.job_uuid, "2", "reconciling")
    assert job["lease_id"] != second.lease_id
    assert manager.validate_resource_attempt(replace(second, lease_id=job["lease_id"]))
    assert _recover(manager) is None

    # A whole rejected page must not pin later polls to the same bad prefix.
    from tldw_Server_API.app.core.Jobs.operations import vector_recovery

    monkeypatch.setattr(vector_recovery, "_DISCOVERY_LIMIT", 1)
    sql(manager, "UPDATE jobs SET leased_until='2002-01-01' WHERE uuid=?", (second.job_uuid,))
    assert _recover(manager) is None
    next_page = _recover(manager)
    assert next_page is not None and next_page["uuid"] == second.job_uuid
    assert next_page["lease_id"] != job["lease_id"]
    assert manager.get_job(first.job_id)["lease_id"] == first.lease_id
    pointer = sql(
        manager, "SELECT phase,media_generation FROM workspace_vector_attempts WHERE job_uuid=?",
        (first.job_uuid,), rows=True,
    )
    assert pointer == [{"phase": "dispatched", "media_generation": 999}]


def test_reconciliation_requires_exact_worker_route_deployment_and_ledger(vector_manager):
    manager = vector_manager
    admit(manager)
    attempt = acquire(manager)
    assert manager.mark_vector_dispatched(attempt)
    _expire(manager, attempt)
    assert _recover(manager, base="other") is None
    assert _recover(manager, worker="unknown") is None
    queue = vector_queue("default")
    manager.withdraw_vector_worker(worker_id="indexer", queue=queue)
    assert _recover(manager) is None
    other = "e" * 64
    manager.register_vector_worker(worker_id="other", queue=queue, deployment_id=other)
    assert _recover(manager, "other", other) is None
    manager.withdraw_vector_worker(worker_id="other", queue=queue)
    manager.register_vector_worker(worker_id="indexer", queue=queue, deployment_id=DEPLOYMENT)
    sql(manager, "UPDATE workspace_vector_attempts SET media_generation=999 WHERE job_uuid=?", (attempt.job_uuid,))
    assert _recover(manager) is None
    assert manager.get_job(attempt.job_id)["lease_id"] == attempt.lease_id


@pytest.mark.parametrize("phase", ["reserved", "dispatched", "publishing", "reconciling"])
def test_operator_releases_only_an_expired_unrecoverable_attempt(vector_manager, stored_audit, phase):
    """A replaced storage id leaves the attempt to an operator, who frees its owner and keeps the charge warning."""
    manager = vector_manager
    admit(manager)
    attempt = acquire(manager)
    if phase != "reserved":
        assert manager.mark_vector_dispatched(attempt)
    if phase in ("publishing", "reconciling"):
        assert manager.begin_vector_publication(attempt)
    if phase == "reconciling":
        _expire(manager, attempt)
        assert _recover(manager) is not None

    def release(dry_run=False, **filters):
        target = {"domain": "media_ingest", "queue": None, "job_type": None, "job_id": attempt.job_id, **filters}
        return admin_operations.batch_cancel(manager, **target, dry_run=dry_run, force=True, admin_user_id=7)

    earlier = stored_audit()
    assert release() == release(dry_run=True) == 0, "a live lease still belongs to its worker"
    _expire(manager, attempt)
    if phase == "reserved":
        assert release() == release(dry_run=True) == 0, "ordinary recovery and cancellation still apply"
        assert stored_audit() == earlier
        return
    assert _recover(manager, deployment="0" * 64) is None
    assert release(domain="audio") == release(queue=vector_queue("other")) == 0
    before = sql(manager, "SELECT * FROM jobs ORDER BY id", rows=True)
    assert release(dry_run=True) == 1
    assert sql(manager, "SELECT * FROM jobs ORDER BY id", rows=True) == before and stored_audit() == earlier

    assert release() == 1
    settled = manager.read_vector_attempts(owner_user_id="1", workspace_id="w1", source_ids=["s1"])["s1"]
    assert (settled["phase"], settled["status"]) == ("settled", "failed")
    assert settled["error_code"] == "workspace_vector_dispatch_uncertain"
    ((job_id, details),) = stored_audit()[len(earlier):]
    assert job_id == str(attempt.job_id) and details["event"] == "job.failed"
    assert details["reason"] == "admin_force_release" and details["error_code"] == settled["error_code"]
    assert details["admin_user_id"] == 7
    assert release() == 0
    # The worker that still holds the old lease settles nothing, and the owner may start again.
    assert not manager.settle_vector_attempt(attempt, published=True)
    assert admit(manager, source_id="s2", media_generation=102).kind == "created"


SERVICE = AuthPrincipal(kind="service", subject="service:ops@example.com", roles=["admin"])


@pytest.mark.parametrize("principal,recorded", [
    (AuthPrincipal(kind="user", user_id=9, roles=["admin"]), 9),
    (AuthPrincipal(kind="user", user_id=9, roles=["admin"], impersonation=True, impersonated_by=7), 7),
    (SERVICE, SERVICE.principal_id),
], ids=["signed-in", "impersonated", "service"])
def test_stored_release_names_the_actor_who_ordered_it(vector_manager, monkeypatch, stored_audit, principal, recorded):
    """The record must not blame an impersonated administrator, or leave a service unnamed."""
    admit(vector_manager)
    attempt = acquire(vector_manager)
    assert vector_manager.mark_vector_dispatched(attempt)
    _expire(vector_manager, attempt)
    monkeypatch.setattr(jobs_admin, "JobManager", lambda **_: vector_manager)
    released = asyncio.run(jobs_admin.batch_cancel_endpoint(
        jobs_admin.BatchCancelRequest(domain="media_ingest", job_id=attempt.job_id, force=True),
        Request({"type": "http", "headers": [(b"x-confirm", b"true")]}),
        principal,
    ))
    assert released.affected == 1
    details = stored_audit()[-1][1]
    assert details["reason"] == "admin_force_release" and details["admin_user_id"] == recorded
    assert "@" not in str(recorded)


def test_force_names_one_job(vector_manager):
    with pytest.raises(ValueError, match="job_id"):
        admin_operations.batch_cancel(
            vector_manager, domain="media_ingest", queue=None, job_type=None, job_id=None, dry_run=False, force=True,
        )
