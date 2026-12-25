"""Workspace index lifecycle guards on both Jobs backends."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.Jobs import admin_operations
from tldw_Server_API.app.core.Jobs.manager import JobCancellationTooLate, JobManager
from tldw_Server_API.app.core.Jobs.operations.resource import ResourceAdmissionStore
from tldw_Server_API.app.core.Jobs.resource_contracts import ResourceAttempt
from tldw_Server_API.app.core.Sharing.shared_workspace_clone_operations import CLONE_DOMAIN, CLONE_JOB_TYPE, CLONE_QUEUE
from tldw_Server_API.app.core.workspace_vector_contract import DOMAIN
from tldw_Server_API.tests.Jobs.test_jobs_resource_admission_sqlite import snapshot, sql
from tldw_Server_API.tests.Jobs.workspace_vector_helpers import acquire, admit
from tldw_Server_API.tests.Jobs.workspace_vector_helpers import vector_manager as vector_manager

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]
USE_SHARED_JOBS_POSTGRES = True
pytestmark = pytest.mark.integration

BULK = {"domain": DOMAIN, "queue": None, "job_type": None, "job_id": None}


def _state(manager: JobManager, job_uuid: str) -> tuple[str, str]:
    """Read the durable receipt independently of the live Jobs row."""
    (row,) = sql(
        manager, "SELECT status,phase FROM workspace_vector_attempts WHERE job_uuid=?", (job_uuid,), rows=True
    )
    return row["status"], row["phase"]


def _identity(attempt: ResourceAttempt) -> dict[str, str]:
    """Carry the actual acquired lease and UUID even on denied operations."""
    return {"worker_id": attempt.worker_id, "lease_id": attempt.lease_id, "expected_uuid": attempt.job_uuid}


def test_snapshot_ignores_only_the_app_clone_sweep(
    vector_manager: JobManager, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The comparisons below tolerate the fixture app's own sweep and no other one."""
    jm = vector_manager
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "vectors.db"))  # SQLite events go to the default database.
    before = snapshot(jm)
    jm.integrity_sweep(fix=True, domain=CLONE_DOMAIN, queue=CLONE_QUEUE, job_type=CLONE_JOB_TYPE)
    assert sql(jm, "SELECT 1 FROM job_events WHERE event_type='jobs.integrity_sweep'", rows=True)
    assert snapshot(jm) == before
    jm.integrity_sweep(fix=True, domain=DOMAIN)
    (extra,) = snapshot(jm)["job_events"]
    assert extra["event_type"] == "jobs.integrity_sweep"


def test_terminal_attempts_are_not_generic_retry_consent(
    vector_manager: JobManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both retry controls must skip terminal vectors even without an active successor."""
    jm = vector_manager
    monkeypatch.setenv("JOBS_QUARANTINE_THRESHOLD", "1")
    admit(jm)
    failed = acquire(jm)
    assert jm.fail_job(failed.job_id, error="failed", retryable=False, **_identity(failed))
    assert _state(jm, failed.job_uuid) == ("failed", "settled")
    admit(jm, owner_user_id="2")
    poison = acquire(jm)
    assert jm.fail_job(poison.job_id, error="poison", backoff_seconds=1, **_identity(poison))
    assert _state(jm, poison.job_uuid) == ("quarantined", "settled")

    before = snapshot(jm)
    for dry_run in (False, True):
        assert admin_operations.batch_requeue_quarantined(jm, **BULK, dry_run=dry_run) == 0
        assert jm.retry_now_jobs(domain=DOMAIN, dry_run=dry_run) == 0
    assert snapshot(jm) == before


@pytest.mark.parametrize("phase", ["publishing", "reconciling"])
def test_only_dedicated_settlement_can_close_protected_attempt(vector_manager: JobManager, phase: str) -> None:
    """Bulk counts exclude protected rows; ordinary live workers cannot settle them either."""
    jm = vector_manager
    admit(jm)
    attempt = acquire(jm)
    assert jm.mark_vector_dispatched(attempt)
    assert jm.begin_vector_publication(attempt)
    if phase == "reconciling":
        sql(jm, "UPDATE workspace_vector_attempts SET phase='reconciling' WHERE job_uuid=?", (attempt.job_uuid,))
    other = admit(jm, owner_user_id="2").job
    assert admin_operations.batch_cancel(jm, **BULK, dry_run=True) == 1
    assert _state(jm, other["uuid"]) == ("queued", "reserved")
    assert admin_operations.batch_cancel(jm, **BULK, dry_run=False) == 1
    assert _state(jm, other["uuid"]) == ("cancelled", "settled")
    assert jm.get_job(other["id"])["error_code"] is None

    job_id = attempt.job_id
    identity = _identity(attempt)
    item = {"job_id": job_id, "error": "failed", **identity}
    before = snapshot(jm)
    with pytest.raises(JobCancellationTooLate):
        jm.cancel_job(job_id, expected_uuid=attempt.job_uuid)
    assert not jm.complete_job(job_id, **identity)
    assert not jm.fail_job(job_id, error="failed", retryable=False, **identity)
    assert not jm.finalize_cancelled(job_id, **identity)
    assert not jm.release_job(job_id, worker_id=attempt.worker_id, lease_id=attempt.lease_id)
    assert jm.batch_complete_jobs([item]) == 0
    assert jm.batch_fail_jobs([item]) == 0
    assert jm.apply_ttl_policies(
        runtime_seconds=0, action="fail", domain=DOMAIN, reference_time=datetime.now(timezone.utc) + timedelta(minutes=1)
    ) == 0
    assert not jm.settle_vector_attempt(replace(attempt, lease_id="stale"), published=True)
    after = snapshot(jm)
    # PostgreSQL records a global sweep event even when no Job was affected.
    after["job_events"] = [event for event in after["job_events"] if event["event_type"] != "jobs.ttl_sweep"]
    assert after == before
    assert _state(jm, attempt.job_uuid) == ("processing", phase)

    assert jm.settle_vector_attempt(attempt, published=phase == "publishing")
    expected = "completed" if phase == "publishing" else "failed"
    assert _state(jm, attempt.job_uuid) == (expected, "settled")
    assert jm.get_job(job_id)["status"] == expected


def test_release_only_before_dispatch(vector_manager: JobManager) -> None:
    """Dispatch blocks ordinary redelivery but does not remove pre-publication cancellation."""
    jm = vector_manager
    admit(jm)
    first = acquire(jm)
    assert jm.release_job(first.job_id, worker_id=first.worker_id, lease_id=first.lease_id)
    assert _state(jm, first.job_uuid) == ("queued", "reserved")
    attempt = acquire(jm)
    assert attempt.job_uuid == first.job_uuid
    assert jm.mark_vector_dispatched(attempt)
    assert not jm.release_job(attempt.job_id, worker_id=attempt.worker_id, lease_id=attempt.lease_id)
    assert _state(jm, attempt.job_uuid) == ("processing", "dispatched")
    assert jm.cancel_job(attempt.job_id, expected_uuid=attempt.job_uuid)
    assert _state(jm, attempt.job_uuid) == ("cancelled", "settled")
    # The provider may already have charged, which the settled attempt no longer records.
    assert jm.get_job(attempt.job_id)["error_code"] == "workspace_vector_dispatch_uncertain"


@pytest.mark.parametrize("ending", ["ttl_runtime", "admin_fail", "bulk_cancel"])
def test_every_ending_after_dispatch_keeps_the_possible_charge(
    vector_manager: JobManager, ending: str
) -> None:
    """Whoever ends a dispatched attempt, the settled pointer no longer says that it was sent."""
    jm = vector_manager
    admit(jm)
    attempt = acquire(jm)
    assert jm.mark_vector_dispatched(attempt)
    job_id = attempt.job_id
    if ending == "ttl_runtime":
        assert jm.apply_ttl_policies(
            runtime_seconds=0, action="fail", domain=DOMAIN,
            reference_time=datetime.now(timezone.utc) + timedelta(minutes=1),
        ) == 1
    elif ending == "bulk_cancel":
        assert admin_operations.batch_cancel(jm, **BULK, dry_run=False) == 1
    else:
        # A retryable failure cannot end it: the Job stays leased, so it can never be quarantined.
        stopped = {"error": "stopped", "error_code": "operator_stop", "enforce": False}
        assert not jm.fail_job(job_id, **stopped, retryable=True)
        assert jm.fail_job(job_id, **stopped, retryable=False)
    status = "cancelled" if ending == "bulk_cancel" else "failed"
    assert _state(jm, attempt.job_uuid) == (status, "settled")
    assert jm.get_job(job_id)["error_code"] == "workspace_vector_dispatch_uncertain"


def test_pointer_failure_rolls_back_bulk_cancel(vector_manager: JobManager, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never release a resource head or decrement counters without its terminal receipt."""
    jm = vector_manager
    job = admit(jm).job
    before = snapshot(jm)
    execute = ResourceAdmissionStore.execute

    def reject_pointer(store: ResourceAdmissionStore, statement: str, values: tuple = ()) -> Any:
        """Fail only the attempt update, after the cancellation UPDATE."""
        if statement.startswith("UPDATE workspace_vector_attempts"):
            raise RuntimeError("pointer failure")
        return execute(store, statement, values)

    monkeypatch.setattr(ResourceAdmissionStore, "execute", reject_pointer)
    with pytest.raises(RuntimeError, match="pointer failure"):
        admin_operations.batch_cancel(jm, **BULK, dry_run=False)
    assert snapshot(jm) == before
    assert _state(jm, job["uuid"]) == ("queued", "reserved")


def test_prune_cannot_discard_evidence_for_a_mismatched_pointer(vector_manager: JobManager) -> None:
    """A minimal terminal receipt must agree with the winning reservation before deleting history."""
    jm = vector_manager
    job = admit(jm).job
    assert jm.cancel_job(job["id"], expected_uuid=job["uuid"])
    sql(jm, "UPDATE job_resource_request_receipts SET expires_at='2000-01-01 00:00:00'")
    sql(jm, "UPDATE workspace_vector_attempts SET media_generation=999 WHERE job_uuid=?", (job["uuid"],))
    before = snapshot(jm)
    with pytest.raises(RuntimeError, match="workspace vector attempt"):
        jm.prune_jobs(domain=DOMAIN, older_than_days=0)
    assert snapshot(jm) == before
    sql(jm, "UPDATE workspace_vector_attempts SET media_generation=101 WHERE job_uuid=?", (job["uuid"],))
    assert jm.prune_jobs(domain=DOMAIN, older_than_days=0) == 1
    assert _state(jm, job["uuid"]) == ("cancelled", "settled")


def test_prune_passes_kept_vector_jobs_on_every_page(
    vector_manager: JobManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A page that holds only a kept Job must neither end the sweep nor lose that Job."""
    jm = vector_manager
    monkeypatch.setattr("tldw_Server_API.app.core.Jobs.manager._PRUNE_BATCH_SIZE", 1)
    jobs = [admit(jm, owner_user_id=str(owner)).job for owner in range(1, 6)]
    active, receipted = jobs[0], jobs[2]
    for job in jobs[1:]:
        assert jm.cancel_job(job["id"], expected_uuid=job["uuid"])
    sql(
        jm, "UPDATE job_resource_request_receipts SET expires_at='2000-01-01 00:00:00' WHERE job_uuid<>?",
        (receipted["uuid"],),
    )
    assert jm.prune_jobs(domain=DOMAIN, older_than_days=0) == 3
    kept = {row["uuid"] for row in sql(jm, "SELECT uuid FROM jobs WHERE domain=?", (DOMAIN,), rows=True)}
    assert kept == {active["uuid"], receipted["uuid"]}
    assert jm.prune_jobs(domain=DOMAIN, older_than_days=0) == 0
