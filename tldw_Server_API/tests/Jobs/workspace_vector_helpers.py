"""Shared, lease-enforcing fixtures for workspace vector Jobs integration tests."""

import pytest

from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.operations.contracts import CreateJobCommand
from tldw_Server_API.app.core.Jobs.resource_contracts import (
    ResourceAdmission,
    ResourceAdmissionRequest,
    ResourceAttempt,
    ResourceBinding,
    ResourceScope,
)
from tldw_Server_API.app.core.workspace_vector_contract import (
    DOMAIN,
    JOB_TYPE,
    RESOURCE,
    canonical_vector_settings,
    vector_queue,
    vector_request_key,
)

DEPLOYMENT = "d" * 64


def enable_vector_jobs(monkeypatch):
    """Enforce leases on an enabled logical queue."""
    monkeypatch.setenv("WORKSPACE_VECTOR_INDEX_ENABLED", "true")
    monkeypatch.setenv("JOBS_ENFORCE_LEASE_ACK", "true")
    monkeypatch.delenv("JOBS_DISABLE_LEASE_ENFORCEMENT", raising=False)
    monkeypatch.setenv("JOBS_COUNTERS_ENABLED", "true")
    monkeypatch.setenv("JOBS_EVENTS_OUTBOX", "true")
    monkeypatch.setenv("JOBS_REQUIRE_COMPLETION_TOKEN", "false")
    monkeypatch.setenv(
        "JOBS_ALLOWED_QUEUES_MEDIA_INGEST", f"default,other,{vector_queue('default')},{vector_queue('other')}"
    )
    monkeypatch.setenv("MEDIA_INGEST_JOBS_QUEUE", "default")


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.pg_jobs)])
def vector_manager(request, tmp_path, monkeypatch):
    """Use a real Jobs backend, real lease ownership and an enabled logical queue."""
    enable_vector_jobs(monkeypatch)
    if request.param == "postgres":
        manager = JobManager(backend="postgres", db_url=request.getfixturevalue("jobs_pg_dsn"))
    else:
        monkeypatch.delenv("JOBS_DB_URL", raising=False)
        manager = JobManager(tmp_path / "vectors.db", backend="sqlite")
    assert manager.should_enforce_leases()
    for base in ("default", "other"):
        manager.register_vector_worker(worker_id="indexer", queue=vector_queue(base), deployment_id=DEPLOYMENT)
    return manager


def make_command(*, base="default", **payload_overrides) -> CreateJobCommand:
    """One authorized logical command. A new reservation does not change its identity."""
    payload = {
        "version": 1,
        "owner_user_id": "1",
        "workspace_id": "w1",
        "source_id": "s1",
        "media_uuid": "fe842189-6dac-4572-a987-f4263f0a8495",
        "binding_revision": "b" * 64,
        "offer_revision": "a" * 64,
        "deployment_id": DEPLOYMENT,
        "action": "initial",
        "predecessor_uuid": None,
        "generation": None,
        "media_generation": 101,
        **payload_overrides,
    }
    return CreateJobCommand(DOMAIN, vector_queue(base), JOB_TYPE, payload, payload["owner_user_id"], priority=5, max_retries=1)


def make_request(command: CreateJobCommand) -> ResourceAdmissionRequest:
    """Use production canonicalization rather than constructing an approximate key."""
    return ResourceAdmissionRequest(
        ResourceScope(DOMAIN, command.owner_user_id, RESOURCE),
        canonical_vector_settings(command.payload),
        vector_request_key(command.payload),
    )


def admit(manager: JobManager, *, base="default", **payload_overrides) -> ResourceAdmission:
    command = make_command(base=base, **payload_overrides)
    return manager.admit_resource_job(command, request=make_request(command))


def acquire(manager: JobManager, *, base="default") -> ResourceAttempt:
    job = manager.acquire_vector_job(worker_id="indexer", queue=vector_queue(base), deployment_id=DEPLOYMENT)
    assert job is not None
    return ResourceAttempt(
        job["id"], job["uuid"], job["worker_id"], job["lease_id"],
        ResourceBinding(
            ResourceScope(DOMAIN, job["owner_user_id"], RESOURCE),
            job["resource_authority_uuid"], job["resource_generation"],
        ),
    )
