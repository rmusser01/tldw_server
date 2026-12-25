"""Verify Jobs secret policy before admission writes either row."""

from pathlib import Path

import pytest

from tldw_Server_API.app.core.Jobs.manager import JobManager


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.pg_jobs)])
def manager(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> JobManager:
    """Use a private Jobs database and isolate automatic event observers."""
    monkeypatch.setenv("JOBS_EVENTS_OUTBOX", "0")
    monkeypatch.setenv("JOBS_EVENTS_ENABLED", "0")
    monkeypatch.setenv("JOBS_AUDIT_ENABLED", "0")
    if request.param == "postgres":
        return JobManager(None, backend="postgres", db_url=request.getfixturevalue("jobs_pg_dsn"))
    return JobManager(tmp_path / "jobs.db", backend="sqlite")


@pytest.mark.parametrize("redact", ["0", "1"])
def test_secret_rejection_precedes_all_writes(
    manager: JobManager, monkeypatch: pytest.MonkeyPatch, redact: str,
) -> None:
    """Rejection takes precedence even when a redacted payload could be written."""
    monkeypatch.setenv("JOBS_SECRET_REJECT", "1")
    monkeypatch.setenv("JOBS_SECRET_REDACT", redact)

    with pytest.raises(ValueError, match="Payload appears to contain secrets"):
        manager.create_job(
            domain="secret-hygiene", queue="default", job_type="reject",
            payload={"inputs": [{"api_key": "do-not-store"}]}, owner_user_id="owner-1",
        )

    assert manager.count_jobs() == 0
    assert manager.list_job_events_after() == []


@pytest.mark.parametrize("reject", [False, True], ids=["redact-only", "ordinary-under-reject"])
def test_accepted_payload_and_creation_event(
    manager: JobManager, monkeypatch: pytest.MonkeyPatch, reject: bool,
) -> None:
    """The persisted payload and canonical event reflect one successful admission."""
    monkeypatch.setenv("JOBS_SECRET_REJECT", str(int(reject)))
    monkeypatch.setenv("JOBS_SECRET_REDACT", "1")
    payload = {"title": "example"} if reject else {"api_key": "do-not-store"}
    expected = {"title": "example"} if reject else {"api_key": "***REDACTED***"}
    created = manager.create_job(
        domain="secret-hygiene", queue="default", job_type="accept",
        payload=payload, owner_user_id="owner-1",
    )

    job_id = int(created["id"])
    assert manager.get_job(job_id)["payload"] == expected
    assert [(e["job_id"], e["event_type"]) for e in manager.list_job_events_after()] == [(job_id, "job.created")]


def test_secret_scan_failure_preserves_original_payload(tmp_path, monkeypatch):
    monkeypatch.setenv("JOBS_EVENTS_OUTBOX", "0")
    monkeypatch.setenv("JOBS_EVENTS_ENABLED", "0")
    monkeypatch.setenv("JOBS_AUDIT_ENABLED", "0")
    manager = JobManager(tmp_path / "jobs.db", backend="sqlite")
    payload = {"value": "original"}

    def unavailable_scanner(_payload):
        raise RuntimeError("scanner unavailable")

    monkeypatch.setattr(manager, "_scan_and_redact_secrets", unavailable_scanner)

    created = manager.create_job(
        domain="secret-hygiene",
        queue="default",
        job_type="scanner-failure",
        payload=payload,
        owner_user_id="owner-1",
    )

    persisted = manager.get_job(int(created["id"]))

    assert persisted["payload"] == payload
