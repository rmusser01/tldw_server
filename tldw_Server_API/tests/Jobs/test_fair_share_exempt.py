import sqlite3

import pytest

from tldw_Server_API.app.core.Jobs.manager import JobManager

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]
USE_SHARED_JOBS_POSTGRES = True


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.pg_jobs)])
def jobs(request, tmp_path, monkeypatch) -> JobManager:
    if request.param == "postgres":
        return JobManager(backend="postgres", db_url=request.getfixturevalue("jobs_pg_dsn"))
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    return JobManager(db_path=tmp_path / "jobs.db")


@pytest.mark.unit
def test_fair_share_exempt_skips_the_limit_but_keeps_the_priority_adjustment(jobs, monkeypatch):
    monkeypatch.setenv("JOBS_MAX_PER_USER", "1")
    first = jobs.create_job(domain="audio", queue="default", job_type="audio_convert", payload={}, owner_user_id="7")

    for other in ({}, {"quota_exempt": True}):  # the quota exemption does not lift this limit
        with pytest.raises(ValueError, match="maximum concurrent job limit"):
            jobs.create_job(
                domain="audio", queue="default", job_type="audio_convert", payload={}, owner_user_id="7", **other
            )

    exempt = jobs.create_job(
        domain="audio", queue="default", job_type="audio_transcribe", payload={},
        owner_user_id="7", priority=5, fair_share_exempt=True,
    )
    # Fair-share lowered the first job's priority below the requested 5; an exempt create gets the same adjustment.
    assert int(first["priority"]) < 5
    assert int(exempt["priority"]) == int(first["priority"])


@pytest.mark.unit
@pytest.mark.parametrize(
    ("quota", "refusal"),
    [("JOBS_QUOTA_SUBMITS_PER_MIN_AUDIO", "submits per minute"), ("JOBS_QUOTA_MAX_QUEUED_AUDIO", "max queued")],
)
def test_quota_exempt_skips_the_submit_quotas(jobs, monkeypatch, quota, refusal):
    monkeypatch.setenv(quota, "1")
    jobs.create_job(domain="audio", queue="default", job_type="audio_convert", payload={}, owner_user_id="7")

    for other in ({}, {"fair_share_exempt": True}):  # the fair-share exemption does not lift this quota
        with pytest.raises(ValueError, match=refusal):
            jobs.create_job(
                domain="audio", queue="default", job_type="audio_convert", payload={}, owner_user_id="7", **other
            )

    exempt = jobs.create_job(
        domain="audio", queue="default", job_type="audio_transcribe", payload={}, owner_user_id="7", quota_exempt=True,
    )
    assert exempt["status"] == "queued"


# Four producers pass the owner as an int (the reminders, reading-digest and scheduled-task schedulers and the
# scheduled-task automation service). On PostgreSQL an int owner made the quota SQL fail ("text = smallint") and the
# per-user count raise inside a swallowed error, so neither limit held.
@pytest.mark.unit
@pytest.mark.parametrize(
    ("quota", "refusal"),
    [("JOBS_QUOTA_SUBMITS_PER_MIN_AUDIO", "submits per minute"), ("JOBS_QUOTA_MAX_QUEUED_AUDIO", "max queued")],
)
def test_an_int_owner_is_admitted_and_counted_by_the_submit_quotas(jobs, monkeypatch, quota, refusal):
    monkeypatch.setenv(quota, "1")
    first = jobs.create_job(domain="audio", queue="default", job_type="audio_convert", payload={}, owner_user_id=7)
    assert (first["status"], first["owner_user_id"]) == ("queued", "7")

    with pytest.raises(ValueError, match=refusal):  # the int and the string are one owner
        jobs.create_job(domain="audio", queue="default", job_type="audio_convert", payload={}, owner_user_id="7")


@pytest.mark.unit
@pytest.mark.parametrize("admin", [False, True], ids=["plain", "admin-rls-context"])
def test_the_per_user_limit_counts_an_int_owners_active_jobs(jobs, monkeypatch, admin):
    monkeypatch.setenv("JOBS_MAX_PER_USER", "1")
    with JobManager.scoped_rls_context(is_admin=admin, domain_allowlist=None, owner_user_id=None):
        jobs.create_job(domain="audio", queue="default", job_type="audio_convert", payload={}, owner_user_id=7)
        with pytest.raises(ValueError, match="maximum concurrent job limit"):
            jobs.create_job(domain="audio", queue="default", job_type="audio_convert", payload={}, owner_user_id=7)


@pytest.mark.unit
def test_an_int_owner_is_stored_as_text_on_sqlite(tmp_path, monkeypatch):
    # A guard, not a proof: the column is TEXT, so SQLite's affinity stored '7' before the change too.
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    JobManager(db_path=tmp_path / "jobs.db").create_job(
        domain="audio", queue="default", job_type="audio_convert", payload={}, owner_user_id=7,
    )
    with sqlite3.connect(tmp_path / "jobs.db") as conn:
        assert conn.execute("SELECT typeof(owner_user_id), owner_user_id FROM jobs").fetchone() == ("text", "7")
