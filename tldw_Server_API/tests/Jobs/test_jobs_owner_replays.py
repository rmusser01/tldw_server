"""Owner, quota and legacy database contracts for ordinary Jobs admission."""
import pytest

from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.migrations import ensure_jobs_tables
from tldw_Server_API.app.core.Jobs.pg_migrations import ensure_jobs_tables_pg


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.pg_jobs)])
def manager(request, tmp_path):
    if request.param == "postgres":
        return JobManager(backend="postgres", db_url=request.getfixturevalue("jobs_pg_dsn"))
    return JobManager(tmp_path / "jobs.db", backend="sqlite")


def submit(manager, owner, key, label="original"):
    return manager.create_job(
        domain="chatbooks", queue="default", job_type="export", owner_user_id=owner,
        idempotency_key=key, payload={"label": label}, request_id=f"request-{label}", trace_id=f"trace-{label}",
    )


def test_owned_and_system_rows_share_a_key_only_with_the_same_owner(manager):
    rows = [submit(manager, owner, "shared") for owner in ("21", "31", None, "")]
    assert len({row["uuid"] for row in rows}) == 4
    for owner, row in zip(("21", "31", None, ""), rows, strict=True):
        assert row["owner_user_id"] == owner
        retry = submit(manager, owner, "shared", "retry")
        assert (retry["id"], retry["uuid"], retry["request_id"], retry["trace_id"], retry["payload"]) == (
            row["id"], row["uuid"], "request-original", "trace-original", row["payload"],
        )
    assert submit(manager, None, None)["uuid"] != submit(manager, None, None)["uuid"]


@pytest.mark.parametrize("limit", ["JOBS_MAX_PER_USER", "JOBS_QUOTA_MAX_QUEUED", "JOBS_QUOTA_SUBMITS_PER_MIN"])
def test_only_the_owners_accepted_key_can_replay_at_quota(manager, monkeypatch, limit):
    monkeypatch.setenv(limit, "1")
    submit(manager, "31", "second")
    first = submit(manager, "21", "first")
    retry = submit(manager, "21", "first", "retry")
    assert (retry["uuid"], retry["request_id"], retry["trace_id"]) == (
        first["uuid"], "request-original", "trace-original",
    )
    with pytest.raises(ValueError, match="maximum concurrent|Quota exceeded"):
        submit(manager, "21", "second")
    assert len(manager.list_jobs(domain="chatbooks", owner_user_id="21")) == 1


def test_upgrade_preserves_existing_owner_and_system_jobs(manager):
    # Install the previous global index on a populated database, then run the real migrator twice.
    first = submit(manager, "21", "legacy")
    system = submit(manager, None, "system")
    conn = manager._connect()
    try:
        legacy_index = "idx_jobs_idempotent_unique" if manager.backend == "postgres" else "idx_jobs_idempotent"
        with conn:
            conn.execute("DROP INDEX IF EXISTS idx_jobs_idempotent_owner")
            conn.execute("DROP INDEX IF EXISTS idx_jobs_idempotent_system")
            conn.execute(f"DROP INDEX IF EXISTS {legacy_index}")
            conn.execute(f"CREATE UNIQUE INDEX {legacy_index} ON jobs(domain,queue,job_type,idempotency_key)")
    finally:
        conn.close()
    for _ in range(2):
        if manager.backend == "postgres":
            ensure_jobs_tables_pg(manager.db_url)
        else:
            ensure_jobs_tables(manager.db_path)
    assert submit(manager, "21", "legacy", "retry")["uuid"] == first["uuid"]
    assert submit(manager, None, "system", "retry")["uuid"] == system["uuid"]
    other = submit(manager, "31", "legacy")
    assert other["uuid"] != first["uuid"]
