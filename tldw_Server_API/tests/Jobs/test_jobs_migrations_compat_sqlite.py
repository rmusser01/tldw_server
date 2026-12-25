import sqlite3
from contextlib import closing

import pytest

from tldw_Server_API.app.core.Jobs.migrations import ensure_jobs_tables


def test_sqlite_schema_additional_tables_and_indexes(tmp_path):


    db_path = ensure_jobs_tables(tmp_path / "jobs_mig2.db")
    conn = sqlite3.connect(db_path)
    try:
        # Core auxiliary tables exist
        def has_table(name: str) -> bool:
            row = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()
            return bool(row)

        assert has_table("job_events")
        assert has_table("job_queue_controls")
        assert has_table("job_attachments")
        assert has_table("job_sla_policies")

        # Hot-path index for queued vs scheduled scans present
        idxs = [r[1] for r in conn.execute("PRAGMA index_list('jobs')").fetchall()]
        assert any("idx_jobs_status_available_at" in x for x in idxs)
        assert {"idx_jobs_idempotent_owner", "idx_jobs_idempotent_system"} <= set(idxs)
        assert "idx_jobs_idempotent" not in idxs
        columns = {
            row[1]: (row[3], row[4])
            for row in conn.execute("PRAGMA table_info(jobs)").fetchall()
        }
        assert columns["expired_lease_policy"] == (1, "'consume_retry'")
        assert columns["quarantine_threshold"] == (0, None)
        assert columns["no_attempt_recovery_fingerprint"] == (0, None)
        ensure_jobs_tables(db_path)
        assert has_table("job_events")
        assert has_table("job_queue_controls")
    finally:
        conn.close()


@pytest.mark.parametrize("shadow", [
    "CREATE INDEX idx_jobs_idempotent_system ON other(id)",
    "CREATE UNIQUE INDEX idx_jobs_idempotent_system ON jobs(uuid) WHERE owner_user_id IS NULL",
])
def test_idempotency_upgrade_retains_legacy_index_after_name_collision(tmp_path, shadow):
    """An incomplete replacement must roll back both the new index and the retirement."""
    path = ensure_jobs_tables(tmp_path / "jobs.db")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("DROP INDEX idx_jobs_idempotent_owner")
        conn.execute("DROP INDEX idx_jobs_idempotent_system")
        conn.execute("CREATE UNIQUE INDEX idx_jobs_idempotent ON jobs(domain,queue,job_type,idempotency_key)")
        conn.execute("CREATE TABLE other(id INTEGER)")
        conn.execute(shadow)

    with pytest.raises(RuntimeError, match="idx_jobs_idempotent_system"):
        ensure_jobs_tables(path)

    with closing(sqlite3.connect(path)) as conn, conn:
        names = {row[0] for row in conn.execute("SELECT name FROM sqlite_schema WHERE type='index'")}
        assert {"idx_jobs_idempotent", "idx_jobs_idempotent_system"} <= names
        assert "idx_jobs_idempotent_owner" not in names
        conn.execute("DROP INDEX idx_jobs_idempotent_system")
    ensure_jobs_tables(path)
    with closing(sqlite3.connect(path)) as conn:
        names = {row[1] for row in conn.execute("PRAGMA index_list(jobs)")}
        assert {"idx_jobs_idempotent_owner", "idx_jobs_idempotent_system"} <= names
        assert "idx_jobs_idempotent" not in names
