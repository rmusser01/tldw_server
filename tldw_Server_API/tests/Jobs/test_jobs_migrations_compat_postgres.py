import pytest

psycopg = pytest.importorskip("psycopg")

from tldw_Server_API.app.core.Jobs.pg_migrations import ensure_jobs_tables_pg

pytestmark = [
    pytest.mark.pg_jobs,
]


def test_pg_schema_has_aux_tables_and_indexes(jobs_pg_dsn):


    ensure_jobs_tables_pg(jobs_pg_dsn)
    with psycopg.connect(jobs_pg_dsn) as conn:
        with conn.cursor() as cur:
            # Tables exist
            def table_exists(name: str) -> bool:
                cur.execute("SELECT to_regclass(%s)", (name,))
                return cur.fetchone()[0] is not None

            assert table_exists("jobs")
            assert table_exists("job_events")
            assert table_exists("job_queue_controls")
            assert table_exists("job_attachments")
            assert table_exists("job_sla_policies")
            assert table_exists("job_counters")

            # Indexes present
            cur.execute(
                "SELECT indexname FROM pg_indexes WHERE schemaname = current_schema() AND tablename = 'jobs'"
            )
            idxs = {r[0] for r in cur.fetchall()}
            assert "idx_jobs_status_available_at" in idxs
            assert {"idx_jobs_idempotent_owner", "idx_jobs_idempotent_system"} <= idxs  # nosec B101
            assert "idx_jobs_idempotent_unique" not in idxs  # nosec B101
            cur.execute(
                "SELECT column_name, is_nullable, column_default "
                "FROM information_schema.columns "
                "WHERE table_schema=current_schema() AND table_name='jobs' "
                "AND column_name IN ('expired_lease_policy', 'quarantine_threshold', "
                "'no_attempt_recovery_fingerprint')"
            )
            columns = {row[0]: row[1:] for row in cur.fetchall()}
            assert columns["expired_lease_policy"] == (
                "NO",
                "'consume_retry'::text",
            )
            assert columns["quarantine_threshold"] == ("YES", None)
            assert columns["no_attempt_recovery_fingerprint"] == ("YES", None)

    ensure_jobs_tables_pg(jobs_pg_dsn)
    with psycopg.connect(jobs_pg_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass('job_events')")
            assert cur.fetchone()[0] is not None


def test_pg_idempotency_migration_preserves_legacy_index_on_name_collision(jobs_pg_dsn):
    """A broken or foreign-named index must not discard the sole prior uniqueness guarantee."""
    with psycopg.connect(jobs_pg_dsn) as conn:
        conn.execute("DROP INDEX IF EXISTS idx_jobs_idempotent_owner")
        conn.execute("DROP INDEX IF EXISTS idx_jobs_idempotent_system")
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_idempotent_unique "
            "ON jobs(domain,queue,job_type,idempotency_key)"
        )
        conn.execute("CREATE TABLE unrelated_idempotency_fixture (id INTEGER)")
        conn.execute("CREATE INDEX idx_jobs_idempotent_system ON unrelated_idempotency_fixture(id)")

    with pytest.raises(RuntimeError):
        ensure_jobs_tables_pg(jobs_pg_dsn)

    with psycopg.connect(jobs_pg_dsn) as conn:
        rows = conn.execute(
            "SELECT indexname, tablename FROM pg_indexes WHERE schemaname=current_schema() "
            "AND indexname IN ('idx_jobs_idempotent_unique','idx_jobs_idempotent_owner','idx_jobs_idempotent_system')"
        ).fetchall()
        assert dict(rows) == {  # nosec B101
            "idx_jobs_idempotent_unique": "jobs",
            "idx_jobs_idempotent_system": "unrelated_idempotency_fixture",
        }
        conn.execute("DROP INDEX idx_jobs_idempotent_system")
    ensure_jobs_tables_pg(jobs_pg_dsn)


def test_pg_idempotency_upgrades_existing_scope_without_rewriting_jobs(jobs_pg_dsn):
    with psycopg.connect(jobs_pg_dsn) as conn:
        conn.execute("DROP INDEX IF EXISTS idx_jobs_idempotent_owner")
        conn.execute("DROP INDEX IF EXISTS idx_jobs_idempotent_system")
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_idempotent_unique "
            "ON jobs(domain,queue,job_type,idempotency_key)"
        )
        old = conn.execute(
            "INSERT INTO jobs(domain,queue,job_type,idempotency_key,owner_user_id,status,request_id) "
            "VALUES ('d','q','k','occupied','A','queued','original') RETURNING id"
        ).fetchone()[0]

    ensure_jobs_tables_pg(jobs_pg_dsn)
    ensure_jobs_tables_pg(jobs_pg_dsn)
    with psycopg.connect(jobs_pg_dsn) as conn:
        for owner in ("B", "", None):
            conn.execute(
                "INSERT INTO jobs(domain,queue,job_type,idempotency_key,owner_user_id,status) "
                "VALUES ('d','q','k','occupied',%s,'queued')",
                (owner,),
            )
        for owner in ("A", "B", "", None):
            with pytest.raises(psycopg.errors.UniqueViolation), conn.transaction():
                conn.execute(
                    "INSERT INTO jobs(domain,queue,job_type,idempotency_key,owner_user_id,status) "
                    "VALUES ('d','q','k','occupied',%s,'queued')",
                    (owner,),
                )
        assert conn.execute("SELECT request_id FROM jobs WHERE id=%s", (old,)).fetchone() == ("original",)  # nosec B101
