"""PostgreSQL Jobs schema installation happens once per process and database (TASK-18657)."""

from __future__ import annotations

import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import pytest

from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.pg_migrations import ensure_jobs_tables_pg

psycopg = pytest.importorskip("psycopg")
from psycopg import sql  # noqa: E402
from psycopg.conninfo import conninfo_to_dict, make_conninfo  # noqa: E402

pytestmark = pytest.mark.pg_jobs


@pytest.fixture
def _pg_jobs_db_url(pg_temp_db, monkeypatch):
    """Leave the per-test database unprovisioned so each test drives installation itself."""
    monkeypatch.setenv("JOBS_DB_URL", pg_temp_db["dsn"])
    monkeypatch.setenv("JOBS_PG_SKIP_SCHEMA_INIT", "false")


@pytest.fixture
def dsn(pg_temp_db) -> str:
    """URL of the empty per-test database."""
    return str(pg_temp_db["dsn"])


@pytest.fixture
def ddl(dsn) -> Iterator[list[str]]:
    """Commands PostgreSQL itself reports as DDL, collected by an event trigger."""
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute("CREATE SCHEMA probe")
        admin.execute("CREATE TABLE probe.ddl (tag TEXT)")
        admin.execute(
            "CREATE FUNCTION probe.record() RETURNS event_trigger LANGUAGE plpgsql AS "
            "$$ BEGIN INSERT INTO probe.ddl VALUES (tg_tag); END $$"
        )
        admin.execute("CREATE EVENT TRIGGER probe_ddl ON ddl_command_start EXECUTE FUNCTION probe.record()")

        def drain() -> list[str]:
            return [tag for (tag,) in admin.execute("DELETE FROM probe.ddl RETURNING tag").fetchall()]

        yield drain


def _manager(dsn: str) -> JobManager:
    return JobManager(backend="postgres", db_url=dsn)


def _enqueue(manager: JobManager) -> dict:
    return manager.create_job(
        domain="schema-once", queue="default", job_type="probe", payload={}, owner_user_id="owner"
    )


def test_read_then_update_does_not_deadlock_with_manager_construction(dsn):
    """A caller that read jobs can still update it while another caller builds a manager."""
    job = _enqueue(_manager(dsn))
    read = "SELECT status FROM jobs WHERE id=%s"
    with (
        ThreadPoolExecutor(max_workers=1) as pool,
        psycopg.connect(dsn) as worker,
        psycopg.connect(dsn, autocommit=True) as observer,
    ):
        worker.execute(read, (job["id"],))
        construction = pool.submit(_manager, dsn)
        # Repeated DDL takes SHARE on jobs (CREATE INDEX IF NOT EXISTS) and then waits in the
        # same transaction for ACCESS EXCLUSIVE behind the read. An update started at that
        # moment waits for the SHARE lock, so PostgreSQL has to kill one of the two sessions.
        deadline = time.monotonic() + 30
        while not construction.done() and time.monotonic() < deadline:
            blocked = observer.execute(
                "SELECT bool_or(granted) FROM pg_locks WHERE relation='jobs'::regclass AND pid <> %s "
                "GROUP BY pid HAVING NOT bool_and(granted)",
                (worker.info.backend_pid,),
            ).fetchone()
            if blocked and blocked[0]:
                break
            if blocked:  # An earlier statement: let it pass and read again.
                worker.rollback()
                worker.execute(read, (job["id"],))
            time.sleep(0.002)
        finished_during_read = construction.done()
        worker.execute("UPDATE jobs SET status='failed' WHERE id=%s", (job["id"],))
        worker.commit()
        construction.result(timeout=30)
    assert finished_during_read


def test_second_manager_issues_no_ddl(dsn, ddl):
    _manager(dsn)
    assert "CREATE TABLE" in ddl()
    _manager(dsn)
    assert ddl() == []


def test_threads_starting_together_install_once(dsn, ddl):
    """Only one of several threads installs; the others see its result under the advisory lock."""
    _manager(dsn)
    single_install = len(ddl())
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute("DROP SCHEMA public CASCADE")
        admin.execute("CREATE SCHEMA public")
        ddl()
        admin.execute("SELECT pg_advisory_lock(hashtextextended('tldw.jobs.schema_startup', 0))")
        with ThreadPoolExecutor(max_workers=4) as pool:
            started = [pool.submit(_manager, dsn) for _ in range(4)]
            deadline = time.monotonic() + 15
            waiting = 0
            while waiting < 4 and time.monotonic() < deadline:
                waiting = admin.execute(
                    "SELECT COUNT(*) FROM pg_stat_activity WHERE datname=current_database() "
                    "AND query LIKE 'SELECT pg_try_advisory_lock(%'"
                ).fetchone()[0]
                time.sleep(0.01)
            admin.execute("SELECT pg_advisory_unlock(hashtextextended('tldw.jobs.schema_startup', 0))")
            for result in started:
                result.result(timeout=30)
    assert waiting == 4
    assert len(ddl()) == single_install


def test_explicit_install_always_runs(dsn, ddl):
    """Operators and migrations that call the installer directly still get a full run."""
    _manager(dsn)
    ddl()
    ensure_jobs_tables_pg(dsn)
    assert "CREATE TABLE" in ddl()


def test_failed_explicit_install_is_retried_by_the_next_manager(dsn, ddl):
    """A failure after an earlier success must not leave the earlier success trusted."""
    _manager(dsn)
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute("DROP INDEX idx_jobs_archive_lookup_id")
        admin.execute("CREATE TABLE name_conflict (id INTEGER)")
        admin.execute("CREATE INDEX idx_jobs_archive_lookup_id ON name_conflict(id)")
        with pytest.raises(RuntimeError, match="belongs to another table"):
            ensure_jobs_tables_pg(dsn)
        admin.execute("DROP TABLE name_conflict")
        _manager(dsn)
        assert admin.execute("SELECT to_regclass('idx_jobs_archive_lookup_id')").fetchone()[0] is not None


def test_failed_optional_columns_are_retried_by_the_next_manager(dsn, ddl):
    """The installer tolerates this failure, but it has not finished the schema."""
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute(
            "CREATE FUNCTION probe.refuse() RETURNS event_trigger LANGUAGE plpgsql AS $$ BEGIN "
            "IF current_query() LIKE '%ADD COLUMN IF NOT EXISTS failure_streak_code%' "
            "THEN RAISE EXCEPTION 'refused'; END IF; END $$"
        )
        admin.execute("CREATE EVENT TRIGGER probe_refuse ON ddl_command_start EXECUTE FUNCTION probe.refuse()")
        _manager(dsn)
        admin.execute("DROP EVENT TRIGGER probe_refuse")
        ddl()
        _manager(dsn)
        assert "ALTER TABLE" in ddl()
        _manager(dsn)
        assert ddl() == []


def _reported(manager: JobManager) -> tuple[bool, str | None]:
    readiness = manager.get_slides_generation_readiness()
    return readiness["ready"], readiness["diagnostic_code"]


def test_slides_rows_are_audited_again_without_ddl(dsn, ddl):
    """Managers report legacy rows, and their repair, without touching the jobs schema."""
    _manager(dsn)
    legacy = "ambiguous_generation_legacy_row"
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute(
            "INSERT INTO jobs(uuid,domain,queue,job_type,status) "
            "VALUES ('legacy','slides','default','presentation.generate','completed')"
        )
        admin.execute(
            "UPDATE slides_standalone_reconciliation SET diagnostic_code=%s, diagnostic_count=1, "
            "diagnostic_at=NOW()",
            (legacy,),
        )
        ddl()
        assert _reported(_manager(dsn)) == (False, legacy)
        admin.execute("DELETE FROM jobs")
        assert _reported(_manager(dsn)) == (True, None)
    assert ddl() == []


def test_repaired_duplicate_archive_uuids_get_their_index(dsn, ddl):
    """The unique index waits for the repair, so the next manager installs it."""
    with psycopg.connect(dsn, autocommit=True) as admin:
        _manager(dsn)
        admin.execute("DROP INDEX idx_jobs_archive_uuid_unique")
        for number in (1, 2):
            admin.execute(
                "INSERT INTO jobs_archive(id,uuid,domain,queue,job_type,status) "
                "VALUES (%s,'same','media','default','probe','completed')",
                (number,),
            )
        ensure_jobs_tables_pg(dsn)
        ddl()
        assert _reported(_manager(dsn)) == (False, "duplicate_archive_uuid")
        assert ddl() == []
        admin.execute("DELETE FROM jobs_archive WHERE id=2")
        assert _reported(_manager(dsn)) == (True, None)


@pytest.mark.parametrize("recreate", ["database", "schema"])
def test_database_recreated_under_the_same_url_is_installed_again(dsn, recreate):
    _enqueue(_manager(dsn))
    if recreate == "database":
        name = sql.Identifier(conninfo_to_dict(dsn)["dbname"])
        with psycopg.connect(make_conninfo(dsn, dbname="postgres"), autocommit=True) as admin:
            admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(name))
            admin.execute(sql.SQL("CREATE DATABASE {}").format(name))
    else:
        with psycopg.connect(dsn, autocommit=True) as admin:
            admin.execute("DROP SCHEMA public CASCADE")
            admin.execute("CREATE SCHEMA public")
    assert _enqueue(_manager(dsn))["status"] == "queued"


def test_enabling_rls_later_in_the_process_installs_it(dsn, monkeypatch):
    """The RLS settings decide what gets installed, so changing them needs another run."""
    monkeypatch.delenv("JOBS_PG_RLS_ENABLE", raising=False)
    _manager(dsn)
    monkeypatch.setenv("JOBS_PG_RLS_ENABLE", "true")
    _manager(dsn)
    with psycopg.connect(dsn) as conn:
        assert conn.execute("SELECT relforcerowsecurity FROM pg_class WHERE oid='jobs'::regclass").fetchone()[0]


def test_changing_the_rls_role_installs_again(dsn, ddl, monkeypatch):
    monkeypatch.delenv("JOBS_PG_RLS_ENABLE", raising=False)
    _manager(dsn)
    ddl()
    monkeypatch.setenv("JOBS_PG_RLS_ROLE", "jobs_schema_once_probe")
    _manager(dsn)
    assert ddl() != []


def test_skip_setting_still_installs_nothing(dsn, ddl, monkeypatch):
    monkeypatch.setenv("JOBS_PG_SKIP_SCHEMA_INIT", "true")
    _manager(dsn)
    assert ddl() == []
