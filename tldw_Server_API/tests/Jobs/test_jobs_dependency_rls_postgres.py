"""Dependency behavior under the PostgreSQL role provisioned by the Jobs installer."""

import os
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.pg_migrations import ensure_jobs_rls_policies_pg, ensure_jobs_tables_pg

psycopg = pytest.importorskip("psycopg")
pytestmark = [pytest.mark.integration, pytest.mark.pg_jobs]


@pytest.fixture
def installed_manager(jobs_pg_dsn, monkeypatch):
    role = f"jobs_dependency_{uuid4().hex[:12]}"
    monkeypatch.setenv("JOBS_PG_RLS_ENABLE", "true")
    monkeypatch.setenv("JOBS_PG_RLS_ROLE", role)
    try:
        ensure_jobs_tables_pg(jobs_pg_dsn)
        monkeypatch.setenv("JOBS_PG_SKIP_SCHEMA_INIT", "true")
        manager = JobManager(backend="postgres", db_url=jobs_pg_dsn)
        with manager._connect() as conn, manager._pg_cursor(conn) as cur:
            cur.execute("SELECT rolname, rolsuper, rolbypassrls FROM pg_roles WHERE rolname = current_user")
            assert cur.fetchone() == {"rolname": role, "rolsuper": False, "rolbypassrls": False}
        yield manager
    finally:
        with psycopg.connect(jobs_pg_dsn, autocommit=True) as conn:
            identifier = psycopg.sql.Identifier(role)
            conn.execute(psycopg.sql.SQL("DROP OWNED BY {}").format(identifier))
            conn.execute(psycopg.sql.SQL("DROP ROLE {}").format(identifier))


def _scope(manager, *, owner="one", domain="collection", admin=False):
    return manager.scoped_rls_context(is_admin=admin, owner_user_id=owner, domain_allowlist=domain)


def _job(manager, kind, *, owner="one", domain="collection"):
    return manager.create_job(domain=domain, queue="default", job_type=kind, owner_user_id=owner, payload={})


def _edges(manager, child):
    with manager._connect() as conn, manager._pg_cursor(conn) as cur:
        cur.execute(
            "SELECT depends_on_job_uuid, depends_on_terminal_status FROM job_dependencies WHERE job_uuid=%s",
            (child["uuid"],),
        )
        return [(row["depends_on_job_uuid"], row["depends_on_terminal_status"]) for row in cur.fetchall()]


def test_dependency_grant_waits_for_successful_policy_install(installed_manager, jobs_pg_dsn, monkeypatch):
    role = os.environ["JOBS_PG_RLS_ROLE"]
    execute = psycopg.Cursor.execute

    def fail_policy_creation(cursor, query, *args, **kwargs):
        if isinstance(query, psycopg.sql.Composable) and "CREATE POLICY job_dependencies_modify" in query.as_string():
            raise RuntimeError("interrupted dependency policy installation")
        return execute(cursor, query, *args, **kwargs)

    with psycopg.connect(jobs_pg_dsn, autocommit=True) as conn:
        conn.execute(psycopg.sql.SQL("REVOKE INSERT ON job_dependencies FROM {}").format(psycopg.sql.Identifier(role)))
        policies = "SELECT oid FROM pg_policy WHERE polrelid='job_dependencies'::regclass ORDER BY oid"
        previous = conn.execute(policies).fetchall()
        assert len(previous) == 2
        with monkeypatch.context() as patch:
            patch.setattr(psycopg.Cursor, "execute", fail_policy_creation)
            ensure_jobs_rls_policies_pg(jobs_pg_dsn, _connection=conn)
        assert conn.execute(policies).fetchall() == previous
        assert not conn.execute("SELECT has_table_privilege(%s, 'job_dependencies', 'INSERT')", (role,)).fetchone()[0]


def test_scoped_dependency_survives_reinstall_and_blocks_claim(installed_manager, jobs_pg_dsn):
    manager = installed_manager
    with _scope(manager):
        child, parent = _job(manager, "child"), _job(manager, "parent")
        assert manager.add_job_dependency(child["uuid"], parent["uuid"])
        assert _edges(manager, child) == [(parent["uuid"], None)]
    ensure_jobs_tables_pg(jobs_pg_dsn)
    with _scope(manager, domain=None):
        assert not manager.add_job_dependency(child["uuid"], parent["uuid"])
        assert _edges(manager, child) == [(parent["uuid"], None)]
        assert (
            manager.acquire_next_job(
                domain="collection", queue="default", job_type="child", worker_id="worker", lease_seconds=30
            )
            is None
        )
        second = _job(manager, "child")
        assert manager.add_job_dependency(second["uuid"], parent["uuid"])
    with _scope(manager, owner=None, domain=None, admin=True):
        assert _edges(manager, child) == [(parent["uuid"], None)]
    for owner, domain in ((None, None), ("two", "collection"), ("one", "other")):
        with _scope(manager, owner=owner, domain=domain):
            assert _edges(manager, child) == []
            with manager._connect() as conn, manager._pg_cursor(conn) as cur:
                cur.execute("DELETE FROM job_dependencies WHERE job_uuid=%s", (child["uuid"],))
                assert cur.rowcount == 0
            with pytest.raises(ValueError, match="Both jobs must exist"):
                manager.add_job_dependency(child["uuid"], parent["uuid"])
    with _scope(manager):
        assert _edges(manager, child) == [(parent["uuid"], None)]


def test_dependency_write_requires_matching_endpoints(installed_manager):
    manager = installed_manager
    with _scope(manager, admin=True):
        child = _job(manager, "child")
        parent = _job(manager, "parent")
        others = [_job(manager, "parent", owner="two"), _job(manager, "parent", domain="other")]
        for other in others:
            with pytest.raises(ValueError, match="Dependencies must share"):
                manager.add_job_dependency(child["uuid"], other["uuid"])
    with _scope(manager, domain="collection,other"):
        assert manager.add_job_dependency(child["uuid"], parent["uuid"])
        for other in others:
            with manager._connect() as conn, manager._pg_cursor(conn) as cur:
                with pytest.raises(psycopg.errors.InsufficientPrivilege), conn.transaction():
                    cur.execute(
                        "INSERT INTO job_dependencies(job_uuid,depends_on_job_uuid) VALUES(%s,%s)",
                        (child["uuid"], other["uuid"]),
                    )
                with pytest.raises(psycopg.errors.InsufficientPrivilege), conn.transaction():
                    cur.execute(
                        "UPDATE job_dependencies SET depends_on_job_uuid=%s WHERE job_uuid=%s",
                        (other["uuid"], child["uuid"]),
                    )
                with pytest.raises(psycopg.errors.InsufficientPrivilege), conn.transaction():
                    cur.execute(
                        "UPDATE job_dependencies SET job_uuid=%s WHERE job_uuid=%s", (other["uuid"], child["uuid"])
                    )
        assert _edges(manager, child) == [(parent["uuid"], None)]


def test_pruned_failed_prerequisite_remains_visible_to_its_child_owner(installed_manager, jobs_pg_dsn):
    manager = installed_manager
    with _scope(manager):
        child, parent = _job(manager, "child"), _job(manager, "parent")
        assert manager.add_job_dependency(child["uuid"], parent["uuid"])
        with psycopg.connect(jobs_pg_dsn) as conn:
            conn.execute(
                "UPDATE jobs SET status='failed', completed_at=now() - interval '3 days' WHERE id=%s", (parent["id"],)
            )
        assert manager.prune_jobs(domain="collection", statuses=["failed"], older_than_days=1) == 1
        assert manager.get_job(parent["id"]) is None
        assert _edges(manager, child) == [(parent["uuid"], "failed")]
        assert (
            manager.acquire_next_job(
                domain="collection", queue="default", job_type="child", worker_id="worker", lease_seconds=30
            )
            is None
        )
        assert manager.get_job(child["id"])["cancellation_reason"] == "dependency_failed"
