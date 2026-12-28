"""Jobs vector attempt migrations and worker presence under real tenant policies."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.operations.resource import ResourceAdmissionStore
from tldw_Server_API.app.core.Jobs.operations.vector_capabilities import (
    register_vector_worker,
    vector_worker_available,
    withdraw_vector_worker,
)
from tldw_Server_API.app.core.workspace_vector_contract import vector_queue
from tldw_Server_API.tests.Jobs.workspace_vector_helpers import (
    DEPLOYMENT,
    acquire,
    admit,
    enable_vector_jobs,
)
from tldw_Server_API.tests.Jobs.workspace_vector_helpers import vector_manager as vector_manager

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]
USE_SHARED_JOBS_POSTGRES = True
pytestmark = pytest.mark.integration
QUEUE = vector_queue("default")


@contextmanager
def transaction(
    manager: JobManager, *, admin: bool = True, owner: str | None = None, domain: str = "media_ingest"
) -> Iterator[ResourceAdmissionStore]:
    """Use the same transaction and role context as worker and tenant calls."""
    with manager.scoped_rls_context(is_admin=admin, owner_user_id=owner, domain_allowlist=domain):
        with manager._vector_store() as store:
            yield store


def insert_pointer(store: ResourceAdmissionStore, owner: str, job: str) -> None:
    """Model a recovery lease without requiring live or archived Jobs rows."""
    store.execute(
        "INSERT INTO workspace_vector_attempts "  # nosec B608 - only backend placeholders are joined.
        "(owner_user_id, workspace_id, source_id, media_uuid, binding_revision, settings_json, "
        "settings_fingerprint, job_uuid, queue, authority_uuid, resource_generation, media_generation, "
        "status, phase, removed_at, updated_at) VALUES ("
        + ",".join([store.marker] * 12)
        + ", 'processing', 'reconciling', NULL, CURRENT_TIMESTAMP)",
        (owner, "workspace", "source", str(uuid4()), "a" * 64, "{}", "b" * 64, job,
         QUEUE, str(uuid4()), 2**33, 2**34),
    )


def test_current_pointer_identity(vector_manager: JobManager) -> None:
    """Current source identity survives pruning and is unique in both directions."""
    job = str(uuid4())
    with transaction(vector_manager) as store:
        insert_pointer(store, "1", job)
        insert_pointer(store, "2", str(uuid4()))
        error: type[Exception] = sqlite3.IntegrityError
        if store.postgres:
            import psycopg

            error = psycopg.IntegrityError
    for owner, duplicate in (("1", str(uuid4())), ("3", job)):
        with pytest.raises(error), transaction(vector_manager) as store:
            insert_pointer(store, owner, duplicate)
    with pytest.raises(error), transaction(vector_manager) as store:
        store.execute("UPDATE workspace_vector_attempts SET phase='invalid'")
    with transaction(vector_manager) as store:
        assert store.execute("SELECT count(*) AS n FROM workspace_vector_attempts").fetchone()["n"] == 2


def test_epoch_backfill_survives_pointer_loss(vector_manager: JobManager) -> None:
    """Seed pre-upgrade attempts, repeat migration and retain immutable first-use evidence."""
    from tldw_Server_API.app.core.Jobs.migrations import ensure_jobs_tables
    from tldw_Server_API.app.core.Jobs.pg_migrations import ensure_jobs_tables_pg

    def migrate() -> None:
        if vector_manager.backend == "postgres":
            ensure_jobs_tables_pg(vector_manager.db_url)
        else:
            ensure_jobs_tables(vector_manager.db_path)

    with transaction(vector_manager) as store:
        for owner in ("1", "2"):
            insert_pointer(store, owner, str(uuid4()))
        store.execute("UPDATE workspace_vector_attempts SET phase='settled',status='completed' WHERE owner_user_id='1'")
    migrate()
    with transaction(vector_manager) as store:
        store.execute("DELETE FROM workspace_vector_attempts WHERE owner_user_id='1'")
    migrate()
    with transaction(vector_manager) as store:
        rows = store.execute("SELECT * FROM workspace_vector_epochs ORDER BY owner_user_id").fetchall()
        assert [dict(row) for row in rows] == [
            {"owner_user_id": owner, "workspace_id": "workspace", "source_id": "source"} for owner in ("1", "2")
        ]
        error: type[Exception] = sqlite3.IntegrityError
        if store.postgres:
            import psycopg

            error = psycopg.IntegrityError
    with pytest.raises(error), transaction(vector_manager) as store:
        store.execute("UPDATE workspace_vector_epochs SET source_id='new'")
    with pytest.raises(error), transaction(vector_manager) as store:
        store.execute("INSERT INTO workspace_vector_epochs VALUES ('1','workspace','source')")


@pytest.mark.pg_jobs
@pytest.mark.parametrize("vector_manager", ["postgres"], indirect=True)
def test_a_heartbeat_during_the_check_keeps_the_worker_available(vector_manager: JobManager) -> None:
    """A row committed after the statement began must not read as a future heartbeat."""
    with ThreadPoolExecutor(1) as pool, transaction(vector_manager) as store:

        def heartbeat() -> None:
            time.sleep(0.3)
            vector_manager.register_vector_worker(worker_id="indexer", queue=QUEUE, deployment_id=DEPLOYMENT)

        beat = pool.submit(heartbeat)
        row = store.execute(
            "SELECT jobs_vector_ready(%s,%s,NULL) AS ready FROM (SELECT pg_sleep(1.5) OFFSET 0) AS wait",
            (QUEUE, DEPLOYMENT),
        ).fetchone()
        beat.result()
        assert row["ready"]


def test_queue_readiness_requires_all_fresh_workers_compatible(vector_manager: JobManager) -> None:
    """A specific consumer match must not mask another incompatible consumer."""
    assert vector_manager.vector_worker_available(queue=QUEUE, deployment_id=DEPLOYMENT)
    with transaction(vector_manager) as store:
        def ready(worker: str | None = None) -> bool:
            return vector_worker_available(store, queue=QUEUE, deployment_id=DEPLOYMENT, worker_id=worker)

        assert ready("indexer")
        register_vector_worker(store, worker_id="indexer", queue=vector_queue("other"), deployment_id="e" * 64)
        assert ready() and ready("indexer") and not ready("other")
        assert not vector_worker_available(store, queue=QUEUE, deployment_id="e" * 64)
        for version, deployment in ((2, DEPLOYMENT), (1, "e" * 64)):
            register_vector_worker(store, worker_id="second", queue=QUEUE, deployment_id=deployment, version=version)
            assert not ready() and not ready("indexer")
        store.execute(
            "UPDATE workspace_vector_capabilities SET heartbeat_at=clock_timestamp()-interval '60 seconds' "
            "WHERE worker_id='second'" if store.postgres else
            "UPDATE workspace_vector_capabilities SET heartbeat_at=datetime('now','-60 seconds') "
            "WHERE worker_id='second'"
        )
        assert ready() and not ready("second")
        register_vector_worker(store, worker_id="second", queue=QUEUE, deployment_id=DEPLOYMENT)
        assert ready("second")
        withdraw_vector_worker(store, worker_id="second", queue=QUEUE)
        assert ready() and not ready("second")
        withdraw_vector_worker(store, worker_id="indexer", queue=QUEUE)
        assert not ready()
        assert vector_worker_available(store, queue=vector_queue("other"), deployment_id="e" * 64)
        for bad in ("default", "workspace-vector-v1-", QUEUE + " "):
            with pytest.raises(ValueError):
                register_vector_worker(store, worker_id="a", queue=bad, deployment_id=DEPLOYMENT)
            assert not vector_worker_available(store, queue=bad, deployment_id=DEPLOYMENT)


@pytest.mark.pg_jobs
def test_restricted_jobs_capabilities_and_pointers(jobs_pg_dsn: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Owners see readiness, never worker records, foreign attempts or writes to the registry."""
    import psycopg

    from tldw_Server_API.app.core.Jobs.pg_migrations import ensure_jobs_rls_policies_pg
    from tldw_Server_API.tests.Jobs.test_jobs_rls_postgres import _dsn_or_skip

    monkeypatch.setenv("JOBS_ENFORCE_LEASE_ACK", "true")
    monkeypatch.delenv("JOBS_DISABLE_LEASE_ENFORCEMENT", raising=False)
    _, restricted = _dsn_or_skip(monkeypatch)
    ensure_jobs_rls_policies_pg(jobs_pg_dsn)
    jobs = JobManager(backend="postgres", db_url=restricted)
    assert jobs.should_enforce_leases()
    with transaction(jobs) as store:
        assert not store.execute(
            "SELECT rolsuper OR rolbypassrls AS bypass FROM pg_roles WHERE rolname=current_user"
        ).fetchone()["bypass"]
        register_vector_worker(store, worker_id="indexer", queue=QUEUE, deployment_id=DEPLOYMENT)
        insert_pointer(store, "2", str(uuid4()))
        assert store.execute(
            "SELECT relrowsecurity AND relforcerowsecurity AS protected FROM pg_class "
            "WHERE oid=to_regclass('workspace_vector_epochs')"
        ).fetchone() == {"protected": True}
        store.execute("INSERT INTO workspace_vector_epochs VALUES ('2','workspace','source')")
    with transaction(jobs, admin=False, owner="1") as store:
        insert_pointer(store, "1", str(uuid4()))
        store.execute("INSERT INTO workspace_vector_epochs VALUES ('1','workspace','source')")
        assert [r["owner_user_id"] for r in store.execute("SELECT * FROM workspace_vector_epochs")] == ["1"]
        assert store.execute("DELETE FROM workspace_vector_epochs WHERE owner_user_id='2'").rowcount == 0
        assert [r["owner_user_id"] for r in store.execute("SELECT * FROM workspace_vector_attempts")] == ["1"]
        assert store.execute("DELETE FROM workspace_vector_attempts WHERE owner_user_id='2'").rowcount == 0
        assert not store.execute("SELECT * FROM workspace_vector_capabilities").fetchall()
        assert vector_worker_available(store, queue=QUEUE, deployment_id=DEPLOYMENT)
        assert not vector_worker_available(store, queue=QUEUE, deployment_id=DEPLOYMENT, worker_id="indexer")
        withdraw_vector_worker(store, worker_id="indexer", queue=QUEUE)
    with pytest.raises(psycopg.errors.InsufficientPrivilege), transaction(jobs, admin=False, owner="1") as store:
        register_vector_worker(store, worker_id="fake", queue=QUEUE, deployment_id=DEPLOYMENT)
    with pytest.raises(psycopg.errors.InsufficientPrivilege), transaction(jobs, admin=False, owner="1") as store:
        store.execute("UPDATE workspace_vector_attempts SET owner_user_id='3'")
    with pytest.raises(psycopg.errors.InsufficientPrivilege), transaction(jobs, admin=False, owner="1") as store:
        store.execute("INSERT INTO workspace_vector_epochs VALUES ('2','workspace','other')")
    for owner, domain in ((None, "media_ingest"), ("1", "claims")):
        with transaction(jobs, admin=False, owner=owner, domain=domain) as store:
            assert not vector_worker_available(store, queue=QUEUE, deployment_id=DEPLOYMENT)
            assert not store.execute("SELECT * FROM workspace_vector_attempts").fetchall()
            assert not store.execute("SELECT * FROM workspace_vector_epochs").fetchall()
    with transaction(jobs) as store:
        assert vector_worker_available(store, queue=QUEUE, deployment_id=DEPLOYMENT, worker_id="indexer")
        assert store.execute("DELETE FROM workspace_vector_epochs").rowcount == 2


@pytest.mark.pg_jobs
@pytest.mark.parametrize("rls", ["false", "true"])
def test_ordinary_database_owner_installs_schema_and_reads_readiness(
    pg_restricted_backend, monkeypatch: pytest.MonkeyPatch, rls: str
) -> None:
    """Jobs startup creates this schema with the feature off, so it cannot need a superuser."""
    from tldw_Server_API.app.core.Jobs.pg_migrations import ensure_jobs_tables_pg

    config = pg_restricted_backend.config
    dsn = (
        f"postgresql://{config.pg_user}:{config.pg_password}@{config.pg_host}:{config.pg_port}/{config.pg_database}"
    )
    monkeypatch.delenv("WORKSPACE_VECTOR_INDEX_ENABLED", raising=False)
    monkeypatch.setenv("JOBS_PG_RLS_ENABLE", rls)
    ensure_jobs_tables_pg(dsn)
    jobs = JobManager(backend="postgres", db_url=dsn)
    with transaction(jobs) as store:
        register_vector_worker(store, worker_id="indexer", queue=QUEUE, deployment_id=DEPLOYMENT)
    with transaction(jobs, admin=False, owner="1") as store:
        assert vector_worker_available(store, queue=QUEUE, deployment_id=DEPLOYMENT)
        # The lookup marker must not outlive the call and expose worker records.
        assert not store.execute("SELECT current_setting('app.vector_lookup', true) AS marker").fetchone()["marker"]
        rows = store.execute("SELECT * FROM workspace_vector_capabilities").fetchall()
        assert len(rows) == (0 if rls == "true" else 1)


@pytest.mark.pg_jobs
@pytest.mark.parametrize("definer", ["superuser", "ordinary"])
def test_owner_sees_only_the_worker_holding_its_live_lease(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, definer: str
) -> None:
    """An attempt runs as its owner, who may confirm that one worker and learn of no other."""
    from tldw_Server_API.app.core.Jobs.pg_migrations import ensure_jobs_rls_policies_pg, ensure_jobs_tables_pg
    from tldw_Server_API.tests.Jobs.test_jobs_rls_postgres import _dsn_or_skip

    enable_vector_jobs(monkeypatch)
    if definer == "superuser":
        admin_dsn = request.getfixturevalue("jobs_pg_dsn")
        _, dsn = _dsn_or_skip(monkeypatch)
        ensure_jobs_rls_policies_pg(admin_dsn)
    else:
        config = request.getfixturevalue("pg_restricted_backend").config
        dsn = (
            f"postgresql://{config.pg_user}:{config.pg_password}@{config.pg_host}:{config.pg_port}/{config.pg_database}"
        )
        monkeypatch.setenv("JOBS_PG_RLS_ENABLE", "true")
        ensure_jobs_tables_pg(dsn)
        ensure_jobs_rls_policies_pg(dsn)
    jobs = JobManager(backend="postgres", db_url=dsn)
    with jobs.scoped_rls_context(is_admin=True, owner_user_id=None, domain_allowlist="media_ingest"):
        for queue in (QUEUE, vector_queue("other")):
            for worker in ("indexer", "peer"):
                jobs.register_vector_worker(worker_id=worker, queue=queue, deployment_id=DEPLOYMENT)
        assert admit(jobs).kind == "created"
        attempt = acquire(jobs)

    def ready(owner: str = "1", worker: str = "indexer", queue: str = QUEUE, domain: str = "media_ingest") -> bool:
        with transaction(jobs, admin=False, owner=owner, domain=domain) as store:
            return vector_worker_available(store, queue=queue, deployment_id=DEPLOYMENT, worker_id=worker)

    assert ready()
    assert not ready(owner="2")
    assert not ready(worker="peer")
    assert not ready(queue=vector_queue("other"))
    assert not ready(domain="claims")
    with transaction(jobs) as store:
        store.execute("UPDATE jobs SET leased_until='2000-01-01' WHERE uuid=%s", (attempt.job_uuid,))
    assert not ready()
