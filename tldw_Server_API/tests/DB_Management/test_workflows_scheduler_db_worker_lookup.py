"""Unit tests for WorkflowsSchedulerDB.lookup_for_worker SQLite/PostgreSQL reuse."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.DB_Management.backends import factory as backend_factory
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.Workflows_Scheduler_DB import WorkflowsSchedulerDB

pytestmark = pytest.mark.unit


def test_lookup_for_worker_missing_sqlite_does_not_create_files_or_registry_entries(tmp_path, monkeypatch):
    missing_dir = tmp_path / "deleted-user-dir"
    missing_db = missing_dir / "workflows_scheduler.db"
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", str(missing_db))
    monkeypatch.delenv("WORKFLOWS_SCHEDULER_DATABASE_URL", raising=False)
    before_registry = len(backend_factory._sqlite_backend_registry)

    assert WorkflowsSchedulerDB.lookup_for_worker(999999, "sched-missing") is None
    assert not missing_dir.exists()
    assert not missing_db.exists()
    assert len(backend_factory._sqlite_backend_registry) == before_registry


def test_lookup_for_worker_pg_pool_init_failure_does_not_double_init_in_finally(monkeypatch):
    pool_calls = 0

    class FailingPGBackend:
        def __init__(self, cfg: DatabaseConfig):
            self.config = cfg
            self._pool = None

        def get_pool(self):
            nonlocal pool_calls
            pool_calls += 1
            raise RuntimeError("pool init failed")

        def transaction(self):
            self.get_pool()
            raise AssertionError("unreachable")

    monkeypatch.delenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", raising=False)
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_DATABASE_URL", "postgresql://user:pass@localhost:5432/nonexistent")
    monkeypatch.setattr(WorkflowsSchedulerDB, "_shared_postgres_db_for_worker", classmethod(lambda cls, cfg: None))
    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.Workflows_Scheduler_DB.DatabaseBackendFactory.create_backend",
        lambda cfg: FailingPGBackend(cfg),
    )

    with pytest.raises(RuntimeError, match="pool init failed"):
        WorkflowsSchedulerDB.lookup_for_worker(1, "sched-pg")
    assert pool_calls == 1


def test_lookup_for_worker_reuses_shared_pg_scheduler_pool_when_matching_and_open(monkeypatch):
    dsn = "postgresql://user:pass@localhost:5432/shared_sched"
    monkeypatch.delenv("WORKFLOWS_SCHEDULER_SQLITE_PATH", raising=False)
    monkeypatch.setenv("WORKFLOWS_SCHEDULER_DATABASE_URL", dsn)
    cfg = WorkflowsSchedulerDB.resolve_config(1)
    assert cfg.backend_type == BackendType.POSTGRESQL

    fake_pool = SimpleNamespace(closed=False)
    shared_db = WorkflowsSchedulerDB.__new__(WorkflowsSchedulerDB)
    shared_db.backend = SimpleNamespace(config=cfg, _pool=fake_pool)
    sentinel = SimpleNamespace(id="sched-shared")
    shared_lookups: list[str] = []
    shared_db.get_schedule = lambda sid: (shared_lookups.append(sid) or sentinel)  # type: ignore[method-assign]  # unit test double

    created: list[DatabaseConfig] = []

    def fail_create(c: DatabaseConfig):
        created.append(c)
        raise RuntimeError("should not create backend when shared PG pool is open and matching")

    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.Workflows_Scheduler_DB.DatabaseBackendFactory.create_backend",
        fail_create,
    )
    WorkflowsSchedulerDB.register_shared_postgres_db(shared_db)
    try:
        assert WorkflowsSchedulerDB.lookup_for_worker(1, "sched-shared") is sentinel
        assert shared_lookups == ["sched-shared"]
        assert created == []

        # Closed shared pool must fall back to creating a fresh backend instead of reusing closed pool
        fake_pool.closed = True
        with pytest.raises(RuntimeError, match="should not create backend"):
            WorkflowsSchedulerDB.lookup_for_worker(1, "sched-shared")
        assert len(created) == 1

        # Mismatched target DSN must not reuse the shared pool either
        fake_pool.closed = False
        monkeypatch.setenv("WORKFLOWS_SCHEDULER_DATABASE_URL", "postgresql://user:pass@localhost:5432/other_db")
        with pytest.raises(RuntimeError, match="should not create backend"):
            WorkflowsSchedulerDB.lookup_for_worker(1, "sched-shared")
        assert len(created) == 2
    finally:
        WorkflowsSchedulerDB.unregister_shared_postgres_db(shared_db)
