"""Single-statement schedule reads and atomic writes on both supported backends."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.Workflows_Scheduler_DB import WorkflowsSchedulerDB

pytestmark = pytest.mark.integration


@pytest.fixture
def sqlite_store(tmp_path: Path):
    config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "schedules.db"))
    backend = SQLiteBackend(config)
    try:
        yield WorkflowsSchedulerDB(backend=backend)
    finally:
        backend.get_pool().close_all()


@pytest.fixture(params=["sqlite", "postgres"])
def store(request: pytest.FixtureRequest) -> WorkflowsSchedulerDB:
    if request.param == "sqlite":
        return request.getfixturevalue("sqlite_store")
    return WorkflowsSchedulerDB(backend=request.getfixturevalue("pg_restricted_backend"))


def _seed(db: WorkflowsSchedulerDB, sid: str, owner: str = "1", tenant: str = "team", acp: bool = False) -> None:
    db.create_schedule(
        id=sid, name="committed", tenant_id=tenant, user_id=owner, workflow_id=None if acp else 5,
        cron="0 9 * * *", timezone="UTC", inputs={}, acp_config_json="{}" if acp else None,
    )


@pytest.mark.parametrize("operation", ["get", "list", "all", "dispatch_confirmed"])
def test_wal_reader_sees_committed_schedule_while_writer_is_open(sqlite_store, operation):
    db = sqlite_store
    _seed(db, "one")
    schedule = db.get_schedule("one")
    assert schedule is not None
    conn = db.backend.get_pool().get_connection()
    assert conn.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower() == "wal"
    # Fail immediately on writer contention without a wall-clock timing assertion.
    conn.execute("PRAGMA busy_timeout=0")
    with closing(sqlite3.connect(db.backend.config.sqlite_path)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("UPDATE workflow_schedules SET name = 'pending' WHERE id = 'one'")
        if operation == "dispatch_confirmed":
            assert db.dispatch_already_confirmed(schedule, "2026-01-01T09:00:00+00:00") is False
        else:
            if operation == "get":
                rows = [db.get_schedule("one")]
            elif operation == "list":
                rows = db.list_schedules(tenant_id="team", user_id="1")
            else:
                rows = db.list_all_schedules(user_id="1")
            assert [(row.id, row.name) for row in rows] == [("one", "committed")]
        assert not conn.in_transaction
        writer.commit()
    assert db.get_schedule("one").name == "pending"


def test_scope_and_paging_are_preserved(store):
    _seed(store, "workflow")
    _seed(store, "first", acp=True)
    _seed(store, "second", acp=True)
    _seed(store, "other-owner", owner="2", acp=True)
    _seed(store, "other-tenant", tenant="private", acp=True)
    # Make offset assertions deterministic even on low-resolution clocks.
    with store.backend.transaction() as conn:
        for day, sid in enumerate(("workflow", "first", "second", "other-tenant"), start=1):
            store.backend.execute(
                "UPDATE workflow_schedules SET created_at = ? WHERE id = ?",
                (f"2026-01-{day:02d}T00:00:00+00:00", sid),
                connection=conn,
            )
    args = {"tenant_id": "team", "user_id": "1"}
    assert store.get_schedule("absent") is None
    assert {r.id for r in store.list_schedules(**args)} == {"workflow", "first", "second"}
    acp = store.list_schedules(**args, acp_only=True)
    assert {r.id for r in acp} == {"first", "second"}
    assert store.list_schedules(**args, acp_only=True, limit=1, offset=1) == acp[1:]
    owner = store.list_all_schedules(user_id="1")
    assert {r.id for r in owner} == {"workflow", "first", "second", "other-tenant"}
    assert store.list_all_schedules(user_id="1", limit=2, offset=1) == owner[1:3]


@pytest.mark.parametrize("operation", ["create", "update", "delete"])
def test_failed_mutation_rolls_back(store, monkeypatch, operation):
    _seed(store, "existing")
    before = store.list_all_schedules()
    execute = store.backend.execute

    def fail_after_write(*args, **kwargs):
        execute(*args, **kwargs)
        raise RuntimeError("interrupted write")

    with monkeypatch.context() as patch:
        patch.setattr(store.backend, "execute", fail_after_write)
        with pytest.raises(RuntimeError, match="interrupted write"):
            if operation == "create":
                _seed(store, "new")
            elif operation == "update":
                store.update_schedule("existing", {"name": "edited"})
            else:
                store.delete_schedule("existing")
    assert store.list_all_schedules() == before
