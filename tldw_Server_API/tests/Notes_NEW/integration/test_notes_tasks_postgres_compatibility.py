"""Live PostgreSQL continuity for product-owned Notes task compatibility scope."""

from __future__ import annotations

import importlib
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from datetime import datetime, timezone
from queue import Queue
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_rate_limiter_dep
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseConfig, LockWaitTimeoutError
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import (
    ChaChaOperationMiddleware,
    chacha_operation,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError
from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations.notes_module import NotesModule
from tldw_Server_API.app.core.Notes_Graph.suggestion_content import content_fingerprint
from tldw_Server_API.app.core.Notes_Tasks import service as notes_task_service_module
from tldw_Server_API.app.core.Notes_Tasks.models import TaskActor
from tldw_Server_API.app.core.Notes_Tasks.service import (
    NotesTaskService,
    resolve_task_compatibility_scope,
)

pytestmark = pytest.mark.integration

LOCAL_UNBOUND = "local-unbound"


class _NoopRateLimiter:
    async def check_user_rate_limit(self, *_args: Any, **_kwargs: Any) -> tuple[bool, dict[str, Any]]:
        return True, {}


def _bound_task_graph(
    pg_database_config: DatabaseConfig,
    *,
    owner: str,
) -> tuple[Any, CharactersRAGDB, NotesTaskService, str, dict[str, Any], str]:
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = CharactersRAGDB(":memory:", client_id=owner, backend=backend)
    service = NotesTaskService()
    note_id = str(uuid4())
    db.add_note("Bound task", "- [ ] Preserve continuity\n", note_id=note_id)
    service.reconcile_note_current(
        db=db,
        note_id=note_id,
        owner_user_id=owner,
        actor=TaskActor(actor_type="user", actor_id=owner),
    )
    tasks = db.list_tasks(
        owner_user_id=owner,
        dataset_id=LOCAL_UNBOUND,
        note_id=note_id,
        limit=10,
    )
    assert len(tasks) == 1
    target = f"dataset-{uuid4()}"
    db.bind_local_task_graph_to_dataset(
        owner_user_id=owner,
        target_dataset_id=target,
    )
    return backend, db, service, note_id, tasks[0], target


def _assert_only_target_task(
    db: CharactersRAGDB,
    *,
    owner: str,
    target: str,
    task_id: str,
) -> dict[str, Any]:
    assert (
        db.list_tasks(
            owner_user_id=owner,
            dataset_id=LOCAL_UNBOUND,
            include_deleted=True,
            limit=10,
        )
        == []
    )
    for table, _ordering in db.task_store._BIND_TABLE_ORDER:
        # Table names come only from the fixed class-level task graph list.
        row = db.execute_query(
            f"SELECT COUNT(*) AS row_count FROM {table} "  # nosec B608
            "WHERE owner_user_id = ? AND dataset_id = ?",
            (owner, LOCAL_UNBOUND),
        ).fetchone()
        assert int(row["row_count"]) == 0, table
    rows = db.list_tasks(
        owner_user_id=owner,
        dataset_id=target,
        include_deleted=True,
        limit=10,
    )
    assert [row["id"] for row in rows] == [task_id]
    return rows[0]


def test_postgres_empty_bind_persists_authority_before_first_task(
    pg_database_config: DatabaseConfig,
) -> None:
    owner = "960000"
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = CharactersRAGDB(":memory:", client_id=owner, backend=backend)
    service = NotesTaskService()
    try:
        assert (
            resolve_task_compatibility_scope(
                db,
                authenticated_owner_user_id=owner,
            ).dataset_id
            == LOCAL_UNBOUND
        )

        target = f"dataset-{uuid4()}"
        zero_counts = {
            table: 0 for table, _ordering in db.task_store._BIND_TABLE_ORDER
        }
        assert db.bind_local_task_graph_to_dataset(
            owner_user_id=owner,
            target_dataset_id=target,
        ) == zero_counts
        assert db.bind_local_task_graph_to_dataset(
            owner_user_id=owner,
            target_dataset_id=target,
        ) == zero_counts
        with pytest.raises(ConflictError, match="immutable"):
            db.bind_local_task_graph_to_dataset(
                owner_user_id=owner,
                target_dataset_id=f"dataset-{uuid4()}",
            )

        note_id = str(uuid4())
        db.add_note("Bound-first task", "- [ ] Stay bound\n", note_id=note_id)
        service.reconcile_note_current(
            db=db,
            note_id=note_id,
            owner_user_id=owner,
            actor=TaskActor(actor_type="user", actor_id=owner),
        )
        assert (
            resolve_task_compatibility_scope(
                db,
                authenticated_owner_user_id=owner,
            ).dataset_id
            == target
        )
        assert len(db.list_tasks(
            owner_user_id=owner,
            dataset_id=target,
            note_id=note_id,
            limit=10,
        )) == 1
        assert db.list_tasks(
            owner_user_id=owner,
            dataset_id=LOCAL_UNBOUND,
            note_id=note_id,
            limit=10,
        ) == []
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()


def test_postgres_service_updates_bound_task_without_recreating_sentinel_rows(
    pg_database_config: DatabaseConfig,
) -> None:
    owner = "960001"
    backend, db, service, note_id, task, target = _bound_task_graph(
        pg_database_config,
        owner=owner,
    )
    try:
        scope = resolve_task_compatibility_scope(
            db,
            authenticated_owner_user_id=owner,
        )
        assert scope.dataset_id == target

        updated = service.update_task(
            db=db,
            owner_user_id=owner,
            task_id=str(task["id"]),
            expected_task_version=int(task["version"]),
            expected_note_version=1,
            text="Continuity preserved",
            actor=TaskActor(actor_type="user", actor_id=owner),
        )

        assert updated["text"] == "Continuity preserved"
        assert db.get_note_by_id(note_id)["content"] == "- [ ] Continuity preserved\n"
        assert (
            _assert_only_target_task(
                db,
                owner=owner,
                target=target,
                task_id=str(task["id"]),
            )["text"]
            == "Continuity preserved"
        )
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()


@pytest.mark.parametrize("first", ["note", "binder"])
@pytest.mark.parametrize("commit_first", [True, False], ids=["commit", "rollback"])
def test_postgres_note_update_and_actual_binder_lock_authority_before_notes(
    pg_database_config: DatabaseConfig,
    monkeypatch: pytest.MonkeyPatch,
    first: str,
    commit_first: bool,
) -> None:
    class RollBackFirst(Exception):
        pass

    owner = "960010"
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = CharactersRAGDB(":memory:", client_id=owner, backend=backend)
    note_id = str(uuid4())
    target = f"dataset-{uuid4()}"
    before = "- [ ] Keep this task\n"
    after = before + "\nUpdated note text\n"
    release = threading.Event()
    paused = threading.Event()
    invalidated = threading.Event()
    correct_order = threading.Event()
    pids: Queue[int] = Queue()
    original_invalidate = db.note_graph_suggestion_store.invalidate_for_note_change

    def pause_note_invalidation(**kwargs: Any) -> None:
        if first == "note":
            paused.set()
            assert release.wait(10)
            # On a wrong lock order, abort before doing the real authority read.
            if not correct_order.is_set():
                raise RollBackFirst
        original_invalidate(**kwargs)
        invalidated.set()
        if first == "note" and not commit_first:
            raise RollBackFirst

    def run(operation: str) -> bool:
        try:
            with chacha_operation(independent=True):
                pids.put(db.get_connection()._connection.info.backend_pid)
                if operation == "note":
                    assert db.update_note(note_id, {"title": "Revised", "content": after}, 1)
                else:
                    with db.transaction() as conn:
                        counts = db.bind_local_task_graph_to_dataset(
                            owner_user_id=owner, target_dataset_id=target, conn=conn
                        )
                        assert counts["note_tasks"] == 1
                        if first == "binder":
                            paused.set()
                            assert release.wait(10)
                            if not commit_first:
                                raise RollBackFirst
        except RollBackFirst:
            return False
        return True

    try:
        db.add_note("Original", before, note_id=note_id)
        NotesTaskService().reconcile_note_current(
            db=db, note_id=note_id, owner_user_id=owner,
            actor=TaskActor(actor_type="user", actor_id=owner),
        )
        [task] = db.list_tasks(owner_user_id=owner, dataset_id=LOCAL_UNBOUND, note_id=note_id)
        legacy_scope = f"legacy:{owner}"
        pending_run = db.note_graph_suggestion_store.admit_run(
            dataset_id=legacy_scope, source_note_id=note_id,
            source_fingerprint=content_fingerprint("Original", before),
            provider="openai", model="fixture-model",
            capability_revision="fixture", prompt_contract_version="fixture",
            idempotency_key=str(uuid4()), now=datetime.now(timezone.utc),
        ).run
        monkeypatch.setattr(
            db.note_graph_suggestion_store, "invalidate_for_note_change", pause_note_invalidation
        )
        observer = backend.connect()
        try:
            with ThreadPoolExecutor(max_workers=2) as executor:
                try:
                    first_result = executor.submit(run, first)
                    first_pid = pids.get(timeout=10)
                    assert paused.wait(10), "first operation did not reach its hold point"
                    second_result = executor.submit(run, "binder" if first == "note" else "note")
                    second_pid = pids.get(timeout=10)
                    for _ in range(150):
                        waiting = observer.execute(
                            "SELECT relation::regclass::text AS relation, mode FROM pg_locks "
                            "WHERE pid = %s AND locktype = 'relation' AND NOT granted "
                            "AND %s = ANY(pg_blocking_pids(pid))",
                            (second_pid, first_pid),
                        ).fetchall()
                        if waiting:
                            break
                        release.wait(0.02)
                    assert waiting == [{
                        "relation": "note_task_scope_authority",
                        "mode": "AccessExclusiveLock" if first == "note" else "ShareLock",
                    }]
                    if first == "binder":
                        assert observer.execute(
                            "SELECT 1 FROM pg_locks WHERE pid = %s "
                            "AND relation = to_regclass('notes') AND granted",
                            (second_pid,),
                        ).fetchone() is None
                    correct_order.set()
                finally:
                    release.set()
                assert first_result.result(timeout=10) is commit_first
                assert second_result.result(timeout=10)
        finally:
            observer.rollback()
            observer.close()

        assert invalidated.is_set()
        with chacha_operation(independent=True):
            note = db.get_note_by_id(note_id)
            note_committed = first != "note" or commit_first
            assert (note["title"], note["content"], note["version"]) == (
                ("Revised", after, 2) if note_committed else ("Original", before, 1)
            )
            with db.transaction() as conn:
                # Observe persisted legacy state even after binding closes legacy admission.
                conn.execute("SELECT set_config('app.current_dataset_id', ?, true)", (legacy_scope,))
                run = conn.execute(
                    "SELECT state, revision, error_code FROM note_graph_suggestion_runs "
                    "WHERE owner_user_id = ? AND dataset_id = ? AND id = ?",
                    (owner, legacy_scope, pending_run.id),
                ).fetchone()
            assert (run["state"], run["revision"], run["error_code"]) == (
                ("stale", pending_run.revision + 1, "notes_graph_source_changed")
                if note_committed else ("admitting", pending_run.revision, None)
            )
            bound = first != "binder" or commit_first
            expected_scope = target if bound else LOCAL_UNBOUND
            assert resolve_task_compatibility_scope(
                db, authenticated_owner_user_id=owner
            ).dataset_id == expected_scope
            if bound:
                _assert_only_target_task(db, owner=owner, target=target, task_id=str(task["id"]))
            else:
                [retained] = db.list_tasks(owner_user_id=owner, dataset_id=expected_scope, note_id=note_id)
                assert retained["id"] == task["id"]
                assert db.list_tasks(owner_user_id=owner, dataset_id=target, note_id=note_id) == []
            for table, _ordering in db.task_store._BIND_TABLE_ORDER:
                assert db.execute_query(
                    "SELECT relforcerowsecurity FROM pg_catalog.pg_class WHERE oid = to_regclass(?)",
                    (table,), read_only=True,
                ).fetchone()["relforcerowsecurity"], table
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()


def test_postgres_projected_update_serializes_before_same_target_bind(
    pg_database_config: DatabaseConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = "960007"
    backend, db, service, _note_id, task, target = _bound_task_graph(
        pg_database_config,
        owner=owner,
    )
    bind_backend = DatabaseBackendFactory.create_backend(pg_database_config)
    bind_db = CharactersRAGDB(":memory:", client_id=owner, backend=bind_backend)
    write_entered = threading.Event()
    allow_write = threading.Event()
    original_write = notes_task_service_module._write_note_content

    def paused_write(*args: Any, **kwargs: Any) -> None:
        write_entered.set()
        assert allow_write.wait(30), "projected update was not released"
        original_write(*args, **kwargs)

    monkeypatch.setattr(notes_task_service_module, "_write_note_content", paused_write)
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            update_future = executor.submit(
                service.update_task,
                db=db,
                owner_user_id=owner,
                task_id=str(task["id"]),
                expected_task_version=int(task["version"]),
                expected_note_version=1,
                text="Serialized update",
                actor=TaskActor(actor_type="user", actor_id=owner),
            )
            assert write_entered.wait(30), "projected update did not reach the note write"
            bind_future = executor.submit(
                bind_db.bind_local_task_graph_to_dataset,
                owner_user_id=owner,
                target_dataset_id=target,
            )
            try:
                with pytest.raises(FutureTimeoutError):
                    bind_future.result(timeout=0.25)
            finally:
                allow_write.set()

            assert update_future.result(timeout=30)["text"] == "Serialized update"
            counts = bind_future.result(timeout=30)
            assert counts["note_tasks"] == 1
    finally:
        allow_write.set()
        bind_db.close_all_connections()
        bind_backend.get_pool().close_all()
        db.close_all_connections()
        backend.get_pool().close_all()


def test_postgres_reconciliation_keeps_validated_note_locked_until_task_writes_finish(
    pg_database_config: DatabaseConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = "960011"
    backend, db, service, note_id, _task, _target = _bound_task_graph(
        pg_database_config,
        owner=owner,
    )
    snapshot_taken = threading.Event()
    authority_locked = threading.Event()
    release = threading.Event()
    original_snapshot = db.task_store.get_note_reconciliation_snapshot

    def pause_after_snapshot(**kwargs):
        if kwargs["conn"].execute(
            "SELECT 1 FROM pg_catalog.pg_locks WHERE pid = pg_backend_pid() "
            "AND locktype = 'relation' AND relation = to_regclass('note_task_scope_authority') "
            "AND mode = 'ShareLock' AND granted"
        ).fetchone() is not None:
            authority_locked.set()
        snapshot = original_snapshot(**kwargs)
        snapshot_taken.set()
        assert release.wait(10), "reconciliation was not released"
        return snapshot

    def reconcile():
        with chacha_operation(independent=True):
            return service.reconcile_note_current(
                db=db, note_id=note_id, actor=TaskActor(actor_type="user", actor_id=owner),
            )

    monkeypatch.setattr(db.task_store, "get_note_reconciliation_snapshot", pause_after_snapshot)
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            result = executor.submit(reconcile)
            try:
                assert snapshot_taken.wait(10), "reconciliation did not reach its note snapshot"
                assert authority_locked.is_set(), "task authority was not locked before the note read"
                with pytest.raises(LockWaitTimeoutError), chacha_operation(independent=True), db.transaction() as conn:
                    conn.execute(
                        "SELECT id FROM notes WHERE id = ? AND client_id = ? FOR UPDATE NOWAIT",
                        (note_id, owner),
                    ).fetchone()
            finally:
                release.set()
            assert result.result(timeout=10).note_version == 1
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()


def test_postgres_rest_reads_and_updates_bound_task_without_dataset_selector(
    pg_database_config: DatabaseConfig,
) -> None:
    owner = "960002"
    backend, db, _service, note_id, task, target = _bound_task_graph(
        pg_database_config,
        owner=owner,
    )

    async def override_user() -> User:
        return User(
            id=int(owner),
            username="pg-task-owner",
            email="pg-task-owner@example.com",
            is_active=True,
            is_admin=True,
        )

    from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import (
        get_chacha_db_for_user,
    )

    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    endpoint = importlib.import_module("tldw_Server_API.app.api.v1.endpoints.notes_tasks")
    app.include_router(endpoint.router, prefix="/api/v1/notes")
    app.dependency_overrides[get_request_user] = override_user
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[get_rate_limiter_dep] = lambda: _NoopRateLimiter()

    try:
        with TestClient(app) as client:
            fetched = client.get(f"/api/v1/notes/tasks/{task['id']}")
            assert fetched.status_code == 200, fetched.text
            assert fetched.json()["text"] == "Preserve continuity"
            assert fetched.json()["created_at"] == task["created_at"].isoformat()

            updated = client.patch(
                f"/api/v1/notes/tasks/{task['id']}",
                json={
                    "text": "REST continuity",
                    "expected_task_version": task["version"],
                    "expected_note_version": 1,
                },
            )
            assert updated.status_code == 200, updated.text
            assert updated.json()["text"] == "REST continuity"

        assert db.get_note_by_id(note_id)["content"] == "- [ ] REST continuity\n"
        assert (
            _assert_only_target_task(
                db,
                owner=owner,
                target=target,
                task_id=str(task["id"]),
            )["text"]
            == "REST continuity"
        )
    finally:
        app.dependency_overrides.clear()
        db.close_all_connections()
        backend.get_pool().close_all()


def test_postgres_rest_activity_after_bind_serializes_read_and_dismiss_timestamps(
    pg_database_config: DatabaseConfig,
) -> None:
    owner = "960006"
    backend, db, _service, note_id, task, target = _bound_task_graph(
        pg_database_config,
        owner=owner,
    )
    event = db.record_task_event(
        owner_user_id=owner,
        dataset_id=target,
        task_id=str(task["id"]),
        note_id=note_id,
        event_type="updated",
        actor_type="agent",
        actor_id="assistant",
    )

    async def override_user() -> User:
        return User(
            id=int(owner),
            username="pg-task-activity-owner",
            email="pg-task-activity-owner@example.com",
            is_active=True,
            is_admin=True,
        )

    from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import (
        get_chacha_db_for_user,
    )

    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    endpoint = importlib.import_module("tldw_Server_API.app.api.v1.endpoints.notes_tasks")
    app.include_router(endpoint.router, prefix="/api/v1/notes")
    app.dependency_overrides[get_request_user] = override_user
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[get_rate_limiter_dep] = lambda: _NoopRateLimiter()

    try:
        with TestClient(app) as client:
            activity = client.get("/api/v1/notes/tasks/activity")
            assert activity.status_code == 200, activity.text
            assert activity.json()["events"][0]["id"] == event["id"]
            assert activity.json()["events"][0]["created_at"] == event["created_at"].isoformat()

            read = client.patch(
                f"/api/v1/notes/tasks/activity/{event['id']}",
                json={"read": True},
            )
            assert read.status_code == 200, read.text
            read_state = db.get_task_activity_read_state(
                owner_user_id=owner,
                dataset_id=target,
                event_id=str(event["id"]),
                user_id=owner,
            )
            assert read_state is not None
            assert read.json()["read_at"] == read_state["read_at"].isoformat()
            assert read.json()["dismissed_at"] is None

            dismissed = client.patch(
                f"/api/v1/notes/tasks/activity/{event['id']}",
                json={"dismissed": True},
            )
            assert dismissed.status_code == 200, dismissed.text
            dismissed_state = db.get_task_activity_read_state(
                owner_user_id=owner,
                dataset_id=target,
                event_id=str(event["id"]),
                user_id=owner,
            )
            assert dismissed_state is not None
            assert dismissed.json()["read_at"] == dismissed_state["read_at"].isoformat()
            assert dismissed.json()["dismissed_at"] == dismissed_state["dismissed_at"].isoformat()
    finally:
        app.dependency_overrides.clear()
        db.close_all_connections()
        backend.get_pool().close_all()


@pytest.mark.asyncio
async def test_postgres_mcp_reads_and_updates_bound_task_without_dataset_selector(
    pg_database_config: DatabaseConfig,
) -> None:
    owner = "960003"
    backend, db, _service, note_id, task, target = _bound_task_graph(
        pg_database_config,
        owner=owner,
    )
    module = NotesModule(ModuleConfig(name="notes"))
    module._open_db = lambda _context: db  # type: ignore[method-assign]
    module._close_task_db = lambda _db, _operation: None  # type: ignore[method-assign]
    context = SimpleNamespace(
        request_id="req-pg-task",
        user_id=owner,
        client_id="pg-task-client",
        session_id="pg-task-session",
        metadata={},
    )

    try:
        fetched = await module.execute_tool(
            "notes.tasks.get",
            {"task_id": task["id"]},
            context=context,
        )
        assert fetched["text"] == "Preserve continuity"

        updated = await module.execute_tool(
            "notes.tasks.update",
            {
                "task_id": task["id"],
                "text": "MCP continuity",
                "expected_task_version": task["version"],
                "expected_note_version": 1,
            },
            context=context,
        )
        assert updated["text"] == "MCP continuity"
        assert db.get_note_by_id(note_id)["content"] == "- [ ] MCP continuity\n"
        assert (
            _assert_only_target_task(
                db,
                owner=owner,
                target=target,
                task_id=str(task["id"]),
            )["text"]
            == "MCP continuity"
        )
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()


def test_postgres_compatibility_resolver_performs_no_graph_lock_or_ddl(
    pg_database_config: DatabaseConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = "960005"
    backend, db, _service, _note_id, _task, _target = _bound_task_graph(
        pg_database_config,
        owner=owner,
    )
    queries: list[str] = []
    original_read = db.task_store._read

    def record_read(query: str, *args: Any, **kwargs: Any) -> Any:
        queries.append(query)
        return original_read(query, *args, **kwargs)

    monkeypatch.setattr(db.task_store, "_read", record_read)
    monkeypatch.setattr(
        db.task_store,
        "_execute",
        lambda *_args, **_kwargs: pytest.fail("resolver must not execute DDL or locks"),
    )
    try:
        assert resolve_task_compatibility_scope(
            db,
            authenticated_owner_user_id=owner,
        ).dataset_id == _target
        rendered = " ".join(queries).upper()
        assert "NOTE_TASK_SCOPE_AUTHORITY" in rendered
        assert "LOCK TABLE" not in rendered
        assert "ALTER TABLE" not in rendered
        assert "SELECT DISTINCT" not in rendered
        assert not db.get_connection().in_transaction
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()

@pytest.fixture()
def checkbox_pg_api(pg_database_config: DatabaseConfig):
    """Use the official isolated Postgres fixture and the real endpoint/service."""
    owner = "960090"
    backend, db, _service, note_id, task, dataset = _bound_task_graph(pg_database_config, owner=owner)

    async def user() -> User:
        return User(id=int(owner), username="checkbox-owner", email="checkbox@example.test", is_active=True, is_admin=True)

    from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    endpoint = importlib.import_module("tldw_Server_API.app.api.v1.endpoints.notes_tasks")
    app.include_router(endpoint.router, prefix="/api/v1/notes")
    notes_endpoint = importlib.import_module("tldw_Server_API.app.api.v1.endpoints.notes")
    app.include_router(notes_endpoint.router, prefix="/api/v1/notes")
    app.dependency_overrides[get_request_user] = user
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[get_rate_limiter_dep] = lambda: _NoopRateLimiter()
    try:
        with TestClient(app) as client:
            yield client, db, note_id, task, dataset
    finally:
        app.dependency_overrides.clear()
        db.close_all_connections()
        backend.get_pool().close_all()


def _checkbox_storage_head(
    db: CharactersRAGDB, *, owner: str, dataset: str, note_id: str, task_id: str
) -> dict[str, Any]:
    """Read actual durable task/note/projection/activity state around an API call."""
    return {
        "note": db.get_note_by_id(note_id),
        "task": db.get_task(owner_user_id=owner, dataset_id=dataset, task_id=task_id),
        "projection": db.get_task_projection(owner_user_id=owner, dataset_id=dataset, task_id=task_id),
        "activity": db.list_task_activity(owner_user_id=owner, dataset_id=dataset, task_id=task_id, limit=100),
    }


def _checkbox_request(
    client: TestClient, *, route: str, note_id: str, task: dict[str, Any],
    note_version: int, headers: dict[str, str], status: str = "done"
) -> Any:
    if route == "status":
        return client.post(
            "/api/v1/notes/tasks/status",
            headers=headers,
            json={"updates": [{
                "task_id": task["id"], "status": status,
                "expected_task_version": task["version"], "expected_note_version": note_version,
            }]},
        )
    if route == "list":
        return client.get("/api/v1/notes/", headers=headers)
    if route == "search":
        return client.get("/api/v1/notes/search/", params={"query": "Bound task", "title_only": True}, headers=headers)
    path = f"/api/v1/notes/{note_id}/tasks" if route == "tasks" else "/api/v1/notes/tasks/activity"
    return client.get(path, headers=headers)


@pytest.mark.parametrize("route", ["status", "tasks", "activity", "list", "search"])
@pytest.mark.parametrize("header", ["matching", "legacy", "wrong"])
def test_checkbox_original_ownership_expected_user(
    checkbox_pg_api: tuple[TestClient, CharactersRAGDB, str, dict[str, Any], str], route: str, header: str
) -> None:
    client, db, note_id, task, dataset = checkbox_pg_api
    note = db.get_note_by_id(note_id)
    assert note is not None  # nosec B101: pytest behavioral assertion, retained under normal test execution.
    before = _checkbox_storage_head(
        db, owner=db.client_id, dataset=dataset, note_id=note["id"], task_id=task["id"]
    )
    headers = {} if header == "legacy" else {"X-TLDW-Expected-User-ID": db.client_id if header == "matching" else "2"}
    response = _checkbox_request(
        client, route=route, note_id=note["id"], task=task, note_version=note["version"], headers=headers
    )
    assert response.status_code == (412 if header == "wrong" else 200), response.text  # nosec B101: pytest behavioral assertion, retained under normal test execution.
    after = _checkbox_storage_head(
        db, owner=db.client_id, dataset=dataset, note_id=note["id"], task_id=task["id"]
    )
    if header == "wrong":
        assert response.json()["detail"]["code"] == "request_config_scope_changed"  # nosec B101: pytest behavioral assertion, retained under normal test execution.
        assert response.headers["Cache-Control"] == "no-store"  # nosec B101: pytest behavioral assertion, retained under normal test execution.
        assert after == before  # nosec B101: pytest behavioral assertion, retained under normal test execution.
    elif route == "status":
        assert after["note"]["content"] == "- [x] Preserve continuity\n"  # nosec B101: pytest behavioral assertion, retained under normal test execution.
        assert after["note"]["version"] == note["version"] + 1  # nosec B101: pytest behavioral assertion, retained under normal test execution.
        assert after["task"]["status"] == "done"  # nosec B101: pytest behavioral assertion, retained under normal test execution.
        assert after["task"]["version"] == task["version"] + 1  # nosec B101: pytest behavioral assertion, retained under normal test execution.
        assert after["projection"]["note_version"] == note["version"] + 1  # nosec B101: pytest behavioral assertion, retained under normal test execution.
        assert len(after["activity"]) == len(before["activity"]) + 1  # nosec B101: pytest behavioral assertion, retained under normal test execution.
    else:
        assert after == before  # nosec B101: pytest behavioral assertion, retained under normal test execution.
        if route == "tasks":
            assert [item["id"] for item in response.json()["tasks"]] == [task["id"]]  # nosec B101: pytest behavioral assertion, retained under normal test execution.
        elif route in {"list", "search"}:
            assert note["id"] in [item["id"] for item in response.json()["notes"]]  # nosec B101: pytest behavioral assertion, retained under normal test execution.


@pytest.mark.parametrize("stale", ["task", "note"])
def test_checkbox_original_ownership_preserves_cas(
    checkbox_pg_api: tuple[TestClient, CharactersRAGDB, str, dict[str, Any], str], stale: str
) -> None:
    client, db, note_id, task, dataset = checkbox_pg_api
    note = db.get_note_by_id(note_id)
    assert note is not None  # nosec B101: pytest behavioral assertion, retained under normal test execution.
    if stale == "task":
        accepted = _checkbox_request(
            client, route="status", note_id=note["id"], task=task, note_version=note["version"],
            headers={"X-TLDW-Expected-User-ID": db.client_id},
        )
        assert accepted.status_code == 200, accepted.text  # nosec B101: pytest behavioral assertion, retained under normal test execution.
        committed_note = db.get_note_by_id(note["id"])
        committed_task = db.get_task(owner_user_id=db.client_id, dataset_id=dataset, task_id=task["id"])
        assert committed_note is not None  # nosec B101: pytest behavioral assertion, retained under normal test execution.
        assert committed_task is not None  # nosec B101: pytest behavioral assertion, retained under normal test execution.
        assert committed_note["version"] == note["version"] + 1  # nosec B101: pytest behavioral assertion, retained under normal test execution.
        assert committed_task["version"] == task["version"] + 1  # nosec B101: pytest behavioral assertion, retained under normal test execution.
        note = committed_note
    else:
        db.update_note(note_id=note["id"], update_data={"content": "- [ ] Preserve continuity\nNew server text\n"}, expected_version=note["version"])
    before = _checkbox_storage_head(
        db, owner=db.client_id, dataset=dataset, note_id=note["id"], task_id=task["id"]
    )
    response = _checkbox_request(
        client, route="status", note_id=note["id"], task=task, note_version=note["version"],
        headers={"X-TLDW-Expected-User-ID": db.client_id}, status="open" if stale == "task" else "done",
    )
    assert response.status_code == 409, response.text  # nosec B101: pytest behavioral assertion, retained under normal test execution.
    assert _checkbox_storage_head(
        db, owner=db.client_id, dataset=dataset, note_id=note["id"], task_id=task["id"]
    ) == before  # nosec B101: pytest behavioral assertion, retained under normal test execution.


@pytest.mark.parametrize("mutation", ["read", "dismissed"])
@pytest.mark.parametrize("header", ["matching", "legacy", "wrong"])
def test_activity_original_ownership_expected_user(
    checkbox_pg_api: tuple[TestClient, CharactersRAGDB, str, dict[str, Any], str], mutation: str, header: str
) -> None:
    client, db, note_id, task, dataset = checkbox_pg_api
    event = db.record_task_event(
        owner_user_id=db.client_id, dataset_id=dataset, task_id=task["id"],
        note_id=note_id, event_type="updated", actor_type="agent", actor_id="assistant",
    )
    if mutation == "dismissed":
        db.mark_task_activity_read(
            owner_user_id=db.client_id, dataset_id=dataset, event_id=event["id"], user_id=db.client_id,
        )
    before = _checkbox_storage_head(db, owner=db.client_id, dataset=dataset, note_id=note_id, task_id=task["id"])
    state_before = db.get_task_activity_read_state(
        owner_user_id=db.client_id, dataset_id=dataset, event_id=event["id"], user_id=db.client_id,
    )
    if mutation == "read":
        assert state_before is None  # nosec B101: pytest behavioral assertion.
    headers = {} if header == "legacy" else {"X-TLDW-Expected-User-ID": db.client_id if header == "matching" else "2"}
    response = client.patch(f"/api/v1/notes/tasks/activity/{event['id']}", json={mutation: True}, headers=headers)
    assert response.status_code == (412 if header == "wrong" else 200), response.text  # nosec B101: pytest behavioral assertion.
    state_after = db.get_task_activity_read_state(
        owner_user_id=db.client_id, dataset_id=dataset, event_id=event["id"], user_id=db.client_id,
    )
    assert _checkbox_storage_head(
        db, owner=db.client_id, dataset=dataset, note_id=note_id, task_id=task["id"]
    ) == before  # nosec B101: pytest behavioral assertion.
    if header == "wrong":
        assert response.json()["detail"]["code"] == "request_config_scope_changed"  # nosec B101: pytest behavioral assertion.
        assert response.headers["Cache-Control"] == "no-store"  # nosec B101: pytest behavioral assertion.
        assert state_after == state_before  # nosec B101: pytest behavioral assertion.
    else:
        assert state_after is not None  # nosec B101: pytest behavioral assertion.
        assert response.json()["event_id"] == event["id"]  # nosec B101: pytest behavioral assertion.
        assert response.json()["user_id"] == db.client_id  # nosec B101: pytest behavioral assertion.
        assert response.json()["read_at"] == state_after["read_at"].isoformat()  # nosec B101: pytest behavioral assertion.
        assert (state_after["dismissed_at"] is not None) == (mutation == "dismissed")  # nosec B101: pytest behavioral assertion.
        if mutation == "dismissed":
            assert response.json()["dismissed_at"] == state_after["dismissed_at"].isoformat()  # nosec B101: pytest behavioral assertion.


def test_activity_original_ownership_isolates_another_owners_event(
    checkbox_pg_api: tuple[TestClient, CharactersRAGDB, str, dict[str, Any], str],
    pg_database_config: DatabaseConfig,
) -> None:
    client, db, own_note_id, own_task, dataset = checkbox_pg_api
    own_before = _checkbox_storage_head(
        db, owner=db.client_id, dataset=dataset, note_id=own_note_id, task_id=own_task["id"]
    )
    backend, foreign_db, _service, note_id, task, foreign_dataset = _bound_task_graph(pg_database_config, owner="960091")
    try:
        event = foreign_db.record_task_event(
            owner_user_id="960091", dataset_id=foreign_dataset, task_id=task["id"], note_id=note_id,
            event_type="updated", actor_type="agent", actor_id="foreign-assistant",
        )
        before = _checkbox_storage_head(foreign_db, owner="960091", dataset=foreign_dataset, note_id=note_id, task_id=task["id"])
        for mutation in ["read", "dismissed"]:
            response = client.patch(
                f"/api/v1/notes/tasks/activity/{event['id']}", json={mutation: True},
                headers={"X-TLDW-Expected-User-ID": db.client_id},
            )
            assert response.status_code == 409, response.text  # nosec B101: pytest behavioral assertion.
            assert _checkbox_storage_head(
                db, owner=db.client_id, dataset=dataset, note_id=own_note_id, task_id=own_task["id"]
            ) == own_before  # nosec B101: pytest behavioral assertion.
            assert _checkbox_storage_head(
                foreign_db, owner="960091", dataset=foreign_dataset, note_id=note_id, task_id=task["id"]
            ) == before  # nosec B101: pytest behavioral assertion.
        assert foreign_db.get_task_activity_read_state(
            owner_user_id="960091", dataset_id=foreign_dataset, event_id=event["id"], user_id="960091",
        ) is None  # nosec B101: pytest behavioral assertion.
        assert db.get_task_activity_read_state(
            owner_user_id=db.client_id, dataset_id=dataset, event_id=event["id"], user_id=db.client_id,
        ) is None  # nosec B101: pytest behavioral assertion.
    finally:
        foreign_db.close_all_connections()
        backend.get_pool().close_all()
