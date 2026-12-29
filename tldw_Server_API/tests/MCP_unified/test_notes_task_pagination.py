"""Global note-task paging through MCP and the real SQLite and PostgreSQL stores."""

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.MCP_unified.modules.base import ModuleConfig
from tldw_Server_API.app.core.MCP_unified.modules.implementations.notes_module import NotesModule

pytestmark = pytest.mark.integration
OWNER = "9602856"
SCOPE = {"owner_user_id": OWNER, "dataset_id": "local-unbound"}


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def task_db(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[CharactersRAGDB]:
    config = request.getfixturevalue("pg_database_config") if request.param == "postgres" else None
    backend = DatabaseBackendFactory.create_backend(config) if config else None
    db = CharactersRAGDB(tmp_path / "scoped-tasks.db", client_id=OWNER, backend=backend)
    try:
        yield db
    finally:
        db.close_all_connections()
        if backend:
            backend.get_pool().close_all()


def _id(index: int) -> str:
    return str(UUID(int=index, version=4))


@pytest.fixture
def notes_module(task_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch) -> NotesModule:
    module = NotesModule(ModuleConfig(name="notes"))
    monkeypatch.setattr(module, "_open_db", lambda _ctx: task_db)
    monkeypatch.setattr(module, "_close_task_db", lambda *_: None)
    return module


@pytest.mark.asyncio
async def test_scoped_task_pages_order_all_matches_before_paging(
    task_db: CharactersRAGDB, notes_module: NotesModule, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = task_db
    first, second, excluded, removed = [_id(i) for i in range(101, 105)]
    for note in (first, second, excluded, removed):
        db.add_note("Checklist", "Heading", note_id=note)

    def add(
        index: int,
        note: str,
        hour: int,
        *,
        status: str = "open",
        priority: str = "high",
        text: str = "Buy tea",
        projection: str = "live",
    ) -> None:
        with monkeypatch.context() as patch:
            patch.setattr(db, "_get_current_utc_timestamp_iso", lambda: f"2026-01-01T0{hour}:00:00Z")
            db.create_task(
                **SCOPE,
                task_id=_id(index),
                note_id=note,
                text=text,
                status=status,
                metadata={"priority": priority},
                projection_status=projection,
                actor_type="user",
                actor_id=OWNER,
            )

    add(1, excluded, 0)
    add(2, first, 2)
    add(3, second, 2)  # The ID tie-break crosses the page boundary.
    add(4, second, 1)
    add(5, first, 3)
    add(6, first, 0, status="done")
    add(7, second, 0, priority="low")
    add(8, first, 0, text="Buy coffee")
    add(9, second, 0, projection="unlinked")
    add(10, removed, 0)
    db.soft_delete_note(removed, expected_version=1)
    add(11, first, 0)
    db.soft_delete_task(**SCOPE, task_id=_id(11), expected_version=1, allow_record_only=True)

    list_tasks = Mock(wraps=db.list_tasks)
    monkeypatch.setattr(db, "list_tasks", list_tasks)
    context = SimpleNamespace(
        user_id=OWNER,
        client_id="client",
        session_id="session",
        request_id="request",
        metadata={"persona_scope": {"explicit_ids": {"note_id": [second, first, removed, first]}}},
    )
    filters = {"query": "TEA", "metadata_filters": {"priority": "high"}, "status": "open", "reconcile_limit": 0}
    seen = []
    for offset in (0, 2, 4):
        result = await notes_module.execute_tool(
            "notes.tasks.list", {**filters, "limit": 2, "offset": offset}, context=context
        )
        seen.extend(task["id"] for task in result["tasks"])
        assert result["pagination"] == {"limit": 2, "offset": offset, "returned": 2 if offset < 4 else 0}
    assert seen == [_id(4), _id(2), _id(3), _id(5)]
    assert [item.kwargs["offset"] for item in list_tasks.call_args_list] == [0, 2, 4]
    assert all(item.kwargs["limit"] == 2 for item in list_tasks.call_args_list)

    # An empty scope stays empty and note-specific filters can only narrow a selection.
    assert db.list_tasks(**SCOPE, note_ids=[]) == []
    assert db.list_tasks(**SCOPE, note_ids=[first], note_id=excluded) == []
    unlinked = db.list_tasks(**SCOPE, note_ids=[second], projection_status="unlinked")
    assert [task["id"] for task in unlinked] == [_id(9)]
    including_deleted = db.list_tasks(**SCOPE, note_ids=[first, removed], include_deleted=True)
    assert {task["id"] for task in including_deleted} == {_id(i) for i in (2, 5, 6, 8, 10, 11)}


@pytest.mark.asyncio
async def test_scoped_reconciliation_skips_deleted_notes(task_db: CharactersRAGDB, notes_module: NotesModule) -> None:
    removed, live = _id(201), _id(202)
    for note in (removed, live):
        task_db.add_note("Checklist", "- [ ] Buy tea\n", note_id=note)
    task_db.soft_delete_note(removed, expected_version=1)
    context = SimpleNamespace(
        user_id=OWNER,
        metadata={"persona_scope": {"explicit_ids": {"note_id": [removed, live]}}},
    )
    result = await notes_module.execute_tool("notes.tasks.list", {"reconcile_limit": 2}, context=context)
    assert [task["note_id"] for task in result["tasks"]] == [live]
    assert result["reconciliation"]["processed_notes"] == 1
