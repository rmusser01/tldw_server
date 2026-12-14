"""Integration coverage for note-save task reconciliation."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_rate_limiter_dep
from tldw_Server_API.app.api.v1.endpoints import notes as notes_endpoint
from tldw_Server_API.app.api.v1.endpoints.notes_tasks import router as tasks_router
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseConfig
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Notes_Tasks.models import TaskActor
from tldw_Server_API.app.core.Notes_Tasks.service import NotesTaskService

pytestmark = pytest.mark.integration

TASK_OWNER_USER_ID = "1"
TASK_DATASET_ID = "local-unbound"


class _NoopRateLimiter:
    async def check_user_rate_limit(self, *_args, **_kwargs):
        return True, {}


class _FailingNotesTaskService:
    def reconcile_note(self, **_kwargs):
        raise RuntimeError("injected reconciliation failure")


@pytest.fixture()
def notes_tasks_client(tmp_path: Path) -> Generator[tuple[TestClient, CharactersRAGDB], None, None]:
    db = CharactersRAGDB(str(tmp_path / "notes_tasks_api.db"), client_id=TASK_OWNER_USER_ID)

    async def override_user():
        return User(id=1, username="tester", email="t@e.com", is_active=True, is_admin=True)

    from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user

    def override_db_dep():
        return db

    fastapi_app = FastAPI()
    fastapi_app.include_router(tasks_router, prefix="/api/v1/notes")
    fastapi_app.include_router(notes_endpoint.router, prefix="/api/v1/notes")
    fastapi_app.dependency_overrides[get_request_user] = override_user
    fastapi_app.dependency_overrides[get_chacha_db_for_user] = override_db_dep
    fastapi_app.dependency_overrides[get_rate_limiter_dep] = lambda: _NoopRateLimiter()

    try:
        with TestClient(fastapi_app) as client:
            yield client, db
    finally:
        fastapi_app.dependency_overrides.clear()
        db.close_connection()


def _tasks_by_text(db: CharactersRAGDB, note_id: str) -> dict[str, dict]:
    return {
        task["text"]: task
        for task in db.list_tasks(
            note_id=note_id,
            include_deleted=True,
            limit=100,
            owner_user_id=TASK_OWNER_USER_ID,
            dataset_id=TASK_DATASET_ID,
        )
    }


def _single_note_by_title(db: CharactersRAGDB, title: str) -> dict:
    matches = [note for note in db.list_notes(limit=20) if note["title"] == title]
    assert len(matches) == 1
    return matches[0]


def test_note_create_returns_saved_note_when_reconciliation_raises(
    notes_tasks_client: tuple[TestClient, CharactersRAGDB],
) -> None:
    client, db = notes_tasks_client
    client.app.dependency_overrides[notes_endpoint.get_notes_task_service] = lambda: _FailingNotesTaskService()

    create_response = client.post(
        "/api/v1/notes/",
        json={"title": "Tasks", "content": "- [ ] Alpha\n"},
    )

    assert create_response.status_code == 201, create_response.text
    created = create_response.json()
    saved_note = db.get_note_by_id(created["id"])
    assert saved_note is not None
    assert saved_note["content"] == "- [ ] Alpha\n"
    assert db.get_reconciliation_state(
        owner_user_id=TASK_OWNER_USER_ID,
        dataset_id=TASK_DATASET_ID,
        note_id=created["id"],
    ) is None
    assert db.list_tasks(
        note_id=created["id"],
        include_deleted=True,
        limit=100,
        owner_user_id=TASK_OWNER_USER_ID,
        dataset_id=TASK_DATASET_ID,
    ) == []


def test_note_patch_returns_saved_note_when_reconciliation_raises(
    notes_tasks_client: tuple[TestClient, CharactersRAGDB],
) -> None:
    client, db = notes_tasks_client

    create_response = client.post(
        "/api/v1/notes/",
        json={"title": "Tasks", "content": "- [ ] Alpha\n"},
    )
    assert create_response.status_code == 201, create_response.text
    created = create_response.json()
    original_state = db.get_reconciliation_state(
        owner_user_id=TASK_OWNER_USER_ID,
        dataset_id=TASK_DATASET_ID,
        note_id=created["id"],
    )
    assert original_state is not None
    client.app.dependency_overrides[notes_endpoint.get_notes_task_service] = lambda: _FailingNotesTaskService()

    patch_response = client.patch(
        f"/api/v1/notes/{created['id']}",
        json={"content": "- [x] Alpha\n"},
        headers={"expected-version": str(created["version"])},
    )

    assert patch_response.status_code == 200, patch_response.text
    patched = patch_response.json()
    saved_note = db.get_note_by_id(created["id"])
    assert patched["content"] == "- [x] Alpha\n"
    assert saved_note is not None
    assert saved_note["content"] == "- [x] Alpha\n"
    assert db.get_reconciliation_state(
        owner_user_id=TASK_OWNER_USER_ID,
        dataset_id=TASK_DATASET_ID,
        note_id=created["id"],
    ) == original_state


def test_note_create_ignores_empty_checklist_placeholder_with_warning_state(
    notes_tasks_client: tuple[TestClient, CharactersRAGDB],
) -> None:
    client, db = notes_tasks_client

    create_response = client.post(
        "/api/v1/notes/",
        json={"title": "Tasks", "content": "- [ ]\n- [ ] Alpha\n"},
    )

    assert create_response.status_code == 201, create_response.text
    created = create_response.json()
    state = db.get_reconciliation_state(
        owner_user_id=TASK_OWNER_USER_ID,
        dataset_id=TASK_DATASET_ID,
        note_id=created["id"],
    )
    tasks = db.list_tasks(
        note_id=created["id"],
        include_deleted=True,
        limit=100,
        owner_user_id=TASK_OWNER_USER_ID,
        dataset_id=TASK_DATASET_ID,
    )
    assert [task["text"] for task in tasks] == ["Alpha"]
    assert state is not None
    assert state["status"] == "warnings"
    assert state["warning_count"] == 1


def test_title_only_put_advances_reconciliation_state_without_changing_tasks(
    notes_tasks_client: tuple[TestClient, CharactersRAGDB],
) -> None:
    client, db = notes_tasks_client

    create_response = client.post(
        "/api/v1/notes/",
        json={"title": "Tasks", "content": "- [ ] Alpha\n- [x] Beta\n"},
    )
    assert create_response.status_code == 201, create_response.text
    created = create_response.json()
    note_id = created["id"]
    original_tasks = _tasks_by_text(db, note_id)

    update_response = client.put(
        f"/api/v1/notes/{note_id}",
        json={"title": "Renamed Tasks"},
        headers={"expected-version": str(created["version"])},
    )

    assert update_response.status_code == 200, update_response.text
    updated = update_response.json()
    updated_state = db.get_reconciliation_state(
        owner_user_id=TASK_OWNER_USER_ID,
        dataset_id=TASK_DATASET_ID,
        note_id=note_id,
    )
    updated_tasks = _tasks_by_text(db, note_id)
    assert updated["version"] == created["version"] + 1
    assert updated_state is not None
    assert updated_state["note_version"] == updated["version"]
    assert updated_tasks["Alpha"]["id"] == original_tasks["Alpha"]["id"]
    assert updated_tasks["Alpha"]["status"] == original_tasks["Alpha"]["status"]
    assert updated_tasks["Beta"]["id"] == original_tasks["Beta"]["id"]
    assert updated_tasks["Beta"]["status"] == original_tasks["Beta"]["status"]


def test_title_only_patch_advances_reconciliation_state_without_changing_tasks(
    notes_tasks_client: tuple[TestClient, CharactersRAGDB],
) -> None:
    client, db = notes_tasks_client

    create_response = client.post(
        "/api/v1/notes/",
        json={"title": "Tasks", "content": "- [ ] Alpha\n- [x] Beta\n"},
    )
    assert create_response.status_code == 201, create_response.text
    created = create_response.json()
    note_id = created["id"]
    original_tasks = _tasks_by_text(db, note_id)

    patch_response = client.patch(
        f"/api/v1/notes/{note_id}",
        json={"title": "Patched Tasks"},
        headers={"expected-version": str(created["version"])},
    )

    assert patch_response.status_code == 200, patch_response.text
    patched = patch_response.json()
    patched_state = db.get_reconciliation_state(
        owner_user_id=TASK_OWNER_USER_ID,
        dataset_id=TASK_DATASET_ID,
        note_id=note_id,
    )
    patched_tasks = _tasks_by_text(db, note_id)
    assert patched["version"] == created["version"] + 1
    assert patched_state is not None
    assert patched_state["note_version"] == patched["version"]
    assert patched_tasks["Alpha"]["id"] == original_tasks["Alpha"]["id"]
    assert patched_tasks["Alpha"]["status"] == original_tasks["Alpha"]["status"]
    assert patched_tasks["Beta"]["id"] == original_tasks["Beta"]["id"]
    assert patched_tasks["Beta"]["status"] == original_tasks["Beta"]["status"]


@pytest.mark.parametrize("tagged", [False, True], ids=["plain", "tagged"])
def test_bulk_create_reconciles_checklist_tasks_for_created_note(
    notes_tasks_client: tuple[TestClient, CharactersRAGDB],
    tagged: bool,
) -> None:
    client, db = notes_tasks_client
    item: dict[str, str | list[str]] = {"title": "Bulk Tasks", "content": "- [ ] Bulk Alpha\n- [x] Bulk Beta\n"}
    if tagged:
        item["keywords"] = ["Checklist"]

    response = client.post("/api/v1/notes/bulk", json={"notes": [item]})

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["created_count"] == 1
    assert payload["failed_count"] == 0
    created_note = payload["results"][0]["note"]
    assert [keyword["keyword"] for keyword in created_note["keywords"]] == (["Checklist"] if tagged else [])
    note_id = created_note["id"]
    state = db.get_reconciliation_state(
        owner_user_id=TASK_OWNER_USER_ID,
        dataset_id=TASK_DATASET_ID,
        note_id=note_id,
    )
    tasks = _tasks_by_text(db, note_id)

    assert state is not None
    assert state["note_version"] == created_note["version"]
    assert state["status"] == "clean"
    assert {text: task["status"] for text, task in tasks.items()} == {
        "Bulk Alpha": "open",
        "Bulk Beta": "done",
    }


def test_markdown_import_reconciles_checklist_tasks_for_created_note(
    notes_tasks_client: tuple[TestClient, CharactersRAGDB],
) -> None:
    client, db = notes_tasks_client

    response = client.post(
        "/api/v1/notes/import",
        json={
            "items": [
                {
                    "file_name": "import-tasks.md",
                    "format": "markdown",
                    "content": "# Import Tasks\n- [ ] Imported Alpha\n- [x] Imported Beta\n",
                }
            ],
            "duplicate_strategy": "create_copy",
        },
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["detected_notes"] == 1
    assert payload["created_count"] == 1
    assert payload["failed_count"] == 0
    imported_note = _single_note_by_title(db, "Import Tasks")
    state = db.get_reconciliation_state(
        owner_user_id=TASK_OWNER_USER_ID,
        dataset_id=TASK_DATASET_ID,
        note_id=imported_note["id"],
    )
    tasks = _tasks_by_text(db, imported_note["id"])

    assert state is not None
    assert state["note_version"] == imported_note["version"]
    assert state["status"] == "clean"
    assert {text: task["status"] for text, task in tasks.items()} == {
        "Imported Alpha": "open",
        "Imported Beta": "done",
    }


def test_note_create_update_and_conflict_reconcile_tasks_after_successful_saves(
    notes_tasks_client: tuple[TestClient, CharactersRAGDB],
) -> None:
    client, db = notes_tasks_client

    create_response = client.post(
        "/api/v1/notes/",
        json={"title": "Tasks", "content": "- [ ] Alpha\n- [x] Beta\n"},
    )
    assert create_response.status_code == 201, create_response.text
    created = create_response.json()
    note_id = created["id"]

    created_state = db.get_reconciliation_state(
        owner_user_id=TASK_OWNER_USER_ID,
        dataset_id=TASK_DATASET_ID,
        note_id=note_id,
    )
    created_tasks = _tasks_by_text(db, note_id)
    assert created_state is not None
    assert created_state["note_version"] == created["version"]
    assert created_state["status"] == "clean"
    assert {text: task["status"] for text, task in created_tasks.items()} == {
        "Alpha": "open",
        "Beta": "done",
    }

    update_response = client.put(
        f"/api/v1/notes/{note_id}",
        json={"content": "- [x] Alpha\n- [ ] Beta\n"},
        headers={"expected-version": str(created["version"])},
    )
    assert update_response.status_code == 200, update_response.text
    updated = update_response.json()
    updated_tasks = _tasks_by_text(db, note_id)
    updated_state = db.get_reconciliation_state(
        owner_user_id=TASK_OWNER_USER_ID,
        dataset_id=TASK_DATASET_ID,
        note_id=note_id,
    )

    assert updated["version"] == created["version"] + 1
    assert updated_state is not None
    assert updated_state["note_version"] == updated["version"]
    assert updated_tasks["Alpha"]["id"] == created_tasks["Alpha"]["id"]
    assert updated_tasks["Alpha"]["status"] == "done"
    assert updated_tasks["Beta"]["status"] == "open"

    conflict_response = client.put(
        f"/api/v1/notes/{note_id}",
        json={"content": "- [ ] Alpha\n"},
        headers={"expected-version": str(created["version"])},
    )
    assert conflict_response.status_code == 409, conflict_response.text

    assert db.get_reconciliation_state(
        owner_user_id=TASK_OWNER_USER_ID,
        dataset_id=TASK_DATASET_ID,
        note_id=note_id,
    ) == updated_state
    tasks_after_conflict = _tasks_by_text(db, note_id)
    assert tasks_after_conflict["Alpha"]["status"] == "done"
    assert tasks_after_conflict["Beta"]["status"] == "open"


def test_bounded_sweeps_unlink_removed_checklists_after_out_of_band_edits(
    notes_tasks_client: tuple[TestClient, CharactersRAGDB],
) -> None:
    client, db = notes_tasks_client
    task_ids = set()
    note_ids = set()
    for name in ("Alpha", "Beta"):
        created = client.post("/api/v1/notes/", json={"title": name, "content": f"* [ ] {name}"})
        assert created.status_code == 201, created.text  # nosec B101
        note = created.json()
        note_ids.add(note["id"])
        task_ids.add(_tasks_by_text(db, note["id"])[name]["id"])
        db.update_note(note["id"], {"content": "Checklist removed"}, expected_version=note["version"])

    def list_live() -> dict:
        response = client.get("/api/v1/notes/tasks", params={"projection_status": "live"})
        assert response.status_code == 200, response.text  # nosec B101
        return response.json()

    before = list_live()
    assert before["reconciliation"]["status"] == "incomplete"  # nosec B101
    assert before["reconciliation"]["remaining_stale_notes"] == 2  # nosec B101
    assert {task["id"] for task in before["tasks"]} == task_ids  # nosec B101
    scope = {"owner_user_id": TASK_OWNER_USER_ID, "dataset_id": TASK_DATASET_ID}
    assert {row["id"] for row in db.candidate_notes_for_task_discovery(**scope)} == note_ids  # nosec B101
    service = NotesTaskService()
    actor = TaskActor(actor_type="system", actor_id="sweep")
    for remaining in (1, 0):
        result = service.reconcile_stale_notes(db=db, owner_user_id=TASK_OWNER_USER_ID, limit=1, actor=actor)
        assert (result.processed_notes, result.remaining_stale_notes) == (1, remaining)  # nosec B101
        assert result.results[0].unlinked_count == 1  # nosec B101
        assert result.results[0].note_id in note_ids  # nosec B101
        reported = list_live()
        assert reported["reconciliation"]["remaining_stale_notes"] == remaining  # nosec B101
        assert len(reported["tasks"]) == remaining  # nosec B101

    assert reported["reconciliation"]["status"] == "clean"  # nosec B101
    repeat = service.reconcile_stale_notes(db=db, owner_user_id=TASK_OWNER_USER_ID, limit=1, actor=actor)
    assert repeat.processed_notes == repeat.remaining_stale_notes == 0  # nosec B101
    detached = db.list_tasks(**scope, projection_status="unlinked")
    assert {task["id"] for task in detached} == task_ids  # nosec B101


def test_postgres_removed_checklist_is_discovered_only_in_its_bound_dataset(pg_database_config: DatabaseConfig) -> None:
    from tldw_Server_API.tests.Notes_NEW.integration.test_notes_tasks_postgres_compatibility import _bound_task_graph

    owner = "960009"
    backend, db, service, note, task, target = _bound_task_graph(pg_database_config, owner=owner)
    try:
        scope = {"owner_user_id": owner, "dataset_id": target}
        task_id = task["id"]
        assert db.task_store.list_live_projected_tasks(**scope, note_id=note) == [{  # nosec B101
            "task": db.get_task(**scope, task_id=task_id),
            "projection": db.get_task_projection(**scope, task_id=task_id),
        }]
        version = int(db.get_note_by_id(note)["version"])
        db.update_note(note, {"content": "Checklist removed"}, expected_version=version)
        assert db.count_candidate_notes_for_task_discovery(**scope, note_id=note) == 1  # nosec B101
        assert db.count_candidate_notes_for_task_discovery(  # nosec B101
            owner_user_id=owner, dataset_id=TASK_DATASET_ID, note_id=note,
        ) == 0
        result = service.reconcile_stale_notes(db=db, owner_user_id=owner, limit=1, actor=TaskActor(actor_type="system"))
        assert (result.processed_notes, result.remaining_stale_notes) == (1, 0)  # nosec B101
        assert result.results[0].unlinked_task_ids == [task_id]  # nosec B101
        assert db.get_task(**scope, task_id=task_id)["projection_status"] == "unlinked"  # nosec B101
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()
