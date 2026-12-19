"""A workflow's trusted run owner sees the same Notes as the mounted API."""

import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import notes
from tldw_Server_API.app.core.AuthNZ import settings
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.Character_Chat import chacha_db_provider
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.core.Notes.Notes_Library import NotesInteropService
from tldw_Server_API.app.core.Workflows import engine
from tldw_Server_API.app.core.Workflows.adapters.integration import messaging
from tldw_Server_API.app.core.Workflows.adapters.knowledge import crud
from tldw_Server_API.tests.Workflows.test_notes_step_continued_after_its_creator_postgres import (
    notes_on_postgres as notes_on_postgres,
)

OWNER = 786
ROOT = "/api/v1/notes/"


@pytest.mark.unit
def test_borrowed_store_cannot_be_rebound_or_closed(tmp_path):
    db = Mock(client_id="11")
    with pytest.raises(ValueError, match="tenant ID"):
        NotesInteropService(None, "12", borrowed_db=db)
    with pytest.raises(ValueError, match="no directory"):
        NotesInteropService(tmp_path, "11", borrowed_db=db)
    service = NotesInteropService(None, "11", borrowed_db=db)
    with pytest.raises(ValueError, match="owner mismatch"):
        service.list_notes("12")
    service.close_user_connection("11")
    service.close_all_user_connections()
    db.list_notes.assert_not_called()
    db.close_all_connections.assert_not_called()


@pytest.fixture
def production(monkeypatch, tmp_path):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owners"))
    monkeypatch.setattr(crud, "is_test_mode", lambda: False)
    monkeypatch.setattr(messaging, "is_test_mode", lambda: False)
    monkeypatch.setattr(settings, "is_single_user_mode", lambda: False)
    monkeypatch.setattr(chacha_db_provider, "_schedule_default_character_ensure", lambda *args: None)


@pytest.mark.asyncio
@pytest.mark.unit
@pytest.mark.parametrize(
    "adapter",
    [
        crud.run_notes_adapter,
        crud.run_collections_adapter,
        crud.run_claims_extract_adapter,
        messaging.run_character_chat_adapter,
    ],
)
@pytest.mark.parametrize("context", [{}, {"inputs": {"user_id": "42"}}, {"user_id": None, "inputs": {"user_id": "42"}}])
async def test_no_multi_user_store_opens_without_owner(adapter, context, production, monkeypatch):
    denied = Mock(side_effect=AssertionError("unexpected storage access"))
    monkeypatch.setattr(DatabasePaths, "get_single_user_id", denied)
    monkeypatch.setattr(DatabasePaths, "get_user_base_directory", denied)
    monkeypatch.setattr(chacha_db_provider, "get_chacha_db_for_user_id", denied)
    monkeypatch.setattr("tldw_Server_API.app.core.Collections.reading_service.ReadingService", denied)
    monkeypatch.setattr("tldw_Server_API.app.core.Notes.Notes_Library.NotesInteropService", denied)
    monkeypatch.setattr(crud, "_workflow_media_db", denied)
    result = await adapter({"action": "list"}, context)
    denied.assert_not_called()
    assert result == {"error": "missing_user_id"}  # nosec B101


@pytest.mark.unit
@pytest.mark.parametrize("owner", [True, 0, -5, "operator", ""])
def test_invalid_owner_never_falls_back_even_in_single_user_mode(owner, monkeypatch):
    monkeypatch.setattr(settings, "is_single_user_mode", lambda: True)
    fallback = Mock(return_value=OWNER)
    monkeypatch.setattr(DatabasePaths, "get_single_user_id", fallback)
    assert crud._resolve_workflow_user_id({"user_id": owner, "inputs": {"user_id": "43"}}) is None  # nosec B101
    fallback.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.integration
async def test_dispatch_uses_the_same_snapshot_as_inputs(tmp_path, monkeypatch):
    db = WorkflowsDatabase(str(tmp_path / "runs.db"))
    db.create_run(
        run_id="owner",
        tenant_id="team",
        user_id="5",
        inputs={"user_id": "42"},
        workflow_id=None,
        definition_version=1,
        definition_snapshot={"name": "test", "version": 1, "steps": [{"id": "s1", "type": "probe", "config": {}}]},
    )
    get_run = db.get_run
    reads = []
    seen = []

    def instrument(*args, **kwargs):
        run = get_run(*args, **kwargs)
        serial = str(len(reads) + 1)
        reads.append(serial)
        return SimpleNamespace(
            **{
                **vars(run),
                "user_id": serial,
                "tenant_id": "team-" + serial,
                "inputs_json": json.dumps({"user_id": "42", "snapshot": serial}),
            }
        )

    async def probe(config, context):
        seen.append((context["user_id"], context["tenant_id"], context["inputs"]))
        return {"ok": True}

    monkeypatch.setattr(db, "get_run", instrument)
    monkeypatch.setattr(engine, "get_adapter", lambda _: probe)
    await engine.WorkflowEngine(db).start_run("owner")
    owner, tenant, inputs = seen[0]
    assert (owner, tenant) == (inputs["snapshot"], "team-" + inputs["snapshot"])  # nosec B101
    assert inputs["user_id"] == "42"  # nosec B101


@pytest.fixture
async def api(production):
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(notes.router, prefix=ROOT.rstrip("/"))
    limiter = SimpleNamespace(check_user_rate_limit=AsyncMock(return_value=(True, {})))
    app.dependency_overrides[notes.get_request_user] = lambda: User(id=OWNER, username="owner", is_admin=True)
    app.dependency_overrides[notes.get_rate_limiter_dep] = lambda: limiter
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client


async def step(action, **kwargs):
    return await crud.run_notes_adapter(
        {"action": action, **kwargs}, {"user_id": str(OWNER), "inputs": {"user_id": "43"}}
    )


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.parametrize("postgres", [False, pytest.param(True, marks=pytest.mark.postgres)])
async def test_round_trip_with_notes_api_without_nested_store(api, request, postgres):
    pg = request.getfixturevalue("notes_on_postgres") if postgres else None
    created = await step("create", title="Workflow", content="Original")
    db = await chacha_db_provider.get_chacha_db_for_owner(OWNER)
    assert db.backend_type == (BackendType.POSTGRESQL if postgres else BackendType.SQLITE)  # nosec B101
    assert db.client_id == str(OWNER)  # nosec B101
    note_id = created["note"]["id"]
    path = ROOT + note_id
    listing = await api.get(ROOT)
    assert listing.status_code == 200, listing.text  # nosec B101
    assert [note["id"] for note in listing.json()["items"]] == [note_id]  # nosec B101
    assert (await api.get(path)).json()["content"] == "Original"  # nosec B101
    hits = await step("search", query="Original")
    assert [hit["id"] for hit in hits["notes"]] == [note_id]  # nosec B101
    updated = await api.put(path, headers={"expected-version": "1"}, json={"title": "API", "content": "Revised"})
    assert updated.status_code == 200, updated.text  # nosec B101
    stale = await step("update", note_id=note_id, expected_version=1, title="Stale")
    assert stale.get("error")  # nosec B101
    assert (await step("get", note_id=note_id))["note"]["title"] == "API"  # nosec B101
    assert (await step("delete", note_id=note_id, expected_version=1)).get("error")  # nosec B101
    assert (await step("delete", note_id=note_id))["success"]  # nosec B101
    assert (await api.get(path)).status_code == 404  # nosec B101
    added = await api.post(ROOT, json={"title": "In API", "content": "Start"})
    assert added.status_code == 201, added.text  # nosec B101
    other = added.json()["id"]
    assert (await step("update", note_id=other, content="From workflow"))["success"]  # nosec B101
    assert (await api.get(ROOT + other)).json()["content"] == "From workflow"  # nosec B101
    foreign = await crud.run_notes_adapter({"action": "get", "note_id": other}, {"user_id": OWNER + 1})
    assert foreign.get("error") == "note_not_found"  # nosec B101
    assert (await api.delete(ROOT + other, headers={"expected-version": "2"})).status_code == 204  # nosec B101
    assert (await step("get", note_id=other))["error"] == "note_not_found"  # nosec B101
    assert not (DatabasePaths.get_user_base_directory(OWNER) / str(OWNER)).exists()  # nosec B101
    if pg:
        assert pg.outstanding() == 0  # nosec B101


@pytest.mark.asyncio
@pytest.mark.integration
async def test_single_user_fallback_ignores_inputs(production, monkeypatch):
    monkeypatch.setattr(settings, "is_single_user_mode", lambda: True)
    monkeypatch.setattr(DatabasePaths, "get_single_user_id", lambda: OWNER)
    created = await crud.run_notes_adapter(
        {"action": "create", "title": "Single", "content": "{{ inputs.user_id }}"}, {"inputs": {"user_id": "91"}}
    )
    assert created["note"]["content"] == "91"  # nosec B101
    assert DatabasePaths.get_chacha_db_path(OWNER).exists()  # nosec B101
    assert not DatabasePaths.get_chacha_db_path(91).exists()  # nosec B101


@pytest.mark.asyncio
@pytest.mark.integration
async def test_historical_conflict_recovered_as_copy_without_replacing_original(api):
    canonical = await api.post(ROOT, json={"title": "Current", "content": "Keep"})
    assert canonical.status_code == 201, canonical.text  # nosec B101
    note_id = canonical.json()["id"]
    nested = DatabasePaths.get_user_base_directory(OWNER) / str(OWNER) / "ChaChaNotes.db"
    nested.parent.mkdir()
    legacy = CharactersRAGDB(db_path=nested, client_id="workflow_engine")
    try:
        legacy.add_note(note_id=note_id, title="Legacy", content="Preserve")
    finally:
        legacy.close_all_connections()
    original = nested.read_bytes()
    assert (await step("get", note_id=note_id))["note"]["title"] == "Current"  # nosec B101
    with closing(sqlite3.connect(nested.as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        rows = [dict(row) for row in conn.execute("SELECT id, title, content FROM notes WHERE deleted=0 ORDER BY id")]
    response = await api.post(
        ROOT + "import",
        json={"duplicate_strategy": "create_copy", "items": [{"format": "json", "content": json.dumps(rows)}]},
    )
    assert response.status_code == 200, response.text  # nosec B101
    assert response.json()["files"][0]["created_count"] == 1  # nosec B101
    assert (await step("get", note_id=note_id))["note"]["content"] == "Keep"  # nosec B101
    assert {n["title"] for n in (await step("list"))["notes"]} == {"Current", "Legacy"}  # nosec B101
    assert nested.read_bytes() == original  # nosec B101
