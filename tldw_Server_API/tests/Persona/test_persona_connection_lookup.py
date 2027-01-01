"""Voice and connection management resolve a single active, owned memory row."""

import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import Response

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import persona
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Persona import connections
from tldw_Server_API.app.core.VoiceAssistant import router
from tldw_Server_API.app.core.VoiceAssistant.schemas import ActionResult, ActionType, VoiceIntent, VoiceSessionContext

pytestmark = pytest.mark.integration
PROFILE = "/api/v1/persona/profiles/primary"
TARGET = f"{PROFILE}/connections/target"


def _save(db: CharactersRAGDB, entry_id: str, **fields: Any) -> None:
    """Store a usable connection unless the test specifies another type or lifecycle."""
    db.add_persona_memory_entry(
        {
            "id": entry_id,
            "user_id": "1",
            "persona_id": "primary",
            "memory_type": "persona_connection",
            "content": json.dumps({"name": entry_id, "base_url": "https://api.example.com/v1"}),
            **fields,
        }
    )


@pytest.fixture(params=["sqlite", "postgres"])
def db(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[CharactersRAGDB]:
    """Use per-test SQLite or the project's restricted PostgreSQL fixture."""
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    database = CharactersRAGDB(str(tmp_path / "voice.db"), client_id="1", backend=backend)
    try:
        for name in ("primary", "other"):
            database.create_persona_profile({"id": name, "name": name, "user_id": "1", "mode": "persistent_scoped"})
        yield database
    finally:
        database.close_all_connections()


@pytest.fixture
def client(db: CharactersRAGDB) -> Iterator[TestClient]:
    """Mount the actual Persona routes for the same user as the voice session."""
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(persona.router, prefix="/api/v1/persona")
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[get_request_user] = lambda: User(id=1, username="primary")
    with TestClient(app) as api:
        yield api


@pytest.fixture
def requests_sent(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Observe outbound requests without contacting an external service."""
    urls: list[str] = []

    async def send(**kwargs: Any) -> Response:
        urls.append(kwargs["url"])
        return Response(200, json={"message": "Done"})

    monkeypatch.setattr(router, "afetch", send)
    monkeypatch.setattr(connections, "evaluate_url_policy", lambda *a, **kw: SimpleNamespace(allowed=True))
    return urls


async def _execute(db: CharactersRAGDB, entry_id: str, user_id: int = 1) -> ActionResult:
    """Invoke the custom action after command matching with the selected connection."""
    return await router.VoiceCommandRouter()._execute_external_connection_action(
        intent=VoiceIntent(action_type=ActionType.CUSTOM, raw_text="Check", action_config={"path": "check"}),
        session=VoiceSessionContext(session_id="voice", user_id=user_id),
        db=db,
        persona_id="primary",
        command=SimpleNamespace(connection_id=entry_id),
    )


@pytest.mark.asyncio
async def test_voice_resolves_one_connection_beyond_page_one(
    db: CharactersRAGDB, requests_sent: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An older configured ID must cost one scoped read regardless of collection ordering."""
    _save(db, "target", last_modified="2020-01-01T00:00:00+00:00")
    for n in range(200):
        _save(db, f"new-{n}")
    page = db.list_persona_memory_entries(
        user_id="1", persona_id="primary", memory_type="persona_connection", limit=200
    )
    assert len(page) == 200 and all(row["id"] != "target" for row in page)
    reads = []
    execute = db.execute_query

    def trace(query: str, params: Any = None, **kwargs: Any) -> Any:
        if "from persona_memory_entries" in query.lower():
            reads.append(tuple(params))
        return execute(query, params, **kwargs)

    monkeypatch.setattr(db, "execute_query", trace)
    action = await _execute(db, "target")
    assert action.success, action.error_message
    assert reads == [("target", "1", "primary")]
    assert requests_sent == ["https://api.example.com/v1/check"]


@pytest.mark.asyncio
async def test_unavailable_connections_never_reach_transport_or_mutate_memory(
    db: CharactersRAGDB, client: TestClient, requests_sent: list[str]
) -> None:
    """Unknown, inactive, foreign and unrelated memory IDs are indistinguishable to callers."""
    _save(db, "target")
    _save(db, "different-type", memory_type="note")
    _save(db, "other-persona", persona_id="other")
    _save(db, "archived", archived=True)
    _save(db, "deleted", deleted=True)
    wrong_user = await _execute(db, "target", user_id=2)
    assert not wrong_user.success and "not found" in wrong_user.error_message
    for key in ("unknown", "different-type", "other-persona", "archived", "deleted"):
        action = await _execute(db, key)
        assert not action.success and "not found" in action.error_message
        url = f"{PROFILE}/connections/{key}"
        for response in (
            client.post(f"{url}/test", json={"path": "https://invalid.example.net/"}),
            client.put(url, json={"name": "Changed"}),
            client.delete(url),
        ):
            assert response.status_code == 404, response.text
            assert response.json()["detail"] == "Persona connection not found"
    assert requests_sent == []
    for key, pid in (("different-type", "primary"), ("archived", "primary"), ("other-persona", "other")):
        stored = db.get_persona_memory_entry_by_id(entry_id=key, user_id="1", persona_id=pid)
        assert json.loads(stored["content"])["name"] == key


def test_persona_management_uses_point_reads_for_specific_connections(
    db: CharactersRAGDB, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only an explicit collection request should need the paginated reader."""
    _save(db, "target")
    collection_reads = []
    listing = db.persona_state_store.list_persona_memory_entries

    def traced_list(**kwargs: Any) -> list[dict[str, Any]]:
        collection_reads.append(kwargs.get("memory_type"))
        return listing(**kwargs)

    monkeypatch.setattr(db.persona_state_store, "list_persona_memory_entries", traced_list)
    created = client.post(f"{PROFILE}/connections", json={"name": "Another", "base_url": "https://api.example.com"})
    assert created.status_code == 201, created.text
    assert created.json()["name"] == "Another"
    tested = client.post(f"{TARGET}/test", json={"path": "https://invalid.example.net/"})
    assert tested.status_code == 200 and tested.json()["connection_id"] == "target"
    assert "not allowed" in tested.json()["error"]
    updated = client.put(TARGET, json={"name": "Updated"})
    assert updated.status_code == 200 and updated.json()["name"] == "Updated"
    removed = client.delete(TARGET)
    assert removed.status_code == 200 and removed.json()["connection_id"] == "target"
    assert collection_reads == []
    page = client.get(f"{PROFILE}/connections")
    assert [row["name"] for row in page.json()] == ["Another"]
    assert collection_reads == ["persona_connection"]


@pytest.mark.parametrize("db", ["sqlite"], indirect=True)
def test_voice_command_binding_and_dry_run_use_the_configured_id(
    db: CharactersRAGDB, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Single-command operations resolve the selected connection independently of the listing."""
    _save(db, "target")

    def unexpected_listing(**kwargs: Any) -> None:
        raise AssertionError("A configured connection must not be resolved from a collection page")

    monkeypatch.setattr(db.persona_state_store, "list_persona_memory_entries", unexpected_listing)
    definition = {
        "name": "Test action",
        "phrases": ["send example"],
        "action_type": "custom",
        "action_config": {"action": "external_request"},
        "connection_id": "target",
    }
    command = client.post(f"{PROFILE}/voice-commands", json=definition)
    assert command.status_code == 201 and command.json()["connection_name"] == "target"
    command_url = f"{PROFILE}/voice-commands/{command.json()['id']}"
    try:
        edited = client.put(command_url, json=definition)
        assert edited.status_code == 200 and edited.json()["connection_status"] == "ok"
        dry_run = client.post(f"{PROFILE}/voice-commands/test", json={"heard_text": "send example"})
        assert dry_run.status_code == 200 and dry_run.json()["connection_status"] == "ok"
        toggled = client.post(f"{command_url}/toggle", json={"enabled": False})
        assert toggled.status_code == 200 and toggled.json()["connection_name"] == "target"
    finally:
        client.delete(command_url)


@pytest.mark.parametrize("method", ["put", "delete"])
def test_connection_writes_recheck_lifecycle_after_lookup(
    db: CharactersRAGDB, client: TestClient, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """An entry archived between selection and mutation must remain untouched."""
    _save(db, "target")
    store = db.persona_state_store
    read = store.get_persona_memory_entry_by_id

    def archive_after_read(**kwargs: Any) -> dict[str, Any] | None:
        row = read(**kwargs)
        store.set_persona_memory_archived(entry_id="target", user_id="1", persona_id="primary", archived=True)
        return row

    monkeypatch.setattr(store, "get_persona_memory_entry_by_id", archive_after_read)
    response = client.put(TARGET, json={"name": "Changed"}) if method == "put" else client.delete(TARGET)
    assert response.status_code == 404, response.text
    row = read(entry_id="target", user_id="1", persona_id="primary")
    assert row["archived"] and json.loads(row["content"])["name"] == "target"
