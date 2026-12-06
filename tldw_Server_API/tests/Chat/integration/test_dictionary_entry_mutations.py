"""Mounted dictionary mutations, durable matching modes, and single-entry responses."""

from contextlib import asynccontextmanager
from datetime import datetime

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import chat_dictionaries
from tldw_Server_API.app.core.Character_Chat.chat_dictionary import ChatDictionaryEntry, ChatDictionaryService
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import BackendConnectionWrapper, CharactersRAGDB

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]
BASE = "/api/v1/chat/dictionaries"


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def catalog(request, tmp_path):
    if request.param == "postgres":
        backend = request.getfixturevalue("pg_restricted_backend")
        db = CharactersRAGDB(":memory:", client_id="1", backend=backend)
    else:
        db = CharactersRAGDB(str(tmp_path / "ChaChaNotes.db"), client_id="1")
    try:
        yield db
    finally:
        db.close_all_connections()


@asynccontextmanager
async def mounted_client(db):
    app = FastAPI()
    app.include_router(chat_dictionaries.router, prefix="/api/v1/chat")
    app.dependency_overrides[chat_dictionaries.get_chacha_db_for_user] = lambda: db
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client


async def json_response(client, method, path, *, status=200, **kwargs):
    response = await client.request(method, BASE + path, **kwargs)
    assert response.status_code == status, response.text
    return response.json()


@pytest.mark.parametrize(
    ("kind", "pattern", "update", "final_kind", "sample", "processed"),
    [
        ("literal", "c.t", {"type": "regex"}, "regex", "cat", "MATCH"),
        ("regex", "d.g", {"type": "literal"}, "literal", "dog d.g", "dog MATCH"),
        ("regex", "c.t", {"pattern": "f.x"}, "regex", "fox", "MATCH"),
        ("regex", "/c.t/i", {"type": "literal"}, "literal", "CAT /c.t/i", "CAT MATCH"),
        ("literal", "word", {"pattern": "/f.x/i"}, "literal", "FOX /f.x/i", "FOX MATCH"),
        ("regex", "h.t", {"type": "literal", "pattern": "/[/"}, "literal", "hit /[/", "hit MATCH"),
    ],
)
async def test_partial_entry_edits_preserve_the_mode_used_by_processing(
    catalog, kind, pattern, update, final_kind, sample, processed
):
    async with mounted_client(catalog) as client:
        dictionary = await json_response(client, "POST", "", json={"name": "Matching modes"}, status=201)
        path = f"/{dictionary['id']}/entries"
        entry = await json_response(
            client, "POST", path, status=201, json={"pattern": pattern, "replacement": "MATCH", "type": kind}
        )
        updated = await json_response(client, "PUT", f"/entries/{entry['id']}", json=update)
        assert (updated["pattern"], updated["type"]) == (update.get("pattern", pattern), final_kind)
        reread = await json_response(client, "GET", path)
        assert reread["entries"] == [updated]
        result = await json_response(
            client, "POST", "/process", json={"text": sample, "dictionary_id": dictionary["id"]}
        )
        assert result["processed_text"] == processed


@pytest.mark.parametrize(
    ("kind", "pattern", "change", "status"),
    [
        ("literal", "[", {"type": "regex", "replacement": "changed"}, 400),
        ("regex", "a.b", {"pattern": "[", "replacement": "changed"}, 400),
        ("literal", "word", {"pattern": "[", "type": "regex", "replacement": "changed"}, 422),
    ],
)
async def test_rejected_entry_edits_keep_fields_and_revision(catalog, kind, pattern, change, status):
    async with mounted_client(catalog) as client:
        did = (await json_response(client, "POST", "", status=201, json={"name": "Validation"}))["id"]
        path = f"/{did}/entries"
        original = await json_response(
            client, "POST", path, status=201, json={"pattern": pattern, "type": kind, "replacement": "before"}
        )
        history = await json_response(client, "GET", f"/{did}/versions")
        await json_response(client, "PUT", f"/entries/{original['id']}", json=change, status=status)
        assert (await json_response(client, "GET", path))["entries"] == [original]
        assert await json_response(client, "GET", f"/{did}/versions") == history


@pytest.mark.parametrize("unrelated", [1, 100])
@pytest.mark.parametrize("enabled", [False, True])
async def test_create_and_edit_project_only_the_written_row(catalog, monkeypatch, unrelated, enabled):
    service = ChatDictionaryService(catalog)
    did = service.create_dictionary("Indexed response")
    for i in range(unrelated):
        service.add_entry(did, f"seed{i}", "existing", record_snapshot=False)

    # Observe the response after the actual mutation. Revision history also records
    # a complete snapshot, which serves a separate existing persistence contract.
    completed = False

    def observe_mutation(function):
        def run(*args, **kwargs):
            nonlocal completed
            value = function(*args, **kwargs)
            completed = True
            return value

        return run

    for name in ("add_entry", "update_entry"):
        monkeypatch.setattr(ChatDictionaryService, name, observe_mutation(getattr(ChatDictionaryService, name)))

    reads = []
    decoded_ids = []

    def trace(sql):
        normalized = " ".join(sql.lower().split())
        if completed and "from dictionary_entries" in normalized:
            reads.append(normalized)

    if catalog.backend_type == BackendType.SQLITE:
        catalog.get_connection().set_trace_callback(trace)
    else:
        execute = BackendConnectionWrapper.execute

        def record_query(conn, query, params=None):
            trace(query)
            return execute(conn, query, params)

        monkeypatch.setattr(BackendConnectionWrapper, "execute", record_query)

    decode = ChatDictionaryEntry.from_dict

    def record_decode(row):
        if completed:
            decoded_ids.append(row["id"])
        return decode(row)

    monkeypatch.setattr(ChatDictionaryEntry, "from_dict", staticmethod(record_decode))

    async with mounted_client(catalog) as client:
        target = await json_response(
            client,
            "POST",
            f"/{did}/entries",
            status=201,
            json={
                "pattern": "target",
                "replacement": "original",
                "enabled": enabled,
            },
        )
        for response in ("create", "edit"):
            if response == "edit":
                completed = False
                reads.clear()
                decoded_ids.clear()
                target = await json_response(client, "PUT", f"/entries/{target['id']}", json={"replacement": "changed"})
            assert len(reads) == 1 and "e.id =" in reads[0], reads
            assert decoded_ids == [target["id"]]
            assert (target["dictionary_id"], target["priority"], target["enabled"]) == (did, unrelated + 1, enabled)
            assert target["replacement"] == ("original" if response == "create" else "changed")
            assert datetime.fromisoformat(target["updated_at"]) >= datetime.fromisoformat(target["created_at"])
            completed = False
            entries = (await json_response(client, "GET", f"/{did}/entries"))["entries"]
            assert next(entry for entry in entries if entry["id"] == target["id"]) == target


async def test_type_only_edit_validates_the_pattern_current_at_the_write(catalog, monkeypatch):
    async with mounted_client(catalog) as client:
        did = (await json_response(client, "POST", "", status=201, json={"name": "Concurrent edits"}))["id"]
        path = f"/{did}/entries"
        entry = await json_response(
            client, "POST", path, status=201, json={"pattern": "word", "replacement": "original"}
        )
        other = CharactersRAGDB(catalog.db_path_str, client_id="1", backend=catalog.backend)
        try:
            competing = ChatDictionaryService(other)
            update = ChatDictionaryService.update_entry

            def finish_other_edit_before_write(service, entry_id, **kwargs):
                # A separate editor saves a valid literal after the route's initial read.
                assert update(competing, entry_id, pattern="[")
                return update(service, entry_id, **kwargs)

            monkeypatch.setattr(ChatDictionaryService, "update_entry", finish_other_edit_before_write)
            await json_response(
                client, "PUT", f"/entries/{entry['id']}", status=400, json={"type": "regex", "replacement": "stale"}
            )
            observed = competing.get_entry(entry["id"], active_only=False)
            assert (observed["pattern"], observed["type"], observed["replacement"]) == ("[", "literal", "original")
        finally:
            other.close_all_connections()


async def test_explicit_literal_slash_text_round_trips_on_create(catalog):
    async with mounted_client(catalog) as client:
        did = (await json_response(client, "POST", "", status=201, json={"name": "Literal text"}))["id"]
        path = f"/{did}/entries"
        entry = await json_response(
            client, "POST", path, status=201, json={"pattern": "/[/", "type": "literal", "replacement": "seen"}
        )
        assert (await json_response(client, "GET", path))["entries"] == [entry]
        result = await json_response(client, "POST", "/process", json={"text": "text /[/", "dictionary_id": did})
        assert result["processed_text"] == "text seen"
