"""Character visibility and creation agree across two actual database owners."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import ChaCha_Notes_DB_Deps as deps
from tldw_Server_API.app.api.v1.endpoints import character_chat_sessions as chats
from tldw_Server_API.app.api.v1.endpoints import characters_endpoint as characters
from tldw_Server_API.app.core.Character_Chat import chacha_db_provider, character_rate_limiter
from tldw_Server_API.app.core.Character_Chat.character_rate_limiter import CharacterRateLimiter
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError, InputError

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def owners(request, tmp_path):
    """PG owners share one official fixture database; SQLite uses per-user files."""
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    first = CharactersRAGDB(tmp_path / "1" / "ChaChaNotes.db", client_id="1", backend=backend)
    second = CharactersRAGDB(tmp_path / "2" / "ChaChaNotes.db", client_id="2", backend=backend)
    try:
        yield SimpleNamespace(first=first, second=second, postgres=request.param == "postgres")
    finally:
        first.close_all_connections()
        second.close_all_connections()
        if backend is not None:
            backend.get_pool().close_all()


def _seed_defaults(owners):
    """Run the actual dependency maintenance bootstrap for both owners."""
    first = chacha_db_provider.ensure_default_character(owners.first)
    owners.first.close_connection()
    second = chacha_db_provider.ensure_default_character(owners.second)
    owners.second.close_connection()
    assert first is not None and second is not None
    return first, second


def _client(db, monkeypatch):
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(characters.router, prefix="/api/v1/characters")
    app.include_router(chats.router, prefix="/api/v1/chats")
    app.dependency_overrides[deps.get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[chats.get_request_user] = lambda: SimpleNamespace(id=int(db.client_id))
    app.dependency_overrides[chats.require_expected_user] = lambda: None
    # Keep real quota counting and the factory; frequency and sync transport are unrelated.
    limiter = CharacterRateLimiter(enabled=False, max_chats_per_user=100)
    monkeypatch.setattr(chats, "get_character_rate_limiter", lambda: limiter)
    monkeypatch.setattr(chats, "_active_chat_sync_service", lambda *_args: None)
    return TestClient(app, raise_server_exceptions=False)


def _create(client, character):
    return client.post(
        "/api/v1/chats/",
        json={
            "character_id": str(character),
            "state": "in-progress",
            "source": "webui-character-chat",
            "scope_type": "global",
        },
    )


def _foreign(owners):
    # Keep the foreign ID absent from the other user's SQLite file too.
    owners.first.add_character_card({"name": "First owner padding"})
    return owners.first.add_character_card(
        {"name": "Private owner-one archivist", "system_prompt": "Owner-one secret", "tags": ["private_owner"]}
    )


def test_default_bootstrap_returns_the_current_owners_character(owners):
    _first, second = _seed_defaults(owners)
    card = owners.second.get_character_card_by_id(second)
    assert card["name"] == deps.DEFAULT_CHARACTER_NAME
    assert card["client_id"] == "2"
    assert chacha_db_provider.ensure_default_character(owners.second) == second


def test_visible_bootstrap_default_can_create_a_character_chat(owners, monkeypatch):
    _first, second = _seed_defaults(owners)
    with _client(owners.second, monkeypatch) as client:
        detail = client.get(f"/api/v1/characters/{second}")
        assert detail.status_code == 200, detail.text
        response = _create(client, second)
    assert response.status_code == 201, response.text
    stored = owners.second.get_conversation_by_id(response.json()["id"])
    assert stored["client_id"] == "2"
    assert stored["character_id"] == second


def test_user_created_owned_character_can_create_chat(owners, monkeypatch):
    character = owners.second.add_character_card({"name": "Alice archivist", "first_message": "Hello Alice"})
    owners.second.close_connection()
    with _client(owners.second, monkeypatch) as client:
        response = _create(client, character)
    assert response.status_code == 201, response.text
    assert owners.second.get_conversation_by_id(response.json()["id"])["client_id"] == "2"


@pytest.mark.parametrize("route", ["detail", "list", "query"])
def test_character_routes_do_not_expose_another_owners_card(owners, monkeypatch, route):
    foreign = _foreign(owners)
    owners.first.close_connection()
    with _client(owners.second, monkeypatch) as client:
        if route == "detail":
            response = client.get(f"/api/v1/characters/{foreign}")
            assert response.status_code == 404, response.text
        else:
            path = "/api/v1/characters/" if route == "list" else "/api/v1/characters/query"
            response = client.get(path)
            assert response.status_code == 200, response.text
            rows = response.json() if route == "list" else response.json()["items"]
            assert "Private owner-one archivist" not in [row["name"] for row in rows]


def test_default_name_lookup_cannot_reuse_another_owners_character(owners):
    owners.first.add_character_card({"name": "Private same-name lookup"})
    owners.first.close_connection()
    assert owners.second.get_character_card_by_name("Private same-name lookup") is None


def test_two_owners_can_create_the_same_character_name(owners):
    first = owners.first.add_character_card({"name": "Shared display name"})
    second = owners.second.add_character_card({"name": "Shared display name"})
    assert owners.first.get_character_card_by_id(first)["client_id"] == "1"
    assert owners.second.get_character_card_by_id(second)["client_id"] == "2"


@pytest.mark.parametrize("kind", ["missing", "deleted", "foreign"])
def test_unavailable_character_cannot_create_a_partial_chat(owners, monkeypatch, kind):
    character = 99999
    if kind == "foreign":
        character = _foreign(owners)
        owners.first.close_connection()
    elif kind == "deleted":
        character = owners.second.add_character_card({"name": "Deleted Alice character"})
        assert owners.second.soft_delete_character_card(character, expected_version=1)
    owners.second.close_connection()
    with _client(owners.second, monkeypatch) as client:
        response = _create(client, character)
    assert response.status_code in {400, 404}, response.text
    assert owners.second.count_conversations_for_user("2") == 0


def test_foreign_character_update_cannot_transfer_ownership(owners, monkeypatch):
    foreign = _foreign(owners)
    before = owners.first.get_character_card_by_id(foreign)
    owners.first.close_connection()
    with _client(owners.second, monkeypatch) as client:
        response = client.put(
            f"/api/v1/characters/{foreign}",
            params={"expected_version": 1},
            json={"description": "Unauthorized replacement"},
        )
    after = owners.first.get_character_card_by_id(foreign)
    assert after == before
    assert response.status_code == 404, response.text


@pytest.mark.parametrize("operation", ["batch", "setup-id", "setup-query", "fts", "tags"])
def test_other_character_read_paths_exclude_foreign_cards(owners, operation):
    foreign = _foreign(owners)
    owners.first.close_connection()
    db = owners.second
    if operation == "batch":
        assert foreign not in db.get_character_cards_by_ids([foreign])
    elif operation == "setup-id":
        assert db.get_character_setup_option_by_id(foreign) is None
    elif operation == "setup-query":
        rows, count = db.query_character_setup_options(query="Private owner-one archivist")
        assert rows == [] and count == 0
    elif operation == "fts":
        assert db.search_character_cards("archivist") == []
    else:
        assert db.search_character_cards_by_tags(["private_owner"]) == []


@pytest.mark.parametrize("operation", ["delete", "restore"])
def test_foreign_card_lifecycle_cannot_change_state_or_owner(owners, operation):
    foreign = _foreign(owners)
    version = 1
    if operation == "restore":
        assert owners.first.soft_delete_character_card(foreign, expected_version=1)
        version = 2
    before = owners.first.get_character_card_by_id(foreign, include_deleted=True)
    owners.first.close_connection()
    method = owners.second.soft_delete_character_card if operation == "delete" else owners.second.restore_character_card
    try:
        result = method(foreign, expected_version=version)
    except ConflictError:
        result = None
    assert owners.first.get_character_card_by_id(foreign, include_deleted=True) == before
    assert result is not True


@pytest.mark.parametrize("operation", ["get", "list", "search", "add", "update", "delete"])
def test_exemplar_child_paths_preserve_parent_ownership(owners, operation):
    foreign = _foreign(owners)
    exemplar = owners.first.add_character_exemplar(foreign, {"text": "Private exemplar"})
    before = owners.first.get_character_exemplar_by_id(foreign, exemplar["id"], include_deleted=True)
    owners.first.close_connection()
    db = owners.second
    if operation == "get":
        assert db.get_character_exemplar_by_id(foreign, exemplar["id"]) is None
    elif operation == "list":
        assert db.list_character_exemplars(foreign) == []
    elif operation == "search":
        assert db.search_character_exemplars(foreign, query="Private", emotion="other", scenario="other") == ([], 0)
    elif operation == "add":
        with pytest.raises(InputError):
            db.add_character_exemplar(foreign, {"text": "Injected exemplar"})
    elif operation == "update":
        assert db.update_character_exemplar(foreign, exemplar["id"], {"text": "Replaced"}) is None
    else:
        assert db.soft_delete_character_exemplar(foreign, exemplar["id"]) is False
    assert owners.first.get_character_exemplar_by_id(foreign, exemplar["id"], include_deleted=True) == before


def test_owned_card_and_exemplar_lifecycle_is_preserved(owners):
    db = owners.second
    character = db.add_character_card({"name": "Owned lifecycle"})
    exemplar = db.add_character_exemplar(character, {"text": "Original"})
    assert db.update_character_card(character, {"description": "Owned edit"}, expected_version=1)
    assert db.update_character_exemplar(character, exemplar["id"], {"text": "Updated"})["text"] == "Updated"
    assert db.get_character_exemplar_by_id(character, exemplar["id"])["text"] == "Updated"
    assert db.soft_delete_character_exemplar(character, exemplar["id"])
    assert db.get_character_exemplar_by_id(character, exemplar["id"]) is None
    assert db.soft_delete_character_card(character, expected_version=2)
    assert db.restore_character_card(character, expected_version=3)
    card = db.get_character_card_by_id(character)
    assert (card["client_id"], card["version"], card["description"]) == ("2", 4, "Owned edit")


def test_character_writes_remain_owned_by_the_callers_transaction(owners):
    db = owners.second
    character = db.add_character_card({"name": "Caller transaction"})
    before = db.get_character_card_by_id(character)
    db.close_connection()
    with pytest.raises(RuntimeError, match="caller rollback"):
        with db.transaction():
            assert db.update_character_card(character, {"description": "Rollback"}, expected_version=1)
            db.add_character_exemplar(character, {"text": "Rollback exemplar"})
            assert db.get_character_card_by_id(character)["description"] == "Rollback"
            raise RuntimeError("caller rollback")
    assert db.get_character_card_by_id(character) == before
    assert db.list_character_exemplars(character) == []


@pytest.mark.parametrize("existing_file", [False, True])
def test_sqlite_shared_file_preserves_sync_client_semantics(tmp_path, existing_file):
    """A SQLite client_id identifies the last syncing device, not a separate tenant.

    Opening ``second`` issues DDL on the shared file; ``first``'s next write must
    still see its tables (SQLite otherwise fails it with "no such table").
    """
    path = tmp_path / "single-owner.db"
    if existing_file:
        CharactersRAGDB(path, client_id="device-seed").close_connection()
    first = CharactersRAGDB(path, client_id="device-first")
    second = CharactersRAGDB(path, client_id="device-second")
    try:
        character = first.add_character_card({"name": "Shared per-user file"})
        assert second.get_character_card_by_id(character)["client_id"] == "device-first"
        assert second.update_character_card(character, {"description": "Device edit"}, expected_version=1)
        edited = first.get_character_card_by_id(character)
        assert (edited["client_id"], edited["description"], edited["version"]) == ("device-second", "Device edit", 2)
        reopened = CharactersRAGDB(path, client_id="device-reopened")
        try:
            assert reopened.get_character_card_by_id(character) == edited
        finally:
            reopened.close_all_connections()
    finally:
        first.close_all_connections()
        second.close_all_connections()


def test_deleted_reads_and_bulk_tag_changes_still_exclude_foreign_cards(owners):
    foreign = _foreign(owners)
    exemplar = owners.first.add_character_exemplar(foreign, {"text": "Deleted foreign child"})
    assert owners.first.soft_delete_character_exemplar(foreign, exemplar["id"])
    assert owners.first.soft_delete_character_card(foreign, expected_version=1)
    before = owners.first.get_character_card_by_id(foreign, include_deleted=True)
    owners.first.close_connection()
    db = owners.second
    assert db.get_character_card_by_id(foreign, include_deleted=True) is None
    assert db.get_character_card_by_name(before["name"], include_deleted=True) is None
    assert foreign not in db.get_character_cards_by_ids([foreign], include_deleted=True)
    assert db.get_character_setup_option_by_id(foreign, include_deleted=True) is None
    assert db.get_character_exemplar_by_id(foreign, exemplar["id"], include_deleted=True) is None
    assert db.search_character_exemplars(foreign) == ([], 0)
    result = db.manage_character_tags(operation="rename", source_tag="private_owner", target_tag="changed")
    assert result["updated_count"] == 0
    assert owners.first.get_character_card_by_id(foreign, include_deleted=True) == before


def test_owned_query_setup_tags_and_noop_keep_current_semantics(owners):
    db = owners.second
    character = db.add_character_card({"name": "Owned searchable Citrine", "tags": ["owned_tag"]})
    assert db.update_character_card(character, {}, expected_version=999)
    assert db.get_character_card_by_id(character)["version"] == 1
    assert character in db.get_character_cards_by_ids([character])
    assert db.get_character_setup_option_by_id(character)["id"] == character
    rows, count = db.query_character_setup_options(query="Citrine")
    assert count == 1 and rows[0]["id"] == character
    assert db.search_character_cards("Citrine")[0]["id"] == character
    result = db.manage_character_tags(operation="rename", source_tag="owned_tag", target_tag="renamed")
    assert result["updated_count"] == 1
    assert db.search_character_cards_by_tags(["renamed"])[0]["id"] == character


def test_created_behavior_snapshot_survives_later_owned_card_edits(owners, monkeypatch):
    db = owners.second
    character = db.add_character_card({"name": "Frozen Citrine", "system_prompt": "Original frozen instruction"})
    db.close_connection()
    with _client(db, monkeypatch) as client:
        response = _create(client, character)
    assert response.status_code == 201, response.text
    conversation = response.json()["id"]
    before = db.execute_query("SELECT canonical_json FROM conversation_behavior_snapshots WHERE conversation_id = ?", (conversation,), read_only=True).fetchone()["canonical_json"]
    assert "Original frozen instruction" in before
    assert db.update_character_card(character, {"system_prompt": "Changed instruction"}, expected_version=1)
    after = db.execute_query("SELECT canonical_json FROM conversation_behavior_snapshots WHERE conversation_id = ?", (conversation,), read_only=True).fetchone()["canonical_json"]
    assert after == before


def test_postgres_foreign_noop_and_stale_parent_preflight_do_not_authorize_writes(pg_database_config, tmp_path, monkeypatch):
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    first = CharactersRAGDB(tmp_path / "first.db", client_id="1", backend=backend)
    second = CharactersRAGDB(tmp_path / "second.db", client_id="2", backend=backend)
    try:
        character = first.add_character_card({"name": "Stale parent preflight"})
        row = first.get_character_card_by_id(character)
        first.close_connection()
        with pytest.raises(ConflictError):
            second.update_character_card(character, {}, expected_version=1)
        # Simulate a parent result read before an ownership change: INSERT must still guard it.
        monkeypatch.setattr(second.character_store, "get_character_card_by_id", lambda *_args, **_kwargs: row)
        with pytest.raises(InputError):
            second.add_character_exemplar(character, {"text": "Must not be inserted"})
        assert first.list_character_exemplars(character) == []
        assert first.get_character_card_by_id(character) == row
    finally:
        first.close_all_connections()
        second.close_all_connections()
        backend.get_pool().close_all()


@pytest.mark.parametrize("use_postgres", [False, pytest.param(True, marks=pytest.mark.postgres)], ids=["sqlite", "postgres"])
@pytest.mark.asyncio
async def test_real_cold_dependency_bootstrap_list_and_factory_share_owner(request, tmp_path, monkeypatch, use_postgres):
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    import httpx

    from tldw_Server_API.app.core.DB_Management import ChaChaNotes_DB as db_module
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
    from tldw_Server_API.app.core.DB_Management.chacha.runtime import ChaChaRuntimeManager
    from tldw_Server_API.app.core.Utils.app_services import app_services
    from tldw_Server_API.app.main import app as main_app

    backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config")) if use_postgres else None
    monkeypatch.setattr(db_module, "get_content_backend", lambda _config: backend)
    monkeypatch.setattr(deps.DatabasePaths, "get_user_base_directory", staticmethod(lambda user: tmp_path / str(user)))
    monkeypatch.setattr(deps.DatabasePaths, "get_chacha_db_path", staticmethod(lambda user: tmp_path / str(user) / "ChaChaNotes.db"))
    runtime = ChaChaRuntimeManager(max_cached=4)
    cache = runtime._instances
    monkeypatch.setattr(app_services(), "chacha_runtime", runtime)
    monkeypatch.delitem(main_app.dependency_overrides, deps.get_chacha_db_for_user, raising=False)
    executor = ThreadPoolExecutor(max_workers=2)
    monkeypatch.setattr(runtime, "executor", lambda: executor)
    monkeypatch.setattr(chats, "get_character_rate_limiter", lambda: CharacterRateLimiter(enabled=False, max_chats_per_user=100))
    monkeypatch.setattr(chats, "_active_chat_sync_service", lambda *_args: None)
    principal = {"id": 1}
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(characters.router, prefix="/api/v1/characters")
    app.include_router(chats.router, prefix="/api/v1/chats")
    app.dependency_overrides[deps.get_request_user] = lambda: SimpleNamespace(id=principal["id"])
    app.dependency_overrides[chats.get_request_user] = lambda: SimpleNamespace(id=principal["id"])
    app.dependency_overrides[chats.require_expected_user] = lambda: None
    defaults = []
    try:
        assert not cache
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://test") as client:
            for user in (1, 2):
                principal["id"] = user
                cold = await client.get("/api/v1/characters/")
                assert cold.status_code == 200, cold.text
                if runtime._tasks:
                    await asyncio.gather(*tuple(runtime._tasks))
                listed = await client.get("/api/v1/characters/")
                assert listed.status_code == 200, listed.text
                default = next(card for card in listed.json() if card["name"] == deps.DEFAULT_CHARACTER_NAME)
                defaults.append(default["id"])
                db = cache[str(tmp_path / str(user))]
                assert db.client_id == str(user)
                assert db.get_character_card_by_id(default["id"])["client_id"] == str(user)
                db.close_connection()
                response = await client.post("/api/v1/chats/", json={"character_id": str(default["id"]), "state": "in-progress", "source": "webui-character-chat", "scope_type": "global"})
                assert response.status_code == 201, response.text
            assert len(cache) == 2
            if use_postgres:
                assert defaults[0] != defaults[1]
    finally:
        if runtime._tasks:
            await asyncio.gather(*tuple(runtime._tasks))
        executor.shutdown(wait=True)
        for db in tuple(cache.values()):
            db.close_all_connections()
        cache.clear()
        if backend is not None:
            backend.get_pool().close_all()


def _fill_catalog(db, count: int) -> None:
    """Create many case variants in one statement, without bypassing sync or FTS triggers."""
    with db.transaction() as conn:
        conn.execute(
            "WITH RECURSIVE seq(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM seq WHERE n < ?) "
            "INSERT INTO character_cards (name, tags, client_id) "
            "SELECT 'Middle ' || CAST(n AS TEXT), ?, ? FROM seq",
            (count, '["SOURCE"]', db.client_id),
        )


def _catalog_pages(db, monkeypatch):
    """Capture page sizes, selected columns and portrait transfer at the storage boundary."""
    execute = db.execute_query
    pages = []

    def traced(sql, *args, **kwargs):
        cursor = execute(sql, *args, **kwargs)
        if "from character_cards" not in sql.lower() or "limit" not in sql.lower():
            return cursor

        def fetchall():
            rows = cursor.fetchall()
            if rows:
                pages.append((len(rows), set(rows[0].keys()), sum(len(dict(r).get("image") or b"") for r in rows)))
            return rows

        return SimpleNamespace(fetchall=fetchall)

    monkeypatch.setattr(db, "execute_query", traced)
    return pages


def test_catalog_exact_tags_page_across_old_window(owners, monkeypatch):
    import base64
    import json

    db = owners.first
    owners.second.add_character_card({"name": "Foreign", "tags": ["source"]})
    owners.second.close_connection()
    first = db.add_character_card({"name": "A", "tags": ["source", "literal%_"]})
    deleted = db.add_character_card({"name": "B", "tags": ["source"]})
    db.soft_delete_character_card(deleted, expected_version=1)
    db.add_character_card({"name": "C", "tags": ["literalXY"]})
    db.add_character_card({"name": "D", "tags": "[malformed"})
    _fill_catalog(db, 1001)
    legacy = db.add_character_card({"name": "Y", "tags": json.dumps(json.dumps(["escaped"]))})
    last = db.add_character_card({"name": "Z", "tags": ["source", "literal%_", "late"], "image": b"portrait"})
    db.close_connection()
    pages = _catalog_pages(db, monkeypatch)
    with _client(db, monkeypatch) as client:

        def search(**params):
            response = client.get("/api/v1/characters/filter", params=params)
            assert response.status_code == 200, response.text
            return response.json()

        hits = search(tags=["source", "literal%_", "source"], match_all=True, offset=1, limit=1)
        assert [c["id"] for c in hits] == [last]
        assert hits[0]["image_base64"] == base64.b64encode(b"portrait").decode()
        assert [c["id"] for c in search(tags=["absent", "literal%_"])] == [first, last]
        assert [c["id"] for c in search(tags=["late"])] == [last]
        assert [c["id"] for c in search(tags=["escaped"])] == [legacy]
        assert [c["id"] for c in search(limit=1)] == [first]
    assert [size for size, fields, _ in pages if "image" in fields] == [1, 2, 1, 1, 1]


def test_catalog_bulk_merge_uses_bounded_rows_and_reports_conflicts(owners, monkeypatch):
    db = owners.first
    foreign = owners.second.add_character_card({"name": "Foreign", "tags": ["source"]})
    owners.second.close_connection()
    first = db.add_character_card({"name": "A", "tags": ["source", "target", "keep"]})
    deleted = db.add_character_card({"name": "Deleted", "tags": ["source"]})
    db.soft_delete_character_card(deleted, expected_version=1)
    _fill_catalog(db, 10001)
    conflict = db.add_character_card({"name": "Y", "tags": ["source"]})
    last = db.add_character_card({"name": "Z", "tags": "source", "image": b"portrait"})
    db.close_connection()
    update = db.character_store.update_character_card
    seen = []

    def checked(card_id, changes, *, expected_version):
        seen.append((card_id, expected_version))
        if card_id == conflict:
            raise ConflictError("stale version", entity="character_cards", entity_id=conflict)
        return update(card_id, changes, expected_version=expected_version)

    monkeypatch.setattr(db.character_store, "update_character_card", checked)
    pages = _catalog_pages(db, monkeypatch)
    with _client(db, monkeypatch) as client:
        response = client.post(
            "/api/v1/characters/tags/operations",
            json={"operation": "merge", "source_tag": "source", "target_tag": "target"},
        )
    assert response.status_code == 200, response.text
    result = response.json()
    assert (result["matched_count"], result["updated_count"], result["failed_count"]) == (3, 2, 1)
    assert result["updated_character_ids"] == [first, last]
    assert result["failed_character_ids"] == [conflict]
    assert seen == [(first, 1), (conflict, 1), (last, 1)]
    assert pages and all(n <= 512 and keys == {"id", "tags", "version"} for n, keys, _ in pages)
    assert db.get_character_card_by_id(first)["tags"] == ["target", "keep"]
    assert db.get_character_card_by_id(last)["tags"] == ["target"]
    assert owners.second.get_character_card_by_id(foreign)["tags"] == ["source"]


def test_catalog_query_reads_portrait_only_when_requested(owners, monkeypatch):
    import base64

    db = owners.first
    portrait = b"p" * (512 * 1024)
    for name, image in (("A", None), ("B", b""), ("C", portrait), ("D", portrait)):
        db.add_character_card(
            {"name": name, "image": image, "creator": "Artist", "tags": ["art"], "extensions": {"version": 1}}
        )
    db.close_connection()
    pages = _catalog_pages(db, monkeypatch)
    with _client(db, monkeypatch) as client:
        light = client.get("/api/v1/characters/query", params={"creator": "Artist"})
        full = client.get("/api/v1/characters/query", params={"creator": "Artist", "include_image_base64": True})
    assert light.status_code == full.status_code == 200
    expected = full.json()
    assert [row["name"] for row in expected["items"]] == list("ABCD")
    assert [row["image_present"] for row in expected["items"]] == [False, False, True, True]
    for row in expected["items"]:
        assert row["image_base64"] == (base64.b64encode(portrait).decode() if row["image_present"] else None)
        row["image_base64"] = None
    assert light.json() == expected
    assert expected["total"] == 4
    assert [byte_count for _, _, byte_count in pages] == [0, len(portrait) * 2]
    assert "image" not in pages[0][1]


@pytest.mark.postgres
def test_catalog_pre16_postgres_guard_allows_escaped_tags(pg_database_config, tmp_path, monkeypatch):
    """Exercise the legacy JSON syntax on the real server even if it also supports IS JSON."""
    import json

    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = CharactersRAGDB(tmp_path / "cards.db", client_id="1", backend=backend)
    try:
        tags = ['quoted "name"', "path\\folder", "日本語", "punctuation%_"]
        db.add_character_card({"name": "Broken", "tags": "[not json]"})
        expected = db.add_character_card({"name": "Good", "tags": tags})
        legacy = db.add_character_card({"name": "Legacy", "tags": json.dumps(json.dumps(tags))})
        info = db.get_connection()._connection.info
        monkeypatch.setattr(type(info), "server_version", property(lambda self: 150000))
        results = db.list_character_cards(tags=tags, match_all=True)
        assert [card["id"] for card in results] == [expected, legacy]
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()


@pytest.fixture
def character_upload():
    """A valid V1 card for the import route."""
    card = b'{"name":"Imported","description":"D","personality":"P","scenario":"S","first_mes":"F","mes_example":"M"}'
    return {"character_file": ("card.json", card, "application/json")}


def test_create_and_import_compete_for_one_active_slot(owners, monkeypatch, character_upload):
    """The two requests reach the same owner's insert together on separate connections."""
    db = owners.second
    owners.first.add_character_card({"name": "Other owner"})
    owners.first.close_connection()
    deleted = db.add_character_card({"name": "Old card"})
    assert db.soft_delete_character_card(deleted, expected_version=1)
    existing = len(db.list_character_cards())
    db.close_connection()
    limiter = CharacterRateLimiter(enabled=False, max_characters=existing + 1)
    monkeypatch.setattr(character_rate_limiter, "get_character_rate_limiter", lambda: limiter)
    ready = Barrier(2, timeout=10)
    add = db.add_character_card
    add_calls = 0

    def simultaneous_add(*args, **kwargs):
        nonlocal add_calls
        add_calls += 1
        ready.wait()
        return add(*args, **kwargs)

    monkeypatch.setattr(db, "add_character_card", simultaneous_add)
    with _client(db, monkeypatch) as creator, _client(db, monkeypatch) as importer, ThreadPoolExecutor(2) as pool:
        create = pool.submit(creator.post, "/api/v1/characters/", json={"name": "Created"})
        upload = pool.submit(importer.post, "/api/v1/characters/import", files=character_upload)
        responses = [create.result(), upload.result()]

    assert add_calls == 2
    assert sorted(r.status_code for r in responses) == [201, 403], [r.text for r in responses]
    assert len(db.list_character_cards()) == existing + 1


@pytest.mark.parametrize("route", ["create", "import"])
def test_character_limit_above_ten_thousand_counts_without_loading_cards(
    tmp_path, monkeypatch, character_upload, route
):
    """All sync devices in a SQLite file count, even above the old list ceiling."""
    db = CharactersRAGDB(tmp_path / "large.db", client_id="2")
    try:
        with db.transaction() as conn:
            existing = conn.execute("SELECT COUNT(*) FROM character_cards WHERE deleted = 0").fetchone()[0]
            conn.executemany(
                "INSERT INTO character_cards(name, client_id) VALUES (?, 'another-device')",
                ((f"Card {i}",) for i in range(10001 - existing)),
            )
        db.close_connection()
        limiter = CharacterRateLimiter(enabled=False, max_characters=10001)
        monkeypatch.setattr(character_rate_limiter, "get_character_rate_limiter", lambda: limiter)
        queries = []
        connect = db.get_connection

        def trace_connection():
            connection = connect()
            connection.set_trace_callback(queries.append)
            return connection

        monkeypatch.setattr(db, "get_connection", trace_connection)
        with _client(db, monkeypatch) as client:
            if route == "import":
                response = client.post("/api/v1/characters/import", files=character_upload)
            else:
                response = client.post("/api/v1/characters/", json={"name": "Over quota"})
        assert response.status_code == 403, response.text
        assert response.json()["detail"] == "Character limit exceeded. Maximum 10001 characters allowed."
        reads = [q.lower() for q in queries if "from character_cards" in q.lower() and "name =" not in q.lower()]
        assert len(reads) == 1 and reads[0].startswith("select count(*)"), reads
    finally:
        db.close_all_connections()


def test_restore_requires_a_free_active_slot_after_import(owners, monkeypatch, character_upload):
    """A refused restore keeps its deleted version until the owner frees capacity."""
    db = owners.second
    deleted = db.add_character_card({"name": "Original"})
    assert db.soft_delete_character_card(deleted, expected_version=1)
    maximum = len(db.list_character_cards()) + 1
    db.close_connection()
    limiter = CharacterRateLimiter(enabled=False, max_characters=maximum)
    monkeypatch.setattr(character_rate_limiter, "get_character_rate_limiter", lambda: limiter)
    restore = f"/api/v1/characters/{deleted}/restore"
    with _client(db, monkeypatch) as client:
        imported = client.post("/api/v1/characters/import", files=character_upload)
        assert imported.status_code == 201, imported.text
        stale = client.post(restore, params={"expected_version": 1})
        assert stale.status_code == 409, stale.text
        denied = client.post(restore, params={"expected_version": 2})
        assert denied.status_code == 403, denied.text
        assert denied.json()["detail"] == f"Character limit exceeded. Maximum {maximum} characters allowed."
        removed = client.delete(f"/api/v1/characters/{imported.json()['id']}", params={"expected_version": 1})
        assert removed.status_code == 200, removed.text
        restored = client.post(restore, params={"expected_version": 2})
        assert restored.status_code == 200, restored.text
        assert restored.json()["version"] == 3
    assert len(db.list_character_cards()) == maximum
