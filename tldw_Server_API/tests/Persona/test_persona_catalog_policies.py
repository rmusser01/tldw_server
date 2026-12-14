"""Catalog policy reads stay bounded and preserve the single-profile projection."""

import asyncio

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import persona
from tldw_Server_API.app.core import feature_flags
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.integration
CATALOG = "/api/v1/persona/catalog"


@pytest.fixture(params=["sqlite", "postgres"])
def catalog_api(request, tmp_path, monkeypatch):
    """Mount the route against the real per-user store and checkout middleware."""
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = CharactersRAGDB(tmp_path / "catalog.db", client_id="1", backend=backend)
    monkeypatch.setattr(feature_flags, "is_persona_enabled", lambda: True)
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(persona.router, prefix="/api/v1/persona")
    app.dependency_overrides[get_request_user] = lambda: User(id=1, username="catalog-owner", is_active=True)
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    try:
        with TestClient(app) as client:
            yield db, client
    finally:
        db.close_all_connections()
        if backend is not None:
            backend.get_pool().close_all()


@pytest.mark.parametrize("size", [1, 200])
def test_policy_reads_cover_only_the_loaded_page(catalog_api, monkeypatch, size):
    db, client = catalog_api
    for n in range(size):
        db.create_persona_profile({"id": f"p{n}", "user_id": "1", "name": f"Profile {n}"})
    db.create_persona_profile({"id": "inactive", "user_id": "1", "name": "Inactive", "is_active": False})
    db.create_persona_profile({"id": "deleted", "user_id": "1", "name": "Deleted", "deleted": True})
    db.create_persona_profile({"id": "foreign", "user_id": "2", "name": "Profile 0"})
    db.replace_persona_policy_rules(
        persona_id="foreign", user_id="2", rules=[{"rule_kind": "mcp_tool", "rule_name": "foreign-only"}]
    )

    calls = []
    execute = db.execute_query

    def record(query, params=(), **kwargs):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            on_loop = False
        else:
            on_loop = True
        calls.append((query, params, on_loop))
        return execute(query, params, **kwargs)

    def check_page():
        visible = [row["id"] for row in db.list_persona_profiles(user_id="1", active_only=True, limit=200)]
        assert len(visible) == size
        assert not {"deleted", "inactive", "foreign"}.intersection(visible)
        calls.clear()
        with monkeypatch.context() as patch:
            patch.setattr(db, "execute_query", record)
            response = client.get(CATALOG)
        assert response.status_code == 200, response.text
        assert [item["id"] for item in response.json()] == visible
        assert len(calls) <= 3
        assert not any(on_loop for _, _, on_loop in calls)
        policies = [params for query, params, _ in calls if "persona_policy_rules" in query]
        assert len(policies) == 1
        assert policies[0][0] == "1"
        assert sorted(policies[0][1:]) == sorted(visible)

    check_page()
    if size == 200:
        db.create_persona_profile({"id": "overflow", "user_id": "1", "name": "Extra"})
        check_page()


def test_catalog_matches_single_profile_rules_and_empty_capabilities(catalog_api):
    db, client = catalog_api
    for pid, owner in [("mixed", "1"), ("empty", "1"), ("other", "2")]:
        db.create_persona_profile({"id": pid, "user_id": owner, "name": "Empty" if pid == "empty" else "Twin"})
        db.replace_persona_policy_rules(
            persona_id=pid, user_id=owner, rules=[{"rule_kind": "mcp_tool", "rule_name": f"{pid}-old"}]
        )
    db.replace_persona_policy_rules(persona_id="empty", user_id="1", rules=[])
    db.replace_persona_policy_rules(
        persona_id="mixed",
        user_id="1",
        rules=[
            {"rule_kind": "skill", "rule_name": "collect"},
            {"rule_kind": "mcp_tool", "rule_name": "z-last"},
            {"rule_kind": "mcp_tool", "rule_name": "blocked", "allowed": False},
            {"rule_kind": "mcp_tool", "rule_name": "a-first"},
        ],
    )
    grouped = db.list_persona_policy_rules_for_personas(persona_ids=["mixed", "empty", "other"], user_id="1")
    assert grouped == {"mixed": db.list_persona_policy_rules(persona_id="mixed", user_id="1"), "empty": [], "other": []}
    response = client.get(CATALOG)
    assert response.status_code == 200, response.text
    cards = {card["id"]: card for card in response.json()}
    assert set(cards) == {"mixed", "empty"}
    assert cards["mixed"]["default_tools"] == ["a-first", "z-last"]
    assert cards["mixed"]["capabilities"] == ["agentic", "mcp", "skills", "mcp_tools_configured", "skills_configured"]
    assert cards["empty"]["default_tools"] == ["ingest_url", "rag_search", "summarize"]
    assert cards["empty"]["capabilities"] == ["agentic", "mcp", "skills"]


def test_catalog_bootstraps_once_and_projects_the_default_rules(catalog_api):
    db, client = catalog_api
    first = client.get(CATALOG)
    assert first.status_code == 200, first.text
    [card] = first.json()
    [stored] = db.list_persona_profiles(user_id="1")
    assert card["id"] == stored["id"]
    assert card["name"] == "Research Assistant"
    assert card["default_tools"] == ["chats.search", "media.search", "notes.create", "notes.search"]
    assert card["capabilities"] == ["agentic", "mcp", "skills", "mcp_tools_configured"]
    assert client.get(CATALOG).json() == first.json()
