"""Workflow prompt actions against the same owner-scoped store served by the prompts API."""

from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.API_Deps import Prompts_DB_Deps as deps
from tldw_Server_API.app.api.v1.endpoints import prompts
from tldw_Server_API.app.core.AuthNZ import User_DB_Handling as auth
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.Prompts_DB import PromptsDatabase
from tldw_Server_API.app.core.Prompt_Management import Prompts_Interop
from tldw_Server_API.app.core.Workflows.adapters.knowledge import crud
from tldw_Server_API.tests.prompt_studio.test_structured_prompt_versions import _make_prompt_definition_payload

pytestmark = pytest.mark.asyncio


@pytest.fixture
async def library(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "owners"))
    monkeypatch.setattr(crud, "is_test_mode", lambda: False)
    monkeypatch.setattr(deps, "is_test_mode", lambda: False)
    monkeypatch.setattr(auth, "is_single_user_mode", lambda: False)
    monkeypatch.setattr(Prompts_Interop, "_db_instance", None)
    monkeypatch.setattr(Prompts_Interop, "_db_path_global", None)
    monkeypatch.setattr(Prompts_Interop, "_client_id_global", None)
    requester = SimpleNamespace(user=41)
    app = FastAPI()
    app.include_router(prompts.router, prefix="/api/v1/prompts")
    app.dependency_overrides[deps.get_request_user] = lambda: auth.User(id=requester.user, username="workflow-owner")
    app.dependency_overrides[prompts.verify_prompts_user] = lambda: True
    app.dependency_overrides[prompts.require_expected_user_if_present] = lambda: None
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api:
        yield api, requester
    await deps.close_all_cached_prompts_db_instances()
    if Prompts_Interop.is_initialized():
        Prompts_Interop.get_db_instance().close()


async def run(owner, action, **fields):
    spec = crud.registry.get_spec("prompts")
    config = spec.config_model.model_validate({"action": action, **fields}).model_dump(exclude_unset=True)
    return await crud.registry.get_adapter("prompts")(config, {"user_id": owner, "inputs": {"user_id": 99}})


async def test_advertised_actions_use_the_owner_api_library_and_content(library):
    api, requester = library
    docs = {}
    for owner in (41, 52):
        requester.user = owner
        body = f" body for {owner} \n"
        created = await run(owner, "create", name="same name", content=body, description="a description")
        assert created["success"]
        pid = str(created["prompt"]["id"])
        docs[owner] = created["prompt"]["uuid"]
        read = await run(owner, "read", prompt_id=pid)
        assert read["prompt"]["user_prompt"] == body
        assert read["prompt"]["details"] == "a description"
        assert (await run(owner, "get", uuid=docs[owner]))["prompt"]["uuid"] == docs[owner]
        response = await api.get("/api/v1/prompts/" + docs[owner])
        assert response.status_code == 200 and response.json()["user_prompt"] == body
        changed = await run(owner, "update", prompt_id=pid, content="updated text", description="updated description")
        assert changed["success"]
        assert (await api.get("/api/v1/prompts/" + docs[owner])).json()["details"] == "updated description"
        assert (await api.get("/api/v1/prompts/" + docs[owner])).json()["user_prompt"] == "updated text"
        assert (await run(owner, "search", query="updated"))["total"] == 1

    assert docs[41] != docs[52]
    assert (await api.get("/api/v1/prompts/" + docs[41])).status_code == 404
    assert (await run(52, "get", uuid=docs[41]))["error"] == "prompt_not_found"
    assert (await run(41, "delete", uuid=docs[41]))["success"]
    requester.user = 41
    assert (await api.get("/api/v1/prompts/" + docs[41])).status_code == 404
    requester.user = 52
    assert (await api.get("/api/v1/prompts/" + docs[52])).status_code == 200


@pytest.mark.parametrize("invalid_owner", [None, "", "not-an-owner", 0, True, 41.5])
async def test_untrusted_input_cannot_select_a_library_without_a_run_owner(library, tmp_path, invalid_owner):
    result = await crud.run_prompts_adapter(
        {"action": "create", "name": "unowned", "user_id": 73}, {"user_id": invalid_owner, "inputs": {"user_id": 99}}
    )
    assert result.get("error") and not result.get("success")
    assert not list(tmp_path.rglob("*.sqlite")) and not list(tmp_path.rglob("prompts.db"))


async def test_single_user_fallback_opens_the_single_user_api_library(library, monkeypatch):
    api, requester = library
    monkeypatch.setattr(auth, "is_single_user_mode", lambda: True)
    monkeypatch.setattr(DatabasePaths, "get_single_user_id", staticmethod(lambda: 61))
    requester.user = 61
    result = await run(None, "create", name="only owner", user_prompt="legacy field", content="alias")
    assert result["success"]
    response = await api.get("/api/v1/prompts/" + result["prompt"]["uuid"])
    assert response.status_code == 200 and response.json()["user_prompt"] == "legacy field"


async def test_list_preserves_requested_page_and_numerical_totals(library):
    db = PromptsDatabase(str(DatabasePaths.get_prompts_db_path(41)), client_id="pagination")
    try:
        empty = await run(41, "list", page=4, limit=3)
        assert empty == {"prompts": [], "total": 0, "total_pages": 0, "page": 4}
        for i in range(7):
            db.add_prompt(f"Prompt {i}", None, None, None, "body")
        expected, _, _, _ = db.list_prompts(page=2, per_page=3)
        listing = await run(41, "list", page=2, limit=3)
        assert (listing["total"], listing["total_pages"], listing["page"]) == (7, 3, 2)
        assert [p["id"] for p in listing["prompts"]] == [p["id"] for p in expected]
        assert listing == await run(41, "list", page=2, limit=3)
    finally:
        db.close()


async def test_identity_updates_preserve_structure_keywords_and_conflicting_records(library):
    api, _ = library
    db = PromptsDatabase(str(DatabasePaths.get_prompts_db_path(41)), client_id="structured")
    try:
        pid, uid, _ = db.add_prompt(
            "Original",
            "first author",
            None,
            None,
            None,
            keywords=["one", "two"],
            prompt_format="structured",
            prompt_schema_version=1,
            prompt_definition=_make_prompt_definition_payload(),
        )
        second_id, second_uid, _ = db.add_prompt("Other", "untouched", None, None, "original")
        before = db.get_prompt_by_id(pid)
        original_keywords = db.fetch_keywords_for_prompt(pid)
        metadata = await run(41, "update", prompt_id=str(pid), author="second author")
        assert metadata["success"]
        after = db.get_prompt_by_id(pid)
        assert after["author"] == "second author"
        for field in ["id", "uuid", "prompt_format", "prompt_schema_version", "prompt_definition"]:
            assert before[field] == after[field]
        assert db.fetch_keywords_for_prompt(pid) == original_keywords == ["one", "two"]
        rename = await run(41, "update", prompt_id=str(pid), new_name="Renamed", keywords=["three"])
        assert rename["success"] and rename["prompt"] == {"id": pid, "uuid": uid, "name": "Renamed"}
        assert (await api.get("/api/v1/prompts/" + uid)).json()["keywords"] == ["three"]
        conflict = await run(41, "update", prompt_id=str(pid), new_name="Other", tags=[])
        assert "conflict" in conflict["error"]
        assert db.get_prompt_by_id(pid)["name"] == "Renamed"
        assert db.get_prompt_by_id(second_id)["uuid"] == second_uid
        assert db.get_prompt_by_id(second_id)["author"] == "untouched"
        assert (await run(41, "list"))["total"] == 2
        assert (await run(41, "update", prompt_id=str(pid), keywords=[]))["success"]
        assert (await api.get("/api/v1/prompts/" + uid)).json()["keywords"] == []
    finally:
        db.close()
