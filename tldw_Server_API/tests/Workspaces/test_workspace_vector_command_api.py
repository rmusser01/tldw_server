"""HTTP boundary for explicitly confirmed workspace vector commands."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints import workspaces as api
from tldw_Server_API.app.core.AuthNZ.permissions import WORKSPACES_SOURCES_INDEX
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Workspaces import vector_commands, vector_status

pytestmark = pytest.mark.integration
ROOT = "/api/v1/workspaces/ws"
URL = ROOT + "/sources/src/vector-index"
HEADER = "X-TLDW-Expected-User-ID"
REVISION = "ab" * 32
UUID = "eeeeeeee-1234-4234-9234-123456789abc"
INITIAL = {"action": "initial", "offer_revision": REVISION}
RETRY = {**INITIAL, "action": "retry", "predecessor_uuid": UUID}
REBUILD = {**RETRY, "action": "rebuild", "generation": 7}
RECHECK = {**INITIAL, "action": "recheck", "generation": 7}
OFFER = {**REBUILD, "provider": "example", "model": "small", "destination": "local"}


@pytest.fixture(scope="module")
def workspace_db(tmp_path_factory: pytest.TempPathFactory) -> Iterator[CharactersRAGDB]:
    """Use the same read-only workspace rows across all API boundary cases."""
    path = tmp_path_factory.mktemp("vector-command") / "workspace.db"
    db = CharactersRAGDB(db_path=str(path), client_id="7")
    db.workspace_store.upsert_workspace("ws", "Research")
    for index, source in enumerate(("other", "src"), start=1):
        db.workspace_store.add_workspace_source(
            "ws", {"id": source, "media_id": index, "title": source, "source_type": "pdf"},
        )
    db.workspace_store.update_workspace_source_selection("ws", selected_ids=["other"])
    yield db
    db.close_all_connections()


@pytest.fixture
def boundary(workspace_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    """Isolate Jobs, Media and command services while exercising the actual router."""
    monkeypatch.setenv("WORKSPACE_VECTOR_INDEX_ENABLED", "1")
    db = workspace_db
    principal = AuthPrincipal(kind="user", user_id=7, permissions=[WORKSPACES_SOURCES_INDEX])
    media = SimpleNamespace(get_media_status_by_id=lambda *args, **kwargs: {
        "has_content": True, "chunking_status": "completed", "vector_processing": 0,
    })
    jm = SimpleNamespace(list_jobs=lambda **kwargs: [])
    submit = AsyncMock(return_value=vector_commands.VectorCommandResult("accepted", UUID, True))

    async def enrich(principal, workspace_id, sources, projection, **kwargs):
        for source in projection["sources"]:
            if source["id"] == "src":
                source["vector_index"].update(availability="repair_required", **OFFER)
        return projection

    status = AsyncMock(side_effect=enrich)
    monkeypatch.setattr(vector_commands, "submit_vector_command", submit)
    monkeypatch.setattr(vector_status, "enrich_vector_status", status)
    monkeypatch.setattr(api._service_capabilities, "collect_workspace_service_capabilities", AsyncMock(return_value={}))
    app = FastAPI()
    app.include_router(api.router, prefix="/api/v1/workspaces")
    app.dependency_overrides[api.get_request_user] = lambda: SimpleNamespace(id=7)
    app.dependency_overrides[api.get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[api.try_get_media_db_for_user] = lambda: media
    app.dependency_overrides[api.try_get_workspace_job_manager] = lambda: jm
    app.dependency_overrides[get_auth_principal] = lambda: principal
    limits = {
        dep.call._tldw_rate_limit_resource: dep.call
        for route in api.router.routes if route.path.endswith("/vector-index")
        for dep in route.dependant.dependencies if hasattr(dep.call, "_tldw_rate_limit_resource")
    }
    for limit in (*limits.values(), api.WORKSPACES_READ_RATE_LIMIT):
        app.dependency_overrides[limit] = lambda: None
    with TestClient(app) as client:
        yield SimpleNamespace(
            client=client, overrides=app.dependency_overrides, principal=principal, db=db, jm=jm,
            media=media, submit=submit, status=status, limits=limits, auth=get_auth_principal,
        )


@pytest.mark.parametrize("body,outcome,active", [
    (INITIAL, "accepted", True), (RETRY, "accepted", True), (REBUILD, "accepted", True),
    (RECHECK, "checked", False), (INITIAL, "replayed", True), (RETRY, "replayed", False),
])
def test_command_returns_current_source(boundary, body, outcome, active):
    job = None if outcome == "checked" else UUID
    boundary.submit.return_value = vector_commands.VectorCommandResult(outcome, job, active)
    response = boundary.client.post(URL, headers={HEADER: "7"}, json=body)
    assert response.status_code == (202 if active else 200), response.text
    boundary.submit.assert_awaited_once_with(boundary.principal, "ws", "src", body)
    payload = response.json()
    assert payload["outcome"] == outcome and payload["job_uuid"] == job
    assert payload["source"]["id"] == "src"
    assert payload["source"]["selected"] is False
    assert payload["source"]["vector_index"]["availability"] == "repair_required"
    assert boundary.status.await_args.kwargs["allow_paid"] is (outcome == "accepted")
    assert set(boundary.limits) == {"embeddings.create", "workspaces.write"}


@pytest.mark.parametrize("body", [
    {}, {"action": "private-token"}, {**INITIAL, "api_key": "private-token"},
    {**INITIAL, "offer_revision": "private-token"}, {**INITIAL, "offer_revision": REVISION.upper()},
    {**INITIAL, "offer_revision": REVISION[:-1]}, {**INITIAL, "generation": 7},
    {**INITIAL, "action": "retry"}, {**RETRY, "predecessor_uuid": UUID.upper()},
    {**RETRY, "predecessor_uuid": UUID.replace("-", "")}, {**RETRY, "action": "rebuild"},
    {**RECHECK, "action": "rebuild"}, {**REBUILD, "generation": True},
    {**RECHECK, "generation": 0}, {**RECHECK, "generation": "7"}, {**RECHECK, "generation": 1.5},
    {**RECHECK, "predecessor_uuid": UUID}, {**RETRY, "generation": 7},
])
def test_invalid_commands_are_private(boundary, body):
    response = boundary.client.post(URL, headers={HEADER: "7"}, json=body)
    assert response.status_code == 422
    assert response.json()["detail"]["code"]
    assert "private-token" not in response.text
    boundary.submit.assert_not_called()


@pytest.mark.parametrize("gate,expected", [
    ("unauthenticated", 401), ("missing", 422), ("stale", 412), ("no_grant", 403),
    ("wrong_owner", 404), ("missing_source", 404), ("disabled", 503),
    ("impersonation", 403), ("admin_without_grant", 403), ("api_key", 403),
    ("embeddings.create", 429), ("workspaces.write", 429),
])
def test_access_gates_precede_submission(boundary, monkeypatch, gate, expected):
    def deny():
        raise HTTPException(expected, detail="private-token")

    url = URL
    headers = {} if gate == "missing" else {HEADER: "8" if gate == "stale" else "7"}
    if gate == "unauthenticated":
        boundary.overrides[boundary.auth] = deny
    elif gate in {"no_grant", "admin_without_grant"}:
        boundary.principal.permissions.clear()
        if gate == "admin_without_grant":
            boundary.principal.roles.append("admin")
    elif gate == "impersonation":
        boundary.principal.impersonation = True
    elif gate == "api_key":
        boundary.principal.api_key_id = 12
    elif gate == "wrong_owner":
        boundary.principal.user_id = 8
        headers = {HEADER: "8"}
    elif gate == "missing_source":
        url = URL.replace("/src/", "/absent/")
    elif gate == "disabled":
        monkeypatch.delenv("WORKSPACE_VECTOR_INDEX_ENABLED")
    elif gate in boundary.limits:
        boundary.overrides[boundary.limits[gate]] = deny
    response = boundary.client.post(url, headers=headers, json=INITIAL)
    assert response.status_code == expected, response.text
    assert response.json()["detail"]["code"]
    assert "private-token" not in response.text
    boundary.submit.assert_not_called()


@pytest.mark.parametrize("code", [403, 404, 409, 413, 429, 503])
def test_domain_errors_expose_only_public_reason(boundary, code):
    boundary.submit.side_effect = vector_commands.VectorCommandError(code, "vector_unavailable")
    response = boundary.client.post(URL, headers={HEADER: "7"}, json=INITIAL)
    assert response.status_code == code
    assert response.json() == {"detail": {"code": "vector_unavailable"}}


@pytest.mark.parametrize("suffix", ["/sources/status", "/capabilities", "/context"])
def test_refresh_rejects_stale_account_before_read(boundary, suffix):
    response = boundary.client.get(ROOT + suffix, headers={HEADER: "8"})
    assert response.status_code == 412
    boundary.status.assert_not_called()


def test_single_command_does_not_infer_selection_from_one_row(boundary, monkeypatch):
    original = api._require_workspace
    monkeypatch.setattr(api, "_require_workspace", lambda db, key: {
        **original(db, key), "source_selection_explicit": False,
    })
    # Even in a legacy mixed selection the command must match the full read.
    response = boundary.client.post(URL, headers={HEADER: "7"}, json=INITIAL)
    assert response.status_code == 202
    assert response.json()["source"]["selected"] is False


@pytest.mark.parametrize(("explicit", "expected"), [(False, 2), (True, 0)])
def test_selection_mode_on_both_reads(boundary, monkeypatch, explicit, expected):
    original = api._require_workspace
    monkeypatch.setattr(api, "_require_workspace", lambda db, key: {
        **original(db, key), "source_selection_explicit": explicit,
    })
    store = boundary.db.workspace_store
    rows = [{**source, "selected": False} for source in store.list_workspace_sources("ws")]
    monkeypatch.setattr(type(store), "list_workspace_sources", lambda *_: rows)
    status = boundary.client.get(ROOT + "/sources/status").json()
    context = boundary.client.get(ROOT + "/context").json()["sources"]
    assert context["summary"] == status["summary"]
    assert status["summary"]["vector_search"]["selected"] == expected
    assert all(item["selected"] is not explicit for item in context["items"])
    assert not any(item["selected"] for item in rows)


@pytest.mark.parametrize("scope", ["owner", "no_grant", "viewer", "archived"])
def test_status_and_context_enrich_same_selection_without_requiring_grant(boundary, monkeypatch, scope):
    if scope == "no_grant":
        boundary.principal.permissions.clear()
    if scope in {"viewer", "archived"}:
        original = api._require_workspace

        def read_workspace(db, workspace_id):
            workspace = original(db, workspace_id)
            return {**workspace, "archived": True} if scope == "archived" else {**workspace, "access_level": "viewer"}

        monkeypatch.setattr(api, "_require_workspace", read_workspace)
        assert boundary.client.post(URL, headers={HEADER: "7"}, json=INITIAL).status_code == 404
    status = boundary.client.get(ROOT + "/sources/status").json()
    context = boundary.client.get(ROOT + "/context").json()["sources"]
    assert context["summary"] == status["summary"]
    assert status["summary"]["vector_search"]["selected"] == 1
    for items in (context["items"], status["sources"]):
        vector = next(item for item in items if item["id"] == "src")["vector_index"]
        assert vector["availability"] == "repair_required"
        assert {key: vector[key] for key in OFFER} == (OFFER if scope == "owner" else dict.fromkeys(OFFER))
    for call in boundary.status.await_args_list:
        assert call.args[0] is boundary.principal and call.args[1] == "ws"
        assert len(call.args[2]) == 2
        assert call.kwargs["jm"] is boundary.jm and call.kwargs["media_db"] is boundary.media
        assert call.kwargs["workspace"]["id"] == "ws"
        assert call.kwargs["allow_paid"] is True
    boundary.submit.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("read", [api.get_sources_status, api.get_workspace_context])
async def test_direct_read_without_resolved_principal_is_read_only(boundary, read):
    """Old direct callers have no authenticated principal to offer commands to."""
    await read(
        workspace_id="ws", db=boundary.db, media_db=boundary.media, jm=boundary.jm,
        current_user=SimpleNamespace(id=7),
    )
    assert boundary.status.await_args.args[0] is None


def test_command_schema_is_closed_and_discriminated(boundary):
    """Both success paths and validation errors must have the actual wire shapes."""
    spec = boundary.client.app.openapi()
    path = "/api/v1/workspaces/{workspace_id}/sources/{source_id}/vector-index"
    operation = spec["paths"][path]["post"]
    assert any(item["name"] == HEADER and item["required"] for item in operation["parameters"])
    schemas = spec["components"]["schemas"]
    command = schemas["VectorIndexCommand"]
    assert command["discriminator"]["propertyName"] == "action"
    assert set(command["discriminator"]["mapping"]) == {"initial", "retry", "rebuild", "recheck"}
    for branch in command["oneOf"]:
        assert schemas[branch["$ref"].split("/")[-1]]["additionalProperties"] is False
    for code in ("200", "202", "422"):
        schema = operation["responses"][code]["content"]["application/json"]["schema"]
        model = "VectorIndexErrorResponse" if code == "422" else "VectorIndexCommandResponse"
        assert schema["$ref"] == f"#/components/schemas/{model}"
