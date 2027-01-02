from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.endpoints import notes_graph as notes_graph_mod
from tldw_Server_API.app.core.AuthNZ.permissions import (
    NOTES_GRAPH_READ,
    NOTES_GRAPH_SUGGEST,
    NOTES_GRAPH_WRITE,
)
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthContext, AuthPrincipal
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError, InputError
from tldw_Server_API.app.core.Utils.fastapi_routes import iter_served_routes


class _LoggerStub:
    def __init__(self) -> None:
        self.errors: list[str] = []

    def error(self, message: str, *args: Any, **kwargs: Any) -> None:
        self.errors.append(str(message))


class _QueryParamsStub:
    def getlist(self, _name: str) -> list[str]:
        return []


class _RequestStub:
    query_params = _QueryParamsStub()


def _assert_sanitized_error_log(logger_stub: _LoggerStub, expected_message: str) -> None:
    assert logger_stub.errors == [expected_message]
    rendered = " ".join(logger_stub.errors)
    assert "/private/" not in rendered
    assert "exploded" not in rendered


def _make_principal(
    *,
    kind: str = "user",
    is_admin: bool = False,
    roles: list[str] | None = None,
    permissions: list[str] | None = None,
) -> AuthPrincipal:
    return AuthPrincipal(
        kind=kind,
        user_id=1,
        api_key_id=None,
        subject=None,
        token_type="access",
        jti=None,
        roles=roles or [],
        permissions=permissions or [],
        is_admin=is_admin,
        org_ids=[],
        team_ids=[],
    )


def _build_app_with_overrides(
    principal: AuthPrincipal,
    *,
    user_permissions: list[str],
) -> FastAPI:
    app = FastAPI()
    app.include_router(notes_graph_mod.router, prefix="/api/v1/notes")

    async def _fake_get_auth_principal(request: Request) -> AuthPrincipal:  # type: ignore[override]
        ip = request.client.host if getattr(request, "client", None) else None
        ua = request.headers.get("User-Agent") if getattr(request, "headers", None) else None
        request_id = request.headers.get("X-Request-ID") if getattr(request, "headers", None) else None
        request.state.auth = AuthContext(
            principal=principal,
            ip=ip,
            user_agent=ua,
            request_id=request_id,
        )
        return principal

    app.dependency_overrides[auth_deps.get_auth_principal] = _fake_get_auth_principal

    async def _fake_get_request_user():
        return SimpleNamespace(
            id=1,
            id_str="1",
            username="notes-user",
            is_active=True,
            roles=list(principal.roles),
            permissions=list(user_permissions),
            is_admin=principal.is_admin,
            tenant_id="default",
        )

    app.dependency_overrides[notes_graph_mod.get_request_user] = _fake_get_request_user

    async def _allow_non_authz_dep() -> None:
        # Claim tests isolate require_permissions behavior and bypass unrelated
        # per-route token-scope/rate-limit enforcement dependencies.
        return None

    for route in iter_served_routes(app.routes):
        dependant = getattr(route, "dependant", None)
        if dependant is None:
            continue
        for dep in getattr(dependant, "dependencies", []):
            call = getattr(dep, "call", None)
            if call is None:
                continue
            if getattr(call, "_tldw_token_scope", False):
                app.dependency_overrides[call] = _allow_non_authz_dep
            if getattr(call, "_tldw_rate_limit_resource", None) is not None:
                app.dependency_overrides[call] = _allow_non_authz_dep

    class _StubChaChaDB:
        def create_manual_note_edge(
            self,
            *,
            user_id: str,
            from_note_id: str,
            to_note_id: str,
            directed: bool,
            weight: float,
            metadata: object,
            created_by: str,
        ) -> dict[str, Any]:
            return {
                "id": "edge:test",
                "user_id": user_id,
                "from_note_id": from_note_id,
                "to_note_id": to_note_id,
                "directed": directed,
                "weight": weight,
                "metadata": metadata,
                "created_by": created_by,
            }

        def delete_manual_note_edge(self, *, user_id: str, edge_id: str) -> bool:
            _ = (user_id, edge_id)
            return True

        # Graph query stubs needed by NoteGraphService
        def count_user_notes(self, include_deleted=True):
            return 0

        def get_all_note_ids_for_graph(self, include_deleted=True, limit=500):
            return []

        def get_notes_batch(self, note_ids, include_deleted=True):
            return [{"id": "n-1", "title": "Focus", "content": ""}] if "n-1" in note_ids else []

        def get_manual_edges_for_notes(self, user_id, note_ids):
            return []

        def get_note_tag_edges(self, note_ids):
            return []

        def count_notes_per_tag(self):
            return {}

        def get_note_source_info(self, note_ids):
            return []

    async def _fake_get_chacha_db_for_user():
        return _StubChaChaDB()

    app.dependency_overrides[notes_graph_mod.get_chacha_db_for_user] = _fake_get_chacha_db_for_user

    return app


@pytest.mark.parametrize(
    ("permissions", "query", "expected"),
    [
        ([NOTES_GRAPH_READ], "", False),
        ([NOTES_GRAPH_READ, NOTES_GRAPH_SUGGEST], "", True),
        ([NOTES_GRAPH_READ, NOTES_GRAPH_SUGGEST], "?format=cytoscape", True),
    ],
)
def test_graph_response_derives_suggestion_authority_after_graph_resolution(
    permissions: list[str], query: str, expected: bool
) -> None:
    principal = _make_principal(roles=["user"], permissions=permissions)
    app = _build_app_with_overrides(principal, user_permissions=permissions)

    with TestClient(app) as client:
        response = client.get(f"/api/v1/notes/graph{query}")

    assert response.status_code == 200, response.text
    assert response.json()["suggestions_authorized"] is expected


def test_graph_cache_never_leaks_suggestion_authority_between_principals() -> None:
    writer_permissions = [NOTES_GRAPH_READ, NOTES_GRAPH_SUGGEST]
    writer = _build_app_with_overrides(
        _make_principal(roles=["user"], permissions=writer_permissions),
        user_permissions=writer_permissions,
    )
    reader = _build_app_with_overrides(
        _make_principal(roles=["user"], permissions=[NOTES_GRAPH_READ]),
        user_permissions=[NOTES_GRAPH_READ],
    )

    with TestClient(writer) as client:
        assert client.get("/api/v1/notes/graph").json()["suggestions_authorized"] is True
    with TestClient(reader) as client:
        assert client.get("/api/v1/notes/graph").json()["suggestions_authorized"] is False


@pytest.mark.asyncio
async def test_notes_graph_read_forbidden_when_principal_lacks_permission_but_user_has():
    """
    User object advertises notes.graph.read, but the AuthPrincipal lacks
    NOTES_GRAPH_READ. require_permissions(NOTES_GRAPH_READ) must still
    forbid the request.
    """
    principal = _make_principal(
        roles=["user"],
        permissions=[],
        is_admin=False,
    )
    app = _build_app_with_overrides(
        principal,
        user_permissions=[NOTES_GRAPH_READ],
    )

    with TestClient(app) as client:
        resp = client.get("/api/v1/notes/graph")
    assert resp.status_code == 403
    assert NOTES_GRAPH_READ in resp.json().get("detail", "")


@pytest.mark.asyncio
async def test_notes_graph_read_allowed_when_principal_has_permission():
    principal = _make_principal(
        roles=["user"],
        permissions=[NOTES_GRAPH_READ],
        is_admin=False,
    )
    app = _build_app_with_overrides(
        principal,
        user_permissions=[NOTES_GRAPH_READ],
    )

    with TestClient(app) as client:
        resp = client.get("/api/v1/notes/graph")
    assert resp.status_code == 200
    body = resp.json()
    assert isinstance(body.get("nodes"), list)
    assert isinstance(body.get("edges"), list)


@pytest.mark.asyncio
async def test_notes_graph_write_forbidden_when_principal_lacks_permission_but_user_has():
    """
    User object advertises notes.graph.write, but the AuthPrincipal lacks
    NOTES_GRAPH_WRITE. require_permissions(NOTES_GRAPH_WRITE) must still
    forbid the request.
    """
    principal = _make_principal(
        roles=["user"],
        permissions=[],
        is_admin=False,
    )
    app = _build_app_with_overrides(
        principal,
        user_permissions=[NOTES_GRAPH_WRITE],
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/notes/n-1/links",
            json={"to_note_id": "n-2"},
        )
    assert resp.status_code == 403
    assert NOTES_GRAPH_WRITE in resp.json().get("detail", "")


@pytest.mark.asyncio
async def test_notes_graph_write_allowed_when_principal_has_permission():
    principal = _make_principal(
        roles=["user"],
        permissions=[NOTES_GRAPH_WRITE],
        is_admin=False,
    )
    app = _build_app_with_overrides(
        principal,
        user_permissions=[NOTES_GRAPH_WRITE],
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/notes/n-1/links",
            json={"to_note_id": "n-2"},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("status") in {"created", "stub"}


@pytest.mark.asyncio
async def test_notes_graph_read_maps_input_error_to_400(monkeypatch: pytest.MonkeyPatch):
    principal = _make_principal(
        roles=["user"],
        permissions=[NOTES_GRAPH_READ],
        is_admin=False,
    )
    app = _build_app_with_overrides(
        principal,
        user_permissions=[NOTES_GRAPH_READ],
    )

    def _raise_input_error(*_args, **_kwargs):
        raise InputError("invalid graph request")

    monkeypatch.setattr(notes_graph_mod.NoteGraphService, "generate_graph", _raise_input_error)

    with TestClient(app) as client:
        resp = client.get("/api/v1/notes/graph")

    assert resp.status_code == 400
    assert resp.json()["detail"] == "invalid graph request"


@pytest.mark.asyncio
async def test_notes_graph_neighbors_maps_db_error_to_500(monkeypatch: pytest.MonkeyPatch):
    principal = _make_principal(
        roles=["user"],
        permissions=[NOTES_GRAPH_READ],
        is_admin=False,
    )
    app = _build_app_with_overrides(
        principal,
        user_permissions=[NOTES_GRAPH_READ],
    )

    def _raise_db_error(*_args, **_kwargs):
        raise CharactersRAGDBError("graph backend unavailable")

    monkeypatch.setattr(notes_graph_mod.NoteGraphService, "generate_graph", _raise_db_error)

    with TestClient(app) as client:
        resp = client.get("/api/v1/notes/n-1/neighbors")

    assert resp.status_code == 500
    assert resp.json()["detail"] == "Graph fetch failed"


@pytest.mark.asyncio
async def test_notes_graph_read_sanitizes_generic_error_log(monkeypatch: pytest.MonkeyPatch):
    logger_stub = _LoggerStub()
    monkeypatch.setattr(notes_graph_mod, "logger", logger_stub)
    monkeypatch.setattr("tldw_Server_API.app.core.Notes_Graph.graph_service.NOTES_GRAPH_ENABLED", lambda: True)

    def _raise_generic_error(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("notes graph backend exploded at /private/notes-graph.db")

    monkeypatch.setattr(notes_graph_mod.NoteGraphService, "generate_graph", _raise_generic_error)

    with pytest.raises(HTTPException) as exc_info:
        await notes_graph_mod.get_notes_graph(
            req=notes_graph_mod.NoteGraphRequest(),
            current_user=SimpleNamespace(id_str="1"),
            db=object(),  # type: ignore[arg-type]
            _=None,
            principal=_make_principal(permissions=[NOTES_GRAPH_READ]),
            ___=None,
        )

    assert exc_info.value.status_code == 500
    assert exc_info.value.detail == "Graph fetch failed"
    _assert_sanitized_error_log(logger_stub, "notes.graph.read failed")


@pytest.mark.asyncio
async def test_notes_graph_neighbors_sanitizes_generic_error_log(monkeypatch: pytest.MonkeyPatch):
    logger_stub = _LoggerStub()
    monkeypatch.setattr(notes_graph_mod, "logger", logger_stub)
    monkeypatch.setattr("tldw_Server_API.app.core.Notes_Graph.graph_service.NOTES_GRAPH_ENABLED", lambda: True)

    def _raise_generic_error(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("notes graph backend exploded at /private/notes-graph.db")

    monkeypatch.setattr(notes_graph_mod.NoteGraphService, "generate_graph", _raise_generic_error)

    with pytest.raises(Exception) as exc_info:
        await notes_graph_mod.get_note_neighbors(
            "note-1",
            _RequestStub(),  # type: ignore[arg-type]
            notes_graph_mod.NoteGraphRequest(),
            SimpleNamespace(id_str="1"),
            object(),  # type: ignore[arg-type]
            None,
            None,
            None,
        )

    assert getattr(exc_info.value, "status_code", None) == 500
    assert getattr(exc_info.value, "detail", None) == "Graph fetch failed"
    _assert_sanitized_error_log(logger_stub, "notes.graph.neighbors failed")


@pytest.mark.asyncio
async def test_notes_graph_create_link_maps_input_error_to_400():
    principal = _make_principal(
        roles=["user"],
        permissions=[NOTES_GRAPH_WRITE],
        is_admin=False,
    )
    app = _build_app_with_overrides(
        principal,
        user_permissions=[NOTES_GRAPH_WRITE],
    )

    class _CreateFailsDB:
        def create_manual_note_edge(self, **_kwargs):
            raise InputError("invalid link request")

    async def _fake_get_chacha_db_for_user():
        return _CreateFailsDB()

    app.dependency_overrides[notes_graph_mod.get_chacha_db_for_user] = _fake_get_chacha_db_for_user

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/notes/n-1/links",
            json={"to_note_id": "n-2"},
        )

    assert resp.status_code == 400
    assert resp.json()["detail"] == "invalid link request"


@pytest.mark.asyncio
async def test_notes_graph_delete_link_maps_db_error_to_500():
    principal = _make_principal(
        roles=["user"],
        permissions=[NOTES_GRAPH_WRITE],
        is_admin=False,
    )
    app = _build_app_with_overrides(
        principal,
        user_permissions=[NOTES_GRAPH_WRITE],
    )

    class _DeleteFailsDB:
        def delete_manual_note_edge(self, **_kwargs):
            raise CharactersRAGDBError("delete backend unavailable")

    async def _fake_get_chacha_db_for_user():
        return _DeleteFailsDB()

    app.dependency_overrides[notes_graph_mod.get_chacha_db_for_user] = _fake_get_chacha_db_for_user

    with TestClient(app) as client:
        resp = client.delete("/api/v1/notes/links/e:123e4567-e89b-12d3-a456-426614174000")

    assert resp.status_code == 500
    # ed5da5ffff routed every link lifecycle error through one generic detail.
    assert resp.json()["detail"] == "Notes link operation failed"
    assert "delete backend unavailable" not in resp.text


@pytest.mark.parametrize("path", ["/graph", "/n-1/neighbors"])
@pytest.mark.parametrize("kind", ["user", "api_key"])
@pytest.mark.parametrize(
    ("permission", "profile_only", "heavy", "expected"),
    [
        (None, False, False, 422),
        ("notes.graph.admin", False, False, 422),
        (None, True, True, 403),
        ("system.configure", False, True, 403),
        ("notes.graph.admin", False, True, 200),
        ("*", False, True, 200),
    ],
)
def test_graph_budget_uses_verified_grants_before_opening_storage(
    path, kind, permission, profile_only, heavy, expected, monkeypatch
):
    """A profile grant alone cannot increase either route's graph budget."""
    monkeypatch.setenv("NOTES_GRAPH_MAX_NODES", "4")
    claims = [NOTES_GRAPH_READ] + ([permission] if permission else [])
    principal = _make_principal(kind=kind, permissions=claims, is_admin=profile_only)
    app = _build_app_with_overrides(
        principal, user_permissions=["notes.graph.admin"] if profile_only else []
    )
    opened = []
    db_factory = app.dependency_overrides[notes_graph_mod.get_chacha_db_for_user]

    async def open_db():
        opened.append(True)
        return await db_factory()

    app.dependency_overrides[notes_graph_mod.get_chacha_db_for_user] = open_db
    with TestClient(app) as client:
        result = client.get(
            "/api/v1/notes" + path, params={"max_nodes": 9, "allow_heavy": heavy}
        )
    assert result.status_code == expected, result.text
    assert len(opened) == int(expected == 200)
    if expected == 422:
        assert result.json()["detail"]["error_code"] == "limits_exceeded"
    if expected == 200:
        assert result.json()["limits"]["max_nodes"] == 8


@pytest.mark.parametrize("path", ["/graph", "/n-1/neighbors"])
@pytest.mark.parametrize("field", ["max_nodes", "max_edges", "max_degree"])
def test_graph_configured_boundary_precedes_dataset_and_projection_reads(
    path, field, monkeypatch
):
    monkeypatch.setenv("NOTES_GRAPH_" + field.upper(), "5")
    principal = _make_principal(permissions=[NOTES_GRAPH_READ])
    app = _build_app_with_overrides(principal, user_permissions=[])
    calls = []
    db_factory = app.dependency_overrides[notes_graph_mod.get_chacha_db_for_user]

    async def open_db():
        calls.append("db")
        return await db_factory()

    def authority(*, user_id: str, dataset_id: str | None):
        calls.append("dataset")
        return None

    app.dependency_overrides[notes_graph_mod.get_chacha_db_for_user] = open_db
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Sync.v2.notes_link_coordinator.resolve_notes_link_dataset_authority",
        authority,
    )
    with TestClient(app) as client:
        response = client.get("/api/v1/notes" + path, params={field: 11, "radius": 2})
        assert response.status_code == 422
        assert calls == []
        accepted = client.get("/api/v1/notes" + path, params={field: 10, "radius": 2})
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["limits"][field] == 5
    assert calls == ["db", "dataset"]


def test_library_budget_is_not_available_to_focused_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    """A library view has room for tags and sources beyond the focused budget."""
    for setting in ("MAX_NODES", "MAX_EDGES", "ALL_NOTES_NOTE_CAP"):
        monkeypatch.delenv("NOTES_GRAPH_" + setting, raising=False)
    principal = _make_principal(permissions=[NOTES_GRAPH_READ])
    app = _build_app_with_overrides(principal, user_permissions=[])
    params = {"max_nodes": 1000, "max_edges": 4000}
    with TestClient(app) as client:
        library = client.get("/api/v1/notes/graph", params=params)
        assert library.status_code == 200, library.text
        assert library.json()["limits"]["max_nodes"] == 625
        assert library.json()["limits"]["max_edges"] == 2500
        for field, limit in params.items():
            oversized = client.get("/api/v1/notes/graph", params={**params, field: limit + 1})
            assert oversized.status_code == 422
            assert oversized.json()["detail"] == {
                "error_code": "limits_exceeded", "field": field, "limit": limit
            }
        for endpoint, query in (
            ("/graph", {**params, "center_note_id": "n-1"}),
            ("/n-1/neighbors", params),
        ):
            response = client.get("/api/v1/notes" + endpoint, params=query)
            assert response.status_code == 422
            assert response.json()["detail"]["limit"] == 600


@pytest.mark.parametrize("path", ["/graph", "/n-1/neighbors"])
@pytest.mark.parametrize("max_nodes", [10, 9999])
def test_graph_token_scope_guard_precedes_budget_and_storage(path: str, max_nodes: int) -> None:
    """Wrong token scope must 403 before budget checks leak limits or open storage."""
    principal = _make_principal(permissions=[NOTES_GRAPH_READ])
    app = _build_app_with_overrides(principal, user_permissions=[])
    opened: list[bool] = []
    db_factory = app.dependency_overrides[notes_graph_mod.get_chacha_db_for_user]

    async def open_db():
        opened.append(True)
        return await db_factory()

    async def reject_scope() -> None:
        raise HTTPException(status_code=403, detail="Forbidden: invalid token scope")

    app.dependency_overrides[notes_graph_mod.get_chacha_db_for_user] = open_db
    app.dependency_overrides[notes_graph_mod._require_graph_scope] = reject_scope
    with TestClient(app) as client:
        response = client.get("/api/v1/notes" + path, params={"max_nodes": max_nodes})
    assert response.status_code == 403, response.text
    assert opened == []


@pytest.mark.parametrize(
    ("path", "params"),
    [
        ("/graph", {"center_note_id": "", "tag": "ml", "max_nodes": 100}),
        ("/graph", {"center_note_id": "   ", "max_nodes": 100}),
        ("/graph", {"center_note_id": "bad:id", "max_nodes": 100}),
        ("/bad:id/neighbors", {"max_nodes": 100}),
    ],
)
def test_graph_blank_or_malformed_note_id_rejects_before_opening_storage(
    path: str, params: dict[str, Any]
) -> None:
    """Blank or malformed note IDs must 400 before budget checks or DB opens."""
    principal = _make_principal(permissions=[NOTES_GRAPH_READ])
    app = _build_app_with_overrides(principal, user_permissions=[])
    opened: list[bool] = []
    db_factory = app.dependency_overrides[notes_graph_mod.get_chacha_db_for_user]

    async def open_db():
        opened.append(True)
        return await db_factory()

    app.dependency_overrides[notes_graph_mod.get_chacha_db_for_user] = open_db
    with TestClient(app) as client:
        response = client.get("/api/v1/notes" + path, params=params)
    assert response.status_code == 400, response.text
    assert opened == []
