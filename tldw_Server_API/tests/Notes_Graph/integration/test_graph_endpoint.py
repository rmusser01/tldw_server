"""
Integration tests for the Notes Graph /graph and /neighbors endpoints.

Uses a real ChaChaNotes DB with dependency overrides, matching the pattern
in tests/Notes_NEW/integration/test_notes_graph_edges.py.
"""

import asyncio
import importlib
import threading

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.notes_graph import _can_use_heavy_graph_limits
from tldw_Server_API.app.core.AuthNZ.jwt_service import JWTService
from tldw_Server_API.app.core.AuthNZ.settings import get_settings, reset_settings
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Notes_Graph import graph_service as graph_service_module

pytestmark = pytest.mark.integration


def _make_token(scope: str) -> str:
    svc = JWTService(get_settings())
    return svc.create_virtual_access_token(
        user_id=1,
        username="tester",
        role="user",
        scope=scope,
        ttl_minutes=5,
    )


@pytest.fixture()
def client_and_db(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_MODE", "1")
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("JWT_ALGORITHM", "HS256")
    monkeypatch.setenv("JWT_SECRET_KEY", "graph_endpoint_tests_secret_1234567890")
    monkeypatch.setenv("MINIMAL_TEST_APP", "0")
    monkeypatch.setenv("ULTRA_MINIMAL_APP", "0")
    reset_settings()

    db_path = tmp_path / "graph_endpoint.db"
    db = CharactersRAGDB(str(db_path), client_id="1")

    async def override_user():
        return User(
            id=1,
            username="tester",
            email="t@e.com",
            is_active=True,
            roles=["user"],
            permissions=["notes.graph.read", "notes.graph.write"],
        )

    from tldw_Server_API.app import main as app_main
    from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user

    def override_db_dep():
        return db

    importlib.reload(app_main)
    fastapi_app = app_main.app
    fastapi_app.dependency_overrides[get_request_user] = override_user
    fastapi_app.dependency_overrides[get_chacha_db_for_user] = override_db_dep

    with TestClient(fastapi_app) as client:
        yield client, db

    fastapi_app.dependency_overrides.clear()
    db.close_connection()

    # This fixture reloads the shared app module in full-app mode so the
    # notes graph routes are available. Restore the default lightweight test
    # profile before later tests reuse app_main.app via client_user_only.
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("MINIMAL_TEST_APP", "1")
    monkeypatch.setenv("ULTRA_MINIMAL_APP", "0")
    reset_settings()
    importlib.reload(app_main)
    reset_settings()


def _headers():
    return {"Authorization": f"Bearer {_make_token('notes')}"}


def _graph_user(**overrides) -> User:
    data = {
        "id": 1,
        "username": "tester",
        "email": "t@e.com",
        "is_active": True,
        "roles": ["user"],
        "permissions": ["notes.graph.read"],
    }
    data.update(overrides)
    return User(**data)


def _create_note(client, title="N", content="body"):
    resp = client.post("/api/v1/notes/", json={"title": title, "content": content}, headers=_headers())
    assert resp.status_code == 201, resp.text
    return resp.json()["id"]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_graph_returns_manual_links(client_and_db):
    client, db = client_and_db
    h = _headers()
    n1 = _create_note(client, "A", "aaa")
    n2 = _create_note(client, "B", "bbb")

    # Create manual link
    link_resp = client.post(
        f"/api/v1/notes/{n1}/links",
        json={"to_note_id": n2, "directed": False},
        headers=h,
    )
    assert link_resp.status_code == 200, link_resp.text

    resp = client.get(f"/api/v1/notes/graph?center_note_id={n1}&radius=1", headers=h)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    note_ids = {n["id"] for n in data["nodes"] if n["type"] == "note"}
    assert n1 in note_ids
    assert n2 in note_ids
    manual_edges = [e for e in data["edges"] if e["type"] == "manual"]
    assert len(manual_edges) >= 1


def test_graph_returns_wikilink_edges(client_and_db):
    client, db = client_and_db
    h = _headers()
    n1 = _create_note(client, "A")
    n2 = _create_note(client, "B")
    # Use the canonical note writer so the derived graph projection advances
    # atomically with the note content.
    db.update_note(
        n1,
        {"content": f"See [[id:{n2}]] for details"},
        expected_version=1,
    )

    resp = client.get(
        f"/api/v1/notes/graph?center_note_id={n1}&radius=1&edge_types=wikilink",
        headers=h,
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    wl = [e for e in data["edges"] if e["type"] == "wikilink"]
    assert len(wl) >= 1
    assert wl[0]["directed"] is True


@pytest.mark.parametrize(
    "edge_type_params",
    [
        [("edge_types", "manual,wikilink")],
        [("edge_types", "manual"), ("edge_types", "wikilink")],
    ],
)
def test_graph_accepts_csv_and_repeated_edge_types(client_and_db, edge_type_params):
    client, db = client_and_db
    note_id = _create_note(client, "Filtered graph", "body")
    manual_target = _create_note(client, "Manual target", "body")
    wiki_target = _create_note(client, "Wikilink target", "body")
    link = client.post(
        f"/api/v1/notes/{note_id}/links",
        json={"to_note_id": manual_target, "directed": False},
        headers=_headers(),
    )
    assert link.status_code == 200, link.text
    db.update_note(note_id, {"content": f"[[id:{wiki_target}]]"}, expected_version=1)
    keyword_id = db.add_keyword("filtered-tag")
    db.link_note_to_keyword(note_id, keyword_id)

    response = client.get(
        "/api/v1/notes/graph",
        params=[("center_note_id", note_id), *edge_type_params],
        headers=_headers(),
    )

    assert response.status_code == 200, response.text
    assert {edge["type"] for edge in response.json()["edges"]} == {"manual", "wikilink"}


def test_graph_returns_tag_edges(client_and_db):
    client, db = client_and_db
    h = _headers()
    n1 = _create_note(client, "Tagged")
    kw_id = db.add_keyword("ml")
    db.link_note_to_keyword(n1, kw_id)

    resp = client.get(
        f"/api/v1/notes/graph?center_note_id={n1}&radius=1&edge_types=tag_membership",
        headers=h,
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    tm = [e for e in data["edges"] if e["type"] == "tag_membership"]
    assert len(tm) >= 1
    tag_nodes = [n for n in data["nodes"] if n["type"] == "tag"]
    assert len(tag_nodes) >= 1
    assert tag_nodes[0]["label"] == "ml"


def test_neighbors_endpoint(client_and_db):
    client, db = client_and_db
    h = _headers()
    n1 = _create_note(client, "Center", "center content")
    n2 = _create_note(client, "Neighbor", "neighbor content")
    client.post(
        f"/api/v1/notes/{n1}/links",
        json={"to_note_id": n2, "directed": False},
        headers=h,
    )

    resp = client.get(f"/api/v1/notes/{n1}/neighbors", headers=h)
    assert resp.status_code == 200
    data = resp.json()
    note_ids = {n["id"] for n in data["nodes"] if n["type"] == "note"}
    assert n1 in note_ids
    assert n2 in note_ids


def test_cytoscape_format(client_and_db):
    client, db = client_and_db
    h = _headers()
    n1 = _create_note(client, "Cy", "cy content")

    resp = client.get(f"/api/v1/notes/graph?center_note_id={n1}&format=cytoscape", headers=h)
    assert resp.status_code == 200
    data = resp.json()
    assert "elements" in data
    assert "nodes" in data["elements"]
    assert "edges" in data["elements"]
    assert "truncated" in data
    assert "limits" in data
    assert data["active_note_count"] == 1
    # The All-notes cap, not this focused response's max_nodes (NL-11).
    assert data["all_notes_note_cap"] == graph_service_module._all_notes_note_cap()
    assert data["all_notes_eligible"] is True


def test_graph_read_metadata_is_owner_scoped_and_reports_the_all_notes_cap(
    client_and_db,
    monkeypatch,
):
    client, db = client_and_db
    h = _headers()
    note_ids = [_create_note(client, f"Owner note {index}") for index in range(3)]
    other_owner = CharactersRAGDB(f"{db.db_path_str}.owner-2", client_id="2")
    try:
        other_owner.add_note("Other owner private note", "private body")
        monkeypatch.setenv("NOTES_GRAPH_ALL_NOTES_NOTE_CAP", "100")
        response = client.get(
            "/api/v1/notes/graph",
            params={"center_note_id": note_ids[0], "max_nodes": 2},
            headers=h,
        )
    finally:
        other_owner.close_all_connections()

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["active_note_count"] == 3
    # An All-notes request has its own node budget, so a focused graph's
    # max_nodes no longer clamps the cap it reports (NL-11).
    assert data["all_notes_note_cap"] == 100
    assert data["all_notes_eligible"] is True
    assert data["limits"]["max_nodes"] == 2


def test_seedless_small_collection(client_and_db):
    client, db = client_and_db
    h = _headers()
    n1 = _create_note(client, "A")
    n2 = _create_note(client, "B")
    n3 = _create_note(client, "C")

    resp = client.get("/api/v1/notes/graph?radius=1", headers=h)
    assert resp.status_code == 200
    data = resp.json()
    note_ids = {n["id"] for n in data["nodes"] if n["type"] == "note"}
    assert {n1, n2, n3} <= note_ids


def test_allow_heavy_requires_graph_admin_permission(client_and_db):
    client, db = client_and_db
    h = _headers()
    n1 = _create_note(client, "Heavy", "heavy content")

    resp = client.get(
        "/api/v1/notes/graph",
        params={"center_note_id": n1, "allow_heavy": "true", "max_nodes": 1000},
        headers=h,
    )

    assert resp.status_code == 403
    assert "notes.graph.admin" in resp.json()["detail"]


@pytest.mark.parametrize(
    "user",
    [
        _graph_user(role="admin", roles=[], permissions=[]),
        _graph_user(is_admin=True, roles=[], permissions=[]),
        _graph_user(is_superuser=True, roles=[], permissions=[]),
        _graph_user(roles=["Admin"], permissions=[]),
        _graph_user(roles=[], permissions=["SYSTEM.CONFIGURE"]),
        _graph_user(roles=[], permissions=["notes.graph.admin"]),
        _graph_user(roles=[], permissions=["*"]),
    ],
)
def test_heavy_graph_permission_accepts_authnz_admin_signals(user):
    assert _can_use_heavy_graph_limits(user) is True


def test_edge_type_filter(client_and_db):
    client, db = client_and_db
    h = _headers()
    n1 = _create_note(client, "A")
    n2 = _create_note(client, "B")
    client.post(f"/api/v1/notes/{n1}/links", json={"to_note_id": n2}, headers=h)
    kw_id = db.add_keyword("filter_test")
    db.link_note_to_keyword(n1, kw_id)

    # Only request manual edges
    resp = client.get(
        "/api/v1/notes/graph",
        params={"center_note_id": n1, "edge_types": ["manual"]},
        headers=h,
    )
    assert resp.status_code == 200
    data = resp.json()
    types = {e["type"] for e in data["edges"]}
    if types:
        assert types <= {"manual"}, f"Unexpected edge types: {types}"


def test_empty_graph(client_and_db):
    client, db = client_and_db
    h = _headers()
    resp = client.get("/api/v1/notes/graph?radius=1", headers=h)
    assert resp.status_code == 200
    data = resp.json()
    assert data["nodes"] == []
    assert data["edges"] == []
    assert data["truncated"] is False


@pytest.mark.parametrize("route", ["graph", "neighbors"])
def test_cursor_pages_cover_each_neighbor_once(client_and_db, route):
    client, db = client_and_db
    center = _create_note(client, "Center")
    neighbors = {_create_note(client, f"N{i}") for i in range(5)}
    headers = _headers()
    for neighbor in neighbors:
        link = client.post(f"/api/v1/notes/{center}/links", json={"to_note_id": neighbor}, headers=headers)
        assert link.status_code == 200, link.text

    path = "/api/v1/notes/graph" if route == "graph" else f"/api/v1/notes/{center}/neighbors"
    params = {"edge_types": "manual", "max_nodes": 3}
    if route == "graph":
        params["center_note_id"] = center
    seen = set()
    cursors = set()
    for _ in range(len(neighbors)):
        response = client.get(path, params=params, headers=headers)
        assert response.status_code == 200, response.text
        page = response.json()
        note_ids = {node["id"] for node in page["nodes"]}
        assert center in note_ids
        added = note_ids - {center}
        assert added and added.isdisjoint(seen)
        seen.update(added)
        if not page["has_more"]:
            assert page["cursor"] is None
            break
        assert page["cursor"] and page["cursor"] not in cursors
        cursors.add(page["cursor"])
        params["cursor"] = page["cursor"]
    else:
        pytest.fail("The graph cursor did not reach a terminal page")
    assert seen == neighbors
    for invalid in ("invalid-cursor", next(iter(cursors))):
        response = client.get(path, params={**params, "max_nodes": 2, "cursor": invalid}, headers=headers)
        assert response.status_code == 400, response.text


@pytest.mark.parametrize("route", ["graph", "neighbors"])
@pytest.mark.parametrize("graph_format", ["default", "cytoscape"])
def test_graph_metadata_describes_only_returned_edges(client_and_db, route, graph_format):
    client, db = client_and_db
    character_id = db.add_character_card({"name": "Source character"})
    conversation = db.add_conversation({
        "character_id": character_id, "title": "Source", "source": "book", "external_ref": "one",
    })
    center = db.add_note("Sourced note", "body", conversation_id=conversation)
    tag_id = db.add_keyword("topic")
    db.link_note_to_keyword(center, tag_id)
    neighbor = _create_note(client, "Neighbor")
    headers = _headers()
    link = client.post(f"/api/v1/notes/{center}/links", json={"to_note_id": neighbor}, headers=headers)
    assert link.status_code == 200, link.text

    path = "/api/v1/notes/graph" if route == "graph" else f"/api/v1/notes/{center}/neighbors"
    params = {"format": graph_format, "edge_types": "manual,tag_membership,source_membership"}
    if route == "graph":
        params["center_note_id"] = center
    for limits in ({}, {"max_edges": 0}, {"max_edges": 1}, {"max_nodes": 2}, {"max_degree": 1}):
        response = client.get(path, params={**params, **limits}, headers=headers)
        assert response.status_code == 200, response.text
        data = response.json()
        if graph_format == "cytoscape":
            nodes = [row["data"] for row in data["elements"]["nodes"]]
            edges = [row["data"] for row in data["elements"]["edges"]]
        else:
            nodes, edges = data["nodes"], data["edges"]
        if limits:
            assert data["truncated"]
            assert limits.keys() <= set(data["truncated_by"])
        else:
            assert {edge["type"] for edge in edges} == {"manual", "source_membership", "tag_membership"}
        if "max_edges" in limits:
            assert len(edges) == data["limits"]["max_edges"] == limits["max_edges"]
        for node in nodes:
            identifier = node["id"]
            assert node["degree"] == sum((e["source"] == identifier) + (e["target"] == identifier) for e in edges)
            if node["type"] == "note":
                tags = [e for e in edges if e["source"] == identifier and e["type"] == "tag_membership"]
                sources = [e["target"] for e in edges if e["source"] == identifier and e["type"] == "source_membership"]
                assert node.get("tag_count") == (len(tags) or None)
                assert node.get("primary_source_id") == (sources[0] if sources else None)


def test_invalid_edge_type_returns_400(client_and_db):
    """Invalid edge_types CSV value should return 400, not 500."""
    client, db = client_and_db
    h = _headers()
    n1 = _create_note(client, "A")
    resp = client.get(
        f"/api/v1/notes/graph?center_note_id={n1}&edge_types=bogus_type",
        headers=h,
    )
    assert resp.status_code == 400
    assert "Invalid edge_type" in resp.json()["detail"]


@pytest.mark.parametrize("route", ["graph", "neighbors"])
def test_graph_build_runs_off_the_event_loop_and_releases_its_connection(
    client_and_db,
    monkeypatch,
    route,
):
    """W7-2: the graph build must not block the event loop (#3101).

    The build runs on a worker thread, and that thread's database
    connection is released there, as the suggestion routes do.
    """
    client, db = client_and_db
    center = _create_note(client, "Center")
    builds: list[tuple[int, bool]] = []
    releases: list[int] = []
    original_generate = graph_service_module.NoteGraphService.generate_graph
    original_close = db.close_connection

    def generate(self, req):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            on_event_loop = False
        else:
            on_event_loop = True
        builds.append((threading.get_ident(), on_event_loop))
        return original_generate(self, req)

    def close():
        releases.append(threading.get_ident())
        original_close()

    monkeypatch.setattr(graph_service_module.NoteGraphService, "generate_graph", generate)
    monkeypatch.setattr(db, "close_connection", close)

    path = "/api/v1/notes/graph" if route == "graph" else f"/api/v1/notes/{center}/neighbors"
    params = {"center_note_id": center} if route == "graph" else {}
    response = client.get(path, params=params, headers=_headers())

    assert response.status_code == 200, response.text
    assert [on_event_loop for _, on_event_loop in builds] == [False]
    assert builds[0][0] in releases
