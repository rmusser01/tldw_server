"""
Integration tests for the Notes Graph /graph and /neighbors endpoints.

Uses a real ChaChaNotes DB with dependency overrides, matching the pattern
in tests/Notes_NEW/integration/test_notes_graph_edges.py.
"""

import asyncio
import contextlib
import importlib
import threading

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints.notes_graph import _can_use_heavy_graph_limits
from tldw_Server_API.app.core.AuthNZ.jwt_service import JWTService
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.settings import get_settings, reset_settings
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Notes_Graph import graph_service as graph_service_module
from tldw_Server_API.app.core.Notes_Graph.projection_service import NoteGraphProjectionService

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


@contextlib.contextmanager
def graph_app_client(db, monkeypatch):
    """Serve the full app, with its ChaCha operation middleware, against ``db``."""
    monkeypatch.setenv("TEST_MODE", "1")
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("JWT_ALGORITHM", "HS256")
    monkeypatch.setenv("JWT_SECRET_KEY", "graph_endpoint_tests_secret_1234567890")
    monkeypatch.setenv("MINIMAL_TEST_APP", "0")
    monkeypatch.setenv("ULTRA_MINIMAL_APP", "0")
    reset_settings()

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

    try:
        with TestClient(fastapi_app) as client:
            yield client
    finally:
        fastapi_app.dependency_overrides.clear()
        _restore_lightweight_app(app_main, monkeypatch)


@pytest.fixture()
def client_and_db(tmp_path, monkeypatch):
    db = CharactersRAGDB(str(tmp_path / "graph_endpoint.db"), client_id="1")
    try:
        with graph_app_client(db, monkeypatch) as client:
            yield client, db
    finally:
        db.close_connection()


def _restore_lightweight_app(app_main, monkeypatch):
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
    ("roles", "permissions", "is_admin", "allowed"),
    [
        ([], [], True, False),
        (["Admin"], [], False, True),
        ([], ["SYSTEM.CONFIGURE"], False, False),
        ([], ["system.configure"], False, False),
        ([], ["notes.graph.admin"], False, True),
        ([], ["*"], False, True),
    ],
)
def test_heavy_graph_permission_requires_verified_claims(roles, permissions, is_admin, allowed):
    principal = AuthPrincipal(
        kind="user", user_id=1, roles=roles, permissions=permissions, is_admin=is_admin
    )
    assert _can_use_heavy_graph_limits(principal) is allowed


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
def test_graph_build_runs_off_the_event_loop_and_keeps_its_sqlite_connection(
    client_and_db,
    monkeypatch,
    route,
):
    """W7-2: the graph build must not block the event loop (#3101).

    On SQLite the worker thread keeps its connection for its next request, as
    the Notes routes' worker calls do: closing it would checkpoint the WAL
    (TRUNCATE) on every graph read, which can wait on the busy handler.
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
    assert builds[0][0] not in releases


# ---------------------------------------------------------------------------
# Recency filter: flat time_start / time_end (#3558)
# ---------------------------------------------------------------------------


def _backdate(db, note_id, *, modified, created=None):
    db.execute_query(
        "UPDATE notes SET last_modified = ?, created_at = ? WHERE id = ?",
        (modified, created or modified, note_id),
        commit=True,
    )
    # A raw update marks the [[link]] projection dirty; settle it as the worker would.
    projection = NoteGraphProjectionService(db)
    while projection.process_dirty(limit=100):
        pass


def _note_ids(data):
    nodes = [row["data"] for row in data["elements"]["nodes"]] if "elements" in data else data["nodes"]
    return [node["id"] for node in nodes if node["type"] == "note"]


def test_graph_flat_time_bounds_filter_the_graph(client_and_db):
    client, db = client_and_db
    old = _create_note(client, "Old")
    recent = _create_note(client, "Recent")
    _backdate(db, old, modified="2024-01-01T00:00:00.000Z")

    unfiltered = client.get("/api/v1/notes/graph", headers=_headers())
    windowed = client.get(
        "/api/v1/notes/graph",
        params={"time_start": "2025-01-01T00:00:00Z"},
        headers=_headers(),
    )

    assert unfiltered.status_code == 200, unfiltered.text
    assert set(_note_ids(unfiltered.json())) == {old, recent}
    assert "time_filter" not in unfiltered.json()
    assert windowed.status_code == 200, windowed.text
    assert _note_ids(windowed.json()) == [recent]
    assert windowed.json()["time_filter"] == {
        "field": "updated_at",
        "start": "2025-01-01T00:00:00Z",
        "end": None,
    }


def test_graph_time_window_seeds_a_library_over_the_all_notes_cap(client_and_db, monkeypatch):
    client, db = client_and_db
    monkeypatch.setenv("NOTES_GRAPH_ALL_NOTES_NOTE_CAP", "2")
    for title in ("Old 1", "Old 2"):
        _backdate(db, _create_note(client, title), modified="2024-01-01T00:00:00.000Z")
    by_day = {}
    for day in (1, 2, 3):
        by_day[day] = _create_note(client, f"March {day}")
        _backdate(db, by_day[day], modified=f"2026-03-0{day}T00:00:00.000Z")

    unfiltered = client.get("/api/v1/notes/graph", headers=_headers())
    oversized = client.get(
        "/api/v1/notes/graph",
        params={"time_start": "2026-01-01T00:00:00Z", "max_nodes": 1001},
        headers=_headers(),
    )
    assert oversized.status_code == 422
    assert oversized.json()["detail"] == {
        "error_code": "limits_exceeded", "field": "max_nodes", "limit": 1000
    }
    recent = client.get(
        "/api/v1/notes/graph",
        params={"time_start": "2026-01-01T00:00:00Z", "max_nodes": 1000, "max_edges": 4000},
        headers=_headers(),
    )
    early_march = client.get(
        "/api/v1/notes/graph",
        params={"time_start": "2026-01-01T00:00:00Z", "time_end": "2026-03-01T12:00:00Z"},
        headers=_headers(),
    )

    assert unfiltered.status_code == 400, unfiltered.text
    assert recent.status_code == 200, recent.text
    data = recent.json()
    # The window holds three notes; the All-notes cap shows the two newest.
    assert _note_ids(data) == [by_day[3], by_day[2]]
    assert data["truncated"] is True
    assert "max_nodes" in data["truncated_by"]
    assert data["all_notes_eligible"] is False
    assert early_march.status_code == 200, early_march.text
    assert _note_ids(early_march.json()) == [by_day[1]]


def test_graph_time_range_field_created_at_reads_created_at(client_and_db):
    client, db = client_and_db
    edited = _create_note(client, "Created long ago, edited lately")
    created = _create_note(client, "Created lately, untouched since")
    _backdate(db, edited, modified="2026-03-01T00:00:00.000Z", created="2024-01-01T00:00:00.000Z")
    _backdate(db, created, modified="2024-01-01T00:00:00.000Z", created="2026-03-01T00:00:00.000Z")

    by_update = client.get(
        "/api/v1/notes/graph",
        params={"time_start": "2025-01-01T00:00:00Z"},
        headers=_headers(),
    )
    by_creation = client.get(
        "/api/v1/notes/graph",
        params={"time_start": "2025-01-01T00:00:00Z", "time_range_field": "created_at"},
        headers=_headers(),
    )

    assert by_update.status_code == 200, by_update.text
    assert _note_ids(by_update.json()) == [edited]
    assert by_creation.status_code == 200, by_creation.text
    assert _note_ids(by_creation.json()) == [created]
    assert by_creation.json()["time_filter"]["field"] == "created_at"


@pytest.mark.parametrize("route", ["graph", "neighbors"])
@pytest.mark.parametrize("graph_format", ["default", "cytoscape"])
def test_focused_time_window_keeps_the_focus_note(client_and_db, route, graph_format):
    client, db = client_and_db
    center = _create_note(client, "Center")
    recent = _create_note(client, "Recent neighbor")
    old = _create_note(client, "Old neighbor")
    for neighbor in (recent, old):
        link = client.post(f"/api/v1/notes/{center}/links", json={"to_note_id": neighbor}, headers=_headers())
        assert link.status_code == 200, link.text
    _backdate(db, center, modified="2024-01-01T00:00:00.000Z")
    _backdate(db, old, modified="2024-01-01T00:00:00.000Z")

    path = "/api/v1/notes/graph" if route == "graph" else f"/api/v1/notes/{center}/neighbors"
    params = {"time_start": "2025-01-01T00:00:00Z", "edge_types": "manual", "format": graph_format}
    if route == "graph":
        params["center_note_id"] = center
    response = client.get(path, params=params, headers=_headers())

    assert response.status_code == 200, response.text
    assert set(_note_ids(response.json())) == {center, recent}
    assert response.json()["time_filter"]["start"] == "2025-01-01T00:00:00Z"


@pytest.mark.parametrize("route", ["graph", "neighbors"])
@pytest.mark.parametrize(
    "legacy_param",
    [
        ("time_range", '{"start":"2026-01-01T00:00:00Z"}'),
        ("time_range.start", "2026-01-01T00:00:00Z"),
        ("time_range[start]", "2026-01-01T00:00:00Z"),
        ("time_range_start", "2026-01-01T00:00:00Z"),
    ],
)
def test_graph_refuses_time_range_spellings_it_would_ignore(client_and_db, route, legacy_param):
    """Each of these was a 422 or silently ignored before #3558; none may look applied now."""
    client, db = client_and_db
    center = _create_note(client, "Center")
    path = "/api/v1/notes/graph" if route == "graph" else f"/api/v1/notes/{center}/neighbors"

    response = client.get(path, params=[legacy_param], headers=_headers())

    assert response.status_code == 422, response.text
    assert "time_start" in response.text


@pytest.mark.parametrize("route", ["graph", "neighbors"])
def test_graph_rejects_a_window_that_ends_before_it_starts(client_and_db, route):
    client, db = client_and_db
    center = _create_note(client, "Center")
    path = "/api/v1/notes/graph" if route == "graph" else f"/api/v1/notes/{center}/neighbors"

    response = client.get(
        path,
        params={"time_start": "2026-02-01T00:00:00Z", "time_end": "2026-01-01T00:00:00Z"},
        headers=_headers(),
    )

    assert response.status_code == 422, response.text


# Bounds whose UTC instant falls outside datetime's range (#3558 review).
_OUT_OF_RANGE_BOUNDS = [
    {"time_start": "0001-01-01T00:00:00+01:00", "time_end": "2026-01-01T00:00:00Z"},
    {"time_end": "9999-12-31T23:59:59-01:00"},
]


@pytest.mark.parametrize("route", ["graph", "neighbors"])
@pytest.mark.parametrize("bounds", _OUT_OF_RANGE_BOUNDS, ids=["start-before-year-1", "end-after-year-9999"])
def test_graph_rejects_a_bound_outside_the_utc_range(client_and_db, route, bounds):
    client, _db = client_and_db
    center = _create_note(client, "Center")
    path = "/api/v1/notes/graph" if route == "graph" else f"/api/v1/notes/{center}/neighbors"
    params = {"center_note_id": center, **bounds} if route == "graph" else bounds

    response = client.get(path, params=params, headers=_headers())

    assert response.status_code == 422, response.text
    assert "supported" in response.text


def test_graph_and_neighbors_normalize_the_same_query_filters(client_and_db, monkeypatch):
    """Keep both HTTP routes in sync with direct model input and the neighbor overrides."""
    from tldw_Server_API.app.api.v1.schemas.notes_graph import EdgeType, NoteGraphRequest

    client, db = client_and_db
    center = _create_note(client, "Center")
    other = _create_note(client, "Neighbor")
    link = client.post(f"/api/v1/notes/{center}/links", json={"to_note_id": other}, headers=_headers())
    assert link.status_code == 200, link.text  # nosec B101
    _backdate(db, other, modified="2026-01-01T00:15:00+02:00")
    observed = []
    original = graph_service_module.NoteGraphService.generate_graph

    def observe(service, req):
        observed.append((req.center_note_id, req.radius, req.edge_types))
        return original(service, req)

    monkeypatch.setattr(graph_service_module.NoteGraphService, "generate_graph", observe)
    for route in ("graph", f"{center}/neighbors"):
        path = f"/api/v1/notes/{route}"
        params = [
            ("center_note_id", center if route == "graph" else other),
            ("radius", "1" if route == "graph" else "2"),
            ("time_start", "2025-12-31T22:15:00Z"),
            ("time_end", "2025-12-31T14:15:00-08:00"),
        ]
        for raw in ([], [" , ", ""], ["manual, wikilink"], ["wikilink", "manual"], [" wikilink, manual, ", "manual"]):
            response = client.get(path, params=params + [("edge_types", value) for value in raw], headers=_headers())
            assert response.status_code == 200, response.text  # nosec B101
            assert observed[-1] == (center, 1, NoteGraphRequest(edge_types=raw).edge_types)  # nosec B101
            assert set(_note_ids(response.json())) == {center, other}  # nosec B101
        invalid = client.get(
            path, params=params + [("edge_types", "manual"), ("edge_types", " , bad, wikilink")], headers=_headers()
        )
        assert invalid.status_code == 400, invalid.text  # nosec B101
        assert invalid.json()["detail"] == f"Invalid edge_type: 'bad'. Valid: {[edge.value for edge in EdgeType]}"  # nosec B101
