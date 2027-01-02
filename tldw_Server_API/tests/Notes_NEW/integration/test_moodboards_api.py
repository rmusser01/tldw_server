"""
Integration tests for Notes moodboard API endpoints using a lightweight app.
"""

import json
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_rate_limiter_dep
from tldw_Server_API.app.api.v1.endpoints import notes as notes_endpoints
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


pytestmark = pytest.mark.integration


class _AllowRateLimiter:
    async def check_user_rate_limit(self, *_args, **_kwargs):  # noqa: ANN002, ANN003
        return True, {}


def _set_raw_moodboard_smart_rule(
    db: CharactersRAGDB,
    moodboard_id: int,
    payload: dict[str, object],
) -> None:
    stored = db.get_moodboard_by_id(moodboard_id)
    assert stored is not None
    dataset_id = stored.get("dataset_id")
    with db.transaction() as conn:
        if db.backend_type == BackendType.POSTGRESQL and dataset_id is not None:
            db._set_notes_moodboard_studio_v61_dataset_scope(conn, str(dataset_id))
        cursor = conn.execute(
            "UPDATE moodboards SET smart_rule_json=? WHERE id=?",
            (json.dumps(payload), moodboard_id),
        )
        assert cursor.rowcount == 1


@pytest.fixture()
def moodboard_client(tmp_path: Path, request: pytest.FixtureRequest) -> Generator[TestClient, None, None]:
    backend = None
    if getattr(request, "param", "sqlite") == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    owner = "1" if backend is not None else "integration_user"
    db = CharactersRAGDB(tmp_path / "moodboards_api.db", client_id=owner, backend=backend)

    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(notes_endpoints.router, prefix="/api/v1/notes")

    async def override_user():
        return User(id=1, username="tester", email="tester@example.com", is_active=True, is_admin=True)

    def override_db_dep():
        return db

    async def override_rate_limiter_dep():
        return _AllowRateLimiter()

    app.dependency_overrides[get_request_user] = override_user
    app.dependency_overrides[get_chacha_db_for_user] = override_db_dep
    app.dependency_overrides[get_rate_limiter_dep] = override_rate_limiter_dep

    with TestClient(app) as client:
        yield client

    app.dependency_overrides.clear()
    try:
        db.close_all_connections()
        if backend is not None:
            backend.get_pool().close_all()
    except Exception:
        _ = None


def test_moodboard_crud_and_membership_flow(moodboard_client: TestClient):
    client = moodboard_client

    note_manual = client.post("/api/v1/notes/", json={"title": "Manual mood", "content": "A"}).json()
    note_both = client.post("/api/v1/notes/", json={"title": "Palette mood", "content": "B"}).json()

    keyword = client.post("/api/v1/notes/keywords/", json={"keyword": "palette"}).json()
    kw_id = keyword["id"]
    assert client.post(f"/api/v1/notes/{note_both['id']}/keywords/{kw_id}").status_code == 200

    create_resp = client.post(
        "/api/v1/notes/moodboards",
        json={
            "name": "Inspiration",
            "description": "Visual ideas",
            "smart_rule": {"keyword_tokens": ["palette"]},
        },
    )
    assert create_resp.status_code == 201, create_resp.text
    moodboard = create_resp.json()
    moodboard_id = moodboard["id"]

    get_resp = client.get(f"/api/v1/notes/moodboards/{moodboard_id}")
    assert get_resp.status_code == 200
    fetched = get_resp.json()
    assert fetched["name"] == "Inspiration"
    assert fetched["smart_rule"]["keyword_tokens"] == ["palette"]

    list_resp = client.get("/api/v1/notes/moodboards")
    assert list_resp.status_code == 200
    list_payload = list_resp.json()
    boards = list_payload["moodboards"]
    assert any(int(item["id"]) == int(moodboard_id) for item in boards)
    assert list_payload["count"] == 1
    assert list_payload["total"] == 1
    assert list_payload["limit"] == 100
    assert list_payload["offset"] == 0
    assert list_payload["pagination"] == {
        "mode": "offset",
        "limit": 100,
        "offset": 0,
        "total": 1,
        "has_more": False,
        "next_offset": None,
    }
    assert list_payload["has_more"] is False
    assert list_payload["next_offset"] is None

    pin_manual = client.post(f"/api/v1/notes/moodboards/{moodboard_id}/notes/{note_manual['id']}")
    pin_both = client.post(f"/api/v1/notes/moodboards/{moodboard_id}/notes/{note_both['id']}")
    pin_both_duplicate = client.post(f"/api/v1/notes/moodboards/{moodboard_id}/notes/{note_both['id']}")
    assert pin_manual.status_code == 200
    assert pin_both.status_code == 200
    assert pin_both_duplicate.status_code == 200
    assert pin_both_duplicate.json()["success"] is False

    board_notes = client.get(f"/api/v1/notes/moodboards/{moodboard_id}/notes")
    assert board_notes.status_code == 200
    notes_payload = board_notes.json()["notes"]
    by_id = {row["id"]: row for row in notes_payload}
    assert by_id[note_manual["id"]]["membership_source"] == "manual"
    assert by_id[note_both["id"]]["membership_source"] == "both"

    paged = client.get(f"/api/v1/notes/moodboards/{moodboard_id}/notes?limit=1&offset=0")
    assert paged.status_code == 200
    paged_body = paged.json()
    assert paged_body["count"] == 1
    assert paged_body["total"] == 2
    assert paged_body["pagination"] == {
        "mode": "offset",
        "limit": 1,
        "offset": 0,
        "total": 2,
        "has_more": True,
        "next_offset": 1,
    }
    assert paged_body["has_more"] is True
    assert paged_body["next_offset"] == 1

    unpin_both = client.delete(f"/api/v1/notes/moodboards/{moodboard_id}/notes/{note_both['id']}")
    assert unpin_both.status_code == 200
    assert unpin_both.json()["success"] is True

    board_notes_after = client.get(f"/api/v1/notes/moodboards/{moodboard_id}/notes")
    assert board_notes_after.status_code == 200
    by_id_after = {row["id"]: row for row in board_notes_after.json()["notes"]}
    assert by_id_after[note_both["id"]]["membership_source"] == "smart"

    patch_resp = client.patch(
        f"/api/v1/notes/moodboards/{moodboard_id}",
        json={"name": "Inspiration Updated"},
        headers={"expected-version": str(fetched["version"])},
    )
    assert patch_resp.status_code == 200, patch_resp.text
    patched = patch_resp.json()
    assert patched["name"] == "Inspiration Updated"

    delete_resp = client.delete(
        f"/api/v1/notes/moodboards/{moodboard_id}",
        headers={"expected-version": str(patched["version"])},
    )
    assert delete_resp.status_code == 204
    assert client.get(f"/api/v1/notes/moodboards/{moodboard_id}").status_code == 404


def test_moodboard_not_found_endpoints(moodboard_client: TestClient):
    client = moodboard_client
    assert client.get("/api/v1/notes/moodboards/999999").status_code == 404
    assert client.get("/api/v1/notes/moodboards/999999/notes").status_code == 404


@pytest.mark.parametrize("operation", ["create", "get", "update"])
def test_malformed_stored_moodboard_returns_sanitized_server_error(
    moodboard_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    app = moodboard_client.app
    assert isinstance(app, FastAPI)
    db = app.dependency_overrides[get_chacha_db_for_user]()
    assert isinstance(db, CharactersRAGDB)
    stored_secret = "private-row-value-" + "x" * 2001
    path = "/api/v1/notes/moodboards"
    if operation == "create":
        original_add = db.add_moodboard

        def add_malformed_moodboard(name: str, description: str | None = None, smart_rule: object = None) -> int | None:
            return original_add(name=name, description=stored_secret, smart_rule=smart_rule)

        monkeypatch.setattr(db, "add_moodboard", add_malformed_moodboard)
    else:
        moodboard_id = db.add_moodboard(name="Stored board", description=stored_secret)
        path += f"/{moodboard_id}"

    with TestClient(moodboard_client.app, raise_server_exceptions=False) as client:
        if operation == "create":
            response = client.post(path, json={"name": "Valid request"})
        elif operation == "get":
            response = client.get(path)
        else:
            response = client.patch(path, json={"name": "Updated board"}, headers={"expected-version": "1"})

    assert response.status_code == 500, response.text
    assert "private-row-value-" not in response.text
    assert "input_value" not in response.text


@pytest.mark.parametrize("moodboard_client", ["sqlite", "postgres"], indirect=True)
def test_smart_collection_membership_and_persisted_rules(moodboard_client):
    client = moodboard_client
    db = client.app.dependency_overrides[get_chacha_db_for_user]()
    research = db.add_keyword_collection("Research")
    travel = db.add_keyword_collection("Travel")
    paper = db.add_keyword("paper")
    train = db.add_keyword("train")
    color = db.add_keyword("red")
    assert db.link_collection_to_keyword(research, paper)
    assert db.link_collection_to_keyword(travel, train)
    smart = db.add_note("Atlas", "matching text")
    both = db.add_note("Colors", "matching text")
    manual = db.add_note("Timetable", "matching text")
    excluded = db.add_note("Unpinned travel", "matching text")
    different_text = db.add_note("Appendix", "other content")
    for note in (smart, both, different_text):
        assert db.link_note_to_keyword(note, paper)
    for note in (manual, excluded):
        assert db.link_note_to_keyword(note, train)
    assert db.link_note_to_keyword(both, color)

    boards = "/api/v1/notes/moodboards"
    response = client.post(boards, json={"name": "Research", "smart_rule": {"notebook_collection_ids": [research]}})
    assert response.status_code == 201, response.text
    board = response.json()
    path = f"{boards}/{board['id']}"
    members = client.get(f"{path}/notes").json()
    assert {row["id"] for row in members["notes"]} == {smart, both, different_text}
    assert members["total"] == 3
    assert board["smart_rule"]["notebook_collection_ids"] == [research]
    assert client.get(path).json()["smart_rule"] == board["smart_rule"]
    assert client.get(boards).json()["items"][0]["smart_rule"] == board["smart_rule"]

    assert db.link_note_to_moodboard(board["id"], manual)
    assert db.link_note_to_moodboard(board["id"], both)
    rule = dict(board["smart_rule"], query="matching text")
    patched = client.patch(path, json={"smart_rule": rule}, headers={"expected-version": str(board["version"])})
    assert patched.status_code == 200, patched.text
    expected = {smart: "smart", both: "both", manual: "manual"}

    def paged_members():
        result = {}
        for offset in range(len(expected)):
            page = client.get(f"{path}/notes", params={"offset": offset, "limit": 1}).json()
            assert page["total"] == len(expected)
            assert page["has_more"] == (offset + 1 < len(expected))
            (row,) = page["notes"]
            result[row["id"]] = row["membership_source"]
        return result

    assert paged_members() == expected
    # Inject an earlier persisted integer-ID encoding, bypassing current write normalization.
    _set_raw_moodboard_smart_rule(db, board["id"], {"collection_ids": [research], "query": "matching text"})
    assert paged_members() == expected
    _set_raw_moodboard_smart_rule(db, board["id"], {"collection_ids": [research, travel]})
    union = client.get(f"{path}/notes").json()
    assert union["total"] == 5
    assert {row["id"] for row in union["notes"]} == {smart, both, manual, excluded, different_text}
    # The two restrictions may be satisfied by different keywords on the same note.
    _set_raw_moodboard_smart_rule(db, board["id"], {"notebook_collection_ids": [research], "keyword_tokens": ["red"]})
    rows = client.get(f"{path}/notes").json()["notes"]
    assert {row["id"]: row["membership_source"] for row in rows} == {both: "both", manual: "manual"}
    # Removing the matching collection disqualifies its smart results and preserves both pins.
    assert db.soft_delete_keyword_collection(research, expected_version=1)
    rows = client.get(f"{path}/notes").json()["notes"]
    assert {row["id"]: row["membership_source"] for row in rows} == {both: "manual", manual: "manual"}


@pytest.mark.parametrize("moodboard_client", ["sqlite", "postgres"], indirect=True)
def test_smart_dates_are_inclusive_utc_instants(moodboard_client):
    client = moodboard_client
    db = client.app.dependency_overrides[get_chacha_db_for_user]()
    notes = {}
    for index, (title, instant) in enumerate((
        ("Before", "2025-01-01T23:59:59.123455Z"),
        ("UTC", "2025-01-01T23:59:59.123456Z"),
        ("Offset", "2025-01-02T01:59:59.123456+02:00"),
        ("Naive", "2025-01-01 23:59:59.123456"),
        ("After", "2025-01-01T18:59:59.123457-05:00"),
    )):
        note_id = f"00000000-0000-4000-8000-{index:012d}"
        notes[title] = db.add_note(title, "content", note_id=note_id)
        with db.transaction() as conn:
            if db.backend_type == BackendType.POSTGRESQL:
                conn.execute("SET LOCAL TIME ZONE 'UTC'")
            cursor = conn.execute("UPDATE notes SET last_modified=? WHERE id=?", (instant, notes[title]))
            assert cursor.rowcount == 1

    naive = "2025-01-01T23:59:59.123456"
    offset = "2025-01-02T01:59:59.123456+02:00"
    boards = "/api/v1/notes/moodboards"
    response = client.post(boards, json={
        "name": "Boundary", "smart_rule": {"updated": {"after": naive, "before": offset}},
    })
    assert response.status_code == 201, response.text
    board = response.json()
    expected_time = naive + "Z"
    assert board["smart_rule"]["updated"] == {"after": expected_time, "before": expected_time}
    path = f"{boards}/{board['id']}"

    def assert_members():
        members = client.get(f"{path}/notes").json()
        assert members["total"] == 3
        assert [row["id"] for row in members["notes"]] == [notes["Naive"], notes["Offset"], notes["UTC"]]

    assert_members()
    patched = client.patch(path, headers={"expected-version": str(board["version"])}, json={
        "smart_rule": {"updated": {"after": offset, "before": naive}},
    })
    assert patched.status_code == 200, patched.text
    assert_members()
    _set_raw_moodboard_smart_rule(db, board["id"], {"updated_after": offset, "updated_before": naive})
    assert_members()
    assert client.get(path).json()["smart_rule"]["updated"] == board["smart_rule"]["updated"]
    reversed_range = {"after": "2025-01-02T00:00:00", "before": offset}
    invalid = client.patch(path, headers={"expected-version": str(patched.json()["version"])},
                           json={"smart_rule": {"updated": reversed_range}})
    assert invalid.status_code == 422
