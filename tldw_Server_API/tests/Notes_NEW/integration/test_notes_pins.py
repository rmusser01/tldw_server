"""Server-side note pins through the notes API (NL-10, decision 29).

A pin is ``notes.pinned_at``. It is not part of the note's Sync object, so it
never changes ``version`` or ``last_modified``, and every note write keeps it.
"""

from __future__ import annotations

import itertools
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_rate_limiter_dep
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import notes as notes_endpoints
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.integration


class _AllowRateLimiter:
    async def check_user_rate_limit(self, *_args, **_kwargs):  # noqa: ANN002, ANN003
        return True, {}


class _DenyRateLimiter:
    def __init__(self) -> None:
        self.actions: list[str] = []

    async def check_user_rate_limit(self, _user_id: int, action: str):  # noqa: ANN201
        self.actions.append(action)
        return False, {"retry_after": 7}


@contextmanager
def _notes_client(db: CharactersRAGDB, rate_limiter: object | None = None) -> Iterator[TestClient]:
    app = FastAPI()
    app.include_router(notes_endpoints.router, prefix="/api/v1/notes")

    async def override_user():
        return User(id=1, username="tester", email="tester@example.com", is_active=True, is_admin=True)

    async def override_rate_limiter_dep():
        return rate_limiter or _AllowRateLimiter()

    app.dependency_overrides[get_request_user] = override_user
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[get_rate_limiter_dep] = override_rate_limiter_dep
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


@pytest.fixture()
def notes_db(tmp_path: Path) -> Generator[CharactersRAGDB, None, None]:
    db = CharactersRAGDB(str(tmp_path / "notes_pins.db"), client_id="integration_user")
    yield db
    db.close_all_connections()


@pytest.fixture()
def notes_client(notes_db: CharactersRAGDB) -> Generator[TestClient, None, None]:
    with _notes_client(notes_db) as client:
        yield client


def _note(client: TestClient, note_id: str) -> dict:
    response = client.get(f"/api/v1/notes/{note_id}")
    assert response.status_code == 200, response.text
    return response.json()


def test_note_writes_through_the_api_keep_the_pin(notes_client: TestClient, notes_db: CharactersRAGDB) -> None:
    note_id = notes_db.add_note(title="Pinned plan", content="v1")
    pinned_at = notes_db.note_store.set_note_pinned(note_id, True)["pinned_at"]

    def stored_pin() -> object:
        return notes_db.get_note_by_id(note_id, include_deleted=True)["pinned_at"]

    patched = notes_client.patch(
        f"/api/v1/notes/{note_id}", json={"content": "v2"}, headers={"expected-version": "1"}
    )
    assert patched.status_code == 200, patched.text
    assert stored_pin() == pinned_at

    put = notes_client.put(
        f"/api/v1/notes/{note_id}", json={"title": "Pinned plan, renamed"}, headers={"expected-version": "2"}
    )
    assert put.status_code == 200, put.text
    assert stored_pin() == pinned_at

    tagged = notes_client.patch(
        f"/api/v1/notes/{note_id}", json={"keywords": ["kept"]}, headers={"expected-version": "3"}
    )
    assert tagged.status_code == 200, tagged.text
    assert tagged.json()["version"] == 4
    assert stored_pin() == pinned_at

    deleted = notes_client.delete(f"/api/v1/notes/{note_id}", headers={"expected-version": "4"})
    assert deleted.status_code == 204, deleted.text
    assert stored_pin() == pinned_at
    restored = notes_client.post(f"/api/v1/notes/{note_id}/restore", params={"expected_version": 5})
    assert restored.status_code == 200, restored.text
    assert stored_pin() == pinned_at
    assert _note(notes_client, note_id)["content"] == "v2"


# --- pin endpoints -----------------------------------------------------------------------------------------------


def _add_at(db: CharactersRAGDB, title: str, moment: str, content: str = "body") -> str:
    """Add a note whose created_at and last_modified are ``moment``."""
    note_id = db.add_note(title=title, content=content)
    db.execute_query(
        "UPDATE notes SET last_modified = ?, created_at = ? WHERE id = ?", (moment, moment, note_id), commit=True
    )
    return note_id


def _pin(client: TestClient, note_id: str) -> dict:
    response = client.put(f"/api/v1/notes/{note_id}/pin")
    assert response.status_code == 200, response.text
    return response.json()


def _ids(payload: dict) -> list[str]:
    return [note["id"] for note in payload["items"]]


@pytest.fixture()
def ticking_clock(notes_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stamp writes one second apart, so pins made back to back never share a millisecond."""
    ticks = itertools.count()

    def _now() -> str:
        moment = datetime(2026, 6, 1, tzinfo=timezone.utc) + timedelta(seconds=next(ticks))
        return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")

    monkeypatch.setattr(notes_db.ctx, "utc_now_iso", _now)


def test_pin_and_unpin_are_idempotent_and_keep_version_and_last_modified(
    notes_client: TestClient, notes_db: CharactersRAGDB
) -> None:
    note_id = notes_db.add_note(title="Plan", content="Body")
    before = _note(notes_client, note_id)
    assert before["pinned_at"] is None

    pinned = _pin(notes_client, note_id)
    assert set(pinned) == {"id", "pinned_at", "version"}
    assert pinned["id"] == note_id and pinned["version"] == before["version"]
    assert pinned["pinned_at"] is not None
    assert _pin(notes_client, note_id) == pinned

    after_pin = _note(notes_client, note_id)
    assert after_pin["pinned_at"] == pinned["pinned_at"]
    assert (after_pin["version"], after_pin["last_modified"]) == (before["version"], before["last_modified"])

    for _ in range(2):
        unpinned = notes_client.delete(f"/api/v1/notes/{note_id}/pin")
        assert unpinned.status_code == 200, unpinned.text
        assert unpinned.json() == {"id": note_id, "pinned_at": None, "version": before["version"]}
    after_unpin = _note(notes_client, note_id)
    assert after_unpin["pinned_at"] is None
    assert (after_unpin["version"], after_unpin["last_modified"]) == (before["version"], before["last_modified"])


def test_an_editor_holding_the_pre_pin_version_can_still_save(
    notes_client: TestClient, notes_db: CharactersRAGDB
) -> None:
    note_id = notes_db.add_note(title="Open in an editor", content="v1")
    expected_version = _note(notes_client, note_id)["version"]
    pinned_at = _pin(notes_client, note_id)["pinned_at"]

    saved = notes_client.patch(
        f"/api/v1/notes/{note_id}", json={"content": "v2"}, headers={"expected-version": str(expected_version)}
    )

    assert saved.status_code == 200, saved.text
    assert saved.json()["version"] == expected_version + 1
    assert saved.json()["pinned_at"] == pinned_at


def test_pin_endpoints_404_for_missing_and_trashed_notes(
    notes_client: TestClient, notes_db: CharactersRAGDB
) -> None:
    trashed = notes_db.add_note(title="Trashed", content="")
    notes_db.soft_delete_note(trashed, expected_version=1)
    for note_id in ("no-such-note", trashed):
        assert notes_client.put(f"/api/v1/notes/{note_id}/pin").status_code == 404
        assert notes_client.delete(f"/api/v1/notes/{note_id}/pin").status_code == 404


@pytest.mark.usefixtures("ticking_clock")
def test_pinned_first_holds_across_pages(notes_client: TestClient, notes_db: CharactersRAGDB) -> None:
    ids = [_add_at(notes_db, f"Note {i}", f"2026-01-0{i + 1}T00:00:00.000Z") for i in range(6)]
    # Newest-modified first is ids[5]..ids[0]. Pin two old notes, the oldest last: the pinned
    # group still lists newest-modified first, as the requested order says, not most recently pinned.
    _pin(notes_client, ids[1])
    _pin(notes_client, ids[0])
    expected = [ids[1], ids[0], ids[5], ids[4], ids[3], ids[2]]

    first = notes_client.get("/api/v1/notes/", params={"limit": 3, "offset": 0, "pinned_first": "true"}).json()
    second = notes_client.get("/api/v1/notes/", params={"limit": 3, "offset": 3, "pinned_first": "true"}).json()

    assert _ids(first) + _ids(second) == expected
    assert [note["pinned_at"] is not None for note in first["items"]] == [True, True, False]
    plain = notes_client.get("/api/v1/notes/", params={"limit": 6}).json()
    assert _ids(plain) == list(reversed(ids))  # pinned_first is opt-in
    by_title = notes_client.get(
        "/api/v1/notes/", params={"limit": 6, "pinned_first": "true", "sort_by": "title", "sort_order": "asc"}
    ).json()
    assert _ids(by_title) == [ids[0], ids[1], ids[2], ids[3], ids[4], ids[5]]


def test_pinned_first_in_tag_and_text_searches_but_not_relevance(
    notes_client: TestClient, notes_db: CharactersRAGDB
) -> None:
    ids = [
        _add_at(notes_db, f"Bread {i}", f"2026-02-0{i + 1}T00:00:00.000Z", content="sourdough " * (i + 1))
        for i in range(4)
    ]
    keyword_id = notes_db.add_keyword("baking")
    for note_id in ids:
        notes_db.link_note_to_keyword(note_id, keyword_id)
    _pin(notes_client, ids[0])
    pinned_then_newest = [ids[0], ids[3], ids[2], ids[1]]

    def search(**params) -> list[str]:  # noqa: ANN003
        response = notes_client.get("/api/v1/notes/search/", params={"limit": 2, **params})
        assert response.status_code == 200, response.text
        return _ids(response.json())

    tag_sorted = {"tokens": "baking", "sort_by": "last_modified", "sort_order": "desc", "pinned_first": "true"}
    assert search(offset=0, **tag_sorted) + search(offset=2, **tag_sorted) == pinned_then_newest
    # Tags alone have no best match: their default order (newest-modified first) takes pinned_first too.
    for tag_default in ({"tokens": "baking"}, {"tokens": "baking", "sort_by": "relevance", "sort_order": "asc"}):
        tag_default = {**tag_default, "pinned_first": "true"}
        assert search(offset=0, **tag_default) + search(offset=2, **tag_default) == pinned_then_newest
    assert search(offset=0, tokens="baking", limit=4) == [ids[3], ids[2], ids[1], ids[0]]
    text_sorted = {"query": "sourdough", "sort_by": "last_modified", "sort_order": "desc", "pinned_first": "true"}
    assert search(offset=0, **text_sorted) + search(offset=2, **text_sorted) == pinned_then_newest
    tag_and_text = {**text_sorted, "tokens": "baking"}
    assert search(offset=0, **tag_and_text) + search(offset=2, **tag_and_text) == pinned_then_newest

    best_match = search(offset=0, query="sourdough", limit=4)
    assert search(offset=0, query="sourdough", limit=4, pinned_first="true") == best_match
    assert search(offset=0, query="sourdough", limit=4, sort_by="relevance", pinned_first="true") == best_match


def test_trash_ignores_pins(notes_client: TestClient, notes_db: CharactersRAGDB) -> None:
    older = notes_db.add_note(title="Older", content="")
    newer = notes_db.add_note(title="Newer", content="")
    _pin(notes_client, older)
    notes_db.soft_delete_note(older, expected_version=1)
    notes_db.soft_delete_note(newer, expected_version=1)
    notes_db.execute_query(
        "UPDATE notes SET last_modified = CASE id WHEN ? THEN ? ELSE ? END",
        (older, "2026-03-01T00:00:00.000Z", "2026-03-02T00:00:00.000Z"),
        commit=True,
    )

    trash = notes_client.get("/api/v1/notes/trash", params={"pinned_first": "true"})

    assert trash.status_code == 200, trash.text
    assert _ids(trash.json()) == [newer, older]


def test_a_trashed_note_keeps_its_pin_until_restored(notes_client: TestClient, notes_db: CharactersRAGDB) -> None:
    """A pin rides through Trash: Trash reports it, unpin is 404 there, and restore brings it back."""
    note_id = notes_db.add_note(title="Pinned, then trashed", content="")
    pinned_at = _pin(notes_client, note_id)["pinned_at"]
    assert notes_client.delete(f"/api/v1/notes/{note_id}", headers={"expected-version": "1"}).status_code == 204

    trash = notes_client.get("/api/v1/notes/trash")
    assert trash.status_code == 200, trash.text
    assert [(note["id"], note["pinned_at"]) for note in trash.json()["items"]] == [(note_id, pinned_at)]
    assert notes_client.delete(f"/api/v1/notes/{note_id}/pin").status_code == 404
    assert notes_client.put(f"/api/v1/notes/{note_id}/pin").status_code == 404

    restored = notes_client.post(f"/api/v1/notes/{note_id}/restore", params={"expected_version": 2})
    assert restored.status_code == 200, restored.text
    assert restored.json()["pinned_at"] == pinned_at
    unpinned = notes_client.delete(f"/api/v1/notes/{note_id}/pin")
    assert unpinned.status_code == 200, unpinned.text
    assert unpinned.json()["pinned_at"] is None


@pytest.mark.usefixtures("ticking_clock")
def test_import_pins_stamps_the_given_order_and_reports_each_id(
    notes_client: TestClient, notes_db: CharactersRAGDB
) -> None:
    ids = [_add_at(notes_db, f"Local pin {i}", f"2026-04-0{i + 1}T00:00:00.000Z") for i in range(4)]
    already = _pin(notes_client, ids[3])

    response = notes_client.post(
        "/api/v1/notes/pins/import", json={"note_ids": [ids[2], "gone", ids[0], ids[3]]}
    )

    assert response.status_code == 200, response.text
    assert response.json() == {"pinned": [ids[2], ids[0]], "already_pinned": [ids[3]], "skipped": ["gone"]}
    # The device's newest pin gets the newest pinned_at; lists order the pinned group by the
    # requested sort (newest-modified first here), not by pin recency.
    assert _note(notes_client, ids[2])["pinned_at"] > _note(notes_client, ids[0])["pinned_at"]
    listed = notes_client.get("/api/v1/notes/", params={"pinned_first": "true"}).json()
    assert _ids(listed) == [ids[3], ids[2], ids[0], ids[1]]
    assert _note(notes_client, ids[3])["pinned_at"] == already["pinned_at"]
    assert _note(notes_client, ids[2])["version"] == 1


def test_import_pins_refuses_more_than_500_ids(notes_client: TestClient, notes_db: CharactersRAGDB) -> None:
    note_id = notes_db.add_note(title="Not pinned by a refused import", content="")

    response = notes_client.post("/api/v1/notes/pins/import", json={"note_ids": [note_id] * 501})

    assert response.status_code == 422, response.text
    assert _note(notes_client, note_id)["pinned_at"] is None
    accepted = notes_client.post("/api/v1/notes/pins/import", json={"note_ids": [note_id] * 500})
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["pinned"] == [note_id]


def test_import_pins_refuses_unknown_fields_and_over_long_ids(
    notes_client: TestClient, notes_db: CharactersRAGDB
) -> None:
    note_id = notes_db.add_note(title="Not pinned by a refused import", content="")

    unknown_field = notes_client.post("/api/v1/notes/pins/import", json={"note_ids": [note_id], "unpin_rest": True})
    over_long_id = notes_client.post("/api/v1/notes/pins/import", json={"note_ids": [note_id, "x" * 201]})
    empty_id = notes_client.post("/api/v1/notes/pins/import", json={"note_ids": [note_id, ""]})

    for refused in (unknown_field, over_long_id, empty_id):
        assert refused.status_code == 422, refused.text
    assert _note(notes_client, note_id)["pinned_at"] is None
    # Note ids are capped at 200 characters, as in the other notes requests.
    longest = notes_client.post("/api/v1/notes/pins/import", json={"note_ids": [note_id, "x" * 200]})
    assert longest.status_code == 200, longest.text
    assert longest.json() == {"pinned": [note_id], "already_pinned": [], "skipped": ["x" * 200]}


def test_pin_endpoints_answer_429_when_notes_update_is_rate_limited(notes_db: CharactersRAGDB) -> None:
    note_id = notes_db.add_note(title="Rate limited", content="")
    limiter = _DenyRateLimiter()

    with _notes_client(notes_db, limiter) as client:
        responses = [
            client.put(f"/api/v1/notes/{note_id}/pin"),
            client.delete(f"/api/v1/notes/{note_id}/pin"),
            client.post("/api/v1/notes/pins/import", json={"note_ids": [note_id]}),
        ]

    for response in responses:
        assert response.status_code == 429, response.text
        assert response.json()["detail"] == "Rate limit exceeded for notes.update"
        assert response.headers["Retry-After"] == "7"
    assert limiter.actions == ["notes.update"] * 3
    assert notes_db.get_note_by_id(note_id)["pinned_at"] is None
