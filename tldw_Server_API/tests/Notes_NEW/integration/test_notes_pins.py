"""Server-side note pins through the notes API (NL-10, decision 29).

A pin is ``notes.pinned_at``. It is not part of the note's Sync object, so it
never changes ``version`` or ``last_modified``, and every note write keeps it.
"""

from __future__ import annotations

from collections.abc import Generator, Iterator
from contextlib import contextmanager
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


@contextmanager
def _notes_client(db: CharactersRAGDB) -> Iterator[TestClient]:
    app = FastAPI()
    app.include_router(notes_endpoints.router, prefix="/api/v1/notes")

    async def override_user():
        return User(id=1, username="tester", email="tester@example.com", is_active=True, is_admin=True)

    async def override_rate_limiter_dep():
        return _AllowRateLimiter()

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
