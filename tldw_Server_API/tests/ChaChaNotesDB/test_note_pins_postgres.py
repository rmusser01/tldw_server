"""Server-side note pins on PostgreSQL (NL-10, decision 29).

Covers what only PostgreSQL can get wrong: ``pinned_at`` is TIMESTAMPTZ,
``(pinned_at IS NULL)`` orders lists and ``SELECT DISTINCT`` tag searches
(where every ORDER BY expression must be selected), and another owner's notes
sharing the database can be neither pinned nor imported. The v97->v98 upgrade itself is
covered by ``tests/DB_Management/test_chacha_migration_v92_pins.py``.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_rate_limiter_dep
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import notes as notes_endpoints
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.integration


class _AllowRateLimiter:
    async def check_user_rate_limit(self, *_args, **_kwargs):  # noqa: ANN002, ANN003
        return True, {}


@pytest.fixture()
def owners(pg_database_config: DatabaseConfig) -> Iterator[tuple[CharactersRAGDB, CharactersRAGDB]]:
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = CharactersRAGDB(db_path=":memory:", client_id="950101", backend=backend)
    other = CharactersRAGDB(db_path=":memory:", client_id="950102", backend=backend)
    try:
        yield db, other
    finally:
        other.close_all_connections()
        db.close_all_connections()


def _add(db: CharactersRAGDB, title: str, modified: str, content: str = "sourdough levain") -> str:
    note_id = db.add_note(title=title, content=content)
    db.execute_query(
        "UPDATE notes SET last_modified = ?, created_at = ? WHERE id = ?", (modified, modified, note_id), commit=True
    )
    return note_id


def _tag(db: CharactersRAGDB, note_id: str, keyword: str) -> None:
    existing = db.get_keyword_by_text(keyword)
    keyword_id = existing["id"] if existing else db.add_keyword(keyword)
    db.link_note_to_keyword(note_id, keyword_id)


def _ids(rows: list[dict]) -> list[str]:
    return [row["id"] for row in rows]


def test_postgres_pinned_first_lists_and_distinct_tag_searches(
    owners: tuple[CharactersRAGDB, CharactersRAGDB],
) -> None:
    db, other = owners
    columns = {column["name"]: column for column in db.backend.get_table_info("notes")}
    assert columns["pinned_at"]["type"] == "timestamp with time zone"
    assert columns["pinned_at"]["nullable"] is True

    apple = _add(db, "Apple", "2026-01-01T00:00:00+00:00")
    banana = _add(db, "banana", "2026-01-02T00:00:00+00:00")
    cherry = _add(db, "Cherry", "2026-01-03T00:00:00+00:00")
    damson = _add(db, "Damson", "2026-01-04T00:00:00+00:00")
    for note_id in (apple, banana, cherry, damson):
        _tag(db, note_id, "baking")
    foreign = _add(other, "Another owner's apple", "2026-01-05T00:00:00+00:00")
    _tag(other, foreign, "baking")
    other.note_store.set_note_pinned(foreign, True)

    store = db.note_store
    imported = store.import_note_pins([banana, apple, foreign])
    assert imported == {"pinned": [banana, apple], "already_pinned": [], "skipped": [foreign]}
    pinned_first = [banana, apple, damson, cherry]

    pages = store.list_notes(limit=2, offset=0, pinned_first=True) + store.list_notes(
        limit=2, offset=2, pinned_first=True
    )
    assert _ids(pages) == pinned_first
    assert _ids(store.list_notes(limit=10)) == [damson, cherry, banana, apple]

    tag_pages = [
        store.search_notes_with_keywords(
            None, ["baking"], limit=2, offset=offset, sort_by="last_modified", sort_order="desc", pinned_first=True
        )
        for offset in (0, 2)
    ]
    assert _ids(tag_pages[0] + tag_pages[1]) == pinned_first
    # Tags alone, unsorted: newest-modified first, which takes pinned_first too.
    tag_default_pages = [
        store.search_notes_with_keywords(None, ["baking"], limit=2, offset=offset, pinned_first=True) for offset in (0, 2)
    ]
    assert _ids(tag_default_pages[0] + tag_default_pages[1]) == pinned_first
    # The title sort adds LOWER(title), and pinned_first (pinned_at IS NULL), to the SELECT DISTINCT list.
    by_title = store.search_notes_with_keywords(
        "sourdough", ["baking"], limit=10, sort_by="title", sort_order="desc", pinned_first=True
    )
    assert _ids(by_title) == [banana, apple, damson, cherry]
    # Inside the pinned group the title order holds, whatever the pin order.
    assert _ids(store.search_notes("sourdough", limit=10, sort_by="title", sort_order="asc", pinned_first=True)) == [
        apple,
        banana,
        cherry,
        damson,
    ]
    relevance = _ids(store.search_notes_with_keywords("sourdough", ["baking"], limit=10))
    assert _ids(store.search_notes_with_keywords("sourdough", ["baking"], limit=10, pinned_first=True)) == relevance


def test_postgres_pin_endpoints_hide_another_owners_note(
    owners: tuple[CharactersRAGDB, CharactersRAGDB],
) -> None:
    db, other = owners
    own = db.add_note(title="Mine", content="")
    foreign = other.add_note(title="Theirs", content="")

    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(notes_endpoints.router, prefix="/api/v1/notes")

    async def override_user():
        return User(id=950101, username="pins", email="pins@example.com", is_active=True, is_admin=False)

    async def override_rate_limiter_dep():
        return _AllowRateLimiter()

    app.dependency_overrides[get_request_user] = override_user
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[get_rate_limiter_dep] = override_rate_limiter_dep
    with TestClient(app) as client:
        assert client.put(f"/api/v1/notes/{foreign}/pin").status_code == 404
        assert client.delete(f"/api/v1/notes/{foreign}/pin").status_code == 404
        pinned = client.put(f"/api/v1/notes/{own}/pin")
        assert pinned.status_code == 200, pinned.text
        assert pinned.json()["version"] == 1
        listed = client.get("/api/v1/notes/", params={"pinned_first": "true"})
        assert listed.status_code == 200, listed.text
        assert [note["id"] for note in listed.json()["items"]] == [own]
        assert listed.json()["items"][0]["pinned_at"] == pinned.json()["pinned_at"]
    app.dependency_overrides.clear()
    assert other.get_note_by_id(foreign)["pinned_at"] is None
