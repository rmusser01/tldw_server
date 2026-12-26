"""Collection-wide Reading highlight pagination through the real router and SQLite adapter."""

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_db_pool, get_request_user
from tldw_Server_API.app.api.v1.endpoints import reading_highlights
from tldw_Server_API.app.core.DB_Management import Collections_DB
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase, HighlightRow

pytestmark = pytest.mark.unit
PATH = "/api/v1/reading/highlights"


@pytest.fixture()
def db(tmp_path: Path) -> Iterator[CollectionsDatabase]:
    backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "reading.db")))
    try:
        yield CollectionsDatabase.from_backend(1, backend)
    finally:
        backend.get_pool().close_all()


@pytest.fixture()
def client(db: CollectionsDatabase, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    app = FastAPI()
    app.include_router(reading_highlights.router, prefix="/api/v1")
    app.dependency_overrides[get_request_user] = lambda: User(id=1, username="reader", email=None, is_active=True)
    app.dependency_overrides[get_db_pool] = lambda: None
    monkeypatch.setattr(
        CollectionsDatabase, "for_user", classmethod(lambda cls, user_id: cls.from_backend(user_id, db.backend))
    )
    with TestClient(app) as test_client:
        yield test_client


def item(db: CollectionsDatabase, slug: str, title: str | None, origin: str = "reading") -> int:
    return db.upsert_content_item(
        origin=origin,
        url=f"https://example.test/{slug}",
        canonical_url=None,
        domain=None,
        title=title,
        summary=None,
        content_hash=None,
        word_count=None,
        published_at=None,
    ).id


def highlight(
    db: CollectionsDatabase, item_id: int, quote: str, note: str | None = None, color: str | None = None
) -> HighlightRow:
    return db.create_highlight(
        item_id=item_id,
        quote=quote,
        note=note,
        color=color,
        start_offset=1,
        end_offset=3,
        anchor_strategy="exact_offset",
        content_hash_ref="saved-hash",
        context_before="before",
        context_after="after",
        state="stale",
    )


def test_page_order_and_full_highlight_payload(client, db, monkeypatch):
    now = "2026-04-02T12:00:00+00:00"
    monkeypatch.setattr(Collections_DB, "_utcnow_iso", lambda: now)
    first = item(db, "first", "First")
    second = item(db, "second", "Second")
    now = "2026-04-01T12:00:00+00:00"
    oldest = item(db, "old", None)

    late = highlight(db, second, "later within the newest article")
    now = "2026-03-01T12:00:00+00:00"
    early_a = highlight(db, second, "first tied highlight")
    early_b = highlight(db, second, "second tied highlight")
    using_first = highlight(db, first, "another article")
    untitled = highlight(db, oldest, "oldest article")
    expected = [early_a.id, early_b.id, late.id, using_first.id, untitled.id]
    for page in range(1, 5):
        r = client.get(PATH, params={"page": page, "size": 2})
        assert r.status_code == 200, r.text
        body = r.json()
        assert (body["page"], body["size"], body["total"]) == (page, 2, 5)
        assert [row["id"] for row in body["items"]] == expected[(page - 1) * 2 : page * 2]

    assert client.get(PATH, params={"page": 10**20}).json()["total"] == 5
    body = client.get(PATH).json()
    assert (body["page"], body["size"]) == (1, 20)
    assert [row["item_title"] for row in body["items"]] == ["Second", "Second", "Second", "First", "Untitled"]
    original = client.get(f"/api/v1/reading/items/{second}/highlights").json()
    assert {row["id"]: row for row in original} == {
        row["id"]: {key: value for key, value in row.items() if key != "item_title"}
        for row in body["items"]
        if row["item_id"] == second
    }


def test_only_owned_highlights_on_owned_reading_items_are_counted(client, db):
    other = CollectionsDatabase.from_backend(2, db.backend)
    mine = item(db, "mine", "Mine")
    theirs = item(other, "theirs", "Theirs")
    feed = item(db, "feed", "Feed", origin="feed")
    allowed = highlight(db, mine, "mine").id
    highlight(other, theirs, "theirs")
    # Historical rows predate the owned-reading-parent check on new highlights.
    db.backend.execute_many(
        "INSERT INTO reading_highlights (user_id, item_id, quote, created_at) VALUES (?, ?, ?, ?)",
        [(owner, parent, "legacy", "2025-01-01") for owner, parent in [(1, theirs), (2, mine), (1, feed), (1, 9999)]],
    )
    result = client.get(PATH)
    assert result.status_code == 200, result.text
    assert (result.json()["total"], [row["id"] for row in result.json()["items"]]) == (1, [allowed])


def test_search_literal_joined_quote_and_note_and_display_colors(client, db):
    owner = item(db, "filters", "Only the title matches")
    matching = highlight(db, owner, "100%_ÉCOLE", "PLEDGE", None).id
    empty_color = highlight(db, owner, "100AZécole", "PLEDGE", "").id
    yellow = highlight(db, owner, "Yellow", color="yellow").id
    blue = highlight(db, owner, "Back\\slash", "ÉCOLE", "blue").id
    cases = [
        ({"q": "%_"}, [matching]),
        ({"q": "_"}, [matching]),
        ({"q": "%"}, [matching]),
        ({"q": " École PLeD "}, [matching, empty_color]),
        ({"q": "\\"}, [blue]),
        ({"q": "école", "color": "blue"}, [blue]),
        ({"q": "Only the title"}, []),
        ({"color": "yellow"}, [matching, empty_color, yellow]),
        ({"color": "blue"}, [blue]),
    ]
    for filters, expected in cases:
        result = client.get(PATH, params={**filters, "size": 1})
        assert result.status_code == 200, result.text
        assert result.json()["total"] == len(expected), filters
        assert [r["id"] for r in result.json()["items"]] == expected[:1], filters
    assert (
        client.get(PATH, params={"q": "école", "color": "yellow", "page": 2, "size": 1}).json()["items"][0]["id"]
        == empty_color
    )


def test_pagination_bounds_and_empty_database(client):
    for invalid in [{"page": 0}, {"size": 0}, {"size": 201}]:
        assert client.get(PATH, params=invalid).status_code == 422
    huge_page = 10**20
    assert client.get(PATH, params={"page": huge_page}).json() == {
        "items": [],
        "total": 0,
        "page": huge_page,
        "size": 20,
    }


def test_identity_failure_remains_a_refusal(client):
    def denied():
        raise HTTPException(status_code=403, detail="refused")

    client.app.dependency_overrides[get_request_user] = denied
    assert client.get(PATH).status_code == 403


@pytest.mark.parametrize("article_count", [40, 401])
def test_page_reads_a_count_and_only_the_requested_rows(db, monkeypatch, article_count):
    with db.transaction():
        for index in range(article_count):
            article_id = item(db, str(index), f"Article {index}")
            highlight(db, article_id, "A highlight")
    backend = db.backend
    execute = backend.execute
    row_counts = []

    def count_results(query, params=None, connection=None, **kwargs):
        result = execute(query, params, connection=connection, **kwargs)
        row_counts.append(len(result.rows))
        return result

    monkeypatch.setattr(backend, "execute", count_results)
    rows, total = db.list_reading_highlights(page=1, size=5)
    assert (total, len(rows), row_counts) == (article_count, 5, [1, 5])


def test_page_total_and_rows_share_one_snapshot_during_deletion(db, monkeypatch):
    h = highlight(db, item(db, "snapshot", "Snapshot"), "deleted during this read")
    backend = db.backend
    execute = backend.execute
    committed = False

    def delete_after_count(query, params=None, connection=None, **kwargs):
        nonlocal committed
        result = execute(query, params, connection=connection, **kwargs)
        if not committed and "COUNT(*)" in query.upper() and "reading_highlights" in query:
            with sqlite3.connect(backend.config.sqlite_path) as writer:
                writer.execute("DELETE FROM reading_highlights WHERE id = ?", (h.id,))
            committed = True
        return result

    monkeypatch.setattr(backend, "execute", delete_after_count)
    rows, total = db.list_reading_highlights(page=1, size=20)
    assert committed
    assert (total, [row.id for row in rows]) == (1, [h.id])
    assert db.list_reading_highlights(page=1, size=20) == ([], 0)


def test_highlight_creation_rejects_foreign_and_missing_items(client, db):
    other = CollectionsDatabase.from_backend(2, db.backend)
    foreign_id = item(other, "foreign", "Foreign")
    for target in (foreign_id, 9999):
        with pytest.raises(KeyError):
            highlight(db, target, "denied")
        response = client.post(f"/api/v1/reading/items/{target}/highlight", json={"item_id": target, "quote": "denied"})
        assert response.status_code == 404
        assert response.json() == {"detail": "content_item_not_found"}
