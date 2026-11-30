"""Reading highlights and archived saves through native Collections storage."""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from threading import Barrier
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_db_pool, get_request_user
from tldw_Server_API.app.api.v1.API_Deps.Collections_DB_Deps import get_collections_db_for_user
from tldw_Server_API.app.api.v1.endpoints import reading, reading_highlights
from tldw_Server_API.app.core.Collections import reading_service
from tldw_Server_API.app.core.Collections.utils import hash_text_sha256
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths


@pytest.fixture(params=("sqlite", "postgres"))
def db(request, tmp_path):
    config = (
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "reading.db"))
        if request.param == "sqlite"
        else request.getfixturevalue("pg_database_config")
    )
    backend = DatabaseBackendFactory.create_backend(config)
    try:
        yield CollectionsDatabase.from_backend(1, backend)
    finally:
        CollectionsDatabase._bootstrapped_backend_targets.discard(CollectionsDatabase._backend_target_key(backend))
        backend.get_pool().close_all()


@pytest.fixture()
def client(db, monkeypatch):
    app = FastAPI()
    app.include_router(reading.router)
    app.include_router(reading_highlights.router)
    app.dependency_overrides[get_request_user] = lambda: User(id=1, username="reader", is_active=True)
    app.dependency_overrides[get_db_pool] = lambda: None
    app.dependency_overrides[get_collections_db_for_user] = lambda: db
    monkeypatch.setattr(reading_highlights, "record_reading_highlight_created", lambda **kwargs: None)
    monkeypatch.setattr(reading_highlights, "record_reading_highlight_updated", lambda **kwargs: None)
    with TestClient(app) as http:
        yield http


def item(db, slug, text=None, *, origin="reading"):
    return db.upsert_content_item(
        origin=origin,
        url=f"https://example.test/{slug}",
        canonical_url=None,
        domain=None,
        title=slug,
        summary=text,
        content_hash=hash_text_sha256(text),
        word_count=None,
        published_at=None,
    ).id


def highlight(db, article, quote, **kwargs):
    return db.create_highlight(
        article, quote, kwargs.pop("start_offset", None), kwargs.pop("end_offset", None), None, None, **kwargs
    )


def test_highlight_requires_matching_owned_reading_parent(client, db):
    other = CollectionsDatabase.from_backend(2, db.backend)
    foreign = item(other, "theirs")
    feed = item(db, "feed", origin="feed")
    mine = item(db, "mine")
    for invalid_id in (foreign, feed, 999999):
        resp = client.post(f"/reading/items/{invalid_id}/highlight", json={"item_id": invalid_id, "quote": "note"})
        assert resp.status_code == 404, resp.text
        with pytest.raises(KeyError, match="content_item_not_found"):
            highlight(db, invalid_id, "note")
        assert not db.list_highlights_by_item(invalid_id)
    path = f"/reading/items/{mine}/highlight"
    assert client.post(path, json={"item_id": foreign, "quote": "mismatch"}).status_code == 422
    for body in ({"quote": "path only"}, {"item_id": mine, "quote": "matching legacy body"}):
        resp = client.post(path, json=body)
        assert resp.status_code == 200, resp.text
        assert resp.json()["item_id"] == mine
    assert len(db.list_highlights_by_item(mine)) == 2


def test_exact_and_fuzzy_anchors_on_known_text(client, db):
    article = item(db, "anchors", "One Cat two Cat")
    path = f"/reading/items/{article}/highlight"

    def post(**selection):
        return client.post(path, json={"item_id": article, "quote": "Cat", **selection})

    for offsets in ({}, {"start_offset": 0}, {"start_offset": 12, "end_offset": 13}):
        assert post(anchor_strategy="exact_offset", **offsets).status_code == 422
    assert db.list_highlights_by_item(article) == []

    exact = post(anchor_strategy="exact_offset", start_offset=12).json()
    assert (exact["state"], exact["start_offset"], exact["end_offset"], exact["context_before"]) == (
        "active",
        12,
        15,
        "One Cat two ",
    )
    relocated = post(start_offset=0, end_offset=3).json()
    assert (relocated["state"], relocated["start_offset"], relocated["end_offset"]) == ("active", 4, 7)
    stale = post(quote="absent", start_offset=0, end_offset=3).json()
    assert (stale["state"], stale["start_offset"], stale["end_offset"]) == ("stale", None, None)
    assert db.get_highlight(stale["id"]).state == "stale"


def test_parent_deleted_after_api_read_rejects_insert(db, client, monkeypatch):
    article = item(db, "race", "quote")
    original = db.create_highlight

    def insert_after_delete(**kwargs):
        db.delete_content_item(article)
        return original(**kwargs)

    monkeypatch.setattr(db, "create_highlight", insert_after_delete)
    resp = client.post(f"/reading/items/{article}/highlight", json={"item_id": article, "quote": "quote"})
    assert resp.status_code == 404, resp.text
    assert db.list_highlights_by_item(article) == []


def test_concurrent_parent_delete_leaves_no_highlights(db):
    keep = item(db, "keep")
    kept = highlight(db, keep, "keep")
    article = item(db, "concurrent")
    highlight(db, article, "already there")
    start = Barrier(2)

    def create():
        start.wait(timeout=5)
        try:
            highlight(db, article, "concurrent")
        except KeyError as exc:
            assert exc.args == ("content_item_not_found",)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(create)
        start.wait(timeout=5)
        db.delete_content_item(article)
        future.result(timeout=10)
    assert db.list_highlights_by_item(article) == []
    assert db.get_highlight(kept.id).item_id == keep


def test_bulk_reanchor_preserves_results_and_public_patch_without_row_rereads(db, client, monkeypatch):
    article = item(db, "bulk", "new quote")
    ids = [highlight(db, article, "quote").id for _ in range(100)]
    stale = highlight(db, article, "gone")
    already_stale = highlight(db, article, "gone", state="stale")
    historic_exact = highlight(db, article, "quote", anchor_strategy="exact_offset")
    empty = highlight(db, article, "")
    queries = []
    execute = db.backend.execute

    def observed(sql, *args, **kwargs):
        if "reading_highlights" in sql and sql.lstrip().upper().startswith("SELECT"):
            queries.append(sql)
        return execute(sql, *args, **kwargs)

    monkeypatch.setattr(db.backend, "execute", observed)
    counts = db.reanchor_highlights_for_item(article, content_text="new quote", content_hash="updated")
    assert len(queries) == 1
    assert counts == {"updated": 100, "stale": 3, "skipped": 1}
    rows = {row.id: row for row in db.list_highlights_by_item(article)}
    assert all(
        (rows[id_].start_offset, rows[id_].end_offset, rows[id_].content_hash_ref) == (4, 9, "updated") for id_ in ids
    )
    assert all(rows[h.id].state == "stale" for h in (stale, already_stale, historic_exact))
    assert rows[empty.id] == empty
    resp = client.patch(f"/reading/highlights/{ids[0]}", json={"color": "blue"})
    assert resp.status_code == 200, resp.text
    assert (resp.json()["color"], resp.json()["start_offset"], resp.json()["quote"]) == ("blue", 4, "quote")


def test_partial_bulk_reanchor_rolls_back_both_states(db, monkeypatch):
    article = item(db, "rollback", "quote")
    before = [highlight(db, article, quote) for quote in ("quote", "absent")]
    execute = db.backend.execute_many

    def fail_on_stale(sql, *args, **kwargs):
        if "SET state = 'stale'" in sql:
            raise RuntimeError("interrupted")
        return execute(sql, *args, **kwargs)

    monkeypatch.setattr(db.backend, "execute_many", fail_on_stale)
    with pytest.raises(RuntimeError, match="interrupted"):
        db.reanchor_highlights_for_item(article, content_text="moved quote", content_hash="new")
    assert {row.id: row for row in db.list_highlights_by_item(article)} == {row.id: row for row in before}


def test_archived_save_through_reading_api(client, db, tmp_path, monkeypatch):
    monkeypatch.setattr(CollectionsDatabase, "for_user", classmethod(lambda cls, user_id: db))
    monkeypatch.setattr(DatabasePaths, "get_user_base_directory", lambda user_id: tmp_path)
    monkeypatch.setattr(reading, "is_collections_reading_archive_controls_enabled", lambda: True)
    monkeypatch.setattr(reading, "record_reading_item_saved", lambda **kwargs: None)
    enqueue = AsyncMock()
    monkeypatch.setattr(reading_service, "enqueue_embeddings_job_for_item", enqueue)
    response = client.post(
        "/reading/save",
        json={
            "url": "https://example.org/mounted",
            "content": "archived content",
            "archive_mode": "always",
        },
    )
    assert response.status_code == 200, response.text
    saved = db.get_content_item(response.json()["id"])
    metadata = json.loads(saved.metadata_json)
    archive = db.get_output_artifact(metadata["archive_output_id"])
    assert "archived content" in (DatabasePaths.get_user_outputs_dir(1) / archive.storage_path).read_text()
    assert enqueue.await_args.kwargs["item_id"] == saved.id


@pytest.mark.asyncio
async def test_archived_new_changed_and_unchanged_saves_preserve_flags_and_side_effects(db, tmp_path, monkeypatch):
    monkeypatch.setattr(CollectionsDatabase, "for_user", classmethod(lambda cls, user_id: db))
    monkeypatch.setattr(DatabasePaths, "get_user_base_directory", lambda user_id: tmp_path)
    enqueue = AsyncMock()
    monkeypatch.setattr(reading_service, "enqueue_embeddings_job_for_item", enqueue)
    clock = Mock(wraps=datetime)
    monkeypatch.setattr(reading_service, "datetime", clock)
    service = reading_service.ReadingService(1)

    async def save(text, second):
        clock.now.return_value = datetime(2026, 1, 1, 0, 0, second, tzinfo=timezone.utc)
        result = await service.save_url(
            url="https://example.org/article",
            title_override="Article",
            content_override=text,
            archive_mode="always",
        )
        assert result.archive_error is None
        archive = db.get_output_artifact(result.archive_output_id)
        assert text in (DatabasePaths.get_user_outputs_dir(1) / archive.storage_path).read_text()
        assert json.loads(result.item.metadata_json)["archive_output_id"] == result.archive_output_id
        return result

    first = await save("quote", 0)
    assert first.created and first.item.is_new
    pinned = highlight(db, first.item.id, "quote", start_offset=0, end_offset=5)
    changed = await save("moved quote", 1)
    assert not changed.created and changed.item.content_changed
    new_anchor = db.get_highlight(pinned.id)
    assert (new_anchor.start_offset, new_anchor.end_offset, new_anchor.content_hash_ref) == (
        6,
        11,
        changed.item.content_hash,
    )
    unchanged = await save("moved quote", 2)
    assert not unchanged.created and not unchanged.item.content_changed
    assert [call.kwargs["content"] for call in enqueue.await_args_list] == ["quote", "moved quote"]
