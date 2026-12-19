import shutil
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase

pytestmark = pytest.mark.unit


@pytest.fixture()
def collections_db(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> CollectionsDatabase:
    base_dir = tmp_path / "user_dbs"
    shutil.rmtree(base_dir, ignore_errors=True)
    base_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "USER_DB_BASE_DIR", str(base_dir), raising=False)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))

    db = CollectionsDatabase.for_user(user_id=8042)
    try:
        yield db
    finally:
        db.close()


def test_conference_collection_persists_planned_and_resolved_items(
    collections_db: CollectionsDatabase,
) -> None:
    collection = collections_db.create_media_collection(
        name="PyCon 2026",
        kind="conference",
        description="Talks to ingest after the conference.",
        source_url="https://www.youtube.com/playlist?list=PLpycon2026",
        metadata={"conference_name": "PyCon", "event_year": "2026"},
        default_tags=["pycon", "python"],
    )
    planned = collections_db.add_media_collection_item(
        collection_id=collection.id,
        source_url="https://www.youtube.com/watch?v=opening",
        normalized_source_id="youtube:video:opening",
        source_kind="youtube_video",
        ordinal=1,
        title="Opening Keynote",
        speaker="Ada Lovelace",
        published_at="2026-05-01",
        status="planned",
        tags=["keynote"],
        metadata={"track": "Main"},
    )

    collections_db.resolve_media_collection_item(
        planned.id,
        media_id=123,
        content_item_id=456,
        status="completed",
        latest_job_id="job-123",
    )

    loaded = collections_db.get_media_collection(collection.id)

    assert loaded.id == collection.id
    assert loaded.name == "PyCon 2026"
    assert loaded.source_url == "https://www.youtube.com/playlist?list=PLpycon2026"
    assert loaded.metadata["conference_name"] == "PyCon"
    assert loaded.default_tags == ["pycon", "python"]
    assert len(loaded.items) == 1
    assert loaded.items[0].ordinal == 1
    assert loaded.items[0].source_url == "https://www.youtube.com/watch?v=opening"
    assert loaded.items[0].title == "Opening Keynote"
    assert loaded.items[0].speaker == "Ada Lovelace"
    assert loaded.items[0].metadata["track"] == "Main"
    assert loaded.items[0].tags == ["keynote"]
    assert loaded.items[0].status == "completed"
    assert loaded.items[0].media_id == 123
    assert loaded.items[0].content_item_id == 456
    assert loaded.items[0].latest_job_id == "job-123"


def test_planned_collection_items_do_not_create_or_overwrite_content_items(
    collections_db: CollectionsDatabase,
) -> None:
    source_url = "https://www.youtube.com/watch?v=repeated"
    collection = collections_db.create_media_collection(
        name="Conference playlist",
        kind="conference",
    )

    first_planned = collections_db.add_media_collection_item(
        collection_id=collection.id,
        source_url=source_url,
        normalized_source_id="youtube:video:repeated",
        source_kind="youtube_video",
        title="Talk in the playlist",
        status="planned",
    )

    assert first_planned.id > 0
    assert collections_db.get_content_item_by_url(source_url) is None

    resolved_content = collections_db.upsert_content_item(
        origin="media",
        origin_type="video",
        origin_id=987,
        url=source_url,
        canonical_url=source_url,
        domain="youtube.com",
        title="Resolved media title",
        summary=None,
        content_hash=None,
        word_count=None,
        published_at=None,
        status="completed",
        media_id=987,
        tags=["resolved"],
    )

    second_planned = collections_db.add_media_collection_item(
        collection_id=collection.id,
        source_url=source_url,
        normalized_source_id="youtube:video:repeated",
        source_kind="youtube_video",
        title="Same talk appears twice in the plan",
        status="planned",
    )

    content_after_plans = collections_db.get_content_item_by_url(source_url)
    loaded = collections_db.get_media_collection(collection.id)

    assert content_after_plans is not None
    assert content_after_plans.id == resolved_content.id
    assert content_after_plans.title == "Resolved media title"
    assert [item.id for item in loaded.items] == [first_planned.id, second_planned.id]
    assert [item.content_item_id for item in loaded.items] == [None, None]


def test_collection_item_ordinals_are_unique_within_collection(
    collections_db: CollectionsDatabase,
) -> None:
    collection = collections_db.create_media_collection(
        name="Conference playlist",
        kind="conference",
    )
    first = collections_db.add_media_collection_item(
        collection_id=collection.id,
        source_url="https://example.com/talk-1",
        ordinal=1,
        status="planned",
    )
    second = collections_db.add_media_collection_item(
        collection_id=collection.id,
        source_url="https://example.com/talk-2",
        ordinal=2,
        status="planned",
    )

    with pytest.raises(ValueError, match="media_collection_item_ordinal_duplicate"):
        collections_db.add_media_collection_item(
            collection_id=collection.id,
            source_url="https://example.com/talk-duplicate",
            ordinal=1,
            status="planned",
        )

    with pytest.raises(ValueError, match="media_collection_item_ordinal_duplicate"):
        collections_db.update_media_collection_item(second.id, ordinal=first.ordinal)


def test_resolving_collection_item_clears_stale_failure_metadata(
    collections_db: CollectionsDatabase,
) -> None:
    collection = collections_db.create_media_collection(
        name="Conference playlist",
        kind="conference",
    )
    planned = collections_db.add_media_collection_item(
        collection_id=collection.id,
        source_url="https://example.com/talk-failed-once",
        ordinal=1,
        status="planned",
    )
    collections_db.update_media_collection_item_status(
        planned.id,
        status="failed",
        error_summary="private video",
        warnings=["download failed"],
        latest_job_id="job-failed",
    )

    resolved = collections_db.resolve_media_collection_item(
        planned.id,
        media_id=123,
        content_item_id=456,
        status="completed",
        latest_job_id="job-retry",
    )

    assert resolved.status == "completed"
    assert resolved.error_summary is None
    assert resolved.warnings == []
    assert resolved.latest_job_id == "job-retry"


def test_media_collections_can_be_listed_updated_and_soft_deleted(
    collections_db: CollectionsDatabase,
) -> None:
    collections_db.create_media_collection(name="Other", kind="manual")
    conference = collections_db.create_media_collection(
        name="Original title",
        kind="conference",
        metadata={"conference_name": "Original"},
    )

    updated = collections_db.update_media_collection(
        conference.id,
        name="Updated title",
        metadata={"conference_name": "Updated"},
        default_tags=["conference"],
    )
    listed, total = collections_db.list_media_collections(kind="conference", page=1, size=20)

    assert updated.name == "Updated title"
    assert updated.metadata["conference_name"] == "Updated"
    assert updated.default_tags == ["conference"]
    assert total == 1
    assert [item.id for item in listed] == [conference.id]

    assert collections_db.delete_media_collection(conference.id) is True

    listed_after_delete, total_after_delete = collections_db.list_media_collections(
        kind="conference",
        page=1,
        size=20,
    )
    assert total_after_delete == 0
    assert listed_after_delete == []


def test_media_collections_router_exposes_collection_crud(
    collections_db: CollectionsDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_MODE", "true")
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("SINGLE_USER_API_KEY", "test-api-key-12345")

    from tldw_Server_API.app.api.v1.API_Deps.Collections_DB_Deps import (
        get_collections_db_for_user,
    )
    from tldw_Server_API.app.api.v1.endpoints.media import collections as media_collections

    app = FastAPI()
    app.include_router(media_collections.router, prefix="/api/v1/media", tags=["media"])
    app.dependency_overrides[get_collections_db_for_user] = lambda: collections_db

    with TestClient(app) as client:
        create_response = client.post(
            "/api/v1/media/collections",
            json={
                "name": "Conference 2026",
                "kind": "conference",
                "source_url": "https://www.youtube.com/playlist?list=PLtest",
                "metadata": {"conference_name": "Conference", "event_year": "2026"},
                "default_tags": ["conference"],
            },
            headers={"X-API-KEY": "test-api-key-12345"},
        )
        assert create_response.status_code == 201, create_response.text
        collection = create_response.json()
        collection_id = collection["id"]

        item_response = client.post(
            f"/api/v1/media/collections/{collection_id}/items",
            json={
                "source_url": "https://www.youtube.com/watch?v=abc123",
                "normalized_source_id": "youtube:video:abc123",
                "source_kind": "youtube_video",
                "ordinal": 1,
                "title": "Opening Keynote",
                "speaker": "Ada Lovelace",
                "status": "planned",
                "metadata": {"track": "Main"},
                "tags": ["keynote"],
            },
            headers={"X-API-KEY": "test-api-key-12345"},
        )
        assert item_response.status_code == 201, item_response.text
        item_id = item_response.json()["id"]

        item_path = f"/api/v1/media/collections/{collection_id}/items/{item_id}"
        headers = {"X-API-KEY": "test-api-key-12345"}
        repair = {"source_url": "https://example.org/corrected.pdf", "retry_count": 1,
                  "idempotency_key": f"conference-retry-{item_id}-1"}
        for _ in range(2):
            corrected = client.patch(item_path, json=repair, headers=headers)
            assert corrected.status_code == 200, corrected.text
            assert corrected.json()["source_url"] == repair["source_url"]
            assert corrected.json()["normalized_source_id"] is None
            assert corrected.json()["source_kind"] is None
            assert corrected.json()["speaker"] == "Ada Lovelace"
        competing = {**repair, "source_url": "https://example.org/different.pdf"}
        assert client.patch(item_path, json=competing, headers=headers).status_code == 409

        patch_response = client.patch(
            f"/api/v1/media/collections/{collection_id}/items/{item_id}",
            json={
                "status": "completed",
                "media_id": 321,
                "content_item_id": 654,
                "latest_job_id": "job-321",
            },
            headers={"X-API-KEY": "test-api-key-12345"},
        )
        assert patch_response.status_code == 200, patch_response.text
        assert patch_response.json()["status"] == "completed"
        assert client.patch(item_path, json={**competing, "retry_count": 2}, headers=headers).status_code == 409

        get_response = client.get(
            f"/api/v1/media/collections/{collection_id}",
            headers={"X-API-KEY": "test-api-key-12345"},
        )
        assert get_response.status_code == 200, get_response.text
        loaded = get_response.json()
        assert loaded["metadata"]["conference_name"] == "Conference"
        assert loaded["items"][0]["media_id"] == 321
        assert loaded["items"][0]["content_item_id"] == 654


def test_media_page_batches_ordered_items_for_only_requested_owner(collections_db, monkeypatch):
    """Count, page and one ordered child query suffice for a full page."""
    db = collections_db
    expected = {}
    for index in range(101):
        parent = db.create_media_collection(name=f"Conference {index}", kind="conference")
        expected[parent.id] = []
        if index != 99:
            for ordinal in (2, 1):
                item = db.add_media_collection_item(
                    collection_id=parent.id, ordinal=ordinal, source_url=f"https://example.org/{index}/{ordinal}"
                )
                expected[parent.id].insert(0, item)
    # A historical child with the same parent id and a different owner must stay private.
    db.backend.execute("UPDATE media_collection_items SET user_id=? WHERE id=?", ("other", item.id))
    expected[parent.id].remove(item)
    other = CollectionsDatabase.from_backend("other", db.backend)
    other.create_media_collection(name="Private", kind="conference")
    statements = []
    execute = db.backend.execute

    def count(query, *args, **kwargs):
        statements.append(query)
        return execute(query, *args, **kwargs)

    monkeypatch.setattr(db.backend, "execute", count)
    page, total = db.list_media_collections(size=100)
    assert total == 101
    assert len(page) == 100
    assert {row.id: row.items for row in page} == dict(list(expected.items())[1:])
    assert len(statements) == 3
    assert sum("FROM media_collection_items" in sql for sql in statements) == 1
    second, total = db.list_media_collections(page=2, size=100)
    assert total == 101 and [row.id for row in second] == list(expected)[:1]
    assert db.list_media_collections(page=3, size=100) == ([], 101)


def test_media_mutations_decode_only_returned_children(collections_db, monkeypatch):
    db = collections_db
    parent = db.create_media_collection(name="Talks", kind="conference")
    decoded = []
    decode = db._row_to_media_collection_item
    execute = db.backend.execute
    child_reads = []

    def count_reads(query, *args, **kwargs):
        if "FROM media_collection_items" in query and "source_url" in query:
            child_reads.append(query)
        return execute(query, *args, **kwargs)

    def record(row):
        decoded.append(row["id"])
        return decode(row)

    monkeypatch.setattr(db, "_row_to_media_collection_item", record)
    monkeypatch.setattr(db.backend, "execute", count_reads)
    items = [
        db.add_media_collection_item(collection_id=parent.id, source_url=f"https://example.org/{i}") for i in range(100)
    ]
    assert decoded == [item.id for item in items]
    assert len(child_reads) == 100
    decoded.clear()
    assert db.update_media_collection(parent.id, name="New name").items == items
    assert decoded == [item.id for item in items]
    decoded.clear()
    assert db.delete_media_collection(parent.id)
    assert decoded == []
    assert len(child_reads) == 101
    with pytest.raises(KeyError, match="media_collection_not_found"):
        db.add_media_collection_item(collection_id=parent.id, source_url="https://example.org/missing")
    with pytest.raises(KeyError, match="media_collection_not_found"):
        db.update_media_collection(parent.id, name="Absent")
    with pytest.raises(KeyError, match="media_collection_not_found"):
        db.delete_media_collection(parent.id)
