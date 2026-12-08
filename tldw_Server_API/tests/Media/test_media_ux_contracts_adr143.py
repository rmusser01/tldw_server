"""Contract tests for ADR-143 Media Library UX backend endpoints."""
from __future__ import annotations

import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.Collections_DB_Deps import get_collections_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User, get_request_user
from tldw_Server_API.app.api.v1.endpoints import media_embeddings as embeddings_ep
from tldw_Server_API.app.api.v1.endpoints.media import collections as collections_ep
from tldw_Server_API.app.api.v1.endpoints.media import file as file_ep
from tldw_Server_API.app.api.v1.endpoints.media import listing as listing_ep
from tldw_Server_API.app.api.v1.endpoints.media import reading_progress as progress_ep
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.media_db.media_database_impl import MediaDatabase

pytestmark = pytest.mark.integration


@pytest.fixture
def media_db(tmp_path):
    db = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="test_adr143")
    yield db
    db.close_connection()


@pytest.fixture
def collections_db(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_dbs"))
    db = CollectionsDatabase(user_id="42")
    yield db


def _test_user() -> User:
    return User(id=42, username="tester", email="tester@example.com", is_active=True)


def test_batch_reading_progress_endpoint(media_db):
    m1, _, _ = media_db.add_media_with_keywords(
        title="Doc One",
        content="Hello world one",
        media_type="pdf",
        url="https://example.com/1",
    )
    m2, _, _ = media_db.add_media_with_keywords(
        title="Doc Two",
        content="Hello world two",
        media_type="pdf",
        url="https://example.com/2",
    )
    m3, _, _ = media_db.add_media_with_keywords(
        title="Doc Three",
        content="Hello world three",
        media_type="pdf",
        url="https://example.com/3",
    )

    app = FastAPI()
    app.include_router(progress_ep.router, prefix="/api/v1/media")
    app.dependency_overrides[get_media_db_for_user] = lambda: media_db
    app.dependency_overrides[get_request_user] = _test_user

    client = TestClient(app)

    r_put = client.put(
        f"/api/v1/media/{m1}/progress",
        json={"current_page": 5, "total_pages": 10, "zoom_level": 100, "view_mode": "single"},
    )
    assert r_put.status_code == 200

    r_put2 = client.put(
        f"/api/v1/media/{m2}/progress",
        json={
            "current_page": 1,
            "total_pages": 1,
            "zoom_level": 100,
            "view_mode": "single",
            "percentage": 72.5,
        },
    )
    assert r_put2.status_code == 200

    r_batch = client.post(
        "/api/v1/media/progress/batch",
        json={"media_ids": [m1, m2, m3, 999999]},
    )
    assert r_batch.status_code == 200
    payload = r_batch.json()
    assert str(m1) in payload["progress"]
    assert payload["progress"][str(m1)]["percent_complete"] == 50.0
    assert str(m2) in payload["progress"]
    assert payload["progress"][str(m2)]["percent_complete"] == 72.5
    assert str(m3) not in payload["progress"]
    assert "999999" not in payload["progress"]


def test_file_stream_token_and_range_streaming(media_db, monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "adr143-test-stream-secret-key-at-least-32-chars")
    media_id, _, _ = media_db.add_media_with_keywords(
        title="Large Podcast",
        content="Transcript content",
        media_type="audio",
        url="https://example.com/pod.mp3",
    )

    sample_bytes = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    fake_record = {
        "storage_path": "audio/pod.mp3",
        "mime_type": "audio/mpeg",
        "original_filename": "pod.mp3",
        "file_size": len(sample_bytes),
        "checksum": "abc123",
    }
    monkeypatch.setattr(
        media_db,
        "get_media_file",
        lambda mid, ftype="original": fake_record if mid == media_id else None,
    )

    class FakeStorage:
        async def exists(self, path: str) -> bool:
            return path == "audio/pod.mp3"

        async def retrieve_stream(self, path: str):
            yield sample_bytes[:10]
            yield sample_bytes[10:]

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Storage.get_storage_backend",
        lambda: FakeStorage(),
    )

    app = FastAPI()
    app.include_router(file_ep.router, prefix="/api/v1/media")
    app.dependency_overrides[get_media_db_for_user] = lambda: media_db
    app.dependency_overrides[get_request_user] = _test_user

    client = TestClient(app)

    tok_res = client.post(f"/api/v1/media/{media_id}/file-token")
    assert tok_res.status_code == 200
    assert tok_res.headers.get("cache-control") == "no-store"
    tok_data = tok_res.json()
    assert tok_data["token"]
    assert tok_data["stream_url"].startswith(f"/api/v1/media/{media_id}/stream?token=")

    # Range request using signed token
    stream_res = client.get(tok_data["stream_url"], headers={"Range": "bytes=4-13"})
    assert stream_res.status_code == 206
    assert stream_res.content == sample_bytes[4:14]
    assert stream_res.headers["content-range"] == f"bytes 4-13/{len(sample_bytes)}"
    assert "inline" in stream_res.headers["content-disposition"]
    assert stream_res.headers.get("cache-control") == "no-store"
    assert stream_res.headers.get("referrer-policy") == "no-referrer"

    # Scope mismatch on another media ID -> 403
    wrong_id_res = client.get(f"/api/v1/media/{media_id + 1}/stream?token={tok_data['token']}")
    assert wrong_id_res.status_code == 403

    # Owner mismatch (token issued for another user) -> 403
    other_user_token = file_ep._create_stream_token(user_id=99, media_id=media_id, file_type="original")
    wrong_owner_res = client.get(f"/api/v1/media/{media_id}/stream?token={other_user_token}")
    assert wrong_owner_res.status_code == 403

    # Tampered token -> 401
    bad_res = client.get(f"/api/v1/media/{media_id}/stream?token=invalid.token")
    assert bad_res.status_code == 401

    # Expired token -> 401
    expired = file_ep._create_stream_token(user_id=42, media_id=media_id, file_type="original", ttl_seconds=-5)
    exp_res = client.get(f"/api/v1/media/{media_id}/stream?token={expired}")
    assert exp_res.status_code == 401


def test_collection_delete_routes_require_media_delete_permission():
    import inspect
    from tldw_Server_API.app.core.AuthNZ.permissions import MEDIA_CREATE, MEDIA_DELETE

    delete_paths = {
        "/collections/{collection_id}",
        "/collections/{collection_id}/items/{item_id}",
    }
    matched: dict[str, set[str]] = {}
    for route in collections_ep.router.routes:
        if "DELETE" in getattr(route, "methods", set()) and getattr(route, "path", None) in delete_paths:
            required_perms: set[str] = set()
            for dep in getattr(route, "dependencies", []):
                fn = getattr(dep, "dependency", None)
                if fn is None:
                    continue
                cv = inspect.getclosurevars(fn)
                for val in cv.nonlocals.values():
                    if isinstance(val, (tuple, list, set, frozenset)):
                        for item in val:
                            if isinstance(item, str):
                                required_perms.add(item)
                    elif isinstance(val, str):
                        required_perms.add(val)
            matched[route.path] = required_perms
    assert set(matched.keys()) == delete_paths
    for path, perms in matched.items():
        assert MEDIA_DELETE in perms, f"Expected MEDIA_DELETE on DELETE {path}, got {perms}"
        assert MEDIA_CREATE not in perms, f"Unexpected MEDIA_CREATE on DELETE {path}, got {perms}"


def test_collection_listing_and_search_pagination_truthfulness(media_db, collections_db, monkeypatch):
    ids = []
    for idx in range(1, 6):
        mid, _, _ = media_db.add_media_with_keywords(
            title=f"Collection Paper {idx}",
            content=f"Shared pagination keyword item {idx}",
            media_type="pdf",
            url=f"https://example.com/p/{idx}",
        )
        ids.append(mid)

    col = collections_db.create_media_collection(name="Paged Set", kind="media")
    for mid in ids[:3]:
        collections_db.add_media_collection_item(
            collection_id=col.id,
            source_url=f"https://example.com/p/{mid}",
            title=f"Item {mid}",
            media_id=mid,
            status="completed",
        )

    monkeypatch.setattr(CollectionsDatabase, "for_user", classmethod(lambda cls, user_id: collections_db))

    app = FastAPI()
    app.include_router(listing_ep.router, prefix="/api/v1/media")
    app.dependency_overrides[get_media_db_for_user] = lambda: media_db
    app.dependency_overrides[get_request_user] = _test_user

    client = TestClient(app)

    # Page 1 and Page 2 of GET /api/v1/media?collection_id=
    p1 = client.get(f"/api/v1/media?collection_id={col.id}&page=1&results_per_page=2")
    assert p1.status_code == 200
    d1 = p1.json()
    assert len(d1["items"]) == 2
    assert d1["pagination"]["total_items"] == 3
    assert d1["pagination"]["total_pages"] == 2

    p2 = client.get(f"/api/v1/media?collection_id={col.id}&page=2&results_per_page=2")
    assert p2.status_code == 200
    d2 = p2.json()
    assert len(d2["items"]) == 1
    assert set([i["id"] for i in d1["items"]] + [i["id"] for i in d2["items"]]) == set(ids[:3])

    # Out-of-range page must return empty items rather than clamping to last page
    p3 = client.get(f"/api/v1/media?collection_id={col.id}&page=3&results_per_page=2")
    assert p3.status_code == 200
    assert p3.json()["items"] == []

    # Multi-page POST /api/v1/media/search with collection_id
    sp1 = client.post(
        "/api/v1/media/search?page=1&results_per_page=2",
        json={"query": "pagination", "collection_id": col.id},
    )
    sp2 = client.post(
        "/api/v1/media/search?page=2&results_per_page=2",
        json={"query": "pagination", "collection_id": col.id},
    )
    assert sp1.status_code == 200 and sp2.status_code == 200
    assert sp1.json()["pagination"]["total_items"] == 3
    assert len(sp1.json()["items"]) == 2
    assert len(sp2.json()["items"]) == 1
    assert set([i["id"] for i in sp1.json()["items"]] + [i["id"] for i in sp2.json()["items"]]) == set(ids[:3])


def test_server_collection_delete_and_listing_filter(media_db, collections_db, monkeypatch):
    m1, _, _ = media_db.add_media_with_keywords(
        title="Alpha Paper",
        content="Alpha research findings",
        media_type="pdf",
        url="https://example.com/a",
    )
    m2, _, _ = media_db.add_media_with_keywords(
        title="Beta Paper",
        content="Beta research findings",
        media_type="pdf",
        url="https://example.com/b",
    )
    m3, _, _ = media_db.add_media_with_keywords(
        title="Gamma Video",
        content="Gamma talk",
        media_type="video",
        url="https://example.com/g",
    )

    col = collections_db.create_media_collection(name="Research Set", kind="curated", description="Core papers")
    item1 = collections_db.add_media_collection_item(
        collection_id=col.id,
        source_url="https://example.com/a",
        title="Alpha Paper",
        media_id=m1,
        status="completed",
    )
    item2 = collections_db.add_media_collection_item(
        collection_id=col.id,
        source_url="https://example.com/b",
        title="Beta Paper",
        media_id=m2,
        status="completed",
    )

    monkeypatch.setattr(CollectionsDatabase, "for_user", classmethod(lambda cls, user_id: collections_db))

    app = FastAPI()
    app.include_router(listing_ep.router, prefix="/api/v1/media")
    app.include_router(collections_ep.router, prefix="/api/v1/media")
    app.dependency_overrides[get_media_db_for_user] = lambda: media_db
    app.dependency_overrides[get_collections_db_for_user] = lambda: collections_db
    app.dependency_overrides[get_request_user] = _test_user

    # Bypass RBAC permission deps in isolated unit app
    for route in app.routes:
        if hasattr(route, "dependant"):
            for dep in list(route.dependant.dependencies):
                call = getattr(dep, "call", None)
                if call is not None and call not in (
                    get_media_db_for_user,
                    get_collections_db_for_user,
                    get_request_user,
                ):
                    app.dependency_overrides[call] = lambda: None

    client = TestClient(app)

    # Server-filtered GET /api/v1/media?collection_id=
    list_res = client.get(f"/api/v1/media?collection_id={col.id}&page=1&results_per_page=10")
    assert list_res.status_code == 200
    list_data = list_res.json()
    returned_ids = [item["id"] for item in list_data["items"]]
    assert set(returned_ids) == {m1, m2}
    assert m3 not in returned_ids
    assert list_data["pagination"]["total_items"] == 2

    # Server-filtered POST /api/v1/media/search with collection_id
    search_res = client.post(
        "/api/v1/media/search?page=1&results_per_page=10",
        json={"query": "research", "collection_id": col.id},
    )
    assert search_res.status_code == 200
    search_data = search_res.json()
    assert {item["id"] for item in search_data["items"]} == {m1, m2}
    assert search_data["pagination"]["total_items"] == 2

    # Remove one item from server collection
    del_item_res = client.delete(f"/api/v1/media/collections/{col.id}/items/{item2.id}")
    assert del_item_res.status_code == 204

    list_after_remove = client.get(f"/api/v1/media?collection_id={col.id}")
    assert list_after_remove.status_code == 200
    assert [item["id"] for item in list_after_remove.json()["items"]] == [m1]

    # Delete server collection
    del_col_res = client.delete(f"/api/v1/media/collections/{col.id}")
    assert del_col_res.status_code == 204
    assert client.get(f"/api/v1/media?collection_id={col.id}").status_code == 404


def test_batch_reading_progress_omits_trashed_and_deleted_media(media_db):
    m_active, _, _ = media_db.add_media_with_keywords(
        title="Active Doc",
        content="Active body",
        media_type="pdf",
        url="https://example.com/active",
    )
    m_trashed, _, _ = media_db.add_media_with_keywords(
        title="Trashed Doc",
        content="Trashed body",
        media_type="pdf",
        url="https://example.com/trashed",
    )
    m_deleted, _, _ = media_db.add_media_with_keywords(
        title="Deleted Doc",
        content="Deleted body",
        media_type="pdf",
        url="https://example.com/deleted",
    )

    app = FastAPI()
    app.include_router(progress_ep.router, prefix="/api/v1/media")
    app.dependency_overrides[get_media_db_for_user] = lambda: media_db
    app.dependency_overrides[get_request_user] = _test_user
    client = TestClient(app)

    for mid in (m_active, m_trashed, m_deleted):
        r_put = client.put(
            f"/api/v1/media/{mid}/progress",
            json={"current_page": 3, "total_pages": 10, "zoom_level": 100, "view_mode": "single"},
        )
        assert r_put.status_code == 200

    assert media_db.mark_as_trash(m_trashed) is True
    assert media_db.soft_delete_media(m_deleted) is True

    r_batch = client.post(
        "/api/v1/media/progress/batch",
        json={"media_ids": [m_active, m_trashed, m_deleted]},
    )
    assert r_batch.status_code == 200
    progress_map = r_batch.json()["progress"]
    assert str(m_active) in progress_map
    assert progress_map[str(m_active)]["percent_complete"] == 30.0
    assert str(m_trashed) not in progress_map
    assert str(m_deleted) not in progress_map


def test_metadata_search_scoped_by_collection_id(media_db, collections_db, monkeypatch):
    ids = []
    for idx in range(1, 5):
        mid, _, _ = media_db.add_media_with_keywords(
            title=f"Meta Paper {idx}",
            content=f"Meta content {idx}",
            media_type="pdf",
            url=f"https://example.com/meta/{idx}",
        )
        media_db.create_document_version(
            media_id=mid,
            content=f"Meta content {idx}",
            safe_metadata=json.dumps({"journal": "Nature", "doi": f"10.1000/meta.{idx}"}),
        )
        ids.append(mid)

    col = collections_db.create_media_collection(name="Meta Collection", kind="media")
    for mid in ids[:3]:
        collections_db.add_media_collection_item(
            collection_id=col.id,
            source_url=f"https://example.com/meta/{mid}",
            title=f"Meta Paper {mid}",
            media_id=mid,
            status="completed",
        )
    empty_col = collections_db.create_media_collection(name="Empty Meta Collection", kind="media")

    monkeypatch.setattr(CollectionsDatabase, "for_user", classmethod(lambda cls, user_id: collections_db))

    app = FastAPI()
    app.include_router(listing_ep.router, prefix="/api/v1/media")
    app.dependency_overrides[get_media_db_for_user] = lambda: media_db
    app.dependency_overrides[get_request_user] = _test_user
    client = TestClient(app)

    # Scoped search paginates strictly across the 3 collection members (excludes ids[3])
    p1 = client.get(
        "/api/v1/media/metadata-search",
        params={"field": "journal", "op": "icontains", "value": "nature", "collection_id": col.id, "page": 1, "per_page": 2},
    )
    assert p1.status_code == 200
    d1 = p1.json()
    assert len(d1["results"]) == 2
    assert d1["pagination"]["total"] == 3
    assert d1["pagination"]["total_pages"] == 2

    p2 = client.get(
        "/api/v1/media/metadata-search",
        params={"field": "journal", "op": "icontains", "value": "nature", "collection_id": col.id, "page": 2, "per_page": 2},
    )
    assert p2.status_code == 200
    d2 = p2.json()
    assert len(d2["results"]) == 1
    returned_ids = {r["media_id"] for r in d1["results"]} | {r["media_id"] for r in d2["results"]}
    assert returned_ids == set(ids[:3])
    assert ids[3] not in returned_ids

    # Empty collection returns empty results and total=0 immediately
    empty_res = client.get(
        "/api/v1/media/metadata-search",
        params={"field": "journal", "op": "icontains", "value": "nature", "collection_id": empty_col.id},
    )
    assert empty_res.status_code == 200
    assert empty_res.json()["results"] == []
    assert empty_res.json()["pagination"]["total"] == 0

    # Unknown collection returns 404
    missing_res = client.get(
        "/api/v1/media/metadata-search",
        params={"field": "journal", "op": "icontains", "value": "nature", "collection_id": 999999},
    )
    assert missing_res.status_code == 404


def test_embeddings_search_scoped_by_collection_id(collections_db, monkeypatch):
    col = collections_db.create_media_collection(name="Semantic Set", kind="media")
    collections_db.add_media_collection_item(
        collection_id=col.id,
        source_url="https://example.com/11",
        title="Item 11",
        media_id=11,
        status="completed",
    )
    collections_db.add_media_collection_item(
        collection_id=col.id,
        source_url="https://example.com/22",
        title="Item 22",
        media_id=22,
        status="completed",
    )
    empty_col = collections_db.create_media_collection(name="Empty Semantic Set", kind="media")

    monkeypatch.setattr(CollectionsDatabase, "for_user", classmethod(lambda cls, user_id: collections_db))

    embed_mock = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Embeddings.provider_runtime.create_embeddings_batch_async",
        embed_mock,
    )
    monkeypatch.setattr(embeddings_ep, "_refuse_unimplemented_provider", lambda provider: None)
    monkeypatch.setattr(embeddings_ep, "_refuse_admin_denied_provider", lambda provider, model: None)
    monkeypatch.setattr(
        embeddings_ep._media_embeddings,
        "_resolve_model_provider",
        lambda model, provider: ("test-model", "openai"),
    )

    recorded_queries: list[dict[str, object]] = []

    class FakeCollection:
        def query(self, **kwargs):
            recorded_queries.append(kwargs)
            return {
                "ids": [["chunk-11", "chunk-99"]],
                "documents": [["Matching doc 11", "Unrelated doc 99"]],
                "metadatas": [[{"media_id": "11", "title": "Item 11"}, {"media_id": "99", "title": "Item 99"}]],
                "distances": [[0.12, 0.15]],
            }

    class FakeChromaManager:
        def __init__(self, *args, **kwargs):
            self.client = SimpleNamespace(get_collection=lambda name: FakeCollection())

    monkeypatch.setattr(embeddings_ep._ChromaDB_Library, "ChromaDBManager", FakeChromaManager)

    app = FastAPI()
    app.include_router(embeddings_ep.router, prefix="/api/v1")
    app.dependency_overrides[get_request_user] = _test_user
    for route in app.routes:
        if hasattr(route, "dependant"):
            for dep in list(route.dependant.dependencies):
                call = getattr(dep, "call", None)
                if call is not None and call is not get_request_user:
                    app.dependency_overrides[call] = lambda: None

    client = TestClient(app)

    # Empty collection returns empty immediately without calling embedding service or Chroma
    empty_res = client.post(
        "/api/v1/media/embeddings/search",
        json={"query": "attention", "top_k": 10, "collection_id": empty_col.id},
    )
    assert empty_res.status_code == 200
    assert empty_res.json() == {"results": [], "count": 0}
    assert embed_mock.await_count == 0
    assert recorded_queries == []

    # Scoped search passes media_id $in filter (combined with user filters) to Chroma and filters out non-members
    scoped_res = client.post(
        "/api/v1/media/embeddings/search",
        json={
            "query": "attention",
            "top_k": 10,
            "collection_id": col.id,
            "filters": {"type": "pdf"},
        },
    )
    assert scoped_res.status_code == 200
    assert len(recorded_queries) == 1
    assert recorded_queries[0]["where"] == {
        "$and": [
            {"type": "pdf"},
            {"media_id": {"$in": ["11", "22"]}},
        ]
    }
    payload = scoped_res.json()
    assert payload["count"] == 1
    assert [r["metadata"]["media_id"] for r in payload["results"]] == ["11"]

    # Non-existent collection returns 404
    missing_res = client.post(
        "/api/v1/media/embeddings/search",
        json={"query": "attention", "top_k": 10, "collection_id": 999999},
    )
    assert missing_res.status_code == 404


def test_delete_media_collection_item_mismatch_error_includes_ids(collections_db):
    col_a = collections_db.create_media_collection(name="Col A", kind="curated")
    col_b = collections_db.create_media_collection(name="Col B", kind="curated")
    item_a = collections_db.add_media_collection_item(
        collection_id=col_a.id,
        source_url="https://example.com/item-a",
        title="Item A",
        media_id=101,
        status="completed",
    )

    with pytest.raises(KeyError) as exc_info:
        collections_db.delete_media_collection_item(col_b.id, item_a.id)

    err_msg = str(exc_info.value)
    assert f"collection_id={col_b.id}" in err_msg
    assert f"item_id={item_a.id}" in err_msg
