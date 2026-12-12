"""Bounded media vector status and deletion through the HTTP surface."""

from __future__ import annotations

import threading
from contextlib import nullcontext
from unittest.mock import Mock

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import media_embeddings as routes
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.Embeddings import ChromaDB_Library as chroma
from tldw_Server_API.app.core.Embeddings import media_embeddings

pytestmark = pytest.mark.asyncio
URL = "/media/123/embeddings"


class _Library:
    def get_media_by_id(self, media_id, **kwargs):
        return {"id": media_id} if media_id == 123 else None


@pytest.fixture
def client(tmp_path, monkeypatch):
    config = {"USER_DB_BASE_DIR": str(tmp_path), "chroma_client_settings": {"backend": "persistent"}}
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    monkeypatch.setattr(media_embeddings, "_user_embedding_config", lambda: config)
    cache = Mock()
    monkeypatch.setattr("tldw_Server_API.app.api.v1.utils.rag_cache.invalidate_rag_caches", cache)
    api = FastAPI()
    api.include_router(routes.router)
    api.dependency_overrides[routes.get_request_user] = lambda: User(
        id=43, username="reader", email="reader@example.com", is_active=True
    )
    api.dependency_overrides[routes.get_media_db_for_user] = _Library
    for route in routes.router.routes:
        for dep in getattr(route, "dependencies", []):
            api.dependency_overrides[dep.dependency] = lambda: None
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://test"), config, cache


class _Pages:
    """A store with generated IDs and a strict batch ceiling."""

    def __init__(self, size, ceiling, failure=None):
        self.size = size
        self.ceiling = ceiling
        self.failure = failure
        self.start = 0
        self.calls = []
        self.deletes = []
        self.backend_threads = set()
        self.creates = 0
        self.client = self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def storage_access(self):
        return nullcontext()

    def get_max_batch_size(self):
        return self.ceiling

    def get_existing_collection_strict(self, name):
        if name != "user_43_media_embeddings":
            raise ValueError("wrong owner")
        return self

    def get_or_create_collection(self, name):
        self.creates += 1
        return self.get_existing_collection_strict(name)

    def count(self):
        return self.size - self.start + 1

    def get(self, *, where, limit, include, offset=0):
        self.backend_threads.add(threading.get_ident())
        self.calls.append((where, limit, include, offset))
        if self.failure == "get" or self.failure == "verify" and self.start == self.size:
            raise RuntimeError("source /private/db")
        if self.failure == "malformed":
            return {}
        if self.failure == "ignore-offset":
            offset = 0
        begin = self.start + offset
        ids = [str(i) for i in range(begin, min(begin + limit, self.size))]
        result = {"ids": ids}
        if "metadatas" in include:
            result["metadatas"] = [{"embedding_model": "encoder"}] * len(ids)
        return result

    def delete(self, *, where=None, ids=None):
        if where:
            if self.failure == "partial-where":
                self.start = 1
                return
            raise ValueError("where delete unsupported")
        if self.failure == "delete":
            raise RuntimeError("source /private/db")
        self.deletes.append(len(ids))
        if self.failure != "stall":
            self.start += len(ids)


@pytest.fixture
def install(monkeypatch):
    def configure(size, ceiling=3, failure=None):
        pages = _Pages(size, ceiling, failure)
        monkeypatch.setattr(chroma, "open_media_store", lambda *_: pages)
        return pages

    return configure


async def test_count_is_exact_bounded_and_off_loop(client, install):
    store = install(100_017, 800)
    http, _, _ = client
    async with http:
        response = await http.get(URL + "/status")
    assert response.status_code == 200
    assert response.json()["embedding_count"] == 100_017
    assert response.json()["embedding_model"] == "encoder"
    assert response.headers["X-Embeddings-Status"] == "ready"
    assert store.creates == 0
    assert store.backend_threads and threading.get_ident() not in store.backend_threads
    assert sum(limit for _, limit, include, _ in store.calls if include) == 1
    assert all(where == {"media_id": "123"} and limit <= 800 for where, limit, _, _ in store.calls)


@pytest.mark.parametrize("failure", ["get", "malformed", "ignore-offset"])
async def test_degraded_status_distinct_from_absence(client, install, failure):
    install(20, failure=failure)
    http, _, _ = client
    async with http:
        response = await http.get(URL + "/status")
    assert response.status_code == 200
    assert response.headers["X-Embeddings-Status"] == "unavailable"
    assert response.json()["has_embeddings"] is False
    assert response.json()["embedding_count"] is None


@pytest.mark.parametrize("failure", [None, "partial-where"])
async def test_delete_drains_id_only_pages_and_verifies(client, install, failure):
    store = install(11, failure=failure)
    http, _, cache = client
    async with http:
        response = await http.delete(URL)
        assert response.status_code == 200
        assert response.json()["status"] == "success"
        assert store.start == store.size
        assert len(store.deletes) >= 4 and max(store.deletes) <= store.ceiling
        assert len(store.calls) == len(store.deletes) + 1
        assert all(
            where == {"media_id": "123"} and not include and not offset and limit <= store.ceiling
            for where, limit, include, offset in store.calls
        )
        cache.assert_called_once()
        assert cache.call_args.kwargs["media_id"] == 123
        store.failure = None
        assert (await http.delete(URL)).status_code == 200


@pytest.mark.parametrize("failure", ["get", "delete", "verify", "stall", "malformed"])
async def test_delete_failure_never_confirms_and_can_retry(client, install, failure):
    store = install(8, failure=failure)
    http, _, cache = client
    async with http:
        response = await http.delete(URL)
        assert response.status_code == 503
        assert int(response.headers["Retry-After"]) > 0
        assert "/private/db" not in response.text
        assert len(store.calls) <= 5
        cache.assert_called_once()
        store.failure = None
        assert (await http.delete(URL)).status_code == 200
        assert store.start == store.size


async def test_native_absence_upserts_deletes_and_owner_scope(client, tmp_path):
    http, config, _ = client
    async with http:
        assert (await http.get("/media/456/embeddings/status")).status_code == 404
        response = await http.get(URL + "/status")
        assert response.status_code == 200
        assert response.headers["X-Embeddings-Status"] == "absent"
        assert not response.json()["has_embeddings"]
        assert (await http.delete(URL)).status_code == 200
        assert not (tmp_path / "43").exists()
        with chroma.ChromaDBManager("43", config) as manager:
            collection = manager.get_or_create_collection("user_43_media_embeddings")
            empty = await http.get(URL + "/status")
            assert empty.headers["X-Embeddings-Status"] == "empty"
            assert empty.json()["embedding_count"] is None
            collection.upsert(
                ids=["a", "b", "other"],
                embeddings=[[1.0, 0.0]] * 3,
                metadatas=[{"media_id": "123", "embedding_model": "native"}] * 2 + [{"media_id": "999"}],
            )
            status = await http.get(URL + "/status")
            assert status.json()["embedding_count"] == 2
            assert status.json()["embedding_model"] == "native"
            collection.delete(ids=["a"])
            assert (await http.get(URL + "/status")).json()["embedding_count"] == 1
            assert (await http.delete(URL)).status_code == 200
            assert collection.get(include=[])["ids"] == ["other"]
            assert (await http.get(URL + "/status")).headers["X-Embeddings-Status"] == "empty"


async def test_native_id_pages_preserve_other_media_and_other_owner(client, monkeypatch):
    """Exercise the fallback against the SDK with interleaved media and a second owner."""
    from chromadb.api.models.Collection import Collection

    from tldw_Server_API.app.core.Embeddings import media_vector_pages

    http, config, _ = client
    monkeypatch.setattr(media_vector_pages, "PAGE_SIZE", 2)
    original = Collection.delete
    sizes = []

    def by_ids_only(self, **kwargs):
        if "where" in kwargs:
            raise ValueError("where not supported")
        sizes.append(len(kwargs["ids"]))
        return original(self, **kwargs)

    monkeypatch.setattr(Collection, "delete", by_ids_only)
    ids = [str(i) for i in range(10)]
    metadata = [{"media_id": "999" if i in (2, 5, 9) else "123"} for i in range(10)]
    with chroma.ChromaDBManager("43", config) as first, chroma.ChromaDBManager("44", config) as second:
        target = first.get_or_create_collection("user_43_media_embeddings")
        other = second.get_or_create_collection("user_44_media_embeddings")
        for collection in (target, other):
            collection.upsert(ids=ids, embeddings=[[1.0, 0.0]] * 10, metadatas=metadata)
        async with http:
            assert (await http.get(URL + "/status")).json()["embedding_count"] == 7
            assert (await http.delete(URL)).status_code == 200
        assert sizes == [2, 2, 2, 1]
        assert set(target.get(include=[])["ids"]) == {"2", "5", "9"}
        assert set(other.get(include=[])["ids"]) == set(ids)


async def test_incomplete_storage_is_unavailable_even_if_stub_fallback_enabled(client):
    http, config, _ = client
    config["chroma_client_settings"]["allow_stub_fallback"] = True
    path = chroma.DatabasePaths.resolve_user_chroma_directory("43", base_dir_override=config["USER_DB_BASE_DIR"])
    path.mkdir(parents=True)
    (path / "fragment").touch()
    async with http:
        status = await http.get(URL + "/status")
        assert status.headers["X-Embeddings-Status"] == "unavailable"
        assert (await http.delete(URL)).status_code == 503
    assert not (path / "chroma.sqlite3").exists()


@pytest.mark.parametrize("backend", ["stub", "persistent"])
async def test_missing_collection_stays_absent(client, backend):
    http, config, _ = client
    config["chroma_client_settings"]["backend"] = backend
    async with http:
        with chroma.ChromaDBManager("43", config) as manager:
            manager.get_or_create_collection("unrelated")
            status = await http.get(URL + "/status")
            assert status.headers["X-Embeddings-Status"] == "absent"
            assert (await http.delete(URL)).status_code == 200
            assert [item.name for item in manager.list_collections()] == ["unrelated"]


async def test_cached_manager_recovery_failure_is_not_collection_absence(client, monkeypatch):
    """A pending publication can itself fail with Chroma's collection-not-found error."""
    from chromadb.errors import NotFoundError

    from tldw_Server_API.app.core.DB_Management import media_vector_publication

    def incomplete(*_):
        raise NotFoundError("Missing recovery target")

    http, config, _ = client
    with chroma.ChromaDBManager("43", config) as cached:
        cached.get_or_create_collection("user_43_media_embeddings")
        monkeypatch.setattr(media_vector_publication, "recover_media_publication", incomplete)
        async with http:
            status = await http.get(URL + "/status")
            deletion = await http.delete(URL)
            assert deletion.status_code == 503
            assert status.headers["X-Embeddings-Status"] == "unavailable"
