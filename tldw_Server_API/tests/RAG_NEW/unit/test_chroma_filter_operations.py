"""Chroma listing and administrative deletion through the mounted vector API."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.RAG.rag_service.vector_stores.base import VectorStoreConfig, VectorStoreType
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.chromadb_adapter import ChromaDBAdapter
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.factory import VectorStoreFactory
from tldw_Server_API.app.main import app


def _adapter(collection):
    config = VectorStoreConfig(VectorStoreType.CHROMADB, {}, embedding_dim=2)
    adapter = ChromaDBAdapter(config)
    adapter.manager = SimpleNamespace(get_collection=lambda name: collection)
    adapter._initialized = True
    return adapter


@pytest.fixture
def store(admin_user, monkeypatch):
    """Use an isolated, existing Chroma collection with non-sorted IDs and duplicate ranks."""
    chromadb = pytest.importorskip("chromadb")
    client = chromadb.EphemeralClient()
    name = "vs_" + uuid4().hex
    collection = client.create_collection(name, embedding_function=None)
    try:
        collection.add(
            ids=["c", "z", "b", "a", "d"],
            documents=["C", "Z", "B", "A", "D"],
            metadatas=[
                {"rank": 2, "topic": "yes"}, {"rank": 1}, {"rank": 3},
                {"rank": 2, "topic": "yes"}, {"rank": 10},
            ],
            embeddings=[[1.0, 0.0]] * 5,
        )
        adapter = _adapter(collection)
        adapter.initialize = AsyncMock()
        adapter.list_vectors_paginated = AsyncMock(wraps=adapter.list_vectors_paginated)
        monkeypatch.setattr(VectorStoreFactory, "create_adapter", lambda *args, **kwargs: adapter)
        yield TestClient(app), f"/api/v1/vector_stores/{name}", collection, adapter
    finally:
        client.delete_collection(name)


@pytest.mark.integration
def test_filter_total_empty_page_and_no_retry(store):
    client, url, _, adapter = store
    params = {"limit": 2, "filter": json.dumps({"topic": "yes"})}
    for index, offset in enumerate((0, 2)):
        response = client.get(url + "/vectors", params={**params, "offset": offset})
        assert response.status_code == 200, response.text
        page = response.json()
        assert page["pagination"]["total"] == 2
        assert page["has_more"] is False
        assert page["next_offset"] is None
        assert [r["id"] for r in page["data"]] == (["a", "c"] if not offset else [])
        assert adapter.list_vectors_paginated.await_count == index + 1
    empty = client.get(url + "/vectors", params={"filter": json.dumps({"topic": "missing"})})
    assert empty.json()["pagination"]["total"] == 0
    assert adapter.list_vectors_paginated.await_count == 3


@pytest.mark.integration
@pytest.mark.parametrize(("field", "direction", "expected"), [
    ("metadata.rank", "asc", "zacbd"), ("metadata.rank", "desc", "dbcaz"), ("id", "asc", "abcdz"),
])
def test_order_before_pagination(store, field, direction, expected):
    client, url, _, adapter = store
    rows = []
    for offset in (0, 2, 4):
        response = client.get(url + "/vectors", params={
            "order_by": field, "order_dir": direction, "limit": 2, "offset": offset,
        })
        assert response.status_code == 200, response.text
        page = response.json()
        assert page["has_more"] == (offset < 4)
        assert page["next_offset"] == (offset + 2 if offset < 4 else None)
        rows.extend(page["data"])
    assert "".join(row["id"] for row in rows) == expected
    assert "".join(row["content"] for row in rows) == expected.upper()
    assert adapter.list_vectors_paginated.await_count == 3


@pytest.mark.integration
def test_rejected_filter_never_retries_unfiltered(store):
    client, url, _, adapter = store
    response = client.get(url + "/vectors", params={"filter": json.dumps({"rank": {"$unknown": 4}})})
    assert response.status_code == 400
    assert adapter.list_vectors_paginated.await_count == 1
    assert "data" not in response.json()


@pytest.mark.integration
def test_filtered_delete_reports_deleted_then_zero_and_preserves_others(store):
    client, url, collection, _ = store
    for expected in (2, 0):
        result = client.post(url + "/admin/delete_by_filter", json={"filter": {"topic": "yes"}})
        assert result.status_code == 200, result.text
        assert result.json() == {"deleted": expected}
    assert sorted(collection.get()["ids"]) == ["b", "d", "z"]


@pytest.mark.integration
@pytest.mark.parametrize(("failure", "status"), [(KeyError, 404), (RuntimeError, 500)])
def test_missing_or_failed_collection_is_not_created(store, failure, status):
    client, url, _, adapter = store
    calls = []

    def lookup(name):
        calls.append(name)
        raise failure("private state")

    adapter.manager.get_collection = lookup
    adapter.manager.get_or_create_collection = lambda name: pytest.fail("created a missing collection")
    response = client.post(url + "/admin/delete_by_filter", json={"filter": {"topic": "yes"}})
    assert response.status_code == status
    assert "private state" not in response.text
    assert len(calls) == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_legacy_delete_without_count_measures_matching_ids():
    matched = {"x", "y"}
    predicate = {"tag": "foo"}

    def query(*, where, include, **kwargs):
        assert where == predicate
        return {"ids": list(matched)}

    def delete(*, where):
        assert where == predicate
        matched.clear()

    adapter = _adapter(SimpleNamespace(get=query, delete=delete))
    assert await adapter.delete_by_filter("collection", predicate) == 2
    assert await adapter.delete_by_filter("collection", predicate) == 0


@pytest.mark.unit
@pytest.mark.asyncio
async def test_late_matches_sort_globally_and_only_the_page_loads_content():
    records = [str(i) for i in range(560)]
    predicate = {"kind": "example"}
    hydrated = []

    def query(*, include, where, ids=None, offset=0, limit=0):
        assert where == predicate
        if ids is None:
            assert include == ["metadatas"]
            batch = records[offset:offset + limit]
        else:
            hydrated.extend(ids)
            batch = list(reversed(ids))
        result = {"ids": batch, "metadatas": [{"rank": int(k)} for k in batch]}
        if "documents" in include:
            result["documents"] = batch
        return result

    result = await _adapter(SimpleNamespace(get=query)).list_vectors_paginated(
        "demo", limit=2, offset=1, filter=predicate, order_by="metadata.rank", order_dir="desc",
    )
    assert result["total"] == len(records)
    assert hydrated == ["558", "557"]
    assert [row["content"] for row in result["items"]] == hydrated


@pytest.mark.unit
@pytest.mark.asyncio
async def test_delete_reports_failure_if_backend_does_not_support_deletion():
    collection = SimpleNamespace(get=lambda **kwargs: {"ids": []})
    with pytest.raises(RuntimeError, match="Chroma deletion failed"):
        await _adapter(collection).delete_by_filter("demo", {"kind": "example"})
