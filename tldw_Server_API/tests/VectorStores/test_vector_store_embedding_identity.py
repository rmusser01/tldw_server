"""Vector stores must preserve the embedding space across requests and config changes."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import vector_store_deps
from tldw_Server_API.app.api.v1.endpoints import vector_stores_openai as routes
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
from tldw_Server_API.app.core.Embeddings import vector_store_meta_db

ROOT = "/vector_stores"
MEDIA = {"store_name": "papers", "dimensions": 2, "media_ids": [7]}
QUERY = {"query": "question"}
UPSERT = {"records": [{"content": "document"}]}


@pytest.fixture
def api(monkeypatch, tmp_path):
    """Use the real owner registry with an adapter that can omit collection metadata like PG."""
    app = FastAPI()
    app.include_router(routes.router)
    user = User(id=42, username="reader", email=None, is_active=True)
    app.dependency_overrides[routes.get_request_user] = lambda: user
    monkeypatch.setattr(vector_store_meta_db, "_db_path", lambda uid: tmp_path / f"owner-{uid}.db")
    monkeypatch.setattr(routes._vector_store_batches_db, "init_db", lambda *a, **kw: None)
    monkeypatch.setattr(routes._vector_store_batches_db, "create_batch", lambda *a, **kw: None)
    monkeypatch.setattr(routes._vector_store_batches_db, "update_batch", lambda *a, **kw: None)
    monkeypatch.setattr(routes, "_STORE_DIMENSIONS", {})
    monkeypatch.setattr(routes, "_CREATED_NAMES_BY_USER", {})
    monkeypatch.setattr(routes, "_count_tokens", lambda text, model: 1)
    cfg = {"embedding_provider": "cohere", "default_model_id": "embed-B"}
    monkeypatch.setitem(routes.settings, "EMBEDDING_CONFIG", cfg)
    monkeypatch.setitem(routes.settings, "ALLOWED_EMBEDDING_MODELS", [])
    monkeypatch.setitem(routes.settings, "ALLOWED_EMBEDDING_PROVIDERS", [])
    stats = {"dimension": 2, "count": 1, "metadata": {}}
    adapter = SimpleNamespace(
        _initialized=True, config=SimpleNamespace(embedding_dim=2), initialize=AsyncMock(),
        create_collection=AsyncMock(), list_collections=AsyncMock(return_value=[]),
        get_collection_stats=AsyncMock(return_value=stats), upsert_vectors=AsyncMock(),
        search=AsyncMock(return_value=[]), delete_collection=AsyncMock(),
    )
    monkeypatch.setattr(vector_store_deps, "get_adapter_for_user", AsyncMock(return_value=adapter))
    calls = []

    async def embed(texts, provider, model, **kwargs):
        calls.append((provider, model))
        return [[1.0, 0.0] if model == "embed-B" else [0.0, 1.0] for _ in texts]

    monkeypatch.setattr(routes, "create_embeddings_batch_async", embed)
    with managed_media_database(client_id="model-binding", db_path=tmp_path / "media.db") as db:
        mid, _, _ = db.add_media_with_keywords(
            title="P", media_type="text", content="paper", keywords=[], owner_user_id=42
        )
        monkeypatch.setitem(MEDIA, "media_ids", [mid])
        app.dependency_overrides[routes.get_media_db_for_user] = lambda: db
        with TestClient(app) as client:
            yield client, cfg, stats, calls, adapter


def test_media_query_upsert_and_reimport_keep_the_same_space(api, monkeypatch):
    client, cfg, _, calls, adapter = api
    cfg["default_model_id"] = "other"
    r = client.post(f"{ROOT}/create_from_media", json={**MEDIA, "embedding_model": "embed-B"})
    assert r.status_code == 200, r.text
    sid = r.json()["store_id"]
    routes._STORE_DIMENSIONS.clear()
    cfg.update(embedding_provider="openai", default_model_id="embed-A")
    monkeypatch.setitem(routes.settings, "ALLOWED_EMBEDDING_PROVIDERS", ["openai", "cohere"])
    monkeypatch.setitem(routes.settings, "ALLOWED_EMBEDDING_MODELS", ["embed-*"])
    assert client.post(f"{ROOT}/{sid}/query", json=QUERY).status_code == 200
    assert client.post(f"{ROOT}/{sid}/vectors", json=UPSERT).status_code == 200
    assert client.post(f"{ROOT}/create_from_media", json={**MEDIA, "update_existing_store_id": sid}).status_code == 200
    assert calls == [("cohere", "embed-B")] * 4
    assert adapter.search.await_args.kwargs["query_vector"] == [1.0, 0.0]
    assert adapter.upsert_vectors.await_args.kwargs["vectors"] == [[1.0, 0.0]]


@pytest.mark.parametrize("setting,allowed", [
    ("ALLOWED_EMBEDDING_PROVIDERS", ["openai"]),
    ("ALLOWED_EMBEDDING_MODELS", ["embed-A"]),
])
def test_policy_exclusion_does_not_retarget_text_or_disable_supplied_vectors(api, monkeypatch, setting, allowed):
    client, cfg, _, calls, adapter = api
    sid = client.post(ROOT, json={"name": "papers", "dimensions": 2, "embedding_model": "embed-B"}).json()["id"]
    cfg.update(embedding_provider="openai", default_model_id="embed-A")
    monkeypatch.setitem(routes.settings, setting, allowed)
    assert client.post(f"{ROOT}/{sid}/query", json=QUERY).status_code == 403
    assert client.post(f"{ROOT}/{sid}/vectors", json=UPSERT).status_code == 403
    assert client.post(f"{ROOT}/create_from_media", json={**MEDIA, "update_existing_store_id": sid}).status_code == 403
    adapter.upsert_vectors.assert_not_awaited()
    assert client.post(f"{ROOT}/{sid}/query", json={"vector": [1, 0]}).status_code == 200
    assert client.post(f"{ROOT}/{sid}/vectors", json={"records": [{"values": [0, 1]}]}).status_code == 200
    assert calls == []


def test_qualified_model_and_duplicate_preserve_provider(api, monkeypatch):
    client, cfg, _, calls, _ = api
    cfg.update(embedding_provider="openai", default_model_id="embed-A")
    monkeypatch.setattr(routes, "_copy_vector_pages", AsyncMock(return_value=(1, 1)))
    sid = client.post(ROOT, json={"name": "papers", "dimensions": 2, "embedding_model": "cohere:embed-B"}).json()["id"]
    dest = client.post(f"{ROOT}/{sid}/duplicate", json={"new_name": "copy"}).json()["destination_id"]
    assert client.post(f"{ROOT}/{dest}/query", json=QUERY).status_code == 200
    assert calls == [("cohere", "embed-B")]


def test_mismatched_media_and_metadata_edits_refused_before_writes(api):
    client, _, _, calls, adapter = api
    sid = client.post(ROOT, json={"name": "papers", "dimensions": 2, "embedding_model": "embed-B"}).json()["id"]
    assert client.post(f"{ROOT}/create_from_media", json={
        **MEDIA, "update_existing_store_id": sid, "embedding_model": "embed-A",
    }).status_code == 409
    assert client.patch(f"{ROOT}/{sid}", json={"metadata": {"embedding_model": "embed-A"}}).status_code == 400
    assert not calls
    adapter.upsert_vectors.assert_not_awaited()


def test_legacy_model_is_pinned_once_and_unknown_populated_store_refuses_text(api):
    client, cfg, stats, calls, _ = api
    assert client.post(f"{ROOT}/unknown/query", json=QUERY).status_code == 409
    stats["metadata"] = {"embedding_model": "embed-B"}
    assert client.post(f"{ROOT}/legacy/query", json=QUERY).status_code == 200
    cfg.update(embedding_provider="openai", default_model_id="embed-A")
    assert client.post(f"{ROOT}/legacy/vectors", json=UPSERT).status_code == 200
    assert calls == [("cohere", "embed-B")] * 2


def test_wildcard_is_never_dispatched_as_a_model(api):
    client, _, _, calls, adapter = api
    response = client.post(f"{ROOT}/create_from_media", json={**MEDIA, "embedding_model": "embed-*"})
    assert response.status_code == 400
    adapter.create_collection.assert_not_awaited()
    assert not calls


def test_first_choice_is_atomic_scoped_to_owner_and_removed_on_delete(api):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from tldw_Server_API.app.core.DB_Management.vector_store_embedding_space import EmbeddingSpace, store_space

    first, second = EmbeddingSpace("openai", "A"), EmbeddingSpace("cohere", "B")
    vector_store_meta_db.init_meta_db("42")
    vector_store_meta_db.register_store("42", "shared", "Original")
    barrier = Barrier(2)

    def claim(space):
        barrier.wait(10)
        return store_space("42", "shared", space)

    with ThreadPoolExecutor(2) as workers:
        a, b = workers.map(claim, (first, second))
    assert a == b == store_space("42", "shared")
    assert a in (first, second)
    assert store_space("43", "shared") is None
    vector_store_meta_db.delete_store("42", "shared")
    assert store_space("42", "shared") is None


def test_missing_identity_database_does_not_fall_back_to_defaults(api, monkeypatch):
    import sqlite3

    client, _, _, calls, _ = api

    def fail(*args):
        raise sqlite3.OperationalError("unavailable")

    monkeypatch.setattr(routes, "store_space", fail)
    assert client.post(f"{ROOT}/legacy/query", json=QUERY).status_code == 503
    assert not calls


def test_empty_legacy_store_adopts_first_allowed_model(api):
    client, cfg, stats, calls, _ = api
    stats["count"] = 0
    assert client.post(f"{ROOT}/empty/vectors", json=UPSERT).status_code == 200
    cfg.update(embedding_provider="openai", default_model_id="embed-A")
    assert client.post(f"{ROOT}/empty/query", json=QUERY).status_code == 200
    assert calls == [("cohere", "embed-B")] * 2


def test_unnamed_store_can_bind_on_first_text_write(api):
    client, _, stats, calls, _ = api
    stats["count"] = 0
    sid = client.post(ROOT, json={"dimensions": 2}).json()["id"]
    assert client.post(f"{ROOT}/{sid}/vectors", json=UPSERT).status_code == 200
    assert calls == [("cohere", "embed-B")]


def test_blank_model_does_not_select_a_default(api):
    client, _, _, calls, adapter = api
    response = client.post(f"{ROOT}/create_from_media", json={**MEDIA, "embedding_model": "  "})
    assert response.status_code == 400
    adapter.create_collection.assert_not_awaited()
    assert not calls


def test_duplicate_locks_the_legacy_source_provider_too(api, monkeypatch):
    client, cfg, stats, calls, _ = api
    stats["metadata"] = {"embedding_model": "embed-B"}
    monkeypatch.setattr(routes, "_copy_vector_pages", AsyncMock(return_value=(1, 1)))
    dest = client.post(f"{ROOT}/legacy/duplicate", json={"new_name": "copy"}).json()["destination_id"]
    cfg.update(embedding_provider="openai")
    for store in ("legacy", dest):
        assert client.post(f"{ROOT}/{store}/query", json=QUERY).status_code == 200
    assert calls == [("cohere", "embed-B")] * 2


def test_provider_qualified_tagged_model_resolved_once(api):
    client, _, _, calls, _ = api
    sid = client.post(ROOT, json={"dimensions": 2, "embedding_model": "ollama:embed:latest"}).json()["id"]
    assert client.post(f"{ROOT}/{sid}/query", json=QUERY).status_code == 200
    assert client.post(
        f"{ROOT}/create_from_media",
        json={**MEDIA, "update_existing_store_id": sid, "embedding_model": "embed:latest"},
    ).status_code == 200
    assert calls == [("ollama", "embed:latest")] * 2


def test_legacy_metadata_fallback_preserves_tagged_model_with_explicit_provider(api):
    client, _, stats, calls, _ = api
    stats["metadata"] = {"embedding_model": "embed:latest", "embedding_provider": "ollama"}
    assert client.post(f"{ROOT}/legacy-tagged/query", json=QUERY).status_code == 200
    assert calls == [("ollama", "embed:latest")]
