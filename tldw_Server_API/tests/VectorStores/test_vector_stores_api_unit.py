import os
import json
import types
import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import vector_store_deps
from tldw_Server_API.app.main import app
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user


class FakeCollection:
    def __init__(self, name):
        self.name = name
        self._data = {
            'ids': [],
            'embeddings': [],
            'documents': [],
            'metadatas': []
        }
        self.metadata = {}

    def modify(self, metadata=None):
        if metadata:
            self.metadata.update(metadata)

    def get(self, limit=100, offset=0, include=None, where=None):
        # ignore where for unit tests
        end = min(offset + limit, len(self._data['ids']))
        idxs = list(range(offset, end))
        out = {}
        if include is None:
            include = []
        out['ids'] = [self._data['ids'][i] for i in idxs]
        if 'embeddings' in include:
            out['embeddings'] = [self._data['embeddings'][i] for i in idxs]
        if 'documents' in include:
            out['documents'] = [self._data['documents'][i] for i in idxs]
        if 'metadatas' in include:
            out['metadatas'] = [self._data['metadatas'][i] for i in idxs]
        return out

    def delete(self, ids=None):
        if not ids:
            return
        keep = [i for i, vid in enumerate(self._data['ids']) if vid not in ids]
        self._data['ids'] = [self._data['ids'][i] for i in keep]
        self._data['embeddings'] = [self._data['embeddings'][i] for i in keep]
        self._data['documents'] = [self._data['documents'][i] for i in keep]
        self._data['metadatas'] = [self._data['metadatas'][i] for i in keep]

    def count(self):
        return len(self._data['ids'])


class FakeAdapter:
    def __init__(self):
        self.config = types.SimpleNamespace(embedding_dim=1536)
        self._initialized = False
        self._collections = {}
        self.manager = types.SimpleNamespace(get_or_create_collection=self.get_or_create_collection)

    async def initialize(self):
        self._initialized = True

    async def list_collections(self):
        return list(self._collections.keys())

    async def get_collection_stats(self, name):
        col = self.get_or_create_collection(name)
        # dimension from stored any embedding
        dim = self.config.embedding_dim
        if col._data['embeddings']:
            dim = len(col._data['embeddings'][0])
        return {'name': name, 'dimension': dim, 'metadata': getattr(col, 'metadata', {})}

    async def upsert_vectors(self, collection_name, ids, vectors, documents, metadatas):
        col = self.get_or_create_collection(collection_name)
        col._data['ids'].extend(ids)
        col._data['embeddings'].extend(vectors)
        col._data['documents'].extend(documents)
        col._data['metadatas'].extend(metadatas)

    async def create_collection(self, name, metadata=None):
        col = self.get_or_create_collection(name)
        if metadata:
            col.metadata.update(metadata)

    async def delete_collection(self, name):
        if name in self._collections:
            del self._collections[name]

    def get_or_create_collection(self, name):
        if name not in self._collections:
            self._collections[name] = FakeCollection(name)
        return self._collections[name]


@pytest.fixture(autouse=True)
def testing_env(monkeypatch, tmp_path):
    os.environ['TESTING'] = 'true'
    # per-user DB base dir
    from tldw_Server_API.app.core import config as cfg
    monkeypatch.setitem(cfg.settings, 'USER_DB_BASE_DIR', tmp_path)
    yield
    os.environ.pop('TESTING', None)
    app.dependency_overrides.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize("configured", [True, False])
async def test_adapter_uses_request_user_and_dimension(monkeypatch, configured):
    from unittest.mock import Mock

    from tldw_Server_API.app.core.RAG.rag_service.vector_stores import factory
    from tldw_Server_API.app.core.RAG.rag_service.vector_stores.base import VectorStoreConfig, VectorStoreType

    base = VectorStoreConfig(
        store_type=VectorStoreType.PGVECTOR,
        connection_params={"database": "test"},
        embedding_dim=384,
        distance_metric="euclidean",
        collection_prefix="team",
    )
    resolve = Mock(return_value=types.SimpleNamespace(config=base) if configured else None)
    create = Mock()
    monkeypatch.setattr(factory, "create_from_settings_for_user", resolve)
    monkeypatch.setattr(factory.VectorStoreFactory, "create_adapter", create)

    adapter = await vector_store_deps.get_adapter_for_user(types.SimpleNamespace(id=42), 768)

    resolve.assert_called_once_with(vector_store_deps.settings, "42")
    expected = VectorStoreConfig(
        store_type=VectorStoreType.PGVECTOR if configured else VectorStoreType.CHROMADB,
        connection_params={"database": "test"} if configured else {"use_default": True},
        embedding_dim=768,
        distance_metric="euclidean" if configured else "cosine",
        collection_prefix="team" if configured else "user",
        user_id="42",
    )
    create.assert_called_once_with(expected, initialize=False)
    assert adapter is create.return_value
    assert base.embedding_dim == 384


@pytest.mark.asyncio
async def test_get_adapter_for_user_rejects_missing_user_id(monkeypatch):
    from fastapi import HTTPException

    from tldw_Server_API.app.core.AuthNZ import User_DB_Handling

    monkeypatch.setattr(User_DB_Handling, "is_single_user_mode", lambda: False)
    with pytest.raises(HTTPException) as exc:
        await vector_store_deps.get_adapter_for_user(types.SimpleNamespace(), 768)
    assert exc.value.status_code == 500


@pytest.mark.asyncio
async def test_import_existing_media_embeddings_preserves_404_for_unowned_store(monkeypatch):
    from fastapi import HTTPException

    from tldw_Server_API.app.api.v1.endpoints import vector_stores_openai as vector_ep

    class _MissingStoreAdapter:
        async def initialize(self):
            pass

        async def close(self):
            pass

        async def has_collection(self, _store_id):
            return False

        async def list_collections(self):
            return []

    async def _fake_get_adapter(_user, _dim):
        return _MissingStoreAdapter()

    from tldw_Server_API.app.core.Embeddings import vector_store_batches_db

    monkeypatch.setattr(vector_store_deps, "get_adapter_for_user", _fake_get_adapter)
    monkeypatch.setattr(
        vector_store_batches_db,
        "create_batch",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not create batch before ownership check")),
    )

    with pytest.raises(HTTPException) as exc:
        await vector_ep._import_existing_media_embeddings(
            User(id=1, username="tester", email="t@e.com", is_active=True, is_admin=True),
            "1",
            "vs_missing",
            "vsb_1",
            iter([1]),
            8,
            1,
        )
    assert exc.value.status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_typmod", [-1, None])
async def test_pgvector_get_collection_stats_guards_unconstrained_typmod(raw_typmod):
    from tldw_Server_API.app.core.RAG.rag_service.vector_stores.base import VectorStoreConfig, VectorStoreType
    from tldw_Server_API.app.core.RAG.rag_service.vector_stores.pgvector_adapter import PGVectorAdapter

    adapter = PGVectorAdapter(
        VectorStoreConfig(
            store_type=VectorStoreType.PGVECTOR,
            connection_params={},
            embedding_dim=384,
            user_id="7",
        )
    )

    async def _fake_query(_sql, _params):
        return [(4, raw_typmod)]

    adapter._query = _fake_query
    stats = await adapter.get_collection_stats("notes")
    assert stats["dimension"] == 384
    assert stats["dim"] == 384
    assert stats["count"] == 4


@pytest.fixture()
def client(monkeypatch):
    fake = FakeAdapter()

    # override adapter factory
    async def fake_adapter_for_user(user, embedding_dim):
        fake.config.embedding_dim = embedding_dim
        return fake
    monkeypatch.setattr(vector_store_deps, "get_adapter_for_user", fake_adapter_for_user)

    # override user dep
    async def override_user():
        return User(id=1, username='tester', email='t@e.com', is_active=True, is_admin=True)
    app.dependency_overrides[get_request_user] = override_user

    with TestClient(app) as c:
        yield c


def test_create_store_and_uniqueness(client):
    # create A
    r1 = client.post('/api/v1/vector_stores', json={'name': 'Alpha', 'dimensions': 1536})
    assert r1.status_code == 200, r1.text
    # creating same name conflicts
    r2 = client.post('/api/v1/vector_stores', json={'name': 'alpha', 'dimensions': 1536})
    assert r2.status_code == 409


def test_rename_store_uniqueness(client):
    a = client.post('/api/v1/vector_stores', json={'name': 'A', 'dimensions': 1536}).json()
    b = client.post('/api/v1/vector_stores', json={'name': 'B', 'dimensions': 1536}).json()
    # rename B to A -> 409
    r = client.patch(f"/api/v1/vector_stores/{b['id']}", json={'name': 'A'})
    assert r.status_code == 409


def test_list_uses_meta_db(client):
    client.post('/api/v1/vector_stores', json={'name': 'One', 'dimensions': 1536})
    client.post('/api/v1/vector_stores', json={'name': 'Two', 'dimensions': 1536})
    r = client.get('/api/v1/vector_stores')
    assert r.status_code == 200
    names = [row['name'] for row in r.json()['data']]
    assert 'One' in names and 'Two' in names


def test_duplicate_store(client):
    src = client.post('/api/v1/vector_stores', json={'name': 'Src', 'dimensions': 4}).json()
    # insert a vector via upsert endpoint
    up = client.post(f"/api/v1/vector_stores/{src['id']}/vectors", json={'records':[{'id':'v1','values':[0,0,0,0],'content':'doc','metadata':{}}]})
    assert up.status_code == 200
    dup = client.post(f"/api/v1/vector_stores/{src['id']}/duplicate", json={'new_name': 'Copy'})
    assert dup.status_code == 200, dup.text
    data = dup.json()
    assert data['source_id'] == src['id']
    assert data['upserted'] == 1


# ---- embeddings go through the shared batch function (TASK-13950.222 / .221) ----

_DENIED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _upsert_content(client, monkeypatch):
    import tldw_Server_API.app.api.v1.endpoints.vector_stores_openai as vs

    monkeypatch.setattr(vs, '_count_tokens', lambda _text, _model: 1)  # no tiktoken download
    store = client.post('/api/v1/vector_stores', json={'name': 'Embed', 'dimensions': 4}).json()
    return client.post(
        f"/api/v1/vector_stores/{store['id']}/vectors",
        json={'records': [{'id': 'v1', 'content': 'hello', 'metadata': {}}]},
    )


def test_upsert_with_an_unimplemented_default_provider_is_a_400(client, monkeypatch):
    from tldw_Server_API.app.core import config as cfg

    monkeypatch.setitem(cfg.settings, 'EMBEDDING_CONFIG', {'embedding_provider': 'voyage', 'embedding_model': 'voyage-3'})
    r = _upsert_content(client, monkeypatch)
    assert r.status_code == 400, r.text
    assert r.json()['detail'] == "Provider 'voyage' not implemented"


def test_upsert_with_an_admin_denied_default_model_is_a_403(client, monkeypatch):
    import tldw_Server_API.app.core.Embeddings.engine_execution as engine_execution
    from tldw_Server_API.app.core import config as cfg
    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import (
        LLMProviderOverride,
        set_llm_provider_overrides_cache_for_tests,
    )

    async def engine(*_a, **_k):
        raise AssertionError('denied model ran')

    monkeypatch.setattr(engine_execution, 'run_engine_embeddings', engine)
    monkeypatch.setitem(
        cfg.settings, 'EMBEDDING_CONFIG', {'embedding_provider': 'huggingface', 'embedding_model': _DENIED_MODEL}
    )
    set_llm_provider_overrides_cache_for_tests(
        {'huggingface': LLMProviderOverride(provider='huggingface', denied_models=[_DENIED_MODEL])}, healthy=True
    )
    r = _upsert_content(client, monkeypatch)
    assert r.status_code == 403, r.text
    assert r.json()['detail']['error_code'] == 'model_denied'


def test_upsert_embeds_with_the_resolved_provider_and_model(client, monkeypatch):
    import tldw_Server_API.app.api.v1.endpoints.vector_stores_openai as vs
    from tldw_Server_API.app.core import config as cfg

    seen = []

    async def fake(texts, provider, model_id=None, **kwargs):
        seen.append((list(texts), provider, model_id, kwargs.get('metadata')))
        return [[0.0, 0.0, 0.0, 0.0] for _ in texts]

    monkeypatch.setattr(vs, 'create_embeddings_batch_async', fake)
    monkeypatch.setitem(
        cfg.settings, 'EMBEDDING_CONFIG', {'embedding_provider': 'huggingface', 'embedding_model': _DENIED_MODEL}
    )
    r = _upsert_content(client, monkeypatch)
    assert r.status_code == 200, r.text
    assert seen == [(['hello'], 'huggingface', _DENIED_MODEL, {'user_id': '1'})]


def _query_text(client, monkeypatch):
    import tldw_Server_API.app.api.v1.endpoints.vector_stores_openai as vs

    monkeypatch.setattr(vs, '_count_tokens', lambda _text, _model: 1)  # no tiktoken download
    store = client.post('/api/v1/vector_stores', json={'name': 'Q', 'dimensions': 4}).json()
    return client.post(f"/api/v1/vector_stores/{store['id']}/query", json={'query': 'hello', 'top_k': 1})


def test_query_with_an_unimplemented_default_provider_is_a_400(client, monkeypatch):
    from tldw_Server_API.app.core import config as cfg

    monkeypatch.delenv('TESTING')  # TESTING pins the query's provider to openai
    monkeypatch.setitem(cfg.settings, 'EMBEDDING_CONFIG', {'embedding_provider': 'voyage', 'embedding_model': 'voyage-3'})
    r = _query_text(client, monkeypatch)
    assert r.status_code == 400, r.text
    assert r.json()['detail'] == "Provider 'voyage' not implemented"


def test_query_with_an_admin_denied_default_model_is_a_403(client, monkeypatch):
    import tldw_Server_API.app.core.Embeddings.engine_execution as engine_execution
    from tldw_Server_API.app.core import config as cfg
    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import (
        LLMProviderOverride,
        set_llm_provider_overrides_cache_for_tests,
    )

    async def engine(*_a, **_k):
        raise AssertionError('denied model ran')

    monkeypatch.setattr(engine_execution, 'run_engine_embeddings', engine)
    monkeypatch.setitem(cfg.settings, 'EMBEDDING_CONFIG', {'default_model_id': 'text-embedding-3-small'})
    set_llm_provider_overrides_cache_for_tests(
        {'openai': LLMProviderOverride(provider='openai', denied_models=['text-embedding-3-small'])}, healthy=True
    )
    r = _query_text(client, monkeypatch)
    assert r.status_code == 403, r.text
    assert r.json()['detail']['error_code'] == 'model_denied'


@pytest.mark.parametrize("column", ["ids", "embeddings", "documents", "metadatas", "duplicate_id", "invalid_doc", "empty_row", "unreadable"])
def test_duplicate_rejects_misaligned_chroma_page(client, monkeypatch, tmp_path, column):
    from tldw_Server_API.app.core.RAG.rag_service.vector_stores.chromadb_adapter import ChromaDBAdapter

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    # Use the real adapter reader on the test collection.
    monkeypatch.setattr(FakeAdapter, "_require_manager", lambda self: self.manager, raising=False)
    monkeypatch.setattr(FakeAdapter, "list_vectors_with_embeddings_paginated",
                        ChromaDBAdapter.list_vectors_with_embeddings_paginated, raising=False)
    original_get = FakeCollection.get
    offsets = []

    def read(collection, **kwargs):
        kwargs.pop("where", None)
        page = original_get(collection, **kwargs)
        if "embeddings" in kwargs["include"]:
            offsets.append(kwargs["offset"])
            if not page["ids"]:
                return page
            if column == "duplicate_id":
                page["ids"][1] = page["ids"][0]
            elif column == "invalid_doc":
                page["documents"][0] = 5
            elif column == "empty_row":
                page["embeddings"][0] = []
            elif column == "unreadable":
                def fail_conversion():
                    raise ValueError("internal conversion failure")
                page["embeddings"] = types.SimpleNamespace(tolist=fail_conversion)
            else:
                page[column] = []
        return page

    src = client.post("/api/v1/vector_stores", json={"name": f"Invalid {column}", "dimensions": 3}).json()["id"]
    records = [{"id": str(i), "values": [1., 2., 3.], "content": "source", "metadata": {"tag": "row"}} for i in range(2)]
    assert client.post(f"/api/v1/vector_stores/{src}/vectors", json={"records": records}).status_code == 200
    monkeypatch.setattr(FakeCollection, "get", read)
    response = client.post(f"/api/v1/vector_stores/{src}/duplicate", json={"new_name": f"Copy {column}"})
    assert response.status_code == 500
    assert response.json()["detail"] == "Could not read source vector page"
    assert offsets == [0]


@pytest.mark.parametrize("shape", ["absent", "none", "null-rows"])
def test_legacy_duplicate_accepts_absent_optional_columns(client, monkeypatch, tmp_path, shape):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    src = client.post("/api/v1/vector_stores", json={"name": "Legacy", "dimensions": 3}).json()["id"]
    url = f"/api/v1/vector_stores/{src}"
    records = [{"id": "v", "values": [1., 2., 3.]}]
    assert client.post(url + "/vectors", json={"records": records}).status_code == 200
    original = FakeCollection.get
    reads = []

    def read(collection, **kwargs):
        data = original(collection, **kwargs)
        if collection.name == src and "embeddings" in kwargs.get("include", []):
            reads.append(kwargs["offset"])
            for key in ("documents", "metadatas"):
                if shape == "absent":
                    data.pop(key)
                else:
                    data[key] = None if shape == "none" else [None]
        return data

    monkeypatch.setattr(FakeCollection, "get", read)
    response = client.post(url + "/duplicate", json={"new_name": "Legacy copy"})
    assert response.status_code == 200, response.text
    assert reads == [0]
    dest = response.json()["destination_id"]
    items = client.get(f"/api/v1/vector_stores/{dest}/vectors").json()["data"]
    assert [(item["id"], item["content"], item["metadata"]) for item in items] == [("v", "", {})]


def test_chroma_copy_rejects_a_scalar_conversion():
    import numpy as np

    from tldw_Server_API.app.core.Embeddings.chroma_results import vector_page_items

    with pytest.raises(ValueError, match="Invalid Chroma vector row"):
        vector_page_items({"ids": ["one"], "embeddings": np.array([2.0]), "documents": [None], "metadatas": [None]})
