import os
import pathlib
import re

import pytest
pytestmark = pytest.mark.integration
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.core.AuthNZ.permissions import SYSTEM_CONFIGURE
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.main import app


@pytest.fixture(autouse=True)
def testing_env(monkeypatch, tmp_path):
    os.environ['TESTING'] = 'true'
    from tldw_Server_API.app.core import config as cfg
    # Ensure base dir is a Path for DB helpers
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setitem(cfg.settings, 'USER_DB_BASE_DIR', pathlib.Path(tmp_path))
    yield
    os.environ.pop('TESTING', None)
    app.dependency_overrides.clear()


@pytest.fixture()
def client():
    async def override_user():
        return User(id=1, username='tester', email='t@e.com', is_active=True, is_admin=True)

    async def override_principal():
        return AuthPrincipal(
            kind="user",
            user_id=1,
            username="tester",
            email="t@e.com",
            subject="user:1",
            roles=["admin"],
            permissions=[SYSTEM_CONFIGURE, "*"],
            is_admin=True,
        )

    app.dependency_overrides[get_request_user] = override_user
    app.dependency_overrides[get_auth_principal] = override_principal
    settings = get_settings()
    headers = {"X-API-KEY": settings.SINGLE_USER_API_KEY}

    with TestClient(app, headers=headers) as test_client:
        try:
            yield test_client
        finally:
            app.dependency_overrides.pop(get_request_user, None)
            app.dependency_overrides.pop(get_auth_principal, None)


def test_vector_store_end_to_end_no_mocks(client):


    # 1) Create a vector store (dim=8)
    resp = client.post('/api/v1/vector_stores', json={'name': 'RealStore', 'dimensions': 8})
    assert resp.status_code == 200, resp.text
    store = resp.json(); sid = store['id']

    # 2) Upsert explicit vectors (no embeddings required)
    records = [
        { 'id': 'v1', 'values': [0.1]*8, 'content': 'doc one', 'metadata': {'i': 1}},
        { 'id': 'v2', 'values': [0.2]*8, 'content': 'doc two', 'metadata': {'i': 2}},
        { 'id': 'v3', 'values': [0.3]*8, 'content': 'doc three', 'metadata': {'i': 3}},
    ]
    r = client.post(f"/api/v1/vector_stores/{sid}/vectors", json={'records': records})
    assert r.status_code == 200, r.text
    assert r.json()['upserted'] == 3

    # 3) List vectors with pagination
    r1 = client.get(f"/api/v1/vector_stores/{sid}/vectors", params={'limit':2,'offset':0})
    assert r1.status_code == 200
    d1 = r1.json(); assert len(d1['data']) == 2
    r2 = client.get(f"/api/v1/vector_stores/{sid}/vectors", params={'limit':2,'offset':2})
    d2 = r2.json(); assert len(d2['data']) == 1

    # 4) Query by vector (avoid embeddings)
    q = client.post(f"/api/v1/vector_stores/{sid}/query", json={'vector': [0.2]*8, 'top_k': 2})
    assert q.status_code == 200, q.text
    qd = q.json(); assert 'data' in qd and isinstance(qd['data'], list)

    # 5) Duplicate store
    dup = client.post(f"/api/v1/vector_stores/{sid}/duplicate", json={'new_name':'RealStoreCopy'})
    assert dup.status_code == 200, dup.text
    dup_id = dup.json()['destination_id']
    assert dup_id and dup_id != sid

    # 6) Batch upsert with explicit values
    batch_payload = {'records': [ {'id': 'b1', 'values':[0.4]*8, 'metadata': {'k': 9}} ]}
    rb = client.post(f"/api/v1/vector_stores/{sid}/vectors/batches", json=batch_payload)
    assert rb.status_code == 200, rb.text
    batch_info = rb.json(); assert batch_info['status'] in ('processing','completed','failed')
    lst = client.get('/api/v1/vector_stores/batches')
    assert lst.status_code == 200


def test_create_from_media_with_existing_embeddings_no_mocks(client):


    # Prepare destination store
    dest = client.post('/api/v1/vector_stores', json={'name':'MediaDest','dimensions':8}).json()
    dest_id = dest['id']

    # Populate per-user media embeddings collection using real adapter
    # Source collection is: user_{uid}_media_embeddings
    from tldw_Server_API.app.core.RAG.rag_service.vector_stores.chromadb_adapter import ChromaDBAdapter
    from tldw_Server_API.app.core.RAG.rag_service.vector_stores.base import VectorStoreConfig, VectorStoreType
    from tldw_Server_API.app.core.config import settings as sv
    uid = str(sv.get('SINGLE_USER_FIXED_ID','1'))
    adapter = ChromaDBAdapter(VectorStoreConfig(store_type=VectorStoreType.CHROMADB, connection_params={'use_default': True}, embedding_dim=8, user_id=uid))
    import asyncio
    asyncio.run(adapter.initialize())
    source_collection = adapter.manager.get_or_create_collection(f'user_{uid}_media_embeddings')

    # Insert one embedding for media_id=123
    source_collection.add(
        ids=['m123_c0'],
        embeddings=[[0.0]*8],
        documents=['doc'],
        metadatas=[{'media_id': 123}]
    )

    # Call create_from_media with use_existing_embeddings
    body = {
        'store_name':'ignored',
        'dimensions':8,
        'media_ids':[123],
        'chunk_size': 10,
        'chunk_overlap': 0,
        'chunk_method':'words',
        'use_existing_embeddings': True,
        'update_existing_store_id': dest_id
    }
    r = client.post('/api/v1/vector_stores/create_from_media', json=body)
    assert r.status_code == 200, r.text
    data = r.json()
    assert data['store_id'] == dest_id
    assert data['upserted'] >= 1


def test_vector_store_pagination_and_delete_no_mocks(client):


    # Create store
    s = client.post('/api/v1/vector_stores', json={'name': 'PagDel', 'dimensions': 8}).json()
    sid = s['id']

    # Upsert 5 items
    recs = [
        {'id': f'p{i}', 'values': [0.1*i]*8, 'content': f'doc{i}', 'metadata': {'i': i}}
        for i in range(5)
    ]
    r = client.post(f"/api/v1/vector_stores/{sid}/vectors", json={'records': recs})
    assert r.status_code == 200

    # Page 1 (2 per page)
    r1 = client.get(f"/api/v1/vector_stores/{sid}/vectors", params={'limit': 2, 'offset': 0})
    assert r1.status_code == 200
    d1 = r1.json(); assert len(d1['data']) == 2
    assert d1['pagination']['total'] >= 5

    # Page 2
    r2 = client.get(f"/api/v1/vector_stores/{sid}/vectors", params={'limit': 2, 'offset': 2})
    assert r2.status_code == 200
    d2 = r2.json(); assert len(d2['data']) == 2

    # Delete one vector
    del_id = d2['data'][0]['id']
    dr = client.delete(f"/api/v1/vector_stores/{sid}/vectors/{del_id}")
    assert dr.status_code == 200

    # Verify count decreased
    r3 = client.get(f"/api/v1/vector_stores/{sid}/vectors", params={'limit': 10, 'offset': 0})
    assert r3.status_code == 200
    d3 = r3.json(); assert d3['pagination']['total'] == 4


def test_query_by_text_with_embeddings_optional(client):


    # Create store and upsert content-only records to trigger embeddings
    s = client.post('/api/v1/vector_stores', json={'name': 'EmbQ', 'dimensions': 8}).json()
    sid = s['id']
    body = {'records': [{'content': 'alpha bravo charlie'}, {'content': 'bravo delta echo'}]}
    r = client.post(f"/api/v1/vector_stores/{sid}/vectors", json=body)
    if r.status_code == 422:
        # A configured model can produce a different width from the fixture's eight.
        mismatch = re.fullmatch(r"Auto-embedded vector length ([1-9][0-9]*) != store dimension 8", r.json()["detail"])
        assert mismatch is not None, r.json()
        width = int(mismatch.group(1))
        assert width != 8
        sized = client.post("/api/v1/vector_stores", json={"name": "EmbQSized", "dimensions": width})
        assert sized.status_code == 200
        sid = sized.json()["id"]
        r = client.post(f"/api/v1/vector_stores/{sid}/vectors", json=body)
        assert r.status_code == 200, r.json()
    # If embeddings are not available, this may 500, or 503 once the runtime's circuit breaker is open
    # (it is process-wide, so an earlier test in the worker can open it); handle skip in query stage below
    if r.status_code not in (200, 500, 503):
        assert r.status_code == 200

    q = client.post(f"/api/v1/vector_stores/{sid}/query", json={'query': 'bravo', 'top_k': 2})
    if q.status_code in (422, 500, 503):
        pytest.skip("Embeddings backend not configured; skipping text query flow")
    assert q.status_code == 200
    data = q.json()
    assert isinstance(data.get('data'), list)


def test_store_get_and_rename_uniqueness_no_mocks(client):


    # Create two stores
    s1 = client.post('/api/v1/vector_stores', json={'name': 'UniqA', 'dimensions': 8}).json(); id1 = s1['id']
    s2 = client.post('/api/v1/vector_stores', json={'name': 'UniqB', 'dimensions': 8}).json(); id2 = s2['id']

    # GET by id
    g = client.get(f"/api/v1/vector_stores/{id1}")
    assert g.status_code == 200
    assert g.json()['id'] == id1

    # Rename s1 to a new unique name
    p = client.patch(f"/api/v1/vector_stores/{id1}", json={'name': 'UniqC'})
    assert p.status_code == 200
    assert p.json()['name'] == 'UniqC'

    # Attempt to rename s2 to already taken 'UniqC'
    p2 = client.patch(f"/api/v1/vector_stores/{id2}", json={'name': 'UniqC'})
    assert p2.status_code == 409


def test_vector_batch_status_no_mocks(client):


    # Create store and post a batch
    s = client.post('/api/v1/vector_stores', json={'name':'BatchR', 'dimensions': 8}).json(); sid = s['id']
    payload = {'records': [{'id': 'bx', 'values': [0.4]*8, 'metadata': {'k': 7}}]}
    rb = client.post(f"/api/v1/vector_stores/{sid}/vectors/batches", json=payload)
    assert rb.status_code == 200
    batch = rb.json(); bid = batch['id']
    assert bid and batch['status'] in ('processing','completed','failed')

    # Fetch status via GET
    gs = client.get(f"/api/v1/vector_stores/{sid}/vectors/batches/{bid}")
    assert gs.status_code == 200
    data = gs.json(); assert data['id'] == bid
    assert data['status'] in ('processing','completed','failed')


def test_admin_users_list_no_mocks(client):


    # Ensure at least one user dir exists by creating a store
    _ = client.post('/api/v1/vector_stores', json={'name': 'AdminProbe', 'dimensions': 8})
    r = client.get('/api/v1/vector_stores/admin/users')
    assert r.status_code == 200
    users = r.json().get('data', [])
    assert any(u.get('user_id') for u in users)


def test_name_uniqueness_on_create_no_mocks(client):


    r1 = client.post('/api/v1/vector_stores', json={'name': 'SameName', 'dimensions': 8})
    assert r1.status_code == 200
    r2 = client.post('/api/v1/vector_stores', json={'name': 'SameName', 'dimensions': 8})
    assert r2.status_code == 409


def test_list_vector_stores_contains_created_store(client):


    s = client.post('/api/v1/vector_stores', json={'name': 'ListMe', 'dimensions': 8}).json()
    sid = s['id']
    lst = client.get('/api/v1/vector_stores')
    assert lst.status_code == 200
    data = lst.json().get('data', [])
    assert any(row.get('id') == sid for row in data)


def test_query_with_filter_no_mocks(client):


    # Create and insert two vectors with different metadata tags
    s = client.post('/api/v1/vector_stores', json={'name': 'FilterStore', 'dimensions': 8}).json(); sid = s['id']
    records = [
        {'id':'fa','values':[0.1]*8,'content':'A','metadata':{'genre':'a'}},
        {'id':'fb','values':[0.2]*8,'content':'B','metadata':{'genre':'b'}}
    ]
    r = client.post(f"/api/v1/vector_stores/{sid}/vectors", json={'records': records})
    assert r.status_code == 200

    # Query near second and filter genre=a -> should either be empty or only genre=a
    q = client.post(f"/api/v1/vector_stores/{sid}/query", json={'vector':[0.2]*8,'top_k':5,'filter':{'genre':'a'}})
    assert q.status_code == 200
    out = q.json().get('data', [])
    for row in out:
        assert row['metadata'].get('genre') == 'a'


def test_duplicate_and_delete_store_no_mocks(client):


    s = client.post('/api/v1/vector_stores', json={'name':'DupDel', 'dimensions':8}).json(); sid = s['id']
    recs = [{'id':f'd{i}','values':[0.1*i]*8,'content':f'doc{i}','metadata':{'i':i}} for i in range(3)]
    client.post(f"/api/v1/vector_stores/{sid}/vectors", json={'records': recs})

    dup = client.post(f"/api/v1/vector_stores/{sid}/duplicate", json={'new_name':'DupDelCopy','dimensions':8})
    assert dup.status_code == 200
    did = dup.json()['destination_id']
    # Ensure dest has items by listing vectors
    rv = client.get(f"/api/v1/vector_stores/{did}/vectors", params={'limit':10,'offset':0})
    assert rv.status_code == 200
    assert rv.json()['pagination']['total'] >= 3

    # Delete both stores
    del1 = client.delete(f"/api/v1/vector_stores/{sid}")
    del2 = client.delete(f"/api/v1/vector_stores/{did}")
    assert del1.status_code == 200 and del2.status_code == 200

    # Verify not listed
    lst = client.get('/api/v1/vector_stores')
    ids = [row['id'] for row in lst.json().get('data', [])]
    assert sid not in ids and did not in ids


def test_list_vectors_next_offset_no_mocks(client):


    s = client.post('/api/v1/vector_stores', json={'name':'NextOff', 'dimensions':8}).json(); sid = s['id']
    recs = [{'id':f'n{i}','values':[0.1]*8,'content':f'd{i}','metadata':{'i':i}} for i in range(4)]
    client.post(f"/api/v1/vector_stores/{sid}/vectors", json={'records': recs})
    r = client.get(f"/api/v1/vector_stores/{sid}/vectors", params={'limit':2,'offset':0})
    data = r.json()
    assert data['pagination']['next_offset'] == 2


def test_delete_vector_no_mocks(client):


    s = client.post('/api/v1/vector_stores', json={'name':'DelVec', 'dimensions':8}).json(); sid = s['id']
    rec = {'id':'gone','values':[0.0]*8,'content':'x','metadata':{'tag':'del'}}
    client.post(f"/api/v1/vector_stores/{sid}/vectors", json={'records':[rec]})
    delr = client.delete(f"/api/v1/vector_stores/{sid}/vectors/gone")
    assert delr.status_code == 200
    assert delr.json().get('deleted') is True


# ------------------- Negative Cases -------------------

def test_create_store_invalid_dimensions(client):

    r = client.post('/api/v1/vector_stores', json={'name': 'BadDim', 'dimensions': 0})
    # Pydantic may reject with 422 before handler returns 400
    assert r.status_code in (400, 422)


def test_upsert_wrong_dimension_rejected(client):


    s = client.post('/api/v1/vector_stores', json={'name':'WrongDim', 'dimensions':8}).json(); sid = s['id']
    # Seed with correct dimension to lock 8
    seed = {'id':'ok','values':[0.0]*8,'content':'seed','metadata':{'k':1}}
    client.post(f"/api/v1/vector_stores/{sid}/vectors", json={'records':[seed]})
    # Now wrong-dimension should be rejected
    rec = {'id':'bad','values':[0.0]*7,'content':'x','metadata':{'k':1}}
    r = client.post(f"/api/v1/vector_stores/{sid}/vectors", json={'records':[rec]})
    assert r.status_code in (400, 422)


def test_upsert_missing_content_and_values(client):


    s = client.post('/api/v1/vector_stores', json={'name':'MissingFields', 'dimensions':8}).json(); sid = s['id']
    rec = {'id':'m1','metadata':{'k':1}}  # No values or content
    r = client.post(f"/api/v1/vector_stores/{sid}/vectors", json={'records':[rec]})
    assert r.status_code == 400


def test_query_requires_vector_or_text(client):


    s = client.post('/api/v1/vector_stores', json={'name':'QueryNeg', 'dimensions':8}).json(); sid = s['id']
    q = client.post(f"/api/v1/vector_stores/{sid}/query", json={'top_k': 3})
    assert q.status_code == 400


def test_get_nonexistent_store(client):


    # Manager lazily creates collections; GET may return 200 with provided id metadata
    r = client.get('/api/v1/vector_stores/vs_nonexistent_id')
    assert r.status_code in (200, 404, 422)


def test_create_from_media_requires_ids_or_keywords(client):


    r = client.post('/api/v1/vector_stores/create_from_media', json={'store_name':'X','dimensions':8})
    assert r.status_code == 400


def test_create_from_media_invalid_chunk_method(client):


    # Minimal valid request with invalid method
    r = client.post('/api/v1/vector_stores/create_from_media', json={
        'store_name':'BadMethod','dimensions':8,'media_ids':[1],'chunk_method':'not-a-method'
    })
    assert r.status_code in (400, 422)


def test_duplicate_name_conflict(client):


    a = client.post('/api/v1/vector_stores', json={'name':'DupConflictA','dimensions':8}).json(); aid = a['id']
    b = client.post('/api/v1/vector_stores', json={'name':'DupConflictB','dimensions':8}).json(); bid = b['id']
    # Try to duplicate A using name of B
    d = client.post(f"/api/v1/vector_stores/{aid}/duplicate", json={'new_name': 'DupConflictB'})
    assert d.status_code == 409


@pytest.mark.parametrize("count,shape", [(1, "native"), (2, "native"), (2, "legacy")])
def test_duplicate_copies_one_aligned_chroma_page(client, monkeypatch, tmp_path, count, shape):
    import numpy as np
    from chromadb.api.models.Collection import Collection

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    created = client.post("/api/v1/vector_stores", json={"name": f"Source {shape} {count}", "dimensions": 3})
    assert created.status_code == 200, created.text
    source_id = created.json()["id"]
    records = [
        {"id": f"v-{index}", "values": [0.5, float(index), 0.25], "content": f"text {index}", "metadata": {"i": index}}
        for index in range(count)
    ]
    url = f"/api/v1/vector_stores/{source_id}"
    response = client.post(url + "/vectors", json={"records": records})
    assert response.status_code == 200, response.text
    read_offsets = []
    original_get = Collection.get

    def read(collection, *args, **kwargs):
        page = original_get(collection, *args, **kwargs)
        if collection.name == source_id and "offset" in kwargs and "documents" in kwargs.get("include", []):
            read_offsets.append(kwargs["offset"])
            if page["ids"]:
                assert isinstance(page["embeddings"], np.ndarray)
                if shape == "legacy":
                    page["embeddings"] = page["embeddings"].tolist()
        return page

    monkeypatch.setattr(Collection, "get", read)
    response = client.post(url + "/duplicate", json={"new_name": f"Copied {shape} {count}"})
    assert response.status_code == 200, response.text
    assert response.json()["upserted"] == count
    assert read_offsets == [0]

    destination_id = response.json()["destination_id"]
    from tldw_Server_API.app.core.config import settings
    from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager

    manager = ChromaDBManager(user_id="1", user_embedding_config=settings)
    try:
        dest = manager.get_collection(destination_id)
        saved = dest.get(include=["embeddings", "documents", "metadatas"])
        source = manager.get_collection(source_id).get(include=["embeddings", "documents", "metadatas"])
        for column in ("ids", "documents", "metadatas"):
            assert saved[column] == source[column]
        np.testing.assert_array_equal(saved["embeddings"], source["embeddings"])
    finally:
        manager.close()


@pytest.mark.parametrize("failure_offset", [0, 1], ids=["first-page", "after-one-write"])
def test_duplicate_failed_copy_releases_destination_name(client, monkeypatch, tmp_path, failure_offset):
    from chromadb.api.models.Collection import Collection

    from tldw_Server_API.app.core.config import settings
    from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    src = client.post("/api/v1/vector_stores", json={"name": "Source", "dimensions": 3}).json()["id"]
    url = f"/api/v1/vector_stores/{src}"
    records = [{"id": str(i), "values": [1., float(i), 3.], "content": str(i)} for i in range(2)]
    assert client.post(url + "/vectors", json={"records": records}).status_code == 200
    original = Collection.get
    reads = []

    def read(collection, *args, **kwargs):
        if collection.name == src and "offset" in kwargs and "embeddings" in kwargs.get("include", []):
            kwargs["limit"] = 1
            result = original(collection, *args, **kwargs)
            offset = kwargs["offset"]
            if offset == failure_offset and offset not in reads:
                result["documents"] = []
            reads.append(offset)
            return result
        return original(collection, *args, **kwargs)

    monkeypatch.setattr(Collection, "get", read)
    with ChromaDBManager(user_id="1", user_embedding_config=settings) as manager:
        before = {col.name for col in manager.list_collections()}
        failed = client.post(url + "/duplicate", json={"new_name": "Retry copy"})
        assert failed.status_code == 500
        assert reads == list(range(failure_offset + 1))
        assert {col.name for col in manager.list_collections()} == before

    retry = client.post(url + "/duplicate", json={"new_name": "Retry copy"})
    assert retry.status_code == 200, retry.text
    assert retry.json()["upserted"] == 2


@pytest.fixture
def registry_reads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Trace the actual metadata SELECTs, including the owner passed into the connection factory."""
    from tldw_Server_API.app.core.Embeddings import vector_store_meta_db as registry

    reads = []
    connect = registry._connect

    def traced_connect(owner):
        connection = connect(owner)

        def trace(statement: str) -> None:
            sql = " ".join(statement.split())
            if sql.upper().startswith("SELECT ") and "FROM VECTOR_STORES" in sql.upper():
                reads.append((str(owner), sql))

        connection.set_trace_callback(trace)
        return connection

    monkeypatch.setattr(registry, "_connect", traced_connect)
    return reads


def _seed_registry(owner: str, size: int) -> None:
    """Populate unrelated metadata without instantiating extra collections."""
    from contextlib import closing

    from tldw_Server_API.app.core.Embeddings import vector_store_meta_db as registry

    registry.init_meta_db(owner)
    with closing(registry._connect(owner)) as connection, connection:
        connection.executemany(
            "INSERT INTO vector_stores (id, name, name_lower, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            ((f"vs_{i}", f"Store {i}", f"store {i}", i, i) for i in range(size)),
        )


def _assert_single_id_lookup(reads: list[tuple[str, str]], store_id: str) -> None:
    """EXPLAIN the exact SELECT observed at the registry boundary."""
    from contextlib import closing

    from tldw_Server_API.app.core.Embeddings import vector_store_meta_db as registry

    assert len(reads) == 1
    owner, statement = reads.pop()
    assert owner == "1"
    assert store_id in statement
    with closing(registry._connect(owner)) as connection:
        plan = connection.execute("EXPLAIN QUERY PLAN " + statement).fetchall()
    assert len(plan) == 1
    assert "SEARCH vector_stores USING INDEX" in plan[0][3]
    assert "(id=?)" in plan[0][3]


@pytest.mark.parametrize("operation", ["get", "delete"])
def test_registry_point_routes_use_one_owner_index_search(client, registry_reads, operation: str) -> None:
    from tldw_Server_API.app.core.Embeddings import vector_store_meta_db as registry

    _seed_registry("1", 512)
    created = client.post("/api/v1/vector_stores", json={"name": "Adapter name", "dimensions": 8})
    assert created.status_code == 200, created.text
    store_id = created.json()["id"]
    path = f"/api/v1/vector_stores/{store_id}"
    registry.rename_store("1", store_id, "Registry name")
    registry.init_meta_db("2")
    registry.register_store("2", store_id, "Different owner")
    if operation == "delete":
        record = {"id": "one", "values": [0.25] * 8, "content": "example"}
        assert client.post(f"{path}/vectors", json={"records": [record]}).status_code == 200
    registry_reads.clear()

    if operation == "get":
        response = client.get(path)
        assert response.status_code == 200
        assert response.json()["name"] == response.json()["metadata"]["name"] == "Registry name"
    else:
        response = client.delete(f"{path}/vectors/one")
        assert response.status_code == 200
        assert response.json() == {"id": "one", "deleted": True}
    _assert_single_id_lookup(registry_reads, store_id)


def test_unregistered_managed_collection_cannot_use_legacy_fallback(client):
    """Deleting a managed registration must not expose a provider-only collection."""
    from tldw_Server_API.app.core.Embeddings import vector_store_meta_db as registry

    store_id = client.post("/api/v1/vector_stores", json={"name": "Managed", "dimensions": 8}).json()["id"]
    assert store_id.startswith("vs_p")
    registry.delete_store("1", store_id)
    path = f"/api/v1/vector_stores/{store_id}"
    assert client.get(path).status_code == 404
    assert client.patch(path, json={"name": "Revived"}).status_code == 404
    assert registry.find_store_by_name("1", "Revived") is None


def test_legacy_collection_keeps_read_fallback_and_requires_registration_for_vector_delete(
    client, registry_reads, monkeypatch
):
    from tldw_Server_API.app.api.v1.endpoints import vector_stores_openai as routes
    from tldw_Server_API.app.core.Embeddings import vector_store_meta_db as registry

    # Legacy provider IDs predate the managed vs_p publication boundary.
    monkeypatch.setattr(routes, "_vs_id", lambda: "vs_0123456789abcdef01234567")
    store_id = client.post("/api/v1/vector_stores", json={"name": "Legacy", "dimensions": 8}).json()["id"]
    path = f"/api/v1/vector_stores/{store_id}"
    registry.delete_store("1", store_id)
    registry.init_meta_db("2")
    registry.register_store("2", store_id, "Other")
    assert client.get(path).json()["name"] == "Legacy"
    missing = client.delete(f"{path}/vectors/missing")
    assert missing.status_code == 404
    assert missing.json()["detail"] == "Vector store not found"

    for name in ("Registered", "Renamed"):
        registry_reads.clear()
        updated = client.patch(path, json={"name": name})
        assert updated.status_code == 200
        assert updated.json()["name"] == name
        # Rename reads the snapshot, claims the name and rechecks for stale writes.
        by_id = [read for read in registry_reads if "WHERE name_lower" not in read[1]]
        assert len(by_id) == 3
        assert "SELECT name_lower FROM vector_stores" in by_id[1][1]
        assert by_id[0] == by_id[2]
        for read in by_id:
            _assert_single_id_lookup([read], store_id)
        assert registry.find_store_by_name("1", name)["id"] == store_id
    assert registry.find_store_by_name("2", "Other")["id"] == store_id


def test_admin_registry_counts_return_one_scalar_per_owner(client, registry_reads) -> None:
    from contextlib import closing

    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.Embeddings import vector_store_meta_db as registry

    sizes = {"1": 513, "2": 1, "3": 0}
    for owner, size in sizes.items():
        _seed_registry(owner, size)
    DatabasePaths.get_user_base_directory("4")
    registry_reads.clear()
    response = client.get("/api/v1/vector_stores/admin/users")
    assert response.status_code == 200, response.text
    rows = {row["user_id"]: row for row in response.json()["data"]}
    assert {owner: rows[owner]["store_count"] for owner in sizes} == sizes
    assert rows["4"]["store_count"] == 0
    assert sorted(owner for owner, _ in registry_reads) == sorted(sizes)
    for owner, statement in registry_reads.copy():
        assert "COUNT(" in statement.upper()
        with closing(registry._connect(owner)) as connection:
            assert connection.execute(statement).fetchall() == [(sizes[owner],)]
