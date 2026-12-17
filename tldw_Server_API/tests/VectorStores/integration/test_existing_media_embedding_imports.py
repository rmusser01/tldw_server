"""Copy real worker and historical Chroma vectors through the public media import API."""

import asyncio
import json
import weakref

import pytest
from chromadb.api.models.Collection import Collection
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import media_embeddings
from tldw_Server_API.app.api.v1.endpoints import vector_stores_openai as routes
from tldw_Server_API.app.api.v1.endpoints.media import reprocess
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
from tldw_Server_API.app.core.Embeddings import media_embeddings as embedding_service
from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager
from tldw_Server_API.app.core.Embeddings.services import jobs_worker

pytestmark = pytest.mark.integration

PREFIX = "/api/v1/vector_stores"
SOURCE = "user_1_media_embeddings"


@pytest.fixture
def library(monkeypatch, tmp_path):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    monkeypatch.setitem(routes.settings, "USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setitem(routes.settings, "RAG", {"vector_store_type": "chromadb"})
    monkeypatch.setitem(routes.settings, "EMBEDDING_CONFIG", {"chroma_client_settings": {"backend": "persistent"}})
    monkeypatch.setattr(routes, "_EXISTING_EMBEDDINGS_PAGE_SIZE", 2, raising=False)
    monkeypatch.setattr(jobs_worker, "invalidate_rag_caches", lambda *args, **kwargs: None)
    monkeypatch.setattr(media_embeddings._rag_cache, "invalidate_rag_caches", lambda *args, **kwargs: None)
    user = User(id=1, username="owner", is_active=True)
    app = FastAPI()
    app.include_router(routes.router, prefix="/api/v1")
    app.include_router(media_embeddings.router, prefix="/api/v1")
    app.include_router(reprocess.router, prefix="/api/v1/media")
    for route in app.routes:
        if getattr(route, "endpoint", None) in (media_embeddings.delete_embeddings, reprocess.reprocess_media_item):
            for dependency in route.dependencies:
                app.dependency_overrides[dependency.dependency] = lambda: None
    app.dependency_overrides[routes.get_request_user] = lambda: user
    manager = ChromaDBManager(user_id="1", user_embedding_config=jobs_worker._embedding_config_for_user())
    with managed_media_database(client_id="media-import-tests", db_path=jobs_worker.get_user_media_db_path("1")) as db:
        app.dependency_overrides[routes.get_media_db_for_user] = lambda: db
        mid, _, _ = db.add_media_with_keywords(
            title="Source", media_type="text", content="Authored source", keywords=["selected"], owner_user_id=1
        )
        with TestClient(app) as client:
            res = client.post(PREFIX, json={"name": "Destination", "dimensions": 2})
            assert res.status_code == 200, res.text  # nosec B101
            dest = res.json()["id"]
            try:
                yield client, manager, mid, dest
            finally:
                manager.close()


def import_existing(client, dest, **selection):
    return client.post(
        f"{PREFIX}/create_from_media",
        json={
            "store_name": "Destination",
            "update_existing_store_id": dest,
            "dimensions": 2,
            "use_existing_embeddings": True,
            **selection,
        },
    )


def store_worker_chunks(mid, count):
    root = f"import-{mid}"
    artifact = jobs_worker._artifact_dir("1", root, mid, root)
    jobs_worker._chunk_artifact_path(artifact).write_text(
        json.dumps([{"text": f"worker-{i}", "start": i, "end": i + 1} for i in range(count)])
    )
    jobs_worker._embedding_artifact_path(artifact).write_text(json.dumps([[i + 1.0, 0.25] for i in range(count)]))
    asyncio.run(
        jobs_worker._handle_storage_job(
            {"uuid": root},
            {},
            media_id=mid,
            user_id="1",
            embedding_model="supplied-model",
            embedding_provider="supplied-provider",
            root_uuid=root,
        )
    )


def rows(manager, name):
    data = manager.get_collection(name).get(include=["metadatas", "documents", "embeddings"])
    return {
        key: (document, metadata, vector.tolist())
        for key, document, metadata, vector in zip(
            data["ids"], data["documents"], data["metadatas"], data["embeddings"], strict=True
        )
    }


@pytest.mark.parametrize("use_keywords", [False, True])
def test_import_copies_each_current_and_legacy_row_with_aligned_values(library, use_keywords):
    client, manager, mid, dest = library
    store_worker_chunks(mid, 4)
    source = manager.get_collection(SOURCE)
    source.add(
        ids=["legacy", "other"],
        documents=["legacy-text", "other-text"],
        embeddings=[[1.0, 2.0], [2.0, 3.0]],
        metadatas=[{"media_id": mid, "origin": "historical"}, {"media_id": str(mid + 1)}],
    )
    expected = rows(manager, SOURCE)
    del expected["other"]
    assert expected[f"media_{mid}_chunk_0"][1]["media_id"] == str(mid)  # nosec B101
    selection = {"keywords": ["selected", "selected"]} if use_keywords else {"media_ids": [mid, mid]}
    response = import_existing(client, dest, **selection)
    assert response.status_code == 200, response.text  # nosec B101
    assert response.json()["upserted"] == len(expected)  # nosec B101
    assert rows(manager, dest) == expected  # nosec B101
    batch = client.get(f"{PREFIX}/{dest}/vectors/batches/{response.json()['batch_id']}").json()
    assert (batch["status"], batch["upserted"]) == ("completed", len(expected))  # nosec B101


@pytest.mark.parametrize("size", [4, 5])
@pytest.mark.parametrize("legacy", [True, False])
def test_import_streams_bounded_pages_without_retaining_previous_matrices(library, monkeypatch, size, legacy):
    client, manager, mid, dest = library
    store_worker_chunks(mid, size)
    if legacy:
        manager.get_collection(SOURCE).update(
            ids=[f"media_{mid}_chunk_{i}" for i in range(size)], metadatas=[{"media_id": mid}] * size
        )
    get, upsert = Collection.get, Collection.upsert
    reads, writes = [], []
    previous = None

    def check_read(self, *args, **kwargs):
        nonlocal previous
        if self.name == SOURCE and kwargs.get("where"):
            assert 0 < kwargs["limit"] <= 2  # nosec B101
            assert previous is None or previous() is None  # nosec B101
            data = get(self, *args, **kwargs)
            reads.append((kwargs["offset"], len(data["ids"])))
            if len(data["ids"]):
                previous = weakref.ref(data["embeddings"])
            return data
        return get(self, *args, **kwargs)

    def check_write(self, *args, **kwargs):
        if self.name == dest:
            writes.append(list(kwargs["ids"]))
        return upsert(self, *args, **kwargs)

    monkeypatch.setattr(Collection, "get", check_read)
    monkeypatch.setattr(Collection, "upsert", check_write)
    response = import_existing(client, dest, media_ids=[mid, mid])
    assert response.status_code == 200, response.text  # nosec B101
    assert response.json()["upserted"] == size  # nosec B101
    assert [r for r in reads if r[1]] == [(i, min(2, size - i)) for i in range(0, size, 2)]  # nosec B101
    assert [len(page) for page in writes] == [min(2, size - i) for i in range(0, size, 2)]  # nosec B101
    assert len({key for page in writes for key in page}) == size  # nosec B101


@pytest.mark.parametrize("failure", ["read", "write", "misaligned"])
def test_failed_page_reports_confirmed_progress_and_can_retry(library, monkeypatch, failure):
    client, manager, mid, dest = library
    store_worker_chunks(mid, 5)
    get, upsert = Collection.get, Collection.upsert

    def bad_read(self, *args, **kwargs):
        data = get(self, *args, **kwargs)
        if self.name == SOURCE and kwargs.get("offset") == 2 and len(data["ids"]):
            if failure == "read":
                raise RuntimeError("private storage diagnostic")
            if failure == "misaligned":
                data["documents"] = data["documents"][:-1]
        return data

    def bad_write(self, *args, **kwargs):
        if self.name == dest and f"media_{mid}_chunk_2" in kwargs["ids"] and failure == "write":
            raise RuntimeError("private storage diagnostic")
        return upsert(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Collection, "get", bad_read)
        patch.setattr(Collection, "upsert", bad_write)
        response = import_existing(client, dest, media_ids=[mid])
    assert response.status_code == 500, response.text  # nosec B101
    detail = response.json()["detail"]
    assert detail["store_id"] == dest and detail["upserted"] == 2  # nosec B101
    assert "private storage diagnostic" not in response.text  # nosec B101
    batch = client.get(f"{PREFIX}/{dest}/vectors/batches/{detail['batch_id']}").json()
    assert (batch["status"], batch["upserted"]) == ("failed", 2) and batch["error"]  # nosec B101
    assert len(rows(manager, dest)) == 2  # nosec B101
    retry = import_existing(client, dest, media_ids=[mid])
    assert retry.status_code == 200 and retry.json()["upserted"] == 5  # nosec B101
    assert rows(manager, dest) == rows(manager, SOURCE)  # nosec B101


def test_failed_progress_write_reports_acknowledged_vectors_and_allows_retry(library, monkeypatch):
    import sqlite3

    client, manager, mid, dest = library
    store_worker_chunks(mid, 5)
    update = routes._vector_store_batches_db.update_batch

    def fail_progress(batch_id, **fields):
        if fields.get("upserted") == 2 and "status" not in fields:
            raise sqlite3.OperationalError("private progress diagnostic")
        return update(batch_id, **fields)

    with monkeypatch.context() as patch:
        patch.setattr(routes._vector_store_batches_db, "update_batch", fail_progress)
        response = import_existing(client, dest, media_ids=[mid])
    assert response.status_code == 500  # nosec B101
    detail = response.json()["detail"]
    assert detail["upserted"] == 2 and len(rows(manager, dest)) == 2  # nosec B101
    batch = client.get(f"{PREFIX}/{dest}/vectors/batches/{detail['batch_id']}").json()
    assert (batch["status"], batch["upserted"]) == ("failed", 2)  # nosec B101
    assert import_existing(client, dest, media_ids=[mid]).json()["upserted"] == 5  # nosec B101
    assert rows(manager, dest) == rows(manager, SOURCE)  # nosec B101


def test_no_matching_vectors_completes_with_zero(library):
    client, manager, mid, dest = library
    store_worker_chunks(mid, 1)
    response = import_existing(client, dest, media_ids=[mid + 1])
    assert response.status_code == 200 and response.json()["upserted"] == 0  # nosec B101
    batch = client.get(f"{PREFIX}/{dest}/vectors/batches/{response.json()['batch_id']}").json()
    assert (batch["status"], batch["upserted"], batch["error"]) == ("completed", 0, None)  # nosec B101


def test_explicit_selection_includes_vectors_without_media_row_alongside_live_media(library):
    client, manager, mid, dest = library
    store_worker_chunks(mid, 1)
    manager.get_collection(SOURCE).add(
        ids=["archived-vector"],
        documents=["from earlier import"],
        embeddings=[[3.0, 4.0]],
        metadatas=[{"media_id": mid + 500}],
    )
    response = import_existing(client, dest, media_ids=[mid, mid + 500, mid])
    assert response.status_code == 200 and response.json()["upserted"] == 2  # nosec B101
    assert rows(manager, dest) == rows(manager, SOURCE)  # nosec B101


def test_missing_stub_collection_keeps_raw_and_strict_lookup_contracts(library, monkeypatch):
    from chromadb.errors import NotFoundError

    client, _, mid, dest = library
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "1")
    manager = ChromaDBManager(user_id="1", user_embedding_config=jobs_worker._embedding_config_for_user())
    with pytest.raises(KeyError):
        manager.client.get_collection(name=SOURCE)
    with pytest.raises(NotFoundError):
        manager.get_existing_collection_strict(SOURCE)
    response = import_existing(client, dest, media_ids=[mid])
    assert response.status_code == 200 and response.json()["upserted"] == 0  # nosec B101


@pytest.mark.parametrize("missing", [True, False])
def test_absent_source_and_storage_failure_have_distinct_batch_results(library, monkeypatch, missing):
    from chromadb.errors import InternalError

    client, manager, mid, dest = library
    if not missing:
        store_worker_chunks(mid, 1)

        def fail_read(*args, **kwargs):
            raise InternalError("private Chroma diagnostic")

        monkeypatch.setattr(Collection, "get", fail_read)
    response = import_existing(client, dest, media_ids=[mid])
    assert response.status_code == (200 if missing else 500), response.text  # nosec B101
    result = response.json() if missing else response.json()["detail"]
    batch = client.get(f"{PREFIX}/{dest}/vectors/batches/{result['batch_id']}").json()
    assert (batch["status"], batch["upserted"]) == ("completed" if missing else "failed", 0)  # nosec B101
    if missing:
        assert SOURCE not in [col.name for col in manager.client.list_collections()]  # nosec B101
    else:
        assert batch["error"] and "private Chroma diagnostic" not in response.text  # nosec B101


def test_concurrent_source_removal_does_not_shift_the_next_page(library, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from tldw_Server_API.app.core.RAG.rag_service.vector_stores.chromadb_adapter import ChromaDBAdapter

    client, manager, mid, dest = library
    store_worker_chunks(mid, 5)
    expected = rows(manager, SOURCE)
    copying, editing = Event(), Event()
    upsert = ChromaDBAdapter.upsert_vectors

    async def delayed_write(self, name, **kwargs):
        if name == dest and not copying.is_set():
            copying.set()
            assert await asyncio.to_thread(editing.wait, 5)  # nosec B101
        await upsert(self, name, **kwargs)

    async def remove_first_vector():
        editing.set()
        manager.get_collection(SOURCE).delete(ids=[f"media_{mid}_chunk_0"])

    monkeypatch.setattr(ChromaDBAdapter, "upsert_vectors", delayed_write)
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(import_existing, client, dest, media_ids=[mid])
        assert copying.wait(5)  # nosec B101
        client.portal.start_task_soon(remove_first_vector).result(timeout=10)
        response = result.result(timeout=10)
    assert response.status_code == 200 and response.json()["upserted"] == 5  # nosec B101
    assert rows(manager, dest) == expected  # nosec B101
    assert len(rows(manager, SOURCE)) == 4  # nosec B101


@pytest.fixture
def offline_vectors(monkeypatch):
    """Use one deterministic two-dimensional provider with real Chroma storage."""
    from tldw_Server_API.app.core.Embeddings import provider_runtime

    async def vectors(texts, *args, **kwargs):
        return [[0.5, 0.25] for _ in texts]

    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", vectors)


@pytest.mark.parametrize("operation", ["delete", "regenerate"])
def test_progress_remains_readable_while_a_media_delete_waits_for_the_copy(library, monkeypatch, operation, offline_vectors):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    client, manager, mid, dest = library
    store_worker_chunks(mid, 5)
    expected = rows(manager, SOURCE)
    paused, deleting, resume = Event(), Event(), Event()
    get = Collection.get
    config = embedding_service._user_embedding_config

    def pause_second_page(self, *args, **kwargs):
        if self.name == SOURCE and kwargs.get("offset") == 2 and not paused.is_set():
            paused.set()
            assert resume.wait(10)  # nosec B101
        return get(self, *args, **kwargs)

    def deletion_config():
        deleting.set()
        return config()

    publish_off_loop = embedding_service._publish_off_loop

    async def publishing(operation, **kwargs):
        deleting.set()
        await publish_off_loop(operation, **kwargs)

    monkeypatch.setattr(Collection, "get", pause_second_page)
    if operation == "delete":
        monkeypatch.setattr(embedding_service, "_user_embedding_config", deletion_config)
    else:
        # Reprocessing preserves the old rows until the real generation writer publishes.
        monkeypatch.setattr(embedding_service, "_publish_off_loop", publishing)
    with ThreadPoolExecutor(max_workers=3) as pool:
        copying = pool.submit(import_existing, client, dest, media_ids=[mid])
        try:
            assert paused.wait(5)  # nosec B101
            (batch,) = routes._vector_store_batches_db.list_batches("1", status="processing")
            if operation == "delete":
                removal = pool.submit(client.delete, f"/api/v1/media/{mid}/embeddings")
            else:
                removal = pool.submit(
                    client.post,
                    f"/api/v1/media/{mid}/reprocess",
                    json={
                        "perform_chunking": False,
                        "generate_embeddings": True,
                        "force_regenerate_embeddings": True,
                        "embedding_model": "local/supplied-model",
                        "embedding_provider": "huggingface",
                    },
                )
            assert deleting.wait(5)  # nosec B101
            progress = pool.submit(client.get, f"{PREFIX}/{dest}/vectors/batches/{batch['id']}").result(timeout=2)
            assert (progress.json()["status"], progress.json()["upserted"]) == ("processing", 2)  # nosec B101
            assert not removal.done()  # nosec B101
        finally:
            resume.set()
        assert copying.result(timeout=5).json()["upserted"] == 5  # nosec B101
        assert removal.result(timeout=5).status_code == 200  # nosec B101
    assert rows(manager, dest) == expected  # nosec B101
    if operation == "delete":
        assert manager.get_collection(SOURCE).count() == 0  # nosec B101
    else:
        replacement = rows(manager, SOURCE)
        assert list(replacement) == [f"media_{mid}_chunk_0"]  # nosec B101
        assert replacement != expected  # nosec B101


def test_new_destination_and_nullable_historical_documents(library):
    client, manager, mid, _ = library
    source = manager.get_or_create_collection(SOURCE)
    source.add(ids=["no-document"], embeddings=[[1.0, 2.0]], metadatas=[{"media_id": mid}])
    response = client.post(
        f"{PREFIX}/create_from_media",
        json={"store_name": "New store", "use_existing_embeddings": True, "media_ids": [mid], "dimensions": 2},
    )
    assert response.status_code == 200 and response.json()["upserted"] == 1  # nosec B101
    assert rows(manager, response.json()["store_id"]) == rows(manager, SOURCE)  # nosec B101


@pytest.fixture
def vector_database(pg_temp_db):
    """Use the isolated project fixture when pgvector is installed."""
    import psycopg

    with psycopg.connect(pg_temp_db["dsn"]) as conn:
        if not conn.execute("SELECT 1 FROM pg_available_extensions WHERE name = 'vector'").fetchone():
            pytest.skip("pgvector extension unavailable in the isolated PostgreSQL fixture")
    return pg_temp_db


@pytest.mark.pg_integration
def test_pgvector_destination_imports_from_the_workers_chroma_source(library, vector_database, monkeypatch):
    import psycopg

    client, manager, mid, _ = library
    store_worker_chunks(mid, 3)
    pg_config = {"vector_store_type": "pgvector", "pgvector": {"dsn": vector_database["dsn"]}}
    monkeypatch.setitem(routes.settings, "RAG", pg_config)
    dest = client.post(PREFIX, json={"name": "PG destination", "dimensions": 2}).json()["id"]
    # Keep the import connection identifiable even on drivers with a pooled fallback.
    app_name = "tldw-existing-embedding-import"
    pg_config["pgvector"]["dsn"] = psycopg.conninfo.make_conninfo(vector_database["dsn"], application_name=app_name)
    response = import_existing(client, dest, media_ids=[mid], dimensions=1536)
    assert response.status_code == 200 and response.json()["upserted"] == 3  # nosec B101
    with psycopg.connect(vector_database["dsn"]) as conn:
        active = conn.execute(
            "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() AND application_name = %s",
            (app_name,),
        ).fetchone()
    assert active == (0,)  # nosec B101
    pg_config["pgvector"]["dsn"] = vector_database["dsn"]
    records = client.get(f"{PREFIX}/{dest}/vectors").json()["data"]
    expected = rows(manager, SOURCE)
    assert {record["id"]: (record["content"], record["metadata"]) for record in records} == {  # nosec B101
        key: (doc, meta) for key, (doc, meta, vector) in expected.items()
    }
    with psycopg.connect(vector_database["dsn"]) as conn:
        table = psycopg.sql.Identifier(f"vs_u1_{dest}")
        stored = dict(conn.execute(psycopg.sql.SQL("SELECT id, embedding::real[] FROM {}").format(table)))
    assert stored == {key: vector for key, (_, _, vector) in expected.items()}  # nosec B101


@pytest.mark.parametrize("width", [3, 768, 1536])
def test_declared_width_survives_cold_native_chroma_reads_and_writes(library, width):
    client, manager, _, _ = library
    created = client.post(PREFIX, json={"name": f"width-{width}", "dimensions": width})
    assert created.status_code == 200, created.text
    store_id = created.json()["id"]
    vectors = f"{PREFIX}/{store_id}/vectors"
    query = f"{PREFIX}/{store_id}/query"
    record = {"id": "good", "values": [0.25] * width}
    wrong = {"id": "wrong", "values": [0.25] * (width - 1)}

    for populated in (False, True):
        routes._STORE_DIMENSIONS.pop(store_id, None)
        assert client.post(vectors, json={"records": [wrong]}).status_code == 400
        assert client.post(query, json={"vector": wrong["values"]}).status_code == 400
        assert manager.get_collection(store_id).count() == int(populated)
        result = client.post(vectors, json={"records": [record]})
        assert result.status_code == 200, result.text
    hits = client.post(query, json={"vector": record["values"], "top_k": 1})
    assert hits.status_code == 200, hits.text
    assert hits.json()["data"][0]["id"] == "good"


def test_conflicting_chroma_metadata_blocks_without_relabeling(library):
    client, manager, _, store_id = library
    collection = manager.get_collection(store_id)
    collection.upsert(ids=["old"], embeddings=[[1.0, 2.0, 3.0]], documents=["legacy"])
    routes._STORE_DIMENSIONS.pop(store_id, None)
    result = client.post(f"{PREFIX}/{store_id}/query", json={"vector": [1.0, 2.0, 3.0]})
    assert result.status_code == 409, result.text
    assert manager.get_collection(store_id).metadata["embedding_dimension"] == 2
    assert collection.get()["ids"] == ["old"]


def test_cold_text_query_on_real_store_returns_the_saved_record(library, offline_vectors):
    client, _, _, dest = library
    payload = {"records": [{"id": "saved", "values": [0.5, 0.25], "content": "source"}]}
    saved = client.post(f"{PREFIX}/{dest}/vectors", json=payload)
    assert saved.json()["upserted"] == 1
    routes._STORE_DIMENSIONS.pop(dest, None)
    result = client.post(f"{PREFIX}/{dest}/query", json={"query": "source", "top_k": 1})
    assert result.status_code == 200, result.text
    assert result.json()["data"][0]["id"] == "saved"


@pytest.mark.asyncio
@pytest.mark.pg_integration
async def test_postgres_width_survives_new_adapter_with_default_config(vector_database):
    from tldw_Server_API.app.core.RAG.rag_service.vector_stores.base import VectorStoreConfig, VectorStoreType
    from tldw_Server_API.app.core.RAG.rag_service.vector_stores.pgvector_adapter import PGVectorAdapter

    def adapter(width):
        return PGVectorAdapter(
            VectorStoreConfig(
                store_type=VectorStoreType.PGVECTOR,
                connection_params={"dsn": vector_database["dsn"]},
                embedding_dim=width,
                user_id="test",
            )
        )

    first = adapter(3)
    second = adapter(1536)
    try:
        await first.initialize()
        await first.create_collection("saved")
        await second.initialize()
        assert (await second.get_collection_stats("saved"))["dimension"] == 3
    finally:
        await first.close()
        await second.close()


@pytest.mark.parametrize("conflicting_rows", [False, True])
def test_copy_checks_durable_destination_width_before_first_write(library, conflicting_rows):
    client, manager, mid, _ = library
    store_worker_chunks(mid, 2)
    dest = client.post(PREFIX, json={"name": "Wide", "dimensions": 1536}).json()["id"]
    collection = manager.get_collection(dest)
    if conflicting_rows:
        collection.upsert(ids=["previous"], embeddings=[[1.0, 2.0]], documents=["legacy"])
    routes._STORE_DIMENSIONS.pop(dest, None)
    response = import_existing(client, dest, media_ids=[mid])
    assert response.status_code == (409 if conflicting_rows else 422), response.text
    detail = response.json()["detail"]
    assert detail["upserted"] == 0
    batch = client.get(f"{PREFIX}/{dest}/vectors/batches/{detail['batch_id']}").json()
    assert (batch["status"], batch["upserted"]) == ("failed", 0)
    assert collection.get()["ids"] == (["previous"] if conflicting_rows else [])
    assert manager.get_collection(dest).metadata["embedding_dimension"] == 1536


def test_copy_checks_every_vector_before_writing_the_page(library, monkeypatch):
    client, manager, mid, dest = library
    store_worker_chunks(mid, 4)
    get = Collection.get

    def damaged_page(self, *args, **kwargs):
        data = get(self, *args, **kwargs)
        if self.name == SOURCE and kwargs.get("offset") == 2 and data["ids"]:
            data["embeddings"][-1][0] = float("nan")
        return data

    monkeypatch.setattr(Collection, "get", damaged_page)
    response = import_existing(client, dest, media_ids=[mid])
    assert response.status_code == 500, response.text
    detail = response.json()["detail"]
    assert detail["upserted"] == 2
    batch = client.get(f"{PREFIX}/{dest}/vectors/batches/{detail['batch_id']}").json()
    assert (batch["status"], batch["upserted"]) == ("failed", 2)
    assert len(rows(manager, dest)) == 2


@pytest.mark.parametrize(("width", "status"), [(2.5, 409), (True, 409), ("2", 200), (2.0, 200)])
def test_cold_chroma_legacy_dimension_requires_an_exact_integer(library, width, status):
    """Legacy integral metadata works, but a lossy declaration cannot admit a first write."""
    client, manager, _, store_id = library
    collection = manager.get_collection(store_id)
    collection.modify(metadata={**collection.metadata, "embedding_dimension": width})
    routes._STORE_DIMENSIONS.pop(store_id, None)
    values = [1.0] if width is True else [1.0, 2.0]
    response = client.post(f"{PREFIX}/{store_id}/vectors", json={"records": [{"values": values}]})
    assert response.status_code == status, response.text
    assert collection.count() == int(status == 200)
    assert manager.get_collection(store_id).metadata["embedding_dimension"] == width
