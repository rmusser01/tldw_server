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
from tldw_Server_API.app.core.Chunking import chunker as chunker_mod
from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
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


@pytest.mark.parametrize("operation", ["delete", "regenerate"])
def test_progress_remains_readable_while_a_media_delete_waits_for_the_copy(library, monkeypatch, operation):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from tldw_Server_API.app.core.Embeddings import provider_runtime

    client, manager, mid, dest = library
    store_worker_chunks(mid, 5)
    expected = rows(manager, SOURCE)
    paused, deleting, resume = Event(), Event(), Event()
    get = Collection.get
    config = media_embeddings._media_embeddings._user_embedding_config

    def pause_second_page(self, *args, **kwargs):
        if self.name == SOURCE and kwargs.get("offset") == 2 and not paused.is_set():
            paused.set()
            assert resume.wait(10)  # nosec B101
        return get(self, *args, **kwargs)

    def deletion_config():
        deleting.set()
        return config()

    async def embed(texts, **kwargs):
        deleting.set()
        return [[4.0, 5.0] for _ in texts]

    monkeypatch.setattr(Collection, "get", pause_second_page)
    if operation == "delete":
        monkeypatch.setattr(media_embeddings._media_embeddings, "_user_embedding_config", deletion_config)
    else:
        # Regeneration publishes a replacement under the storage lock after inference.
        monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", embed)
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
        published = rows(manager, SOURCE)
        assert list(published) == [f"media_{mid}_chunk_0"]  # nosec B101
        (replacement,) = published.values()
        assert replacement[2] == [4.0, 5.0]  # nosec B101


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


@pytest.mark.pg_integration
def test_pgvector_destination_imports_from_the_workers_chroma_source(library, pg_temp_db, monkeypatch):
    import psycopg

    client, manager, mid, _ = library
    with psycopg.connect(pg_temp_db["dsn"]) as conn:
        if not conn.execute("SELECT 1 FROM pg_available_extensions WHERE name = 'vector'").fetchone():
            pytest.skip("pgvector extension unavailable in the isolated PostgreSQL fixture")
    store_worker_chunks(mid, 3)
    pg_config = {"vector_store_type": "pgvector", "pgvector": {"dsn": pg_temp_db["dsn"]}}
    monkeypatch.setitem(routes.settings, "RAG", pg_config)
    created = client.post(
        PREFIX, json={"name": "PG destination", "dimensions": 2, "metadata": {"topic": "books"}}
    ).json()
    dest = created["id"]
    routes._STORE_DIMENSIONS.pop(dest, None)
    patch = client.patch(f"{PREFIX}/{dest}", json={"name": "PG renamed", "metadata": {"tag": "current"}})
    assert patch.status_code == 200, patch.text  # nosec B101
    saved = client.get(f"{PREFIX}/{dest}").json()
    assert saved["dimensions"] == 2 and saved["created_at"] == created["created_at"]  # nosec B101
    assert saved["metadata"] == {**created["metadata"], "name": "PG renamed", "tag": "current"}  # nosec B101
    # Keep the import connection identifiable even on drivers with a pooled fallback.
    app_name = "tldw-existing-embedding-import"
    pg_config["pgvector"]["dsn"] = psycopg.conninfo.make_conninfo(pg_temp_db["dsn"], application_name=app_name)
    response = import_existing(client, dest, media_ids=[mid], dimensions=1536)
    assert response.status_code == 200 and response.json()["upserted"] == 3  # nosec B101
    with psycopg.connect(pg_temp_db["dsn"]) as conn:
        active = conn.execute(
            "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() AND application_name = %s",
            (app_name,),
        ).fetchone()
    assert active == (0,)  # nosec B101
    pg_config["pgvector"]["dsn"] = pg_temp_db["dsn"]
    records = client.get(f"{PREFIX}/{dest}/vectors").json()["data"]
    expected = rows(manager, SOURCE)
    assert {record["id"]: (record["content"], record["metadata"]) for record in records} == {  # nosec B101
        key: (doc, meta) for key, (doc, meta, vector) in expected.items()
    }
    with psycopg.connect(pg_temp_db["dsn"]) as conn:
        table = psycopg.sql.Identifier(f"vs_u1_{dest}")
        stored = dict(conn.execute(psycopg.sql.SQL("SELECT id, embedding::real[] FROM {}").format(table)))
    assert stored == {key: vector for key, (_, _, vector) in expected.items()}  # nosec B101


@pytest.fixture
def generated_media(library, monkeypatch):
    """Split a real media item over two embedding requests without contacting a provider."""
    client, manager, mid, dest = library
    chunks = [f"chunk-{i}" for i in range(65)]

    async def embed(texts, *_args):
        return [[1.0, 2.0] for _ in texts]

    monkeypatch.setattr(chunker_mod.Chunker, "chunk_text_generator", lambda *a, **kw: chunks)
    monkeypatch.setattr(routes, "_count_tokens", lambda text, model: 1)
    monkeypatch.setattr(routes, "_embed_texts", embed)
    monkeypatch.setitem(routes.settings, "ALLOWED_EMBEDDING_MODELS", ["permitted"])
    monkeypatch.setitem(routes.settings, "ALLOWED_EMBEDDING_PROVIDERS", [])
    monkeypatch.setitem(routes.settings, "EMBEDDING_MODEL_MAX_TOKENS", {"permitted": 100})
    payload = {"store_name": "Fresh", "dimensions": 2, "media_ids": [mid], "embedding_model": "permitted"}
    return client, manager, dest, chunks, payload


@pytest.mark.parametrize("reason", ["blank", "model", "provider", "oversized"])
def test_media_preflight_rejects_before_first_write_or_provider_call(generated_media, monkeypatch, reason):
    client, _, _, chunks, payload = generated_media
    calls = []

    async def embed(texts, *_args):
        calls.append(texts)
        return [[1.0, 2.0] for _ in texts]

    with monkeypatch.context() as patch:
        patch.setattr(routes, "_embed_texts", embed)
        if reason in {"provider", "model"}:
            key = "ALLOWED_EMBEDDING_PROVIDERS" if reason == "provider" else "ALLOWED_EMBEDDING_MODELS"
            patch.setitem(routes.settings, key, ["other"])
        else:
            target, attr, replacement = (
                (chunker_mod.Chunker, "chunk_text_generator", lambda *a, **kw: ["  "])
                if reason == "blank"
                else (routes, "_count_tokens", lambda text, model: 9000 if text == chunks[64] else 1)
            )
            patch.setattr(target, attr, replacement)
        response = client.post(f"{PREFIX}/create_from_media", json=payload)
    assert response.status_code == (403 if reason in {"provider", "model"} else 400), response.text  # nosec B101
    if reason == "oversized":
        assert response.json()["detail"]["details"] == [{"index": 64, "tokens": 9000}]  # nosec B101
    assert not calls  # nosec B101
    assert not routes._vector_store_batches_db.list_batches("1")  # nosec B101
    assert client.post(f"{PREFIX}/create_from_media", json=payload).json()["upserted"] == 65  # nosec B101


@pytest.mark.parametrize("refresh", [False, True])
@pytest.mark.parametrize("failure", ["write", "progress", "completion", "cancel", "provider"])
def test_failed_media_import_terminalizes_and_retries(generated_media, monkeypatch, refresh, failure):
    import sqlite3

    client, manager, dest, _, payload = generated_media
    if refresh:
        payload["update_existing_store_id"] = dest
        manager.get_collection(dest).add(
            ids=["unrelated"], embeddings=[[3.0, 4.0]], documents=["keep"], metadatas=[{"media_id": 999}]
        )
    upsert = Collection.upsert
    update = routes._vector_store_batches_db.update_batch
    embed = routes._embed_texts

    def fail_second_write(self, *args, **kwargs):
        if len(kwargs["ids"]) == 1:
            raise RuntimeError("private storage error")
        return upsert(self, *args, **kwargs)

    def fail_status(*args, **fields):
        if failure == "progress" or fields.get("status") == "completed":
            raise sqlite3.OperationalError("private ledger error")
        return update(*args, **fields)

    async def fail_second_slice(texts, *args):
        if len(texts) == 1:
            if failure == "provider":
                raise RuntimeError("private provider error")
            raise asyncio.CancelledError
        return await embed(texts, *args)

    with monkeypatch.context() as patch:
        if failure in {"provider", "cancel"}:
            patch.setattr(routes, "_embed_texts", fail_second_slice)
        if failure == "cancel":
            user = User(id=1, username="owner", is_active=True)
            db = client.app.dependency_overrides[routes.get_media_db_for_user]()
            with pytest.raises(asyncio.CancelledError):
                asyncio.run(routes.create_store_from_media(routes.CreateFromMediaRequest(**payload), user, db))
        else:
            if failure == "write":
                patch.setattr(Collection, "upsert", fail_second_write)
            elif failure in {"completion", "progress"}:
                patch.setattr(routes._vector_store_batches_db, "update_batch", fail_status)
            response = client.post(f"{PREFIX}/create_from_media", json=payload)
            assert response.status_code == 500 and "private" not in response.text  # nosec B101
    (batch,) = routes._vector_store_batches_db.list_batches("1")
    acknowledged = 65 if failure == "completion" else 64
    assert (batch["status"], batch["upserted"]) == ("failed", acknowledged)  # nosec B101
    assert batch["error"] and "private" not in batch["error"]  # nosec B101
    if failure != "cancel":
        detail = response.json()["detail"]
        assert detail["batch_id"] == batch["id"] and detail["upserted"] == acknowledged  # nosec B101
        assert detail["applied"] == batch["meta"]["applied"]  # nosec B101
    assert batch["meta"]["applied"] == (acknowledged if refresh else 0)  # nosec B101
    if refresh:
        assert rows(manager, dest)["unrelated"][0] == "keep"  # nosec B101
        assert len(rows(manager, dest)) == acknowledged + 1  # nosec B101
    else:
        assert batch["store_id"] not in {row["id"] for row in client.get(PREFIX).json()["data"]}  # nosec B101
    retry = client.post(f"{PREFIX}/create_from_media", json=payload)
    assert retry.status_code == 200 and retry.json()["upserted"] == 65, retry.text  # nosec B101
    assert len(rows(manager, retry.json()["store_id"])) == 65 + int(refresh)  # nosec B101


def test_copied_media_publication_failure_reverses_batch_completion(library, monkeypatch):
    client, _, mid, _ = library
    store_worker_chunks(mid, 1)
    payload = {"store_name": "Copy", "dimensions": 2, "media_ids": [mid], "use_existing_embeddings": True}

    def fail_publish(*args, **kwargs):
        raise RuntimeError("private publication error")

    with monkeypatch.context() as patch:
        patch.setattr(routes._catalog, "publish_store", fail_publish)
        response = client.post(f"{PREFIX}/create_from_media", json=payload)
    assert response.status_code == 503 and "private" not in response.text  # nosec B101
    (batch,) = routes._vector_store_batches_db.list_batches("1")
    assert (batch["status"], batch["upserted"], batch["meta"]["applied"]) == ("failed", 1, 0)  # nosec B101
    assert batch["store_id"] not in {row["id"] for row in client.get(PREFIX).json()["data"]}  # nosec B101
    assert client.post(f"{PREFIX}/create_from_media", json=payload).json()["upserted"] == 1  # nosec B101


@pytest.mark.parametrize("cancel_count", [1, 2])
def test_cancelled_copy_drains_one_in_flight_page_before_recording_failure(library, monkeypatch, cancel_count):
    from threading import Event

    client, manager, mid, dest = library
    store_worker_chunks(mid, 5)
    user = User(id=1, username="owner", is_active=True)
    db = client.app.dependency_overrides[routes.get_media_db_for_user]()
    payload = routes.CreateFromMediaRequest(
        store_name="Destination",
        media_ids=[mid],
        dimensions=2,
        update_existing_store_id=dest,
        use_existing_embeddings=True,
    )
    writing, resume = Event(), Event()
    upsert = Collection.upsert

    def pause_first_page(self, *args, **kwargs):
        if self.name == dest and not writing.is_set():
            writing.set()
            assert resume.wait(5)  # nosec B101
        return upsert(self, *args, **kwargs)

    async def cancel_copy():
        copying = asyncio.create_task(routes.create_store_from_media(payload, user, db))
        try:
            assert await asyncio.to_thread(writing.wait, 5)  # nosec B101
            for _ in range(cancel_count):
                copying.cancel()
                await asyncio.sleep(0)
            # A second cancellation must not let the ledger finalize while
            # Chroma still owns the first page.
            done, _ = await asyncio.wait({copying}, timeout=0.15)
            assert not done  # nosec B101
        finally:
            resume.set()
        with pytest.raises(asyncio.CancelledError):
            await copying

    monkeypatch.setattr(Collection, "upsert", pause_first_page)
    asyncio.run(cancel_copy())
    (batch,) = routes._vector_store_batches_db.list_batches("1")
    assert (batch["status"], batch["upserted"], batch["meta"]["applied"]) == ("failed", 2, 2)  # nosec B101
    assert len(rows(manager, dest)) == 2  # nosec B101


def test_import_stays_private_until_all_slices_are_acknowledged(generated_media, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    client, _, _, _, payload = generated_media
    embed = routes._embed_texts
    paused, resume = Event(), Event()

    async def pause_second_slice(texts, *args):
        if len(texts) == 1:
            paused.set()
            assert await asyncio.to_thread(resume.wait, 5)  # nosec B101
        return await embed(texts, *args)

    monkeypatch.setattr(routes, "_embed_texts", pause_second_slice)
    with ThreadPoolExecutor(max_workers=1) as pool:
        importing = pool.submit(client.post, f"{PREFIX}/create_from_media", json=payload)
        try:
            assert paused.wait(5)  # nosec B101
            (batch,) = routes._vector_store_batches_db.list_batches("1", status="processing")
            sid = batch["store_id"]
            assert batch["upserted"] == 64  # nosec B101
            assert sid not in {row["id"] for row in client.get(PREFIX).json()["data"]}  # nosec B101
            assert client.get(f"{PREFIX}/{sid}").status_code == 404  # nosec B101
            assert import_existing(client, sid, media_ids=payload["media_ids"]).status_code == 404  # nosec B101
        finally:
            resume.set()
        assert importing.result(timeout=5).json()["upserted"] == 65  # nosec B101
    assert client.get(f"{PREFIX}/{sid}").status_code == 200  # nosec B101


@pytest.mark.parametrize("copy_existing", [True, False])
def test_media_store_publishes_actual_width_for_duplication(generated_media, copy_existing):
    client, manager, _, chunks, payload = generated_media
    payload.pop("dimensions")
    if copy_existing:
        store_worker_chunks(payload["media_ids"][0], 3)
        payload["use_existing_embeddings"] = True

    imported = client.post(f"{PREFIX}/create_from_media", json=payload)
    assert imported.status_code == 200, imported.text
    sid = imported.json()["store_id"]
    expected = rows(manager, sid)
    assert len(expected) == (3 if copy_existing else len(chunks))
    assert {len(vector) for _, _, vector in expected.values()} == {2}
    cached = routes._STORE_DIMENSIONS.pop(sid)

    saved = client.get(f"{PREFIX}/{sid}").json()
    listed = next(item for item in client.get(PREFIX).json()["data"] if item["id"] == sid)
    duplicate = client.post(f"{PREFIX}/{sid}/duplicate", json={"new_name": "Replica"})
    assert duplicate.status_code == 200, duplicate.text
    assert rows(manager, duplicate.json()["destination_id"]) == expected
    for store in (saved, listed):
        assert cached == store["dimensions"] == store["metadata"]["embedding_dimension"] == 2


@pytest.mark.parametrize("phase", ["create", "read", "write", "progress", "complete"])
def test_generated_import_drains_pending_work_on_cancellation(generated_media, monkeypatch, phase):
    """A late worker must never overwrite the failed batch or lose a retained slice."""
    from threading import Event

    from tldw_Server_API.app.core.RAG.rag_service.vector_stores.chromadb_adapter import ChromaDBAdapter

    client, manager, dest, _, payload = generated_media
    refresh = phase in {"read", "progress", "write"}
    if refresh:
        payload["update_existing_store_id"] = dest
    db = client.app.dependency_overrides[routes.get_media_db_for_user]()
    user = User(id=1, username="owner", is_active=True)
    started, resume = Event(), Event()
    batches = routes._media_chunk_batches
    ledger = routes._vector_store_batches_db
    upsert = ChromaDBAdapter.upsert_vectors
    create, update = ledger.create_batch, ledger.update_batch

    def pause() -> None:
        started.set()
        if not resume.wait(5):
            pytest.fail("cancelled import never released its worker")

    def read_page(*args, **kwargs):
        pause()
        yield from batches(*args, **kwargs)

    def write_ledger(*args, **fields):
        if phase == "create":
            pause()
            return create(*args, **fields)
        if (phase == "progress" and "status" not in fields) or (
            phase == "complete" and fields.get("status") == "completed"
        ):
            pause()
        return update(*args, **fields)

    async def write_vectors(*args, **kwargs):
        await upsert(*args, **kwargs)
        # An executor-backed provider may commit before returning its acknowledgement.
        await asyncio.to_thread(pause)

    async def cancel_import() -> None:
        task = asyncio.create_task(routes.create_store_from_media(routes.CreateFromMediaRequest(**payload), user, db))
        try:
            if not await asyncio.to_thread(started.wait, 5):
                pytest.fail("import did not reach the expected worker")
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            done, _ = await asyncio.wait({task}, timeout=0.15)
        finally:
            resume.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not done  # nosec B101 - pytest assertion

    with monkeypatch.context() as patch:
        if phase == "read":
            patch.setattr(routes, "_media_chunk_batches", read_page)
        elif phase == "write":
            patch.setattr(ChromaDBAdapter, "upsert_vectors", write_vectors)
        else:
            patch.setattr(ledger, "create_batch" if phase == "create" else "update_batch", write_ledger)
        asyncio.run(cancel_import())

    (batch,) = ledger.list_batches("1")
    acknowledged = {"create": 0, "read": 0, "write": 64, "progress": 64, "complete": 65}[phase]
    assert (batch["status"], batch["upserted"]) == ("failed", acknowledged)  # nosec B101 - pytest assertion
    assert batch["meta"]["applied"] == (acknowledged if refresh else 0)  # nosec B101 - pytest assertion
    if refresh:
        assert len(rows(manager, dest)) == acknowledged  # nosec B101 - pytest assertion
    else:
        assert batch["store_id"] not in {row["id"] for row in client.get(PREFIX).json()["data"]}  # nosec B101 - pytest assertion
    retry = client.post(f"{PREFIX}/create_from_media", json=payload)
    assert retry.status_code == 200 and retry.json()["upserted"] == 65, retry.text  # nosec B101 - pytest assertion
