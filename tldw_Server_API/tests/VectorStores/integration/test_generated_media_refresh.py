"""Exercise generated media replacements through the public vector store endpoints."""

from uuid import uuid4

import pytest
from chromadb.api.models.Collection import Collection
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import vector_stores_openai as routes
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.media_vector_publication import MediaVectorConflict
from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.base import VectorStoreConfig, VectorStoreType
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.pgvector_adapter import PGVectorAdapter

pytestmark = pytest.mark.integration
PREFIX = "/api/v1/vector_stores"


@pytest.fixture
def store(tmp_path, monkeypatch):
    """Use native persistent Chroma with a small offline embedding provider."""
    config = {"USER_DB_BASE_DIR": str(tmp_path), "chroma_client_settings": {"backend": "persistent"}}
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setitem(routes.settings, "USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setitem(routes.settings, "RAG", {"vector_store_type": "chromadb"})
    monkeypatch.setitem(routes.settings, "EMBEDDING_CONFIG", config)
    contents = {7: "a b c d e f", 71: "other"}

    from types import SimpleNamespace

    def selection(_db, *, media_ids, **kwargs):
        rows = [{"id": mid, "title": "Title", "content": contents[mid]} for mid in dict.fromkeys(media_ids)]
        return SimpleNamespace(count=lambda: len(rows), pages=lambda: iter([rows]))

    monkeypatch.setattr(routes, "MediaImportSelection", selection)

    class Library:
        def get_media_by_id(self, mid, **kwargs):
            return {"id": mid, "title": "Title", "content": contents[mid]}

    async def embed(texts, *args, **kwargs):
        return [[1.0, float(len(text))] for text in texts]

    monkeypatch.setattr(routes, "create_embeddings_batch_async", embed)
    app = FastAPI()
    app.include_router(routes.router, prefix="/api/v1")
    app.dependency_overrides[routes.get_request_user] = lambda: User(id=1, username="owner", is_active=True)
    app.dependency_overrides[routes.get_media_db_for_user] = Library
    with TestClient(app) as client, ChromaDBManager("1", config) as manager:
        result = client.post(PREFIX, json={"name": "Selected", "dimensions": 2})
        assert result.status_code == 200, result.text  # nosec B101
        dest = result.json()["id"]
        yield client, dest, contents, manager


def refresh(client, dest, ids=(7,)):
    return client.post(
        f"{PREFIX}/create_from_media",
        json={
            "store_name": "Selected",
            "update_existing_store_id": dest,
            "dimensions": 2,
            "media_ids": ids,
            "chunk_size": 1,
            "chunk_overlap": 0,
        },
    )


def snapshot(manager, dest):
    data = manager.get_collection(dest).get(include=["metadatas", "documents", "embeddings"])
    return {
        key: (document, metadata, list(vector))
        for key, document, metadata, vector in zip(
            data["ids"], data["documents"], data["metadatas"], data["embeddings"], strict=True
        )
    }


def test_shorter_generation_replaces_only_selected_generated_chunks(store):
    client, dest, contents, manager = store
    assert refresh(client, dest, [7, 71]).json()["upserted"] == 7  # nosec B101
    manager.get_collection(dest).add(
        ids=["manual", "media_7_chunk_9", "legacy"],
        documents=["handwritten", "import", "archive"],
        embeddings=[[4.0, 5.0]] * 3,
        metadatas=[
            {"media_id": 7, "source": "media_db", "chunk_index": 6},
            {"media_id": 7, "chunk_index": 9},
            {"media_id": "7"},
        ],
    )
    contents.update({7: "now current", 71: ""})
    for _ in range(2):
        result = refresh(client, dest, [7, 71, 7])
        assert result.status_code == 200 and result.json()["upserted"] == 2, result.text  # nosec B101
    expected = {
        "media_7_chunk_0": "now",
        "media_7_chunk_1": "current",
        "media_71_chunk_0": "other",
        "manual": "handwritten",
        "media_7_chunk_9": "import",
        "legacy": "archive",
    }
    listed = client.get(f"{PREFIX}/{dest}/vectors")
    searched = client.post(f"{PREFIX}/{dest}/query", json={"vector": [1, 1], "top_k": 20})
    for response in (listed, searched):
        assert response.status_code == 200, response.text  # nosec B101
        assert {item["id"]: item["content"] for item in response.json()["data"]} == expected  # nosec B101
    contents[7] = ""
    assert refresh(client, dest).status_code == 400  # nosec B101
    assert {key: row[0] for key, row in snapshot(manager, dest).items()} == expected  # nosec B101


@pytest.mark.parametrize("failure", ["provider", "delete", "undo"])
def test_failed_refresh_preserves_previous_generation_and_retry(store, monkeypatch, failure):
    from tldw_Server_API.app.core.DB_Management import media_vector_publication

    client, dest, contents, manager = store
    assert refresh(client, dest).json()["upserted"] == 6  # nosec B101
    manager.get_collection(dest).add(
        ids=["legacy"], documents=["keep"], embeddings=[[1, 1]], metadatas=[{"media_id": "7"}]
    )
    previous = snapshot(manager, dest)
    contents[7] = "short replacement"

    def unavailable(*args, **kwargs):
        raise OSError("private diagnostic")

    with monkeypatch.context() as patch:
        if failure == "provider":
            contents[7] = "new " * 64 + "last"

            async def fail_late(texts, *args, **kwargs):
                if "last" in texts:
                    unavailable()
                return [[3.0, 4.0]] * len(texts)

            patch.setattr(routes, "create_embeddings_batch_async", fail_late)
        else:
            delete = Collection.delete
            failed = False

            def interrupt_after_delete(self, *args, **kwargs):
                nonlocal failed
                delete(self, *args, **kwargs)
                if not failed:
                    failed = True
                    unavailable()

            patch.setattr(Collection, "delete", interrupt_after_delete)
            if failure == "undo":
                patch.setattr(media_vector_publication, "_restore", unavailable)
        result = refresh(client, dest)
        assert result.status_code == 500 and "private diagnostic" not in result.text  # nosec B101
    assert snapshot(manager, dest) == previous  # nosec B101
    contents[7] = "short replacement"
    assert refresh(client, dest).json()["upserted"] == 2  # nosec B101
    assert set(snapshot(manager, dest)) == {"media_7_chunk_0", "media_7_chunk_1", "legacy"}  # nosec B101


def test_conflicting_manual_id_does_not_get_overwritten(store, monkeypatch):
    from tldw_Server_API.app.core.RAG.rag_service.vector_stores.chromadb_adapter import ChromaDBAdapter

    async def fail_cleanup(self):
        raise OSError("adapter cleanup unavailable")

    monkeypatch.setattr(ChromaDBAdapter, "close", fail_cleanup)
    client, dest, contents, manager = store
    manager.get_collection(dest).add(ids=["media_7_chunk_0"], documents=["keep"], embeddings=[[1, 1]])
    previous = snapshot(manager, dest)
    assert refresh(client, dest).status_code == 409  # nosec B101
    assert snapshot(manager, dest) == previous  # nosec B101


def test_failed_second_native_page_rolls_back_growth_and_retry_can_shrink(store, monkeypatch):
    client, dest, contents, manager = store
    assert refresh(client, dest).json()["upserted"] == 6  # nosec B101
    previous = snapshot(manager, dest)
    contents[7] = "repeat " * 128 + "final"
    upsert = Collection.upsert

    def interrupt(self, *args, **kwargs):
        if "final" in kwargs["documents"]:
            raise OSError("second write unavailable")
        return upsert(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Collection, "upsert", interrupt)
        assert refresh(client, dest).status_code == 500  # nosec B101
    assert snapshot(manager, dest) == previous  # nosec B101
    assert refresh(client, dest).json()["upserted"] == 129  # nosec B101
    contents[7] = "one"
    assert refresh(client, dest).json()["upserted"] == 1  # nosec B101
    assert set(snapshot(manager, dest)) == {"media_7_chunk_0"}  # nosec B101


@pytest.mark.asyncio
@pytest.mark.pg_integration
async def test_pg_refresh_is_transactional_and_selective(pg_temp_db):
    import psycopg
    from psycopg import sql

    pgvector_dsn = pg_temp_db["dsn"]
    config = VectorStoreConfig(
        store_type=VectorStoreType.PGVECTOR,
        connection_params={"dsn": pgvector_dsn},
        embedding_dim=2,
        user_id="1",
    )
    adapter = PGVectorAdapter(config)
    dest = "refresh_" + uuid4().hex
    # The transaction works on ordinary PostgreSQL as well. Use the native
    # vector type where installed and a float array on minimal test clusters.
    with psycopg.connect(pgvector_dsn) as conn:
        adapter._conn = conn
        native = conn.execute("SELECT 1 FROM pg_available_extensions WHERE name = 'vector'").fetchone()
        if native:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute(
            sql.SQL(
                "CREATE TEMP TABLE {} (id TEXT PRIMARY KEY, content TEXT CHECK (content != 'bad'), "
                "metadata JSONB, embedding {})"
            ).format(sql.Identifier(adapter._sanitize_collection(dest)), sql.SQL("vector(2)" if native else "float8[]"))
        )
        metadata = [{"source": "media_db", "media_id": 7, "chunk_index": i} for i in range(2)]
        ids = ["media_7_chunk_0", "media_7_chunk_1"]
        await adapter.upsert_vectors(
            dest,
            ids + ["manual", "legacy"],
            [[1.0, 1.0]] * 4,
            ["a", "b", "keep", "legacy-keep"],
            metadata + [{"media_id": 7}, {"media_id": "7"}],
        )
        with pytest.raises(psycopg.errors.CheckViolation):
            await adapter.replace_media_vectors(dest, ids, [[1.0, 2.0]] * 2, ["new", "bad"], metadata)
        rows = await adapter.list_vectors_paginated(dest, 10, 0)
        assert {row["content"] for row in rows["items"]} == {"a", "b", "keep", "legacy-keep"}  # nosec B101
        await adapter.replace_media_vectors(dest, ids[:1], [[1.0, 2.0]], ["new"], metadata[:1])
        rows = await adapter.list_vectors_paginated(dest, 10, 0)
        assert {row["content"] for row in rows["items"]} == {"new", "keep", "legacy-keep"}  # nosec B101
        await adapter.upsert_vectors(dest, [ids[1]], [[2.0, 2.0]], ["unrelated"], [{"note": "manual"}])
        with pytest.raises(MediaVectorConflict):
            await adapter.replace_media_vectors(dest, ids, [[1.0, 3.0]] * 2, ["r0", "r1"], metadata)
        rows = await adapter.list_vectors_paginated(dest, 10, 0)
        assert {row["content"] for row in rows["items"]} == {"new", "keep", "legacy-keep", "unrelated"}  # nosec B101
