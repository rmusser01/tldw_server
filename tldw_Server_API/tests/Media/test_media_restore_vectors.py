"""A restore leaves durable work for normal, owner-authorized media indexing."""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.endpoints.media import item, reprocess
from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.DB_Management.DB_Manager import get_unprocessed_media, mark_media_as_processed
from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
from tldw_Server_API.app.core.Embeddings import media_embeddings, provider_runtime
from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager
from tldw_Server_API.app.core.RAG.rag_service.semantic_cache import SemanticCache, get_shared_cache

pytestmark = pytest.mark.integration


@pytest.fixture
def persistent_chroma(tmp_path, monkeypatch):
    """Use the persistent local SDK with isolated user collections and no network."""
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    monkeypatch.setitem(config.settings, "RAG", {"vector_store_type": "chromadb"})
    monkeypatch.setitem(config.settings, "EMBEDDING_CONFIG", {"chroma_client_settings": {"backend": "persistent"}})
    return media_embeddings._user_embedding_config()


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_hf_tokenizer_lookups")
@pytest.mark.parametrize("provider_failure", [False, True])
async def test_restore_reindexes_only_the_owner_once(tmp_path, monkeypatch, persistent_chroma, provider_failure):
    settings = persistent_chroma
    path = str(tmp_path / "media.db")

    def media_db():
        with managed_media_database(client_id="101", db_path=path) as db:
            yield db

    app = FastAPI()
    app.include_router(item.router, prefix="/api/v1/media")
    app.include_router(reprocess.router, prefix="/api/v1/media")
    app.dependency_overrides[item.get_media_db_for_user] = media_db
    # A username can match another owner's numeric ID.
    app.dependency_overrides[item.get_request_user] = lambda: SimpleNamespace(id=101, username="102")
    app.dependency_overrides[auth_deps.get_auth_principal] = lambda: AuthPrincipal(
        kind="user", user_id=101, permissions=["media.delete", "media.update"]
    )
    app.dependency_overrides[auth_deps.get_db_pool] = lambda: None

    with managed_media_database(client_id="101", db_path=path) as db:
        mid, _, _ = db.add_media_with_keywords(
            title="Restored document", media_type="document", content="Restored document", owner_user_id=101
        )
        mark_media_as_processed(db_instance=db, media_id=mid)

    for owner in ("101", "102"):
        with ChromaDBManager(owner, settings) as manager:
            manager.store_in_chroma(
                f"user_{owner}_media_embeddings",
                ["old", "other"],
                [[1.0, 0.0], [0.0, 1.0]],
                [f"media_{mid}_chunk_0", "media_99_chunk_0"],
                [{"media_id": str(mid)}, {"media_id": "99"}],
                "fixture",
            )

    def search(owner, media_id):
        with ChromaDBManager(owner, settings) as manager:
            collection = manager.get_collection(f"user_{owner}_media_embeddings")
            hits = collection.query(query_embeddings=[[1.0, 0.0]], n_results=2, where={"media_id": str(media_id)})
            return hits["documents"][0]

    calls = []

    async def embed(texts, *, metadata, **kwargs):
        calls.append(metadata["user_id"])
        if provider_failure:
            raise RuntimeError("provider unavailable")
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", embed)
    url = f"/api/v1/media/{mid}"
    with TestClient(app, raise_server_exceptions=not provider_failure) as client:
        assert search("101", mid) == ["old"]
        assert client.delete(url).status_code == 204
        assert search("101", mid) == []
        assert search("101", 99) == ["other"]
        assert search("102", mid) == ["old"]
        cache = get_shared_cache(SemanticCache, namespace="101", similarity_threshold=0.9, ttl=60, max_size=5)
        await cache.set("after deletion", [{"content": "stale"}])
        assert await cache.get("after deletion", use_semantic=False)
        restored = client.post(f"{url}/restore")
        assert restored.status_code == 200, restored.text
        assert restored.json()["processing"]["vector_processing_status"] == 0
        assert await cache.get("after deletion", use_semantic=False) is None
        await cache.set("after restore", [{"content": "current"}])
        assert client.post(f"{url}/restore").json()["processing"]["vector_processing_status"] == 0
        assert await cache.get("after restore", use_semantic=False)
        assert not calls
        with managed_media_database(client_id="101", db_path=path) as db:
            pending = get_unprocessed_media(db_instance=db)
        assert [row["id"] for row in pending] == [mid]
        for row in pending:
            result = client.post(
                f"/api/v1/media/{row['id']}/reprocess",
                json={
                    "perform_chunking": False,
                    "generate_embeddings": True,
                    "embedding_provider": "openai",
                    "embedding_model": "fixture",
                },
            )
            assert result.status_code == 200, result.text
        if provider_failure:
            assert search("101", mid) == []
            assert calls and set(calls) == {"101"}
            assert client.post(f"{url}/restore").json()["processing"]["vector_processing_status"] == -1
            return
        assert search("101", mid) == ["Restored document"]
        assert calls == ["101"]
        assert client.post(f"{url}/restore").json()["processing"]["vector_processing_status"] == 1
        with managed_media_database(client_id="101", db_path=path) as db:
            assert get_unprocessed_media(db_instance=db) == []
