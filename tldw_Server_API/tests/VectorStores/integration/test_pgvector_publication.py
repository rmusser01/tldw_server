"""Verify actual PostgreSQL copy contents without depending on driver-specific codecs."""

from types import SimpleNamespace

import pytest

from tldw_Server_API.app.api.v1.API_Deps import auth_deps, vector_store_deps
from tldw_Server_API.app.api.v1.endpoints import vector_stores_openai as api
from tldw_Server_API.app.core.Embeddings import vector_store_meta_db as meta
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.base import VectorStoreConfig, VectorStoreType
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.pgvector_adapter import PGVectorAdapter


@pytest.mark.pg_integration
@pytest.mark.asyncio
async def test_duplicate_retains_pgvector_rows_and_width(pgvector_dsn, tmp_path, monkeypatch):
    """A real provider must return all vectors with their original IDs and contents."""
    adapter = PGVectorAdapter(
        VectorStoreConfig(
            store_type=VectorStoreType.PGVECTOR,
            connection_params={"dsn": pgvector_dsn},
            embedding_dim=8,
            user_id="publication",
        )
    )
    user = SimpleNamespace(id=7)
    monkeypatch.setattr(meta, "_db_path", lambda uid: tmp_path / f"{uid}.db")
    async def _get_adapter(*_args, **_kwargs):
        return adapter

    async def _noop_close():
        return None

    adapter.close = _noop_close
    monkeypatch.setattr(vector_store_deps, "get_adapter_for_user", _get_adapter)
    monkeypatch.setattr(auth_deps, "resolve_user_id_for_request", lambda *a, **k: "7")
    allocated = []
    await adapter.initialize()
    try:
        src = await api.create_vector_store(api.VectorStoreCreate(name="original", dimensions=8), user)
        allocated.append(src.id)
        ids = ["a", "b"]
        vectors = [[0.25] * 8, [0.5] * 8]
        await adapter.upsert_vectors(src.id, ids, vectors, ["one", "two"], [{"n": 1}, {"n": 2}])
        result = await api.duplicate_vector_store(src.id, api.DuplicateStoreRequest(new_name="copy"), user)
        dest = result["destination_id"]
        allocated.append(dest)
        assert result["upserted"] == result["estimated_total"] == 2
        assert (await api.get_vector_store(dest, user))["dimensions"] == 8
        rows = await adapter.list_vectors_with_embeddings_paginated(dest, limit=2, offset=0)
        assert rows["items"] == [
            {"id": "a", "content": "one", "metadata": {"n": 1}, "vector": vectors[0]},
            {"id": "b", "content": "two", "metadata": {"n": 2}, "vector": vectors[1]},
        ]
    finally:
        try:
            for sid in allocated:
                await adapter.delete_collection(sid)
        finally:
            await PGVectorAdapter.close(adapter)
