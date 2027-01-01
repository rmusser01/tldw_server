"""Owner configuration and the claims-specific model reach the embedding provider."""

from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.Claims_Extraction.claim_vector_reconciliation import reconcile_claim
from tldw_Server_API.app.core.Claims_Extraction.claims_embeddings import claim_embedding_id
from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
from tldw_Server_API.app.core.DB_Management.media_db.runtime import claim_vector_work
from tldw_Server_API.app.core.Embeddings import ChromaDB_Library
from tldw_Server_API.tests.DB_Management.test_claim_cluster_rebuild_snapshot import seed


def test_refresh_claim_embedding_wraps_config(monkeypatch, tmp_path):
    model = "huggingface:test-model"
    embedding_cfg = {"default_model_id": "other", "models": {model: {"provider": "huggingface"}}}
    monkeypatch.setitem(config.settings, "CLAIMS_EMBED", True)
    monkeypatch.setitem(config.settings, "CLAIMS_EMBED_MODEL_ID", model)
    monkeypatch.setitem(config.settings, "EMBEDDING_CONFIG", embedding_cfg)
    monkeypatch.setitem(config.settings, "USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    calls = []

    def fake_create_embeddings_batch(*, texts, user_app_config, model_id_override):
        calls.append((texts, user_app_config, model_id_override))
        return [[0.0, 1.0]]

    monkeypatch.setattr(ChromaDB_Library, "create_embeddings_batch", fake_create_embeddings_batch)
    with managed_media_database(client_id="42", db_path=str(tmp_path / "Media_DB_v2.db")) as db:
        media, claim = seed(db)
        updated = db.update_claim(claim, claim_text="new", reconcile_vectors=True)
        reconcile_claim(db, "42", updated["uuid"])
        assert claim_vector_work.pending_claims(db, "42") == []
    with ChromaDB_Library.ChromaDBManager("42", {"USER_DB_BASE_DIR": str(tmp_path)}) as manager:
        stored = manager.get_or_create_collection("claims_for_42").get(include=["documents"])
    assert stored["ids"] == [claim_embedding_id(media, 0, "new")]
    assert stored["documents"] == ["new"]
    assert calls == [(["new"], {"USER_DB_BASE_DIR": str(tmp_path), "embedding_config": embedding_cfg}, model)]
