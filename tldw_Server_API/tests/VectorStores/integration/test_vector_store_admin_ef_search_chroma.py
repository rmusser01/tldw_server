"""Managed Chroma indexes cannot accept a pgvector session setting."""

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import vector_stores_openai as api
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.main import app

pytestmark = pytest.mark.integration
ROOT = "/api/v1/vector_stores"


@pytest.mark.parametrize("native", [False, True])
def test_admin_tuning_rejected_for_chroma(monkeypatch, admin_user, auth_headers, tmp_path, native):
    if native:
        pytest.importorskip("chromadb")
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "false" if native else "true")
    monkeypatch.setattr(DatabasePaths, "get_user_db_base_dir", staticmethod(lambda **kwargs: tmp_path))
    monkeypatch.setitem(api.settings, "RAG", {"vector_store_type": "chromadb"})
    monkeypatch.setitem(api.settings, "EMBEDDING_CONFIG", {"chroma_client_settings": {"backend": "persistent"}})
    client = TestClient(app, headers=auth_headers)
    create = client.post(ROOT, json={"name": "ef_search_chroma", "dimensions": 8})
    assert create.status_code == 200, create.text
    store = ROOT + "/" + create.json()["id"]
    try:
        if native:
            assert list(tmp_path.rglob("chroma.sqlite3"))
        response = client.post(ROOT + "/admin/hnsw_ef_search", json={"ef_search": 77})
        assert response.status_code == 400, response.text
        assert "pgvector" in response.json()["detail"]
        info = client.get(store + "/admin/index_info")
        assert info.status_code == 200, info.text
        assert info.json()["backend"] == "chroma"
        assert "ef_search" not in info.json()
    finally:
        client.delete(store)
