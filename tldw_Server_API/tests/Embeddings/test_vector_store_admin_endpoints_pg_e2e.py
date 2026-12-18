"""Exercise index administration against the project pgvector fixture."""

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.main import app
from tldw_Server_API.tests.helpers import pgvector

# Embeddings/conftest.py has a skip-only pgvector_dsn fallback. Use the
# project fixture so this endpoint test runs when a real server is provided.
pgvector_dsn = pgvector.pgvector_dsn
pytestmark = [pytest.mark.pg_integration, pytest.mark.usefixtures("admin_user", "pgvector_dsn")]


def test_admin_endpoints_e2e_pg(auth_headers):
    client = TestClient(app, headers=auth_headers)
    root = "/api/v1/vector_stores"
    response = client.post(root, json={"name": "e2e_pg", "dimensions": 8})
    assert response.status_code == 200, response.text
    store = root + "/" + response.json()["id"]
    try:
        info = client.get(store + "/admin/index_info")
        assert info.status_code == 200 and info.json()["backend"] == "pgvector"
        rebuilt = client.post(
            store + "/admin/rebuild_index",
            json={"index_type": "hnsw", "metric": "cosine", "m": 16, "ef_construction": 200, "lists": 100},
        )
        assert rebuilt.status_code == 200, rebuilt.text
        reset = client.post(root + "/admin/hnsw_ef_search", json={"ef_search": 64})
        assert reset.status_code == 200, reset.text
        assert client.get(store + "/admin/index_info").json()["ef_search"] == 64
    finally:
        client.delete(store)
