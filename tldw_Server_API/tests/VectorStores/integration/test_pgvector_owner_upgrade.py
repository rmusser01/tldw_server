"""Exercise shared pgvector storage and the deployment SQL on isolated databases."""

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import vector_stores_openai as routes
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.base import VectorStoreConfig, VectorStoreType
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.pgvector_adapter import PGVectorAdapter

pytestmark = [pytest.mark.integration, pytest.mark.pg_integration]
UPGRADE = Path(__file__).resolve().parents[4] / "Docs/Deployment/Database/pgvector-owner-upgrade.sql"


@pytest.fixture
def legacy(pg_temp_db):
    import psycopg

    dsn = pg_temp_db["dsn"]
    with psycopg.connect(dsn, autocommit=True) as conn:
        if not conn.execute("SELECT 1 FROM pg_available_extensions WHERE name = 'vector'").fetchone():
            pytest.skip("pgvector unavailable on isolated PostgreSQL fixture")
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute("CREATE TABLE vs_old (id text PRIMARY KEY, content text, metadata jsonb, embedding vector(2))")
        conn.execute("""INSERT INTO vs_old VALUES ('id', 'old', '{}', '[1,0]')""")
        conn.execute("CREATE TABLE vs_u11_unknown AS TABLE vs_old")
        conn.execute("CREATE TABLE vs_u22_prior (LIKE vs_old INCLUDING ALL)")
        conn.execute("INSERT INTO vs_u22_prior TABLE vs_old")
        conn.execute("CREATE TEMP TABLE verified_pgvector_owners (source_name text, owner_id bigint, collection text)")
        yield conn, dsn


def _adapter(dsn, owner):
    return PGVectorAdapter(VectorStoreConfig(
        store_type=VectorStoreType.PGVECTOR, connection_params={"dsn": dsn}, user_id=owner, embedding_dim=2,
    ))


@pytest.mark.asyncio
async def test_verified_legacy_and_shared_collection_names(legacy):
    conn, dsn = legacy
    alice, bob = _adapter(dsn, "11"), _adapter(dsn, "22")
    try:
        await alice.initialize()
        await bob.initialize()
        assert await alice.list_collections() == await bob.list_collections() == []
        await alice.delete_collection("unknown")
        assert conn.execute("SELECT content FROM vs_u11_unknown").fetchone() == ("old",)
        conn.execute("INSERT INTO verified_pgvector_owners VALUES ('vs_old', 11, 'old'), ('vs_u22_prior', 22, 'prior')")
        conn.execute(UPGRADE.read_text())
        assert await alice.list_collections() == ["old"]
        assert await bob.list_collections() == ["prior"]
        assert (await alice.get_vector("old", "id"))["content"] == "old"
        assert (await bob.get_collection_stats("prior"))["count"] == 1
        for adapter, label in ((alice, "A"), (bob, "B")):
            await adapter.create_collection("shared")
            await adapter.upsert_vectors("shared", ["id"], [[1.0, 0.0]], [label], [{"label": label}])
        assert (await alice.search("shared", [1.0, 0.0]))[0].metadata == {"label": "A"}
        assert [r.content for r in await bob.multi_search(["shared*"], [1.0, 0.0])] == ["B"]
        await alice.delete_vectors("shared", ["id"])
        assert (await alice.get_collection_stats("shared"))["count"] == 0
        await alice.delete_collection("shared")
        await alice.delete_collection("prior")
        assert (await bob.get_vector("shared", "id"))["content"] == "B"
        assert sorted(await bob.list_collections()) == ["prior", "shared"]
    finally:
        await alice.close()
        await bob.close()


def test_conflicting_history_rolls_back_whole_upgrade(legacy):
    import psycopg

    conn, _ = legacy
    conn.execute("INSERT INTO verified_pgvector_owners VALUES ('vs_old', 11, 'old'), ('vs_old', 22, 'old')")
    with pytest.raises(psycopg.Error):
        conn.execute(UPGRADE.read_text())
    assert conn.execute("SELECT content FROM vs_old").fetchone() == ("old",)


def test_upgrade_never_overwrites_or_partially_renames(legacy):
    import psycopg

    conn, _ = legacy
    conn.execute("CREATE TABLE vo_u22_prior AS SELECT 'existing' AS content")
    conn.execute("INSERT INTO verified_pgvector_owners VALUES ('vs_old', 11, 'old'), ('vs_u22_prior', 22, 'prior')")
    with pytest.raises(psycopg.errors.DuplicateTable):
        conn.execute(UPGRADE.read_text())
    assert conn.execute("SELECT content FROM vs_old").fetchone() == ("old",)
    assert conn.execute("SELECT content FROM vo_u22_prior").fetchone() == ("existing",)


@pytest.fixture
def pgvector_api(legacy, monkeypatch, tmp_path):
    conn, dsn = legacy
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setitem(routes.settings, "USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setitem(routes.settings, "RAG", {"vector_store_type": "pgvector", "pgvector": {"dsn": dsn}})
    app = FastAPI()
    app.include_router(routes.router)
    current = {"user": User(id=11, username="first", is_active=True)}
    app.dependency_overrides[routes.get_request_user] = lambda: current["user"]
    return conn, app, current


def test_registry_names_do_not_prove_ownership(pgvector_api):
    conn, app, current = pgvector_api
    registry = routes._vector_store_meta_db
    registry.init_meta_db("11")
    registry.register_store("11", "unknown", "Unconfirmed")
    registry.register_store("11", "prior", "Stale")
    conn.execute("INSERT INTO verified_pgvector_owners VALUES ('vs_u22_prior', 22, 'prior')")
    conn.execute(UPGRADE.read_text())
    with TestClient(app) as client:
        assert client.get("/vector_stores").json()["data"] == []
        assert client.get("/vector_stores/prior").status_code == 404
        assert client.get("/vector_stores/unknown").status_code == 404
        current["user"] = User(id=22, username="second", is_active=True)
        assert [s["id"] for s in client.get("/vector_stores").json()["data"]] == ["prior"]
        assert client.get("/vector_stores/prior").json()["name"] == "prior"
        assert client.post("/vector_stores/prior/query", json={"vector": [1, 0]}).json()["data"][0]["content"] == "old"
        assert client.delete("/vector_stores/prior/vectors/id").status_code == 200
        current["user"] = User(id=11, username="first", is_active=True)
        assert client.get("/vector_stores/prior/vectors").status_code == 404
        assert client.get("/vector_stores/" + "a" * 64 + "/vectors").status_code == 404
        assert client.post("/vector_stores/prior/query", json={"vector": [1, 0]}).status_code == 404
        record = {"records": [{"id": "id", "values": [1, 0]}]}
        assert client.post("/vector_stores/prior/vectors", json=record).status_code == 404
        assert client.delete("/vector_stores/prior").status_code == 404
        assert registry.find_store_by_name("11", "Stale") is not None


def test_owners_can_have_distinct_dimensions_for_same_store_name(pgvector_api, monkeypatch):
    _, app, current = pgvector_api
    saved_dims = dict(routes._STORE_DIMENSIONS)
    routes._STORE_DIMENSIONS.clear()
    monkeypatch.setattr(routes, "_vs_id", lambda: "shared")
    record = {"records": [{"id": "id", "values": [1, 0]}]}
    try:
        with TestClient(app) as client:
            assert client.post("/vector_stores", json={"name": "First", "dimensions": 2}).status_code == 200
            current["user"] = User(id=22, username="second", is_active=True)
            assert client.post("/vector_stores", json={"name": "Second", "dimensions": 3}).status_code == 200
            current["user"] = User(id=11, username="first", is_active=True)
            assert client.post("/vector_stores/shared/vectors", json=record).status_code == 200
            assert client.get("/vector_stores/shared").json()["dimensions"] == 2
    finally:
        routes._STORE_DIMENSIONS.clear()
        routes._STORE_DIMENSIONS.update(saved_dims)
