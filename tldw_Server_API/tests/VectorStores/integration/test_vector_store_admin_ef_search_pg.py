"""Independent vector store requests must apply tuning on the actual search connection."""

import asyncio
import sqlite3
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import vector_stores_openai as api
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.pgvector_adapter import PGVectorAdapter
from tldw_Server_API.app.main import app

pytest_plugins = ["tldw_Server_API.tests.helpers.pgvector"]
pytestmark = pytest.mark.pg_integration
ROOT = "/api/v1/vector_stores"
ADMIN = ROOT + "/admin/hnsw_ef_search"


@pytest.fixture
def pg_settings(pgvector_dsn, monkeypatch, tmp_path):
    # A shared metadata directory also catches a missing owner predicate.
    monkeypatch.setattr(DatabasePaths, "get_user_vector_store_dir", staticmethod(lambda owner: tmp_path))
    rag = {"vector_store_type": "pgvector", "pgvector": {"dsn": pgvector_dsn}}
    monkeypatch.setitem(api.settings, "RAG", rag)
    adapters = []
    construct = PGVectorAdapter.__init__

    def observe(self, config):
        construct(self, config)
        adapters.append(self)

    monkeypatch.setattr(PGVectorAdapter, "__init__", observe)
    yield rag, adapters
    for adapter in adapters:
        asyncio.run(adapter.close())


def test_admin_tuning_reaches_fresh_search_connection(pg_settings, monkeypatch, admin_user, auth_headers):
    import psycopg

    _, adapters = pg_settings
    execute = psycopg.Cursor.execute
    settings_by_connection = {}
    searches = []

    def observe(cursor, sql, *args, **kwargs):
        if isinstance(sql, str) and sql.startswith("SET hnsw.ef_search = "):
            settings_by_connection[cursor.connection] = sql
        if isinstance(sql, str) and " AS distance FROM " in sql:
            actual = cursor.connection.execute("SELECT current_setting('hnsw.ef_search')").fetchone()[0]
            searches.append((settings_by_connection[cursor.connection], int(actual)))
        return execute(cursor, sql, *args, **kwargs)

    monkeypatch.setattr(psycopg.Cursor, "execute", observe)
    client = TestClient(app, headers=auth_headers)
    created = client.post(ROOT, json={"name": "ef_search_pg", "dimensions": 8})
    assert created.status_code == 200, created.text
    store = ROOT + "/" + created.json()["id"]
    try:
        record = {"id": "a", "values": [0.1] * 8, "content": "document"}
        inserted = client.post(store + "/vectors", json={"records": [record]})
        assert inserted.status_code == 200, inserted.text
        for value in (96, 123, 64):
            saved = client.post(ADMIN, json={"ef_search": value})
            assert saved.status_code == 200 and saved.json()["ef_search"] == value
            writer = adapters[-1]
            info = client.get(store + "/admin/index_info")
            assert info.status_code == 200, info.text
            reader = adapters[-1]
            result = client.post(store + "/query", json={"vector": record["values"]})
            assert result.status_code == 200, result.text
            search = adapters[-1]
            assert len({id(writer), id(reader), id(search)}) == 3
            assert result.json()["data"][0]["id"] == "a"
            assert searches[-1] == (f"SET hnsw.ef_search = {value}", value)
            assert info.json()["ef_search"] == value
    finally:
        client.delete(store)


def test_tuning_isolated_by_owner_and_resolved_settings(pg_settings, admin_user, auth_headers):
    rag, adapters = pg_settings
    rag["pgvector"]["hnsw_ef_search"] = 80
    client = TestClient(app, headers=auth_headers)
    saved = client.post(ADMIN, json={"ef_search": 99})
    assert saved.status_code == 200, saved.text
    owner = adapters[-1].config.user_id

    def value(uid):
        fresh = asyncio.run(api._get_adapter_for_user(SimpleNamespace(id=uid), 12))
        return fresh._ef_search

    assert value(owner) == 99
    assert value("5000") == 80
    rag["pgvector"]["hnsw_ef_search"] = 65
    assert value(owner) == 65
    rag["pgvector"]["hnsw_ef_search"] = 80
    rag["collection_prefix"] = "other"
    assert value(owner) == 80
    rag.pop("collection_prefix")
    dsn = rag["pgvector"]["dsn"]
    rag["pgvector"]["dsn"] = "dbname=other"
    assert value(owner) == 80
    from psycopg.conninfo import make_conninfo

    rag["pgvector"]["dsn"] = make_conninfo(dsn, password=owner)
    assert value(owner) == 99
    rag["pgvector"]["dsn"] = dsn
    assert client.post(ADMIN, json={"ef_search": 1001}).status_code == 422
    assert value(owner) == 99
    assert client.post(ADMIN, json={"ef_search": 80}).status_code == 200
    assert value(owner) == 80

    assert api.vector_store_tuning.get_ef_search(adapters[-1].config) is None


def test_metadata_failure_does_not_report_success_or_change_previous_value(
    pg_settings, monkeypatch, admin_user, auth_headers
):
    _, adapters = pg_settings
    client = TestClient(app, headers=auth_headers)
    assert client.post(ADMIN, json={"ef_search": 88}).status_code == 200

    def unavailable(*args):
        raise sqlite3.OperationalError("private database path")

    for method in ("set_ef_search", "get_ef_search"):
        with monkeypatch.context() as patch:
            patch.setattr(api.vector_store_tuning, method, unavailable)
            response = client.post(ADMIN, json={"ef_search": 90})
            assert response.status_code == 503
            assert "private database path" not in response.text
    assert api.vector_store_tuning.get_ef_search(adapters[-1].config) == 88


def test_invalid_target_cannot_accept_an_override(pg_settings, admin_user, auth_headers):
    rag, _ = pg_settings
    rag["pgvector"]["dsn"] = "invalid_private_option=value"
    client = TestClient(app, headers=auth_headers)
    response = client.post(ADMIN, json={"ef_search": 99})
    assert response.status_code == 503
    assert "invalid_private_option" not in response.text
