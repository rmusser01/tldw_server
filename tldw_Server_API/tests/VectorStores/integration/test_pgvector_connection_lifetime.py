"""Check driver cleanup against PostgreSQL without requiring the optional vector extension."""

import sys

import pytest

from tldw_Server_API.app.core.RAG.rag_service.vector_stores.base import VectorStoreConfig, VectorStoreType
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.pgvector_adapter import PGVectorAdapter


@pytest.mark.pg_integration
@pytest.mark.asyncio
@pytest.mark.parametrize("single", [False, True])
async def test_failed_pgvector_setup_releases_live_sessions(pg_temp_db, monkeypatch, single):
    psycopg = pytest.importorskip("psycopg")
    if single:
        monkeypatch.setitem(sys.modules, "psycopg_pool", None)
    else:
        pytest.importorskip("psycopg_pool")
    app_name = "tldw-vector-lifetime"
    dsn = psycopg.conninfo.make_conninfo(pg_temp_db["dsn"], application_name=app_name)
    adapter = PGVectorAdapter(VectorStoreConfig(VectorStoreType.PGVECTOR, {"dsn": dsn}, 2))
    execute = adapter._exec
    during_setup = []

    async with await psycopg.AsyncConnection.connect(pg_temp_db["dsn"], autocommit=True) as monitor:

        async def active_sessions():
            cursor = await monitor.execute(
                "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database() AND application_name = %s",
                (app_name,),
            )
            return (await cursor.fetchone())[0]

        async def fail_after_checkout(sql):
            await execute("SELECT 1")
            during_setup.append(await active_sessions())
            raise RuntimeError("simulated extension setup failure")

        monkeypatch.setattr(adapter, "_exec", fail_after_checkout)
        await adapter.initialize()
        assert during_setup and during_setup[0] > 0
        assert await active_sessions() == 0
