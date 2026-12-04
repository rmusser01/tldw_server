"""Mounted standard RAG searches persist each authorized view off their event loop."""

import asyncio
import sqlite3
import threading
from contextlib import closing
from unittest.mock import patch

import pytest

from tldw_Server_API.app.core.RAG.rag_service import security_filters as sf
from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document
from tldw_Server_API.tests.RAG_NEW.integration.test_rag_agentic_api import client_with_agentic_overrides  # noqa: F401

pytestmark = pytest.mark.integration


@pytest.fixture
def mounted_client(client_with_agentic_overrides):  # noqa: F811
    return client_with_agentic_overrides


@pytest.mark.parametrize("count", [1, 50, 100])
def test_standard_search_audits_visible_page_in_one_worker(mounted_client, monkeypatch, tmp_path, count):
    from tldw_Server_API.app.api.v1.endpoints import rag_unified
    from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as pipeline

    path = tmp_path / "audit.db"
    phase_threads = []
    workers = []
    heartbeats = []
    statements = []

    class Retriever:
        def __init__(self, *args, **kwargs):
            pass

        async def retrieve(self, *args, **kwargs):
            return [
                Document(
                    id=str(i), content=f"Public guide number {i}", metadata={}, source=DataSource.MEDIA_DB, score=0.95
                )
                for i in range(count)
            ]

    class Protected(sf.SecurityFilters):
        def __init__(self):
            super().__init__(audit_db_path=str(path))
            phase_threads.append(threading.get_ident())
            loop = asyncio.get_running_loop()
            append = self.auditor.store.append

            def observe_page(rows):
                workers.append(threading.get_ident())
                ready = threading.Event()
                loop.call_soon_threadsafe(ready.set)
                heartbeats.append(ready.wait(timeout=1))
                return append(rows)

            self.auditor.store.append = observe_page

    native = sqlite3.connect

    def trace(database, *args, **kwargs):
        conn = native(database, *args, **kwargs)
        if str(database) == str(path):
            conn.set_trace_callback(lambda text: statements.append(text.split(None, 1)[0]))
        return conn

    monkeypatch.setattr(rag_unified, "MultiDatabaseRetriever", Retriever)
    monkeypatch.setattr(pipeline, "MultiDatabaseRetriever", Retriever)
    monkeypatch.setattr(pipeline, "SecurityFilter", Protected)
    with patch.object(sqlite3, "connect", trace):
        response = mounted_client.post(
            "/api/v1/rag/search",
            json={
                "query": "public guide",
                "strategy": "standard",
                "sources": ["media_db"],
                "search_mode": "fts",
                "top_k": count,
                "enable_generation": False,
                "expand_query": False,
                "enable_cache": False,
                "enable_reranking": False,
                "enable_security_filter": True,
            },
        )
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["documents"]) == count, body.get("errors")
    assert len(workers) == 1
    assert workers != phase_threads and heartbeats == [True]
    assert statements.count("COMMIT") == 1
    with closing(native(path)) as conn:
        assert set(conn.execute("SELECT user_id,action,resource FROM audit_log")) == {
            ("1", "view", str(i)) for i in range(count)
        }
