"""Mounted standard RAG searches persist each authorized view off their event loop."""

import asyncio
import sqlite3
import threading
from contextlib import closing

import pytest

from tldw_Server_API.app.core.RAG.rag_service import database_retrievers
from tldw_Server_API.app.core.RAG.rag_service import security_filters as sf
from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document
from tldw_Server_API.tests.RAG_NEW.integration.test_rag_agentic_api import client_with_agentic_overrides  # noqa: F401 -- Register the imported fixture for pytest discovery.

pytestmark = pytest.mark.integration


@pytest.fixture
def mounted_client(client_with_agentic_overrides):  # noqa: F811 -- pytest injects the imported fixture by name.
    return client_with_agentic_overrides


@pytest.fixture
def traced_audit_db(tmp_path, monkeypatch):
    path = tmp_path / "audit.db"
    statements = []
    native = sqlite3.connect

    def trace(database, *args, **kwargs):
        conn = native(database, *args, **kwargs)
        if str(database) == str(path):
            conn.set_trace_callback(lambda text: statements.append(text.split(None, 1)[0]))
        return conn

    monkeypatch.setattr(sqlite3, "connect", trace)
    return path, statements, native


@pytest.mark.parametrize("count", [1, 50, 100])
def test_standard_search_audits_visible_page_in_one_worker(mounted_client, monkeypatch, traced_audit_db, count):
    from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as pipeline

    path, statements, native = traced_audit_db
    phase_threads = []
    workers = []
    heartbeats = []

    async def retrieve_page(self, *args, **kwargs):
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

    monkeypatch.setattr(database_retrievers.MultiDatabaseRetriever, "retrieve", retrieve_page)
    monkeypatch.setattr(pipeline, "SecurityFilter", Protected)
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


def test_mounted_report_uses_claims_and_only_visible_matches(mounted_client, monkeypatch, tmp_path):
    """The public response and audit should both reflect the authenticated employee."""
    from tldw_Server_API.app.core.AuthNZ.permissions import MEDIA_READ
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
    from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as pipeline

    path = str(tmp_path / "policy.db")

    async def authenticated_employee():
        return User(id=1, username="reader", roles=["employee"], permissions=[MEDIA_READ])

    async def retrieve(self, *args, **kwargs):
        return [
            Document(id="eligible", content="contract for desk@example.org", metadata={}, score=0.91),
            Document(id="denied", content="restricted other@example.org", metadata={}, score=0.89),
        ]

    monkeypatch.setitem(mounted_client.app.dependency_overrides, get_request_user, authenticated_employee)
    monkeypatch.setattr(database_retrievers.MultiDatabaseRetriever, "retrieve", retrieve)
    monkeypatch.setattr(pipeline, "SecurityFilter", lambda: sf.SecurityFilters(audit_db_path=path))
    response = mounted_client.post(
        "/api/v1/rag/search",
        json={
            "query": "contact",
            "strategy": "standard",
            "sources": ["media_db"],
            "search_mode": "fts",
            "user_id": "777",
            "feedback_user_id": "777",
            "enable_generation": False,
            "expand_query": False,
            "enable_cache": True,
            "enable_reranking": False,
            "enable_security_filter": True,
            "sensitivity_level": "restricted",
            "detect_pii": True,
            "redact_pii": True,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert [d["id"] for d in body["documents"]] == ["eligible"]
    assert "desk@example.org" not in response.text and "other@example.org" not in response.text
    matches = body["security_report"]["pii_detected"]
    assert len(matches) == 1 and matches[0][0]["type"] == "email"
    rows = sf.SecurityFilters(audit_db_path=path).auditor.get_audit_trail()
    assert [(row["user_id"], row["resource"]) for row in rows] == [("1", "eligible")]
