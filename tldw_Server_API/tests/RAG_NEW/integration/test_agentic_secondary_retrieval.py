"""Secondary agentic reads follow the same scope as coarse retrieval."""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import auth_deps, usage_quota_deps
from tldw_Server_API.app.api.v1.endpoints import rag_unified as routes
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.RAG.rag_service import agentic_chunker as ac
from tldw_Server_API.app.core.RAG.rag_service import database_retrievers, generation
from tldw_Server_API.app.core.RAG.rag_service.request_resolution import ResolvedRAGRequest
from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

pytestmark = pytest.mark.integration


@pytest.fixture
def client(monkeypatch, tmp_path):
    app = FastAPI()
    app.include_router(routes.router)
    user = User(id=71, username="reader")
    principal = AuthPrincipal(kind="user", user_id=71, subject=user.username, permissions=["media.read"])

    async def allowed(*args, **kwargs):
        return SimpleNamespace(allowed=True)

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(auth_deps, "enforce_rbac_rate_limit", allowed)
    monkeypatch.setattr(usage_quota_deps, "rag_queries_decision", allowed)
    app.dependency_overrides[routes.get_request_user] = lambda: user
    app.dependency_overrides[routes.get_auth_principal] = lambda: principal
    app.dependency_overrides[routes.check_rate_limit] = lambda: None
    app.dependency_overrides[routes.get_media_db_for_user] = lambda: SimpleNamespace(db_path="media.db")
    app.dependency_overrides[routes.get_chacha_db_for_user] = lambda: SimpleNamespace(db_path="notes.db")
    app.dependency_overrides[routes.get_prompts_db_for_user] = lambda: None
    app.dependency_overrides[routes.get_collections_db_for_user] = lambda: None
    with TestClient(app) as mounted:
        yield mounted


@pytest.fixture
def reads(monkeypatch):
    observed = SimpleNamespace(coarse=[], fallback=[], retries=[])
    # Simulate a backend returning a chunk outside the allowlist along with an allowed match.
    secondary = [
        Document(id="7", content="Excluded text", metadata={"media_id": 29}),
        Document(id="chunk-seven", content="Selected text", metadata={"media_id": 7}),
    ]

    class Retriever:
        def __init__(self, *args, user_id, **kwargs):
            self.owner = user_id

        async def retrieve(self, query, **kwargs):
            if query == "evidence":
                return observed.coarse
            observed.retries.append((self.owner, query, kwargs))
            return secondary

    class Media:
        def __init__(self, *, user_id, **kwargs):
            self.owner = user_id

        async def retrieve(self, *, query, allowed_media_ids, **kwargs):
            observed.fallback.append((self.owner, query, allowed_media_ids))
            return secondary

    class Generator:
        def __init__(self, *args, **kwargs):
            pass

        async def generate(self, **kwargs):
            return {"answer": "The values are 101, 102, 103, and 104."}

    monkeypatch.setattr(ac, "MultiDatabaseRetriever", Retriever)
    monkeypatch.setattr(database_retrievers, "MediaDBRetriever", Media)
    monkeypatch.setattr(generation, "AnswerGenerator", Generator)
    return observed


@pytest.fixture(params=["direct", "http"])
def search(request, client):
    async def run(source, *, generate=False, ids=None, note_ids=None):
        payload = {
            "query": "evidence",
            "strategy": "agentic",
            "sources": [source],
            "search_mode": "fts",
            "include_media_ids": ids,
            "include_note_ids": note_ids,
            "enable_generation": generate,
            "enable_numeric_fidelity": generate,
            "numeric_fidelity_behavior": "retry",
        }
        if request.param == "http":
            response = client.post("/api/v1/rag/search", json=payload)
            assert response.status_code == 200, response.text
            return response.json()["documents"]
        resolved = ResolvedRAGRequest(
            query="evidence",
            strategy="agentic",
            payload=payload,
            index_namespace=None,
            rag_profile=None,
            user_id="71",
            feedback_user_id="71",
        )
        result = await ac.agentic_rag_pipeline(
            query="evidence",
            sources=["media_db"],
            resolved_request=resolved,
            enable_generation=generate,
            enable_numeric_fidelity=generate,
            numeric_fidelity_behavior="retry",
            media_db_path="media.db",
            notes_db_path="notes.db",
        )
        assert all(d.source.value == source for d in result.documents)
        return [{"content": d.content, "metadata": d.metadata} for d in result.documents]

    return run


@pytest.mark.asyncio
async def test_empty_notes_plan_never_opens_media(reads, search):
    assert await search("notes") == []
    assert not reads.fallback


@pytest.mark.asyncio
async def test_media_fallback_checks_parent_ids_before_assembling_provenance(reads, search):
    docs = await search("media_db", ids=[7])
    assert reads.fallback == [("71", "evidence", [7])]
    assert "Selected text" in docs[0]["content"]
    assert "Excluded" not in docs[0]["content"]
    assert [p["document_id"] for p in docs[0]["metadata"]["provenance"]] == ["chunk-seven"]


@pytest.mark.asyncio
async def test_empty_selection_cannot_broaden_to_all_media(reads, search):
    assert await search("media_db", ids=[]) == []
    assert not reads.fallback


@pytest.mark.asyncio
async def test_notes_numeric_retries_do_not_introduce_media(reads, search):
    reads.coarse = [
        Document(id="7", source=DataSource.MEDIA_DB, content="Unselected source", metadata={}),
        Document(id="note_m", source=DataSource.NOTES, content="Unselected note", metadata={"note_id": "m"}),
        Document(id="note_n", source=DataSource.NOTES, content="Notebook evidence", metadata={"note_id": "n"}),
    ]
    docs = await search("notes", generate=True, note_ids=["n"])
    assert not reads.retries
    assert not reads.fallback
    assert len(docs) == 1
    assert docs[0]["content"] == "Notebook evidence"
    assert docs[0]["metadata"]["provenance"][0]["document_id"] == "note_n"


@pytest.mark.asyncio
async def test_numeric_retries_preserve_query_plan_and_parent_ids(reads, search):
    reads.coarse = [Document(id="7", content="Original evidence", metadata={})]
    docs = await search("media_db", generate=True, ids=[7])
    assert len(reads.retries) == 3
    for owner, query, kwargs in reads.retries:
        assert owner == "71"
        assert query.startswith("evidence ")
        assert kwargs["sources"] == [DataSource.MEDIA_DB]
        assert kwargs["allowed_media_ids"] == [7]
        assert kwargs["search_mode"] == "fts"
    assert [d["content"] for d in docs[1:]] == ["Selected text"]
