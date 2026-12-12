"""Authenticated RAG routing must bind all per-user reads and writes to one owner."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import auth_deps, usage_quota_deps
from tldw_Server_API.app.api.v1.endpoints import rag_unified as routes
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.RAG.rag_service import analytics_system, database_retrievers, unified_pipeline
from tldw_Server_API.app.core.RAG.rag_service.pipeline.post_processing import finish_answer
from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

pytestmark = pytest.mark.integration


@pytest.fixture
def principal_client(monkeypatch, tmp_path):
    """Mount production routes with isolated request users and storage handles."""
    app = FastAPI()
    app.include_router(routes.router)
    identity = SimpleNamespace(user=User(id=71, username="first"))

    def principal():
        return AuthPrincipal(
            kind="user",
            user_id=identity.user.id_int or 42,
            subject=identity.user.username,
            permissions=["media.read"],
        )

    async def allowed(*args, **kwargs):
        return SimpleNamespace(allowed=True)

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("RAG_BATCH_DISABLE_CLUSTERING", "1")
    monkeypatch.setattr(DatabasePaths, "get_single_user_id", staticmethod(lambda: 42))
    monkeypatch.setattr(auth_deps, "enforce_rbac_rate_limit", allowed)
    monkeypatch.setattr(usage_quota_deps, "rag_queries_decision", allowed)
    monkeypatch.setenv("IMPLICIT_FEEDBACK_ENABLED", "true")
    monkeypatch.setattr(analytics_system, "AnalyticsStore", lambda *_: None)
    app.dependency_overrides[routes.get_request_user] = lambda: identity.user
    app.dependency_overrides[routes.get_auth_principal] = principal
    app.dependency_overrides[routes.check_rate_limit] = lambda: None
    app.dependency_overrides[routes.get_media_db_for_user] = lambda: SimpleNamespace(db_path=None)
    app.dependency_overrides[routes.get_chacha_db_for_user] = lambda: None
    app.dependency_overrides[routes.get_prompts_db_for_user] = lambda: None
    app.dependency_overrides[routes.get_collections_db_for_user] = lambda: None
    with TestClient(app) as client:
        yield client, identity


@pytest.fixture
def observed_scopes(monkeypatch):
    """Run real retrieval initialization and personalization against local spies."""
    seen = SimpleNamespace(vectors=[], boosts=[], scopes=[], paths=[])

    def vector_adapter(settings, user_id):
        seen.vectors.append(user_id)
        return object()

    class Store:
        def __init__(self, user_id):
            self.owner = user_id

        def boost_documents(self, documents, *, corpus):
            seen.boosts.append(self.owner)
            return documents

    async def inspect_run(rcfg):
        plan = rcfg.runtime.retrieval_plan
        seen.paths.append(rcfg.runtime.kanban_db_path)
        seen.scopes.append((rcfg.scope.user_id, rcfg.scope.feedback_user_id, plan.collection_names["media_db"]))
        database_retrievers.MediaDBRetriever(None, media_db=rcfg.runtime.media_db, user_id=rcfg.scope.user_id)
        result = unified_pipeline.UnifiedSearchResult(
            query=rcfg.request.query,
            documents=[Document(id="d", source=DataSource.MEDIA_DB, content="sample", metadata={})],
        )
        state = SimpleNamespace(
            query=result.query,
            result=result,
            start_time=time.time(),
            apply_workspace_filtering_to_result=lambda: None,
        )
        await finish_answer(rcfg, state)
        return result

    monkeypatch.setattr(database_retrievers, "create_from_settings_for_user", vector_adapter)
    monkeypatch.setattr(unified_pipeline, "UserPersonalizationStore", Store)
    monkeypatch.setattr(unified_pipeline, "run_rag_pipeline", inspect_run)
    return seen


@pytest.mark.parametrize("operation", ["search", "batch"])
def test_authenticated_search_and_batch_bind_storage_vectors_and_feedback(
    principal_client, observed_scopes, operation, tmp_path,
):
    client, identity = principal_client
    query = {"query": "alpha"} if operation == "search" else {"queries": ["alpha", "beta"]}
    payload = {
        **query, "user_id": "99", "feedback_user_id": "98", "enable_generation": False,
        "collect_feedback": True, "apply_feedback_boost": True, "search_mode": "vector",
    }
    for user_id in (71, 92, "single_user"):
        identity.user = User(id=user_id, username=f"reader-{user_id}")
        response = client.post(f"/api/v1/rag/{operation}", json=payload)
        assert response.status_code == 200, response.text
    owners = [uid for uid in ("71", "92", "42") for _ in range(1 if operation == "search" else 2)]
    assert observed_scopes.vectors == owners
    assert observed_scopes.boosts == owners
    assert observed_scopes.paths == [str(tmp_path / uid / DatabasePaths.KANBAN_DB_NAME) for uid in owners]
    assert observed_scopes.scopes == [(uid, uid, f"user_{uid}_media_embeddings") for uid in owners]


def test_implicit_feedback_writes_only_the_authenticated_owners_file(principal_client, tmp_path):
    client, identity = principal_client
    for user_id in (71, 92, "single_user"):
        identity.user = User(id=user_id, username=f"reader-{user_id}")
        response = client.post(
            "/api/v1/rag/feedback/implicit",
            json={"event_type": "click", "user_id": "99", "doc_id": f"doc-{user_id}"},
        )
        assert response.status_code == 200, response.text
    events = {
        path.parent.name: [event["doc_id"] for event in json.loads(path.read_text())["event_log"]]
        for path in tmp_path.glob("*/rag_personalization.json")
    }
    assert events == {"71": ["doc-71"], "92": ["doc-92"], "42": ["doc-single_user"]}
