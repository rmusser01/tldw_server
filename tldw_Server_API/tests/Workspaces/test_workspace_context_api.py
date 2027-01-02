"""Tests for the workspace context API contract."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_request_user
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import try_get_media_db_for_user
from tldw_Server_API.app.api.v1.endpoints import workspaces as workspaces_endpoint
from tldw_Server_API.app.api.v1.utils.workspaces_rate_limit_policy import WORKSPACES_READ_RATE_LIMIT
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Workspaces import vector_status


async def _allow_rate_limit() -> None:
    return None


async def _empty_service_capabilities(
    *,
    workspace_id: str,
    user_id: int | str | None,
) -> dict[str, Any]:
    _ = (workspace_id, user_id)
    return {}


@pytest.mark.integration
@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
@pytest.mark.parametrize("jobs", ["empty", "absent", "error", "active"])
def test_workspace_context_and_status_share_source_projection(
    request: pytest.FixtureRequest,
    backend: str,
    jobs: str,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = (
        request.getfixturevalue("postgres_db")
        if backend == "postgres"
        else CharactersRAGDB(db_path=str(tmp_path / "context.db"), client_id="user-1")
    )
    monkeypatch.setenv("WORKSPACE_VECTOR_INDEX_ENABLED", "true")

    async def unenriched(_principal, _workspace_id, _sources, projection, **_kwargs):
        return projection

    # Live evidence has its own tests. This one compares the shared projection.
    monkeypatch.setattr(vector_status, "enrich_vector_status", unenriched)
    db.workspace_store.upsert_workspace("ws-context", "Context Workspace")
    db.workspace_store.add_workspace_source(
        "ws-context",
        {
            "id": "src-context",
            "media_id": 42,
            "title": "Context source",
            "source_type": "pdf",
            "review_state": "needs_review",
        },
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Workspaces.service_capabilities.collect_workspace_service_capabilities",
        _empty_service_capabilities,
    )
    app = FastAPI()
    app.include_router(workspaces_endpoint.router, prefix="/api/v1/workspaces")
    app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id="user-1")
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    def list_jobs(**kwargs: Any) -> list[dict[str, Any]]:
        if jobs == "error":
            raise RuntimeError("Jobs unavailable")
        if jobs != "active":
            return []
        return [
            {"id": 1, "job_type": "media_ingest_item", "status": "processing",
             "payload": {"workspace_id": "ws-context", "media_id": 42}, "progress_percent": 52},
            {"id": 2, "job_type": "workspace_source_reindex", "status": "processing",
             "payload": {"workspace_id": "ws-context", "media_id": 42}},
        ]

    media = SimpleNamespace(
        get_media_status_by_id=lambda *args, **kwargs: {
            "id": 42, "has_content": True, "chunking_status": "completed", "vector_processing": 0,
        }
    )
    manager = None if jobs == "absent" else SimpleNamespace(list_jobs=list_jobs)
    app.dependency_overrides[try_get_media_db_for_user] = lambda: media
    app.dependency_overrides[workspaces_endpoint.try_get_workspace_job_manager] = lambda: manager
    app.dependency_overrides[WORKSPACES_READ_RATE_LIMIT] = _allow_rate_limit

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/api/v1/workspaces/ws-context/context")
        status = client.get("/api/v1/workspaces/ws-context/sources/status")

    assert response.status_code == 200, response.text
    source = response.json()["sources"]["items"][0]
    assert source["review_state"] == "needs_review"
    assert source["review_state_updated_at"]
    assert source["reviewed_at"] is None
    assert source["reviewed_by_user_id"] is None
    assert status.status_code == 200, status.text
    direct = status.json()["sources"][0]
    assert {key: source[key] for key in direct} == direct
    assert source["readiness"]["fts_ready"] and source["readiness"]["citation_ready"]
    assert not source["readiness"]["vector_ready"]
    assert not source["retry_eligible"]
    assert source["next_action"] == "ask_grounded_questions"
    assert source["vector_index"]["activity"] == ("unknown" if jobs in {"absent", "error"} else "idle")
    assert response.json()["sources"]["summary"] == status.json()["summary"]
    assert status.json()["summary"]["processing"] == int(jobs == "active")
    assert source["progress_percent"] == (52 if jobs == "active" else None)
    assert [job["id"] for job in response.json()["active_jobs"]] == ([1] if jobs == "active" else [])
