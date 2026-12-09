from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.endpoints import chat_workflows as chat_workflows_mod
from tldw_Server_API.app.core.AuthNZ.permissions import (
    CHAT_WORKFLOWS_READ,
    CHAT_WORKFLOWS_RUN,
    CHAT_WORKFLOWS_WRITE,
)
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthContext, AuthPrincipal
from tldw_Server_API.app.core.Chat.native_fork_projection import _project_settings
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.ChatWorkflows_DB import ChatWorkflowsDatabase

pytestmark = pytest.mark.unit


def _make_principal(*, permissions: list[str]) -> AuthPrincipal:
    return AuthPrincipal(
        kind="user",
        user_id=1,
        api_key_id=None,
        subject=None,
        token_type="access",
        jti=None,
        roles=["user"],
        permissions=permissions,
        is_admin=False,
        org_ids=[],
        team_ids=[],
    )


def _build_app(
    wf_db: ChatWorkflowsDatabase,
    chacha_db: CharactersRAGDB,
) -> FastAPI:
    perms = [CHAT_WORKFLOWS_READ, CHAT_WORKFLOWS_WRITE, CHAT_WORKFLOWS_RUN]
    app = FastAPI()
    app.include_router(chat_workflows_mod.router)
    principal = _make_principal(permissions=perms)

    async def _fake_get_auth_principal(request: Request) -> AuthPrincipal:  # type: ignore[override]
        request.state.auth = AuthContext(
            principal=principal,
            ip="127.0.0.1",
            user_agent="pytest",
            request_id="req-h2-wf",
        )
        return principal

    async def _fake_get_user_context() -> dict[str, Any]:
        return {
            "user_id": "1",
            "tenant_id": "default",
            "client_id": "test-client",
            "is_admin": False,
            "permissions": list(perms),
        }

    async def _fake_get_db() -> ChatWorkflowsDatabase:
        return wf_db

    async def _fake_get_chacha_db() -> CharactersRAGDB:
        return chacha_db

    app.dependency_overrides[auth_deps.get_auth_principal] = _fake_get_auth_principal
    app.dependency_overrides[chat_workflows_mod._get_user_context] = _fake_get_user_context
    app.dependency_overrides[chat_workflows_mod._get_db] = _fake_get_db
    app.dependency_overrides[chat_workflows_mod._get_chacha_db] = _fake_get_chacha_db
    return app


def test_continue_chat_materializes_real_chachanotes_conversation_and_is_idempotent(tmp_path) -> None:
    wf_db = ChatWorkflowsDatabase(db_path=tmp_path / "chat_workflows.db", client_id="test-client")
    chacha_db = CharactersRAGDB(db_path=tmp_path / "ChaChaNotes.db", client_id="test-client")
    app = _build_app(wf_db, chacha_db)

    with TestClient(app) as client:
        tpl = client.post(
            "/api/v1/chat-workflows/templates",
            json={
                "title": "Research Intake",
                "description": "Gather research goals",
                "steps": [
                    {
                        "id": "goal",
                        "step_index": 0,
                        "label": "Goal",
                        "base_question": "What topic are you investigating?",
                        "question_mode": "stock",
                        "context_refs": [],
                    }
                ],
            },
        )
        assert tpl.status_code == 201, tpl.text
        run = client.post(
            "/api/v1/chat-workflows/runs",
            json={"template_id": tpl.json()["id"], "selected_context_refs": []},
        )
        assert run.status_code == 200, run.text
        run_id = run.json()["run_id"]

        ans = client.post(
            f"/api/v1/chat-workflows/runs/{run_id}/answer",
            json={"step_index": 0, "answer_text": "Evaluating local RAG indexing latency"},
        )
        assert ans.status_code == 200, ans.text
        assert ans.json()["status"] == "completed"

        first = client.post(f"/api/v1/chat-workflows/runs/{run_id}/continue-chat")
        assert first.status_code == 200, first.text
        conv_id = first.json()["conversation_id"]

        # Verify real conversation & materialized messages exist in ChaChaNotes DB
        conv = chacha_db.get_conversation_by_id(conv_id)
        assert conv is not None
        assert conv["source"] == "chat_workflow"
        messages = chacha_db.get_messages_for_conversation(conv_id)
        assert len(messages) == 2
        assert messages[0]["sender"] == "assistant"
        assert "What topic are you investigating?" in messages[0]["content"]
        assert messages[1]["sender"] == "user"
        assert "Evaluating local RAG indexing latency" in messages[1]["content"]

        # Calling continue-chat a second time is idempotent and does not duplicate messages
        second = client.post(f"/api/v1/chat-workflows/runs/{run_id}/continue-chat")
        assert second.status_code == 200
        assert second.json()["conversation_id"] == conv_id
        assert len(chacha_db.get_messages_for_conversation(conv_id)) == 2


def test_native_fork_projection_keeps_compaction_policy_and_clears_compaction_cache() -> None:
    projected = _project_settings(
        {
            "auxiliaryCompactionModel": "gpt-4o-mini",
            "compactionBoundary": {
                "boundaryMessageId": "msg-5",
                "summaryText": "Earlier summary",
                "archivedCount": 5,
            },
            "summary": {
                "enabled": True,
                "thresholdMessages": 20,
                "auxiliaryModel": "gpt-4o-mini",
                "content": "Cached summary text",
                "boundaryMessageId": "msg-5",
                "archivedCount": 5,
            },
        },
        selected_ids={"msg-1", "msg-2"},
    )
    assert projected["auxiliaryCompactionModel"] == "gpt-4o-mini"
    assert "compactionBoundary" not in projected
    assert projected["summary"] == {
        "enabled": True,
        "thresholdMessages": 20,
        "auxiliaryModel": "gpt-4o-mini",
    }
