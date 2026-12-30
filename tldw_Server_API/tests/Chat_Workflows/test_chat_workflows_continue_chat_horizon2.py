from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.endpoints import character_messages, chat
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

    async def _fake_get_auth_principal(request: Request) -> AuthPrincipal:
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

    app.include_router(chat.router, prefix="/api/v1/chat")
    app.include_router(character_messages.router, prefix="/api/v1")
    app.dependency_overrides[chat.get_request_user] = lambda: SimpleNamespace(id=1)
    app.dependency_overrides[chat.get_chacha_db_for_user] = lambda: chacha_db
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

        metadata = client.get(f"/api/v1/chat/conversations/{conv_id}")
        assert metadata.status_code == 200, metadata.text
        assert metadata.json()["message_count"] == 2
        follow_up = client.post(
            f"/api/v1/chats/{conv_id}/messages",
            json={"role": "user", "content": "What next?", "parent_message_id": messages[-1]["id"]},
        )
        assert follow_up.status_code == 201, follow_up.text
        assert chacha_db.get_messages_for_conversation(conv_id)[-1]["content"] == "What next?"


def _create_run(
    db: ChatWorkflowsDatabase, *, owner: str = "1", status: str = "completed", answer: str = "Read more"
) -> str:
    """Create a one-question workflow with a persisted answer when complete."""
    run_id = db.create_run(
        tenant_id="default",
        user_id=owner,
        template_id=None,
        template_version=1,
        source_mode="saved_template",
        status=status,
        template_snapshot={"title": "Goals", "steps": [{"id": "goal", "base_question": "Your goal?"}]},
        selected_context_refs=[],
        resolved_context_snapshot=[],
    )
    if status == "completed":
        db.add_answer(
            run_id=run_id,
            step_id="goal",
            step_index=0,
            displayed_question="Your goal?",
            answer_text=answer,
            question_generation_meta={},
        )
    return run_id


def test_handoff_preserves_stored_answer_formatting(tmp_path) -> None:
    """A saved code block must still be a code block in the continued chat."""
    workflow = ChatWorkflowsDatabase(tmp_path / "workflow.db", client_id="web")
    chats = CharactersRAGDB(db_path=tmp_path / "chat.db", client_id="1")
    answer = "    if ready:\n        save()\n"
    run_id = _create_run(workflow, answer=answer)
    with TestClient(_build_app(workflow, chats)) as client:
        response = client.post(f"/api/v1/chat-workflows/runs/{run_id}/continue-chat")
        assert response.status_code == 200, response.text
    messages = chats.get_messages_for_conversation(response.json()["conversation_id"])
    assert messages[-1]["content"] == answer


def test_handoff_requires_completed_owned_run(tmp_path) -> None:
    workflow = ChatWorkflowsDatabase(tmp_path / "workflow.db", client_id="web")
    chats = CharactersRAGDB(db_path=tmp_path / "chat.db", client_id="1")
    with TestClient(_build_app(workflow, chats)) as client:
        for run_id, expected in (
            (_create_run(workflow, owner="2"), 404),
            (_create_run(workflow, status="active"), 400),
            (_create_run(workflow, status="canceled"), 400),
        ):
            assert client.post(f"/api/v1/chat-workflows/runs/{run_id}/continue-chat").status_code == expected
            assert workflow.list_events(run_id) == []
    assert chats.count_conversations_for_user("1") == 0


def test_handoff_recovers_after_chat_commit_and_workflow_rollback(tmp_path) -> None:
    workflow = ChatWorkflowsDatabase(tmp_path / "workflow.db", client_id="web")
    chats = CharactersRAGDB(db_path=tmp_path / "chat.db", client_id="1")
    run_id = _create_run(workflow)
    url = f"/api/v1/chat-workflows/runs/{run_id}/continue-chat"
    with workflow.transaction() as conn:
        conn.execute("""
            CREATE TEMP TRIGGER interrupt_handoff BEFORE INSERT ON chat_workflow_run_events
            BEGIN SELECT RAISE(ABORT, 'interrupted'); END
        """)
    with TestClient(_build_app(workflow, chats), raise_server_exceptions=False) as client:
        assert client.post(url).status_code == 500
    assert workflow.get_run(run_id)["free_chat_conversation_id"] is None
    orphan = chats.get_conversation_by_source_ref("chat_workflow", f"chat_workflow_run:{run_id}")
    assert orphan is not None
    workflow.close()
    reopened = ChatWorkflowsDatabase(tmp_path / "workflow.db", client_id="mobile")
    with TestClient(_build_app(reopened, chats)) as client:
        for _ in range(2):
            assert client.post(url).json() == {"conversation_id": orphan["id"]}
    assert reopened.get_run(run_id)["free_chat_conversation_id"] == orphan["id"]
    assert [json.loads(event["payload_json"]) for event in reopened.list_events(run_id)] == [
        {"conversation_id": orphan["id"]}
    ]
    assert chats.count_conversations_for_user("1") == 1
    assert chats.count_messages_for_conversation(orphan["id"]) == 2


def test_handoff_materializes_legacy_id_without_duplicating_event(tmp_path) -> None:
    workflow = ChatWorkflowsDatabase(tmp_path / "workflow.db", client_id="web")
    chats = CharactersRAGDB(db_path=tmp_path / "chat.db", client_id="1")
    run_id = _create_run(workflow)
    old_id = "c165c625-4f2d-4af6-a034-2d86307a3596"
    workflow.update_run(run_id, free_chat_conversation_id=old_id)
    workflow.append_event(run_id, "continued_to_free_chat", {"conversation_id": old_id})
    with TestClient(_build_app(workflow, chats)) as client:
        response = client.post(f"/api/v1/chat-workflows/runs/{run_id}/continue-chat")
        assert response.json() == {"conversation_id": old_id}
    assert chats.count_messages_for_conversation(old_id) == 2
    assert len(workflow.list_events(run_id)) == 1


def test_handoff_does_not_reuse_another_runs_chat(tmp_path) -> None:
    workflow = ChatWorkflowsDatabase(tmp_path / "workflow.db", client_id="web")
    chats = CharactersRAGDB(db_path=tmp_path / "chat.db", client_id="1")
    original = _create_run(workflow, answer="Study French")
    restored = _create_run(workflow, answer="Study Italian")
    url = f"/api/v1/chat-workflows/runs/{restored}/continue-chat"
    with TestClient(_build_app(workflow, chats)) as client:
        first = client.post(f"/api/v1/chat-workflows/runs/{original}/continue-chat").json()["conversation_id"]
        workflow.update_run(restored, free_chat_conversation_id=first)
        workflow.append_event(restored, "continued_to_free_chat", {"conversation_id": first})
        second = client.post(url).json()["conversation_id"]
        assert second != first
        assert client.post(url).json() == {"conversation_id": second}
    assert chats.get_messages_for_conversation(first)[-1]["content"] == "Study French"
    assert chats.get_messages_for_conversation(second)[-1]["content"] == "Study Italian"
    assert [json.loads(event["payload_json"]) for event in workflow.list_events(restored)] == [
        {"conversation_id": second}
    ]


def test_partial_transcript_rollback_leaves_no_chat(tmp_path, monkeypatch) -> None:
    workflow = ChatWorkflowsDatabase(tmp_path / "workflow.db", client_id="web")
    chats = CharactersRAGDB(db_path=tmp_path / "chat.db", client_id="1")
    run_id = _create_run(workflow)
    url = f"/api/v1/chat-workflows/runs/{run_id}/continue-chat"
    with TestClient(_build_app(workflow, chats), raise_server_exceptions=False) as client:
        with monkeypatch.context() as patch:
            patch.setattr(chats.message_store, "add_message_metadata", lambda *args, **kwargs: False)
            assert client.post(url).status_code == 500
        assert chats.count_conversations_for_user("1") == 0
        assert workflow.list_events(run_id) == []
        conv_id = client.post(url).json()["conversation_id"]
        assert chats.count_messages_for_conversation(conv_id) == 2


def test_concurrent_handoff_across_independent_connections(tmp_path, monkeypatch) -> None:
    workflows = [ChatWorkflowsDatabase(tmp_path / "workflow.db", client_id="web") for _ in range(2)]
    chats = [CharactersRAGDB(db_path=tmp_path / "chat.db", client_id="1") for _ in range(2)]
    run_id = _create_run(workflows[0])
    url = f"/api/v1/chat-workflows/runs/{run_id}/continue-chat"
    chat_workflows_mod.ensure_default_character(chats[0])
    ready = threading.Barrier(2, timeout=10)
    for workflow in workflows:
        list_answers = workflow.list_answers

        def synchronize_answers(run_id_arg: str, _orig=list_answers):
            answers = _orig(run_id_arg)
            ready.wait()
            return answers

        monkeypatch.setattr(workflow, "list_answers", synchronize_answers)

    def handoff(index: int) -> str:
        with TestClient(_build_app(workflows[index], chats[index])) as client:
            response = client.post(url)
            assert response.status_code == 200, response.text
            return response.json()["conversation_id"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(handoff, range(2))
    assert first == second == workflows[0].get_run(run_id)["free_chat_conversation_id"]
    assert chats[0].count_conversations_for_user("1") == 1
    assert chats[0].count_messages_for_conversation(first) == 2
    assert [event["event_type"] for event in workflows[0].list_events(run_id)] == ["continued_to_free_chat"]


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
