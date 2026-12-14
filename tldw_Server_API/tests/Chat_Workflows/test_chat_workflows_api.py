import json
import sqlite3
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from loguru import logger
from starlette.requests import Request

from tldw_Server_API.app.api.v1.API_Deps import auth_deps
from tldw_Server_API.app.api.v1.endpoints import chat_workflows as chat_workflows_mod
from tldw_Server_API.app.core.AuthNZ.permissions import (
    CHAT_WORKFLOWS_READ,
    CHAT_WORKFLOWS_RUN,
    CHAT_WORKFLOWS_WRITE,
)
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthContext, AuthPrincipal
from tldw_Server_API.app.core.Chat_Workflows.question_renderer import ChatWorkflowQuestionRenderer
from tldw_Server_API.app.core.Chat_Workflows.service import ChatWorkflowService
from tldw_Server_API.app.core.DB_Management.ChatWorkflows_DB import ChatWorkflowsDatabase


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
    db: ChatWorkflowsDatabase,
    *,
    principal_permissions: list[str],
    user_permissions: list[str],
) -> FastAPI:
    app = FastAPI()
    app.include_router(chat_workflows_mod.router)
    principal = _make_principal(permissions=principal_permissions)

    async def _fake_get_auth_principal(request: Request) -> AuthPrincipal:  # type: ignore[override]
        request.state.auth = AuthContext(
            principal=principal,
            ip=request.client.host if getattr(request, "client", None) else None,
            user_agent=request.headers.get("User-Agent"),
            request_id=request.headers.get("X-Request-ID"),
        )
        return principal

    async def _fake_get_user_context() -> dict[str, Any]:
        return {
            "user_id": "1",
            "tenant_id": "default",
            "client_id": "test-client",
            "is_admin": False,
            "permissions": list(user_permissions),
        }

    async def _fake_get_db() -> ChatWorkflowsDatabase:
        return db

    app.dependency_overrides[auth_deps.get_auth_principal] = _fake_get_auth_principal
    app.dependency_overrides[chat_workflows_mod._get_user_context] = _fake_get_user_context
    app.dependency_overrides[chat_workflows_mod._get_db] = _fake_get_db
    return app


@pytest.mark.asyncio
async def test_chat_workflow_run_can_complete_and_continue_to_chat(tmp_path):
    db = ChatWorkflowsDatabase(
        db_path=tmp_path / "chat_workflows.db",
        client_id="test-client",
    )
    app = _build_app(
        db,
        principal_permissions=[
            CHAT_WORKFLOWS_READ,
            CHAT_WORKFLOWS_WRITE,
            CHAT_WORKFLOWS_RUN,
        ],
        user_permissions=[
            CHAT_WORKFLOWS_READ,
            CHAT_WORKFLOWS_WRITE,
            CHAT_WORKFLOWS_RUN,
        ],
    )

    with TestClient(app) as client:
        template_resp = client.post(
            "/api/v1/chat-workflows/templates",
            json={
                "title": "Discovery",
                "description": "Collect context",
                "steps": [
                    {
                        "id": "goal",
                        "step_index": 0,
                        "label": "Goal",
                        "base_question": "What is your goal?",
                        "question_mode": "stock",
                        "context_refs": [],
                    }
                ],
            },
        )
        assert template_resp.status_code == 201, template_resp.text
        template_id = template_resp.json()["id"]

        run_resp = client.post(
            "/api/v1/chat-workflows/runs",
            json={"template_id": template_id, "selected_context_refs": []},
        )
        assert run_resp.status_code == 200, run_resp.text
        run_id = run_resp.json()["run_id"]
        assert db.get_run(run_id)["source_mode"] == "saved_template"

        answer_resp = client.post(
            f"/api/v1/chat-workflows/runs/{run_id}/answer",
            json={"step_index": 0, "answer_text": "Ship a feature"},
        )
        assert answer_resp.status_code == 200, answer_resp.text
        assert answer_resp.json()["status"] == "completed"

        continue_resp = client.post(f"/api/v1/chat-workflows/runs/{run_id}/continue-chat")
        assert continue_resp.status_code == 200, continue_resp.text
        assert continue_resp.json()["conversation_id"]


@pytest.mark.asyncio
async def test_chat_workflow_transcript_returns_structured_messages(tmp_path):
    db = ChatWorkflowsDatabase(
        db_path=tmp_path / "chat_workflows.db",
        client_id="test-client",
    )
    app = _build_app(
        db,
        principal_permissions=[
            CHAT_WORKFLOWS_READ,
            CHAT_WORKFLOWS_WRITE,
            CHAT_WORKFLOWS_RUN,
        ],
        user_permissions=[
            CHAT_WORKFLOWS_READ,
            CHAT_WORKFLOWS_WRITE,
            CHAT_WORKFLOWS_RUN,
        ],
    )

    with TestClient(app) as client:
        template_id = client.post(
            "/api/v1/chat-workflows/templates",
            json={
                "title": "Discovery",
                "steps": [
                    {
                        "id": "goal",
                        "step_index": 0,
                        "base_question": "What is your goal?",
                        "question_mode": "stock",
                        "context_refs": [],
                    }
                ],
            },
        ).json()["id"]
        run_id = client.post(
            "/api/v1/chat-workflows/runs",
            json={"template_id": template_id, "selected_context_refs": []},
        ).json()["run_id"]
        client.post(
            f"/api/v1/chat-workflows/runs/{run_id}/answer",
            json={"step_index": 0, "answer_text": "Ship a feature"},
        )

        transcript_resp = client.get(f"/api/v1/chat-workflows/runs/{run_id}/transcript")
        assert transcript_resp.status_code == 200, transcript_resp.text
        transcript_body = transcript_resp.json()
        assert transcript_body["run_id"] == run_id
        messages = transcript_body["messages"]
        assert messages[0]["role"] == "assistant"
        assert messages[1]["role"] == "user"


@pytest.mark.parametrize(
    ("mode", "reason"),
    [
        ("stock", None),
        ("llm_phrased", "renderer_unavailable"),
        ("llm_phrased", "renderer_error"),
    ],
)
def test_workflow_question_fallback_survives_answer_without_private_details(
    tmp_path, monkeypatch, mode: str, reason: str | None
) -> None:
    """Exercise the production service, saved render event, and public answer."""
    db = ChatWorkflowsDatabase(db_path=tmp_path / "workflow.db", client_id="test-client")
    perms = [CHAT_WORKFLOWS_READ, CHAT_WORKFLOWS_RUN]
    app = _build_app(db, principal_permissions=perms, user_permissions=perms)
    private = "synthetic-private-provider-detail"

    async def fail_render(self: ChatWorkflowQuestionRenderer, **kwargs: Any) -> None:
        raise sqlite3.OperationalError(f"Provider cache failed: {private}")

    if reason == "renderer_error":
        monkeypatch.setattr(ChatWorkflowQuestionRenderer, "render_question", fail_render)

    step = {
        "id": "goal",
        "step_index": 0,
        "base_question": "What is your goal?",
        "question_mode": mode,
        "phrasing_instructions": "Use plain language.",
    }
    logs: list[str] = []
    sink = logger.add(logs.append, format="{message}")
    try:
        with TestClient(app) as client:
            start = client.post(
                "/api/v1/chat-workflows/runs",
                json={
                    "question_renderer_model": "chosen-model",
                    "template_draft": {"title": "Goals", "steps": [step]},
                },
            ).raise_for_status()
            run_id = start.json()["run_id"]
            answer = client.post(
                f"/api/v1/chat-workflows/runs/{run_id}/answer",
                json={"step_index": 0, "answer_text": "Finish the report."},
            ).raise_for_status()
    finally:
        logger.remove(sink)

    assert start.json()["current_question"] == "What is your goal?"
    events = db.list_events(run_id)
    [render] = [json.loads(row["payload_json"]) for row in events if row["event_type"] == "question_rendered"]
    assert render["fallback_used"] is (reason is not None)
    meta = answer.json()["answers"][0]["question_generation_meta"]
    assert meta == render["question_generation_meta"]
    assert meta == json.loads(db.list_answers(run_id)[0]["question_generation_meta_json"])
    if reason is None:
        assert meta == {"mode": "stock"}
    else:
        assert meta["mode"] == "fallback"
        assert meta["model"] == "chosen-model"
        assert meta["reason"] == reason
    if reason == "renderer_error":
        assert "OperationalError" in "".join(logs)
    assert private not in start.text + answer.text + str(events) + "".join(logs)


@pytest.mark.asyncio
async def test_chat_workflow_cancel_marks_run_canceled(tmp_path):
    db = ChatWorkflowsDatabase(
        db_path=tmp_path / "chat_workflows.db",
        client_id="test-client",
    )
    app = _build_app(
        db,
        principal_permissions=[
            CHAT_WORKFLOWS_READ,
            CHAT_WORKFLOWS_WRITE,
            CHAT_WORKFLOWS_RUN,
        ],
        user_permissions=[
            CHAT_WORKFLOWS_READ,
            CHAT_WORKFLOWS_WRITE,
            CHAT_WORKFLOWS_RUN,
        ],
    )

    with TestClient(app) as client:
        template_id = client.post(
            "/api/v1/chat-workflows/templates",
            json={
                "title": "Discovery",
                "steps": [
                    {
                        "id": "goal",
                        "step_index": 0,
                        "base_question": "What is your goal?",
                        "question_mode": "stock",
                        "context_refs": [],
                    }
                ],
            },
        ).json()["id"]
        run_id = client.post(
            "/api/v1/chat-workflows/runs",
            json={"template_id": template_id, "selected_context_refs": []},
        ).json()["run_id"]

        cancel_resp = client.post(f"/api/v1/chat-workflows/runs/{run_id}/cancel")
        assert cancel_resp.status_code == 200, cancel_resp.text
        assert cancel_resp.json()["status"] == "canceled"


@pytest.mark.asyncio
async def test_chat_workflow_answer_is_idempotent_with_matching_key(tmp_path):
    db = ChatWorkflowsDatabase(
        db_path=tmp_path / "chat_workflows.db",
        client_id="test-client",
    )
    app = _build_app(
        db,
        principal_permissions=[
            CHAT_WORKFLOWS_READ,
            CHAT_WORKFLOWS_WRITE,
            CHAT_WORKFLOWS_RUN,
        ],
        user_permissions=[
            CHAT_WORKFLOWS_READ,
            CHAT_WORKFLOWS_WRITE,
            CHAT_WORKFLOWS_RUN,
        ],
    )

    with TestClient(app) as client:
        template_id = client.post(
            "/api/v1/chat-workflows/templates",
            json={
                "title": "Discovery",
                "steps": [
                    {
                        "id": "goal",
                        "step_index": 0,
                        "base_question": "What is your goal?",
                        "question_mode": "stock",
                        "context_refs": [],
                    }
                ],
            },
        ).json()["id"]
        run_id = client.post(
            "/api/v1/chat-workflows/runs",
            json={"template_id": template_id, "selected_context_refs": []},
        ).json()["run_id"]

        first_resp = client.post(
            f"/api/v1/chat-workflows/runs/{run_id}/answer",
            json={
                "step_index": 0,
                "answer_text": "Ship a feature",
                "idempotency_key": "answer-1",
            },
        )
        replay_resp = client.post(
            f"/api/v1/chat-workflows/runs/{run_id}/answer",
            json={
                "step_index": 0,
                "answer_text": "Ship a feature",
                "idempotency_key": "answer-1",
            },
        )

        assert first_resp.status_code == 200, first_resp.text
        assert replay_resp.status_code == 200, replay_resp.text
        assert len(db.list_answers(run_id)) == 1


@pytest.mark.asyncio
async def test_chat_workflow_answer_rejects_conflicting_idempotent_retry(tmp_path):
    db = ChatWorkflowsDatabase(
        db_path=tmp_path / "chat_workflows.db",
        client_id="test-client",
    )
    app = _build_app(
        db,
        principal_permissions=[
            CHAT_WORKFLOWS_READ,
            CHAT_WORKFLOWS_WRITE,
            CHAT_WORKFLOWS_RUN,
        ],
        user_permissions=[
            CHAT_WORKFLOWS_READ,
            CHAT_WORKFLOWS_WRITE,
            CHAT_WORKFLOWS_RUN,
        ],
    )

    with TestClient(app) as client:
        run_resp = client.post(
            "/api/v1/chat-workflows/runs",
            json={
                "template_draft": {
                    "title": "Generated",
                    "description": "Draft",
                    "version": 1,
                    "steps": [
                        {
                            "id": "goal",
                            "step_index": 0,
                            "base_question": "What is your goal?",
                            "question_mode": "stock",
                            "context_refs": [],
                        }
                    ],
                },
                "selected_context_refs": [],
            },
        )
        assert run_resp.status_code == 200, run_resp.text
        run_id = run_resp.json()["run_id"]
        assert db.get_run(run_id)["source_mode"] == "generated_draft"

        first_resp = client.post(
            f"/api/v1/chat-workflows/runs/{run_id}/answer",
            json={
                "step_index": 0,
                "answer_text": "Ship a feature",
                "idempotency_key": "answer-1",
            },
        )
        conflict_resp = client.post(
            f"/api/v1/chat-workflows/runs/{run_id}/answer",
            json={
                "step_index": 0,
                "answer_text": "Ship something else",
                "idempotency_key": "answer-1",
            },
        )

        assert first_resp.status_code == 200, first_resp.text
        assert conflict_resp.status_code == 409, conflict_resp.text


@pytest.mark.asyncio
async def test_chat_workflow_round_endpoint_serializes_dialogue_progress(tmp_path):
    class FakeDialogueOrchestrator:
        async def run_round(self, **kwargs):
            return {
                "debate_llm_message": "Counterargument",
                "moderator_decision": "continue",
                "moderator_summary": "Push harder on the weakest premise.",
                "next_user_prompt": "Defend your evidence.",
            }

    db = ChatWorkflowsDatabase(
        db_path=tmp_path / "chat_workflows.db",
        client_id="test-client",
    )
    app = _build_app(
        db,
        principal_permissions=[
            CHAT_WORKFLOWS_READ,
            CHAT_WORKFLOWS_WRITE,
            CHAT_WORKFLOWS_RUN,
        ],
        user_permissions=[
            CHAT_WORKFLOWS_READ,
            CHAT_WORKFLOWS_WRITE,
            CHAT_WORKFLOWS_RUN,
        ],
    )

    async def _fake_get_service() -> ChatWorkflowService:
        return ChatWorkflowService(
            db=db,
            question_renderer=None,
            dialogue_orchestrator=FakeDialogueOrchestrator(),
        )

    app.dependency_overrides[chat_workflows_mod._get_service] = _fake_get_service

    with TestClient(app) as client:
        template_resp = client.post(
            "/api/v1/chat-workflows/templates",
            json={
                "title": "Socratic",
                "steps": [
                    {
                        "id": "debate",
                        "step_index": 0,
                        "step_type": "dialogue_round_step",
                        "base_question": "State your thesis.",
                        "question_mode": "stock",
                        "context_refs": [],
                        "dialogue_config": {
                            "goal_prompt": "Stress-test the thesis.",
                            "opening_prompt_mode": "base_question",
                            "user_role_label": "Author",
                            "debate_llm_config": {"provider": "openai", "model": "gpt-4o-mini"},
                            "moderator_llm_config": {"provider": "openai", "model": "gpt-4o-mini"},
                            "max_rounds": 4,
                            "finish_conditions": ["clear compromise"],
                            "context_refs": [],
                            "debate_instruction_prompt": "Challenge weak assumptions.",
                            "moderator_instruction_prompt": "Return structured control output only.",
                        },
                    }
                ],
            },
        )
        assert template_resp.status_code == 201, template_resp.text

        run_resp = client.post(
            "/api/v1/chat-workflows/runs",
            json={"template_id": template_resp.json()["id"], "selected_context_refs": []},
        )
        assert run_resp.status_code == 200, run_resp.text
        assert run_resp.json()["current_step_kind"] == "dialogue_round_step"
        assert run_resp.json()["current_prompt"] == "State your thesis."

        run_id = run_resp.json()["run_id"]
        round_resp = client.post(
            f"/api/v1/chat-workflows/runs/{run_id}/rounds/0/respond",
            json={
                "user_message": "My thesis is sound.",
                "idempotency_key": "round-1",
            },
        )
        assert round_resp.status_code == 200, round_resp.text
        body = round_resp.json()
        assert body["current_step_kind"] == "dialogue_round_step"
        assert body["current_round_index"] == 1
        assert body["current_prompt"] == "Defend your evidence."
        assert len(body["rounds"]) == 1
        assert body["rounds"][0]["moderator_decision"] == "continue"


@pytest.mark.asyncio
async def test_chat_workflow_transcript_includes_dialogue_roles(tmp_path):
    class FakeDialogueOrchestrator:
        async def run_round(self, **kwargs):
            return {
                "debate_llm_message": "Counterargument",
                "moderator_decision": "continue",
                "moderator_summary": "Push harder on the weakest premise.",
                "next_user_prompt": "Defend your evidence.",
            }

    db = ChatWorkflowsDatabase(
        db_path=tmp_path / "chat_workflows.db",
        client_id="test-client",
    )
    app = _build_app(
        db,
        principal_permissions=[
            CHAT_WORKFLOWS_READ,
            CHAT_WORKFLOWS_WRITE,
            CHAT_WORKFLOWS_RUN,
        ],
        user_permissions=[
            CHAT_WORKFLOWS_READ,
            CHAT_WORKFLOWS_WRITE,
            CHAT_WORKFLOWS_RUN,
        ],
    )

    async def _fake_get_service() -> ChatWorkflowService:
        return ChatWorkflowService(
            db=db,
            question_renderer=None,
            dialogue_orchestrator=FakeDialogueOrchestrator(),
        )

    app.dependency_overrides[chat_workflows_mod._get_service] = _fake_get_service

    with TestClient(app) as client:
        run_resp = client.post(
            "/api/v1/chat-workflows/runs",
            json={
                "template_draft": {
                    "title": "Socratic",
                    "version": 1,
                    "steps": [
                        {
                            "id": "debate",
                            "step_index": 0,
                            "step_type": "dialogue_round_step",
                            "base_question": "State your thesis.",
                            "question_mode": "stock",
                            "context_refs": [],
                            "dialogue_config": {
                                "goal_prompt": "Stress-test the thesis.",
                                "opening_prompt_mode": "base_question",
                                "user_role_label": "Author",
                                "debate_llm_config": {"provider": "openai", "model": "gpt-4o-mini"},
                                "moderator_llm_config": {"provider": "openai", "model": "gpt-4o-mini"},
                                "max_rounds": 4,
                                "finish_conditions": ["clear compromise"],
                                "context_refs": [],
                                "debate_instruction_prompt": "Challenge weak assumptions.",
                                "moderator_instruction_prompt": "Return structured control output only.",
                            },
                        }
                    ],
                },
                "selected_context_refs": [],
            },
        )
        assert run_resp.status_code == 200, run_resp.text
        run_id = run_resp.json()["run_id"]

        round_resp = client.post(
            f"/api/v1/chat-workflows/runs/{run_id}/rounds/0/respond",
            json={
                "user_message": "My thesis is sound.",
                "idempotency_key": "round-1",
            },
        )
        assert round_resp.status_code == 200, round_resp.text

        transcript_resp = client.get(f"/api/v1/chat-workflows/runs/{run_id}/transcript")
        assert transcript_resp.status_code == 200, transcript_resp.text

        roles = [message["role"] for message in transcript_resp.json()["messages"]]
        assert "user" in roles
        assert "debate_llm" in roles
        assert "moderator" in roles


@pytest.fixture
def workflow_client(tmp_path):
    db = ChatWorkflowsDatabase(db_path=tmp_path / "chat_workflows.db", client_id="test-client")
    permissions = [CHAT_WORKFLOWS_READ, CHAT_WORKFLOWS_WRITE, CHAT_WORKFLOWS_RUN]
    app = _build_app(db, principal_permissions=permissions, user_permissions=permissions)
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            yield db, client
    finally:
        db.close()


@pytest.mark.parametrize(
    ("method", "path", "payload", "field"),
    [
        (
            "POST",
            "templates",
            {"title": "Plan", "steps": [{"id": "q", "step_index": 0, "base_question": "Why?", "label": 3}]},
            ["steps", 0, "label"],
        ),
        ("PUT", "templates/1", {"description": False}, ["description"]),
        ("POST", "generate-draft", {"goal": "Plan", "base_question": {}}, ["base_question"]),
        ("POST", "runs", {"template_id": 1, "question_renderer_model": []}, ["question_renderer_model"]),
        ("POST", "runs/r/answer", {"step_index": 0, "answer_text": "Yes", "idempotency_key": 7}, ["idempotency_key"]),
        ("POST", "runs/r/rounds/0/respond", {"user_message": "Yes", "idempotency_key": {}}, ["idempotency_key"]),
    ],
)
def test_optional_text_type_errors_are_reported_before_mutation(workflow_client, method, path, payload, field):
    db, client = workflow_client
    step = {"id": "q", "step_index": 0, "base_question": "Why?"}
    template = db.create_template(tenant_id="default", user_id="1", title="Current", description=None, version=1)
    db.replace_template_steps(template, [step])
    db.create_run(
        tenant_id="default",
        user_id="1",
        template_id=template,
        template_version=1,
        source_mode="saved_template",
        status="active",
        template_snapshot={"title": "Current", "steps": [step]},
        selected_context_refs=[],
        resolved_context_snapshot=[],
        run_id="r",
    )
    with db.transaction() as conn:
        changes = conn.total_changes
    response = client.request(method, f"/api/v1/chat-workflows/{path}", json=payload)
    assert response.status_code == 422, response.text
    assert [error["loc"] for error in response.json()["detail"]] == [["body", *field]]
    with db.transaction() as conn:
        assert conn.total_changes == changes


@pytest.mark.parametrize("indices", [[2, 4], [1, 1], [1, 0]], ids=["sparse", "duplicate", "out-of-order"])
def test_authored_template_indices_follow_array_order_on_create_and_update(workflow_client, indices):
    db, client = workflow_client
    steps = [
        {"id": step_id, "step_index": index, "base_question": "Why?"}
        for step_id, index in zip(("first", "second"), indices, strict=True)
    ]
    created = client.post("/api/v1/chat-workflows/templates", json={"title": "Plan", "steps": steps})
    assert created.status_code == 201, created.text
    template = created.json()
    assert [(s["id"], s["step_index"]) for s in template["steps"]] == [("first", 0), ("second", 1)]
    update = client.put(f"/api/v1/chat-workflows/templates/{template['id']}", json={"steps": steps[::-1]})
    assert update.status_code == 200, update.text
    persisted = db.list_template_steps(template["id"])
    assert [(s["step_id"], s["step_index"]) for s in persisted] == [("second", 0), ("first", 1)]


@pytest.mark.parametrize("indices", [[5, 8], [1, 1], [1, 0]], ids=["sparse", "duplicate", "out-of-order"])
def test_legacy_workflow_transcript_uses_execution_positions(workflow_client, indices):
    db, client = workflow_client

    class Dialogue:
        async def run_round(self, **kwargs):
            return {
                "debate_llm_message": "Counterpoint",
                "moderator_decision": "finish",
                "moderator_summary": "Finished",
                "next_user_prompt": None,
            }

    service = ChatWorkflowService(db=db, question_renderer=None, dialogue_orchestrator=Dialogue())
    client.app.dependency_overrides[chat_workflows_mod._get_service] = lambda: service
    run_id = db.create_run(
        tenant_id="default",
        user_id="1",
        template_id=None,
        template_version=1,
        source_mode="generated_draft",
        status="active",
        template_snapshot={
            "title": "Legacy",
            "steps": [
                {"id": "q", "step_index": indices[0], "base_question": "Why?"},
                {
                    "id": "d",
                    "step_index": indices[1],
                    "step_type": "dialogue_round_step",
                    "base_question": "Debate?",
                    "dialogue_config": {"max_rounds": 1},
                },
            ],
        },
        selected_context_refs=[],
        resolved_context_snapshot=[],
    )
    path = f"/api/v1/chat-workflows/runs/{run_id}"
    active = client.get(f"{path}/transcript")
    assert active.status_code == 200, active.text
    answer = client.post(f"{path}/answer", json={"step_index": 0, "answer_text": "Because"})
    assert answer.status_code == 200, answer.text
    result = client.post(f"{path}/rounds/0/respond", json={"user_message": "Argument"})
    assert result.status_code == 200, result.text
    assert result.json()["status"] == "completed"
    transcript = client.get(f"{path}/transcript")
    assert transcript.status_code == 200, transcript.text
    assert [(m["step_index"], m["role"], m["content"]) for m in transcript.json()["messages"]] == [
        (0, "assistant", "Why?"),
        (0, "user", "Because"),
        (1, "user", "Argument"),
        (1, "debate_llm", "Counterpoint"),
        (1, "moderator", "Finished"),
    ]
    assert [(m["step_index"], m["content"]) for m in active.json()["messages"]] == [(0, "Why?")]


def test_new_run_from_a_legacy_saved_template_uses_its_existing_order(workflow_client):
    db, client = workflow_client
    template_id = db.create_template(tenant_id="default", user_id="1", title="Legacy", description=None, version=1)
    db.replace_template_steps(
        template_id,
        [
            {"id": "second", "step_index": 9, "base_question": "When?"},
            {"id": "first", "step_index": 2, "base_question": "Why?"},
        ],
    )
    response = client.get(f"/api/v1/chat-workflows/templates/{template_id}")
    assert response.status_code == 200, response.text
    run = client.post("/api/v1/chat-workflows/runs", json={"template_id": template_id})
    assert run.status_code == 200, run.text
    snapshot = json.loads(db.get_run(run.json()["run_id"])["template_snapshot_json"])
    for steps in (response.json()["steps"], snapshot["steps"]):
        assert [(step["base_question"], step["step_index"]) for step in steps] == [("Why?", 0), ("When?", 1)]
