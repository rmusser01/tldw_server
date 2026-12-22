import json
import sqlite3
from typing import Any
from unittest.mock import Mock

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
        detail = client.get(f"/api/v1/chat-workflows/templates/{template_id}").raise_for_status().json()
        assert detail["steps"][0]["id"] == "goal"

        run_resp = client.post(
            "/api/v1/chat-workflows/runs",
            json={"template_id": template_id, "selected_context_refs": []},
        )
        assert run_resp.status_code == 200, run_resp.text
        run_id = run_resp.json()["run_id"]
        stored = db.get_run(run_id)
        assert stored["source_mode"] == "saved_template"
        assert json.loads(stored["template_snapshot_json"])["steps"][0]["id"] == "goal"

        answer_resp = client.post(
            f"/api/v1/chat-workflows/runs/{run_id}/answer",
            json={"step_index": 0, "answer_text": "Ship a feature"},
        )
        assert answer_resp.status_code == 200, answer_resp.text
        assert answer_resp.json()["status"] == "completed"
        assert answer_resp.json()["answers"][0]["step_id"] == "goal"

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


@pytest.fixture
def workflow_reads(tmp_path):
    """Use real SQLite rows and deterministic moderator responses."""

    class Moderator:
        async def run_round(self, **kwargs: Any) -> dict[str, str]:
            return {
                "debate_llm_message": "Counterpoint",
                "moderator_decision": "continue",
                "moderator_summary": "Summary",
                "next_user_prompt": "Next?",
            }

    db = ChatWorkflowsDatabase(tmp_path / "workflow.db", client_id="test")
    permissions = [CHAT_WORKFLOWS_RUN, CHAT_WORKFLOWS_READ]
    app = _build_app(db, principal_permissions=permissions, user_permissions=permissions)
    service = ChatWorkflowService(db=db, question_renderer=None, dialogue_orchestrator=Moderator())
    app.dependency_overrides[chat_workflows_mod._get_service] = lambda: service
    try:
        with TestClient(app) as client:
            yield db, service, client
    finally:
        db.close()


def _start_mixed_run(service: ChatWorkflowService, *, dialogues: int = 1) -> str:
    """Start with a question followed by two rounds per dialogue step."""
    steps: list[dict[str, Any]] = [{"id": "goal", "base_question": "Goal?"}]
    steps.extend(
        {
            "id": f"dialogue-{index}",
            "base_question": f"Opening {index}?",
            "step_type": "dialogue_round_step",
            "dialogue_config": {"max_rounds": 2},
        }
        for index in range(dialogues)
    )
    run = service.start_run(
        tenant_id="default",
        user_id="1",
        template={"steps": steps},
        source_mode="generated_draft",
        selected_context_refs=[],
    )
    return f"/api/v1/chat-workflows/runs/{run['run_id']}"


def test_rendered_question_transfers_only_latest_payload(workflow_reads):
    db, service, client = workflow_reads
    path = _start_mixed_run(service)
    run_id = path.rsplit("/", 1)[1]
    other_id = _start_mixed_run(service).rsplit("/", 1)[1]
    db.append_event(run_id, "question_rendered", {"step_index": 0, "displayed_question": "Older"})
    db.append_event(run_id, "question_rendered", {"step_index": "0", "displayed_question": "Latest"})
    db.append_event(run_id, "question_rendered", {"step_index": 1, "displayed_question": "Other step"})
    db.append_event(other_id, "question_rendered", {"step_index": 0, "displayed_question": "Other run"})
    for _ in range(1000):
        db.append_event(run_id, "other", {"step_index": 0})

    payloads = []

    def count_payloads(cursor: sqlite3.Cursor, values: tuple[Any, ...]) -> sqlite3.Row:
        row = sqlite3.Row(cursor, values)
        if "payload_json" in set(row.keys()):
            payloads.append(row["payload_json"])
        return row

    db._conn.row_factory = count_payloads
    try:
        response = client.get(path)
    finally:
        db._conn.row_factory = sqlite3.Row
    assert response.status_code == 200
    assert response.json()["current_question"] == "Latest"
    assert len(payloads) == 1


@pytest.mark.parametrize(
    ("route", "payload", "method"),
    [
        ("answer", {"step_index": 0, "answer_text": "Learn"}, "record_answer"),
        ("rounds/0/respond", {"user_message": "Thesis"}, "respond_to_round"),
    ],
)
def test_transition_checks_projected_run_owner(workflow_reads, monkeypatch, route, payload, method):
    _, service, client = workflow_reads
    path = _start_mixed_run(service)

    async def other_owner(**kwargs: Any) -> dict[str, str]:
        return {"tenant_id": "default", "user_id": "2"}

    monkeypatch.setattr(service, method, other_owner)
    response = client.post(f"{path}/{route}", json=payload)
    assert response.status_code == 404
    assert response.json()["detail"] == "Run not found"


@pytest.mark.parametrize("dialogues", [0, 1])
def test_answer_projects_state_once(workflow_reads, monkeypatch, dialogues):
    db, service, client = workflow_reads
    path = _start_mixed_run(service, dialogues=dialogues)
    run_id = path.rsplit("/", 1)[1]
    meta = {"mode": "llm_phrased", "model": {"name": "test"}}
    db.append_event(
        run_id,
        "question_rendered",
        {
            "step_index": 0,
            "displayed_question": "Your goal?",
            "question_generation_meta": meta,
        },
    )
    for method in ("get_run", "list_answers", "list_rounds"):
        monkeypatch.setattr(db, method, Mock(wraps=getattr(db, method)))

    payload = {"step_index": 0, "answer_text": "Learn", "idempotency_key": "answer"}
    first = client.post(f"{path}/answer", json=payload)
    replay = client.post(f"{path}/answer", json=payload)
    assert first.status_code == replay.status_code == 200
    assert first.json() == replay.json()
    body = first.json()
    assert body["answers"][0]["displayed_question"] == "Your goal?"
    assert body["answers"][0]["question_generation_meta"] == meta
    assert body["current_prompt"] == ("Opening 0?" if dialogues else None)
    if not dialogues:
        assert body["status"] == "completed"
        event = db.list_events(run_id)[-1]
        assert event["event_type"] == "run_completed"
        assert json.loads(event["payload_json"])["answer_count"] == 1
    # One access check and one service read per request. Writes return their updated row.
    assert db.get_run.call_count == 4
    assert db.list_answers.call_count == 2
    assert db.list_rounds.call_count == 2 * dialogues


def test_answer_reuses_history_for_next_question(workflow_reads, monkeypatch):
    db, _, client = workflow_reads
    steps = [
        {"id": "goal", "step_index": 0, "base_question": "Goal?"},
        {"id": "why", "step_index": 1, "base_question": "Why?"},
    ]
    start = client.post("/api/v1/chat-workflows/runs", json={"template_draft": {"title": "Goals", "steps": steps}})
    start.raise_for_status()
    path = f"/api/v1/chat-workflows/runs/{start.json()['run_id']}"
    monkeypatch.setattr(db, "list_answers", Mock(wraps=db.list_answers))
    response = client.post(f"{path}/answer", json={"step_index": 0, "answer_text": "Learn"})
    response.raise_for_status()
    assert response.json()["current_question"] == "Why?"
    assert db.list_answers.call_count == 1
    messages = client.get(f"{path}/transcript").json()["messages"]
    assert messages[-1] == {"role": "assistant", "content": "Why?", "step_index": 1}


def test_round_projects_state_once(workflow_reads, monkeypatch):
    db, service, client = workflow_reads
    path = _start_mixed_run(service)
    client.post(f"{path}/answer", json={"step_index": 0, "answer_text": "Learn"}).raise_for_status()
    for method in ("get_run", "list_answers", "list_rounds"):
        monkeypatch.setattr(db, method, Mock(wraps=getattr(db, method)))

    for index in range(2):
        payload = {"user_message": "Thesis", "idempotency_key": f"round-{index}"}
        url = f"{path}/rounds/{index}/respond"
        first = client.post(url, json=payload)
        replay = client.post(url, json=payload)
        assert first.status_code == replay.status_code == 200
        assert first.json() == replay.json()
        body = first.json()
        assert body["status"] == ("active" if index == 0 else "completed")
        assert body["current_round_index"] == (1 if index == 0 else None)
        if index == 0:
            assert body["rounds"][0]["next_user_prompt"] == body["current_prompt"] == "Next?"
        else:
            assert body["rounds"] == []
    # One pre-orchestration read per new turn plus the two active responses.
    assert db.list_rounds.call_count == 4
    assert db.get_run.call_count == 8
    assert db.list_answers.call_count == 4


def test_mixed_transcript_batches_rounds(workflow_reads):
    db, service, client = workflow_reads
    path = _start_mixed_run(service, dialogues=20)
    client.post(f"{path}/answer", json={"step_index": 0, "answer_text": "Learn"}).raise_for_status()
    client.post(f"{path}/rounds/0/respond", json={"user_message": "Turn 0"}).raise_for_status()
    active = client.get(f"{path}/transcript").json()["messages"]
    assert [item["content"] for item in active if item["role"] == "moderator"] == ["Summary\n\nNext?"]
    client.post(f"{path}/rounds/1/respond", json={"user_message": "Turn 1"}).raise_for_status()

    queries: list[str] = []
    db._conn.set_trace_callback(queries.append)
    try:
        transcript = client.get(f"{path}/transcript")
    finally:
        db._conn.set_trace_callback(None)
    assert transcript.status_code == 200
    assert [(item["step_index"], item["role"], item["content"]) for item in transcript.json()["messages"]] == [
        (0, "assistant", "Goal?"),
        (0, "user", "Learn"),
        (1, "user", "Turn 0"),
        (1, "debate_llm", "Counterpoint"),
        (1, "moderator", "Summary\n\nNext?"),
        (1, "user", "Turn 1"),
        (1, "debate_llm", "Counterpoint"),
        (1, "moderator", "Summary"),
        (2, "moderator", "Opening 1?"),
    ]
    assert sum("from chat_workflow_rounds" in query.lower() for query in queries) == 1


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
        assert [step["id"] for step in steps] == ["first", "second"]
        assert [(step["base_question"], step["step_index"]) for step in steps] == [("Why?", 0), ("When?", 1)]


_TEMPLATES = "/api/v1/chat-workflows/templates"


@pytest.fixture
def template_api(tmp_path):
    db = ChatWorkflowsDatabase(db_path=tmp_path / "templates.db", client_id="template-api")
    permissions = [CHAT_WORKFLOWS_READ, CHAT_WORKFLOWS_WRITE]
    app = _build_app(db, principal_permissions=permissions, user_permissions=permissions)
    try:
        with TestClient(app) as client:
            yield client, db
    finally:
        db.close()


def _template_payload(title: str) -> dict:
    return {
        "title": title,
        "description": "Original description",
        "steps": [
            {"id": "goal", "step_index": 0, "base_question": f"{title} goal?", "context_refs": [{"id": title}]},
            {"id": "plan", "step_index": 1, "base_question": f"{title} plan?"},
        ],
    }


@pytest.mark.parametrize("operation", ["create", "update"])
def test_failed_second_step_rolls_back_whole_template(template_api, operation):
    client, db = template_api
    if operation == "update":
        created = client.post(_TEMPLATES, json={**_template_payload("Original"), "version": 7})
        template_id = created.raise_for_status().json()["id"]
        original = db.get_template(template_id)
    with db.transaction() as connection:
        connection.execute("""
            CREATE TRIGGER reject_second_step BEFORE INSERT ON chat_workflow_template_steps
            WHEN NEW.step_index = 1 BEGIN SELECT RAISE(ABORT, 'second step rejected'); END
            """)
    with pytest.raises(sqlite3.IntegrityError, match="second step rejected"):
        if operation == "create":
            client.post(_TEMPLATES, json=_template_payload("New"))
        else:
            changes = {**_template_payload("Edited"), "description": "Changed", "status": "archived"}
            client.put(f"{_TEMPLATES}/{template_id}", json=changes)
    if operation == "create":
        assert db.list_templates(tenant_id="default", user_id="1") == []
    else:
        assert db.get_template(template_id) == original


def test_template_listing_batches_complete_ordered_owner_snapshots(template_api):
    client, db = template_api
    for tenant_id, user_id in (("default", "2"), ("other", "1")):
        other_id = db.create_template(tenant_id=tenant_id, user_id=user_id, title="Other", description=None, version=1)
        db.replace_template_steps(other_id, _template_payload("Other")["steps"])
        denied = client.put(f"{_TEMPLATES}/{other_id}", json={"title": "Changed"})
        assert denied.status_code == 404
        assert db.get_template(other_id)["title"] == "Other"
    assert client.get(_TEMPLATES).raise_for_status().json() == []

    expected = []
    for index in range(20):
        payload = _template_payload(f"Template {index}")
        payload["steps"].reverse()
        response = client.post(_TEMPLATES, json=payload).raise_for_status().json()
        assert [(step["id"], step["step_index"]) for step in response["steps"]] == [("plan", 0), ("goal", 1)]
        expected.append(response)
    with db.transaction() as connection:
        connection.execute(
            "UPDATE chat_workflow_templates SET updated_at = ? WHERE user_id = ? AND tenant_id = ?",
            (expected[-1]["created_at"], "1", "default"),
        )
    for template in expected:
        template["updated_at"] = expected[-1]["created_at"]
    # The oldest row must move ahead of all timestamp ties.
    first = expected.pop(0)
    first = client.put(f"{_TEMPLATES}/{first['id']}", json={"status": "archived"}).raise_for_status().json()
    assert first["version"] == 1
    statements = []
    db._conn.set_trace_callback(statements.append)
    try:
        listed = client.get(_TEMPLATES).raise_for_status().json()
    finally:
        db._conn.set_trace_callback(None)
    assert listed == [first, *reversed(expected)]
    reads = [sql for sql in statements if sql.lstrip().upper().startswith(("SELECT", "WITH"))]
    assert len(reads) == 1


def test_template_partial_updates_preserve_omitted_fields(template_api):
    client, _ = template_api
    saved = client.post(_TEMPLATES, json={**_template_payload("Original"), "version": 4}).raise_for_status().json()
    url = f"{_TEMPLATES}/{saved['id']}"
    changed = client.put(url, json={"title": "Renamed"}).raise_for_status().json()
    assert (changed["version"], changed["description"], changed["steps"]) == (5, saved["description"], saved["steps"])
    steps = _template_payload("New")["steps"]
    updated = client.put(url, json={"steps": steps}).raise_for_status().json()
    assert (updated["version"], updated["title"], updated["steps"][0]["base_question"]) == (6, "Renamed", "New goal?")
    assert client.put(url, json={"steps": []}).status_code == 422
    assert client.get(url).raise_for_status().json() == updated
