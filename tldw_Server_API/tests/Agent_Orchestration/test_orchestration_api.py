"""Tests for Agent Orchestration API endpoints (Phase 4.2)."""

from __future__ import annotations

import asyncio
import json
from contextlib import closing
from threading import Barrier
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI, HTTPException
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.core.Agent_Orchestration.models import TaskStatus
from tldw_Server_API.app.core.DB_Management import Orchestration_DB
from tldw_Server_API.app.core.DB_Management.Orchestration_DB import OrchestrationDB

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


_BASE = "/agent-orchestration"


async def test_create_and_list_projects(monkeypatch, tmp_path):
    """Use the production per-owner factory against temporary database files."""
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    factory = orch._db_factory.get_orchestration_db
    factory.cache_clear()
    app = FastAPI()
    app.include_router(orch.router)
    owner = SimpleNamespace(id=1, id_int=1)
    app.dependency_overrides[orch.get_request_user] = lambda: owner
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
            for user_id, name in ((1, "Alpha"), (1, "Beta"), (2, "Gamma")):
                owner.id = owner.id_int = user_id
                response = await http.post(f"{_BASE}/projects", json={"name": name})
                assert response.status_code == 201
            assert [p["name"] for p in (await http.get(f"{_BASE}/projects")).json()] == ["Gamma"]
            owner.id = owner.id_int = 1
            assert {p["name"] for p in (await http.get(f"{_BASE}/projects")).json()} == {"Alpha", "Beta"}
            assert len(list(tmp_path.rglob("orchestration.db"))) == 2
    finally:
        factory.cache_clear()


@pytest.mark.parametrize(
    ("method", "path"),
    [("GET", "projects/999"), ("DELETE", "projects/999"), ("GET", "tasks/999"), ("POST", "tasks/999/run")],
)
async def test_missing_resource_returns_not_found(mounted_orchestration, method, path):
    _, http = mounted_orchestration
    response = await http.request(method, f"{_BASE}/{path}", json={} if method == "POST" else None)
    assert response.status_code == 404


async def test_create_task_with_all_fields(mounted_orchestration):
    _, http = mounted_orchestration
    project = (await http.post(f"{_BASE}/projects", json={"name": "P1"})).json()
    fields = {
        "title": "Full Task",
        "description": "A comprehensive task",
        "agent_type": "codex",
        "max_review_attempts": 5,
    }
    result = await http.post(f"{_BASE}/projects/{project['id']}/tasks", json=fields)
    assert result.status_code == 201
    assert {key: result.json()[key] for key in fields} == fields


async def test_list_tasks_and_project_summary_use_persisted_statuses(mounted_orchestration):
    db, http = mounted_orchestration
    project = db.create_project(name="P1")
    for target in (TaskStatus.IN_PROGRESS, TaskStatus.REVIEW, TaskStatus.TRIAGE):
        task = db.create_task(project.id, title=target.value)
        db.transition_task(task.id, TaskStatus.IN_PROGRESS)
        if target != TaskStatus.IN_PROGRESS:
            db.transition_task(task.id, target)
    path = f"{_BASE}/projects/{project.id}"
    tasks = (await http.get(f"{path}/tasks")).json()
    assert {t["status"] for t in tasks} == {"inprogress", "review", "triage"}
    summary = (await http.get(path)).json()["task_summary"]
    assert summary["total_tasks"] == 3
    assert all(summary["status_counts"][task["status"]] == 1 for task in tasks)


async def test_run_inherits_agent_and_replays_history(mounted_orchestration):
    db, http = mounted_orchestration
    project = db.create_project(name="P1")
    task = db.create_task(project.id, title="T1", agent_type="codex")
    for session_id in ("s1", "s2", "s3"):
        run = db.create_run(task.id, session_id=session_id)
        db.complete_run(run.id)
    runs = (await http.get(f"{_BASE}/tasks/{task.id}")).json()["runs"]
    assert {r["session_id"] for r in runs} == {"s1", "s2", "s3"}
    assert all(r["agent_type"] == "codex" for r in runs)


async def test_three_level_dependency_chain(mounted_orchestration, monkeypatch):
    """A persisted prerequisite blocks dispatch until the preceding review completes."""
    db, http = mounted_orchestration
    project = db.create_project(name="chain")
    ids = []
    for title in ("first", "second", "third"):
        response = await http.post(
            f"{_BASE}/projects/{project.id}/tasks",
            json={"title": title, "dependency_id": ids[-1] if ids else None, "agent_type": "codex"},
        )
        assert response.status_code == 201
        ids.append(response.json()["id"])

    async def client():
        return _SuccessfulClient()

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client", client)
    for index, task_id in enumerate(ids):
        if index < 2:
            blocked = await http.post(f"{_BASE}/tasks/{ids[index + 1]}/run", json={})
            assert blocked.status_code == 409
            assert db.list_runs(ids[index + 1]) == []
        result = await http.post(f"{_BASE}/tasks/{task_id}/run", json={})
        assert result.status_code == 200
        if db.get_task(task_id).status == TaskStatus.REVIEW:
            approved = await http.post(f"{_BASE}/tasks/{task_id}/review", json={"approved": True})
            assert approved.status_code == 200
        assert db.get_task(task_id).status == TaskStatus.COMPLETE


async def test_review_approval_after_rejection_keeps_each_run_decision(mounted_orchestration, monkeypatch):
    """One agent may produce and review multiple attempts. Only its own vote belongs on each run."""
    db, http = mounted_orchestration
    project = db.create_project(name="Review")
    response = await http.post(
        f"{_BASE}/projects/{project.id}/tasks",
        json={"title": "T1", "agent_type": "codex", "reviewer_agent_type": "codex"},
    )
    task_id = response.json()["id"]
    path = f"{_BASE}/tasks/{task_id}"
    decisions = [{"approved": False, "feedback": "Needs another pass"}, {"approved": True, "feedback": "Ready now"}]

    async def client():
        return _ReviewerDecisionClient(current)

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client", client)
    for index, state in enumerate((TaskStatus.IN_PROGRESS, TaskStatus.COMPLETE)):
        current = decisions[index]
        result = await http.post(f"{path}/run", json={})
        assert result.status_code == 200
        assert db.get_task(task_id).status == state
    detail = (await http.get(path)).json()
    assert detail["reviews"] == db.list_reviews(task_id)
    assert [review["approved"] for review in detail["reviews"]] == [False, True]
    assert len(detail["runs"]) == 4
    runs = sorted(detail["runs"], key=lambda run: run["id"])
    for i, vote in enumerate(detail["reviews"]):
        assert runs[2 * i]["review_decision"] is None
        decision = runs[2 * i + 1]["review_decision"]
        assert decision["approved"] == vote["approved"]
        assert decision["feedback_preview"] == vote["feedback"]
        assert decision["created_at"] == vote["created_at"]


async def test_unlinked_review_stays_on_task(mounted_orchestration):
    db, http = mounted_orchestration
    project = db.create_project(name="Manual")
    task = db.create_task(project.id, title="T1", agent_type="manual")
    _finished_producer_for_manual_review(db, task.id)
    path = f"{_BASE}/tasks/{task.id}"
    response = await http.post(f"{path}/review", json={"approved": True, "feedback": "Human vote"})
    assert response.status_code == 200
    detail = (await http.get(path)).json()
    assert detail["reviews"][0]["feedback"] == "Human vote"
    assert detail["runs"][0]["review_decision"] is None


async def test_get_task_run_history_includes_acp_session_drillthrough(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as acp_mod
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    db = OrchestrationDB(user_id=1, db_dir=tmp_path)
    project = db.create_project(name="P1")
    task = db.create_task(project.id, title="T1", description="Dispatch me", agent_type="codex")
    run = db.create_run(task.id, agent_type="codex", session_id="session-success")
    db.complete_run(run.id, result_summary="Implemented dispatch work", token_usage={"input_tokens": 10})

    _clear_acp_audit_events()
    acp_mod._acp_record_audit_event(
        action="orchestration_task_completed",
        user_id=1,
        session_id="session-success",
        metadata={"task_id": task.id},
    )
    session = SimpleNamespace(
        session_id="session-success",
        user_id=1,
        agent_type="codex",
        name="orchestration-task-1",
        status="closed",
        created_at="2026-05-10T01:00:00+00:00",
        last_activity_at="2026-05-10T01:01:00+00:00",
        message_count=2,
        usage=SimpleNamespace(to_dict=lambda: {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}),
        messages=[
            {
                "role": "user",
                "content": "Task prompt text",
                "timestamp": "2026-05-10T01:00:00+00:00",
                "raw_prompt": {"role": "user", "content": "Task prompt text"},
            },
            {
                "role": "assistant",
                "content": "Done",
                "timestamp": "2026-05-10T01:01:00+00:00",
                "raw_result": {
                    "content": "Done",
                    "stopReason": "end",
                    "tool_calls": [{"name": "write_file"}],
                    "artifacts": [{"id": "artifact-1", "type": "summary"}],
                },
            },
        ],
    )

    async def fake_store():
        return _RunHistorySessionStore({"session-success": session})

    def fake_audit_events(*, session_id: str):
        with acp_mod._ACP_AUDIT_LOCK:
            return [dict(event) for event in acp_mod._ACP_AUDIT_EVENTS if event.get("session_id") == session_id]

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)
    monkeypatch.setattr(acp_mod, "_acp_list_audit_events", fake_audit_events)
    monkeypatch.setattr(
        "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
        fake_store,
    )

    try:
        detail = await orch_mod.get_task(task.id, user=_TestUser())
        enriched_run = detail.runs[0]

        assert enriched_run["session"]["available"] is True
        assert enriched_run["session"]["links"]["detail"] == "/api/v1/acp/sessions/session-success/detail"
        assert enriched_run["session"]["links"]["events"] == "/api/v1/acp/sessions/session-success/events"
        assert enriched_run["session"]["links"]["artifacts"] == "/api/v1/acp/sessions/session-success/artifacts"
        assert enriched_run["session"]["links"]["diagnostics"] == "/api/v1/acp/sessions/session-success/diagnostics"
        assert enriched_run["history"]["event_count"] == 2
        assert enriched_run["history"]["audit_event_count"] == 1
        assert enriched_run["history"]["artifact_count"] == 1
        assert enriched_run["history"]["tool_call_count"] == 1
        assert enriched_run["history"]["stop_reason"] == "end"
        assert enriched_run["history"]["prompt"]["preview"] == "Task prompt text"
        assert enriched_run["history"]["result"]["preview"] == "Done"
        assert enriched_run["history"]["artifacts"] == [{"artifact_count": 1, "session_id": "session-success"}]
        assert enriched_run["failure_context"] is None
    finally:
        _clear_acp_audit_events()
        db.close()


async def test_get_task_run_history_redacted_mode_omits_support_unsafe_text(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as acp_mod
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    db = OrchestrationDB(user_id=1, db_dir=tmp_path)
    project = db.create_project(name="P1")
    task = db.create_task(project.id, title="T1", description="Dispatch me", agent_type="codex")
    run = db.create_run(task.id, agent_type="codex", session_id="session-redacted")
    db.complete_run(run.id, result_summary="Run result summary secret")
    db.transition_task(task.id, TaskStatus.IN_PROGRESS)
    db.transition_task(task.id, TaskStatus.REVIEW)
    db.submit_review(
        task.id,
        approved=False,
        feedback="Reviewer feedback secret",
        reviewer="codex",
        run_id=run.id,
    )

    _clear_acp_audit_events()
    acp_mod._acp_record_audit_event(
        action="orchestration_task_completed",
        user_id=1,
        session_id="session-redacted",
        metadata={"task_id": task.id},
    )
    session = SimpleNamespace(
        session_id="session-redacted",
        user_id=1,
        agent_type="codex",
        name="orchestration-task-1",
        status="closed",
        created_at="2026-05-10T01:00:00+00:00",
        last_activity_at="2026-05-10T01:01:00+00:00",
        message_count=2,
        usage=SimpleNamespace(
            to_dict=lambda: {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            }
        ),
        messages=[
            {
                "role": "user",
                "content": "Task prompt secret",
                "timestamp": "2026-05-10T01:00:00+00:00",
                "raw_prompt": {"role": "user", "content": "Task prompt secret"},
            },
            {
                "role": "assistant",
                "content": {
                    "status": "timeout",
                    "error": "Assistant result secret",
                    "diagnostic_uri": "file:///tmp/acp-secret-diagnostic.json",
                },
                "timestamp": "2026-05-10T01:01:00+00:00",
                "raw_result": {
                    "content": "Assistant result secret",
                    "stopReason": "end",
                    "tool_calls": [{"name": "write_file"}],
                    "artifacts": [{"id": "artifact-1", "type": "summary"}],
                },
            },
        ],
    )

    async def fake_store():
        return _RunHistorySessionStore({"session-redacted": session})

    def fake_audit_events(*, session_id: str):
        with acp_mod._ACP_AUDIT_LOCK:
            return [dict(event) for event in acp_mod._ACP_AUDIT_EVENTS if event.get("session_id") == session_id]

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)
    monkeypatch.setattr(acp_mod, "_acp_list_audit_events", fake_audit_events)
    monkeypatch.setattr(
        "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
        fake_store,
    )

    try:
        detail = await orch_mod.get_task(
            task.id,
            run_summary_mode="redacted",
            user=_TestUser(),
        )
        payload = detail.model_dump(mode="json")
        serialized = json.dumps(payload)

        assert "Task prompt secret" not in serialized
        assert "Assistant result secret" not in serialized
        assert "Run result summary secret" not in serialized
        assert "Reviewer feedback secret" not in serialized
        assert "file:///tmp/acp-secret-diagnostic.json" not in serialized
        assert "[redacted]" in serialized

        enriched_run = payload["runs"][0]
        assert enriched_run["result_summary"] == "[redacted]"
        assert enriched_run["history"]["support_safe"] is True
        assert "history.prompt.preview" in enriched_run["history"]["redacted_fields"]
        assert enriched_run["history"]["event_count"] == 2
        assert enriched_run["history"]["audit_event_count"] == 1
        assert enriched_run["history"]["artifact_count"] == 1
        assert enriched_run["history"]["diagnostic_count"] == 1
        assert enriched_run["history"]["tool_call_count"] == 1
        assert enriched_run["history"]["stop_reason"] == "end"
        assert enriched_run["history"]["prompt"]["preview"] == "[redacted]"
        assert enriched_run["history"]["result"]["preview"] == "[redacted]"
        assert enriched_run["history"]["diagnostics"][0]["reason_code"] == "timed_out"
        assert enriched_run["history"]["diagnostics"][0]["message"] == "[redacted]"
        assert enriched_run["history"]["diagnostics"][0]["diagnostic_uri"] == "[redacted]"
        assert enriched_run["failure_context"]["reason_code"] == "timed_out"
        assert enriched_run["failure_context"]["message"] == "[redacted]"
        assert enriched_run["failure_context"]["diagnostic_uri"] == "[redacted]"
        assert enriched_run["review_decision"]["feedback_preview"] == "[redacted]"
        assert enriched_run["session"]["links"]["detail"] == (
            "/api/v1/acp/sessions/session-redacted/detail?redacted=true"
        )
        assert enriched_run["session"]["links"]["events"] == (
            "/api/v1/acp/sessions/session-redacted/events?redacted=true"
        )
        assert enriched_run["session"]["links"]["artifacts"] == (
            "/api/v1/acp/sessions/session-redacted/artifacts?redacted=true"
        )
    finally:
        _clear_acp_audit_events()
        db.close()


async def test_redact_task_review_payloads_preserves_model_like_reviews():
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    class ModelLikeReview:
        def model_dump(self, mode: str = "json") -> dict[str, Any]:
            return {
                "id": 1,
                "approved": False,
                "feedback": "model feedback secret",
                "reviewer": "codex",
            }

    namespace_review = SimpleNamespace(
        id=2,
        approved=True,
        feedback="namespace feedback secret",
        reviewer="goose",
    )

    payloads = orch_mod._redact_task_review_payloads([ModelLikeReview(), namespace_review])

    assert payloads[0]["id"] == 1
    assert payloads[0]["feedback"] == "[redacted]"
    assert payloads[0]["reviewer"] == "codex"
    assert payloads[1]["id"] == 2
    assert payloads[1]["feedback"] == "[redacted]"
    assert payloads[1]["reviewer"] == "goose"


async def test_get_task_run_history_includes_failed_session_diagnostics(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    db = OrchestrationDB(user_id=1, db_dir=tmp_path)
    project = db.create_project(name="P1")
    task = db.create_task(project.id, title="T1", description="Dispatch me", agent_type="codex")
    run = db.create_run(task.id, agent_type="codex", session_id="session-failed")
    db.fail_run(run.id, error="ACP prompt failed")

    session = SimpleNamespace(
        session_id="session-failed",
        user_id=1,
        agent_type="codex",
        name="orchestration-task-1",
        status="error",
        created_at="2026-05-10T01:00:00+00:00",
        last_activity_at="2026-05-10T01:01:00+00:00",
        message_count=2,
        usage=SimpleNamespace(
            to_dict=lambda: {
                "prompt_tokens": 4,
                "completion_tokens": 0,
                "total_tokens": 4,
            }
        ),
        messages=[
            {
                "role": "user",
                "content": "Task prompt text",
                "timestamp": "2026-05-10T01:00:00+00:00",
                "raw_prompt": {"role": "user", "content": "Task prompt text"},
            },
            {
                "role": "assistant",
                "content": {
                    "status": "timeout",
                    "error": "Execution timed out",
                    "diagnostic_uri": "file:///tmp/acp-timeout.json",
                },
                "timestamp": "2026-05-10T01:01:00+00:00",
                "raw_result": {
                    "status": "timeout",
                    "error": "Execution timed out",
                    "diagnostic_uri": "file:///tmp/acp-timeout.json",
                },
            },
        ],
    )

    async def fake_store():
        return _RunHistorySessionStore({"session-failed": session})

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)
    monkeypatch.setattr(
        "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
        fake_store,
    )

    try:
        detail = await orch_mod.get_task(task.id, user=_TestUser())
        enriched_run = detail.runs[0]

        assert enriched_run["session"]["available"] is True
        assert enriched_run["history"]["diagnostic_count"] == 1
        assert enriched_run["history"]["diagnostics"][0]["reason_code"] == "timed_out"
        assert enriched_run["failure_context"] == {
            "reason_code": "timed_out",
            "message": "Execution timed out",
            "diagnostic_uri": "file:///tmp/acp-timeout.json",
            "source": "session_diagnostic",
        }
        assert enriched_run["session"]["links"]["audit"] == "/api/v1/acp/sessions/session-failed/audit"
    finally:
        db.close()


class _TestUser:
    id = 1
    id_int = 1


class _CanonicalWorkspaceDB:
    workspace_store = property(lambda self: self)  # PR I1: the fake serves its own workspace methods
    def __init__(self, workspaces: dict[str, dict[str, Any]] | None = None) -> None:
        self.workspaces = dict(workspaces or {})

    def get_workspace(self, workspace_id: str) -> dict[str, Any] | None:
        return self.workspaces.get(workspace_id)


class _NoopSessionStore:
    async def check_session_quota(self, _user_id):
        return None

    async def register_session(self, **_kwargs):
        return None


class _RunHistorySessionStore(_NoopSessionStore):
    def __init__(self, sessions):
        self.sessions = sessions

    async def get_session(self, session_id):
        return self.sessions.get(session_id)


class _RegisterFailingSessionStore(_NoopSessionStore):
    async def register_session(self, **_kwargs):
        raise RuntimeError("acp register backend leaked /private/acp-store.db")


class _CreateSessionFailingClient:
    async def create_session(self, *_args, **_kwargs):
        raise RuntimeError("acp create backend exploded")


class _SuccessfulClient:
    async def create_session(self, *_args, **_kwargs):
        return "session-private-1"

    async def prompt(self, *_args, **_kwargs):
        return {
            "stopReason": "end",
            "content": (
                "Done.\n"
                '<acp-task-completion>{"status":"completed",'
                '"summary":"Implemented dispatch work"}</acp-task-completion>'
            ),
            "usage": {},
        }


class _ArtifactPromotionClient:
    async def create_session(self, *_args, **_kwargs):
        return "session-promotion-1"

    async def prompt(self, *_args, **_kwargs):
        return {
            "stopReason": "end",
            "taskCompletion": {
                "status": "completed",
                "summary": "Brief ready",
                "artifacts": [
                    {
                        "id": "brief-1",
                        "artifact_type": "workspace_brief",
                        "title": "ACP Research Brief",
                        "content": "# Brief\nGrounded answer.",
                        "summary": "Grounded answer.",
                        "source_lineage": {
                            "sources": [
                                {
                                    "source_id": "src-1",
                                    "source_type": "media",
                                    "label": "Transcript",
                                }
                            ]
                        },
                    }
                ],
            },
            "usage": {},
        }


class _MissingCompletionClient:
    async def create_session(self, *_args, **_kwargs):
        return "session-1"

    async def prompt(self, *_args, **_kwargs):
        return {"stopReason": "end", "content": "Done without a structured marker", "usage": {}}


class _MalformedCompletionClient:
    async def create_session(self, *_args, **_kwargs):
        return "session-1"

    async def prompt(self, *_args, **_kwargs):
        return {
            "stopReason": "end",
            "content": '<acp-task-completion>{"status":</acp-task-completion>',
            "usage": {},
        }


class _RejectedCompletionClient:
    async def create_session(self, *_args, **_kwargs):
        return "session-1"

    async def prompt(self, *_args, **_kwargs):
        return {
            "stopReason": "end",
            "taskCompletion": {
                "status": "rejected",
                "summary": "Success criteria were not satisfied",
            },
            "usage": {},
        }


class _PromptFailingClient:
    def __init__(self) -> None:
        """Record best-effort cleanup calls for prompt failure tests."""
        self.closed_sessions: list[str] = []

    async def create_session(self, *_args, **_kwargs):
        return "session-1"

    async def prompt(self, *_args, **_kwargs):
        raise RuntimeError("acp prompt backend exploded")

    async def close_session(self, session_id: str):
        """Capture session cleanup calls without contacting a runner."""
        self.closed_sessions.append(session_id)


class _ReviewerDecisionClient:
    def __init__(self, review_payload):
        self.review_payload = review_payload
        self.create_session_calls = []
        self.prompt_calls = []

    async def create_session(self, *_args, **kwargs):
        self.create_session_calls.append(kwargs)
        return f"session-{len(self.create_session_calls)}"

    async def prompt(self, *_args, **_kwargs):
        self.prompt_calls.append(_args)
        if len(self.prompt_calls) == 1:
            return {
                "stopReason": "end",
                "taskCompletion": {
                    "status": "completed",
                    "summary": "Implementation ready for review",
                },
                "usage": {"input_tokens": 10},
            }
        return {
            "stopReason": "end",
            "reviewDecision": self.review_payload,
            "usage": {"input_tokens": 3},
        }


class _WorkspaceSessionCaptureClient:
    def __init__(self) -> None:
        self.create_session_calls = []

    async def create_session(self, *_args: Any, **kwargs: Any) -> str:
        self.create_session_calls.append({"args": _args, "kwargs": kwargs})
        return "session-workspace-env"

    async def prompt(self, *_args, **_kwargs):
        return {
            "stopReason": "end",
            "taskCompletion": {
                "status": "completed",
                "summary": "Workspace env and MCP server were injected",
            },
            "usage": {},
        }


async def test_canonical_workspace_bridge_creates_linked_execution_workspace(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    db = OrchestrationDB(user_id=1, db_dir=tmp_path)
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    canonical_db = _CanonicalWorkspaceDB({"workspace-alpha": {"id": "workspace-alpha", "name": "Alpha Workspace"}})

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)
    monkeypatch.setattr(orch_mod, "_allowed_workspace_roots", lambda: (tmp_path.resolve(),))

    try:
        response = await orch_mod.ensure_canonical_workspace_bridge(
            orch_mod.CanonicalWorkspaceBridgeRequest(
                canonical_workspace_id="workspace-alpha",
                root_path=str(workspace_root),
                metadata={"existing": "kept"},
            ),
            user=_TestUser(),
            canonical_db=canonical_db,
        )

        assert response.id > 0
        assert response.root_path == str(workspace_root)
        assert response.metadata["existing"] == "kept"
        assert response.metadata["canonical_workspace_id"] == "workspace-alpha"
        assert response.metadata["canonical_workspace_source"] == "research_workspace"
        assert response.metadata["link_status"] == "linked"
        assert response.canonical_workspace.canonical_workspace_id == "workspace-alpha"
        assert response.canonical_workspace.acp_workspace_id == response.id
    finally:
        db.close()


async def test_canonical_workspace_bridge_reuses_existing_link(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    db = OrchestrationDB(user_id=1, db_dir=tmp_path)
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    db.create_workspace(
        name="Linked",
        root_path=str(workspace_root),
        metadata={
            "canonical_workspace_id": "workspace-alpha",
            "canonical_workspace_source": "research_workspace",
            "link_status": "linked",
        },
    )
    canonical_db = _CanonicalWorkspaceDB({"workspace-alpha": {"id": "workspace-alpha", "name": "Alpha Workspace"}})

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)
    monkeypatch.setattr(orch_mod, "_allowed_workspace_roots", lambda: (tmp_path.resolve(),))

    try:
        response = await orch_mod.ensure_canonical_workspace_bridge(
            orch_mod.CanonicalWorkspaceBridgeRequest(
                canonical_workspace_id="workspace-alpha",
                root_path=str(workspace_root),
            ),
            user=_TestUser(),
            canonical_db=canonical_db,
        )

        assert response.name == "Linked"
        assert len(db.list_workspaces()) == 1
    finally:
        db.close()


async def test_canonical_workspace_bridge_links_existing_unlinked_root(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    db = OrchestrationDB(user_id=1, db_dir=tmp_path)
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    existing = db.create_workspace(
        name="Existing Root",
        root_path=str(workspace_root),
        metadata={"owner": "research"},
    )
    canonical_db = _CanonicalWorkspaceDB({"workspace-alpha": {"id": "workspace-alpha", "name": "Alpha Workspace"}})

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)
    monkeypatch.setattr(orch_mod, "_allowed_workspace_roots", lambda: (tmp_path.resolve(),))

    try:
        response = await orch_mod.ensure_canonical_workspace_bridge(
            orch_mod.CanonicalWorkspaceBridgeRequest(
                canonical_workspace_id="workspace-alpha",
                root_path=str(workspace_root),
            ),
            user=_TestUser(),
            canonical_db=canonical_db,
        )

        assert response.id == existing.id
        assert response.metadata["owner"] == "research"
        assert response.metadata["canonical_workspace_id"] == "workspace-alpha"
        assert len(db.list_workspaces()) == 1
    finally:
        db.close()


async def test_canonical_workspace_bridge_rejects_missing_canonical_workspace(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    db = OrchestrationDB(user_id=1, db_dir=tmp_path)
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)
    monkeypatch.setattr(orch_mod, "_allowed_workspace_roots", lambda: (tmp_path.resolve(),))

    try:
        with pytest.raises(HTTPException) as exc_info:
            await orch_mod.ensure_canonical_workspace_bridge(
                orch_mod.CanonicalWorkspaceBridgeRequest(
                    canonical_workspace_id="workspace-missing",
                    root_path=str(workspace_root),
                ),
                user=_TestUser(),
                canonical_db=_CanonicalWorkspaceDB(),
            )

        assert exc_info.value.status_code == 404
        assert db.list_workspaces() == []
    finally:
        db.close()


async def test_canonical_workspace_bridge_requires_allowed_root(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    db = OrchestrationDB(user_id=1, db_dir=tmp_path)
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    canonical_db = _CanonicalWorkspaceDB({"workspace-alpha": {"id": "workspace-alpha", "name": "Alpha Workspace"}})

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)
    monkeypatch.setattr(orch_mod, "_allowed_workspace_roots", lambda: ())

    try:
        with pytest.raises(HTTPException) as exc_info:
            await orch_mod.ensure_canonical_workspace_bridge(
                orch_mod.CanonicalWorkspaceBridgeRequest(
                    canonical_workspace_id="workspace-alpha",
                    root_path=str(workspace_root),
                ),
                user=_TestUser(),
                canonical_db=canonical_db,
            )

        assert exc_info.value.status_code == 503
        assert db.list_workspaces() == []
    finally:
        db.close()


async def test_canonical_workspace_bridge_rejects_root_linked_to_other_workspace(
    monkeypatch,
    tmp_path,
):
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    db = OrchestrationDB(user_id=1, db_dir=tmp_path)
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    db.create_workspace(
        name="Linked Elsewhere",
        root_path=str(workspace_root),
        metadata={
            "canonical_workspace_id": "workspace-other",
            "canonical_workspace_source": "research_workspace",
            "link_status": "linked",
        },
    )
    canonical_db = _CanonicalWorkspaceDB({"workspace-alpha": {"id": "workspace-alpha", "name": "Alpha Workspace"}})

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)
    monkeypatch.setattr(orch_mod, "_allowed_workspace_roots", lambda: (tmp_path.resolve(),))

    try:
        with pytest.raises(HTTPException) as exc_info:
            await orch_mod.ensure_canonical_workspace_bridge(
                orch_mod.CanonicalWorkspaceBridgeRequest(
                    canonical_workspace_id="workspace-alpha",
                    root_path=str(workspace_root),
                ),
                user=_TestUser(),
                canonical_db=canonical_db,
            )

        assert exc_info.value.status_code == 409
        assert exc_info.value.detail["code"] == "canonical_workspace_bridge_conflict"
    finally:
        db.close()


async def test_project_and_task_detail_include_canonical_workspace(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    db = OrchestrationDB(user_id=1, db_dir=tmp_path)
    workspace = db.create_workspace(
        name="Linked",
        root_path=str(tmp_path / "workspace"),
        metadata={
            "canonical_workspace_id": "workspace-alpha",
            "canonical_workspace_source": "research_workspace",
            "link_status": "linked",
        },
    )
    project = db.create_project(name="P1", workspace_id=workspace.id)
    task = db.create_task(project.id, title="T1", description="Dispatch me", agent_type="codex")

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)

    try:
        project_detail = await orch_mod.get_project(project.id, user=_TestUser())
        task_detail = await orch_mod.get_task(task.id, user=_TestUser())

        assert project_detail.workspace.canonical_workspace.canonical_workspace_id == "workspace-alpha"
        assert project_detail.canonical_workspace.canonical_workspace_id == "workspace-alpha"
        assert project_detail.canonical_workspace.acp_workspace_id == workspace.id
        assert task_detail.canonical_workspace.canonical_workspace_id == "workspace-alpha"
        assert task_detail.canonical_workspace.acp_workspace_id == workspace.id
    finally:
        db.close()


async def test_list_projects_filters_by_canonical_workspace(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    db = OrchestrationDB(user_id=1, db_dir=tmp_path)
    alpha_workspace = db.create_workspace(
        name="Alpha execution",
        root_path=str(tmp_path / "alpha"),
        metadata={
            "canonical_workspace_id": "workspace-alpha",
            "canonical_workspace_source": "research_workspace",
            "link_status": "linked",
        },
    )
    beta_workspace = db.create_workspace(
        name="Beta execution",
        root_path=str(tmp_path / "beta"),
        metadata={
            "canonical_workspace_id": "workspace-beta",
            "canonical_workspace_source": "research_workspace",
            "link_status": "linked",
        },
    )
    alpha_project = db.create_project(
        name="Alpha agent work",
        workspace_id=alpha_workspace.id,
    )
    db.create_project(name="Beta agent work", workspace_id=beta_workspace.id)
    metadata_project = db.create_project(
        name="Alpha legacy work",
        metadata={
            "canonical_workspace_id": "workspace-alpha",
            "canonical_workspace_source": "research_workspace",
        },
    )
    db.create_project(name="Unrelated unbound work")

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)

    try:
        results = await orch_mod.list_projects(
            workspace_id=None,
            unbound=False,
            canonical_workspace_id="workspace-alpha",
            canonical_workspace_source="research_workspace",
            user=_TestUser(),
        )

        assert [project.id for project in results] == [
            metadata_project.id,
            alpha_project.id,
        ]
        assert {project.name for project in results} == {
            "Alpha agent work",
            "Alpha legacy work",
        }
        assert all(
            project.canonical_workspace is None
            or project.canonical_workspace.canonical_workspace_id == "workspace-alpha"
            for project in results
        )
    finally:
        db.close()


async def test_list_projects_canonical_filter_normalizes_legacy_source(
    monkeypatch,
    tmp_path,
):
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    db = OrchestrationDB(user_id=1, db_dir=tmp_path)
    workspace = db.create_workspace(
        name="Legacy source link",
        root_path=str(tmp_path / "legacy"),
        metadata={
            "canonical_workspace_id": "workspace-alpha",
            "canonical_workspace_source": "workspace_playground",
            "link_status": "linked",
        },
    )
    project = db.create_project(name="Legacy source work", workspace_id=workspace.id)
    db.create_project(
        name="Wrong source work",
        metadata={
            "canonical_workspace_id": "workspace-alpha",
            "canonical_workspace_source": "other",
        },
    )

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)

    try:
        results = await orch_mod.list_projects(
            workspace_id=None,
            unbound=False,
            canonical_workspace_id="workspace-alpha",
            canonical_workspace_source="research_workspace",
            user=_TestUser(),
        )

        assert [item.id for item in results] == [project.id]
        assert results[0].canonical_workspace.canonical_workspace_source == "research_workspace"
    finally:
        db.close()


async def test_dispatch_run_inherits_trusted_root_from_canonical_bridge(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    db = OrchestrationDB(user_id=1, db_dir=tmp_path)
    workspace_root = tmp_path / "workspace"
    (workspace_root / "src").mkdir(parents=True)
    workspace = db.create_workspace(
        name="Linked",
        root_path=str(workspace_root),
        metadata={
            "canonical_workspace_id": "workspace-alpha",
            "canonical_workspace_source": "research_workspace",
            "link_status": "linked",
        },
    )
    project = db.create_project(name="P1", workspace_id=workspace.id)
    task = db.create_task(project.id, title="T1", description="Dispatch me", agent_type="codex")
    client = _WorkspaceSessionCaptureClient()

    async def fake_store():
        return _NoopSessionStore()

    async def fake_client():
        return client

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)
    monkeypatch.setattr(orch_mod, "_allowed_workspace_roots", lambda: (tmp_path.resolve(),))
    monkeypatch.setattr(
        "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
        fake_store,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client",
        fake_client,
    )

    try:
        result = await orch_mod.dispatch_run(
            task.id,
            orch_mod.RunDispatchRequest(cwd="src"),
            user=_TestUser(),
        )

        assert result["status"] == TaskStatus.COMPLETE
        assert client.create_session_calls[0]["args"][0] == str(workspace_root / "src")

        escape_task = db.create_task(
            project.id,
            title="T2",
            description="Reject escaped cwd",
            agent_type="codex",
        )
        with pytest.raises(HTTPException) as exc_info:
            await orch_mod.dispatch_run(
                escape_task.id,
                orch_mod.RunDispatchRequest(cwd="../outside"),
                user=_TestUser(),
            )
        assert exc_info.value.status_code == 403
    finally:
        db.close()


def _clear_acp_audit_events() -> None:
    from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as acp_mod

    with acp_mod._ACP_AUDIT_LOCK:
        acp_mod._ACP_AUDIT_EVENTS.clear()


def _acp_audit_events_for_task(task_id: int) -> list[dict]:
    from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as acp_mod

    with acp_mod._ACP_AUDIT_LOCK:
        return [
            dict(event) for event in acp_mod._ACP_AUDIT_EVENTS if event.get("metadata", {}).get("task_id") == task_id
        ]


async def _build_dispatch_task(tmp_path):
    db = OrchestrationDB(user_id=1, db_dir=tmp_path)
    project = db.create_project(name="P1")
    task = db.create_task(project.id, title="T1", description="Dispatch me", agent_type="codex")
    return db, task


@pytest.fixture
async def mounted_orchestration(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    db = OrchestrationDB(user_id=1, db_dir=tmp_path)
    app = FastAPI()
    app.include_router(orch_mod.router)
    app.dependency_overrides[orch_mod.get_request_user] = _TestUser
    app.dependency_overrides[orch_mod.get_chacha_db_for_user] = lambda: None
    monkeypatch.setattr(orch_mod._db_factory, "get_orchestration_db", lambda _owner: db)

    async def session_store():
        return _NoopSessionStore()

    monkeypatch.setattr(
        "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store", session_store
    )
    _clear_acp_audit_events()
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
            yield db, http
    finally:
        db.close()
        _clear_acp_audit_events()


def _finished_producer_for_manual_review(db, task_id):
    """Store a completed production run in the review gate."""
    task = db.get_task(task_id)
    if task.status != TaskStatus.IN_PROGRESS:
        db.transition_task(task_id, TaskStatus.IN_PROGRESS)
    run = db.create_run(task_id, session_id="existing-producer")
    db.complete_run(run.id, result_summary="Ready for manual review")
    db.transition_task(task_id, TaskStatus.REVIEW)


async def test_mounted_concurrent_review_returns_one_conflict_and_one_audit_row(
    mounted_orchestration, monkeypatch,
):
    db, http = mounted_orchestration
    project = db.create_project("Project")
    task = db.create_task(project.id, "Task")
    _finished_producer_for_manual_review(db, task.id)
    ready = Barrier(2, timeout=5)
    now_iso = Orchestration_DB._now_iso

    def before_write():
        ready.wait()
        return now_iso()

    url = f"/agent-orchestration/tasks/{task.id}/review"
    with monkeypatch.context() as staged:
        staged.setattr(Orchestration_DB, "_now_iso", before_write)
        responses = await asyncio.gather(
            http.post(url, json={"approved": True, "feedback": "Ready"}),
            http.post(url, json={"approved": False, "feedback": "Revise"}),
        )
    assert sorted(response.status_code for response in responses) == [200, 409]  # nosec B101
    winner = next(response.json() for response in responses if response.status_code == 200)
    assert winner["review_count"] == 1  # nosec B101
    history = db.list_reviews(task.id)
    assert len(history) == 1 and history[0] == winner["reviews"][0]  # nosec B101
    decisions = [
        event for event in _acp_audit_events_for_task(task.id)
        if event["action"] == "orchestration_review_decision"
    ]
    assert len(decisions) == 1 and decisions[0]["metadata"]["approved"] == history[0]["approved"]  # nosec B101

    other = db.create_task(project.id, "Independent task")
    _finished_producer_for_manual_review(db, other.id)
    assert db.submit_review(other.id, True).status == TaskStatus.COMPLETE  # nosec B101


@pytest.fixture
async def dispatch_admission(mounted_orchestration, monkeypatch, tmp_path):
    """Run HTTP dispatch through real claim and session stores with a controllable runner."""
    from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
    from tldw_Server_API.app.services.admin_acp_sessions_service import ACPSessionStore

    class Runner(_WorkspaceSessionCaptureClient):
        def __init__(self):
            super().__init__()
            self.opened = []
            self.closed = []
            self.prompted = []
            self.before_open = None

        async def create_session(self, *args, **kwargs):
            await super().create_session(*args, **kwargs)
            if self.before_open is not None:
                await self.before_open()
            session_id = f"session-{len(self.opened)}"
            self.opened.append(session_id)
            return session_id

        async def close_session(self, session_id):
            self.closed.append(session_id)

        async def prompt(self, session_id, *args, **kwargs):
            self.prompted.append(session_id)
            return await super().prompt(session_id, *args, **kwargs)

    runner = Runner()
    sessions = ACPSessionsDB(str(tmp_path / "sessions.db"))
    store = ACPSessionStore(db=sessions)
    store.configure_quotas(max_concurrent_per_user=1)

    async def get_client():
        return runner

    async def get_store():
        return store

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client", get_client)
    monkeypatch.setattr("tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store", get_store)
    try:
        yield *mounted_orchestration, store, runner
    finally:
        sessions.close()


async def test_dispatch_preflight_preserves_task_and_allows_retry(dispatch_admission, monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch

    db, http, store, runner = dispatch_admission
    root = tmp_path / "workspace"
    (root / "src").mkdir(parents=True)
    monkeypatch.setattr(orch, "_allowed_workspace_roots", lambda: (tmp_path.resolve(),))
    workspace = db.create_workspace(name="Linked", root_path=str(root))
    project = db.create_project("Project", workspace_id=workspace.id)
    task = db.create_task(project.id, "Task", agent_type="codex")
    blocked = db.create_task(project.id, "Dependent", dependency_id=task.id)
    await store.register_session("occupied", 1)
    url = f"/agent-orchestration/tasks/{task.id}/run"
    dependency = await http.post(f"/agent-orchestration/tasks/{blocked.id}/run", json={})
    assert dependency.status_code == 409
    assert db.get_task(blocked.id) == blocked and not db.list_runs(blocked.id)
    escaped = await http.post(url, json={"cwd": "../outside"})
    assert escaped.status_code == 403
    assert db.get_task(task.id) == task and not db.list_runs(task.id)
    full = await http.post(url, json={"cwd": "src"})
    assert full.status_code == 429 and full.json()["detail"]["code"] == "quota_exceeded"
    assert db.get_task(task.id) == task and not db.list_runs(task.id)
    assert runner.create_session_calls == []
    await store.close_session("occupied")
    accepted = await http.post(url, json={"cwd": "src"})
    assert accepted.status_code == 200
    assert runner.create_session_calls[0]["args"][0] == str(root / "src")
    assert len(db.list_runs(task.id)) == 1


@pytest.mark.parametrize("status_code", [403, 429])
async def test_dispatch_restores_unbound_claim_on_late_refusal(dispatch_admission, status_code):
    db, http, _, runner = dispatch_admission
    task = db.create_task(db.create_project("Project").id, "Task", agent_type="codex")

    async def reject():
        raise HTTPException(status_code=status_code, detail="admission rejected")

    runner.before_open = reject
    url = f"/agent-orchestration/tasks/{task.id}/run"
    rejected = await http.post(url, json={})
    assert rejected.status_code == status_code
    assert db.get_task(task.id).status == task.status and not db.list_runs(task.id)
    runner.before_open = None
    assert (await http.post(url, json={})).status_code == 200


async def test_dispatch_competes_for_last_session_and_loser_can_retry(dispatch_admission):
    """Both requests pass the optimistic check before either session can be registered."""
    db, http, store, runner = dispatch_admission
    project = db.create_project("Project")
    tasks = [db.create_task(project.id, name, agent_type="codex") for name in ("One", "Two")]
    await store.register_session("other-owner", 2)
    both_opening = asyncio.Event()

    async def synchronize():
        if len(runner.create_session_calls) == 2:
            both_opening.set()
        await asyncio.wait_for(both_opening.wait(), 5)

    runner.before_open = synchronize
    urls = [f"/agent-orchestration/tasks/{task.id}/run" for task in tasks]
    responses = await asyncio.gather(*(http.post(url, json={}) for url in urls))
    assert sorted(response.status_code for response in responses) == [200, 429]
    lost = next(i for i, response in enumerate(responses) if response.status_code == 429)
    assert responses[lost].json()["detail"]["code"] == "quota_exceeded"
    assert db.get_task(tasks[lost].id).status == TaskStatus.TODO
    assert db.list_runs(tasks[lost].id) == []
    winner, = db.list_runs(tasks[1 - lost].id)
    assert runner.prompted == [winner.session_id]
    assert runner.closed == [sid for sid in runner.opened if sid != winner.session_id]
    assert (await store.get_session("other-owner")).status == "active"
    await store.close_session(winner.session_id)
    assert (await http.post(urls[lost], json={})).status_code == 200
    assert len(db.list_runs(tasks[lost].id)) == 1


async def test_mounted_dispatch_fences_competitor_while_opening_session(mounted_orchestration, monkeypatch):
    db, http = mounted_orchestration
    project = db.create_project("Project")
    task = db.create_task(project.id, "Task", agent_type="codex")
    entered, resume = asyncio.Event(), asyncio.Event()

    class StagedClient(_WorkspaceSessionCaptureClient):
        async def create_session(self, *args, **kwargs):
            result = await super().create_session(*args, **kwargs)
            if len(self.create_session_calls) == 1:
                entered.set()
                await resume.wait()
            return result

    client = StagedClient()

    async def get_client():
        return client

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client", get_client
    )
    url = f"/agent-orchestration/tasks/{task.id}/run"
    first = asyncio.create_task(http.post(url, json={}))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        second = await asyncio.wait_for(http.post(url, json={}), 5)
    finally:
        resume.set()
        accepted = await first

    assert (accepted.status_code, second.status_code) == (200, 409)  # nosec B101
    assert len(client.create_session_calls) == len(db.list_runs(task.id)) == 1  # nosec B101


async def test_mounted_manual_vote_cannot_overtake_an_opening_review_session(mounted_orchestration, monkeypatch):
    db, http = mounted_orchestration
    project = db.create_project("Project")
    task = db.create_task(project.id, "Task", agent_type="codex", reviewer_agent_type="reviewer")
    entered, resume = asyncio.Event(), asyncio.Event()

    class StagedReviewer(_ReviewerDecisionClient):
        async def create_session(self, *args, **kwargs):
            session_id = await super().create_session(*args, **kwargs)
            if len(self.create_session_calls) == 2:
                entered.set()
                await resume.wait()
            return session_id

    client = StagedReviewer({"approved": True, "feedback": "Ready"})

    async def get_client():
        return client

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client", get_client
    )
    url = f"/agent-orchestration/tasks/{task.id}"
    dispatch = asyncio.create_task(http.post(url + "/run", json={}))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        manual = await http.post(url + "/review", json={"approved": False, "feedback": "Revise"})
    finally:
        resume.set()
        automatic = await dispatch

    assert (manual.status_code, automatic.status_code) == (409, 200)  # nosec B101
    assert [r["feedback"] for r in db.list_reviews(task.id)] == ["Ready"]  # nosec B101


async def test_cancelled_session_open_releases_the_claim(mounted_orchestration, monkeypatch):
    db, http = mounted_orchestration
    project = db.create_project("Project")
    task = db.create_task(project.id, "Task", agent_type="codex")
    entered = asyncio.Event()

    class OpeningClient(_WorkspaceSessionCaptureClient):
        async def create_session(self, *args, **kwargs):
            entered.set()
            await asyncio.Future()

    async def get_client():
        return OpeningClient()

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client", get_client
    )
    url = f"/agent-orchestration/tasks/{task.id}/run"
    request = asyncio.create_task(http.post(url, json={}))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        assert db.has_running_run(task.id)  # nosec B101
    finally:
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request

    assert db.get_task(task.id).status == TaskStatus.TRIAGE  # nosec B101
    assert db.list_runs(task.id) == []  # nosec B101


async def test_mounted_manual_rejection_requeues_the_completed_attempt(mounted_orchestration, monkeypatch):
    db, http = mounted_orchestration
    project = db.create_project("Project")
    task = db.create_task(project.id, "Task", agent_type="codex", reviewer_agent_type="reviewer")
    _finished_producer_for_manual_review(db, task.id)
    url = f"/agent-orchestration/tasks/{task.id}"
    rejected = await http.post(url + "/review", json={"approved": False, "feedback": "Try again"})
    assert rejected.status_code == 200 and rejected.json()["status"] == TaskStatus.IN_PROGRESS  # nosec B101

    async def get_client():
        return _ReviewerDecisionClient({"approved": True, "feedback": "Ready now"})

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client", get_client
    )
    accepted = await http.post(url + "/run", json={})

    assert accepted.status_code == 200 and accepted.json()["status"] == TaskStatus.COMPLETE  # nosec B101
    assert [row["feedback"] for row in db.list_reviews(task.id)] == ["Try again", "Ready now"]  # nosec B101
    assert [run.status.value for run in db.list_runs(task.id)] == ["completed"] * 3  # nosec B101
    assert sum(  # nosec B101
        e["action"] == "orchestration_task_requeued" for e in _acp_audit_events_for_task(task.id)
    ) == 1


async def test_task_completion_signal_rejects_multiple_markers():
    """Completion validation should require exactly one structured marker."""
    from tldw_Server_API.app.core.Agent_Orchestration.completion_signals import (
        CompletionSignalValidationError,
        validate_task_completion_signal,
    )

    with pytest.raises(CompletionSignalValidationError) as exc_info:
        validate_task_completion_signal(
            {
                "content": (
                    '<acp-task-completion>{"status":"completed","summary":"one"}</acp-task-completion>'
                    '<acp-task-completion>{"status":"rejected","summary":"two"}</acp-task-completion>'
                )
            }
        )

    assert exc_info.value.reason == "multiple"


async def test_task_completion_signal_rejects_too_many_artifacts():
    """Completion validation should bound agent-provided artifact fanout."""
    from tldw_Server_API.app.core.Agent_Orchestration.completion_signals import (
        CompletionSignalValidationError,
        validate_task_completion_signal,
    )

    with pytest.raises(CompletionSignalValidationError) as exc_info:
        validate_task_completion_signal(
            {
                "taskCompletion": {
                    "status": "completed",
                    "summary": "too many artifacts",
                    "artifacts": [{} for _ in range(21)],
                }
            }
        )

    assert exc_info.value.reason == "too_many_artifacts"


async def test_task_completion_signal_rejects_oversized_direct_dict_payload():
    """Direct dict signals should be size bounded like marker JSON strings."""
    from tldw_Server_API.app.core.Agent_Orchestration.completion_signals import (
        MAX_COMPLETION_SIGNAL_JSON_CHARS,
        CompletionSignalValidationError,
        validate_task_completion_signal,
    )

    with pytest.raises(CompletionSignalValidationError) as exc_info:
        validate_task_completion_signal(
            {
                "taskCompletion": {
                    "status": "completed",
                    "summary": "x" * (MAX_COMPLETION_SIGNAL_JSON_CHARS + 1),
                }
            }
        )

    assert exc_info.value.reason == "too_large"


async def test_task_completion_signal_rejects_oversized_summary():
    """Completion summaries should have an explicit bound below full JSON size."""
    from tldw_Server_API.app.core.Agent_Orchestration.completion_signals import (
        MAX_COMPLETION_SUMMARY_CHARS,
        CompletionSignalValidationError,
        validate_task_completion_signal,
    )

    with pytest.raises(CompletionSignalValidationError) as exc_info:
        validate_task_completion_signal(
            {
                "taskCompletion": {
                    "status": "completed",
                    "summary": "x" * (MAX_COMPLETION_SUMMARY_CHARS + 1),
                }
            }
        )

    assert exc_info.value.reason == "summary_too_large"


async def test_review_decision_signal_rejects_multiple_markers():
    """Reviewer validation should require exactly one structured marker."""
    from tldw_Server_API.app.core.Agent_Orchestration.completion_signals import (
        ReviewDecisionValidationError,
        validate_review_decision_signal,
    )

    with pytest.raises(ReviewDecisionValidationError) as exc_info:
        validate_review_decision_signal(
            {
                "content": (
                    '<acp-review-decision>{"approved":true,"feedback":"pass"}</acp-review-decision>'
                    '<acp-review-decision>{"approved":false,"feedback":"fail"}</acp-review-decision>'
                )
            }
        )

    assert exc_info.value.reason == "multiple"


async def test_review_decision_signal_rejects_oversized_feedback():
    """Reviewer feedback should have an explicit bound."""
    from tldw_Server_API.app.core.Agent_Orchestration.completion_signals import (
        MAX_REVIEW_FEEDBACK_CHARS,
        ReviewDecisionValidationError,
        validate_review_decision_signal,
    )

    with pytest.raises(ReviewDecisionValidationError) as exc_info:
        validate_review_decision_signal(
            {
                "reviewDecision": {
                    "approved": False,
                    "feedback": "x" * (MAX_REVIEW_FEEDBACK_CHARS + 1),
                }
            }
        )

    assert exc_info.value.reason == "feedback_too_large"


def _capture_endpoint_log(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Collect endpoint log calls in an isolated recorder for this test."""
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    captured = MagicMock()
    monkeypatch.setattr(orch_mod, "logger", captured)
    return captured


async def test_dispatch_run_sanitizes_create_session_failure(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    db, task = await _build_dispatch_task(tmp_path)

    async def fake_store():
        return _NoopSessionStore()

    async def fake_client():
        return _CreateSessionFailingClient()

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)
    fake_logger = _capture_endpoint_log(monkeypatch)
    monkeypatch.setattr(
        "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
        fake_store,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client",
        fake_client,
    )

    try:
        with pytest.raises(HTTPException) as exc_info:
            await orch_mod.dispatch_run(
                task.id,
                orch_mod.RunDispatchRequest(),
                user=_TestUser(),
            )

        assert exc_info.value.status_code == 502
        assert exc_info.value.detail == "Failed to create ACP session"
        assert db.list_runs(task.id) == []
        assert db.get_task(task.id).status == TaskStatus.TRIAGE
        fake_logger.exception.assert_called_once_with("Failed to create ACP session")
    finally:
        db.close()


async def test_dispatch_run_sanitizes_register_session_warning(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    db = OrchestrationDB(user_id=1, db_dir=tmp_path)
    project = db.create_project(name="P1")
    task = db.create_task(
        project.id,
        title="T1",
        description="Dispatch me",
        agent_type="codex",
    )

    async def fake_store():
        return _RegisterFailingSessionStore()

    async def fake_client():
        return _SuccessfulClient()

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)
    fake_logger = _capture_endpoint_log(monkeypatch)
    monkeypatch.setattr(
        "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
        fake_store,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client",
        fake_client,
    )

    try:
        result = await orch_mod.dispatch_run(
            task.id,
            orch_mod.RunDispatchRequest(),
            user=_TestUser(),
        )

        assert result["task_id"] == task.id
        assert result["status"] == TaskStatus.COMPLETE
        runs = db.list_runs(task.id)
        assert runs[0].status.value == "completed"
        assert runs[0].result_summary == "Implemented dispatch work"
        fake_logger.warning.assert_called_once_with("Failed to register orchestration ACP session")
    finally:
        db.close()


async def test_dispatch_run_reviewer_agent_approval_completes_and_records_review(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    db = OrchestrationDB(user_id=1, db_dir=tmp_path)
    project = db.create_project(name="P1")
    task = db.create_task(
        project.id,
        title="T1",
        description="Dispatch me",
        agent_type="codex",
        reviewer_agent_type="reviewer",
    )
    client = _ReviewerDecisionClient({"approved": True, "feedback": "Meets the success criteria"})
    _clear_acp_audit_events()

    async def fake_store():
        return _NoopSessionStore()

    async def fake_client():
        return client

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)
    monkeypatch.setattr(
        "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
        fake_store,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client",
        fake_client,
    )

    try:
        result = await orch_mod.dispatch_run(
            task.id,
            orch_mod.RunDispatchRequest(),
            user=_TestUser(),
        )

        assert result["status"] == TaskStatus.COMPLETE
        assert [call["agent_type"] for call in client.create_session_calls] == [
            "codex",
            "reviewer",
        ]
        reviews = db.list_reviews(task.id)
        assert len(reviews) == 1
        assert reviews[0]["approved"] is True
        assert reviews[0]["feedback"] == "Meets the success criteria"
        assert reviews[0]["reviewer"] == "reviewer"
        detail = await orch_mod.get_task(task.id, user=_TestUser())
        assert detail.reviews == reviews
        runs = db.list_runs(task.id)
        assert [run.agent_type for run in runs] == ["reviewer", "codex"]
        assert all(run.status.value == "completed" for run in runs)
        audit_actions = [event["action"] for event in _acp_audit_events_for_task(task.id)]
        assert audit_actions == [
            "orchestration_dispatch_started",
            "orchestration_task_completed",
            "orchestration_review_started",
            "orchestration_review_decision",
            "orchestration_task_finalized",
        ]
        serialized = json.dumps(_acp_audit_events_for_task(task.id))
        assert "Dispatch me" not in serialized
        assert "Meets the success criteria" not in serialized
    finally:
        _clear_acp_audit_events()
        db.close()


async def test_dispatch_run_reviewer_agent_rejection_retries_with_history(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    db = OrchestrationDB(user_id=1, db_dir=tmp_path)
    project = db.create_project(name="P1")
    task = db.create_task(
        project.id,
        title="T1",
        description="Dispatch me",
        agent_type="codex",
        reviewer_agent_type="reviewer",
        max_review_attempts=2,
    )
    client = _ReviewerDecisionClient({"approved": False, "feedback": "Missing required tests"})
    _clear_acp_audit_events()

    async def fake_store():
        return _NoopSessionStore()

    async def fake_client():
        return client

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)
    monkeypatch.setattr(
        "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
        fake_store,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client",
        fake_client,
    )

    try:
        result = await orch_mod.dispatch_run(
            task.id,
            orch_mod.RunDispatchRequest(),
            user=_TestUser(),
        )

        assert result["status"] == TaskStatus.IN_PROGRESS
        updated_task = db.get_task(task.id)
        assert updated_task.review_count == 1
        reviews = db.list_reviews(task.id)
        assert reviews[0]["approved"] is False
        assert reviews[0]["feedback"] == "Missing required tests"
        detail = await orch_mod.get_task(task.id, user=_TestUser())
        assert detail.reviews == reviews
        audit_actions = [event["action"] for event in _acp_audit_events_for_task(task.id)]
        assert "orchestration_task_requeued" in audit_actions
        serialized = json.dumps(_acp_audit_events_for_task(task.id))
        assert "Missing required tests" not in serialized
    finally:
        _clear_acp_audit_events()
        db.close()


async def test_dispatch_run_allows_retry_after_rejected_review(monkeypatch, tmp_path):
    """Rejected reviewer feedback should allow a later dispatch after runs are terminal."""
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    db = OrchestrationDB(user_id=1, db_dir=tmp_path)
    project = db.create_project(name="P1")
    task = db.create_task(
        project.id,
        title="T1",
        description="Dispatch me",
        agent_type="codex",
        reviewer_agent_type="reviewer",
        max_review_attempts=3,
    )
    client_holder = {"client": _ReviewerDecisionClient({"approved": False, "feedback": "Needs another pass"})}

    async def fake_store():
        """Return a store that accepts quota and session registration."""
        return _NoopSessionStore()

    async def fake_client():
        """Return the mutable fake client for each dispatch attempt."""
        return client_holder["client"]

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)
    monkeypatch.setattr(
        "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
        fake_store,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client",
        fake_client,
    )

    try:
        first = await orch_mod.dispatch_run(
            task.id,
            orch_mod.RunDispatchRequest(),
            user=_TestUser(),
        )
        assert first["status"] == TaskStatus.IN_PROGRESS

        client_holder["client"] = _ReviewerDecisionClient({"approved": True, "feedback": "Ready now"})
        second = await orch_mod.dispatch_run(
            task.id,
            orch_mod.RunDispatchRequest(),
            user=_TestUser(),
        )

        assert second["status"] == TaskStatus.COMPLETE
        runs = db.list_runs(task.id)
        assert len(runs) == 4
        assert all(run.status.value == "completed" for run in runs)
        assert [review["approved"] for review in db.list_reviews(task.id)] == [False, True]
    finally:
        db.close()


async def test_dispatch_run_rejects_duplicate_active_run(monkeypatch, tmp_path):
    """A task with an existing running run should reject duplicate dispatch."""
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    db, task = await _build_dispatch_task(tmp_path)
    db.transition_task(task.id, TaskStatus.IN_PROGRESS)
    db.create_run(task.id, agent_type="codex", session_id="active-session")
    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)

    try:
        with pytest.raises(HTTPException) as exc_info:
            await orch_mod.dispatch_run(
                task.id,
                orch_mod.RunDispatchRequest(),
                user=_TestUser(),
            )

        assert exc_info.value.status_code == 409
        assert exc_info.value.detail == "Task already has a running run"
    finally:
        db.close()


async def test_dispatch_run_reviewer_agent_rejection_max_attempts_triages(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    db = OrchestrationDB(user_id=1, db_dir=tmp_path)
    project = db.create_project(name="P1")
    task = db.create_task(
        project.id,
        title="T1",
        description="Dispatch me",
        agent_type="codex",
        reviewer_agent_type="reviewer",
        max_review_attempts=1,
    )
    client = _ReviewerDecisionClient({"approved": False, "feedback": "Still fails review"})
    _clear_acp_audit_events()

    async def fake_store():
        return _NoopSessionStore()

    async def fake_client():
        return client

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)
    monkeypatch.setattr(
        "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
        fake_store,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client",
        fake_client,
    )

    try:
        result = await orch_mod.dispatch_run(
            task.id,
            orch_mod.RunDispatchRequest(),
            user=_TestUser(),
        )

        assert result["status"] == TaskStatus.TRIAGE
        detail = await orch_mod.get_task(task.id, user=_TestUser())
        assert detail.review_count == 1
        assert detail.reviews[0]["feedback"] == "Still fails review"
        assert detail.runs[0]["agent_type"] == "reviewer"
        assert detail.runs[0]["result_summary"] == "Still fails review"
        audit_actions = [event["action"] for event in _acp_audit_events_for_task(task.id)]
        assert "orchestration_task_triaged" in audit_actions
        serialized = json.dumps(_acp_audit_events_for_task(task.id))
        assert "Still fails review" not in serialized
    finally:
        _clear_acp_audit_events()
        db.close()


async def test_dispatch_run_valid_completion_without_reviewer_completes_task(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    db, task = await _build_dispatch_task(tmp_path)

    async def fake_store():
        return _NoopSessionStore()

    async def fake_client():
        return _SuccessfulClient()

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)
    monkeypatch.setattr(
        "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
        fake_store,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client",
        fake_client,
    )

    try:
        result = await orch_mod.dispatch_run(
            task.id,
            orch_mod.RunDispatchRequest(),
            user=_TestUser(),
        )

        assert result["status"] == TaskStatus.COMPLETE
        updated_task = db.get_task(task.id)
        assert updated_task.status == TaskStatus.COMPLETE
        runs = db.list_runs(task.id)
        assert runs[0].status.value == "completed"
        assert runs[0].result_summary == "Implemented dispatch work"
    finally:
        db.close()


async def test_dispatch_run_promotes_completion_artifact_to_canonical_workspace(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    db = OrchestrationDB(user_id=1, db_dir=tmp_path)
    note_db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="user-1")
    note_db.workspace_store.upsert_workspace("workspace-alpha", "Alpha Workspace")
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    workspace = db.create_workspace(
        name="Linked",
        root_path=str(workspace_root),
        metadata={
            "canonical_workspace_id": "workspace-alpha",
            "canonical_workspace_source": "research_workspace",
            "link_status": "linked",
        },
    )
    project = db.create_project(name="P1", workspace_id=workspace.id)
    task = db.create_task(project.id, title="T1", description="Create a brief", agent_type="codex")
    client = _ArtifactPromotionClient()

    async def fake_store():
        return _NoopSessionStore()

    async def fake_client():
        return client

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)
    monkeypatch.setattr(
        "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
        fake_store,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client",
        fake_client,
    )
    monkeypatch.setattr(orch_mod, "_allowed_workspace_roots", lambda: (tmp_path.resolve(),))

    try:
        result = await orch_mod.dispatch_run(
            task.id,
            orch_mod.RunDispatchRequest(),
            user=_TestUser(),
            canonical_db=note_db,
        )

        assert result["status"] == TaskStatus.COMPLETE
        assert result["artifact_promotion"] == {
            "created_artifact_ids": ["brief-1"],
            "updated_artifact_ids": [],
            "skipped": [],
            "errors": [],
        }
        [artifact] = note_db.workspace_store.list_workspace_artifacts("workspace-alpha")
        assert artifact["id"] == "brief-1"
        assert artifact["review_state"] == "accepted"
        assert artifact["producer_metadata"]["producer_type"] == "acp"
        assert artifact["producer_metadata"]["run_id"] == str(result["run_id"])
        assert artifact["producer_metadata"]["session_id"] == "session-promotion-1"
        assert artifact["source_lineage"]["sources"][0]["source_id"] == "src-1"
    finally:
        note_db.close_all_connections()
        db.close()


async def test_dispatch_run_reports_artifact_promotion_failure_without_rolling_back_task(
    monkeypatch,
    tmp_path,
):
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    db = OrchestrationDB(user_id=1, db_dir=tmp_path)
    note_db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="user-1")
    note_db.workspace_store.upsert_workspace("workspace-alpha", "Alpha Workspace")
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    workspace = db.create_workspace(
        name="Linked",
        root_path=str(workspace_root),
        metadata={
            "canonical_workspace_id": "workspace-alpha",
            "canonical_workspace_source": "research_workspace",
            "link_status": "linked",
        },
    )
    project = db.create_project(name="P1", workspace_id=workspace.id)
    task = db.create_task(project.id, title="T1", description="Create a brief", agent_type="codex")
    client = _ArtifactPromotionClient()

    async def fake_store():
        return _NoopSessionStore()

    async def fake_client():
        return client

    def failing_promotion(*_args, **_kwargs):
        raise RuntimeError("promotion backend unavailable")

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)
    monkeypatch.setattr(
        "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
        fake_store,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client",
        fake_client,
    )
    monkeypatch.setattr(orch_mod, "_allowed_workspace_roots", lambda: (tmp_path.resolve(),))
    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.artifact_promotion.promote_acp_completion_artifacts", failing_promotion)

    try:
        result = await orch_mod.dispatch_run(
            task.id,
            orch_mod.RunDispatchRequest(),
            user=_TestUser(),
            canonical_db=note_db,
        )

        assert result["status"] == TaskStatus.COMPLETE
        assert result["artifact_promotion"] == {
            "created_artifact_ids": [],
            "updated_artifact_ids": [],
            "skipped": [],
            "errors": [{"artifact_id": "all", "reason": "promotion_failed"}],
        }
        updated_task = db.get_task(task.id)
        assert updated_task.status == TaskStatus.COMPLETE
        assert note_db.workspace_store.list_workspace_artifacts("workspace-alpha") == []
    finally:
        note_db.close_all_connections()
        db.close()


async def test_dispatch_run_injects_workspace_env_and_mcp_servers(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    db = OrchestrationDB(user_id=1, db_dir=tmp_path)
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    workspace = db.create_workspace(
        name="Workspace",
        root_path=str(workspace_root),
        env_vars={"WORKSPACE_TOKEN": "abc"},
    )
    db.create_workspace_mcp_server(
        workspace.id,
        server_name="workspace-files",
        server_type="stdio",
        command="workspace-mcp",
        args=["--root", "."],
        env={"MCP_TOKEN": "xyz"},
    )
    project = db.create_project(name="P1", workspace_id=workspace.id)
    task = db.create_task(project.id, title="T1", description="Dispatch me", agent_type="codex")
    client = _WorkspaceSessionCaptureClient()

    async def fake_store():
        return _NoopSessionStore()

    async def fake_client():
        return client

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)
    monkeypatch.setattr(
        "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
        fake_store,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client",
        fake_client,
    )
    monkeypatch.setattr(
        orch_mod,
        "_resolve_dispatch_cwd",
        lambda raw_cwd, *, workspace_root=None: workspace_root or raw_cwd,
    )

    try:
        result = await orch_mod.dispatch_run(
            task.id,
            orch_mod.RunDispatchRequest(),
            user=_TestUser(),
        )

        assert result["status"] == TaskStatus.COMPLETE
        assert client.create_session_calls[0]["kwargs"]["session_env"] == {"WORKSPACE_TOKEN": "abc"}
        assert client.create_session_calls[0]["kwargs"]["mcp_servers"] == [
            {
                "name": "workspace-files",
                "type": "stdio",
                "command": "workspace-mcp",
                "args": ["--root", "."],
                "env": {"MCP_TOKEN": "xyz"},
            }
        ]
    finally:
        db.close()


async def test_dispatch_run_requires_completion_signal(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    db, task = await _build_dispatch_task(tmp_path)

    async def fake_store():
        return _NoopSessionStore()

    async def fake_client():
        return _MissingCompletionClient()

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)
    monkeypatch.setattr(
        "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
        fake_store,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client",
        fake_client,
    )

    try:
        with pytest.raises(HTTPException) as exc_info:
            await orch_mod.dispatch_run(
                task.id,
                orch_mod.RunDispatchRequest(),
                user=_TestUser(),
            )

        assert exc_info.value.status_code == 502
        assert exc_info.value.detail == "ACP completion signal invalid"
        updated_task = db.get_task(task.id)
        assert updated_task.status == TaskStatus.TRIAGE
        runs = db.list_runs(task.id)
        assert runs[0].status.value == "failed"
        assert runs[0].error == "completion_signal_invalid"
    finally:
        db.close()


async def test_dispatch_run_rejects_malformed_completion_signal(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    db, task = await _build_dispatch_task(tmp_path)

    async def fake_store():
        return _NoopSessionStore()

    async def fake_client():
        return _MalformedCompletionClient()

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)
    monkeypatch.setattr(
        "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
        fake_store,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client",
        fake_client,
    )

    try:
        with pytest.raises(HTTPException) as exc_info:
            await orch_mod.dispatch_run(
                task.id,
                orch_mod.RunDispatchRequest(),
                user=_TestUser(),
            )

        assert exc_info.value.status_code == 502
        updated_task = db.get_task(task.id)
        assert updated_task.status == TaskStatus.TRIAGE
        runs = db.list_runs(task.id)
        assert runs[0].status.value == "failed"
        assert runs[0].error == "completion_signal_invalid"
    finally:
        db.close()


async def test_dispatch_run_rejects_rejected_completion_signal(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    db, task = await _build_dispatch_task(tmp_path)

    async def fake_store():
        return _NoopSessionStore()

    async def fake_client():
        return _RejectedCompletionClient()

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)
    monkeypatch.setattr(
        "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
        fake_store,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client",
        fake_client,
    )

    try:
        with pytest.raises(HTTPException) as exc_info:
            await orch_mod.dispatch_run(
                task.id,
                orch_mod.RunDispatchRequest(),
                user=_TestUser(),
            )

        assert exc_info.value.status_code == 502
        updated_task = db.get_task(task.id)
        assert updated_task.status == TaskStatus.TRIAGE
        runs = db.list_runs(task.id)
        assert runs[0].status.value == "failed"
        assert runs[0].error == "completion_signal_invalid"
    finally:
        db.close()


async def test_dispatch_run_sanitizes_prompt_failure(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    db, task = await _build_dispatch_task(tmp_path)
    client = _PromptFailingClient()

    async def fake_store():
        return _NoopSessionStore()

    async def fake_client():
        return client

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)
    fake_logger = _capture_endpoint_log(monkeypatch)
    monkeypatch.setattr(
        "tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store",
        fake_store,
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client",
        fake_client,
    )

    try:
        with pytest.raises(HTTPException) as exc_info:
            await orch_mod.dispatch_run(
                task.id,
                orch_mod.RunDispatchRequest(),
                user=_TestUser(),
            )

        assert exc_info.value.status_code == 502
        assert exc_info.value.detail == "ACP prompt failed"
        assert client.closed_sessions == ["session-1"]
        fake_logger.exception.assert_called_once_with("ACP prompt failed")
    finally:
        db.close()


@pytest.mark.parametrize("with_reviewer", [False, True])
async def test_native_dispatch_records_and_validates_streamed_answer(monkeypatch, tmp_path, with_reviewer):
    """Native ACP end_turn replies carry the final answer in settled updates."""
    from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as acp_mod
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod
    from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
    from tldw_Server_API.app.services.admin_acp_sessions_service import ACPSessionStore

    db = OrchestrationDB(user_id=1, db_dir=tmp_path)
    project = db.create_project(name="Native public project")
    task = db.create_task(
        project.id,
        title="Read public README",
        description="Summarize README.md",
        agent_type="opencode",
        reviewer_agent_type="reviewer" if with_reviewer else None,
    )
    session_db = ACPSessionsDB(str(tmp_path / "sessions.db"))
    store = ACPSessionStore(db=session_db)
    completion = (
        '<acp-task-completion>{"status":"completed","summary":"Selene tours Friday at six"}</acp-task-completion>'
    )
    review = '<acp-review-decision>{"approved":true,"feedback":"Source facts match"}</acp-review-decision>'

    class NativeClient:
        count = 0
        raw_results = []

        async def create_session(self, *_args, **_kwargs):
            self.count += 1
            return f"native-{self.count}"

        async def prompt(self, session_id, _prompt, *, on_native_text=None):
            if on_native_text is not None:
                on_native_text(completion if session_id == "native-1" else review)
            raw = {"stopReason": "end_turn", "usage": {"input_tokens": 3, "output_tokens": 5}}
            self.raw_results.append(raw)
            return raw

    client = NativeClient()

    async def get_store():
        return store

    async def get_client():
        return client

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _uid: db)
    monkeypatch.setattr(acp_mod, "get_acp_session_store", get_store)
    monkeypatch.setattr("tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store", get_store)
    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client", get_client)
    try:
        result = await orch_mod.dispatch_run(task.id, orch_mod.RunDispatchRequest(), user=_TestUser())
        assert result["status"] == TaskStatus.COMPLETE  # nosec B101  # Pytest native response boundary assertion.
        for index, text in enumerate([completion, review] if with_reviewer else [completion], 1):
            record = await store.get_session(f"native-{index}")
            assert [message["role"] for message in record.messages] == ["user", "assistant"]  # nosec B101  # Pytest native response boundary assertion.
            assert record.messages[-1]["content"] == text  # nosec B101  # Pytest native response boundary assertion.
            assert record.messages[-1]["raw_result"] == client.raw_results[index - 1]  # nosec B101  # Pytest native response boundary assertion.
        assert all("content" not in raw for raw in client.raw_results)  # nosec B101  # Pytest native response boundary assertion.
        detail = await orch_mod.get_task(task.id, user=_TestUser())
        assert all(run["history"]["event_count"] == 2 for run in detail.runs)  # nosec B101  # Pytest native response boundary assertion.
        if with_reviewer:
            assert db.list_reviews(task.id)[0]["approved"] is True  # nosec B101  # Pytest native response boundary assertion.
    finally:
        db.close()
        session_db.close()


@pytest.mark.parametrize("close_fails", [False, True])
async def test_native_dispatch_invalid_answer_is_retained_without_success(monkeypatch, tmp_path, close_fails):
    """A native answer without a marker remains a failure with inspectable text."""
    from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as acp_mod
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod
    from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
    from tldw_Server_API.app.services.admin_acp_sessions_service import ACPSessionStore

    db, task = await _build_dispatch_task(tmp_path)
    session_db = ACPSessionsDB(str(tmp_path / "sessions.db"))
    store = ACPSessionStore(db=session_db)

    class NativeClient(_SuccessfulClient):
        async def prompt(self, _sid, _prompt, *, on_native_text=None):
            if on_native_text is not None:
                on_native_text("I could not read the requested README.")
            return {"stopReason": "end_turn"}

        async def close_session(self, _sid):
            if close_fails:
                raise RuntimeError("runner still owns unsettled prompt")
            return None

    async def get_store():
        return store

    async def get_client():
        return NativeClient()

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _uid: db)
    monkeypatch.setattr(acp_mod, "get_acp_session_store", get_store)
    monkeypatch.setattr("tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store", get_store)
    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client", get_client)
    try:
        with pytest.raises(HTTPException, match="ACP completion signal invalid"):
            await orch_mod.dispatch_run(task.id, orch_mod.RunDispatchRequest(), user=_TestUser())
        record = await store.get_session("session-private-1")
        assert record.status == ("active" if close_fails else "closed")  # nosec B101  # Failed runs must release concurrent-session quota.
        assert (await store.get_quota_status(1))["concurrent_sessions"]["current"] == int(close_fails)  # nosec B101  # Retained history must not consume active quota.
        assert record.messages[-1]["content"] == "I could not read the requested README."  # nosec B101  # Pytest native response boundary assertion.
        assert db.list_runs(task.id)[0].error == "completion_signal_invalid"  # nosec B101  # Pytest native response boundary assertion.
        assert db.get_task(task.id).status == TaskStatus.TRIAGE  # nosec B101  # Pytest native response boundary assertion.
    finally:
        db.close()
        session_db.close()


@pytest.mark.parametrize(
    "legacy",
    [
        {"content": "Legacy answer without a completion marker"},
        {"text": '<acp-task-completion>{"status":"completed","summary":"Legacy"}</acp-task-completion>'},
        {"taskCompletion": {"status": "rejected", "summary": "Legacy refusal"}},
    ],
)
async def test_native_dispatch_preserves_authoritative_legacy_result(monkeypatch, legacy):
    """Streamed text cannot replace or duplicate a legacy/direct result."""
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as acp_mod
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    native = '<acp-task-completion>{"status":"completed","summary":"Native"}</acp-task-completion>'
    raw = {"stopReason": "end_turn", **legacy}
    original = json.loads(json.dumps(raw))

    class Client:
        async def prompt(self, _sid, _prompt, *, on_native_text):
            on_native_text(native)
            return raw

    recorder = AsyncMock()
    monkeypatch.setattr(acp_mod, "_record_acp_prompt", recorder)
    result = await orch_mod._prompt_with_history(Client(), "native", [{"role": "user", "content": "Read README"}])
    assert raw == original  # nosec B101  # Pytest native response boundary assertion.
    for key, value in legacy.items():
        assert result[key] == value  # nosec B101  # Pytest native response boundary assertion.
    if any(legacy.get(key) for key in ("content", "message", "output", "text")):
        assert result is raw  # nosec B101  # Pytest native response boundary assertion.
    else:
        from tldw_Server_API.app.core.Agent_Orchestration.completion_signals import (
            CompletionSignalValidationError,
            validate_task_completion_signal,
        )

        with pytest.raises(CompletionSignalValidationError, match="rejected"):
            validate_task_completion_signal(result)
    assert recorder.await_args.kwargs["result"] is raw  # nosec B101  # Pytest native response boundary assertion.
    assert recorder.await_args.kwargs["assistant_text"] == native  # nosec B101  # Pytest native response boundary assertion.


@pytest.mark.parametrize("interrupted", ["cancelled", "error"])
async def test_interrupted_native_dispatch_never_records_or_validates_partial_text(monkeypatch, interrupted):
    """Only a successful settled prompt can supply a transcript candidate."""
    import asyncio
    from unittest.mock import AsyncMock

    from tldw_Server_API.app.api.v1.endpoints import agent_client_protocol as acp_mod
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod
    from tldw_Server_API.app.core.Agent_Client_Protocol.stdio_client import ACPResponseError

    class Client:
        async def prompt(self, _sid, _prompt, *, on_native_text):
            on_native_text("Partial text must not be accepted")
            if interrupted == "cancelled":
                raise asyncio.CancelledError()
            raise ACPResponseError("Disconnected before settlement")

    recorder = AsyncMock()
    monkeypatch.setattr(acp_mod, "_record_acp_prompt", recorder)
    with pytest.raises(asyncio.CancelledError if interrupted == "cancelled" else ACPResponseError):
        await orch_mod._prompt_with_history(Client(), "native", [{"role": "user", "content": "Read README"}])
    recorder.assert_not_awaited()


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("review", [False, True])
async def test_cancelled_turn_cannot_supply_success_marker(direct, review):
    from tldw_Server_API.app.core.Agent_Orchestration.completion_signals import (
        CompletionSignalValidationError,
        ReviewDecisionValidationError,
        validate_review_decision_signal,
        validate_task_completion_signal,
    )

    payload = {"approved": True} if review else {"status": "completed", "summary": "Partial work"}
    key = "reviewDecision" if review else "taskCompletion"
    tag = "acp-review-decision" if review else "acp-task-completion"
    result = {"stopReason": "cancelled"}
    result.update({key: payload} if direct else {"content": f"<{tag}>{json.dumps(payload)}</{tag}>"})
    validate = validate_review_decision_signal if review else validate_task_completion_signal
    error = ReviewDecisionValidationError if review else CompletionSignalValidationError
    with pytest.raises(error) as caught:
        validate(result)
    assert caught.value.reason == "cancelled"  # nosec B101  # Pytest cancelled turn boundary.


async def test_cancelled_dispatch_never_completes_task(monkeypatch, tmp_path):
    from tldw_Server_API.app.api.v1.endpoints import agent_orchestration as orch_mod

    db, task = await _build_dispatch_task(tmp_path)

    class CancelledClient(_SuccessfulClient):
        async def prompt(self, *_args, **_kwargs):
            return {**(await super().prompt()), "stopReason": "cancelled"}

    async def fake_store():
        return _NoopSessionStore()

    async def fake_client():
        return CancelledClient()

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Orchestration.db_factory.get_orchestration_db", lambda _user_id: db)
    monkeypatch.setattr("tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store", fake_store)
    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client", fake_client)
    try:
        with pytest.raises(HTTPException):
            await orch_mod.dispatch_run(task.id, orch_mod.RunDispatchRequest(), user=_TestUser())
        assert db.get_task(task.id).status == TaskStatus.TRIAGE  # nosec B101  # Pytest retained retryable state.
        assert db.list_runs(task.id)[0].status.value == "failed"  # nosec B101  # Pytest no false completion.
    finally:
        db.close()


@pytest.mark.parametrize("review", [False, True])
@pytest.mark.parametrize("interruption", ["cancel", "expire"])
async def test_interrupted_prompt_releases_only_its_attempt(mounted_orchestration, monkeypatch, review, interruption):
    """An interrupted producer or reviewer cannot claim a newer attempt's result."""
    db, http = mounted_orchestration
    project = db.create_project("Project")
    task = db.create_task(project.id, "Dispatch", reviewer_agent_type="reviewer" if review else None)
    entered = asyncio.Event()
    release = asyncio.Event()

    class BlockingClient(_ReviewerDecisionClient):
        async def prompt(self, *args, **kwargs):
            if len(self.prompt_calls) == int(review):
                entered.set()
                await release.wait()
            return await super().prompt(*args, **kwargs)

    client = BlockingClient({"approved": True, "feedback": "stale"})

    async def get_client():
        return client

    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client", get_client)
    url = f"/agent-orchestration/tasks/{task.id}/run"
    request = asyncio.create_task(http.post(url, json={}))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        original = db.list_runs(task.id)[0]
        assert original.status.value == "running" and original.session_id
        if interruption == "cancel":
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
        else:
            # Simulate the interval after a process stopped renewing its lease.
            monkeypatch.setattr(Orchestration_DB, "_dispatch_now", lambda: 10**11, raising=False)

        with closing(OrchestrationDB(1, db._db_dir)) as restored:
            history = restored.list_runs(task.id)
            assert history[0].status.value == "failed"
            assert history[0].session_id == original.session_id
            assert restored.get_task(task.id).review_count == 0
            if review:
                assert history[1].status.value == "completed" and history[1].session_id == "session-1"
            if interruption == "cancel" and review:
                assert restored.submit_review(task.id, True).status == TaskStatus.COMPLETE
                return
            assert restored.get_task(task.id).status == TaskStatus.TRIAGE

        client = _ReviewerDecisionClient({"approved": True, "feedback": "current"})
        winner = await http.post(url, json={})
        assert winner.status_code == 200 and winner.json()["status"] == "complete"
        if interruption == "expire":
            release.set()
            assert (await request).status_code == 409
        assert db.get_task(task.id).status == TaskStatus.COMPLETE
        assert [r["feedback"] for r in db.list_reviews(task.id)] == (["current"] if review else [])
    finally:
        if not request.done():
            request.cancel()
            await asyncio.gather(request, return_exceptions=True)


async def test_live_dispatch_renews_while_waiting_for_acp(mounted_orchestration, monkeypatch):
    """While the runner is busy, another worker still sees one active claim."""
    db, http = mounted_orchestration
    task = db.create_task(db.create_project("Project").id, "Task")
    now = 100
    monkeypatch.setattr(Orchestration_DB, "_dispatch_now", lambda: now)
    monkeypatch.setattr(Orchestration_DB, "DISPATCH_HEARTBEAT_SECONDS", 0.01)
    loop = asyncio.get_running_loop()
    renewed = asyncio.Event()
    original = db.renew_dispatch

    def renew(run_id):
        active = original(run_id)
        if active and now > 100:
            loop.call_soon_threadsafe(renewed.set)
        return active

    class DelayedClient(_ReviewerDecisionClient):
        async def prompt(self, *args, **kwargs):
            nonlocal now
            now += Orchestration_DB.DISPATCH_LEASE_SECONDS - 1
            await asyncio.wait_for(renewed.wait(), 5)
            now += 2
            with closing(OrchestrationDB(1, db._db_dir)) as reader:
                assert reader.has_running_run(task.id)
            return await super().prompt(*args, **kwargs)

    async def get_client():
        return DelayedClient({})

    monkeypatch.setattr(db, "renew_dispatch", renew)
    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client", get_client)
    result = await http.post(f"/agent-orchestration/tasks/{task.id}/run", json={})
    assert result.status_code == 200 and result.json()["status"] == "complete"


@pytest.mark.parametrize("reclaimed", [False, True])
async def test_cancel_during_handoff_settles_already_reserved_reviewer(mounted_orchestration, monkeypatch, reclaimed):
    """Cancellation while the executor returns a commit must retain a manual review path."""
    from threading import Event

    db, http = mounted_orchestration
    task = db.create_task(db.create_project("Project").id, "Task", reviewer_agent_type="reviewer")
    loop = asyncio.get_running_loop()
    committed = asyncio.Event()
    release = Event()
    advance = db.advance_dispatch

    def hold_after_commit(*args, **kwargs):
        result = advance(*args, **kwargs)
        loop.call_soon_threadsafe(committed.set)
        if not release.wait(5):
            pytest.fail("The cancelled request did not release the executor")
        return result

    async def get_client():
        return _ReviewerDecisionClient({})

    monkeypatch.setattr(db, "advance_dispatch", hold_after_commit)
    monkeypatch.setattr("tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client", get_client)
    request = asyncio.create_task(http.post(f"/agent-orchestration/tasks/{task.id}/run", json={}))
    try:
        await asyncio.wait_for(committed.wait(), 5)
        assert db.has_running_run(task.id)
        if reclaimed:
            monkeypatch.setattr(Orchestration_DB, "_dispatch_now", lambda: 10**11)
            _, retry = db.begin_dispatch(task.id)
            _, successor = advance(retry.id, result_summary="new")
    finally:
        request.cancel()
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await request
    if reclaimed:
        active, _, expired, producer = db.list_runs(task.id)
        assert active.id == successor.id and active.status.value == "running"
        assert expired.error == "dispatch_lease_expired" and producer.status.value == "completed"
        with pytest.raises(Orchestration_DB.InvalidTransitionError):
            db.submit_review(task.id, True, "old", run_id=expired.id, expected_review_count=0)
        db.submit_review(task.id, True, "new", run_id=active.id, expected_review_count=0)
        assert [row["feedback"] for row in db.list_reviews(task.id)] == ["new"]
        return
    review, producer = db.list_runs(task.id)
    assert review.error == "reviewer_cancelled" and producer.status.value == "completed"
    assert db.submit_review(task.id, True).status == TaskStatus.COMPLETE


@pytest.mark.parametrize("outcome", ["approved", "invalid", "error"])
@pytest.mark.parametrize("close_fails", [False, True])
async def test_late_reviewer_retires_its_session(mounted_orchestration, monkeypatch, tmp_path, outcome, close_fails):
    """A late vote releases only the old reviewer quota after the runner confirms closure."""
    from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
    from tldw_Server_API.app.services.admin_acp_sessions_service import ACPSessionStore

    db, http = mounted_orchestration
    task = db.create_task(db.create_project("Project").id, "Dispatch", reviewer_agent_type="reviewer")
    closed = []

    class LateClient(_ReviewerDecisionClient):
        async def prompt(self, session_id, *args, **kwargs):
            if session_id == "session-2":
                monkeypatch.setattr(Orchestration_DB, "_dispatch_now", lambda: 10**11)
                _, retry = db.begin_dispatch(task.id)
                db.update_run_session_id(retry.id, "retry")
                sessions.register_session("retry", 1)
                if outcome == "error":
                    raise RuntimeError("late failure")
            return await super().prompt(session_id, *args, **kwargs)

        async def close_session(self, session_id):
            closed.append(session_id)
            if close_fails:
                raise RuntimeError("runner still owns this session")

    async def get_client():
        return LateClient({} if outcome == "invalid" else {"approved": True, "feedback": "late"})

    with closing(ACPSessionsDB(str(tmp_path / "sessions.db"))) as sessions:
        store = ACPSessionStore(db=sessions)

        async def get_store():
            return store

        monkeypatch.setattr("tldw_Server_API.app.services.admin_acp_sessions_service.get_acp_session_store", get_store)
        monkeypatch.setattr(
            "tldw_Server_API.app.core.Agent_Client_Protocol.runner_client.get_runner_client", get_client
        )
        response = await http.post(f"/agent-orchestration/tasks/{task.id}/run", json={})
        assert response.status_code == 409
        assert db.list_reviews(task.id) == []
        active, expired, producer = db.list_runs(task.id)
        assert active.session_id == "retry" and active.status.value == "running"
        assert expired.error == "dispatch_lease_expired" and producer.status.value == "completed"
        retry = await store.get_session("retry")
        original = await store.get_session("session-1")
        reviewer = await store.get_session("session-2")
        assert retry is not None and retry.status == "active"
        assert original is not None and original.status == "active"
        assert reviewer is not None and reviewer.status == ("active" if close_fails else "closed")
        assert closed == ["session-2"]
        assert (await store.get_quota_status(1))["concurrent_sessions"]["current"] == 2 + int(close_fails)
