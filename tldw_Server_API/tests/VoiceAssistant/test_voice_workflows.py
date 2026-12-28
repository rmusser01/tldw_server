"""Voice workflow routing and event replay with real SQLite workflow storage."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import WebSocketDisconnect
from starlette.websockets import WebSocketState

import tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps as chacha_db_deps
import tldw_Server_API.app.core.AuthNZ.websocket_principal as websocket_principal
import tldw_Server_API.app.core.VoiceAssistant as voice_assistant_core
from tldw_Server_API.app.api.v1.endpoints import voice_assistant as voice
from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.core.VoiceAssistant.router import VoiceCommandRouter
from tldw_Server_API.app.core.VoiceAssistant.schemas import ActionType, ParsedIntent, VoiceCommand, VoiceIntent
from tldw_Server_API.app.core.VoiceAssistant.session import VoiceSessionManager
from tldw_Server_API.app.core.VoiceAssistant.workflow_handler import VoiceWorkflowHandler
from tldw_Server_API.app.core.Workflows import WorkflowEngine

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]

DEFINITION = {
    "name": "voice-test",
    "version": 2,
    "steps": [{"id": "pause", "type": "delay", "config": {"milliseconds": 1}}],
}


@pytest.fixture
def workflows(tmp_path, monkeypatch):
    db = WorkflowsDatabase(str(tmp_path / "voice.db"))
    handler = VoiceWorkflowHandler()
    handler._db = db
    handler._engine = WorkflowEngine(db)
    handler._initialized = True
    router = VoiceCommandRouter(
        workflow_handler=handler,
        session_manager=VoiceSessionManager(),
        parser=SimpleNamespace(parse=AsyncMock()),
    )
    monkeypatch.setattr(voice_assistant_core, "get_voice_command_router", lambda: router)
    try:
        yield db, router
    finally:
        db.close()


async def validate_and_run(router, monkeypatch, actor, config):
    command = VoiceCommand(
        id="play",
        name="Play",
        user_id=actor.id,
        phrases=["play"],
        action_type=ActionType.WORKFLOW,
        action_config=config,
    )
    registry = SimpleNamespace(load_defaults=lambda: None, get_command=lambda *args, **kwargs: command)
    monkeypatch.setattr(voice_assistant_core, "get_voice_command_registry", lambda: registry)
    empty_db = SimpleNamespace(execute_query=lambda *args, **kwargs: [])
    router.parser.parse.return_value = ParsedIntent(
        intent=VoiceIntent(action_type=command.action_type, action_config=config, raw_text="play")
    )
    validation = await voice.validate_voice_command("play", None, actor, empty_db)
    try:
        result = await voice.process_voice_command(
            voice.VoiceCommandRequest(text="play", include_tts=False), actor, None
        )
    finally:
        await router.session_manager.stop()
    return validation, result


@pytest.mark.parametrize("mode", ["owner", "admin", "inline", "template"])
async def test_voice_command_runs_in_callers_tenant(workflows, monkeypatch, mode):
    db, router = workflows
    actor = SimpleNamespace(id=7, tenant_id=" team ", roles=["admin"] if mode == "admin" else [])
    workflow_id = None
    if mode in ("owner", "admin"):
        workflow_id = db.create_definition(
            "team", "play", 2, "7" if mode == "owner" else "8", "private", None, [], DEFINITION
        )
        config = {"workflow_id": str(workflow_id)}
    elif mode == "inline":
        config = {"workflow_definition": DEFINITION}
    else:
        monkeypatch.setattr(router.workflow_handler, "get_voice_workflow_templates", lambda: {"play": DEFINITION})
        config = {"workflow_template": "play"}

    validation, result = await validate_and_run(router, monkeypatch, actor, config)
    assert validation.valid, validation.steps
    assert result.success, result.action_result
    run = db.get_run(result.action_result.result_data["run_id"])
    assert (run.tenant_id, run.user_id, run.workflow_id) == ("team", "7", workflow_id)
    if workflow_id:
        assert run.definition_version == 2
    assert json.loads(run.definition_snapshot_json) == DEFINITION
    assert db.get_events(run.run_id)[0]["tenant_id"] == "team"


@pytest.mark.parametrize("mode", ["missing", "inactive", "other_owner", "other_tenant"])
async def test_voice_validation_and_execution_reject_unavailable_definition(workflows, monkeypatch, mode):
    db, router = workflows
    actor = SimpleNamespace(id=7, tenant_id="team", roles=["admin"] if mode == "other_tenant" else [], is_admin=True)
    workflow_id = db.create_definition(
        "other" if mode == "other_tenant" else "team",
        "play",
        2,
        "8" if mode == "other_owner" else "7",
        "public",
        None,
        [],
        DEFINITION,
        is_active=mode != "inactive",
    )
    config = {"workflow_id": workflow_id + (mode == "missing")}
    validation, result = await validate_and_run(router, monkeypatch, actor, config)
    assert not validation.valid
    assert not result.success
    for tenant in ("team", "other", "default"):
        assert db.list_runs(tenant_id=tenant) == []


@pytest.mark.parametrize("status", ["succeeded", "failed", "cancelled"])
async def test_websocket_drains_all_stored_progress_before_terminal(workflows, status):
    db, router = workflows
    db.create_run("run", "default", "7", {})
    for i in range(501):
        db.append_event("default", "run", "step_started", {"step_id": f"stage-{i}", "input": {"n": i}})
    db.update_run_status("run", status)
    ws = SimpleNamespace(send_json=AsyncMock())
    await voice._stream_workflow_progress(ws, "run", 7, router)
    *progress, terminal = [call.args[0] for call in ws.send_json.await_args_list]
    assert len(progress) == 501, terminal
    assert [event["event_seq"] for event in progress] == list(range(1, 502))
    for i, event in enumerate(progress):
        assert event["type"] == "workflow_progress"
        assert event["data"] == {"step_id": f"stage-{i}", "input": {"n": i}}
        assert event["message"] == f"Starting stage-{i}..."
    assert (terminal["type"], terminal["status"]) == ("workflow_complete", status)


async def test_legacy_serialized_progress_payload(workflows, monkeypatch):
    db, router = workflows
    db.create_run("run", "default", "7", {})
    db.update_run_status("run", "succeeded")
    events = [
        {"event_type": "step_completed", "event_seq": 4, "payload_json": '{"step_id":"finish"}'},
        {"event_type": "step_completed", "event_seq": 5, "payload_json": "{not-valid-json"},
    ]
    monkeypatch.setattr(db, "get_events", lambda *args, **kwargs: events)
    valid_progress, malformed_progress, terminal = [item async for item in router.stream_workflow_progress("run", 7)]
    assert (valid_progress.message, valid_progress.data) == ("Completed finish.", {"step_id": "finish"})
    assert (malformed_progress.message, malformed_progress.data) == ("Completed a step.", {})
    assert terminal.is_terminal


@pytest.mark.parametrize("owner_id", [7, "7"])
async def test_caller_scope_is_reset_after_status_and_controls_stay_with_the_run_owner(workflows, owner_id):
    db, router = workflows
    db.create_run("run", "team", "7", {})
    owner = SimpleNamespace(id=owner_id, tenant_id="team")
    assert (await voice.get_workflow_status("run", owner)).run_id == "run"
    # A direct call after the REST response is back in the default tenant.
    assert await router.get_workflow_status("run", 7) is None

    for user_id, tenant_id in ((7, "other"), (8, "team")):
        actor = SimpleNamespace(id=user_id, tenant_id=tenant_id, roles=["admin"])
        with pytest.raises(voice.HTTPException) as exc:
            await voice.get_workflow_status("run", actor)
        assert exc.value.status_code == 404
        assert not (await voice.cancel_workflow("run", actor)).cancelled
        with voice._workflow_request(actor):
            events = [item async for item in router.stream_workflow_progress("run", user_id)]
        assert len(events) == 1 and events[0].event_type == "error"


async def test_websocket_identity_uses_authenticated_workflow_claims(workflows, monkeypatch):
    db, router = workflows
    principal = SimpleNamespace(user_id=7, tenant_id=None, permissions=["workflows.admin"])
    ws = SimpleNamespace(state=SimpleNamespace())
    monkeypatch.setattr(
        websocket_principal, "resolve_ws_principal_first_frame", AsyncMock(return_value=principal)
    )
    assert await voice._authenticate_websocket(ws) == 7
    workflow_id = db.create_definition("default", "play", 2, "8", "private", None, [], DEFINITION)
    token = voice.workflow_caller.set(ws.state.workflow_identity)
    try:
        definition = await router.workflow_handler.resolve_saved_definition(workflow_id, 7)
        assert definition.id == workflow_id
        db.soft_delete_definition(workflow_id)
        assert await router.workflow_handler.resolve_saved_definition(workflow_id, 7) is None
    finally:
        voice.workflow_caller.reset(token)


async def test_websocket_endpoint_propagates_and_resets_workflow_caller_context(workflows, monkeypatch):
    db, router = workflows
    workflow_id = db.create_definition("team", "play", 2, "8", "private", None, [], DEFINITION)
    principal = SimpleNamespace(user_id=7, tenant_id="team", permissions=["workflows.admin"])
    monkeypatch.setattr(
        websocket_principal, "resolve_ws_principal_first_frame", AsyncMock(return_value=principal)
    )
    monkeypatch.setattr(voice_assistant_core, "get_voice_session_manager", lambda: router.session_manager)
    monkeypatch.setattr(
        chacha_db_deps,
        "get_chacha_db_for_user_id",
        AsyncMock(side_effect=RuntimeError("no chacha db")),
    )
    router.parser.parse.return_value = ParsedIntent(
        intent=VoiceIntent(
            action_type=ActionType.WORKFLOW,
            action_config={"workflow_id": workflow_id},
            raw_text="play",
        )
    )

    class _ScriptedWebSocket:
        def __init__(self) -> None:
            self.state = SimpleNamespace()
            self.application_state = WebSocketState.CONNECTED
            self.sent: list[dict] = []
            self._messages = [{"type": "text", "text": "play"}]
            self._turn_done = asyncio.Event()
            self._turn_done.set()

        async def receive_json(self) -> dict:
            if not self._messages:
                await asyncio.wait_for(self._turn_done.wait(), timeout=5)
                raise WebSocketDisconnect(code=1000)
            frame = self._messages.pop(0)
            if frame.get("type") == "text":
                self._turn_done.clear()
            return frame

        async def send_json(self, payload: dict) -> None:
            self.sent.append(payload)
            if payload.get("type") == "state_change" and payload.get("state") == "idle":
                self._turn_done.set()

        async def close(self, code: int = 1000) -> None:
            return None

    ws = _ScriptedWebSocket()
    try:
        await voice.websocket_voice_assistant(ws)
    finally:
        await router.session_manager.stop()

    assert voice.workflow_caller.get() is None
    action_results = [msg for msg in ws.sent if msg.get("type") == "action_result"]
    assert len(action_results) == 1
    assert action_results[0]["success"] is True
    run = db.get_run(action_results[0]["result_data"]["run_id"])
    assert run is not None
    assert (run.tenant_id, run.user_id, run.workflow_id) == ("team", "7", workflow_id)
