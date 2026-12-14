"""Voice workflow routing and event replay with real SQLite workflow storage."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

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
    monkeypatch.setattr(voice._VoiceAssistant, "get_voice_command_router", lambda: router)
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
    monkeypatch.setattr(voice, "get_voice_command_db", lambda *args, **kwargs: command)
    router.parser.parse.return_value = ParsedIntent(
        intent=VoiceIntent(action_type=command.action_type, action_config=config, raw_text="play")
    )
    validation = await voice.validate_voice_command("play", None, actor, None)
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
    event = {"event_type": "step_completed", "event_seq": 4, "payload_json": '{"step_id":"finish"}'}
    monkeypatch.setattr(db, "get_events", lambda *args, **kwargs: [event])
    progress, terminal = [item async for item in router.stream_workflow_progress("run", 7)]
    assert (progress.message, progress.data) == ("Completed finish.", {"step_id": "finish"})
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
        voice._websocket_principal, "resolve_ws_principal_first_frame", AsyncMock(return_value=principal)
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
