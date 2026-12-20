"""Voice run controls use one scheduler-owned workflow per command."""

import asyncio
import threading

import pytest

from tldw_Server_API.app.core.VoiceAssistant.intent_parser import IntentParser
from tldw_Server_API.app.core.VoiceAssistant.registry import VoiceCommandRegistry
from tldw_Server_API.app.core.VoiceAssistant.router import VoiceCommandRouter
from tldw_Server_API.app.core.VoiceAssistant.schemas import ActionType, VoiceCommand, VoiceSessionContext
from tldw_Server_API.app.core.VoiceAssistant.session import VoiceSessionManager
from tldw_Server_API.app.core.VoiceAssistant.workflow_handler import VoiceWorkflowHandler
from tldw_Server_API.app.core.Workflows import WorkflowEngine

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

DEFINITION = {"name": "voice", "version": 1, "steps": [{"id": "say", "type": "log", "config": {"message": "done"}}]}


class ControlledEngine(WorkflowEngine):
    """Hold execution until the test releases it, even on the scheduler thread."""

    def __init__(self, db):
        super().__init__(db)
        self.release = threading.Event()
        self.finished = threading.Event()
        self.started_ids = []
        self.submitted_ids = []
        self.finished_ids = []
        self._done_cv = threading.Condition()

    def submit(self, run_id, *args, **kwargs):
        result = super().submit(run_id, *args, **kwargs)
        with self._done_cv:
            self.submitted_ids.append(run_id)
        return result

    async def start_run(self, run_id, *args, **kwargs):
        self.started_ids.append(run_id)
        try:
            if not await asyncio.to_thread(self.release.wait, 5):
                raise TimeoutError("Test did not release the scheduled workflow")
            await super().start_run(run_id, *args, **kwargs)
        finally:
            with self._done_cv:
                self.finished_ids.append(run_id)
                self.finished.set()
                self._done_cv.notify_all()

    def wait_all_submitted(self, timeout: float = 5.0) -> bool:
        with self._done_cv:
            return self._done_cv.wait_for(
                lambda: len(self.finished_ids) >= len(self.submitted_ids),
                timeout=timeout,
            )


@pytest.fixture
def handler(workflows_dual_backend_db):
    _, db = workflows_dual_backend_db
    voice = VoiceWorkflowHandler()
    voice._initialized = True
    voice._db = db
    engine = ControlledEngine(db)
    voice._engine = engine
    yield voice
    engine.release.set()
    if engine.submitted_ids or engine.started_ids:
        assert engine.wait_all_submitted(5)


@pytest.fixture
def voice_router(handler):
    registry = VoiceCommandRegistry()
    registry.load_defaults()
    for phrase, config in (
        ("begin digest", {"workflow_definition": DEFINITION, "sync": False}),
        ("inspect digest", {"action": "workflow_status"}),
        ("abort digest", {"action": "workflow_cancel"}),
    ):
        registry.register_command(
            VoiceCommand(
                id=phrase,
                user_id=7,
                name=phrase,
                phrases=[phrase],
                action_type=ActionType.CUSTOM if "action" in config else ActionType.WORKFLOW,
                action_config=config,
            )
        )
    return VoiceCommandRouter(
        registry=registry,
        parser=IntentParser(registry=registry),
        workflow_handler=handler,
        session_manager=VoiceSessionManager(),
    )


async def test_timeout_returns_the_persisted_run_while_it_continues(handler):
    session = VoiceSessionContext(session_id="slow", user_id=7)
    engine = handler._engine
    try:
        response = await asyncio.wait_for(
            handler.execute_workflow(None, DEFINITION, {}, 7, session, timeout_seconds=0.05), timeout=2
        )
        assert response.success
        run_id = response.result_data["run_id"]
        assert response.result_data["status"] == handler._db.get_run(run_id).status == "queued"
        assert "background" in response.response_text
    finally:
        engine.release.set()
    assert await asyncio.to_thread(engine.finished.wait, 5)
    assert (await handler.get_workflow_status(run_id, 7))["status"] == "succeeded"
    assert engine.started_ids == [run_id]


async def test_quick_workflow_returns_outputs_synchronously(handler):
    handler._engine.release.set()
    session = VoiceSessionContext(session_id="quick", user_id=7)
    result = await handler.execute_workflow(None, DEFINITION, {}, 7, session, timeout_seconds=5)
    assert result.success
    assert result.result_data["outputs"]["logged"] is True
    assert handler._engine.started_ids == [result.result_data["run_id"]]


@pytest.mark.parametrize("builtin", ["help", "stop"])
async def test_status_and_cancel_after_builtin_without_a_workflow(voice_router, builtin):
    _, session_id = await voice_router.process_command(builtin, 7)
    for phrase in ("inspect digest", "abort digest"):
        result, _ = await voice_router.process_command(phrase, 7, session_id)
        assert result.success
        assert "don't have any active workflows" in result.response_text


async def test_unrelated_turns_preserve_the_run_only_in_its_original_session(voice_router, handler):
    run, session_id = await voice_router.process_command("begin digest", 7)
    run_id = run.result_data["run_id"]
    await voice_router.process_command("help", 7, session_id)
    other, _ = await voice_router.process_command("abort digest", 7)
    assert "don't have any active workflows" in other.response_text
    status, _ = await voice_router.process_command("inspect digest", 7, session_id)
    assert status.result_data["run_id"] == run_id
    cancelled, _ = await voice_router.process_command("abort digest", 7, session_id)
    assert cancelled.success
    assert handler._db.get_run(run_id).status == "cancelled"


@pytest.mark.parametrize("transition", ["invalid_state", "already_applied"])
async def test_cancel_only_reports_a_new_transition(handler, monkeypatch, transition):
    session = VoiceSessionContext(session_id="race", user_id=7)
    run = await handler.execute_workflow(None, DEFINITION, {}, 7, session, sync=False)
    monkeypatch.setattr(handler._engine, "cancel", lambda run_id: transition)
    assert not await handler.cancel_workflow(run.result_data["run_id"], 7)


async def test_submit_timeout_does_not_claim_background_execution(handler, monkeypatch):
    session = VoiceSessionContext(session_id="unsubmitted", user_id=7)

    def reject_submission(run_id, mode):
        raise TimeoutError("scheduler unavailable")

    monkeypatch.setattr(handler._engine, "submit", reject_submission)
    result = await handler.execute_workflow(None, DEFINITION, {}, 7, session)
    assert not result.success
    assert "background" not in result.response_text
    assert session.last_workflow_run_id is None


async def test_disconnect_during_wait_keeps_accepted_run_recoverable(handler):
    session = VoiceSessionContext(session_id="disconnect", user_id=7)
    engine = handler._engine
    pending = asyncio.create_task(handler.execute_workflow(None, DEFINITION, {}, 7, session))
    try:
        async with asyncio.timeout(2):
            while not engine.started_ids:
                await asyncio.sleep(0.01)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
    finally:
        engine.release.set()
    assert await asyncio.to_thread(engine.finished.wait, 5)
    assert engine.started_ids == [session.last_workflow_run_id]
    assert (await handler.get_workflow_status(session.last_workflow_run_id, 7))["status"] == "succeeded"
