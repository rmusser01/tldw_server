import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.Chat_Workflows import service as workflow_service
from tldw_Server_API.app.core.Chat_Workflows.dialogue_orchestrator import (
    ChatWorkflowDialogueOrchestrator,
)
from tldw_Server_API.app.core.Chat_Workflows.question_renderer import (
    ChatWorkflowQuestionRenderer,
)
from tldw_Server_API.app.core.Chat_Workflows.service import (
    ChatWorkflowConflictError,
    ChatWorkflowService,
)
from tldw_Server_API.app.core.DB_Management import ChatWorkflows_DB
from tldw_Server_API.app.core.DB_Management.ChatWorkflows_DB import ChatWorkflowsDatabase


@pytest.fixture
def fake_chat_workflows_db(tmp_path: Path) -> ChatWorkflowsDatabase:
    return ChatWorkflowsDatabase(
        db_path=tmp_path / "chat_workflows.db",
        client_id="test",
    )


def _dialogue_template(
    *,
    max_rounds: int = 4,
    extra_steps: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    steps = [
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
                "max_rounds": max_rounds,
                "finish_conditions": ["clear compromise"],
                "context_refs": [],
                "debate_instruction_prompt": "Challenge weak assumptions.",
                "moderator_instruction_prompt": "Return structured control output only.",
            },
        }
    ]
    steps.extend(extra_steps or [])
    return {
        "id": 30,
        "title": "Socratic",
        "version": 1,
        "steps": steps,
    }


def test_start_run_uses_template_snapshot(fake_chat_workflows_db):
    service = ChatWorkflowService(db=fake_chat_workflows_db, question_renderer=None)

    run = service.start_run(
        tenant_id="default",
        user_id="user-1",
        template={
            "id": 10,
            "title": "Discovery",
            "version": 3,
            "steps": [
                {
                    "id": "goal",
                    "step_index": 0,
                    "base_question": "What do you want?",
                    "question_mode": "stock",
                    "context_refs": [],
                }
            ],
        },
        source_mode="saved_template",
        selected_context_refs=[],
    )

    assert run["template_version"] == 3
    assert run["current_step_index"] == 0
    assert json.loads(run["template_snapshot_json"])["steps"][0]["id"] == "goal"


def test_start_run_preserves_step_context_refs_from_saved_template_rows(fake_chat_workflows_db):
    service = ChatWorkflowService(db=fake_chat_workflows_db, question_renderer=None)

    run = service.start_run(
        tenant_id="default",
        user_id="user-1",
        template={
            "id": 10,
            "title": "Discovery",
            "version": 3,
            "steps": [
                {
                    "step_id": "goal",
                    "step_index": 0,
                    "base_question": "What do you want?",
                    "question_mode": "stock",
                    "context_refs_json": '[{"kind":"note","id":"note-1"}]',
                }
            ],
        },
        source_mode="saved_template",
        selected_context_refs=[],
    )

    snapshot = json.loads(run["template_snapshot_json"])

    assert snapshot["steps"][0]["context_refs"] == [{"kind": "note", "id": "note-1"}]


def test_renderer_falls_back_to_base_question_on_error(fake_chat_workflows_db):
    class FailingRenderer:
        async def render_question(self, **kwargs):
            raise RuntimeError("provider offline with secret-token")

    service = ChatWorkflowService(
        db=fake_chat_workflows_db,
        question_renderer=FailingRenderer(),
    )
    question = service._render_question_sync(
        step={"base_question": "What is your goal?", "question_mode": "llm_phrased"},
        prior_answers=[],
        context_snapshot=[],
    )

    assert question["displayed_question"] == "What is your goal?"
    assert question["fallback_used"] is True
    assert question["question_generation_meta"]["mode"] == "fallback"
    assert question["question_generation_meta"]["reason"] == "renderer_error"
    assert question["question_generation_meta"]["error_type"] == "RuntimeError"
    assert "secret-token" not in json.dumps(question["question_generation_meta"])


def test_missing_llm_phrased_renderer_reports_step_model_fallback(
    fake_chat_workflows_db: ChatWorkflowsDatabase,
) -> None:
    service = ChatWorkflowService(db=fake_chat_workflows_db, question_renderer=None)
    question = service._render_question_sync(
        step={
            "base_question": "What is your goal?",
            "question_mode": "llm_phrased",
            "model": "gpt-test",
        },
        prior_answers=[],
        context_snapshot=[],
    )

    assert question["displayed_question"] == "What is your goal?"
    assert question["fallback_used"] is True
    assert question["question_generation_meta"] == {
        "mode": "fallback",
        "reason": "renderer_unavailable",
        "model": "gpt-test",
    }


@pytest.mark.asyncio
async def test_default_llm_phrased_renderer_reports_unavailable_fallback(
    fake_chat_workflows_db: ChatWorkflowsDatabase,
) -> None:
    service = ChatWorkflowService(
        db=fake_chat_workflows_db,
        question_renderer=ChatWorkflowQuestionRenderer(),
    )
    run = service.start_run(
        tenant_id="default",
        user_id="user-1",
        template={
            "id": 10,
            "title": "Discovery",
            "version": 1,
            "steps": [
                {
                    "id": "goal",
                    "step_index": 0,
                    "base_question": "What do you want?",
                    "question_mode": "llm_phrased",
                    "phrasing_instructions": "Make this warmer.",
                    "context_refs": [],
                }
            ],
        },
        source_mode="saved_template",
        selected_context_refs=[],
    )

    current_step = await service.get_current_step(run["run_id"])

    assert current_step["displayed_question"] == "What do you want?"
    assert current_step["fallback_used"] is True
    assert current_step["question_generation_meta"] == {
        "mode": "fallback",
        "reason": "renderer_unavailable",
        "model": None,
    }


@pytest.mark.asyncio
async def test_get_current_step_reuses_rendered_question(fake_chat_workflows_db):
    class CountingRenderer:
        def __init__(self):
            self.calls = 0

        async def render_question(self, **kwargs):
            self.calls += 1
            return {
                "displayed_question": f"Rendered question #{self.calls}",
                "question_generation_meta": {"calls": self.calls},
                "fallback_used": False,
            }

    renderer = CountingRenderer()
    service = ChatWorkflowService(
        db=fake_chat_workflows_db,
        question_renderer=renderer,
    )
    run = service.start_run(
        tenant_id="default",
        user_id="user-1",
        template={
            "id": 10,
            "title": "Discovery",
            "version": 1,
            "steps": [
                {
                    "id": "goal",
                    "step_index": 0,
                    "base_question": "What do you want?",
                    "question_mode": "llm_phrased",
                    "context_refs": [],
                }
            ],
        },
        source_mode="saved_template",
        selected_context_refs=[],
    )

    first = await service.get_current_step(run["run_id"])
    second = await service.get_current_step(run["run_id"])

    assert first["displayed_question"] == "Rendered question #1"
    assert second["displayed_question"] == "Rendered question #1"
    assert renderer.calls == 1


@pytest.mark.asyncio
async def test_record_answer_completes_run_after_last_step(fake_chat_workflows_db):
    service = ChatWorkflowService(db=fake_chat_workflows_db, question_renderer=None)
    run = service.start_run(
        tenant_id="default",
        user_id="user-1",
        template={
            "id": 10,
            "title": "Discovery",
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
        source_mode="saved_template",
        selected_context_refs=[],
    )

    result = await service.record_answer(
        run_id=run["run_id"],
        step_index=0,
        answer_text="Ship a feature",
    )

    answers = fake_chat_workflows_db.list_answers(run["run_id"])

    assert result["status"] == "completed"
    assert result["current_step_index"] == 1
    assert answers[0]["displayed_question"] == "What is your goal?"


@pytest.mark.asyncio
async def test_record_answer_rejects_stale_step_submission(fake_chat_workflows_db):
    service = ChatWorkflowService(db=fake_chat_workflows_db, question_renderer=None)
    run = service.start_run(
        tenant_id="default",
        user_id="user-1",
        template={
            "id": 10,
            "title": "Discovery",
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
        source_mode="saved_template",
        selected_context_refs=[],
    )

    await service.record_answer(
        run_id=run["run_id"],
        step_index=0,
        answer_text="Ship a feature",
    )

    with pytest.raises(ValueError, match="step submission"):
        await service.record_answer(
            run_id=run["run_id"],
            step_index=0,
            answer_text="Try again",
        )


@pytest.mark.asyncio
async def test_record_answer_replays_matching_idempotent_submission(fake_chat_workflows_db):
    service = ChatWorkflowService(db=fake_chat_workflows_db, question_renderer=None)
    run = service.start_run(
        tenant_id="default",
        user_id="user-1",
        template={
            "id": 10,
            "title": "Discovery",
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
        source_mode="saved_template",
        selected_context_refs=[],
    )

    first = await service.record_answer(
        run_id=run["run_id"],
        step_index=0,
        answer_text="Ship a feature",
        idempotency_key="answer-1",
    )
    replay = await service.record_answer(
        run_id=run["run_id"],
        step_index=0,
        answer_text="Ship a feature",
        idempotency_key="answer-1",
    )

    assert first["status"] == "completed"
    assert replay["status"] == "completed"
    assert len(fake_chat_workflows_db.list_answers(run["run_id"])) == 1


@pytest.mark.asyncio
async def test_record_answer_rejects_idempotency_key_reuse_for_different_answer(fake_chat_workflows_db):
    service = ChatWorkflowService(db=fake_chat_workflows_db, question_renderer=None)
    run = service.start_run(
        tenant_id="default",
        user_id="user-1",
        template={
            "id": 10,
            "title": "Discovery",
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
        source_mode="saved_template",
        selected_context_refs=[],
    )

    await service.record_answer(
        run_id=run["run_id"],
        step_index=0,
        answer_text="Ship a feature",
        idempotency_key="answer-1",
    )

    with pytest.raises(ChatWorkflowConflictError, match="different answer"):
        await service.record_answer(
            run_id=run["run_id"],
            step_index=0,
            answer_text="Ship something else",
            idempotency_key="answer-1",
        )


class _PausedDialogue:
    """Hold a real service request at its provider boundary."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = 0

    async def run_round(self, **kwargs: Any) -> dict[str, str]:
        self.calls += 1
        self.started.set()
        await self.release.wait()
        return {"debate_llm_message": "Counterargument", "moderator_decision": "finish"}


def _start_dialogue(db: ChatWorkflowsDatabase, provider: _PausedDialogue | ChatWorkflowDialogueOrchestrator):
    service = ChatWorkflowService(db=db, question_renderer=None, dialogue_orchestrator=provider)
    run = service.start_run(
        tenant_id="default",
        user_id="1",
        template=_dialogue_template(),
        source_mode="saved_template",
        selected_context_refs=[],
    )
    return service, {"run_id": run["run_id"], "round_index": 0, "user_message": "Thesis", "idempotency_key": "retry"}


@pytest.mark.asyncio
async def test_cancelled_round_can_be_retried_once(fake_chat_workflows_db):
    db = fake_chat_workflows_db
    provider = _PausedDialogue()
    service, request = _start_dialogue(db, provider)
    task = asyncio.create_task(service.respond_to_round(**request))
    await asyncio.wait_for(provider.started.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert db.get_round(request["run_id"], 0, 0)["status"] == "failed"
    provider.release.set()
    assert (await service.respond_to_round(**request))["status"] == "completed"
    assert (await service.respond_to_round(**request))["status"] == "completed"
    assert provider.calls == 2
    assert [row["status"] for row in db.list_rounds(request["run_id"], 0)] == ["completed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("pause_at", ["claim", "release"])
async def test_repeated_cancellation_releases_round_for_retry(fake_chat_workflows_db, monkeypatch, pause_at):
    """A disconnect followed by shutdown must not abandon a committed claim."""
    db = fake_chat_workflows_db
    provider = _PausedDialogue()
    service, request = _start_dialogue(db, provider)
    paused = asyncio.Event()
    resume = asyncio.Event()
    db_call = service._db_call_async

    async def delay_write(method, *args, **kwargs):
        if pause_at == "release" and method == "fail_dialogue_round":
            paused.set()
            await resume.wait()
        result = await db_call(method, *args, **kwargs)
        if pause_at == "claim" and method == "begin_dialogue_round":
            paused.set()
            await resume.wait()
        return result

    with monkeypatch.context() as patch:
        patch.setattr(service, "_db_call_async", delay_write)
        worker = asyncio.create_task(service.respond_to_round(**request))
        if pause_at == "release":
            await asyncio.wait_for(provider.started.wait(), timeout=5)
        else:
            await asyncio.wait_for(paused.wait(), timeout=5)
        worker.cancel()
        if pause_at == "release":
            await asyncio.wait_for(paused.wait(), timeout=5)
        else:
            await asyncio.sleep(0)  # Let the request enter its cancellation handler.
        worker.cancel()
        resume.set()
        with pytest.raises(asyncio.CancelledError):
            await worker

    assert db.get_round(request["run_id"], 0, 0)["status"] == "failed"
    provider.release.set()
    assert (await service.respond_to_round(**request))["status"] == "completed"
    assert provider.calls == (1 if pause_at == "claim" else 2)


@pytest.mark.asyncio
async def test_live_round_rejects_duplicate_then_replays_completed_result(fake_chat_workflows_db):
    db = fake_chat_workflows_db
    provider = _PausedDialogue()
    service, request = _start_dialogue(db, provider)
    other_db = ChatWorkflowsDatabase(db.db_path, client_id="second")
    other = ChatWorkflowService(db=other_db, question_renderer=None, dialogue_orchestrator=provider)
    task = asyncio.create_task(service.respond_to_round(**request))
    await asyncio.wait_for(provider.started.wait(), timeout=5)
    try:
        with pytest.raises(ChatWorkflowConflictError, match="in progress"):
            await asyncio.wait_for(other.respond_to_round(**request), timeout=5)
    finally:
        provider.release.set()
        result = await task
    assert result["status"] == "completed"
    assert (await other.respond_to_round(**request))["status"] == "completed"
    assert provider.calls == 1


@pytest.mark.asyncio
async def test_matching_retry_replays_if_round_finishes_before_claim(fake_chat_workflows_db, monkeypatch):
    db = fake_chat_workflows_db
    provider = _PausedDialogue()
    service, request = _start_dialogue(db, provider)
    other_db = ChatWorkflowsDatabase(db.db_path, client_id="second")
    other = ChatWorkflowService(db=other_db, question_renderer=None, dialogue_orchestrator=provider)
    worker = asyncio.create_task(service.respond_to_round(**request))
    await asyncio.wait_for(provider.started.wait(), timeout=5)
    db_call = other._db_call_async

    async def finish_before_claim(method, *args, **kwargs):
        if method == "begin_dialogue_round":
            provider.release.set()
            await worker
        return await db_call(method, *args, **kwargs)

    monkeypatch.setattr(other, "_db_call_async", finish_before_claim)
    try:
        replay = await other.respond_to_round(**request)
    finally:
        provider.release.set()
        await worker
        other_db.close()
    assert replay["status"] == "completed"
    assert provider.calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["retry", None])
async def test_expired_claim_can_be_recovered_after_restart(fake_chat_workflows_db, monkeypatch, key):
    db = fake_chat_workflows_db
    provider = _PausedDialogue()
    _, request = _start_dialogue(db, provider)
    request["idempotency_key"] = key
    with monkeypatch.context() as patch:
        expired = datetime.now(timezone.utc) - timedelta(days=1)
        patch.setattr(ChatWorkflows_DB, "_utcnow_iso", expired.isoformat)
        assert db.begin_dialogue_round(**request, step_index=0)["outcome"] == "claimed"
    db.close()
    reopened = ChatWorkflowsDatabase(db.db_path, client_id="second")
    other = ChatWorkflowService(db=reopened, question_renderer=None, dialogue_orchestrator=provider)
    provider.release.set()
    with pytest.raises(ChatWorkflowConflictError):
        await other.respond_to_round(**{**request, "user_message": "Different"})
    assert (await other.respond_to_round(**request))["status"] == "completed"
    assert provider.calls == 1
    assert [row["status"] for row in reopened.list_rounds(request["run_id"], 0)] == ["completed"]


@pytest.mark.asyncio
async def test_expired_worker_cannot_finish_or_fail_reclaimed_round(fake_chat_workflows_db, monkeypatch):
    db = fake_chat_workflows_db
    provider = _PausedDialogue()
    service, request = _start_dialogue(db, provider)
    with monkeypatch.context() as patch:
        expired = datetime.now(timezone.utc) - timedelta(days=1)
        patch.setattr(ChatWorkflows_DB, "_utcnow_iso", expired.isoformat)
        task = asyncio.create_task(service.respond_to_round(**request))
        await asyncio.wait_for(provider.started.wait(), timeout=5)
    replacement = db.begin_dialogue_round(**request, step_index=0)
    provider.release.set()
    with pytest.raises(ChatWorkflowConflictError):
        await task
    assert replacement["outcome"] == "claimed"
    assert db.get_round(request["run_id"], 0, 0)["status"] == "pending"
    assert db.get_run(request["run_id"])["status"] == "active"


@pytest.mark.asyncio
@pytest.mark.parametrize("pause_at", ["history", "debate"])
async def test_reclaimed_worker_stops_before_next_model_call(fake_chat_workflows_db, monkeypatch, pause_at):
    """A suspended worker must not send new requests after a replacement completed the round."""
    db = fake_chat_workflows_db
    now = datetime.now(timezone.utc)
    monkeypatch.setattr(ChatWorkflows_DB, "_utcnow_iso", lambda: now.isoformat())
    paused = asyncio.Event()
    resumed = asyncio.Event()
    calls = []

    async def suspend():
        paused.set()
        await resumed.wait()

    async def model(**kwargs):
        moderator = "response_format" in kwargs
        calls.append("moderator" if moderator else "debate")
        if pause_at == "debate" and len(calls) == 1:
            await suspend()
        content = '{"moderator_decision":"finish"}' if moderator else "Counterargument"
        return {"choices": [{"message": {"content": content}}]}

    provider = ChatWorkflowDialogueOrchestrator(llm_caller=model)
    service, request = _start_dialogue(db, provider)
    other_db = ChatWorkflowsDatabase(db.db_path, client_id="replacement")
    other = ChatWorkflowService(db=other_db, question_renderer=None, dialogue_orchestrator=provider)
    db_call = service._db_call_async

    async def load_history(method, *args, **kwargs):
        result = await db_call(method, *args, **kwargs)
        if pause_at == "history" and method == "list_rounds":
            await suspend()
        return result

    monkeypatch.setattr(service, "_db_call_async", load_history)
    worker = asyncio.create_task(service.respond_to_round(**request))
    try:
        await asyncio.wait_for(paused.wait(), timeout=5)
        now += timedelta(seconds=ChatWorkflows_DB.DIALOGUE_LEASE_SECONDS + 1)
        assert (await other.respond_to_round(**request))["status"] == "completed"
    finally:
        resumed.set()
        other_db.close()
    with pytest.raises(ChatWorkflowConflictError):
        await worker
    assert calls == (["debate"] if pause_at == "debate" else []) + ["debate", "moderator"]
    assert [row["status"] for row in db.list_rounds(request["run_id"], 0)] == ["completed"]


@pytest.mark.asyncio
async def test_long_provider_call_renews_claim_before_expiry(fake_chat_workflows_db, monkeypatch):
    db = fake_chat_workflows_db
    provider = _PausedDialogue()
    service, request = _start_dialogue(db, provider)
    now = datetime.now(timezone.utc)
    monkeypatch.setattr(ChatWorkflows_DB, "_utcnow_iso", lambda: now.isoformat())
    monkeypatch.setattr(workflow_service, "DIALOGUE_LEASE_SECONDS", 0.03)
    task = asyncio.create_task(service.respond_to_round(**request))
    await asyncio.wait_for(provider.started.wait(), timeout=5)
    try:
        now += timedelta(seconds=80)
        async with asyncio.timeout(5):
            while db.get_round(request["run_id"], 0, 0)["updated_at"] != now.isoformat():
                await asyncio.sleep(0.01)
        now += timedelta(seconds=80)
        with pytest.raises(ChatWorkflowConflictError, match="in progress"):
            await service.respond_to_round(**request)
    finally:
        provider.release.set()
        result = await task
    assert result["status"] == "completed"
    assert provider.calls == 1


@pytest.mark.asyncio
async def test_keyed_replay_reloads_run_when_completion_lands_before_key_lookup(fake_chat_workflows_db, monkeypatch):
    """A keyed retry that read an active run before another worker completed it returns the fresh completed run."""
    db = fake_chat_workflows_db

    class InstantDialogue:
        async def run_round(self, **kwargs):
            return {
                "debate_llm_message": "Counterargument",
                "moderator_decision": "finish",
                "moderator_summary": "Done.",
                "next_user_prompt": None,
            }

    service, request = _start_dialogue(db, InstantDialogue())
    other_db = ChatWorkflowsDatabase(db.db_path, client_id="completer")
    other = ChatWorkflowService(db=other_db, question_renderer=None, dialogue_orchestrator=InstantDialogue())
    orig_db_call = service._db_call_async
    triggered = False

    async def complete_before_key_lookup(method, *args, **kwargs):
        nonlocal triggered
        if method == "get_round_by_idempotency_key" and not triggered:
            triggered = True
            await other.respond_to_round(**request)
        return await orig_db_call(method, *args, **kwargs)

    monkeypatch.setattr(service, "_db_call_async", complete_before_key_lookup)
    try:
        projected = await service.respond_to_round(**request)
    finally:
        other_db.close()
    assert projected["status"] == "completed"
    assert projected["completed_at"] is not None


def test_begin_dialogue_round_returns_conflict_when_position_and_key_hit_distinct_rows(fake_chat_workflows_db):
    db = fake_chat_workflows_db
    service, request = _start_dialogue(db, _PausedDialogue())
    run_id = request["run_id"]
    first = db.begin_dialogue_round(
        run_id=run_id, step_index=0, round_index=0, user_message="msg-0", idempotency_key="key-0"
    )
    assert first["outcome"] == "claimed"
    assert db.complete_dialogue_round(
        run_id=run_id,
        step_index=0,
        round_index=0,
        claim_token=first["claim_token"],
        debate_llm_message="reply-0",
        moderator_decision="continue",
        moderator_summary="continue",
        next_user_prompt="next",
        next_round_index=1,
        next_step_index=0,
        next_status="active",
        completed_at=None,
    )["outcome"] == "completed"
    second = db.begin_dialogue_round(
        run_id=run_id, step_index=0, round_index=1, user_message="msg-1", idempotency_key="key-1"
    )
    assert second["outcome"] == "claimed"

    # Position (0, 0) matches the completed row while idempotency_key='key-1' matches the pending round 1 row.
    dual = db.begin_dialogue_round(
        run_id=run_id, step_index=0, round_index=0, user_message="msg-0", idempotency_key="key-1"
    )
    assert dual["outcome"] == "conflict"


@pytest.mark.asyncio
async def test_respond_to_round_continues_same_step(fake_chat_workflows_db):
    class FakeDialogueOrchestrator:
        async def run_round(self, **kwargs):
            return {
                "debate_llm_message": "Counterargument",
                "moderator_decision": "continue",
                "moderator_summary": "Push harder on the weakest premise.",
                "next_user_prompt": "Defend your evidence.",
            }

    service = ChatWorkflowService(
        db=fake_chat_workflows_db,
        question_renderer=None,
        dialogue_orchestrator=FakeDialogueOrchestrator(),
    )
    run = service.start_run(
        tenant_id="default",
        user_id="user-1",
        template={
            "id": 20,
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
        source_mode="saved_template",
        selected_context_refs=[],
    )

    result = await service.respond_to_round(
        run_id=run["run_id"],
        round_index=0,
        user_message="My thesis is sound.",
        idempotency_key="round-1",
    )

    assert result["status"] == "active"
    assert result["current_step_index"] == 0
    assert result["current_step_kind"] == "dialogue_round_step"
    assert result["current_round_index"] == 1
    assert result["current_prompt"] == "Defend your evidence."
    assert len(result["rounds"]) == 1
    assert result["rounds"][0]["moderator_decision"] == "continue"


@pytest.mark.asyncio
async def test_respond_to_round_replays_completed_round_with_same_idempotency_key(
    fake_chat_workflows_db,
):
    class CountingDialogueOrchestrator:
        def __init__(self):
            self.calls = 0

        async def run_round(self, **kwargs):
            self.calls += 1
            return {
                "debate_llm_message": "Counterargument",
                "moderator_decision": "continue",
                "moderator_summary": "Push harder on the weakest premise.",
                "next_user_prompt": "Defend your evidence.",
            }

    orchestrator = CountingDialogueOrchestrator()
    service = ChatWorkflowService(
        db=fake_chat_workflows_db,
        question_renderer=None,
        dialogue_orchestrator=orchestrator,
    )
    run = service.start_run(
        tenant_id="default",
        user_id="user-1",
        template=_dialogue_template(),
        source_mode="saved_template",
        selected_context_refs=[],
    )

    first = await service.respond_to_round(
        run_id=run["run_id"],
        round_index=0,
        user_message="My thesis is sound.",
        idempotency_key="round-1",
    )
    events = fake_chat_workflows_db.list_events(run["run_id"])
    replay = await service.respond_to_round(
        run_id=run["run_id"],
        round_index=0,
        user_message="My thesis is sound.",
        idempotency_key="round-1",
    )

    rounds = fake_chat_workflows_db.list_rounds(run["run_id"], 0)

    assert first["current_round_index"] == 1
    assert replay == first
    assert fake_chat_workflows_db.list_events(run["run_id"]) == events
    assert orchestrator.calls == 1
    assert len(rounds) == 1


@pytest.mark.asyncio
async def test_respond_to_round_replays_final_round_after_run_completion(
    fake_chat_workflows_db,
):
    class CountingDialogueOrchestrator:
        def __init__(self):
            self.calls = 0

        async def run_round(self, **kwargs):
            self.calls += 1
            return {
                "debate_llm_message": "Counterargument",
                "moderator_decision": "finish",
                "moderator_summary": "The thesis has been adequately tested.",
                "next_user_prompt": None,
            }

    orchestrator = CountingDialogueOrchestrator()
    service = ChatWorkflowService(
        db=fake_chat_workflows_db,
        question_renderer=None,
        dialogue_orchestrator=orchestrator,
    )
    run = service.start_run(
        tenant_id="default",
        user_id="user-1",
        template=_dialogue_template(),
        source_mode="saved_template",
        selected_context_refs=[],
    )

    first = await service.respond_to_round(
        run_id=run["run_id"],
        round_index=0,
        user_message="My thesis is sound.",
        idempotency_key="round-1",
    )
    events = fake_chat_workflows_db.list_events(run["run_id"])
    replay = await service.respond_to_round(
        run_id=run["run_id"],
        round_index=0,
        user_message="My thesis is sound.",
        idempotency_key="round-1",
    )

    assert first["status"] == "completed"
    assert replay == first
    assert fake_chat_workflows_db.list_events(run["run_id"]) == events
    assert orchestrator.calls == 1
    assert len(fake_chat_workflows_db.list_rounds(run["run_id"], 0)) == 1


@pytest.mark.asyncio
async def test_respond_to_round_rejects_idempotency_key_reuse_for_different_message(
    fake_chat_workflows_db,
):
    class CountingDialogueOrchestrator:
        async def run_round(self, **kwargs):
            return {
                "debate_llm_message": "Counterargument",
                "moderator_decision": "continue",
                "moderator_summary": "Push harder on the weakest premise.",
                "next_user_prompt": "Defend your evidence.",
            }

    service = ChatWorkflowService(
        db=fake_chat_workflows_db,
        question_renderer=None,
        dialogue_orchestrator=CountingDialogueOrchestrator(),
    )
    run = service.start_run(
        tenant_id="default",
        user_id="user-1",
        template=_dialogue_template(),
        source_mode="saved_template",
        selected_context_refs=[],
    )

    await service.respond_to_round(
        run_id=run["run_id"],
        round_index=0,
        user_message="My thesis is sound.",
        idempotency_key="round-1",
    )

    with pytest.raises(ChatWorkflowConflictError, match="different dialogue round"):
        await service.respond_to_round(
            run_id=run["run_id"],
            round_index=0,
            user_message="A different message.",
            idempotency_key="round-1",
        )


@pytest.mark.asyncio
async def test_respond_to_round_rejects_idempotency_key_reuse_in_later_dialogue_step(
    fake_chat_workflows_db: ChatWorkflowsDatabase,
) -> None:
    class CountingDialogueOrchestrator:
        def __init__(self) -> None:
            self.calls = 0

        async def run_round(self, **kwargs: Any) -> dict[str, str | None]:
            self.calls += 1
            return {
                "debate_llm_message": "Counterargument",
                "moderator_decision": "finish",
                "moderator_summary": "The thesis has been adequately tested.",
                "next_user_prompt": None,
            }

    orchestrator = CountingDialogueOrchestrator()
    service = ChatWorkflowService(
        db=fake_chat_workflows_db,
        question_renderer=None,
        dialogue_orchestrator=orchestrator,
    )
    run = service.start_run(
        tenant_id="default",
        user_id="user-1",
        template=_dialogue_template(
            extra_steps=[
                {
                    "id": "second-debate",
                    "step_index": 1,
                    "step_type": "dialogue_round_step",
                    "base_question": "Restate your thesis.",
                    "question_mode": "stock",
                    "context_refs": [],
                    "dialogue_config": {
                        "goal_prompt": "Stress-test the revised thesis.",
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
            ]
        ),
        source_mode="saved_template",
        selected_context_refs=[],
    )

    first = await service.respond_to_round(
        run_id=run["run_id"],
        round_index=0,
        user_message="My thesis is sound.",
        idempotency_key="round-1",
    )

    assert first["current_step_index"] == 1

    with pytest.raises(ChatWorkflowConflictError, match="different dialogue round"):
        await service.respond_to_round(
            run_id=run["run_id"],
            round_index=0,
            user_message="My thesis is sound.",
            idempotency_key="round-1",
        )

    assert orchestrator.calls == 1


@pytest.mark.asyncio
async def test_finished_round_replays_when_later_dialogue_has_a_different_active_index(
    fake_chat_workflows_db: ChatWorkflowsDatabase,
) -> None:
    class ContinuingOrchestrator:
        calls = 0

        async def run_round(self, **kwargs: Any) -> dict[str, str]:
            self.calls += 1
            return {
                "debate_llm_message": "Explain further.",
                "moderator_decision": "continue",
                "next_user_prompt": "What evidence do you have?",
            }

    orchestrator = ContinuingOrchestrator()
    service = ChatWorkflowService(db=fake_chat_workflows_db, question_renderer=None, dialogue_orchestrator=orchestrator)
    next_step = dict(_dialogue_template()["steps"][0], id="second", step_index=1)
    run = service.start_run(
        tenant_id="default",
        user_id="user-1",
        template=_dialogue_template(max_rounds=2, extra_steps=[next_step]),
        source_mode="saved_template",
        selected_context_refs=[],
    )
    await service.respond_to_round(run_id=run["run_id"], round_index=0, user_message="My thesis.")
    submission = {"run_id": run["run_id"], "round_index": 1, "user_message": "Evidence.", "idempotency_key": "proof"}
    result = await service.respond_to_round(**submission)
    assert (result["current_step_index"], result["current_round_index"]) == (1, 0)
    events = fake_chat_workflows_db.list_events(run["run_id"])

    assert await service.respond_to_round(**submission) == result
    assert orchestrator.calls == 2
    assert fake_chat_workflows_db.list_events(run["run_id"]) == events


@pytest.mark.asyncio
async def test_respond_to_round_finish_advances_to_next_step(fake_chat_workflows_db):
    class FakeDialogueOrchestrator:
        calls = 0

        async def run_round(self, **kwargs):
            self.calls += 1
            return {
                "debate_llm_message": "Your premise fails.",
                "moderator_decision": "finish",
                "moderator_summary": "The thesis has been adequately tested.",
                "next_user_prompt": None,
            }

    orchestrator = FakeDialogueOrchestrator()
    service = ChatWorkflowService(
        db=fake_chat_workflows_db,
        question_renderer=None,
        dialogue_orchestrator=orchestrator,
    )
    run = service.start_run(
        tenant_id="default",
        user_id="user-1",
        template={
            "id": 21,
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
                },
                {
                    "id": "reflection",
                    "step_index": 1,
                    "step_type": "question_step",
                    "base_question": "What changed after the dialogue?",
                    "question_mode": "stock",
                    "context_refs": [],
                },
            ],
        },
        source_mode="saved_template",
        selected_context_refs=[],
    )

    result = await service.respond_to_round(
        run_id=run["run_id"],
        round_index=0,
        user_message="My thesis is sound.",
        idempotency_key="round-1",
    )

    assert result["status"] == "active"
    assert result["current_step_index"] == 1
    assert result["current_step_kind"] == "question_step"
    assert result["current_step"]["displayed_question"] == "What changed after the dialogue?"

    events = fake_chat_workflows_db.list_events(run["run_id"])
    replay = await service.respond_to_round(
        run_id=run["run_id"],
        round_index=0,
        user_message="  My thesis is sound.  ",
        idempotency_key="round-1",
    )

    assert replay == result
    with pytest.raises(ChatWorkflowConflictError, match="different dialogue round"):
        await service.respond_to_round(
            run_id=run["run_id"],
            round_index=0,
            user_message="Revised thesis.",
            idempotency_key="round-1",
        )
    assert orchestrator.calls == 1
    assert fake_chat_workflows_db.list_events(run["run_id"]) == events


@pytest.mark.asyncio
async def test_respond_to_round_marks_round_failed_when_orchestrator_errors(fake_chat_workflows_db):
    class FailingDialogueOrchestrator:
        async def run_round(self, **kwargs):
            raise RuntimeError("provider offline")

    service = ChatWorkflowService(
        db=fake_chat_workflows_db,
        question_renderer=None,
        dialogue_orchestrator=FailingDialogueOrchestrator(),
    )
    run = service.start_run(
        tenant_id="default",
        user_id="user-1",
        template={
            "id": 22,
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
        source_mode="saved_template",
        selected_context_refs=[],
    )

    with pytest.raises(RuntimeError, match="provider offline"):
        await service.respond_to_round(
            run_id=run["run_id"],
            round_index=0,
            user_message="My thesis is sound.",
            idempotency_key="round-1",
        )

    rounds = fake_chat_workflows_db.list_rounds(run["run_id"], 0)
    refreshed_run = fake_chat_workflows_db.get_run(run["run_id"])

    assert rounds[0]["status"] == "failed"
    assert refreshed_run["active_round_index"] == 0


@pytest.mark.asyncio
async def test_respond_to_round_allows_retry_after_failed_attempt_with_same_idempotency_key(
    fake_chat_workflows_db,
):
    class FlakyDialogueOrchestrator:
        def __init__(self):
            self.calls = 0

        async def run_round(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("provider offline")
            return {
                "debate_llm_message": "Your premise still has gaps.",
                "moderator_decision": "finish",
                "moderator_summary": "The round completed after retry.",
                "next_user_prompt": None,
            }

    orchestrator = FlakyDialogueOrchestrator()
    service = ChatWorkflowService(
        db=fake_chat_workflows_db,
        question_renderer=None,
        dialogue_orchestrator=orchestrator,
    )
    run = service.start_run(
        tenant_id="default",
        user_id="user-1",
        template={
            "id": 23,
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
        source_mode="saved_template",
        selected_context_refs=[],
    )

    with pytest.raises(RuntimeError, match="provider offline"):
        await service.respond_to_round(
            run_id=run["run_id"],
            round_index=0,
            user_message="My thesis is sound.",
            idempotency_key="round-1",
        )

    retried = await service.respond_to_round(
        run_id=run["run_id"],
        round_index=0,
        user_message="My thesis is sound.",
        idempotency_key="round-1",
    )

    rounds = fake_chat_workflows_db.list_rounds(run["run_id"], 0)

    assert retried["status"] == "completed"
    assert orchestrator.calls == 2
    assert len(rounds) == 1
    assert rounds[0]["status"] == "completed"


@pytest.mark.asyncio
async def test_respond_to_round_preserves_current_prompt_when_continue_omits_next_prompt(
    fake_chat_workflows_db,
):
    class PromptingDialogueOrchestrator:
        def __init__(self):
            self.calls = 0

        async def run_round(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return {
                    "debate_llm_message": "Counterargument one.",
                    "moderator_decision": "continue",
                    "moderator_summary": "Push on the weakest premise.",
                    "next_user_prompt": "Defend your evidence.",
                }
            return {
                "debate_llm_message": "Counterargument two.",
                "moderator_decision": "continue",
                "moderator_summary": "Stay on the current point.",
                "next_user_prompt": None,
            }

    service = ChatWorkflowService(
        db=fake_chat_workflows_db,
        question_renderer=None,
        dialogue_orchestrator=PromptingDialogueOrchestrator(),
    )
    run = service.start_run(
        tenant_id="default",
        user_id="user-1",
        template={
            "id": 24,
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
        source_mode="saved_template",
        selected_context_refs=[],
    )

    first = await service.respond_to_round(
        run_id=run["run_id"],
        round_index=0,
        user_message="My thesis is sound.",
        idempotency_key="round-1",
    )
    second = await service.respond_to_round(
        run_id=run["run_id"],
        round_index=1,
        user_message="Here is my evidence.",
        idempotency_key="round-2",
    )

    assert first["current_prompt"] == "Defend your evidence."
    assert second["current_prompt"] == "Defend your evidence."
    assert second["current_round_index"] == 2
