"""SQLite race, rollback and replay contracts for chat workflows."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier, Event
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints.chat_workflows import answer_run_step, cancel_run
from tldw_Server_API.app.api.v1.schemas.chat_workflows import SubmitAnswerRequest
from tldw_Server_API.app.core.Chat_Workflows.service import ChatWorkflowService
from tldw_Server_API.app.core.DB_Management.ChatWorkflows_DB import ChatWorkflowsDatabase

pytestmark = pytest.mark.integration
OWNER = {"tenant_id": "default", "user_id": "owner"}


@pytest.fixture
def service(tmp_path: Path) -> Iterator[ChatWorkflowService]:
    db = ChatWorkflowsDatabase(tmp_path / "workflows.db", client_id="first")
    orchestrator = AsyncMock()
    orchestrator.run_round.return_value = {"debate_llm_message": "Response", "moderator_decision": "finish"}
    try:
        yield ChatWorkflowService(db=db, question_renderer=None, dialogue_orchestrator=orchestrator)
    finally:
        db.close()


@pytest.fixture
def peer(service: ChatWorkflowService) -> Iterator[ChatWorkflowService]:
    db = ChatWorkflowsDatabase(service.db.db_path, client_id="second")
    try:
        yield ChatWorkflowService(db=db, question_renderer=None, dialogue_orchestrator=service.dialogue_orchestrator)
    finally:
        db.close()


def _start(
    service: ChatWorkflowService, *, dialogue: bool = False, more: bool = False, next_mode: str = "stock"
) -> str:
    steps: list[dict[str, Any]] = [{"base_question": "Why?"}]
    if dialogue:
        steps[0].update(step_type="dialogue_round_step", dialogue_config={"max_rounds": 2})
    if more:
        steps.append({"base_question": "What next?", "question_mode": next_mode})
    run = service.start_run(
        tenant_id=OWNER["tenant_id"],
        user_id=OWNER["user_id"],
        template={"steps": steps},
        source_mode="generated_draft",
        selected_context_refs=[],
    )
    return run["run_id"]


async def _submit(service: ChatWorkflowService, run_id: str, *, dialogue: bool) -> dict[str, Any]:
    if dialogue:
        return await service.respond_to_round(
            run_id=run_id, round_index=0, user_message="Because", idempotency_key="key"
        )
    return await service.record_answer(run_id=run_id, step_index=0, answer_text="Because", idempotency_key="key")


async def _cancel(service: ChatWorkflowService, run_id: str) -> dict[str, Any]:
    return await cancel_run(run_id=run_id, user_context=OWNER, db=service.db, service=service)


@contextmanager
def _reject_event(db: ChatWorkflowsDatabase, event_type: str) -> Iterator[None]:
    """Fail the actual event insert, without replacing the transition or transaction."""
    db._conn.create_function("blocked_event", 0, lambda: event_type)
    db._conn.execute("""
        CREATE TEMP TRIGGER reject_event BEFORE INSERT ON chat_workflow_run_events
        WHEN NEW.event_type = blocked_event()
        BEGIN SELECT RAISE(ABORT, 'event insert failed'); END
    """)
    try:
        yield
    finally:
        db._conn.execute("DROP TRIGGER reject_event")
        db._conn.create_function("blocked_event", 0, None)


def _events(db: ChatWorkflowsDatabase, run_id: str) -> list[tuple[str, dict[str, Any]]]:
    rows = db.list_events(run_id)
    assert [row["seq"] for row in rows] == list(range(1, len(rows) + 1))
    assert all(row["run_id"] == run_id for row in rows)
    return [(row["event_type"], json.loads(row["payload_json"])) for row in rows]


def test_failed_start_never_exposes_an_eventless_run(service: ChatWorkflowService) -> None:
    with _reject_event(service.db, "run_started"), pytest.raises(sqlite3.IntegrityError, match="event insert failed"):
        _start(service)
    assert service.db._conn.execute("SELECT COUNT(*) FROM chat_workflow_runs").fetchone()[0] == 0
    run_id = _start(service)
    assert _events(service.db, run_id) == [("run_started", {"source_mode": "generated_draft", "step_count": 1})]


@pytest.mark.asyncio
@pytest.mark.parametrize("dialogue", [False, True], ids=["answer", "round"])
@pytest.mark.parametrize("final", [False, True], ids=["advance", "complete"])
async def test_failed_transition_can_retry_once_and_replay(
    service: ChatWorkflowService, dialogue: bool, final: bool
) -> None:
    if dialogue and not final:
        service.dialogue_orchestrator.run_round.return_value["moderator_decision"] = "continue"
    run_id = _start(service, dialogue=dialogue, more=not (dialogue or final))
    db = service.db
    before = db.get_run(run_id)
    event = "run_completed" if final else ("dialogue_round_completed" if dialogue else "step_answered")
    with _reject_event(db, event), pytest.raises(sqlite3.IntegrityError, match="event insert failed"):
        await _submit(service, run_id, dialogue=dialogue)
    assert db.get_run(run_id) == before
    assert db.list_answers(run_id) == []
    assert [kind for kind, _ in _events(db, run_id)] == ["run_started"]
    if dialogue:
        assert db.get_round(run_id, 0, 0)["status"] == "failed"

    result = await _submit(service, run_id, dialogue=dialogue)
    assert result["status"] == ("completed" if final else "active")
    if dialogue:
        expected = {
            "step_index": 0,
            "round_index": 0,
            "moderator_decision": "finish" if final else "continue",
            "advanced_to_step_index": int(final),
            "next_round_index": int(not final),
        }
        assert [row["status"] for row in db.list_rounds(run_id, 0)] == ["completed"]
    else:
        expected = (
            {"final_step_index": 0, "answer_count": 1} if final else {"answered_step_index": 0, "next_step_index": 1}
        )
        assert len(db.list_answers(run_id)) == 1
    assert [pair for pair in _events(db, run_id) if pair[0] != "question_rendered"][1:] == [(event, expected)]
    changes = db._conn.total_changes
    replay = await _submit(service, run_id, dialogue=dialogue)
    assert replay["status"] == result["status"]
    if dialogue:
        assert service.dialogue_orchestrator.run_round.await_count == 2
        db.fail_dialogue_round(run_id=run_id, step_index=0, round_index=0)
        assert db.get_round(run_id, 0, 0)["status"] == "completed"
    assert db._conn.total_changes == changes


@pytest.mark.asyncio
async def test_failed_cancel_is_retryable(service: ChatWorkflowService) -> None:
    run_id = _start(service)
    with _reject_event(service.db, "run_canceled"), pytest.raises(sqlite3.IntegrityError, match="event insert failed"):
        await _cancel(service, run_id)
    run = service.db.get_run(run_id)
    assert run["status"] == "active" and run["canceled_at"] is None
    assert (await _cancel(service, run_id))["status"] == "canceled"
    assert _events(service.db, run_id)[1:] == [("run_canceled", {"status": "canceled"})]


@pytest.mark.asyncio
async def test_simultaneous_cancels_share_one_timestamp_and_event(
    service: ChatWorkflowService, peer: ChatWorkflowService, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = _start(service)
    barrier = Barrier(2, timeout=10)

    def synchronize(db: ChatWorkflowsDatabase) -> None:
        original = db.get_run

        def read_once(key: str) -> dict[str, Any] | None:
            row = original(key)
            if row and row["status"] == "active":
                barrier.wait()
            return row

        monkeypatch.setattr(db, "get_run", read_once)

    synchronize(service.db)
    synchronize(peer.db)
    first, second = await asyncio.gather(_cancel(service, run_id), _cancel(peer, run_id))
    repeated = await _cancel(service, run_id)
    assert first["canceled_at"] == second["canceled_at"] == repeated["canceled_at"]
    assert repeated["canceled_at"]
    assert _events(peer.db, run_id)[1:] == [("run_canceled", {"status": "canceled"})]


@pytest.mark.asyncio
@pytest.mark.parametrize("dialogue", [False, True], ids=["answer", "round"])
@pytest.mark.parametrize("cancel_wins", [False, True], ids=["finish-first", "cancel-first"])
async def test_first_terminal_transition_wins(
    service: ChatWorkflowService,
    peer: ChatWorkflowService,
    monkeypatch: pytest.MonkeyPatch,
    dialogue: bool,
    cancel_wins: bool,
) -> None:
    """Pause after cancel authorization or immediately before the worker's final write."""
    run_id = _start(service, dialogue=dialogue)
    waiting, release = Event(), Event()
    method = ("complete_dialogue_round" if dialogue else "record_answer_transition") if cancel_wins else "get_run"
    original = getattr(service.db, method)

    def delayed(*args: Any, **kwargs: Any) -> Any:
        row = None if cancel_wins else original(*args, **kwargs)
        waiting.set()
        if not release.wait(10):
            raise TimeoutError("winning transition did not finish")
        return original(*args, **kwargs) if cancel_wins else row

    monkeypatch.setattr(service.db, method, delayed)
    pending = asyncio.create_task(
        _submit(service, run_id, dialogue=dialogue) if cancel_wins else _cancel(service, run_id)
    )
    try:
        assert await asyncio.to_thread(waiting.wait, 10)
        if cancel_wins:
            await _cancel(peer, run_id)
        else:
            await _submit(peer, run_id, dialogue=dialogue)
    finally:
        release.set()

    if cancel_wins:
        with pytest.raises(ValueError, match="not active|state changed"):
            await pending
        run = peer.db.get_run(run_id)
        assert run["status"] == "canceled" and run["completed_at"] is None
        assert run["current_step_index"] == 0
        assert peer.db.list_answers(run_id) == []
        assert _events(peer.db, run_id)[-1] == ("run_canceled", {"status": "canceled"})
    else:
        with pytest.raises(HTTPException) as error:
            await pending
        assert (error.value.status_code, error.value.detail) == (400, "Completed runs cannot be canceled")
        run = peer.db.get_run(run_id)
        assert run["status"] == "completed" and run["canceled_at"] is None
        assert _events(peer.db, run_id)[-1][0] == "run_completed"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["stock", "llm_phrased"])
async def test_replay_does_not_render_an_uncached_followup(service: ChatWorkflowService, mode: str) -> None:
    """A replay after the commit must not start fresh rendering work."""
    run_id = _start(service, more=True, next_mode=mode)
    renderer = AsyncMock()
    renderer.render_question.return_value = {"displayed_question": "What next?"}
    service.question_renderer = renderer
    service.db.record_answer_transition(
        run_id=run_id,
        expected_step_index=0,
        next_step_index=1,
        next_status="active",
        completed_at=None,
        step_id="step-1",
        displayed_question="Why?",
        answer_text="Because",
        question_generation_meta={},
        idempotency_key="key",
    )
    before = service.db.list_events(run_id)
    result = await answer_run_step(
        run_id=run_id,
        payload=SubmitAnswerRequest(step_index=0, answer_text="Because", idempotency_key="key"),
        user_context=OWNER,
        db=service.db,
        service=service,
    )
    assert (result["status"], result["current_step_index"]) == ("active", 1)
    renderer.render_question.assert_not_awaited()
    assert result["current_question"] == ("What next?" if mode == "stock" else None)
    assert service.db.list_events(run_id) == before
    assert (await service.get_current_step(run_id))["displayed_question"] == "What next?"
    await service.record_answer(run_id=run_id, step_index=1, answer_text="Check")
    assert _events(service.db, run_id)[-1] == ("run_completed", {"final_step_index": 1, "answer_count": 2})


def test_cancellation_rechecks_the_authorized_owner(service: ChatWorkflowService) -> None:
    run_id = _start(service)
    db = service.db
    assert db.cancel_run(run_id, tenant_id="other", user_id=OWNER["user_id"]) is None
    assert db.cancel_run(run_id, tenant_id=OWNER["tenant_id"], user_id="other") is None
    assert db.get_run(run_id)["status"] == "active"
    assert [kind for kind, _ in _events(db, run_id)] == ["run_started"]


@pytest.mark.asyncio
async def test_already_admitted_duplicate_answer_replays_after_completion(service: ChatWorkflowService) -> None:
    run_id = _start(service)
    await _submit(service, run_id, dialogue=False)
    db = service.db
    changes = db._conn.total_changes
    # An unkeyed duplicate still matches the completed answer by step and text.
    result = db.record_answer_transition(
        run_id=run_id,
        expected_step_index=0,
        next_step_index=1,
        next_status="completed",
        completed_at=None,
        step_id="step-1",
        displayed_question="Why?",
        answer_text="Because",
        question_generation_meta={},
    )
    assert (result["outcome"], result["run"]["status"]) == ("replayed", "completed")
    assert db._conn.total_changes == changes


@pytest.mark.asyncio
@pytest.mark.parametrize("dialogue", [False, True], ids=["answer", "round"])
@pytest.mark.parametrize("terminal", ["canceled", "completed"])
async def test_terminal_transition_during_followup_render_preserves_history(
    service: ChatWorkflowService, peer: ChatWorkflowService, dialogue: bool, terminal: str
) -> None:
    run_id = _start(service, dialogue=dialogue, more=True, next_mode="llm_phrased")
    renderer = AsyncMock()
    service.question_renderer = renderer

    async def finish_during_render(**kwargs: Any) -> dict[str, str]:
        if terminal == "canceled":
            await _cancel(peer, run_id)
        else:
            await peer.record_answer(run_id=run_id, step_index=1, answer_text="Done")
        return {"displayed_question": "Too late"}

    renderer.render_question.side_effect = finish_during_render
    result = await _submit(service, run_id, dialogue=dialogue)
    assert _events(peer.db, run_id)[-1][0] == f"run_{terminal}"
    assert result["status"] == terminal
    assert result["current_question"] is None
    persisted = peer.db.get_run(run_id)
    assert persisted is not None
    assert result[f"{terminal}_at"] == persisted[f"{terminal}_at"]
    assert result["answers"] == peer.db.list_answers(run_id)


@pytest.mark.asyncio
async def test_retry_after_dialogue_advanced_to_uncached_question(service: ChatWorkflowService) -> None:
    run_id = _start(service, dialogue=True, more=True, next_mode="llm_phrased")
    renderer = AsyncMock()
    renderer.render_question.return_value = {"displayed_question": "What next?"}
    service.question_renderer = renderer
    db = service.db
    with _reject_event(db, "question_rendered"), pytest.raises(sqlite3.IntegrityError, match="event insert failed"):
        await _submit(service, run_id, dialogue=True)
    assert [kind for kind, _ in _events(db, run_id)] == ["run_started", "dialogue_round_completed"]
    changes = db._conn.total_changes
    replay = await _submit(service, run_id, dialogue=True)
    assert (replay["status"], replay["current_step_index"], replay["current_question"]) == ("active", 1, None)
    assert db._conn.total_changes == changes
    renderer.render_question.assert_awaited_once()
    assert service.dialogue_orchestrator is not None
    service.dialogue_orchestrator.run_round.assert_awaited_once()


@pytest.mark.asyncio
async def test_duplicate_admitted_before_round_claim_replays_after_completion(
    service: ChatWorkflowService, peer: ChatWorkflowService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The winning request commits between the duplicate's key lookup and claim."""
    run_id = _start(service, dialogue=True)
    original = service._db_call_async

    async def complete_before_claim(method_name: str, *args: Any, **kwargs: Any) -> Any:
        if method_name == "begin_dialogue_round":
            await _submit(peer, run_id, dialogue=True)
        return await original(method_name, *args, **kwargs)

    monkeypatch.setattr(service, "_db_call_async", complete_before_claim)
    changes = service.db._conn.total_changes
    replay = await _submit(service, run_id, dialogue=True)
    assert replay["status"] == "completed"
    assert [kind for kind, _ in _events(service.db, run_id)] == ["run_started", "run_completed"]
    assert service.db._conn.total_changes == changes
    assert service.dialogue_orchestrator is not None
    service.dialogue_orchestrator.run_round.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("submit_answer", [False, True], ids=["reader", "answer"])
async def test_first_published_question_wins_during_render(
    service: ChatWorkflowService, peer: ChatWorkflowService, submit_answer: bool
) -> None:
    """A reader publishes the active question while another connection is rendering it."""
    run_id = service.start_run(
        **OWNER,
        template={"steps": [{"base_question": "Why?", "question_mode": "llm_phrased"}]},
        source_mode="generated_draft",
        selected_context_refs=[],
    )["run_id"]
    first = {"displayed_question": "Already visible", "question_generation_meta": {"model": "first"}}
    peer.question_renderer = AsyncMock()
    peer.question_renderer.render_question.return_value = first

    async def delayed_render(**kwargs: Any) -> dict[str, Any]:
        await peer.get_current_step(run_id)
        return {"displayed_question": "Late draft", "question_generation_meta": {"model": "second"}}

    service.question_renderer = AsyncMock()
    service.question_renderer.render_question.side_effect = delayed_render
    if submit_answer:
        await _submit(service, run_id, dialogue=False)
        answer = peer.db.get_answer(run_id, 0)
        assert answer is not None  # nosec B101 - pytest assertion
        assert answer["displayed_question"] == first["displayed_question"]  # nosec B101 - pytest assertion
        assert json.loads(answer["question_generation_meta_json"]) == first["question_generation_meta"]  # nosec B101 - pytest assertion
    else:
        step = await service.get_current_step(run_id)
        assert step == await peer.get_current_step(run_id)  # nosec B101 - pytest assertion
        assert step is not None and step["displayed_question"] == first["displayed_question"]  # nosec B101 - pytest assertion
    renders = [payload for event, payload in _events(peer.db, run_id) if event == "question_rendered"]
    assert [payload["displayed_question"] for payload in renders] == [first["displayed_question"]]  # nosec B101 - pytest assertion


def test_render_lookup_matches_only_the_requested_step_and_run(service: ChatWorkflowService) -> None:
    """A legacy string index remains a cache hit even after newer events."""
    db = service.db
    run_id = _start(service)
    other = _start(service)
    legacy = {"step_index": "0", "displayed_question": "Original"}
    db.append_event(run_id, "question_rendered", legacy)
    db.append_event(run_id, "question_rendered", {"step_index": 1, "displayed_question": "Next"})
    db.append_event(other, "question_rendered", {"step_index": 0, "displayed_question": "Other"})
    assert db.get_rendered_question(run_id, 0) == legacy  # nosec B101 - pytest assertion
    assert db.get_rendered_question(run_id, 2) is None  # nosec B101 - pytest assertion
