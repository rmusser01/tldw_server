"""Exercise terminal and advisory content adapter outcomes through both run loops."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.DB_Management.Workflows_DB import WorkflowsDatabase
from tldw_Server_API.app.core.Workflows import engine
from tldw_Server_API.app.core.Workflows.adapters.content import generation, rerank

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]
_PRIVATE = "private-provider-content"
_RERANK = {"query": "stars", "documents": [{"content": "Vega"}]}


@pytest.fixture(params=["fresh", "resume"])
def entry(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture
def db(tmp_path: Path) -> Iterator[WorkflowsDatabase]:
    database = WorkflowsDatabase(str(tmp_path / "workflow.db"))
    try:
        yield database
    finally:
        database.close()


async def _execute(
    db: WorkflowsDatabase,
    entry: str,
    kind: str,
    config: dict[str, Any],
    *,
    on_failure: bool = False,
) -> None:
    """Persist a real definition and resume after a human gate when requested."""
    step = {"id": "content", "type": kind, "config": config, "retry": 1}
    steps = [step, {"id": "normal", "type": "log", "config": {"message": "ordinary action"}}]
    if on_failure:
        step["on_failure"] = "handler"
        steps.append({"id": "handler", "type": "log", "config": {"message": "handled"}})
    if entry == "resume":
        steps.insert(0, {"id": "gate", "type": "wait_for_human", "config": {"assigned_to_user_id": "1"}})
    db.create_run(
        run_id="run",
        tenant_id="default",
        user_id="1",
        inputs={},
        workflow_id=None,
        definition_version=1,
        definition_snapshot={"name": "generation", "version": 1, "steps": steps},
    )
    workflow = engine.WorkflowEngine(db)
    await workflow.start_run("run", engine.RunMode.SYNC)
    if entry == "resume":
        assert db.get_run("run").status == "waiting_human"  # nosec B101
        await workflow.continue_run("run", after_step_id="gate")


def _response(text: str) -> dict[str, Any]:
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


@pytest.mark.parametrize("failure", ["slides_generate_error", "json_parse_failed", "rerank_error", "invalid_strategy"])
async def test_terminal_generation_failure_is_persisted(
    db: WorkflowsDatabase, monkeypatch: pytest.MonkeyPatch, entry: str, failure: str
) -> None:
    monkeypatch.setattr(engine.asyncio, "sleep", AsyncMock())
    permanent = failure == "invalid_strategy"
    if failure in {"rerank_error", "invalid_strategy"}:
        from tldw_Server_API.app.core.RAG.rag_service import advanced_reranking

        def fail_provider(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError(_PRIVATE)

        monkeypatch.setattr(rerank, "is_test_mode", lambda: False)
        monkeypatch.setattr(advanced_reranking, "create_reranker", fail_provider)
        await _execute(db, entry, "rerank", {**_RERANK, "strategy": _PRIVATE if permanent else "flashrank"})
    else:
        provider = AsyncMock(return_value=_response(_PRIVATE))
        if failure == "slides_generate_error":
            provider.side_effect = RuntimeError(_PRIVATE)
        monkeypatch.setattr(generation, "perform_chat_api_call_async", provider)
        await _execute(db, entry, "slides_generate", {"content": "Create a deck"})
    run = db.get_run("run")
    steps = {step["step_id"]: step for step in db.list_step_runs(run_id="run")}
    attempts = db.list_step_attempts(run_id="run", step_id="content")
    reason = "validation_error:invalid_strategy" if permanent else failure
    assert (run.status, run.error) == ("failed", reason)  # nosec B101
    assert steps["content"]["status"] == "failed" and "normal" not in steps  # nosec B101
    assert len(attempts) == (1 if permanent else 2)  # nosec B101
    for attempt in attempts:
        assert attempt["status"] == "failed"  # nosec B101
        assert bool(attempt["retryable"]) is not permanent  # nosec B101
        assert attempt["reason_code_core"] == reason.split(":")[0]  # nosec B101
    assert _PRIVATE not in str((run.outputs_json, steps["content"]["outputs_json"], attempts, db.get_events("run")))  # nosec B101


async def test_slide_failure_routes_to_handler_after_retries(
    db: WorkflowsDatabase, monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    provider = AsyncMock(return_value=_response("[malformed]"))
    monkeypatch.setattr(engine.asyncio, "sleep", AsyncMock())
    monkeypatch.setattr(generation, "perform_chat_api_call_async", provider)
    await _execute(db, entry, "slides_generate", {"content": "Deck"}, on_failure=True)
    assert provider.await_count == 2  # nosec B101
    assert db.get_run("run").status == "succeeded"  # nosec B101
    steps = {step["step_id"]: step["status"] for step in db.list_step_runs(run_id="run")}
    assert steps["content"] == "failed" and steps["handler"] == "succeeded"  # nosec B101
    assert "normal" not in steps  # nosec B101


async def test_slide_retry_can_recover_and_keep_the_success_schema(
    db: WorkflowsDatabase, monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    slides = [{"title": "Orion", "bullets": ["Rigel"]}]
    provider = AsyncMock(side_effect=[RuntimeError(_PRIVATE), _response(json.dumps(slides))])
    monkeypatch.setattr(engine.asyncio, "sleep", AsyncMock())
    monkeypatch.setattr(generation, "perform_chat_api_call_async", provider)
    await _execute(db, entry, "slides_generate", {"content": "Deck"})
    attempts = db.list_step_attempts(run_id="run", step_id="content")
    assert [row["status"] for row in attempts] == ["failed", "succeeded"]  # nosec B101
    steps = {step["step_id"]: step for step in db.list_step_runs(run_id="run")}
    assert json.loads(steps["content"]["outputs_json"]) == {  # nosec B101
        "slides": slides,
        "slide_count": 1,
        "title": "Presentation",
    }
    assert db.get_run("run").status == steps["normal"]["status"] == "succeeded"  # nosec B101


async def test_advisory_error_field_stays_successful(db: WorkflowsDatabase, entry: str) -> None:
    await _execute(db, entry, "rerank", {"query": "stars"})
    steps = {step["step_id"]: step for step in db.list_step_runs(run_id="run")}
    assert json.loads(steps["content"]["outputs_json"]) == {  # nosec B101
        "error": "missing_documents",
        "documents": [],
        "count": 0,
    }
    assert steps["content"]["status"] == steps["normal"]["status"] == "succeeded"  # nosec B101


@pytest.mark.parametrize("text", ["[]", "[{}]", '["not a slide"]'])
async def test_unusable_slide_arrays_are_parse_failures(
    db: WorkflowsDatabase, monkeypatch: pytest.MonkeyPatch, entry: str, text: str
) -> None:
    monkeypatch.setattr(engine.asyncio, "sleep", AsyncMock())
    monkeypatch.setattr(generation, "perform_chat_api_call_async", AsyncMock(return_value=_response(text)))
    await _execute(db, entry, "slides_generate", {"content": "Deck"})
    run = db.get_run("run")
    assert (run.status, run.error) == ("failed", "json_parse_failed")  # nosec B101


async def test_degraded_rerank_is_successful_with_usable_documents(
    db: WorkflowsDatabase, monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    from types import SimpleNamespace

    from tldw_Server_API.app.core.RAG.rag_service import advanced_reranking

    class Fallback:
        last_metadata = {"degraded": True}

        async def rerank(self, query: str, documents: list[Any]) -> list[Any]:
            return [SimpleNamespace(document=documents[0], rerank_score=0.5, original_score=0.5, relevance_score=0.5)]

    monkeypatch.setattr(rerank, "is_test_mode", lambda: False)
    monkeypatch.setattr(advanced_reranking, "create_reranker", lambda *_args: Fallback())
    await _execute(db, entry, "rerank", _RERANK)
    steps = {step["step_id"]: step for step in db.list_step_runs(run_id="run")}
    result = json.loads(steps["content"]["outputs_json"])
    assert result["documents"][0]["content"] == "Vega"  # nosec B101
    assert result["reranking"] == {  # nosec B101
        "degraded": True,
        "failure_code": "provider_unavailable",
        "verification_available": False,
    }
    assert steps["content"]["status"] == steps["normal"]["status"] == "succeeded"  # nosec B101


async def test_retry_metadata_stays_out_of_direct_adapter_json(monkeypatch: pytest.MonkeyPatch) -> None:
    """A wrapping step can honor retry policy without interpreting the public error field."""
    from tldw_Server_API.app.core.Workflows.failures import TerminalAdapterFailure

    monkeypatch.setattr(rerank, "is_test_mode", lambda: True)
    invalid = await rerank.run_rerank_adapter({**_RERANK, "strategy": "unknown"}, {})
    assert isinstance(invalid, TerminalAdapterFailure)  # nosec B101
    assert (invalid.reason_code, invalid.retryable) == ("validation_error:invalid_strategy", False)  # nosec B101
    assert json.loads(json.dumps(invalid)) == {  # nosec B101
        "error": "invalid_strategy:unknown",
        "documents": [],
        "count": 0,
    }
    monkeypatch.setattr(generation, "perform_chat_api_call_async", AsyncMock(return_value=_response(_PRIVATE)))
    malformed = await generation.run_slides_generate_adapter({"content": "Deck"}, {})
    assert isinstance(malformed, TerminalAdapterFailure) and malformed.retryable  # nosec B101
    assert json.loads(json.dumps(malformed)) == {  # nosec B101
        "error": "json_parse_failed",
        "raw_text": _PRIVATE,
        "slides": [],
    }
