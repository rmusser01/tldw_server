"""A scheduled question searches its owner's real library through the default executor.

The other Recurring Question tests inject ``rag_executor``. These do not, so they fail when the default one
is not given the owner's databases. Only the embedding call is replaced: it needs a provider.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.api.v1.schemas.scheduled_tasks_automation_schemas import (
    ScheduledTaskDefinitionCreateRequest,
    ScheduledTaskPreviewCreateRequest,
)
from tldw_Server_API.app.core.Character_Chat import chacha_db_provider
from tldw_Server_API.app.core.Character_Chat.chacha_db_provider import get_chacha_db_for_owner
from tldw_Server_API.app.core.Chat import chat_service
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
from tldw_Server_API.app.core.DB_Management.media_db.runtime import defaults as media_runtime_defaults
from tldw_Server_API.app.core.DB_Management.Scheduled_Tasks_DB import ScheduledTasksDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.exceptions import ChatAuthenticationError, LLMPolicyRefusal, LLMQuotaExceededError
from tldw_Server_API.app.core.RAG.rag_service import database_retrievers
from tldw_Server_API.app.core.Scheduled_Tasks.recurring_question_rag_adapter import (
    RecurringQuestionRAGError,
    build_rag_request_from_definition,
    execute_recurring_question_rag,
)
from tldw_Server_API.app.services.scheduled_task_recurring_question_service import (
    ScheduledTaskRecurringQuestionService,
)
from tldw_Server_API.app.services.scheduled_task_recurring_question_worker import handle_recurring_question_run_job

pytestmark = pytest.mark.integration

OWNER = 5301
OTHER_OWNER = 5302
QUESTION = "heron survey nests"
TEXT = "The heron survey counted forty nests at Willow Lake in spring."


@pytest.fixture(autouse=True)
def _libraries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))

    async def _embed(texts: list[str], *_args: Any, **_kwargs: Any) -> list[list[float]]:
        return [[0.1] * 384 for _ in texts]

    monkeypatch.setattr(database_retrievers, "_embed_texts_via_runtime", _embed)


def _add_document(owner: int, title: str, text: str = TEXT) -> None:
    with managed_media_database(str(owner), db_path=str(DatabasePaths.get_media_db_path(owner))) as db:
        db.add_media_with_keywords(
            title=title, content=text, media_type="document", keywords=[], url=f"https://example.test/{owner}/{title}"
        )


async def _add_note(owner: int, title: str) -> str:
    return (await get_chacha_db_for_owner(owner)).add_note(title=title, content=TEXT)


async def _add_chat(owner: int, title: str) -> str:
    db = await get_chacha_db_for_owner(owner)
    character_id = db.add_character_card({"name": f"Guide {owner}"})
    conversation_id = db.add_conversation({"character_id": character_id, "title": title})
    db.add_message({"conversation_id": conversation_id, "sender": "user", "content": TEXT})
    return conversation_id


async def _run(
    tmp_path: Path, *, sources: list[str], owner: int = OWNER, generation_mode: str = "disabled"
) -> tuple[dict[str, Any], list[Any]]:
    repo = ScheduledTasksDatabase(tmp_path / f"scheduled_{owner}.db")
    repo.ensure_schema()
    service = ScheduledTaskRecurringQuestionService(repository=repo)
    service._create_jobs_entry = lambda **_kwargs: {"id": 1}  # type: ignore[method-assign]  # no Jobs queue here
    preview = service.create_preview(
        owner_id=owner,
        actor="test",
        payload=ScheduledTaskPreviewCreateRequest(
            mode="create",
            family="recurring_question",
            name="Heron question",
            description="",
            input={"question": QUESTION},
            config={"generation_mode": generation_mode, "scope": {"mode": "sources", "sources": sources}},
            schedule={"kind": "daily", "time": "09:00", "timezone": "UTC"},
            visibility_policy={"mode": "findings_only"},
            notification_policy={"channels": ["in_app"]},
            approval_policy={"required": False},
        ),
    )
    definition = service.create_definition(
        owner_id=owner, actor="test", payload=ScheduledTaskDefinitionCreateRequest(preview_id=preview.id)
    )
    run = service.create_manual_run(owner_id=owner, actor="test", definition_id=definition.id)
    outcome = await handle_recurring_question_run_job(
        {
            "id": 1,
            "owner_user_id": str(owner),
            "payload": {"owner_user_id": str(owner), "definition_id": definition.id, "run_id": run.id},
        },
        repository=repo,
    )
    results, _total = repo.list_results(owner_id=owner, definition_id=definition.id, limit=10, offset=0)
    return outcome, results


@pytest.mark.asyncio
async def test_question_finds_the_owners_document(tmp_path: Path) -> None:
    _add_document(OWNER, "Heron report")

    outcome, results = await _run(tmp_path, sources=["media_db"])

    assert outcome["outcome"] == "finding"
    [source] = results[0].source_refs
    assert (source["title"], source["source_type"]) == ("Heron report", "media_db")
    assert "forty nests" in source["snippet"]


@pytest.mark.asyncio
async def test_finding_quotes_the_matching_passage_of_a_long_document(tmp_path: Path) -> None:
    _add_document(OWNER, "Annual report", "The budget for office supplies was approved. " * 60 + TEXT)

    _outcome, results = await _run(tmp_path, sources=["media_db"])

    snippet = results[0].source_refs[0]["snippet"]
    assert "forty nests" in snippet
    assert len(snippet) <= 303


@pytest.mark.asyncio
async def test_question_finds_the_owners_note(tmp_path: Path) -> None:
    note_id = await _add_note(OWNER, "Heron note")

    outcome, results = await _run(tmp_path, sources=["notes"])

    assert outcome["outcome"] == "finding"
    [source] = results[0].source_refs
    assert (source["title"], source["source_type"], source["source_id"]) == ("Heron note", "notes", note_id)


@pytest.mark.asyncio
async def test_question_finds_the_owners_chat(tmp_path: Path) -> None:
    conversation_id = await _add_chat(OWNER, "Heron chat")

    outcome, results = await _run(tmp_path, sources=["chats"])

    assert outcome["outcome"] == "finding"
    [source] = results[0].source_refs
    assert (source["source_type"], source["source_id"]) == ("chats", conversation_id)
    assert "forty nests" in source["snippet"]


@pytest.mark.asyncio
async def test_question_never_returns_another_owners_sources(tmp_path: Path) -> None:
    _add_document(OTHER_OWNER, "Private report")
    await _add_note(OTHER_OWNER, "Private note")
    await _add_chat(OTHER_OWNER, "Private chat")

    outcome, results = await _run(tmp_path, sources=["media_db", "notes", "chats"])
    assert outcome["outcome"] == "no_match"
    assert results == []

    _add_document(OWNER, "Own report")
    outcome, results = await _run(tmp_path, sources=["media_db", "notes", "chats"])
    assert outcome["outcome"] == "finding"
    assert [source["title"] for source in results[0].source_refs] == ["Own report"]


@pytest.mark.asyncio
async def test_same_question_from_another_owner_does_not_reuse_the_first_owners_result(tmp_path: Path) -> None:
    _add_document(OTHER_OWNER, "Private report")

    outcome, _results = await _run(tmp_path, sources=["media_db"], owner=OTHER_OWNER)
    assert outcome["outcome"] == "finding"

    outcome, results = await _run(tmp_path, sources=["media_db"])
    assert (outcome["outcome"], results) == ("no_match", [])


@pytest.mark.asyncio
async def test_next_run_sees_a_document_added_since_the_last_one(tmp_path: Path) -> None:
    _add_document(OWNER, "First report")
    _outcome, results = await _run(tmp_path, sources=["media_db"])
    assert [source["title"] for source in results[0].source_refs] == ["First report"]

    _add_document(OWNER, "Second report", "A later heron survey counted fifty nests at Alder Pond in autumn.")
    _outcome, results = await _run(tmp_path, sources=["media_db"])
    assert {source["title"] for source in results[0].source_refs} == {"First report", "Second report"}


@pytest.mark.asyncio
@pytest.mark.parametrize("owner", [None, 0, -1, True])
async def test_search_without_a_valid_owner_fails(owner: Any) -> None:
    class _Definition:
        input = {"question": QUESTION}

    request = build_rag_request_from_definition(
        _Definition(), scope_snapshot={"mode": "sources", "sources": ["media_db"]}, finding_policy={}
    )

    with pytest.raises(RecurringQuestionRAGError) as caught:
        await execute_recurring_question_rag(request, owner_user_id=owner)

    assert (caught.value.code, caught.value.retryable) == ("owner_missing", False)


_REFUSALS = [
    LLMQuotaExceededError(category="tokens_per_day", current=2, limit=1, message="Over the limit.", retry_after=60),
    LLMPolicyRefusal("Blocked by policy."),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("refusal", _REFUSALS, ids=["quota", "policy"])
async def test_refused_optional_answer_keeps_the_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refusal: Exception
) -> None:
    async def _refuse(**_kwargs: Any) -> Any:
        raise refusal

    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", _refuse)
    _add_document(OWNER, "Heron report")

    outcome, results = await _run(tmp_path, sources=["media_db"], generation_mode="optional")

    assert outcome["outcome"] == "finding"
    assert (results[0].answer, results[0].answer_mode) == (None, "evidence_only")
    assert results[0].source_refs[0]["title"] == "Heron report"
    assert ("usage limit" if refusal is _REFUSALS[0] else "content policy") in results[0].summary


@pytest.mark.asyncio
@pytest.mark.parametrize("refusal", _REFUSALS, ids=["quota", "policy"])
async def test_refused_required_answer_fails_once_with_its_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refusal: Any
) -> None:
    async def _refuse(**_kwargs: Any) -> Any:
        raise refusal

    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", _refuse)
    _add_document(OWNER, "Heron report")

    # A retryable failure would raise here, so the job would run the same refused call again.
    outcome, results = await _run(tmp_path, sources=["media_db"], generation_mode="required")

    assert outcome["status"] == "failed"
    assert outcome["failure_reason"] == {"code": refusal.failure_code}
    assert results[0].kind == "failure"


@pytest.mark.asyncio
@pytest.mark.parametrize("generation_mode", ["optional", "required"])
async def test_failed_model_call_is_not_reported_as_an_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, generation_mode: str
) -> None:
    async def _fail(**_kwargs: Any) -> Any:
        raise ChatAuthenticationError("No key", provider="openai")

    monkeypatch.setattr(chat_service, "perform_chat_api_call_async", _fail)
    _add_document(OWNER, "Heron report")

    outcome, results = await _run(tmp_path, sources=["media_db"], generation_mode=generation_mode)

    assert results[0].answer is None
    assert results[0].source_refs[0]["title"] == "Heron report"
    if generation_mode == "required":
        assert (outcome["status"], results[0].kind) == ("failed", "failure")
    else:
        assert (results[0].kind, results[0].answer_mode) == ("finding", "evidence_only")
        assert "language model" in results[0].summary


@pytest.mark.asyncio
async def test_question_reads_only_the_owners_rows_on_shared_postgres(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pg_restricted_backend: Any
) -> None:
    """All owners share one PostgreSQL database, so the search must run in the owner's scope."""
    monkeypatch.setattr(media_runtime_defaults, "postgres_content_mode", True)
    monkeypatch.setattr(media_runtime_defaults, "content_db_backend", pg_restricted_backend)
    notes = {
        owner: CharactersRAGDB(":memory:", client_id=str(owner), backend=pg_restricted_backend)
        for owner in (OWNER, OTHER_OWNER)
    }

    async def _notes_for(owner: int) -> CharactersRAGDB:
        return notes[owner]

    monkeypatch.setattr(chacha_db_provider, "get_chacha_db_for_owner", _notes_for)
    try:
        for owner, name in ((OTHER_OWNER, "Private"), (OWNER, "Own")):
            with scoped_context(user_id=owner, is_admin=False):
                _add_document(owner, f"{name} report")
                notes[owner].add_note(title=f"{name} note", content=TEXT)

        outcome, results = await _run(tmp_path, sources=["media_db", "notes", "chats"])

        assert outcome["outcome"] == "finding"
        assert {source["title"] for source in results[0].source_refs} == {"Own report", "Own note"}
    finally:
        for db in notes.values():
            db.close_all_connections()
