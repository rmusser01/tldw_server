"""Exercise both Document Workspace caches over native, owner-scoped media stores."""

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps import Prompts_DB_Deps
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.endpoints.media import document_insights, document_references
from tldw_Server_API.app.api.v1.utils import cache
from tldw_Server_API.app.core import config_llm_providers
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.Chat import chat_service
from tldw_Server_API.app.core.DB_Management.media_db import api, legacy_transcripts
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_db.repositories.document_workspace_repository import (
    DocumentWorkspaceRepository,
)
from tldw_Server_API.app.core.DB_Management.media_db.runtime.session import MediaDbSession
from tldw_Server_API.app.core.DB_Management.Prompts_DB import PromptsDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Infrastructure.redis_factory import InMemorySyncRedis
from tldw_Server_API.app.core.LLM_Calls.providers.openai_adapter import OpenAIAdapter
from tldw_Server_API.app.core.Utils.fastapi_routes import iter_served_routes

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def documents(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[SimpleNamespace]:
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    app = FastAPI()
    app.include_router(document_insights.router)
    app.include_router(document_references.router)
    prompts = PromptsDatabase(tmp_path / "prompts.db", "insight-reader")
    state = SimpleNamespace(owner=1, calls=[], cache=InMemorySyncRedis(decode_responses=False))

    def model(self: OpenAIAdapter, payload: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        content = payload["messages"][-1]["content"]
        state.calls.append(content)
        data = {"insights": [{"category": "summary", "title": "Evidence", "content": content}]}
        return {"choices": [{"message": {"role": "assistant", "content": json.dumps(data)}, "finish_reason": "stop"}]}

    async def prompt_store(*args: Any) -> PromptsDatabase:
        return prompts

    for route in iter_served_routes(app.routes):
        for dep in getattr(getattr(route, "dependant", None), "dependencies", []):
            if getattr(dep.call, "_tldw_rate_limit_resource", None):
                app.dependency_overrides[dep.call] = lambda: None
    app.dependency_overrides[get_request_user] = lambda: User(id=state.owner, username=f"reader-{state.owner}")
    app.dependency_overrides[get_media_db_for_user] = lambda: state.session
    monkeypatch.setattr(Prompts_DB_Deps, "get_prompts_db_for_user", prompt_store)
    monkeypatch.setattr(config_llm_providers, "get_default_provider", lambda: "openai")
    monkeypatch.setattr(chat_service, "resolve_provider_api_key", lambda *args, **kwargs: ("test-key", None))
    monkeypatch.setattr(OpenAIAdapter, "chat", model)
    monkeypatch.setattr(cache, "get_cache_client", lambda: state.cache)

    with scoped_context(user_id=state.owner, is_admin=False):
        state.db = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="1", backend=backend)
        state.session = MediaDbSession(db_path=state.db.db_path_str, client_id="1", database=state.db)
        try:
            with TestClient(app) as state.client:
                yield state
        finally:
            state.db.close_connection()
            state.cache.close()
            prompts.close_connection()


def _content(marker: str) -> str:
    return f"Introduction\nReferences\n[1] Smith, J. (2023). Research on {marker}."


def _both(state: SimpleNamespace, media_id: int, marker: str, *, cached: bool = False) -> None:
    refs = state.client.get(f"/{media_id}/references")
    insights = state.client.post(f"/{media_id}/insights", json={"model": "test-model"})
    assert refs.status_code == 200, refs.text
    assert insights.status_code == 200, insights.text
    assert marker in refs.json()["references"][0]["raw_text"]
    assert marker in insights.json()["insights"][0]["content"]
    assert insights.json()["cached"] is cached


def _inactive(state: SimpleNamespace, media_id: int) -> None:
    refs = state.client.get(f"/{media_id}/references")
    insights = state.client.post(f"/{media_id}/insights", json={"model": "test-model"})
    assert (refs.status_code, insights.status_code) == (404, 404)


def test_edit_invalidates_both_responses_then_trash_and_deletion_block_access(documents: SimpleNamespace) -> None:
    db = documents.db
    media_id, _, _ = db.add_media_with_keywords(
        title="Source", media_type="document", content=_content("Alpha"), owner_user_id=1
    )
    _both(documents, media_id, "Alpha")
    with patch.object(db, "get_media_by_id", wraps=db.get_media_by_id) as full_read:
        _both(documents, media_id, "Alpha", cached=True)
        full_read.assert_not_called()
    assert len(documents.calls) == 1
    db.apply_media_item_update(media_id=media_id, fields={"content": _content("Bravo")})
    _both(documents, media_id, "Bravo")
    assert db.mark_as_trash(media_id)
    _inactive(documents, media_id)
    assert api.permanently_delete_item(db, media_id)
    _inactive(documents, media_id)
    assert len(documents.calls) == 2


def test_cached_responses_do_not_survive_soft_delete(documents: SimpleNamespace) -> None:
    db = documents.db
    media_id, _, _ = db.add_media_with_keywords(
        title="Source", media_type="document", content=_content("Alpha"), owner_user_id=1
    )
    _both(documents, media_id, "Alpha")
    assert db.soft_delete_media(media_id)
    _inactive(documents, media_id)
    assert len(documents.calls) == 1


def test_transcript_selection_edits_and_pointer_fallback_change_identity(documents: SimpleNamespace) -> None:
    db = documents.db
    media_id, _, _ = db.add_media_with_keywords(title="Recording", media_type="audio", content=" \t\n", owner_user_id=1)
    first = legacy_transcripts.upsert_transcript(db, media_id, _content("First"), "base")
    _both(documents, media_id, "First")
    second = legacy_transcripts.upsert_transcript(db, media_id, _content("Second"), "base")
    _both(documents, media_id, "Second")
    legacy_transcripts.upsert_transcript(
        db,
        media_id,
        json.dumps({"text": _content("Edited")}),
        "base",
        transcription_run_id=second["transcription_run_id"],
    )
    _both(documents, media_id, "Edited")
    _both(documents, media_id, "Edited", cached=True)
    assert legacy_transcripts.soft_delete_transcript(db, second["uuid"])
    _both(documents, media_id, "First")
    assert legacy_transcripts.soft_delete_transcript(db, first["uuid"])
    assert documents.client.get(f"/{media_id}/references").json()["references"] == []
    assert documents.client.post(f"/{media_id}/insights", json={"model": "test-model"}).status_code == 422
    assert len(documents.calls) == 4


def test_parsed_reference_cache_follows_section_hash_on_response_miss(documents: SimpleNamespace) -> None:
    db = documents.db
    media_id, _, _ = db.add_media_with_keywords(
        title="Paper", media_type="document", content=_content("Original"), owner_user_id=1
    )
    repo = DocumentWorkspaceRepository.from_media_db(db)

    def parsed(marker: str) -> tuple[list[str], int] | None:
        section = _content(marker).split("References\n")[1]
        return repo.get_parsed_references_cache(
            media_id=media_id,
            user_id="1",
            parser_version=document_references.REFERENCES_PARSER_VERSION,
            content_hash=hashlib.sha256(section.encode()).hexdigest(),
        )

    path = f"/{media_id}/references"
    assert documents.client.get(path).status_code == 200
    assert parsed("Original") is not None
    db.apply_media_item_update(media_id=media_id, fields={"content": _content("Revised")})
    response = documents.client.get(path, params={"limit": 1})
    assert "Revised" in response.json()["references"][0]["raw_text"]
    assert parsed("Original") is None
    assert parsed("Revised") is not None
    assert documents.client.get(path, params={"search": "Original"}).json()["references"] == []


def test_force_and_request_parameters_keep_independent_cached_results(documents: SimpleNamespace) -> None:
    media_id, _, _ = documents.db.add_media_with_keywords(
        title="Paper", media_type="document", content=_content("Original"), owner_user_id=1
    )
    _both(documents, media_id, "Original")
    path = f"/{media_id}/insights"
    for options in ({"force": True}, {"categories": ["summary"]}, {"max_content_length": 500}):
        response = documents.client.post(path, json={"model": "test-model", **options})
        assert response.json()["cached"] is False
    _both(documents, media_id, "Original", cached=True)
    assert len(documents.calls) == 4


def test_owner_scope_and_database_visibility_are_checked_before_hits(documents: SimpleNamespace) -> None:
    db = documents.db
    media_id, _, _ = db.add_media_with_keywords(
        title="Paper", media_type="document", content=_content("Original"), owner_user_id=1
    )
    _both(documents, media_id, "Original")
    with scoped_context(user_id=2, is_admin=False):
        if db.backend_type.name == "POSTGRESQL":
            # A cached response must not substitute for the caller's current RLS visibility.
            _inactive(documents, media_id)
        else:
            # Same database and media ID, distinct authenticated cache owners.
            documents.owner = 2
            _both(documents, media_id, "Original")
            assert len(documents.calls) == 2
    documents.owner = 1
    _both(documents, media_id, "Original", cached=True)


def test_authority_read_failure_never_unlocks_a_cached_response(documents: SimpleNamespace) -> None:
    db = documents.db
    media_id, _, _ = db.add_media_with_keywords(
        title="Paper", media_type="document", content=_content("Original"), owner_user_id=1
    )
    _both(documents, media_id, "Original")
    with patch.object(db, "execute_query", side_effect=RuntimeError("private db details")):
        refs = documents.client.get(f"/{media_id}/references")
        insights = documents.client.post(f"/{media_id}/insights", json={"model": "test-model"})
    for response in (refs, insights):
        assert response.status_code == 500
        assert response.json()["detail"] == "Database error while fetching media item"
    assert len(documents.calls) == 1


def test_unselected_transcript_edits_do_not_invalidate_the_current_run(documents: SimpleNamespace) -> None:
    db = documents.db
    media_id, _, _ = db.add_media_with_keywords(title="History", media_type="audio", content="", owner_user_id=1)
    selected = legacy_transcripts.upsert_transcript(db, media_id, _content("Selected"), "base")
    other = legacy_transcripts.upsert_transcript(db, media_id, _content("Other"), "base", set_as_latest=False)

    revision = api.get_document_source_revision(db, media_id)
    assert revision is not None and revision["transcript_uuid"] == selected["uuid"]
    assert "content" not in revision and "transcription" not in revision
    _both(documents, media_id, "Selected")
    legacy_transcripts.upsert_transcript(
        db,
        media_id,
        _content("Changed"),
        "base",
        transcription_run_id=other["transcription_run_id"],
        set_as_latest=False,
    )
    _both(documents, media_id, "Selected", cached=True)
    assert len(documents.calls) == 1
