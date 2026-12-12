"""Chatbooks import decides a conversation conflict by the chat's id (decision 42, W5-3).

Before this, a chat was a conflict whenever a local chat had the same title, unless
the archive was 1.1 or later and the chat's id was already local. Default exports are
1.0.0, so a different chat that happened to share a title (a server-assigned title, a
voice fallback title from another device) was skipped or renamed. Now a chat that
carries an id conflicts only with the local chat of that id; title matching is kept
for chats without one.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tldw_Server_API.app.core.Chatbooks.chatbook_models import (
    ChatbookManifest,
    ChatbookVersion,
    ConflictResolution,
    ContentItem,
    ContentType,
    ImportJob,
    ImportStatus,
)
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.integration

CLIENT_ID = "1"
SHARED_TITLE = "New chat"


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def service(request, tmp_path):
    backend = (
        DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        if request.param == "postgres"
        else None
    )
    db = CharactersRAGDB(tmp_path / "chatbook-conflicts.db", client_id=CLIENT_ID, backend=backend)
    try:
        yield ChatbookService(user_id=CLIENT_ID, db=db)
    finally:
        db.close_all_connections()
        if backend:
            backend.get_pool().close_all()


def _import_one_chat(
    service: ChatbookService,
    tmp_path: Path,
    payload: dict,
    *,
    version: ChatbookVersion,
    resolution: ConflictResolution,
    item_id: str = "item-1",
) -> ImportJob:
    """Import one conversation payload from a one-item archive and return the job."""
    conv_dir = tmp_path / "extract" / "content" / "conversations"
    conv_dir.mkdir(parents=True, exist_ok=True)
    file_path = f"content/conversations/conversation_{item_id}.json"
    (tmp_path / "extract" / file_path).write_text(json.dumps(payload), encoding="utf-8")
    manifest = ChatbookManifest(version=version, name="Conflicts", description="Conflict fixture")
    manifest.content_items.append(
        ContentItem(id=item_id, type=ContentType.CONVERSATION, title=payload.get("name", ""), file_path=file_path)
    )
    job = ImportJob(job_id="conflicts", user_id=CLIENT_ID, status=ImportStatus.IN_PROGRESS, chatbook_path="local")
    service._import_conversations(tmp_path / "extract", manifest, [item_id], resolution, False, job)
    return job


def _chat(title: str, body: str, *, chat_id: str | None = None) -> dict:
    payload = {
        "name": title,
        "neutral_chat": True,
        "character_id": None,
        "messages": [{"id": "message-1", "role": "user", "content": body}],
    }
    if chat_id is not None:
        payload["id"] = chat_id
    return payload


def _local_titles(service: ChatbookService) -> list[str]:
    return sorted(row["title"] for row in service.db.get_conversations_for_user(CLIENT_ID))


@pytest.mark.parametrize("version", [ChatbookVersion.V1, ChatbookVersion.V1_1])
@pytest.mark.parametrize("resolution", [ConflictResolution.SKIP, ConflictResolution.RENAME])
def test_a_chat_with_another_id_imports_beside_a_local_chat_with_the_same_title(
    service, tmp_path, version, resolution
):
    service.db.add_conversation({"title": SHARED_TITLE, "character_id": None})

    job = _import_one_chat(
        service,
        tmp_path,
        _chat(SHARED_TITLE, "Written on the other device", chat_id="remote-chat-1"),
        version=version,
        resolution=resolution,
    )

    assert (job.successful_items, job.skipped_items, job.failed_items) == (1, 0, 0), job.warnings
    # Both chats keep the title they were given; neither is renamed.
    assert _local_titles(service) == [SHARED_TITLE, SHARED_TITLE]


@pytest.mark.parametrize("version", [ChatbookVersion.V1, ChatbookVersion.V1_1])
def test_a_chat_whose_id_is_local_conflicts_even_under_another_title(service, tmp_path, version):
    service.db.add_conversation({"id": "shared-chat", "title": "Renamed here", "character_id": None})

    job = _import_one_chat(
        service,
        tmp_path,
        _chat("Original title", "The archived text", chat_id="shared-chat"),
        version=version,
        resolution=ConflictResolution.SKIP,
    )

    assert (job.successful_items, job.skipped_items) == (0, 1)
    assert any("Divergent content detected for canonical conversation ID shared-chat" in w for w in job.warnings)
    assert _local_titles(service) == ["Renamed here"]


def test_a_chat_without_an_id_still_conflicts_by_title(service, tmp_path):
    service.db.add_conversation({"title": SHARED_TITLE, "character_id": None})

    job = _import_one_chat(
        service,
        tmp_path,
        _chat(SHARED_TITLE, "An older archive without chat ids"),
        version=ChatbookVersion.V1,
        resolution=ConflictResolution.SKIP,
    )

    assert (job.successful_items, job.skipped_items) == (0, 1)
    assert _local_titles(service) == [SHARED_TITLE]
