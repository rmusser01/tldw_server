"""Integration regressions for manual character memory extraction ownership."""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.integration


def _create_character(
    client: TestClient,
    headers,
    *,
    name: str = "Memory Character",
) -> int:
    """Create a character card for character memory extraction tests."""
    response = client.post(
        "/api/v1/characters/",
        json={
            "name": name,
            "description": f"{name} description",
            "personality": "Calm",
            "first_message": "Hello!",
        },
        headers=headers,
    )
    assert response.status_code == 201
    return int(response.json()["id"])


def _create_conversation(
    character_db,
    *,
    character_id: int,
    client_id: str,
    title: str,
) -> str:
    """Create a conversation through the DB abstraction with the requested ownership."""
    chat_id = character_db.add_conversation(
        {
            "character_id": character_id,
            "title": title,
            "client_id": client_id,
        }
    )
    assert chat_id is not None
    return chat_id


def test_extract_character_memories_allows_owned_chat_by_client_id(
    test_client: TestClient,
    auth_headers,
    character_db,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Allow extraction when stored and request user IDs are numerically equivalent."""
    character_id = _create_character(test_client, auth_headers, name="Owned Memory Character")
    chat_id = _create_conversation(
        character_db,
        character_id=character_id,
        client_id="001",
        title="Owned Memory Chat",
    )

    user_message_id = character_db.add_message(
        {
            "id": str(uuid.uuid4()),
            "conversation_id": chat_id,
            "sender": "user",
            "content": "Remember that I like tea.",
            "client_id": "1",
            "version": 1,
        }
    )
    character_db.add_message(
        {
            "id": str(uuid.uuid4()),
            "conversation_id": chat_id,
            "sender": "assistant",
            "content": "I will remember that.",
            "parent_message_id": user_message_id,
            "client_id": "1",
            "version": 1,
        }
    )

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Character_Chat.modules.character_memory_extraction.extract_character_memories",
        lambda **_: SimpleNamespace(unique=[], total_parsed=0, duplicates_skipped=0),
    )

    response = test_client.post(
        f"/api/v1/characters/{character_id}/memories/extract",
        json={"chat_id": chat_id, "provider": "openai", "model": "test-model"},
        headers=auth_headers,
    )

    assert response.status_code == 200
    assert response.json() == {"extracted": 0, "skipped_duplicates": 0, "memories": []}


def test_list_character_memories_includes_canonical_pagination(
    test_client: TestClient,
    auth_headers,
) -> None:
    """List character memories preserves total and adds canonical pagination."""
    character_id = _create_character(test_client, auth_headers, name="Paginated Memory Character")
    for index in range(4):
        response = test_client.post(
            f"/api/v1/characters/{character_id}/memories",
            json={"content": f"Remembered fact {index}", "memory_type": "manual"},
            headers=auth_headers,
        )
        assert response.status_code == 201

    response = test_client.get(
        f"/api/v1/characters/{character_id}/memories?limit=2&offset=1",
        headers=auth_headers,
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["total"] == 4
    assert len(payload["memories"]) == 2
    assert payload["pagination"] == {
        "mode": "offset",
        "limit": 2,
        "offset": 1,
        "total": 4,
        "has_more": True,
        "next_offset": 3,
    }
    assert payload["has_more"] is True
    assert payload["next_offset"] == 3


def test_extract_character_memories_allows_string_owner_client_id(
    test_client: TestClient,
    auth_headers,
    character_db,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Allow extraction when a tenant-style string user ID owns the chat."""
    from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_current_user
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
    from tldw_Server_API.app.main import app

    tenant_user = User(
        id="tenant-user",
        username="tenant-user",
        email="tenant@example.com",
        is_active=True,
    )

    async def _tenant_user() -> User:
        return tenant_user

    monkeypatch.setitem(app.dependency_overrides, get_request_user, _tenant_user)
    monkeypatch.setitem(app.dependency_overrides, get_current_user, _tenant_user)

    character_id = _create_character(test_client, auth_headers, name="String Owner Memory Character")
    chat_id = _create_conversation(
        character_db,
        character_id=character_id,
        client_id="tenant-user",
        title="String Owner Memory Chat",
    )
    character_db.add_message(
        {
            "id": str(uuid.uuid4()),
            "conversation_id": chat_id,
            "sender": "user",
            "content": "Remember that I prefer string tenant IDs.",
            "client_id": "tenant-user",
            "version": 1,
        }
    )

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Character_Chat.modules.character_memory_extraction.extract_character_memories",
        lambda **_: SimpleNamespace(unique=[], total_parsed=0, duplicates_skipped=0),
    )

    response = test_client.post(
        f"/api/v1/characters/{character_id}/memories/extract",
        json={"chat_id": chat_id, "provider": "openai", "model": "test-model"},
        headers=auth_headers,
    )

    assert response.status_code == 200
    assert response.json() == {"extracted": 0, "skipped_duplicates": 0, "memories": []}


def test_extract_character_memories_rejects_foreign_chat(
    test_client: TestClient,
    auth_headers,
    character_db,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject extraction when the stored client_id belongs to another user."""
    character_id = _create_character(test_client, auth_headers, name="Foreign Memory Character")
    chat_id = _create_conversation(
        character_db,
        character_id=character_id,
        client_id="999",
        title="Foreign Memory Chat",
    )

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Character_Chat.modules.character_memory_extraction.extract_character_memories",
        lambda **_: SimpleNamespace(unique=[], total_parsed=0, duplicates_skipped=0),
    )

    response = test_client.post(
        f"/api/v1/characters/{character_id}/memories/extract",
        json={"chat_id": chat_id, "provider": "openai", "model": "test-model"},
        headers=auth_headers,
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "Not your chat session"


def test_extract_character_memories_rejects_chat_for_different_character(
    test_client: TestClient,
    auth_headers,
    character_db,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject extraction when the chat belongs to a different character."""
    character_id = _create_character(test_client, auth_headers, name="Primary Memory Character")
    chat_id = _create_conversation(
        character_db,
        character_id=character_id,
        client_id="1",
        title="Primary Memory Chat",
    )
    other_character_response = test_client.post(
        "/api/v1/characters/",
        json={
            "name": "Other Character",
            "description": "Secondary character",
            "personality": "Reserved",
            "first_message": "Hello there",
        },
        headers=auth_headers,
    )
    assert other_character_response.status_code == 201
    other_character_id = other_character_response.json()["id"]

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Character_Chat.modules.character_memory_extraction.extract_character_memories",
        lambda **_: SimpleNamespace(unique=[], total_parsed=0, duplicates_skipped=0),
    )

    response = test_client.post(
        f"/api/v1/characters/{other_character_id}/memories/extract",
        json={"chat_id": chat_id, "provider": "openai", "model": "test-model"},
        headers=auth_headers,
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Chat session must belong to the requested character"


def test_extract_character_memories_allows_normalized_character_id_match(
    test_client: TestClient,
    auth_headers,
    character_db,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Allow extraction when the stored conversation character ID is zero-padded."""
    character_id = _create_character(test_client, auth_headers, name="Normalized Memory Character")
    chat_id = _create_conversation(
        character_db,
        character_id=character_id,
        client_id="1",
        title="Normalized Memory Chat",
    )

    original_get_conversation_by_id = character_db.get_conversation_by_id

    def _get_padded_character_conversation(conversation_id: str) -> dict:
        conversation = original_get_conversation_by_id(conversation_id)
        assert conversation is not None
        return {
            **conversation,
            "character_id": f"{character_id:03d}",
        }

    monkeypatch.setattr(character_db, "get_conversation_by_id", _get_padded_character_conversation)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Character_Chat.modules.character_memory_extraction.extract_character_memories",
        lambda **_: SimpleNamespace(unique=[], total_parsed=0, duplicates_skipped=0),
    )

    response = test_client.post(
        f"/api/v1/characters/{character_id}/memories/extract",
        json={"chat_id": chat_id, "provider": "openai", "model": "test-model"},
        headers=auth_headers,
    )

    assert response.status_code == 200
    assert response.json() == {"extracted": 0, "skipped_duplicates": 0, "memories": []}


@pytest.fixture
def extraction_chat(test_client, auth_headers, character_db):
    character_id = _create_character(test_client, auth_headers)
    chat_id = _create_conversation(character_db, character_id=character_id, client_id="1", title="Extraction")
    return chat_id, f"/api/v1/characters/{character_id}/memories"


def _seed_recent_messages(db, chat_id, count):
    for index in range(1, count + 2):
        message_id = db.add_message({
            "conversation_id": chat_id, "content": f"Message {index:02}", "sender": "user",
            "timestamp": f"2024-01-01T00:00:{index:02}.000000Z",
        })
    # The deleted tail would consume a slot if filtering happened after LIMIT.
    assert db.soft_delete_message(message_id, expected_version=1)


def _envelope(contents):
    return {"choices": [{"message": {"content": json.dumps({"memories": contents})}}]}


def test_manual_extract_uses_latest_live_turns_and_returns_persisted_rows(
    test_client, auth_headers, character_db, extraction_chat, monkeypatch,
):
    chat_id, url = extraction_chat
    _seed_recent_messages(character_db, chat_id, 5)
    calls = []
    facts = [
        {"category": "fact", "content": "I design railway stations.", "salience": 0.9},
        {"category": "fact", "content": "I design railway stations."},
        {"category": "fact", "content": "I design railway stations!"},
        {"category": "preference", "content": "Green tea is my favorite.", "salience": 0.65},
    ]

    def complete(**kwargs):
        calls.append(kwargs)
        return _envelope(facts)

    monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_orchestrator.chat_api_call", complete)
    request = {"chat_id": chat_id, "message_limit": 2}
    response = test_client.post(f"{url}/extract", headers=auth_headers, json=request)
    assert response.status_code == 200, response.text
    payload = response.json()
    assert (payload["extracted"], payload["skipped_duplicates"]) == (2, 2)
    assert calls[0]["response_format"] == {"type": "json_object"}
    assert calls[0]["messages_payload"][0]["content"].splitlines()[-2:] == [
        "User: Message 04", "User: Message 05",
    ]
    assert [row["content"] for row in payload["memories"]] == [facts[0]["content"], facts[3]["content"]]
    assert [row["salience"] for row in payload["memories"]] == [0.9, 0.65]
    saved = {row["id"]: row for row in test_client.get(url, headers=auth_headers).json()["memories"]}
    for row in payload["memories"]:
        assert datetime.fromisoformat(row["created_at"]).tzinfo is not None
        assert datetime.fromisoformat(row["last_modified"]).tzinfo is not None
        assert row["source_conversation_id"] == chat_id
        assert saved[row["id"]] == row

    repeated = test_client.post(f"{url}/extract", headers=auth_headers, json=request)
    assert repeated.json() == {"extracted": 0, "skipped_duplicates": 4, "memories": []}


@pytest.mark.parametrize("outcome,status_code", [
    ("failure", 502), ("invalid", 502), ("mixed", 502), ("null", 502), ("empty", 200),
])
def test_manual_provider_and_empty_outcomes(
    test_client, auth_headers, character_db, extraction_chat, monkeypatch, outcome, status_code,
):
    chat_id, url = extraction_chat
    _seed_recent_messages(character_db, chat_id, 1)

    def complete(**_kwargs):
        if outcome == "failure":
            raise RuntimeError("private-provider-details")
        if outcome == "invalid":
            return {"choices": [{"message": {"content": "no JSON here"}}]}
        if outcome == "mixed":
            return _envelope([{"content": "Good fact"}, {}])
        if outcome == "null":
            return _envelope([{"content": None}])
        return _envelope([])

    monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_orchestrator.chat_api_call", complete)
    response = test_client.post(f"{url}/extract", headers=auth_headers, json={"chat_id": chat_id})
    assert response.status_code == status_code, response.text
    if status_code == 200:
        assert response.json() == {"extracted": 0, "skipped_duplicates": 0, "memories": []}
    else:
        assert "private-provider-details" not in response.text
        assert "provider" in response.text.lower()
        assert test_client.get(url, headers=auth_headers).json()["total"] == 0


def test_manual_failed_batch_rolls_back_and_can_be_retried(
    test_client, auth_headers, character_db, extraction_chat, monkeypatch,
):
    chat_id, url = extraction_chat
    _seed_recent_messages(character_db, chat_id, 2)
    facts = [{"content": "Builds ships"}, {"content": "Enjoys curry"}]
    # Bare JSON arrays from legacy adapters remain valid.
    monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_orchestrator.chat_api_call", lambda **kw: json.dumps(facts))
    with monkeypatch.context() as failed:
        failed.setattr(character_db, "_generate_uuid", lambda: "same-id")
        response = test_client.post(f"{url}/extract", headers=auth_headers, json={"chat_id": chat_id})
    assert response.status_code == 500, response.text
    assert "persist" in response.text.lower()
    assert test_client.get(url, headers=auth_headers).json()["total"] == 0
    retried = test_client.post(f"{url}/extract", headers=auth_headers, json={"chat_id": chat_id})
    assert retried.status_code == 200
    assert [row["content"] for row in retried.json()["memories"]] == [fact["content"] for fact in facts]


@pytest.mark.parametrize("provider_outcome", ["success", "error", "invalid"])
def test_opt_in_chat_extracts_latest_fifty_and_preserves_reply_on_failure(
    test_client, auth_headers, character_db, extraction_chat, monkeypatch, provider_outcome,
):
    chat_id, url = extraction_chat
    _seed_recent_messages(character_db, chat_id, 50)
    character_db.upsert_conversation_settings(chat_id, {
        "characterMemoryExtraction": {"enabled": True, "intervalMessages": 1},
    })
    captured = []
    def extract(**kwargs):
        captured.extend(kwargs["messages_payload"][0]["content"].splitlines()[2:])
        if provider_outcome == "error":
            raise RuntimeError("private-provider-details")
        if provider_outcome == "invalid":
            return _envelope([{"content": None}])
        return _envelope([{"content": "Enjoys rainy days"}])

    monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_orchestrator.chat_api_call", extract)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call",
        lambda **kwargs: {"choices": [{"message": {"content": "Final answer"}}]},
    )
    response = test_client.post(
        f"/api/v1/chats/{chat_id}/complete-v2", headers=auth_headers,
        json={"provider": "llama", "model": "fixture", "include_character_context": False, "save_to_db": True},
    )
    assert response.status_code == 200, response.text
    assert response.json()["assistant_content"] == "Final answer"
    assert [line.split(": ", 1)[1] for line in captured] == [
        *(f"Message {index:02}" for index in range(2, 51)), "Final answer",
    ]
    memories = test_client.get(url, headers=auth_headers).json()["memories"]
    assert [row["content"] for row in memories] == (["Enjoys rainy days"] if provider_outcome == "success" else [])


@pytest.fixture(params=["sqlite", "postgres"])
def memory_store(request, character_db):
    if request.param == "sqlite":
        yield character_db
        return
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = CharactersRAGDB(db_path=":memory:", client_id="memory-extraction", backend=backend)
    try:
        yield db
    finally:
        db.close_connection()
        backend.get_pool().close_all()


def test_failed_memory_batch_keeps_caller_transaction_usable(memory_store, monkeypatch):
    import sqlite3

    from tldw_Server_API.app.core.Character_Chat.modules.character_memory_extraction import persist_extracted_memories
    from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError

    db = memory_store
    persona_id = db.create_persona_profile({"user_id": "1", "name": "Extraction fixture"})
    chat_id = db.add_conversation({"title": "Extraction history", "client_id": "1"})
    with db.transaction():
        sentinel = db.add_persona_memory_entry({
            "persona_id": persona_id, "user_id": "1", "memory_type": "manual", "content": "Existing fact",
        })
        with monkeypatch.context() as failed:
            failed.setattr(db, "_generate_uuid", lambda: "duplicate-id")
            with pytest.raises((sqlite3.IntegrityError, DatabaseError)):
                persist_extracted_memories(db, [
                    {"category": "fact", "content": content, "salience": 0.7} for content in ("A", "B")
                ], user_id="1", persona_id=persona_id, chat_id=chat_id)

        successful = persist_extracted_memories(db, [
            {"category": "fact", "content": "C", "salience": 0.8},
        ], user_id="1", persona_id=persona_id, chat_id=chat_id)
    rows = db.list_persona_memory_entries(user_id="1", persona_id=persona_id)
    assert {row["id"] for row in rows} == {sentinel, successful[0]["id"]}
    assert successful[0] in rows


def test_memory_threshold_survives_worker_switch_and_restart(
    test_client,
    auth_headers,
    character_db,
    extraction_chat,
    test_db_path,
    monkeypatch,
):
    """Split ten HTTP saves across workers and reopen the second after its fourth turn."""
    from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    chat_id, _ = extraction_chat
    assert character_db.upsert_conversation_settings(
        chat_id, {"characterMemoryExtraction": {"enabled": True, "intervalMessages": 10}}
    )
    original = character_db.get_conversation_settings(chat_id)
    scheduled = []

    def capture_extraction(**kwargs):
        scheduled.append(1)
        return _envelope([])

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call",
        lambda **kwargs: {"choices": [{"message": {"content": "Saved answer"}}]},
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Chat.chat_orchestrator.chat_api_call",
        capture_extraction,
    )

    def active_worker():
        return db

    monkeypatch.setitem(test_client.app.dependency_overrides, get_chacha_db_for_user, active_worker)
    for start, stop in ((0, 5), (5, 9), (9, 10)):
        db = CharactersRAGDB(db_path=str(test_db_path), client_id="1", owner_user_id="1")
        try:
            for turn in range(start, stop):
                response = test_client.post(
                    f"/api/v1/chats/{chat_id}/complete-v2",
                    headers=auth_headers,
                    json={
                        "provider": "llama",
                        "model": "fixture",
                        "include_character_context": False,
                        "save_to_db": True,
                        "append_user_message": f"Question {turn}",
                    },
                )
                assert response.status_code == 200, response.text
                assert response.json()["saved"]
                assert scheduled == ([1] if turn == 9 else [])
        finally:
            db.close_all_connections()
    assert character_db.get_conversation_settings(chat_id) == original


@pytest.fixture
def memory_turn(memory_store):
    """Prepare an opted-in chat and save real assistant rows with the endpoint's transaction."""
    from fastapi import BackgroundTasks

    from tldw_Server_API.app.api.v1.endpoints.character_chat_sessions import _save_character_reply

    db = memory_store
    chat = db.add_conversation({"title": "Threshold"})
    conversation = db.get_conversation_by_id(chat)

    def configure(interval):
        assert db.upsert_conversation_settings(
            chat, {"characterMemoryExtraction": {"enabled": True, "intervalMessages": interval}}
        )
        settings = db.get_conversation_settings(chat)

        def save(message_id=None):
            tasks = BackgroundTasks()
            assistant = {"id": message_id, "conversation_id": chat, "sender": "Luna", "content": "Test"}
            saved = _save_character_reply(
                save_assistant=lambda: db.add_message(assistant),
                background_tasks=tasks,
                db=db,
                chat_id=chat,
                settings_row=settings,
                conversation=conversation,
                character_id="42",
                char_name="Luna",
                user_id=conversation["client_id"],
            )
            assert saved
            return len(tasks.tasks)

        return save

    return db, chat, configure


def test_memory_interval_is_atomic_at_concurrent_boundary(memory_turn):
    """Two simultaneous replies straddling turn ten claim a single extraction."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    db, _, configure = memory_turn
    save = configure(10)
    barrier = Barrier(2, timeout=10)

    def concurrent_save():
        barrier.wait()
        try:
            return save()
        finally:
            db.close_connection()

    assert [save() for _ in range(9)] == [0] * 9
    with ThreadPoolExecutor(max_workers=2) as pool:
        replies = [pool.submit(concurrent_save) for _ in range(2)]
        assert sorted(reply.result(timeout=20) for reply in replies) == [0, 1]
    assert [save() for _ in range(9)] == [0] * 8 + [1]


def test_memory_progress_rolls_back_with_reply(memory_turn, monkeypatch):
    """A failure after the threshold claim rolls back both writes."""
    db, chat, configure = memory_turn
    save = configure(2)
    assert save() == 0
    advance = db.conversation_store.advance_memory_extraction

    def fail_after_claim(*args, **kwargs):
        assert advance(*args, **kwargs)
        raise RuntimeError("rollback claim")

    with monkeypatch.context() as ctx:
        ctx.setattr(db.conversation_store, "advance_memory_extraction", fail_after_claim)
        with pytest.raises(RuntimeError, match="rollback claim"):
            save()
    assert db.count_messages_for_conversation(chat) == 1
    assert save() == 1


def test_memory_progress_ignores_replays_and_changed_opt_in(memory_turn):
    """A rejected duplicate and an in-flight opt-out cannot consume another interval."""
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError, ConflictError

    db, chat, configure = memory_turn
    save = configure(2)
    original = str(uuid.uuid4())
    assert save(original) == 0
    with pytest.raises((ConflictError, CharactersRAGDBError)):
        save(original)
    assert save() == 1
    assert db.upsert_conversation_settings(chat, {"characterMemoryExtraction": {"enabled": False}})
    assert [save(), save()] == [0, 0]
    assert db.count_messages_for_conversation(chat) == 4


def test_memory_settings_upgrade_keeps_payload_and_reopens(memory_store):
    """A pre-upgrade settings row starts empty, survives a reopen, and cascades on purge."""
    db = memory_store
    chat = db.add_conversation({"title": "Upgrade"})
    assert db.upsert_conversation_settings(chat, {"characterMemoryExtraction": {"enabled": True}})
    before = db.get_conversation_settings(chat)
    with db.transaction() as conn:
        conn.execute("ALTER TABLE conversation_settings DROP COLUMN memory_extraction_turns")
        if db.backend_type.value == "sqlite":
            cookie = int(conn.execute("PRAGMA main.schema_version").fetchone()[0])
            conn.execute(
                "INSERT OR REPLACE INTO db_schema_version (schema_name, version) VALUES (?, ?)",
                ("chacha_sqlite_repairs_v1", cookie),
            )
    db._initialize_schema()
    assert db.get_conversation_settings(chat) == before
    with db.transaction() as conn:
        assert not db.conversation_store.advance_memory_extraction(chat, interval=2, conn=conn)
    db._initialize_schema()
    with db.transaction() as conn:
        assert db.conversation_store.advance_memory_extraction(chat, interval=2, conn=conn)
    assert db.get_conversation_settings(chat) == before
    assert db.hard_delete_conversation(chat)
    assert db.get_conversation_settings(chat) is None


def test_recent_memory_messages_require_the_snapshot_owner(extraction_chat, character_db):
    chat_id, _ = extraction_chat
    _seed_recent_messages(character_db, chat_id, 3)
    rows = character_db.message_store.get_recent_memory_messages(chat_id, 2, conversation_client_id="1")
    assert [row["content"] for row in rows] == ["Message 02", "Message 03"]
    assert character_db.message_store.get_recent_memory_messages(chat_id, 2, conversation_client_id="different-owner") == []


def test_numeric_paths_share_creation_update_archive_and_delete(test_client, auth_headers, character_db) -> None:
    """Only the resolved profile receives new writes, regardless of path spelling."""
    card = _create_character(test_client, auth_headers)
    canonical = f"/api/v1/characters/{card}/memories"
    padded = f"/api/v1/characters/00{card}/memories"
    created = test_client.post(padded, headers=auth_headers, json={"content": "A sailor."})
    assert created.status_code == 201
    entry = created.json()
    assert entry["character_id"] == str(card)
    assert character_db.get_persona_profile(f"char:00{card}", user_id="1") is None
    assert (
        character_db.get_persona_memory_entry_by_id(entry_id=entry["id"], user_id="1")["persona_id"] == f"char:{card}"
    )
    assert test_client.get(canonical, headers=auth_headers).json()["memories"] == [entry]
    updated = test_client.patch(f"{canonical}/{entry['id']}", headers=auth_headers, json={"content": "A pilot."})
    assert updated.json()["content"] == "A pilot."
    archived = test_client.post(f"{padded}/{entry['id']}/archive", headers=auth_headers, json={"archived": True})
    assert archived.json()["archived"] is True
    assert test_client.get(canonical, headers=auth_headers).json()["total"] == 0
    assert test_client.delete(f"{padded}/{entry['id']}", headers=auth_headers).status_code == 204
    assert test_client.get(f"{canonical}?include_archived=true", headers=auth_headers).json()["total"] == 0


def _remember(db, spelling: str, content: str, *, owner: str = "1", **values) -> str:
    """Seed an existing profile and memory as written by the older endpoint."""
    key = f"char:{spelling}"
    db.create_persona_profile(
        {
            "id": key,
            "user_id": owner,
            "name": f"char_memory:{spelling}",
            "origin_character_id": int(spelling) if spelling.isdigit() else None,
            "mode": "persistent_scoped",
        }
    )
    return db.add_persona_memory_entry(
        {
            "persona_id": key,
            "user_id": owner,
            "memory_type": "fact",
            "content": content,
            **values,
        }
    )


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.asyncio
async def test_legacy_history_is_one_owned_collection_for_lists_recall_and_edits(memory_store, mixed: bool) -> None:
    from fastapi import HTTPException

    from tldw_Server_API.app.api.v1.endpoints import character_memory as api
    from tldw_Server_API.app.api.v1.endpoints.character_chat_sessions import _inject_character_memory_from_db
    from tldw_Server_API.app.api.v1.schemas.character_memory_schemas import (
        CharacterMemoryArchiveRequest,
        CharacterMemoryUpdate,
    )
    from tldw_Server_API.app.core.Character_Chat.character_conversation_factory import _load_persona_memory_entries

    db = memory_store
    card = db.add_character_card({"name": "Shared numeric history"})
    user = SimpleNamespace(id="1")
    alias_id = _remember(db, f"00{card}", "Legacy fact")
    expected = {alias_id}
    if mixed:
        expected.add(_remember(db, str(card), "Canonical fact"))
    hidden = _remember(db, f"000{card}", "Archived", archived=True)
    _remember(db, f"0000{card}", "Deleted", deleted=True)
    foreign = _remember(db, f"00000{card}", "Foreign owner", owner="2")
    other = _remember(db, f"0{card}0", "Different character")
    _remember(db, f"0{card}junk", "Malformed key")

    async def page(offset: int, archived: bool = False):
        return await api.list_character_memories(
            character_id=str(card),
            memory_type="fact",
            include_archived=archived,
            limit=1,
            offset=offset,
            db=db,
            current_user=user,
        )

    assert (await page(0)).total == len(expected)
    assert {(await page(i)).memories[0].id for i in range(len(expected))} == expected
    assert (await page(0, archived=True)).total == len(expected) + 1
    for spelling in (str(card), f"000000{card}"):
        messages = _inject_character_memory_from_db([], db, "1", spelling, "Character", "User")
        prompt = messages[-1]["content"]
        assert "Legacy fact" in prompt
        assert ("Canonical fact" in prompt) is mixed
        assert not any(
            text in prompt for text in ("Archived", "Deleted", "Foreign owner", "Different character", "Malformed key")
        )
    with db.transaction() as conn:
        rows = _load_persona_memory_entries(conn, owner_user_id="1", character_id=card)
        assert {row["id"] for row in rows} == expected

    edited = await api.update_character_memory(
        str(card),
        alias_id,
        CharacterMemoryUpdate(content="Edited"),
        db=db,
        current_user=user,
    )
    assert (edited.id, edited.content, edited.character_id) == (alias_id, "Edited", str(card))
    restored = await api.archive_character_memory(
        f"0{card}",
        hidden,
        CharacterMemoryArchiveRequest(archived=False),
        db=db,
        current_user=user,
    )
    assert not restored.archived and restored.id == hidden
    await api.delete_character_memory(str(card), alias_id, db=db, current_user=user)
    assert db.get_persona_memory_entry_by_id(entry_id=alias_id, user_id="1") is None
    for entry_id in (foreign, other):
        with pytest.raises(HTTPException) as failed:
            await api.delete_character_memory(str(card), entry_id, db=db, current_user=user)
        assert failed.value.status_code == 404
    assert db.get_persona_memory_entry_by_id(entry_id=foreign, user_id="2")["content"] == "Foreign owner"
    assert db.get_persona_memory_entry_by_id(entry_id=other, user_id="1")["content"] == "Different character"


def test_extract_against_alias_history_writes_only_new_facts_to_canonical_profile(
    test_client,
    auth_headers,
    character_db,
    monkeypatch,
) -> None:
    card = _create_character(test_client, auth_headers)
    chat_id = _create_conversation(character_db, character_id=card, client_id="1", title="Prior facts")
    _seed_recent_messages(character_db, chat_id, 2)
    legacy = _remember(character_db, f"00{card}", "Prefers grapes.")
    facts = [{"content": "Prefers grapes."}, {"content": "Plays the guitar."}]
    monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_orchestrator.chat_api_call", lambda **kw: _envelope(facts))
    response = test_client.post(
        f"/api/v1/characters/0{card}/memories/extract",
        headers=auth_headers,
        json={"chat_id": chat_id},
    )
    assert response.status_code == 200, response.text
    assert response.json()["skipped_duplicates"] == 1
    (new,) = response.json()["memories"]
    assert (new["character_id"], new["content"]) == (str(card), "Plays the guitar.")
    assert character_db.get_persona_memory_entry_by_id(entry_id=new["id"], user_id="1")["persona_id"] == f"char:{card}"
    all_rows = test_client.get(f"/api/v1/characters/{card}/memories", headers=auth_headers).json()["memories"]
    assert {row["id"] for row in all_rows} == {legacy, new["id"]}


@pytest.mark.asyncio
async def test_conflicting_profile_card_cannot_receive_new_memory(memory_store) -> None:
    from fastapi import HTTPException

    from tldw_Server_API.app.api.v1.endpoints.character_memory import create_character_memory
    from tldw_Server_API.app.api.v1.schemas.character_memory_schemas import CharacterMemoryCreate

    db = memory_store
    card = db.add_character_card({"name": "Card"})
    other = db.add_character_card({"name": "Other"})
    key = db.create_persona_profile(
        {"id": f"char:{card}", "user_id": "1", "name": "Conflicting card", "origin_character_id": other}
    )
    with pytest.raises(HTTPException) as conflict:
        await create_character_memory(
            f"00{card}", CharacterMemoryCreate(content="For card one"), db=db, current_user=SimpleNamespace(id="1")
        )
    assert conflict.value.status_code == 409
    assert db.count_persona_memory_entries(user_id="1", persona_id=key) == 0
