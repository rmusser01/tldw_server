from __future__ import annotations

import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import chat as chat_router
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import get_request_user
from tldw_Server_API.app.core.Character_Chat.character_conversation_factory import (
    create_character_conversation,
)
from tldw_Server_API.app.core.Character_Chat.chat_settings_validation import (
    INTERNAL_CHAT_SETTINGS_KEYS,
    MAX_CHAT_SETTINGS_BYTES,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError

pytestmark = pytest.mark.unit


def _build_app(db: CharactersRAGDB, user_id: int = 1) -> TestClient:
    app = FastAPI()
    app.include_router(chat_router.router, prefix="/api/v1/chat")
    app.include_router(chat_router.conversations_alias_router, prefix="/api/v1/chats")
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id=user_id)
    return TestClient(app)


def _seed_conversation_with_messages(db: CharactersRAGDB, client_id: str = "1") -> str:
    char_id = db.add_character_card(
        {
            "name": "Knowledge QA Share Test",
            "description": "desc",
            "personality": "helpful",
            "system_prompt": "You are helpful.",
            "client_id": client_id,
        }
    )
    conversation_id = db.add_conversation(
        {
            "character_id": char_id,
            "title": "Shareable conversation",
            "client_id": client_id,
        }
    )
    user_message_id = db.add_message(
        {
            "conversation_id": conversation_id,
            "sender": "user",
            "content": "What is the summary?",
            "client_id": client_id,
        }
    )
    assistant_message_id = db.add_message(
        {
            "conversation_id": conversation_id,
            "sender": "assistant",
            "content": "The summary is positive. [1]",
            "parent_message_id": user_message_id,
            "client_id": client_id,
        }
    )
    assert assistant_message_id is not None
    assert db.set_message_rag_context(
        assistant_message_id,
        {
            "search_query": "What is the summary?",
            "generated_answer": "The summary is positive. [1]",
            "retrieved_documents": [
                {
                    "id": "doc-1",
                    "title": "Report",
                    "excerpt": "Positive findings.",
                }
            ],
        },
    )
    return conversation_id


def _seed_roleplay_conversation(db: CharactersRAGDB, client_id: str = "1") -> str:
    character_id = db.add_character_card(
        {
            "name": "Roleplay Share Test",
            "first_message": "Hello from the frozen card.",
            "client_id": client_id,
        }
    )
    return create_character_conversation(
        db,
        conversation_data={
            "character_id": character_id,
            "title": "Roleplay share conversation",
            "client_id": client_id,
        },
        provider="local-llm",
        model="local-test",
    )


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()


def test_share_link_create_list_revoke_and_public_resolve(tmp_path, monkeypatch):
    db_path = tmp_path / "chacha.db"
    db = CharactersRAGDB(db_path=str(db_path), client_id="1")
    client = _build_app(db, user_id=1)
    conversation_id = _seed_conversation_with_messages(db, client_id="1")

    async def _fake_get_db_for_user_id(user_id: int, _auth_user_id: str):
        assert int(user_id) == 1
        return db

    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps.get_chacha_db_for_user_id", _fake_get_db_for_user_id)

    create_response = client.post(
        f"/api/v1/chat/conversations/{conversation_id}/share-links",
        json={"permission": "view"},
    )
    assert create_response.status_code == 200, create_response.text
    created = create_response.json()
    assert created["permission"] == "view"
    assert created["share_id"]
    assert created["token"]
    assert created["share_path"].startswith("/knowledge/shared/")

    list_response = client.get(f"/api/v1/chat/conversations/{conversation_id}/share-links")
    assert list_response.status_code == 200, list_response.text
    listed = list_response.json()
    assert listed["conversation_id"] == conversation_id
    assert len(listed["links"]) == 1
    assert listed["links"][0]["id"] == created["share_id"]

    resolve_response = client.get(f"/api/v1/chat/shared/conversations/{created['token']}")
    assert resolve_response.status_code == 200, resolve_response.text
    resolved = resolve_response.json()
    assert resolved["conversation_id"] == conversation_id
    assert resolved["permission"] == "view"
    assert resolved["shared_by_user_id"] == "1"
    assert len(resolved["messages"]) >= 2
    assert any(message.get("rag_context") for message in resolved["messages"])

    revoke_response = client.delete(
        f"/api/v1/chat/conversations/{conversation_id}/share-links/{created['share_id']}"
    )
    assert revoke_response.status_code == 200, revoke_response.text
    revoked = revoke_response.json()
    assert revoked["success"] is True
    assert revoked["share_id"] == created["share_id"]

    revoked_resolve_response = client.get(
        f"/api/v1/chat/shared/conversations/{created['token']}"
    )
    assert revoked_resolve_response.status_code == 403
    assert revoked_resolve_response.json()["detail"] == "Share link revoked"


def test_share_link_write_preserves_valid_roleplay_authority(tmp_path):
    db = CharactersRAGDB(db_path=str(tmp_path / "roleplay-share.db"), client_id="1")
    client = _build_app(db, user_id=1)
    conversation_id = _seed_roleplay_conversation(db)
    before = db.conversation_resume_store.get_roleplay_resume_state(conversation_id)

    response = client.post(
        f"/api/v1/chat/conversations/{conversation_id}/share-links",
        json={"permission": "view", "label": "Roleplay link"},
    )

    assert response.status_code == 200, response.text
    after = db.conversation_resume_store.get_roleplay_resume_state(conversation_id)
    assert after["settings_version"] == before["settings_version"] + 1
    assert after["history_version"] == before["history_version"]
    assert after["settings"]["roleplayResumeV1"] == before["settings"][
        "roleplayResumeV1"
    ]
    assert after["settings"]["roleplayBehaviorV1"] == before["settings"][
        "roleplayBehaviorV1"
    ]


def test_share_link_rejects_public_projection_overflow_atomically(tmp_path):
    db = CharactersRAGDB(db_path=str(tmp_path / "roleplay-share-limit.db"), client_id="1")
    client = _build_app(db, user_id=1)
    conversation_id = _seed_roleplay_conversation(db)
    state = db.conversation_resume_store.get_roleplay_resume_state(conversation_id)
    settings = dict(state["settings"])
    internal = {
        key: settings[key]
        for key in INTERNAL_CHAT_SETTINGS_KEYS
        if key in settings
    }
    public = {
        key: value
        for key, value in settings.items()
        if key not in INTERNAL_CHAT_SETTINGS_KEYS
    }
    public["boundaryPadding"] = ""
    padding_size = MAX_CHAT_SETTINGS_BYTES - len(_canonical_json_bytes(public))
    assert padding_size >= 0
    public["boundaryPadding"] = "x" * padding_size
    assert len(_canonical_json_bytes(public)) == MAX_CHAT_SETTINGS_BYTES
    bounded_settings = {**public, **internal}
    assert db.upsert_conversation_settings(
        conversation_id,
        bounded_settings,
        expected_settings_version=state["settings_version"],
    )
    before = db.conversation_resume_store.get_roleplay_resume_state(conversation_id)

    response = client.post(
        f"/api/v1/chat/conversations/{conversation_id}/share-links",
        json={"permission": "view"},
    )

    assert response.status_code == 413, response.text
    after = db.conversation_resume_store.get_roleplay_resume_state(conversation_id)
    assert after["settings_version"] == before["settings_version"]
    assert after["history_version"] == before["history_version"]
    assert after["settings"] == before["settings"]


@pytest.fixture(params=["sqlite", "postgres"])
def share_store(request, tmp_path, monkeypatch):
    """Use the same real database for owner writes and the public resolver."""
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory

    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = CharactersRAGDB(str(tmp_path / "shared-images.db"), client_id="1", backend=backend)

    async def owner_db(user_id, _auth_user_id):
        assert user_id == 1
        return db

    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps.get_chacha_db_for_user_id", owner_db)
    try:
        yield db
    finally:
        db.close_all_connections()
        if backend is not None:
            backend.get_pool().close_all()


def _png_bytes(color):
    from io import BytesIO

    from PIL import Image

    output = BytesIO()
    Image.new("RGB", (2, 2), color).save(output, format="PNG")
    return output.getvalue()


@pytest.mark.parametrize("prefix", ["/api/v1/chat", "/api/v1/chats"])
def test_shared_images_are_ordered_once_with_text_and_citations(share_store, prefix):
    import base64
    from datetime import datetime
    from unittest.mock import patch

    db = share_store
    cid = _seed_conversation_with_messages(db)
    originals = [_png_bytes(color) for color in ("red", "green", "blue")]
    mixed_id = db.add_message(
        {
            "conversation_id": cid,
            "sender": "user",
            "content": "Compare these",
            "images": [(image, "image/png") for image in originals[:2]],
        }
    )
    # Older messages only have a primary image and no ordered image rows.
    legacy_id = db.add_message(
        {
            "conversation_id": cid,
            "sender": "assistant",
            "parent_message_id": mixed_id,
            "image_data": originals[2],
            "image_mime_type": "image/png",
        }
    )
    stored = db.get_messages_for_conversation(cid)
    links = f"{prefix}/conversations/{cid}/share-links"
    with _build_app(db) as client:
        created = client.post(links, json={"permission": "view"})
        assert created.status_code == 200, created.text
        listed = client.get(links)
        assert listed.status_code == 200, listed.text
        [link] = listed.json()["links"]
        assert link["id"] == created.json()["share_id"]
        public = f"{prefix}/shared/conversations/{link['token']}"
        with patch.object(db, "get_message_metadata", wraps=db.get_message_metadata) as image_details:
            response = client.get(public)
            image_details.assert_not_called()
        assert response.status_code == 200, response.text
        messages = response.json()["messages"]
        assert [msg["id"] for msg in messages] == [row["id"] for row in stored]
        for msg, row in zip(messages, stored, strict=True):
            assert msg["conversation_id"] == cid
            assert msg["sender"] == msg["role"] == row["sender"]
            assert datetime.fromisoformat(msg["timestamp"]) == datetime.fromisoformat(str(row["timestamp"]))
            assert (
                not {"client_id", "version", "deleted", "ranking", "last_modified", "image_data", "image_mime_type"}
                & msg.keys()
            )
        question, answer, mixed, legacy = messages
        assert question["content"] == "What is the summary?"
        assert question["images"] == [] and not question["has_image"]
        assert answer["content"] == "The summary is positive. [1]"
        assert answer["rag_context"]["retrieved_documents"][0]["excerpt"] == "Positive findings."
        assert mixed["id"] == mixed_id and mixed["content"] == "Compare these"
        assert legacy["id"] == legacy_id and legacy["parent_message_id"] == mixed_id
        assert mixed["has_image"] and legacy["has_image"]
        expected = ["data:image/png;base64," + base64.b64encode(image).decode("ascii") for image in originals]
        assert mixed["images"] == expected[:2]
        assert legacy["images"] == expected[2:]
        assert all(response.text.count(url.split(",")[1]) == 1 for url in expected)
        assert client.get(public, params={"limit": 2}).json()["messages"] == messages[:2]
        assert client.delete(f"{links}/{link['id']}").status_code == 200
        assert client.get(public).status_code == 403


def test_shared_images_stored_expiry_still_applies(share_store):
    db = share_store
    cid = _seed_conversation_with_messages(db)
    db.add_message(
        {"conversation_id": cid, "sender": "user", "image_data": _png_bytes("blue"), "image_mime_type": "image/png"}
    )
    with _build_app(db) as client:
        created = client.post(f"/api/v1/chat/conversations/{cid}/share-links", json={"permission": "view"})
        assert created.status_code == 200, created.text
        settings = db.get_conversation_settings(cid)["settings"]
        settings["knowledge_qa_share_links"][0]["expires_at"] = "2000-01-01T00:00:00+00:00"
        assert db.upsert_conversation_settings(cid, settings)
        for alias in ("chat", "chats"):
            assert client.get(f"/api/v1/{alias}/shared/conversations/{created.json()['token']}").status_code == 410


def test_shared_images_obey_the_saved_image_limits(share_store, monkeypatch):
    from tldw_Server_API.app.api.v1.utils import chat_message_images

    db = share_store
    cid = _seed_conversation_with_messages(db)
    db.add_message(
        {"conversation_id": cid, "sender": "user", "image_data": _png_bytes("blue"), "image_mime_type": "image/png"}
    )
    db.add_message(
        {"conversation_id": cid, "sender": "user", "image_data": _png_bytes("red"), "image_mime_type": "image/jpeg"}
    )
    with _build_app(db) as client:
        created = client.post(f"/api/v1/chat/conversations/{cid}/share-links", json={"permission": "view"})
        assert created.status_code == 200, created.text
        public = f"/api/v1/chat/shared/conversations/{created.json()['token']}"
        assert client.get(public).status_code == 409
        monkeypatch.setitem(chat_message_images.settings, "MAX_MESSAGE_IMAGE_BYTES", 1)
        assert client.get(public, params={"limit": 3}).status_code == 413
        assert client.get(public, params={"limit": 2}).status_code == 200


def test_share_link_resolve_rejects_malformed_token(tmp_path):
    db_path = tmp_path / "chacha.db"
    db = CharactersRAGDB(db_path=str(db_path), client_id="1")
    client = _build_app(db, user_id=1)

    response = client.get("/api/v1/chat/shared/conversations/not-a-valid-token")
    assert response.status_code == 400
    assert response.json()["detail"] == "Malformed share token"



def test_share_link_resolve_rejects_undecodable_signature_with_400(tmp_path):
    """The public route answers 400, not 500, when the signature segment is not base64."""
    db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="1")
    client = _build_app(db, user_id=1)

    response = client.get("/api/v1/chat/shared/conversations/AAAA.A")
    assert response.status_code == 400, response.text

def test_share_link_settings_write_uses_version_cas_and_surfaces_conflict():
    class _ConflictingDB:
        conversation_resume_store = property(lambda self: self)
        def __init__(self) -> None:
            self.expected_settings_version: int | None = None

        def get_conversation_settings(self, conversation_id: str):
            return {
                "settings": {"preserved": True},
                "settings_version": 9,
            }

        def transaction(self):
            return nullcontext(object())

        def get_roleplay_resume_state(
            self,
            conversation_id: str,
            *,
            conn,
            lock_for_update: bool,
            owner_client_id: str | None = None,
        ):
            assert lock_for_update is True
            return {
                "conversation": {
                    "id": conversation_id,
                    "character_id": 1,
                    "client_id": owner_client_id,
                },
                "settings": {"preserved": True},
                "settings_version": 9,
                "behavior_snapshot": {"status": "missing"},
            }

        def upsert_conversation_settings(
            self,
            conversation_id: str,
            settings: dict,
            *,
            conn=None,
            expected_settings_version: int | None = None,
        ) -> bool:
            self.expected_settings_version = expected_settings_version
            raise ConflictError("stale settings")

    db = _ConflictingDB()
    settings, links, settings_version = chat_router._load_knowledge_qa_share_links(
        db, "conversation-1"
    )

    with pytest.raises(chat_router.HTTPException) as exc_info:
        chat_router._persist_knowledge_qa_share_links(
            db,
            "conversation-1",
            [{"id": "share-1"}],
            conversation={"id": "conversation-1", "character_id": 1, "client_id": "1"},
            expected_settings_version=settings_version,
        )

    assert db.expected_settings_version == 9
    assert exc_info.value.status_code == 409


def test_share_link_settings_write_expects_absent_row_on_first_write():
    class _EmptyDB:
        conversation_resume_store = property(lambda self: self)
        def __init__(self) -> None:
            self.expected_settings_version: int | None = None

        def get_conversation_settings(self, conversation_id: str):
            return None

        def transaction(self):
            return nullcontext(object())

        def get_roleplay_resume_state(
            self,
            conversation_id: str,
            *,
            conn,
            lock_for_update: bool,
            owner_client_id: str | None = None,
        ):
            assert lock_for_update is True
            return {
                "conversation": {
                    "id": conversation_id,
                    "character_id": 1,
                    "client_id": owner_client_id,
                },
                "settings": None,
                "settings_version": None,
                "behavior_snapshot": {"status": "missing"},
            }

        def upsert_conversation_settings(
            self,
            conversation_id: str,
            settings: dict,
            *,
            conn=None,
            expected_settings_version: int | None = None,
        ) -> bool:
            self.expected_settings_version = expected_settings_version
            return True

    db = _EmptyDB()
    settings, links, settings_version = chat_router._load_knowledge_qa_share_links(
        db, "conversation-1"
    )
    chat_router._persist_knowledge_qa_share_links(
        db,
        "conversation-1",
        [{"id": "share-1"}],
        conversation={"id": "conversation-1", "character_id": 1, "client_id": "1"},
        expected_settings_version=settings_version,
    )

    assert db.expected_settings_version == 0


def test_share_link_writer_uses_transactional_conversation_identity(monkeypatch):
    stale_conversation = {
        "id": "conversation-1",
        "character_id": 1,
        "client_id": "1",
    }
    current_conversation = {
        **stale_conversation,
        "version": 2,
        "character_id": 2,
        "assistant_kind": "character",
        "assistant_id": "2",
        "persona_memory_mode": None,
        "scope_type": "global",
        "workspace_id": None,
    }

    class _RacingDB:
        conversation_resume_store = property(lambda self: self)
        client_id = "1"

        def __init__(self) -> None:
            self.owner_client_id: str | None = None

        def transaction(self):
            return nullcontext(object())

        def get_roleplay_resume_state(
            self,
            _conversation_id: str,
            *,
            conn,
            lock_for_update: bool,
            owner_client_id: str | None = None,
        ):
            assert conn is not None
            assert lock_for_update is True
            self.owner_client_id = owner_client_id
            return {
                "conversation": current_conversation,
                "settings": {},
                "settings_version": 3,
                "behavior_snapshot": {"status": "missing"},
            }

        def upsert_conversation_settings(
            self,
            _conversation_id: str,
            _settings: dict,
            *,
            conn,
            expected_settings_version: int,
        ) -> bool:
            assert conn is not None
            assert expected_settings_version == 3
            return True

    seen: dict[str, object] = {}

    def _capture_validation(settings, **kwargs):
        seen["conversation"] = kwargs.get("conversation")
        return settings

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Character_Chat.chat_settings_validation.validate_chat_settings_storage",
        _capture_validation,
    )
    db = _RacingDB()

    chat_router._persist_knowledge_qa_share_links(
        db,
        "conversation-1",
        [{"id": "share-1"}],
        conversation=stale_conversation,
        expected_settings_version=3,
    )

    assert seen["conversation"] == current_conversation
    assert db.owner_client_id == "1"


def test_share_link_create_requires_exact_scope_match(tmp_path):
    db_path = tmp_path / "chacha.db"
    db = CharactersRAGDB(db_path=str(db_path), client_id="1")
    client = _build_app(db, user_id=1)
    db.workspace_store.upsert_workspace("ws-1", "Workspace One")

    char_id = db.add_character_card(
        {
            "name": "Scoped Share Test",
            "description": "desc",
            "personality": "helpful",
            "system_prompt": "You are helpful.",
            "client_id": "1",
        }
    )
    conversation_id = db.add_conversation(
        {
            "id": "workspace-conversation",
            "character_id": char_id,
            "title": "Workspace-only conversation",
            "client_id": "1",
            "scope_type": "workspace",
            "workspace_id": "ws-1",
        }
    )
    assert conversation_id == "workspace-conversation"

    missing_scope = client.post(
        f"/api/v1/chat/conversations/{conversation_id}/share-links",
        json={"permission": "view"},
    )
    assert missing_scope.status_code == 404

    wrong_scope = client.post(
        f"/api/v1/chat/conversations/{conversation_id}/share-links",
        params={"scope_type": "workspace", "workspace_id": "ws-2"},
        json={"permission": "view"},
    )
    assert wrong_scope.status_code == 404

    correct_scope = client.post(
        f"/api/v1/chat/conversations/{conversation_id}/share-links",
        params={"scope_type": "workspace", "workspace_id": "ws-1"},
        json={"permission": "view"},
    )
    assert correct_scope.status_code == 200, correct_scope.text
