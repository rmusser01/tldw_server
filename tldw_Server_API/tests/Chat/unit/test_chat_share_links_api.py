from __future__ import annotations

import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, HTTPException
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


def test_share_link_writes_use_request_owner_when_verified_row_has_empty_client_id(tmp_path, monkeypatch):
    db = CharactersRAGDB(db_path=str(tmp_path / "share-owner.db"), client_id="17")
    client = _build_app(db, user_id=17)
    conversation_id = _seed_roleplay_conversation(db, client_id="17")
    path = f"/api/v1/chat/conversations/{conversation_id}/share-links"
    verify = chat_router._verify_conversation_ownership

    def verify_then_omit_owner(*args, **kwargs):
        # The initial access check still runs against the actual owner.
        return {**verify(*args, **kwargs), "client_id": ""}

    def read_state():
        return db.conversation_resume_store.get_roleplay_resume_state(conversation_id, owner_client_id="17")

    monkeypatch.setattr(chat_router, "_verify_conversation_ownership", verify_then_omit_owner)
    before = read_state()
    created = client.post(path, json={"permission": "view"})
    assert created.status_code == 200, created.text
    share_id = created.json()["share_id"]
    state = read_state()
    links = state["settings"]["knowledge_qa_share_links"]
    assert links[0]["created_by_user_id"] == "17"

    # An expired link forces the list route to persist its pruned settings.
    links.append({**links[0], "id": "expired", "expires_at": "2000-01-01T00:00:00+00:00"})
    assert db.upsert_conversation_settings(
        conversation_id, state["settings"], expected_settings_version=state["settings_version"]
    )
    listed = client.get(path)
    assert listed.status_code == 200, listed.text
    assert [link["id"] for link in read_state()["settings"]["knowledge_qa_share_links"]] == [share_id]

    revoked = client.delete(f"{path}/{share_id}")
    assert revoked.status_code == 200, revoked.text
    after = read_state()
    assert after["settings"]["knowledge_qa_share_links"][0]["revoked_at"]
    assert after["history_version"] == before["history_version"]
    assert after["settings"]["roleplayResumeV1"] == before["settings"]["roleplayResumeV1"]


def test_share_link_write_returns_404_when_conversation_deleted_after_verification(tmp_path, monkeypatch):
    db = CharactersRAGDB(db_path=str(tmp_path / "share-deleted.db"), client_id="1")
    client = _build_app(db)
    conversation_id = _seed_roleplay_conversation(db)
    before = db.get_conversation_settings(conversation_id)
    verify = chat_router._verify_conversation_ownership

    def verify_then_delete(*args, **kwargs):
        conversation = verify(*args, **kwargs)
        assert db.soft_delete_conversation(conversation_id, conversation["version"])
        return conversation

    monkeypatch.setattr(chat_router, "_verify_conversation_ownership", verify_then_delete)
    response = client.post(
        f"/api/v1/chat/conversations/{conversation_id}/share-links",
        json={"permission": "view"},
    )

    assert response.status_code == 404
    assert db.get_conversation_settings(conversation_id) == before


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
            owner_client_id="1",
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
        owner_client_id="1",
        expected_settings_version=settings_version,
    )

    assert db.expected_settings_version == 0


def test_share_link_writer_uses_transactional_conversation_identity(monkeypatch):
    current_conversation = {
        "id": "conversation-1",
        "client_id": "1",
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
        owner_client_id="1",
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


@pytest.mark.parametrize("prefix", ["/api/v1/chat", "/api/v1/chats"])
def test_share_signing_failure_preserves_settings_and_recovers(tmp_path, monkeypatch, prefix: str) -> None:
    """A transient outage leaves no registered link or cached failure."""
    db = CharactersRAGDB(db_path=str(tmp_path / "recovery.db"), client_id="1")
    cid = _seed_conversation_with_messages(db)
    create = f"{prefix}/conversations/{cid}/share-links"
    resolve = f"{prefix}/shared/conversations"
    open_owner = AsyncMock(return_value=db)
    monkeypatch.setattr(chat_router._ChaCha_Notes_DB_Deps, "get_chacha_db_for_user_id", open_owner)
    monkeypatch.delenv("KNOWLEDGE_QA_SHARE_LINK_SECRET", raising=False)
    monkeypatch.setattr(chat_router, "resolve_jwt_secret_key", lambda _config: SimpleNamespace(value=None))
    monkeypatch.setattr(chat_router, "load_comprehensive_config", lambda: {})
    available = True

    def derive() -> bytes:
        if not available:
            raise RuntimeError("key service unavailable")
        return bytes(range(32))

    monkeypatch.setattr(chat_router._crypto_utils, "derive_hmac_key", derive)
    key = chat_router._get_knowledge_qa_share_signing_key
    key.cache_clear()
    try:
        with _build_app(db) as client:
            first = client.post(create, json={"permission": "view"})
            assert first.status_code == 200
            url = f"{resolve}/{first.json()['token']}"
            before = db.get_conversation_settings(cid)
            key.cache_clear()
            available = False
            assert client.get(url).status_code == 503
            open_owner.assert_not_awaited()
            assert client.post(create, json={"permission": "view"}).status_code == 503
            assert db.get_conversation_settings(cid) == before
            available = True
            assert client.get(url).status_code == 200
            assert client.post(create, json={"permission": "view"}).status_code == 200
            assert len(client.get(create).json()["links"]) == 2
    finally:
        key.cache_clear()


@pytest.mark.parametrize("prefix", ["/api/v1/chat", "/api/v1/chats"])
def test_share_resolution_distinguishes_shape_signature_and_lifecycle(tmp_path, monkeypatch, prefix: str) -> None:
    """Only authenticated live payloads should reach the owner's share registry."""
    db = CharactersRAGDB(db_path=str(tmp_path / "lifecycle.db"), client_id="1")
    cid = _seed_conversation_with_messages(db)
    create = f"{prefix}/conversations/{cid}/share-links"
    resolve = f"{prefix}/shared/conversations"
    open_owner = AsyncMock(return_value=db)
    monkeypatch.setattr(chat_router._ChaCha_Notes_DB_Deps, "get_chacha_db_for_user_id", open_owner)
    with _build_app(db) as client:
        created = client.post(create, json={"permission": "view"}).json()
        token = created["token"]
        payload, signature = token.split(".")
        assert "=" not in token
        for size in (1, 31, 33):
            segment = chat_router._urlsafe_b64encode(bytes(size))
            assert client.get(f"{resolve}/{payload}.{segment}").status_code == 400
        bad = ("A" if signature[0] != "A" else "B") + signature[1:]
        assert client.get(f"{resolve}/{payload}.{bad}").status_code == 403
        claims = chat_router._decode_knowledge_qa_share_token(token)
        expired = chat_router._build_knowledge_qa_share_token({**claims, "exp": 1})
        assert client.get(f"{resolve}/{expired}").status_code == 410
        open_owner.assert_not_awaited()
        unregistered = chat_router._build_knowledge_qa_share_token({**claims, "share_id": "unregistered"})
        assert client.get(f"{resolve}/{unregistered}").status_code == 404
        assert client.get(f"{resolve}/{token}").status_code == 200
        assert client.delete(f"{create}/{created['share_id']}").status_code == 200
        assert client.get(f"{resolve}/{token}").status_code == 403


@pytest.mark.parametrize(
    "token",
    [
        "",
        "payload",
        "." + "A" * 43,
        "e30.",
        "e30.AA",
        "e30." + "A" * 42,
        "e30." + "A" * 44,
        "e30." + "!" * 43,
        "e30." + "A" * 42 + "=",
        "e30.extra." + "A" * 43,
        "!." + "A" * 43,
    ],
)
def test_share_parser_rejects_malformed_segments(token: str) -> None:
    """Reject noncanonical encodings and incomplete SHA-256 signatures."""
    with pytest.raises(HTTPException) as error:
        chat_router._decode_knowledge_qa_share_token(token)
    assert error.value.status_code == 400
