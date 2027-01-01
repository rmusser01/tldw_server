from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import chat as chat_router
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import get_request_user
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, InputError

pytestmark = pytest.mark.unit


def _build_app(db: CharactersRAGDB) -> TestClient:
    app = FastAPI()
    app.include_router(chat_router.router, prefix="/api/v1/chat")

    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id="user-1")
    return TestClient(app)


@pytest.mark.parametrize("engine", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def test_local_knowledge_save_settles_note_tags_and_card(tmp_path, request, monkeypatch, engine):
    backend = request.getfixturevalue("pg_restricted_backend") if engine == "postgres" else None
    db = CharactersRAGDB(str(tmp_path / "knowledge.db"), client_id="1", backend=backend)
    request.addfinalizer(db.close_all_connections)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Sync.v2.server_origin.get_active_server_origin_sync_service_for_user",
        lambda *args, **kwargs: None,
    )
    client = _build_app(db)
    client.app.add_middleware(ChaChaOperationMiddleware)
    client.app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id=1)
    conversation = db.add_conversation({"title": "Research"})
    message = db.add_message({"conversation_id": conversation, "sender": "user", "content": "Question"})
    payload = {
        "conversation_id": conversation, "message_id": message, "snippet": "Answer",
        "tags": ["Alpha", "Beta"], "make_flashcard": True,
        "flashcard_front": "Question", "flashcard_back": "Answer",
    }
    path = "/api/v1/chat/knowledge/save"
    store = db.flashcard_store
    add_card = store.add_flashcard
    pending = []

    def interrupt_after_insert(fields):
        card_id = add_card(fields)
        note_id = fields["source_ref_id"]
        pending.append((note_id, card_id, {k["keyword"] for k in db.get_keywords_for_note(note_id)}))
        raise RuntimeError("Injected after card insert")

    with client:
        with monkeypatch.context() as patch:
            patch.setattr(store, "add_flashcard", interrupt_after_insert)
            response = client.post(path, json=payload)
        assert response.status_code == 500, response.text
        assert len(pending) == 1, response.text
        note_id, card_id, tags = pending[0]
        assert tags == {"Alpha", "Beta"}
        with db.transaction():
            assert db.get_note_by_id(note_id) is None
            assert db.get_keywords_for_note(note_id) == []
            assert store.get_flashcard(card_id) is None
            assert all(db.get_keyword_by_text(tag) is None for tag in tags)

        with monkeypatch.context() as patch:
            patch.setattr(db, "link_note_to_keyword", lambda *args, **kwargs: False)
            assert client.post(path, json=payload).status_code == 500
        with db.transaction():
            assert db.count_notes() == 0
            assert all(db.get_keyword_by_text(tag) is None for tag in tags)

        saved = client.post(path, json=payload)
        assert saved.status_code == 201, saved.text
        result = saved.json()
        with db.transaction():
            note = db.get_note_by_id(result["note_id"])
            assert note["message_id"] == message and note["conversation_id"] == conversation
            assert {k["keyword"] for k in db.get_keywords_for_note(note["id"])} == tags
            assert store.get_flashcard(result["flashcard_id"])["source_ref_id"] == note["id"]


def test_knowledge_save_creates_note_with_backlinks(tmp_path):
    db_path = tmp_path / "chacha.db"
    db = CharactersRAGDB(db_path=str(db_path), client_id="user-1")
    app = _build_app(db)

    conv_id = db.add_conversation(
        {"id": "conv-1", "root_id": "conv-1", "character_id": 1, "title": "Test Conv", "client_id": "user-1"}
    )
    msg_id = db.add_message({"conversation_id": conv_id, "sender": "user", "content": "hello"})

    payload = {
        "conversation_id": conv_id,
        "message_id": msg_id,
        "snippet": "important snippet",
        "tags": ["alpha", "beta"],
        "make_flashcard": False,
        "export_to": "none",
    }

    resp = app.post("/api/v1/chat/knowledge/save", json=payload)
    assert resp.status_code == 201, resp.text
    data = resp.json()
    assert data["export_status"] == "not_requested" and data["export_job_id"] is None
    note_id = data["note_id"]
    note = db.get_note_by_id(note_id)
    assert note is not None
    assert note.get("conversation_id") == conv_id
    assert note.get("message_id") == msg_id
    keywords = db.get_keywords_for_note(note_id)
    keyword_texts = sorted([k.get("keyword") for k in keywords])
    assert keyword_texts == ["alpha", "beta"]


@pytest.mark.parametrize("target", ["notion", "wiki"])
@pytest.mark.parametrize(("enabled", "expected"), [(False, "skipped_disabled"), (True, "unavailable")])
def test_knowledge_save_export_guard(tmp_path, monkeypatch, target, enabled, expected):
    db_path = tmp_path / "chacha.db"
    db = CharactersRAGDB(db_path=str(db_path), client_id="user-1")
    app = _build_app(db)

    conv_id = db.add_conversation(
        {"id": "conv-2", "root_id": "conv-2", "character_id": 1, "title": "Test Conv", "client_id": "user-1"}
    )

    payload = {
        "conversation_id": conv_id,
        "snippet": "another snippet",
        "tags": None,
        "make_flashcard": False,
        "export_to": target,
    }

    monkeypatch.setenv("CHAT_CONNECTORS_V2_ENABLED", str(enabled).lower())
    resp = app.post("/api/v1/chat/knowledge/save", json=payload)
    assert resp.status_code == 201
    data = resp.json()
    assert (data["export_status"], data["export_job_id"]) == (expected, None)
    assert db.get_note_by_id(data["note_id"])["content"] == payload["snippet"]


def test_knowledge_save_keeps_valid_tags_and_bounds_attach_warnings(tmp_path, monkeypatch):
    db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="user-1")
    get_keyword = db.get_keyword_by_text

    def find_keyword(tag):
        if tag.startswith("private"):
            raise InputError(tag)
        return get_keyword(tag)

    monkeypatch.setattr(db, "get_keyword_by_text", find_keyword)
    warnings = []
    sink = chat_router.logger.add(
        warnings.append, level="WARNING", format="{message}", filter=lambda record: record["name"] == chat_router.__name__
    )
    try:
        conversation = db.add_conversation({"title": "Tag example", "character_id": 1})
        with _build_app(db) as client:
            response = client.post("/api/v1/chat/knowledge/save", json={
                "conversation_id": conversation, "snippet": "Example", "tags": ["private-one", "valid", "private-two"]
            })
        assert response.status_code == 201, response.text
        note_id = response.json()["note_id"]
        assert [row["keyword"] for row in db.get_keywords_for_note(note_id)] == ["valid"]
        assert len(warnings) == 1 and "private" not in warnings[0]
    finally:
        chat_router.logger.remove(sink)
        db.close_all_connections()


def test_knowledge_save_requires_exact_scope_match_for_workspace_conversations(tmp_path):
    db_path = tmp_path / "chacha.db"
    db = CharactersRAGDB(db_path=str(db_path), client_id="user-1")
    app = _build_app(db)

    db.workspace_store.upsert_workspace("ws-1", "Workspace One")
    conv_id = db.add_conversation(
        {
            "id": "workspace-conv-1",
            "root_id": "workspace-conv-1",
            "character_id": 1,
            "title": "Workspace Conv",
            "client_id": "user-1",
            "scope_type": "workspace",
            "workspace_id": "ws-1",
        }
    )
    msg_id = db.add_message({"conversation_id": conv_id, "sender": "assistant", "content": "scoped"})

    base_payload = {
        "conversation_id": conv_id,
        "message_id": msg_id,
        "snippet": "workspace snippet",
        "make_flashcard": False,
        "export_to": "none",
    }

    missing_scope = app.post("/api/v1/chat/knowledge/save", json=base_payload)
    assert missing_scope.status_code == 404, missing_scope.text

    wrong_scope = app.post(
        "/api/v1/chat/knowledge/save",
        json={**base_payload, "scope_type": "workspace", "workspace_id": "ws-2"},
    )
    assert wrong_scope.status_code == 404, wrong_scope.text

    correct_scope = app.post(
        "/api/v1/chat/knowledge/save",
        json={**base_payload, "scope_type": "workspace", "workspace_id": "ws-1"},
    )
    assert correct_scope.status_code == 201, correct_scope.text


@pytest.mark.parametrize("make_flashcard", [False, True])
def test_knowledge_save_excludes_reasoning_and_saves_completed_card(tmp_path, make_flashcard):
    db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="user-1")
    try:
        app = _build_app(db)
        conv_id = db.add_conversation({"character_id": 1, "title": "Garden", "client_id": "user-1"})
        msg_id = db.add_message({"conversation_id": conv_id, "sender": "assistant", "content": "Garden answer"})
        response = app.post(
            "/api/v1/chat/knowledge/save",
            json={
                "conversation_id": conv_id,
                "message_id": msg_id,
                "snippet": "<think>Private model reasoning.</think>The garden has seven raised beds.",
                "make_flashcard": make_flashcard,
                "flashcard_front": "How many raised beds does the garden have?",
                "flashcard_back": "<reasoning>Private reasoning.</reasoning>Seven raised beds.",
            },
        )
        assert response.status_code == 201, response.text
        saved = response.json()
        assert db.get_note_by_id(saved["note_id"])["content"] == "The garden has seven raised beds."
        if make_flashcard:
            card = db.flashcard_store.get_flashcard(saved["flashcard_id"])
            assert card["front"] == "How many raised beds does the garden have?"
            assert card["back"] == "Seven raised beds."
            assert card["conversation_id"] == conv_id
            assert card["message_id"] == msg_id

    finally:
        db.close_connection()


@pytest.mark.parametrize(
    "card_fields",
    [
        {},
        {"flashcard_front": "Question"},
        {"flashcard_back": "Answer"},
        {"flashcard_front": "Question", "flashcard_back": " "},
        {"flashcard_front": " ", "flashcard_back": "Answer"},
        {"flashcard_front": "Question", "flashcard_back": "<think>Still reasoning"},
    ],
)
def test_knowledge_save_rejects_incomplete_card_before_creating_note(tmp_path, card_fields):
    db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="user-1")
    try:
        app = _build_app(db)
        conv_id = db.add_conversation({"character_id": 1, "title": "Garden", "client_id": "user-1"})
        response = app.post(
            "/api/v1/chat/knowledge/save",
            json={
                "conversation_id": conv_id,
                "snippet": "Answer",
                "make_flashcard": True,
                **card_fields,
            },
        )
        assert response.status_code == 422, response.text
        assert db.count_notes() == 0

    finally:
        db.close_connection()


@pytest.mark.parametrize("scope_type", ["global", "workspace"])
def test_legacy_knowledge_save_uses_owned_parent_question_and_public_excerpt(tmp_path, scope_type):
    """Chatbook's legacy shape produces a complete card from its linked public turn."""
    db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="user-1")
    try:
        app = _build_app(db)
        scope = {"scope_type": scope_type}
        if scope_type == "workspace":
            db.workspace_store.upsert_workspace("garden", "Garden workspace")
            scope["workspace_id"] = "garden"
        conv_id = db.add_conversation({"character_id": 1, "title": "Garden", "client_id": "user-1", **scope})
        question_id = db.add_message({
            "conversation_id": conv_id, "sender": "user",
            "content": "<think>Private draft.</think>How many raised beds does the garden have?",
        })
        answer_id = db.add_message({
            "conversation_id": conv_id, "sender": "assistant", "parent_message_id": question_id,
            "content": "<reasoning>Private model draft.</reasoning>The garden has seven raised beds. They contain herbs.",
        })
        db.add_message({"conversation_id": conv_id, "sender": "user", "content": "Which plants grow there?"})
        response = app.post("/api/v1/chat/knowledge/save", json={
            "conversation_id": conv_id, "message_id": answer_id,
            "snippet": "<think>Private model draft.</think>The garden has seven raised beds.",
            "make_flashcard": True, **scope,
        })
        assert response.status_code == 201, response.text
        saved = response.json()
        card = db.flashcard_store.get_flashcard(saved["flashcard_id"])
        assert card["front"] == "How many raised beds does the garden have?"
        assert card["back"] == "The garden has seven raised beds."
        assert card["conversation_id"] == conv_id
        assert card["message_id"] == answer_id
        assert card["source_ref_id"] == saved["note_id"]
        assert db.get_note_by_id(saved["note_id"])["content"] == "The garden has seven raised beds."
    finally:
        db.close_connection()


@pytest.mark.parametrize(
    ("question", "answer", "snippet", "parent_sender"),
    [
        ("How many beds?", "Seven beds.", "Nineteen beds.", "user"),
        ("How many beds?", "<think>Seven beds.</think>", "Seven beds.", "user"),
        ("<think>How many beds?</think>", "Seven beds.", "Seven beds.", "user"),
        ("How many beds?", "Seven beds.", "Seven beds.", "assistant"),
        ('{"type":"text","text":"How many beds?"}', "Seven beds.", "Seven beds.", "user"),
        ("How many beds?", '[{"type":"reasoning","text":"Private draft"}]', '[{"type":"reasoning","text":"Private draft"}]', "user"),
    ],
)
def test_legacy_knowledge_save_rejects_ungrounded_turn_before_writes(tmp_path, question, answer, snippet, parent_sender):
    db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="user-1")
    try:
        app = _build_app(db)
        conv_id = db.add_conversation({"character_id": 1, "client_id": "user-1"})
        parent_id = db.add_message({"conversation_id": conv_id, "sender": parent_sender, "content": question})
        answer_id = db.add_message({
            "conversation_id": conv_id, "sender": "assistant", "content": answer, "parent_message_id": parent_id,
        })
        response = app.post("/api/v1/chat/knowledge/save", json={
            "conversation_id": conv_id, "message_id": answer_id, "snippet": snippet, "make_flashcard": True,
        })
        assert response.status_code == 422, response.text
        assert db.count_notes() == 0
        assert db.flashcard_store.list_flashcards() == []
    finally:
        db.close_connection()


def test_legacy_knowledge_save_rejects_foreign_parent_before_writes(
    tmp_path, monkeypatch
):
    db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="user-1")
    try:
        app = _build_app(db)
        conv_id = db.add_conversation({"character_id": 1, "client_id": "user-1"})
        foreign_id = db.add_conversation({"character_id": 1, "client_id": "other-user"})
        parent_id = db.add_message(
            {
                "conversation_id": foreign_id,
                "sender": "user",
                "content": "Private question?",
            }
        )
        with pytest.raises(InputError, match="parent_message_unavailable"):
            db.add_message(
                {
                    "conversation_id": conv_id,
                    "sender": "assistant",
                    "content": "Seven beds.",
                    "parent_message_id": parent_id,
                }
            )
        assert db.get_messages_for_conversation(conv_id) == []
        answer_id = db.add_message(
            {
                "conversation_id": conv_id,
                "sender": "assistant",
                "content": "Seven beds.",
            }
        )
        get_message = db.get_message_by_id

        def historical_message(message_id):
            """Present only the old malformed link; keep real parent ownership reads."""
            message = get_message(message_id)
            if message_id == answer_id:
                return {**message, "parent_message_id": parent_id}
            return message

        monkeypatch.setattr(db, "get_message_by_id", historical_message)
        response = app.post(
            "/api/v1/chat/knowledge/save",
            json={
                "conversation_id": conv_id,
                "message_id": answer_id,
                "snippet": "Seven beds.",
                "make_flashcard": True,
            },
        )
        assert response.status_code == 403, response.text
        assert db.count_notes() == 0
        assert db.flashcard_store.list_flashcards() == []
    finally:
        db.close_connection()
