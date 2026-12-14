"""Direct Trash must not lose a transcript if a concurrent edit wins."""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import character_chat_sessions
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def trash_chat(request, tmp_path):
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    db = CharactersRAGDB(str(tmp_path / "trash.db"), client_id="1", owner_user_id="1", backend=backend)
    try:
        db.workspace_store.upsert_workspace("workspace-a", "Research")
        scope = {"scope_type": "workspace", "workspace_id": "workspace-a"}
        chat = db.add_conversation({"title": "Draft", **scope})
        for index in range(4):
            db.add_message(
                {
                    "conversation_id": chat,
                    "sender": "assistant" if index % 2 else "user",
                    "content": f"Turn {index}",
                    "timestamp": f"2026-10-29T00:00:0{index}Z",
                }
            )
        removed = db.get_messages_for_conversation(chat)[1]
        db.soft_delete_message(removed["id"], removed["version"])
        user = SimpleNamespace(id=1)
        app = FastAPI()
        app.add_middleware(ChaChaOperationMiddleware)
        app.include_router(character_chat_sessions.router, prefix="/api/v1/chats")
        app.dependency_overrides[get_chacha_db_for_user] = lambda: db
        app.dependency_overrides[character_chat_sessions.get_request_user] = lambda: user
        with TestClient(app) as client:
            yield client, db, user, chat, scope
    finally:
        db.close_all_connections()


def test_direct_trash_conflict_then_restore_preserves_original_turns(trash_chat, monkeypatch):
    client, db, user, chat, scope = trash_chat
    path = f"/api/v1/chats/{chat}"

    def transcript():
        return [(m["id"], m["content"], m["version"]) for m in db.get_messages_for_conversation(chat)]

    before = transcript()
    assert len(before) == 3
    user.id = 2
    assert client.delete(path, params=scope).status_code == 403
    user.id = 1
    assert client.delete(path, params=dict(scope, workspace_id="other")).status_code == 404
    assert transcript() == before

    # Change the version after the endpoint read, immediately before its conditional update.
    original = db.soft_delete_conversation

    def edit_before_trash(conversation_id, expected_version):
        db.update_conversation(conversation_id, {"title": "Concurrent edit"}, expected_version)
        return original(conversation_id, expected_version)

    with monkeypatch.context() as patch:
        patch.setattr(db, "soft_delete_conversation", edit_before_trash)
        conflict = client.delete(path, params=scope)
    assert conflict.status_code == 409, conflict.text
    current = db.get_conversation_by_id(chat)
    assert current["title"] == "Concurrent edit"
    assert transcript() == before

    retry = client.delete(path, params=dict(scope, expected_version=current["version"]))
    assert retry.status_code == 204, retry.text
    assert db.get_conversation_by_id(chat) is None
    assert transcript() == []
    restored = client.post(f"{path}/restore", params=scope)
    assert restored.status_code == 200, restored.text
    assert transcript() == before
    assert client.delete(path, params=scope).status_code == 204
    purge = client.delete(path, params=dict(scope, hard_delete=True))
    assert purge.status_code == 204, purge.text
    assert db.get_conversation_by_id(chat, include_deleted=True) is None
