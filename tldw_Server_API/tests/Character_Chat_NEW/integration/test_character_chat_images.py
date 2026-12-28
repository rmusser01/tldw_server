"""Character completion keeps stored images through the real API/provider boundary."""

from __future__ import annotations

import base64
import io
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from tldw_Server_API.app.api.v1.endpoints import character_chat_sessions
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", "postgres"])
def character_db(request: pytest.FixtureRequest, test_db_path: Path) -> Iterator[CharactersRAGDB]:
    """Exercise the real endpoint with SQLite and the official Postgres fixture."""
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = CharactersRAGDB(db_path=str(test_db_path), client_id="1", backend=backend)
    try:
        yield db
    finally:
        db.close_all_connections()
        if backend is not None:
            backend.get_pool().close_all()


def create_character_chat(test_client: TestClient, auth_headers: dict[str, str]) -> str:
    """Use the public API to create an owned Character and its conversation."""
    character = test_client.post("/api/v1/characters/", json={"name": "Vision Character"}, headers=auth_headers)
    assert character.status_code == 201, character.text
    chat = test_client.post("/api/v1/chats/", json={"character_id": character.json()["id"]}, headers=auth_headers)
    assert chat.status_code == 201, chat.text
    return chat.json()["id"]


@pytest.mark.parametrize("endpoint", ["context", "messages", "completions", "complete-v2"])
@pytest.mark.parametrize("text", ["", "Describe this image", None])
def test_character_completion_retains_saved_image(monkeypatch: pytest.MonkeyPatch, test_client: TestClient, auth_headers: dict[str, str], endpoint: str, text: str | None) -> None:
    """Stored PNG content reaches completion formatting without dropping text-only turns."""
    png = (Path(__file__).resolve().parents[4] / "apps/packages/ui/src/public/icon/128.png").read_bytes()
    chat_id = create_character_chat(test_client, auth_headers)
    payload = {"role": "user"}
    if text:
        payload["content"] = text
    if text is None:
        payload["content"] = "Text-only control"
    else:
        payload["image_base64"] = base64.b64encode(png).decode("ascii")
    saved = test_client.post(f"/api/v1/chats/{chat_id}/messages", json=payload, headers=auth_headers)
    assert saved.status_code == 201, saved.text
    captured = []

    def capture_completion(**kwargs: Any) -> dict[str, Any]:
        captured.extend(kwargs["messages_payload"])
        return {"choices": [{"message": {"content": "Image received"}}]}

    monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", capture_completion)
    body = {"include_character_context": False}
    if endpoint == "complete-v2":
        body.update(provider="llama", model="vision-fixture", save_to_db=False)
    if endpoint in {"context", "messages"}:
        response = test_client.get(
            f"/api/v1/chats/{chat_id}/{endpoint}", params={"format_for_completions": True}, headers=auth_headers
        )
    else:
        response = test_client.post(f"/api/v1/chats/{chat_id}/{endpoint}", json=body, headers=auth_headers)
    assert response.status_code == 200, response.text
    messages = response.json()["messages"] if endpoint != "complete-v2" else captured
    content = next(message["content"] for message in messages if message["role"] == "user")
    if text is None:
        assert content == "Text-only control"
    else:
        assert isinstance(content, list), "The stored image must reach the provider as multimodal content"
        images = [part["image_url"]["url"] for part in content if part["type"] == "image_url"]
        assert images == ["data:image/png;base64," + base64.b64encode(png).decode("ascii")]
        assert "".join(part["text"] for part in content if part["type"] == "text") == text


@pytest.mark.parametrize("stream", [False, True])
def test_character_provider_receives_ordered_png_and_jpeg(monkeypatch: pytest.MonkeyPatch, test_client: TestClient, auth_headers: dict[str, str], character_db: CharactersRAGDB, stream: bool) -> None:
    """Streaming and normal dispatch carry every attachment with exact MIME and bytes."""
    images = []
    for fmt, mime in [("PNG", "image/png"), ("JPEG", "image/jpeg")]:
        output = io.BytesIO()
        Image.new("RGB", (2, 2), "red").save(output, format=fmt)
        images.append({"data": output.getvalue(), "mime": mime})
    chat_id = create_character_chat(test_client, auth_headers)
    character_db.add_message(
        {"conversation_id": chat_id, "sender": "user", "content": "Hello {{user}}", "images": images}
    )
    captured = []

    def provider(**kwargs: Any) -> dict[str, Any] | Iterator[str]:
        captured.extend(kwargs["messages_payload"])
        if stream:
            return iter(
                ['data: {"choices":[{"delta":{"content":"Seen"},"finish_reason":null}]}\n\n', "data: [DONE]\n\n"]
            )
        return {"choices": [{"message": {"content": "Seen"}}]}

    monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", provider)
    response = test_client.post(
        f"/api/v1/chats/{chat_id}/complete-v2",
        headers=auth_headers,
        json={
            "provider": "llama",
            "model": "vision-fixture",
            "include_character_context": False,
            "save_to_db": False,
            "stream": stream,
        },
    )
    assert response.status_code == 200, response.text
    assert "Seen" in response.text
    content = next(row["content"] for row in captured if row["role"] == "user")
    assert content == [{"type": "text", "text": "Hello User"}] + [
        {
            "type": "image_url",
            "image_url": {"url": f"data:{image['mime']};base64,{base64.b64encode(image['data']).decode('ascii')}"},
        }
        for image in images
    ]


@pytest.mark.parametrize("fault", ["corrupt", "budget", "unavailable", "foreign"])
def test_character_rejects_incomplete_images_before_provider(
    monkeypatch: pytest.MonkeyPatch, test_client: TestClient, auth_headers: dict[str, str], character_db: CharactersRAGDB, fault: str
) -> None:
    """Completion never silently drops an unreadable attachment or crosses ownership."""
    from tldw_Server_API.app.api.v1.utils import chat_message_images
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError

    png = (Path(__file__).resolve().parents[4] / "apps/packages/ui/src/public/icon/128.png").read_bytes()
    seeding = character_db
    if fault == "foreign":
        # The other owner writes through their own instance: the message store locks chats to the instance owner.
        seeding = CharactersRAGDB(db_path=character_db.db_path_str, client_id="2", backend=character_db.backend)
    chat_id = seeding.add_conversation({"client_id": seeding.client_id, "title": "Private image"})
    seeding.add_message(
        {
            "conversation_id": chat_id,
            "sender": "user",
            "content": "Describe",
            "images": [{"data": b"corrupt" if fault == "corrupt" else png, "mime": "image/png"}],
        }
    )
    called = []
    monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", lambda **kwargs: called.append(kwargs))
    if fault == "budget":
        monkeypatch.setitem(chat_message_images.settings, "MAX_MESSAGE_IMAGE_BYTES", 1)
    if fault == "unavailable":
        original = character_db.get_messages_for_conversation

        def read(*args: Any, **kwargs: Any) -> Any:
            if kwargs.get("strict_images"):
                raise CharactersRAGDBError("Unavailable attachment snapshot")
            return original(*args, **kwargs)

        monkeypatch.setattr(character_db, "get_messages_for_conversation", read)
    response = test_client.post(
        f"/api/v1/chats/{chat_id}/complete-v2",
        headers=auth_headers,
        json={"provider": "llama", "model": "vision-fixture", "save_to_db": False},
    )
    expected = {"corrupt": (409,), "budget": (413,), "unavailable": (503,), "foreign": (403, 404)}
    assert response.status_code in expected[fault], response.text
    assert called == []


def test_character_offline_image_only_does_not_echo_an_earlier_turn(test_client: TestClient, auth_headers: dict[str, str], character_db: CharactersRAGDB) -> None:
    """Offline simulation can read multipart input without treating old text as current."""
    png = (Path(__file__).resolve().parents[4] / "apps/packages/ui/src/public/icon/128.png").read_bytes()
    chat_id = create_character_chat(test_client, auth_headers)
    character_db.add_message({"conversation_id": chat_id, "sender": "user", "content": "Earlier turn"})
    character_db.add_message(
        {"conversation_id": chat_id, "sender": "user", "content": "", "images": [{"data": png, "mime": "image/png"}]}
    )
    response = test_client.post(
        f"/api/v1/chats/{chat_id}/complete-v2",
        headers=auth_headers,
        json={"provider": "local-llm", "model": "local-test", "include_character_context": False, "save_to_db": False},
    )
    assert response.status_code == 200, response.text
    assert response.json()["assistant_content"] == "OK"


@pytest.mark.parametrize("endpoint", ["context", "messages", "completions", "complete-v2"])
@pytest.mark.parametrize("details", [None, ["high", "low"], ["high"], ["high", "invalid"]])
def test_character_preserves_or_rejects_saved_image_details(
    monkeypatch: pytest.MonkeyPatch, test_client: TestClient, auth_headers: dict[str, str], character_db: CharactersRAGDB, endpoint: str, details: list[str] | None
) -> None:
    """Every formatter preserves the ordered options ordinary Chat uses for retry."""
    png = (Path(__file__).resolve().parents[4] / "apps/packages/ui/src/public/icon/128.png").read_bytes()
    chat_id = create_character_chat(test_client, auth_headers)
    message_id = character_db.add_message({
        "conversation_id": chat_id, "sender": "user", "content": "Describe",
        "images": [{"data": png, "mime": "image/png"}] * 2,
    })
    if details is not None:
        assert character_db.add_message_metadata(message_id, extra={"image_details": details})
    captured = []

    def provider(**kwargs: Any) -> dict[str, Any] | Iterator[str]:
        captured.extend(kwargs["messages_payload"])
        return {"choices": [{"message": {"content": "Seen"}}]}

    monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", provider)
    body = {"include_character_context": False}
    if endpoint == "complete-v2":
        body.update(provider="llama", model="vision-fixture", save_to_db=False)
    if endpoint in {"context", "messages"}:
        response = test_client.get(f"/api/v1/chats/{chat_id}/{endpoint}",
                                   params={"format_for_completions": True}, headers=auth_headers)
    else:
        response = test_client.post(f"/api/v1/chats/{chat_id}/{endpoint}", json=body, headers=auth_headers)
    if details in (["high"], ["high", "invalid"]):
        assert response.status_code == 409, response.text
        assert captured == []
        return
    assert response.status_code == 200, response.text
    messages = captured if endpoint == "complete-v2" else response.json()["messages"]
    images = [part["image_url"] for row in messages if row["role"] == "user"
              for part in row["content"] if part["type"] == "image_url"]
    assert [part.get("detail", "auto") for part in images] == (details or ["auto", "auto"])
    assert [part["url"] for part in images] == ["data:image/png;base64," + base64.b64encode(png).decode("ascii")] * 2


def test_character_image_metadata_read_failure_prevents_dispatch(
    monkeypatch: pytest.MonkeyPatch, test_client: TestClient, auth_headers: dict[str, str], character_db: CharactersRAGDB
) -> None:
    """A real metadata read failure must not be mistaken for a legacy auto row."""
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError

    png = (Path(__file__).resolve().parents[4] / "apps/packages/ui/src/public/icon/128.png").read_bytes()
    chat_id = create_character_chat(test_client, auth_headers)
    mid = character_db.add_message({"conversation_id": chat_id, "sender": "user", "content": "Describe",
                                   "images": [{"data": png, "mime": "image/png"}]})
    assert character_db.add_message_metadata(mid, extra={"image_details": ["high"]})
    execute = character_db.execute_query

    def fail_metadata(query: str, *args: Any, **kwargs: Any) -> Any:
        if "FROM message_metadata" in query:
            raise CharactersRAGDBError("Test metadata read unavailable")
        return execute(query, *args, **kwargs)

    monkeypatch.setattr(character_db, "execute_query", fail_metadata)
    called = []
    monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", lambda **kwargs: called.append(kwargs))
    response = test_client.post(f"/api/v1/chats/{chat_id}/complete-v2", headers=auth_headers,
                               json={"provider": "llama", "model": "vision-fixture", "save_to_db": False})
    assert response.status_code == 503, response.text
    assert called == []


@pytest.mark.parametrize("endpoint", ["context", "messages", "completions", "complete-v2"])
@pytest.mark.parametrize("text_kind", ["generated", "literal", "edited"])
def test_character_image_only_text_preserves_retry_content(
    monkeypatch: pytest.MonkeyPatch, test_client: TestClient, auth_headers: dict[str, str], character_db: CharactersRAGDB, endpoint: str, text_kind: str
) -> None:
    """Discard only the server's unedited placeholder, never user-authored text."""
    png = (Path(__file__).resolve().parents[4] / "apps/packages/ui/src/public/icon/128.png").read_bytes()
    chat_id = create_character_chat(test_client, auth_headers)
    placeholder = "<Image attachment x1>"
    mid = character_db.add_message({"conversation_id": chat_id, "sender": "user", "content": placeholder,
                                   "images": [{"data": png, "mime": "image/png"}]})
    extra = {"image_details": ["high"]}
    if text_kind != "literal":
        extra["content_placeholder_reason"] = "image_attachment"
    assert character_db.add_message_metadata(mid, extra=extra)
    if text_kind == "edited":
        assert character_db.update_message(mid, {"content": placeholder}, expected_version=1)
    raw = test_client.get(f"/api/v1/chats/{chat_id}/messages", params={"include_images": True}, headers=auth_headers)
    assert raw.status_code == 200, raw.text
    assert raw.json()["messages"][0]["content"] == placeholder
    captured = []

    def provider(**kwargs: Any) -> dict[str, Any] | Iterator[str]:
        captured.extend(kwargs["messages_payload"])
        return {"choices": [{"message": {"content": "Seen"}}]}

    monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", provider)
    body = {"include_character_context": False}
    if endpoint == "complete-v2":
        body.update(provider="llama", model="vision-fixture", save_to_db=False)
    if endpoint in {"context", "messages"}:
        response = test_client.get(f"/api/v1/chats/{chat_id}/{endpoint}",
                                   params={"format_for_completions": True}, headers=auth_headers)
    else:
        response = test_client.post(f"/api/v1/chats/{chat_id}/{endpoint}", json=body, headers=auth_headers)
    assert response.status_code == 200, response.text
    messages = captured if endpoint == "complete-v2" else response.json()["messages"]
    parts = next(row["content"] for row in messages if row["role"] == "user")
    assert "".join(part["text"] for part in parts if part["type"] == "text") == ("" if text_kind == "generated" else placeholder)
    assert [part["image_url"]["detail"] for part in parts if part["type"] == "image_url"] == ["high"]


@pytest.mark.parametrize("endpoint", ["context", "completions", "complete-v2"])
@pytest.mark.parametrize("corrupt", [False, True], ids=["complete", "invalid-image"])
def test_character_image_reads_leave_event_loop_and_release_operation(
    monkeypatch: pytest.MonkeyPatch,
    test_client: TestClient,
    auth_headers: dict[str, str],
    character_db: CharactersRAGDB,
    endpoint: str,
    corrupt: bool,
) -> None:
    """Image work moves to a worker and retains request-owned cleanup, including errors."""
    from tldw_Server_API.app.api.v1.utils import chat_message_images
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import current_connection_state

    png = (Path(__file__).resolve().parents[4] / "apps/packages/ui/src/public/icon/128.png").read_bytes()
    chat_id = create_character_chat(test_client, auth_headers)
    character_db.add_message({
        "conversation_id": chat_id, "sender": "user", "content": "Describe",
        "images": [{"data": b"corrupt" if corrupt else png, "mime": "image/png"}],
    })
    owners = []
    reads = []
    returned = []
    republished = []
    original_verify = character_chat_sessions._verify_chat_ownership
    original_read = chat_message_images.read_messages_with_images

    def verify(*args: Any, **kwargs: Any) -> None:
        original_verify(*args, **kwargs)
        owners.append((threading.get_ident(), current_connection_state(character_db)))

    def read(*args: Any, **kwargs: Any) -> Any:
        state = current_connection_state(character_db)
        try:
            return original_read(*args, **kwargs)
        finally:
            reads.append((threading.get_ident(), state, state.conn if state is not None else None))

    if character_db.backend_type == BackendType.POSTGRESQL:
        pool = character_db.backend.get_pool()
        original_return = pool.return_connection
        handback = threading.Condition()

        def settled(raw: Any) -> None:
            """Record a checkout this request handed back, once the pool has cleaned it up."""
            with handback:
                if any(connection is raw for connection in returned):
                    republished.append((raw, raw.info.transaction_status.name))
                    handback.notify_all()

        def return_connection(raw: Any) -> None:
            with handback:
                returned.append(raw)
            original_return(raw)

        monkeypatch.setattr(pool, "return_connection", return_connection)
        # Observe each checkout after the pool's own cleanup, just before it is published for reuse.
        # psycopg_pool resets a returned checkout on its own worker, then publishes it.
        original_publish = pool._pool._add_to_pool

        def publish(raw: Any) -> None:
            settled(raw)
            original_publish(raw)

        monkeypatch.setattr(pool._pool, "_add_to_pool", publish)
    monkeypatch.setattr(character_chat_sessions, "_verify_chat_ownership", verify)
    monkeypatch.setattr("tldw_Server_API.app.api.v1.utils.chat_message_images.read_messages_with_images", read)
    monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", lambda **kwargs: {
        "choices": [{"message": {"content": "Seen"}}],
    })
    path = f"/api/v1/chats/{chat_id}/{endpoint}"
    body = {"include_character_context": False}
    if endpoint == "complete-v2":
        body.update(provider="llama", model="vision-fixture", save_to_db=False)
    response = (test_client.get(path, headers=auth_headers) if endpoint == "context"
                else test_client.post(path, headers=auth_headers, json=body))
    assert response.status_code == (409 if corrupt else 200), response.text
    assert len(owners) == len(reads) == 1
    loop_thread, owner = owners[0]
    worker_thread, state, raw = reads[0]
    assert worker_thread != loop_thread, "Saved image reads must not decode or encode on the event loop"
    assert state is owner and state is not None, "Worker image reads must retain the HTTP operation owner"
    assert state.retiring and state.conn is None, "The complete HTTP response must finish its operation"
    if character_db.backend_type == BackendType.POSTGRESQL:
        assert raw is not None
        assert sum(connection is raw for connection in returned) == 1
        with handback:
            assert handback.wait_for(lambda: any(item is raw for item, _ in republished), timeout=5.0), (
                "The pool never put the request's checkout back into service"
            )
        assert [status for item, status in republished if item is raw] == ["IDLE"]


def test_character_completion_history_windows(
    monkeypatch: pytest.MonkeyPatch,
    test_client: TestClient,
    auth_headers: dict[str, str],
    character_db: CharactersRAGDB,
) -> None:
    """Omitting the offset selects the latest live turns, explicit pages remain oldest-first."""
    chat_id = create_character_chat(test_client, auth_headers)
    with character_db.transaction() as conn:
        for number in range(1, 102):
            character_db.add_message(
                {"conversation_id": chat_id, "sender": "user", "content": f"turn {number}"},
                conn=conn,
            )
    captured = []

    def provider(**kwargs: Any) -> dict[str, Any]:
        captured.extend(m["content"] for m in kwargs["messages_payload"] if m["role"] == "user")
        return {"choices": [{"message": {"content": "Seen"}}]}

    monkeypatch.setattr("tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call", provider)
    for controls, expected in [
        ({"limit": 3, "offset": 0}, range(1, 4)),
        ({"limit": 3, "offset": 5}, range(6, 9)),
        ({"limit": 3}, range(99, 102)),
        ({}, range(2, 102)),
    ]:
        captured.clear()
        response = test_client.post(
            f"/api/v1/chats/{chat_id}/complete-v2",
            headers=auth_headers,
            json={"provider": "llama", "model": "fixture", "save_to_db": False, **controls},
        )
        assert response.status_code == 200, response.text
        assert captured == [f"turn {number}" for number in expected]


def test_character_recent_speaker_and_bounded_image_reads(
    monkeypatch: pytest.MonkeyPatch,
    test_client: TestClient,
    auth_headers: dict[str, str],
    character_db: CharactersRAGDB,
) -> None:
    """Speaker and greeting checks look beyond the prompt without loading more images."""
    chat_id = create_character_chat(test_client, auth_headers)
    secondary = character_db.add_character_card({"name": "Next Speaker", "first_message": "Old greeting"})
    assert character_db.upsert_conversation_settings(
        chat_id,
        {
            "turnTakingMode": "round_robin",
            "participantCharacterIds": [secondary],
            "greetingScope": "character",
        },
    )
    with character_db.transaction() as conn:
        for number in range(1, 1005):
            sender = {1: "Next_Speaker", 1001: "assistant", 1004: "Next_Speaker"}.get(number, "user")
            last_id = character_db.add_message(
                {"conversation_id": chat_id, "sender": sender, "content": f"turn {number}"},
                conn=conn,
            )
    assert last_id and character_db.soft_delete_message(last_id, expected_version=1)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call",
        lambda **kwargs: {"choices": [{"message": {"content": "Seen"}}]},
    )
    image_reads = []
    execute_query = character_db.execute_query

    def trace(query: str, params: Any = None, **kwargs: Any) -> Any:
        if "image_data" in query.lower() or "message_images" in query.lower():
            image_reads.append(params)
        return execute_query(query, params, **kwargs)

    monkeypatch.setattr(character_db, "execute_query", trace)
    for endpoint in ("complete-v2", "completions", "prompt-preview", "context"):
        image_reads.clear()
        path = f"/api/v1/chats/{chat_id}/{endpoint}"
        body = {"limit": 2}
        if endpoint == "complete-v2":
            body.update(provider="llama", model="fixture", save_to_db=False)
        response = (
            test_client.get(path, headers=auth_headers)
            if endpoint == "context"
            else test_client.post(path, headers=auth_headers, json=body)
        )
        assert response.status_code == 200, response.text
        data = response.json()
        assert data.get("speaker_character_name", data.get("character_name")) == "Next Speaker"
        if endpoint == "prompt-preview":
            assert not image_reads
            assert next(s["content"] for s in data["sections"] if s["name"] == "greeting") == ""
        else:
            assert [params[1] for params in image_reads] == [1000 if endpoint == "context" else 2]
        if endpoint in {"completions", "context"}:
            assert [m["content"] for m in data["messages"][-2:]] == ["turn 1002", "turn 1003"]

    image_reads.clear()
    response = test_client.post(
        f"/api/v1/chats/{chat_id}/completions/persist",
        headers=auth_headers,
        json={"assistant_content": "Streamed response"},
    )
    assert response.status_code == 200, response.text
    assert not image_reads
    saved = character_db.get_message_by_id(response.json()["assistant_message_id"])
    assert saved["sender"] == "Next Speaker"


def test_prompt_preview_omits_greeting_without_stored_settings_when_assistant_replied(
    test_client: TestClient,
    auth_headers: dict[str, str],
    character_db: CharactersRAGDB,
) -> None:
    """Empty-settings chats with an existing assistant reply must not preview a greeting."""
    char_id = character_db.add_character_card({"name": "Greeter", "first_message": "Welcome!"})
    chat_id = character_db.add_conversation(
        {"character_id": char_id, "title": "Legacy empty settings", "client_id": character_db.client_id}
    )
    assert not (character_db.get_conversation_settings(chat_id) or {}).get("settings")
    character_db.add_message({"conversation_id": chat_id, "sender": "user", "content": "Hello"})
    character_db.add_message({"conversation_id": chat_id, "sender": "assistant", "content": "Already replied"})
    response = test_client.post(
        f"/api/v1/chats/{chat_id}/prompt-preview",
        headers=auth_headers,
        json={"limit": 5},
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert next(s["content"] for s in data["sections"] if s["name"] == "greeting") == ""
