"""Raw message-list recovery preserves stored text and existing access checks."""

from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import character_messages
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def listing_state(request, tmp_path):
    """Create one owned neutral conversation using the real database interface."""
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = CharactersRAGDB(str(tmp_path / "messages.db"), client_id="41", backend=backend)
    chat_id = db.add_conversation({"client_id": "41", "title": "Literal templates"})
    content = "Explain {{user}} and <CHAR>; keep {{char}} literally."
    message_id = db.add_message(
        {
            "conversation_id": chat_id,
            "sender": "user",
            "content": content,
        }
    )
    try:
        yield db, chat_id, message_id, content
    finally:
        db.close_all_connections()
        if backend is not None:
            backend.get_pool().close_all()


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("include_context", [False, True])
@pytest.mark.parametrize("render", [False, True])
async def test_standard_listing_can_preserve_raw_message_content(listing_state, include_context, render):
    """Only the requested standard response content changes, never stored rows."""
    db, chat_id, message_id, content = listing_state
    result = await character_messages.get_chat_messages(
        chat_id=chat_id,
        limit=200,
        offset=0,
        include_deleted=False,
        include_character_context=include_context,
        format_for_completions=False,
        include_tool_calls=False,
        include_metadata=False,
        include_message_ids=False,
        render_placeholders=render,
        scope_type="global",
        workspace_id=None,
        db=db,
        current_user=SimpleNamespace(id=41),
    )
    body = result if isinstance(result, dict) else result.model_dump()
    expected = "Explain User and Assistant; keep Assistant literally." if render else content
    assert body["messages"][0]["content"] == expected
    assert body["messages"][0]["id"] == message_id
    assert body["messages"][0]["sender"] == "user"
    assert db.get_messages_for_conversation(chat_id)[0]["content"] == content


@pytest.mark.integration
@pytest.mark.asyncio
async def test_raw_listing_query_keeps_default_rendering_pagination_and_access(listing_state):
    """Exercise actual query parsing, owner guard and database-backed responses."""
    db, chat_id, message_id, content = listing_state
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(character_messages.router, prefix="/api/v1")
    principal = SimpleNamespace(id=41)
    app.dependency_overrides[character_messages.get_request_user] = lambda: principal
    app.dependency_overrides[character_messages.get_chacha_db_for_user] = lambda: db
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        path = f"/api/v1/chats/{chat_id}/messages"
        rendered = await client.get(path)
        raw = await client.get(path, params={"render_placeholders": "false", "limit": 1})
        assert rendered.status_code == raw.status_code == 200
        assert rendered.json()["messages"][0]["content"] == "Explain User and Assistant; keep Assistant literally."
        assert raw.json()["messages"][0]["content"] == content
        assert raw.json()["messages"][0]["id"] == message_id
        assert raw.json()["messages"][0]["sender"] == "user"
        assert raw.json()["total"] == 1
        assert raw.json()["offset"] == 0
        assert raw.json()["limit"] == 1
        assert (await client.get(path, params={"render_placeholders": "invalid"})).status_code == 422
        principal.id = 42
        assert (await client.get(path, params={"render_placeholders": "false"})).status_code == 403


@pytest.mark.integration
@pytest.mark.asyncio
async def test_raw_option_does_not_change_completion_format(listing_state):
    """Completion formatting continues to expand placeholders for inference."""
    db, chat_id, _, _ = listing_state
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(character_messages.router, prefix="/api/v1")
    app.dependency_overrides[character_messages.get_request_user] = lambda: SimpleNamespace(id=41)
    app.dependency_overrides[character_messages.get_chacha_db_for_user] = lambda: db
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get(
            f"/api/v1/chats/{chat_id}/messages",
            params={
                "format_for_completions": "true",
                "render_placeholders": "false",
            },
        )
    assert response.status_code == 200
    assert response.json()["messages"][0] == {
        "role": "user",
        "content": "Explain User and Assistant; keep Assistant literally.",
    }


@pytest.mark.integration
@pytest.mark.asyncio
async def test_recovery_opt_in_returns_unverified_without_public_metadata_authority(listing_state):
    """Legacy rows remain readable but cannot manufacture protected receipts."""
    db, chat_id, message_id, content = listing_state
    db.set_message_metadata_extra(message_id, {"history_result_v1": {"version": 1, "sources": []}})
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(character_messages.router, prefix="/api/v1")
    app.dependency_overrides[character_messages.get_request_user] = lambda: SimpleNamespace(id=41)
    app.dependency_overrides[character_messages.get_chacha_db_for_user] = lambda: db
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        params = {"include_history_recovery_v1": "true", "scope_type": "global"}
        single = await client.get(f"/api/v1/messages/{message_id}", params=params)
        page = await client.get(f"/api/v1/chats/{chat_id}/messages", params={**params, "render_placeholders": "false"})
        assert single.status_code == page.status_code == 200
        for body in (single.json(), page.json()["messages"][0]):
            assert body["content"] == content
            assert body["tldw_history_recovery_v1"] == {
                "version": 1, "status": "unverified", "code": "no_protected_binding",
            }
            assert body.get("metadata_extra") is None


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("include_images", [False, True])
async def test_recovery_page_batches_images_and_requested_metadata(listing_state, monkeypatch, include_images):
    """Keep raw content and recovery proof independent of optional response metadata."""
    db, chat_id, message_id, content = listing_state
    db.set_message_metadata_extra(message_id, {"pinned": True})
    db.add_message({"conversation_id": chat_id, "sender": "assistant", "content": "Next"})
    queries = []
    execute = db.execute_query

    def trace(query, *args, **kwargs):
        queries.append(" ".join(query.lower().split()))
        return execute(query, *args, **kwargs)

    monkeypatch.setattr(db, "execute_query", trace)
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(character_messages.router, prefix="/api/v1")
    app.dependency_overrides[character_messages.get_request_user] = lambda: SimpleNamespace(id=41)
    app.dependency_overrides[character_messages.get_chacha_db_for_user] = lambda: db
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get(f"/api/v1/chats/{chat_id}/messages", params={
            "include_history_recovery_v1": True, "render_placeholders": False,
            "include_metadata": True, "include_images": include_images, "scope_type": "global",
        })
    assert response.status_code == 200
    messages = response.json()["messages"]
    assert len(messages) == 2
    item = next(row for row in messages if row["id"] == message_id)
    assert item["content"] == content
    assert item["metadata_extra"] == {"pinned": True}
    assert item["tldw_history_recovery_v1"]["status"] == "unverified"
    assert sum(" from message_images " in sql for sql in queries) == 1
    assert sum(" from message_metadata " in sql for sql in queries) == 1


@pytest.mark.integration
@pytest.mark.asyncio
async def test_recovery_api_get_and_list_use_normal_operation_checkout(listing_state):
    """GET's preliminary message/image reads must leave isolation configurable."""
    db, chat_id, message_id, content = listing_state
    db.close_connection()
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(character_messages.router, prefix="/api/v1")
    principal = SimpleNamespace(id=41)
    app.dependency_overrides[character_messages.get_request_user] = lambda: principal
    app.dependency_overrides[character_messages.get_chacha_db_for_user] = lambda: db
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        params = {"include_history_recovery_v1": "true", "scope_type": "global"}
        single_path = f"/api/v1/messages/{message_id}"
        page_path = f"/api/v1/chats/{chat_id}/messages"
        single = await client.get(single_path, params=params)
        page = await client.get(page_path, params={**params, "render_placeholders": "false"})
        assert single.status_code == page.status_code == 200
        assert single.json()["content"] == page.json()["messages"][0]["content"] == content
        assert single.json()["tldw_history_recovery_v1"]["status"] == "unverified"
        assert page.json()["total"] == 1
        assert (
            await client.get(single_path, params={**params, "scope_type": "workspace", "workspace_id": "other"})
        ).status_code == 404
        principal.id = 42
        assert (await client.get(single_path, params=params)).status_code == 403
        assert (await client.get(page_path, params={**params, "render_placeholders": "false"})).status_code == 403


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("incompatible", [
    {"render_placeholders": "true"}, {"include_deleted": "true"},
    {"format_for_completions": "true"}, {"include_character_context": "true"},
])
async def test_recovery_listing_rejects_transformed_or_deleted_views(listing_state, incompatible):
    db, chat_id, _, _ = listing_state
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(character_messages.router, prefix="/api/v1")
    app.dependency_overrides[character_messages.get_request_user] = lambda: SimpleNamespace(id=41)
    app.dependency_overrides[character_messages.get_chacha_db_for_user] = lambda: db
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get(f"/api/v1/chats/{chat_id}/messages", params={
            "include_history_recovery_v1": "true", "render_placeholders": "false", **incompatible,
        })
    assert response.status_code == 422
    assert response.json() == {
        "detail": "History recovery requires exact nondeleted, unformatted stored messages.",
    }


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("recovery", [False, True])
async def test_image_listing_runs_off_event_loop_with_operation_context(
    listing_state: tuple[CharactersRAGDB, str, str, str], monkeypatch: pytest.MonkeyPatch,
    recovery: bool,
) -> None:
    """Attachment decoding must not block the loop or lose request-owned DB cleanup."""
    import threading

    from tldw_Server_API.app.api.v1.utils import chat_message_images
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import current_connection_state

    db, chat_id, _, _ = listing_state
    helper_name = "expand_message_images" if recovery else "read_messages_with_images"
    helper_module = character_messages if recovery else chat_message_images
    observed = []
    expected_state = None

    async def request_db():
        nonlocal expected_state
        expected_state = current_connection_state(db)
        return db

    def observe_read(original):
        def read(*args: Any, **kwargs: Any) -> Any:
            observed.append((threading.get_ident(), current_connection_state(db)))
            return original(*args, **kwargs)

        return read

    monkeypatch.setattr(helper_module, helper_name, observe_read(getattr(helper_module, helper_name)))
    if recovery:
        monkeypatch.setattr(db, "read_history_recovery_messages", observe_read(db.read_history_recovery_messages))
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(character_messages.router, prefix="/api/v1")
    app.dependency_overrides[character_messages.get_request_user] = lambda: SimpleNamespace(id=41)
    app.dependency_overrides[character_messages.get_chacha_db_for_user] = request_db
    loop_thread = threading.get_ident()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get(f"/api/v1/chats/{chat_id}/messages", params={
            "include_images": True, "include_history_recovery_v1": recovery,
            "render_placeholders": not recovery, "scope_type": "global",
        })
    assert response.status_code == 200
    assert len(observed) == (2 if recovery else 1)
    assert all(thread != loop_thread and state is expected_state is not None for thread, state in observed)
    if recovery:
        assert response.json()["messages"][0]["tldw_history_recovery_v1"]["status"] == "unverified"


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("recovery", [False, True])
@pytest.mark.parametrize("corruption,ordinary_status", [("empty", 409), ("gap", 503)])
async def test_stored_attachment_read_failure_is_bounded(listing_state, recovery, corruption, ordinary_status):
    """An incomplete stored page must fail without exposing any message or receipt."""
    import io

    from PIL import Image

    db, chat_id, message_id, _ = listing_state
    output = io.BytesIO()
    Image.new("RGB", (2, 2), "red").save(output, format="PNG")
    db.append_message_image(message_id, b"" if corruption == "empty" else output.getvalue(), "image/png")
    if corruption == "gap":
        with db.transaction() as conn:
            conn.execute("UPDATE message_images SET position = 2 WHERE message_id = ?", (message_id,))
    stored = db.get_message_images(message_id)
    assert stored[0]["image_data"] == (b"" if corruption == "empty" else output.getvalue())
    assert stored[0]["position"] == (2 if corruption == "gap" else 0)
    db.close_connection()
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(character_messages.router, prefix="/api/v1")
    app.dependency_overrides[character_messages.get_request_user] = lambda: SimpleNamespace(id=41)
    app.dependency_overrides[character_messages.get_chacha_db_for_user] = lambda: db
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://test",
    ) as client:
        response = await client.get(f"/api/v1/chats/{chat_id}/messages", params={
            "include_images": True, "include_history_recovery_v1": recovery,
            "render_placeholders": False, "scope_type": "global",
        })
    assert response.status_code == (503 if recovery else ordinary_status)
    assert response.json() == {"detail": (
        "Saved chat attachments could not be read completely. Retry loading the conversation."
        if recovery or corruption == "gap" else "A saved chat attachment is incomplete or invalid."
    )}


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("include_images", [False, True])
@pytest.mark.parametrize("failure,image_status", [("read", 503), ("budget", 413), ("missing", 404)])
async def test_protected_image_read_failure_translation_is_scoped(
    listing_state, monkeypatch, include_images, failure, image_status,
):
    """Only image reads translate DB failures; unavailable protected rows remain 404."""
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError, InputError
    from tldw_Server_API.app.core.DB_Management.db_errors import NotFoundError

    db, chat_id, _, _ = listing_state
    error = {
        "read": CharactersRAGDBError("private read failure"),
        "budget": InputError("private budget failure"),
        "missing": NotFoundError("private unavailable row"),
    }[failure]

    def fail_read(*args, **kwargs):
        raise error

    monkeypatch.setattr(db, "read_history_recovery_messages", fail_read)
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(character_messages.router, prefix="/api/v1")
    principal = SimpleNamespace(id=41)
    app.dependency_overrides[character_messages.get_request_user] = lambda: principal
    app.dependency_overrides[character_messages.get_chacha_db_for_user] = lambda: db
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://test",
    ) as client:
        path = f"/api/v1/chats/{chat_id}/messages"
        params = {"include_images": include_images, "include_history_recovery_v1": True,
                  "render_placeholders": False, "scope_type": "global"}
        response = await client.get(path, params=params)
        assert response.status_code == (image_status if include_images or failure == "missing" else 500)
        assert "private" not in response.text
        wrong_scope = await client.get(path, params={**params, "scope_type": "workspace", "workspace_id": "other"})
        assert wrong_scope.status_code == 404
        principal.id = 42
        assert (await client.get(path, params=params)).status_code == 403


@pytest.mark.unit
@pytest.mark.parametrize("for_completions", [False, True])
def test_image_helper_retains_ordered_bytes_and_proven_placeholder_policy(for_completions: bool) -> None:
    """Direct reads preserve both attachments and remove only a proven placeholder."""
    import base64
    import io
    from unittest.mock import Mock

    from PIL import Image

    from tldw_Server_API.app.api.v1.utils.chat_message_images import read_messages_with_images

    output = io.BytesIO()
    Image.new("RGB", (2, 2), "red").save(output, format="PNG")
    png = output.getvalue()
    row = {"id": "image-turn", "sender": "user", "version": 1, "content": "<Image attachment x2>",
           "images": [{"image_data": memoryview(png), "image_mime_type": "image/png"},
                      {"image_data": png, "image_mime_type": "image/png"}]}
    db = Mock(spec=CharactersRAGDB)
    db.get_messages_for_conversation.return_value = [row]
    db.get_message_metadata_map.return_value = {"image-turn": {"extra": {
        "image_details": ["high", "low"], "content_placeholder_reason": "image_attachment",
    }}}
    messages, urls = read_messages_with_images(db, "owned", limit=2, for_completions=for_completions)
    assert urls == {"image-turn": ["data:image/png;base64," + base64.b64encode(png).decode("ascii")] * 2}
    assert messages[0]["content"] == ("" if for_completions else "<Image attachment x2>")
    assert messages[0]["image_details"] == ["high", "low"]


@pytest.mark.unit
@pytest.mark.parametrize("failure,expected_status", [("row_read", 503), ("budget", 413), ("corrupt", 409)])
def test_image_helper_never_returns_a_partial_page(failure: str, expected_status: int) -> None:
    """Unreadable, oversized or corrupt attachments fail the complete requested page."""
    from unittest.mock import Mock

    from fastapi import HTTPException

    from tldw_Server_API.app.api.v1.utils.chat_message_images import read_messages_with_images
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError, InputError

    db = Mock(spec=CharactersRAGDB)
    if failure == "corrupt":
        db.get_messages_for_conversation.return_value = [{"id": "broken", "image_data": b"broken",
                                                          "image_mime_type": "image/png"}]
    else:
        db.get_messages_for_conversation.side_effect = (
            InputError("too large") if failure == "budget" else CharactersRAGDBError("incomplete")
        )
    with pytest.raises(HTTPException) as error:
        read_messages_with_images(db, "owned", limit=2)
    assert error.value.status_code == expected_status


@pytest.mark.unit
@pytest.mark.parametrize("details", [None, ["high", "low"], ["auto"], ["high", "invalid"]])
def test_image_content_formatter_keeps_order_and_rejects_invalid_options(details: list[str] | None) -> None:
    """Formatting preserves text-only output and validates ordered image option lists."""
    from fastapi import HTTPException

    from tldw_Server_API.app.api.v1.utils.chat_message_images import format_message_content

    assert format_message_content("literal text", [], details) == "literal text"
    urls = ["data:image/png;base64,first", "data:image/jpeg;base64,second"]
    if details in (["auto"], ["high", "invalid"]):
        with pytest.raises(HTTPException) as error:
            format_message_content("", urls, details)
        assert error.value.status_code == 409
    else:
        parts = format_message_content("", urls, details)
        assert parts == [{"type": "image_url", "image_url": {"url": url, **({"detail": details[i]} if details else {})}}
                         for i, url in enumerate(urls)]
    assert urls == ["data:image/png;base64,first", "data:image/jpeg;base64,second"]
