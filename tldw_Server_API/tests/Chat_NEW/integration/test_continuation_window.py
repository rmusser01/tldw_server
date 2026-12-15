"""Exercise Chat continuation reads and ownership checks against stored messages."""

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import chat
from tldw_Server_API.app.api.v1.schemas.chat_request_schemas import ChatCompletionRequest
from tldw_Server_API.app.core.Chat import chat_service
from tldw_Server_API.app.core.Chat.chat_metrics import get_chat_metrics
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.integration


def _chain(db: CharactersRAGDB, size: int) -> tuple[str, list[str]]:
    """Store distinct image bytes on every turn, including a large discarded root."""
    card = db.add_character_card({"name": "Window", "description": "Window test"})
    conversation = db.add_conversation({"character_id": card, "title": "Window"})
    ids: list[str] = []
    for index in range(size):
        image = bytes([index]) * (65536 if index == 0 else 8)
        message = db.add_message(
            {
                "conversation_id": conversation,
                "sender": "user",
                "parent_message_id": ids[-1] if ids else None,
                "content": f"turn-{index}",
                "images": [{"data": image, "mime": "image/png"}],
            }
        )
        assert message
        ids.append(message)
    return conversation, ids


def _observe(db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch) -> list[tuple[set[str], tuple[Any, ...]]]:
    """Record selections and their bound IDs without consuming the real cursor."""
    reads: list[tuple[set[str], tuple[Any, ...]]] = []
    execute = db.execute_query

    def query(sql: str, params: Any = None, **kwargs: Any) -> Any:
        cursor = execute(sql, params, **kwargs)
        if cursor.description:
            reads.append(({column[0] for column in cursor.description}, tuple(params or ())))
        return cursor

    monkeypatch.setattr(db, "execute_query", query)
    return reads


async def _resolve(
    db: CharactersRAGDB, conversation: str, anchor: str, limit: int, order: str = "asc", mode: str = "branch"
) -> list[dict[str, Any]]:
    """Resolve a branch through the same entry point used by Chat."""
    records, _ = await chat_service._resolve_tldw_continuation_history(
        chat_db=db,
        loop=asyncio.get_running_loop(),
        conversation_id=conversation,
        from_message_id=anchor,
        mode=mode,
        history_limit=limit,
        history_order=order,
    )
    return records


async def test_window_reads_only_selected_turns(chacha_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch) -> None:
    conversation, ids = _chain(chacha_db, 100)
    reads = _observe(chacha_db, monkeypatch)
    for limit, order, expected in [(2, "asc", [98, 99]), (2, "desc", [99, 98]), (0, "asc", [])]:
        reads.clear()
        records = await _resolve(chacha_db, conversation, ids[-1], limit, order, "append")
        assert [row["content"] for row in records] == [f"turn-{i}" for i in expected]
        assert [row["images"][0]["image_data"] for row in records] == [bytes([i]) * 8 for i in expected]
        assert len(reads) <= (4 if limit else 2)
        bodies = [params for columns, params in reads if "content" in columns]
        images = [params for columns, params in reads if "image_data" in columns and "message_id" in columns]
        assert len(bodies) == len(images) == int(bool(limit))
        for params in bodies + images:
            assert set(params).intersection(ids) == {ids[i] for i in expected}


async def test_zero_window_in_chat_context(
    populated_chacha_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    conversation, ids = _chain(populated_chacha_db, 8)
    reads = _observe(populated_chacha_db, monkeypatch)
    await chat_service.build_context_and_messages(
        chat_db=populated_chacha_db,
        request_data=ChatCompletionRequest(
            model="gpt-3.5-turbo",
            conversation_id=conversation,
            save_to_db=False,
            messages=[{"role": "user", "content": "continue"}],
            tldw_continuation={"from_message_id": ids[-1], "mode": "branch"},
        ).model_copy(update={"history_message_limit": 0}),
        loop=asyncio.get_running_loop(),
        metrics=get_chat_metrics(),
        default_save_to_db=False,
        final_conversation_id=conversation,
        save_message_fn=chat._save_message_turn_to_db,
    )
    assert not [cols for cols, params in reads if set(params).intersection(ids) and cols & {"image_data", "content"}]


@pytest.mark.parametrize("foreign", [False, True])
async def test_invalid_link_outside_window(chacha_db: CharactersRAGDB, foreign: bool) -> None:
    conversation, ids = _chain(chacha_db, 5)
    other = chacha_db.add_conversation(
        {"title": "Other", "character_id": chacha_db.get_character_card_by_name("Window")["id"]}
    )
    target = (
        chacha_db.add_message({"conversation_id": other, "sender": "user", "content": "outside"}) if foreign else ids[1]
    )
    chacha_db.execute_query("UPDATE messages SET parent_message_id = ? WHERE id = ?", (target, ids[0]), commit=True)
    for limit in (0, 2):
        with pytest.raises(HTTPException) as error:
            await _resolve(chacha_db, conversation, ids[-1], limit)
        assert error.value.status_code == 409
        assert ("crossed" if foreign else "cycle") in error.value.detail


async def test_deleted_parent_stops_walk_and_deleted_anchor_is_missing(chacha_db: CharactersRAGDB) -> None:
    conversation, ids = _chain(chacha_db, 3)
    assert [row["id"] for row in await _resolve(chacha_db, conversation, ids[0], 2)] == [ids[0]]
    assert chacha_db.soft_delete_message(ids[1], 1)
    assert [row["id"] for row in await _resolve(chacha_db, conversation, ids[-1], 5)] == [ids[-1]]
    with pytest.raises(HTTPException) as error:
        await _resolve(chacha_db, conversation, ids[1], 0)
    assert error.value.status_code == 404
    with pytest.raises(HTTPException) as error:
        await _resolve(chacha_db, conversation, ids[0], 0, mode="append")
    assert error.value.status_code == 409


async def test_rag_routes_only_read_ownership_and_snippets_keep_content(
    chacha_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, ids = _chain(chacha_db, 1)
    user = SimpleNamespace(id=1)
    kwargs = {"message_id": ids[0], "db": chacha_db, "current_user": user, "scope_type": "global", "workspace_id": None}
    write = chat.RagContextPersistRequest(message_id=ids[0], rag_context=chat.RagContext(search_query="stored"))
    reads = _observe(chacha_db, monkeypatch)
    await chat.persist_rag_context(request_body=write, **kwargs)
    data = await chat.get_rag_context(**kwargs)
    assert data["rag_context"]["search_query"] == "stored"
    assert all("image_data" not in cols for cols, _ in reads)
    assert chat._verify_message_ownership(chacha_db, ids[0], user)["content"] == "turn-0"
    denials: list[tuple[dict[str, Any], int]] = [
        ({"scope_type": "workspace", "workspace_id": "other"}, 404),
        ({"current_user": SimpleNamespace(id=2)}, 403),
        ({"message_id": "missing"}, 404),
    ]
    for overrides, code in denials:
        with pytest.raises(HTTPException) as error:
            await chat.get_rag_context(**(kwargs | overrides))
        assert error.value.status_code == code
        with pytest.raises(HTTPException) as error:
            await chat.persist_rag_context(request_body=write, **(kwargs | overrides))
        assert error.value.status_code == code


async def test_postgres_selected_ancestry(pg_database_config: Any) -> None:
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = CharactersRAGDB(":memory:", client_id="1", owner_user_id="1", backend=backend)
    try:
        conversation, ids = _chain(db, 5)
        records = await _resolve(db, conversation, ids[-1], 2)
        assert [row["id"] for row in records] == ids[-2:]
        assert records[0]["images"][0]["image_data"] == bytes([3]) * 8
        assert await _resolve(db, conversation, ids[-1], 0, mode="append") == []
    finally:
        db.close_all_connections()
        backend.get_pool().close_all()


def test_mounted_rag_context_does_not_read_attachments(
    test_client: Any,
    auth_headers: dict[str, str],
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both mounted methods honor owner scope and reject deleted messages."""
    _, ids = _chain(chacha_db, 1)
    monkeypatch.setitem(test_client.app.dependency_overrides, chat.get_chacha_db_for_user, lambda: chacha_db)
    reads = _observe(chacha_db, monkeypatch)
    path = f"/api/v1/chat/messages/{ids[0]}/rag-context"
    body = {"message_id": ids[0], "rag_context": {"search_query": "stored"}}
    assert test_client.post(path, headers=auth_headers, json=body).status_code == 200
    assert test_client.get(path, headers=auth_headers).json()["rag_context"]["search_query"] == "stored"
    assert all("image_data" not in cols for cols, _ in reads)
    assert chacha_db.soft_delete_message(ids[0], 1)
    assert test_client.get(path, headers=auth_headers).status_code == 404
    assert test_client.post(path, headers=auth_headers, json=body).status_code == 404
