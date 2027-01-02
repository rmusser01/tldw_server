"""Conversation administration should keep both the HTTP operation and loop alive."""

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.API_Deps import ChaCha_Notes_DB_Deps
from tldw_Server_API.app.api.v1.endpoints import chat
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import (
    ChaChaOperationMiddleware,
    current_operation_is_open,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


async def test_conversation_routes_keep_one_worker_per_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise real SQLite checkouts, including the share owner's asynchronous lookup."""
    db = CharactersRAGDB(tmp_path / "chat.db", client_id="1")
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(chat.router, prefix="/chat")
    app.include_router(chat.conversations_alias_router, prefix="/chats")
    app.dependency_overrides[chat.get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[chat.get_request_user] = lambda: SimpleNamespace(id=1)

    loop = asyncio.get_running_loop()
    main_thread = threading.get_ident()
    owner_calls = []

    async def resolve_owner(user_id: int, client_id: str) -> CharactersRAGDB:
        assert asyncio.get_running_loop() is loop
        owner_calls.append((user_id, client_id))
        return db

    monkeypatch.setattr(ChaCha_Notes_DB_Deps, "get_chacha_db_for_user_id", resolve_owner)
    checkout = db._get_thread_connection
    threads: set[int] = set()
    beats: list[bool] = []

    def blocking_checkout() -> Any:
        """A blocked checkout can only continue after a heartbeat on the serving loop."""
        threads.add(threading.get_ident())
        assert current_operation_is_open()
        if not beats:
            beat = threading.Event()
            loop.call_soon_threadsafe(beat.set)
            beats.append(beat.wait(timeout=2))
        return checkout()

    try:
        cid = db.add_conversation({"client_id": "1", "title": "Worker test"})
        mid = db.add_message({"client_id": "1", "conversation_id": cid, "sender": "assistant", "content": "Hi"})
        monkeypatch.setattr(db, "_get_thread_connection", blocking_checkout)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:

            async def request(method: str, path: str, **kwargs: Any) -> dict[str, Any]:
                threads.clear()
                beats.clear()
                response = await client.request(method, path, **kwargs)
                assert beats == [True], f"{path} stalled the HTTP event loop"
                assert response.status_code == 200, (path, response.text)
                assert len(threads) == 1 and main_thread not in threads, (path, threads)
                return response.json()

            for prefix in ("/chat", "/chats"):
                path = f"{prefix}/conversations/{cid}"
                await request("GET", f"{prefix}/conversations")
                detail = await request("GET", path)
                updated = await request(
                    "PATCH", path, json={"version": detail["version"], "source": "api", "keywords": [prefix[1:]]}
                )
                assert updated["version"] > detail["version"]
                assert updated["keywords"] == [prefix[1:]]
                await request("GET", f"{path}/tree")

                shares = f"{path}/share-links"
                created = await request("POST", shares, json={"permission": "view"})
                await request("GET", shares)
                shared = await request("GET", f"{prefix}/shared/conversations/{created['token']}")
                assert shared["conversation_id"] == cid
                await request("DELETE", f"{shares}/{created['share_id']}")
            assert owner_calls == [(1, "1"), (1, "1")]

            await request("GET", "/chat/analytics?start_date=2026-01-01&end_date=2026-01-02")
            rag = f"/chat/messages/{mid}/rag-context"
            payload = {"message_id": mid, "rag_context": {"search_query": "test"}}
            assert (await request("POST", rag, json=payload))["success"]
            assert (await request("GET", rag))["rag_context"]["search_query"] == "test"
            await request("GET", f"/chat/conversations/{cid}/messages-with-context")
            await request("GET", f"/chat/conversations/{cid}/citations")
            missing = await client.get("/chat/conversations/does-not-exist")
            assert missing.status_code == 404
    finally:
        db.close_all_connections()


async def test_request_cancellation_drains_the_database_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancelled HTTP task cannot close the ChaCha operation while the worker uses it."""
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    resume = threading.Event()
    worker_finished = threading.Event()
    observations: list[bool] = []
    db = CharactersRAGDB(tmp_path / "analytics.db", client_id="1")

    checkout = db._get_thread_connection

    def paused_checkout() -> Any:
        if not observations:
            loop.call_soon_threadsafe(entered.set)
            if resume.wait(timeout=5):
                observations.append(current_operation_is_open())
            worker_finished.set()
        return checkout()

    monkeypatch.setattr(db, "_get_thread_connection", paused_checkout)
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(chat.router)
    app.dependency_overrides[chat.get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[chat.get_request_user] = lambda: SimpleNamespace(id=1)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            pending = asyncio.create_task(client.get("/analytics?start_date=2026-01-01&end_date=2026-01-02"))
            try:
                await asyncio.wait_for(entered.wait(), timeout=5)
                pending.cancel()
                await asyncio.sleep(0)
                assert not pending.done()
            finally:
                resume.set()
            with pytest.raises(asyncio.CancelledError):
                await pending
            assert pending.cancelled()
            assert worker_finished.is_set()
            assert observations == [True]
            assert not current_operation_is_open()
    finally:
        db.close_all_connections()
