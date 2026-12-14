"""Initial prompt writes are idempotent across workers sharing a chat database."""

import asyncio
import sqlite3
from datetime import datetime, timezone
from threading import Barrier, Event

import pytest

from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint
from tldw_Server_API.app.core.Chat.sync_outbox_arming import SyncOutboxArming, current_sync_outbox_arming
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError, ConflictError

OWNER = "121"


@pytest.fixture(params=["sqlite", "postgres"])
def workers(tmp_path, request):
    config = request.getfixturevalue("pg_database_config") if request.param == "postgres" else None
    databases = []
    backends = []
    try:
        for _ in range(2):
            backend = DatabaseBackendFactory.create_backend(config) if config else None
            if backend is not None:
                backends.append(backend)
            databases.append(CharactersRAGDB(tmp_path / "shared.db", client_id=OWNER, backend=backend))
        chat = databases[0].add_conversation({"title": "Shared chat"})
        yield *databases, chat
    finally:
        for db in databases:
            db.close_all_connections()
        for backend in backends:
            backend.get_pool().close_all()


async def _attempt(db, chat, save=chat_endpoint._save_message_turn_to_db):
    return await chat_endpoint._persist_system_message_if_needed(
        db=db,
        conversation_id=chat,
        system_message="System prompt",
        save_message_fn=save,
        loop=asyncio.get_running_loop(),
    )


def _utc(value):
    stamp = value if isinstance(value, datetime) else datetime.fromisoformat(value)
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)


@pytest.mark.asyncio
async def test_system_message_insert_is_serialized(workers):
    first, _, chat = workers
    results = await asyncio.gather(_attempt(first, chat), _attempt(first, chat))
    assert results.count(None) == 1
    assert len(first.get_messages_for_conversation(chat)) == 1


@pytest.mark.asyncio
async def test_initial_turn_uses_one_transaction_across_event_loops(workers):
    first, second, chat = workers
    created = first.get_conversation_by_id(chat)["created_at"]
    ready = Barrier(2, timeout=10)

    async def simultaneous_save(*args, **kwargs):
        # Both independent workers have prepared their prompts before either can write.
        await asyncio.to_thread(ready.wait)
        return await chat_endpoint._save_message_turn_to_db(*args, **kwargs)

    token = current_sync_outbox_arming.set(SyncOutboxArming(OWNER))
    try:
        results = await asyncio.gather(
            *(asyncio.to_thread(asyncio.run, _attempt(db, chat, simultaneous_save)) for db in (first, second))
        )
    finally:
        current_sync_outbox_arming.reset(token)
    (saved,) = first.get_messages_for_conversation(chat)
    assert saved["id"] in results and results.count(None) == 1
    assert _utc(saved["timestamp"]) == _utc(created)
    assert first.get_message_metadata(saved["id"])["extra"]["sender_role"] == "system"
    assert [row["object_id"] for row in first.sync_outbox.list_pending(OWNER, 10)] == [saved["id"]]
    assert await _attempt(second, chat) is None
    assert len(first.get_messages_for_conversation(chat)) == 1


@pytest.mark.asyncio
async def test_cancelled_write_drains_before_releasing_the_caller(workers, monkeypatch):
    first, second, chat = workers
    entered = Event()
    release = Event()
    add = first.add_message

    def paused_add(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=10)
        return add(*args, **kwargs)

    monkeypatch.setattr(first, "add_message", paused_add)
    task = asyncio.create_task(_attempt(first, chat))
    try:
        assert await asyncio.to_thread(entered.wait, 8)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert await asyncio.to_thread(asyncio.run, _attempt(second, chat)) is None
    assert len(second.get_messages_for_conversation(chat)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [CharactersRAGDBError, sqlite3.OperationalError])
async def test_failed_presence_read_never_means_absent(workers, monkeypatch, error):
    first, _, chat = workers

    def fail(*args, **kwargs):
        raise error("read failed")

    monkeypatch.setattr(first.message_store, "has_system_message_for_conversation", fail)
    assert await _attempt(first, chat) is None
    assert first.get_messages_for_conversation(chat) == []


@pytest.mark.asyncio
async def test_explicit_system_turns_remain_independent(workers):
    first, second, chat = workers
    for text in ("First", "Second"):
        assert await chat_endpoint._save_message_turn_to_db(
            first, chat, {"role": "system", "content": text}, use_transaction=True
        )
    assert await _attempt(second, chat) is None
    assert [row["content"] for row in second.get_messages_for_conversation(chat)] == ["First", "Second"]


@pytest.mark.asyncio
async def test_initial_row_and_sync_publication_roll_back_together(workers, monkeypatch):
    first, second, chat = workers

    def failed_enqueue(*args, **kwargs):
        raise CharactersRAGDBError("Sync outbox write failed")

    monkeypatch.setattr(first.sync_outbox, "enqueue", failed_enqueue)
    token = current_sync_outbox_arming.set(SyncOutboxArming(OWNER))
    try:
        assert await _attempt(first, chat) is None
        assert second.get_messages_for_conversation(chat) == []
        retry_id = await _attempt(second, chat)
        assert retry_id
        assert [row["object_id"] for row in second.sync_outbox.list_pending(OWNER, 10)] == [retry_id]
    finally:
        current_sync_outbox_arming.reset(token)


@pytest.mark.asyncio
async def test_cancelled_queued_initial_prompt_leaves_chat_empty(workers, monkeypatch):
    """An executor slot opening after cancellation must not start a transaction."""
    first, second, chat = workers
    loop = asyncio.get_running_loop()
    queued = loop.create_future()
    completed = loop.create_future()

    def submit(executor, operation):
        queued.set_result(operation)
        return completed

    with monkeypatch.context() as scope:
        scope.setattr(loop, "run_in_executor", submit)
        pending = asyncio.create_task(_attempt(first, chat))
        operation = await asyncio.wait_for(queued, timeout=5)
        pending.cancel()
        await asyncio.sleep(0)
        if not completed.cancelled():
            completed.set_result(operation())
        with pytest.raises(asyncio.CancelledError):
            await pending
    assert second.get_messages_for_conversation(chat) == []
    assert await _attempt(second, chat)


@pytest.mark.asyncio
async def test_cancelled_initial_prompt_stops_before_conflict_retry(workers, monkeypatch):
    first, second, chat = workers
    blocked = Event()
    release = Event()
    attempts = []

    def conflict(*args, **kwargs):
        attempts.append("write")
        blocked.set()
        assert release.wait(timeout=5)
        raise ConflictError("retry")

    monkeypatch.setattr(first, "add_message", conflict)
    pending = asyncio.create_task(_attempt(first, chat))
    try:
        assert await asyncio.to_thread(blocked.wait, 4)
        pending.cancel()
        await asyncio.sleep(0)
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
    assert attempts == ["write"]
    assert await _attempt(second, chat)
