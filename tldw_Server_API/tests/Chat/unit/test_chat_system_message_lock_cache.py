import asyncio
import threading

import pytest

from tldw_Server_API.app.api.v1.endpoints import chat as chat_endpoint
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


def _system_lock_keys_for_loop(loop: asyncio.AbstractEventLoop) -> set[str]:
    with chat_endpoint._system_message_guard:
        per_loop = chat_endpoint._system_message_locks.get(loop)
        if not per_loop:
            return set()
        return set(per_loop.keys())


@pytest.mark.asyncio
async def test_system_message_lock_cache_entry_released_after_persist():
    class _FakeDB:
        def has_system_message_for_conversation(self, _conversation_id: str) -> bool:
            return False

        def get_conversation_by_id(self, _conversation_id: str) -> dict[str, str]:
            return {"created_at": "2026-01-01T00:00:00Z"}

    async def _save_message(_db, _conversation_id: str, _payload: dict, use_transaction: bool = True):
        assert use_transaction is True
        return "msg-1"

    loop = asyncio.get_running_loop()
    baseline = _system_lock_keys_for_loop(loop)

    result = await chat_endpoint._persist_system_message_if_needed(
        db=_FakeDB(),
        conversation_id="conv-lock-release-1",
        system_message="System prompt",
        save_message_fn=_save_message,
        loop=loop,
    )

    assert result == "msg-1"
    assert _system_lock_keys_for_loop(loop) == baseline


@pytest.mark.asyncio
async def test_system_message_lock_cache_entry_released_when_save_fails():
    class _FakeDB:
        def has_system_message_for_conversation(self, _conversation_id: str) -> bool:
            return False

        def get_conversation_by_id(self, _conversation_id: str) -> dict[str, str]:
            return {"created_at": "2026-01-01T00:00:00Z"}

    async def _failing_save(_db, _conversation_id: str, _payload: dict, use_transaction: bool = True):
        assert use_transaction is True
        raise RuntimeError("save failed")

    loop = asyncio.get_running_loop()
    baseline = _system_lock_keys_for_loop(loop)

    result = await chat_endpoint._persist_system_message_if_needed(
        db=_FakeDB(),
        conversation_id="conv-lock-release-2",
        system_message="System prompt",
        save_message_fn=_failing_save,
        loop=loop,
    )

    assert result is None
    assert _system_lock_keys_for_loop(loop) == baseline


@pytest.fixture
def chat_database(tmp_path):
    """Use the real conversation transaction and presence check for the retry."""
    db = CharactersRAGDB(tmp_path / "cancelled.db", client_id="client")
    try:
        yield db
    finally:
        db.close_all_connections()


@pytest.mark.asyncio
async def test_cancelled_system_message_save_holds_lock_until_write_finishes(chat_database, monkeypatch):
    """A retry must see the first transaction even when its waiter was cancelled."""
    loop = asyncio.get_running_loop()
    baseline = _system_lock_keys_for_loop(loop)
    db = chat_database
    conversation_id = db.add_conversation({"title": "Cancelled save"})
    writing = asyncio.Event()
    finish = threading.Event()
    save = db.add_message

    def add_message(payload):
        loop.call_soon_threadsafe(writing.set)
        if not finish.wait(timeout=5):
            raise RuntimeError("write barrier timed out")
        return save(payload)

    monkeypatch.setattr(db, "add_message", add_message)

    def persist():
        return chat_endpoint._persist_system_message_if_needed(
            db=db,
            conversation_id=conversation_id,
            system_message="System prompt",
            save_message_fn=chat_endpoint._save_message_turn_to_db,
            loop=loop,
        )

    first = asyncio.create_task(persist())
    try:
        await asyncio.wait_for(writing.wait(), timeout=5)
        first.cancel()
        retry = asyncio.create_task(persist())
        # Both requests run to their next suspension before the writer is released.
        await asyncio.sleep(0)
        lock_held = not first.done() and conversation_id in _system_lock_keys_for_loop(loop)
    finally:
        finish.set()

    with pytest.raises(asyncio.CancelledError):
        await first
    assert await retry is None
    assert lock_held
    assert [row["content"] for row in db.get_messages_for_conversation(conversation_id)] == ["System prompt"]
    assert _system_lock_keys_for_loop(loop) == baseline
