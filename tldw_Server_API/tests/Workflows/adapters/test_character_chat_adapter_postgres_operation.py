"""A workflow's character_chat step owns its ChaCha checkouts on PostgreSQL (TASK-13861).

A voice command runs a SYNC workflow inside its own operation. The engine's detached
tasks (a human step's timeout, the orphan reaper's continue_run) inherit that operation,
and run character_chat steps after it has closed.
"""

import asyncio
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Character_Chat import chacha_db_provider
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Workflows.adapters.integration import messaging
from tldw_Server_API.tests.helpers.gateway_routing import route_gateway_adapters

pytestmark = pytest.mark.integration


@pytest.fixture
def pg_character_chat_owner(pg_database_config, tmp_path, monkeypatch):
    pg_database_config.pool_size = 1
    pg_database_config.max_overflow = 0
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))

    @chacha_operation(independent=True)
    def open_test_owner(user_id, client_id):
        return CharactersRAGDB(
            tmp_path / "workflow.db",
            client_id=client_id,
            owner_user_id=str(user_id),
            backend=backend,
        )

    monkeypatch.setattr(chacha_db_provider, "create_and_prepare_chacha_db", open_test_owner)
    monkeypatch.setattr(messaging, "is_test_mode", lambda: False)
    # The fixture already seeds its character. Only observe checkouts attributable to workflow actions.
    monkeypatch.setattr(chacha_db_provider, "_schedule_default_character_ensure", lambda *args: None)

    pool = backend.get_pool()
    acquire, release = pool.get_connection, pool.return_connection
    active = set()

    def counted_acquire():
        conn = acquire()
        active.add(id(conn))
        return conn

    def counted_release(conn):
        release(conn)
        active.remove(id(conn))

    def track_checkouts():
        monkeypatch.setattr(pool, "get_connection", counted_acquire)
        monkeypatch.setattr(pool, "return_connection", counted_release)

    try:
        yield SimpleNamespace(active=active, track_checkouts=track_checkouts)
    finally:
        pool.close_all()


async def test_character_chat_in_a_task_that_outlived_its_creators_operation(pg_character_chat_owner, monkeypatch):
    db = await chacha_db_provider.get_chacha_db_for_owner(1)
    with chacha_operation(independent=True):
        character_id = db.add_character_card({"name": "Ada", "first_message": "Hello."})
    pg_character_chat_owner.track_checkouts()

    async def reply(request, **kwargs):
        assert not pg_character_chat_owner.active
        return {"choices": [{"message": {"content": "Here."}}]}

    route_gateway_adapters(monkeypatch, lambda provider: SimpleNamespace(async_chat_is_native=True, achat=reply))

    async def steps(gate):
        await gate.wait()  # e.g. a human step's timeout, or a reaped orphan's continue_run
        started = await messaging.run_character_chat_adapter(
            {"action": "start", "character_id": character_id}, {"user_id": "1"}
        )
        loaded = await messaging.run_character_chat_adapter(
            {"action": "load", "conversation_id": started.get("conversation_id")}, {"user_id": "1"}
        )
        missing = await messaging.run_character_chat_adapter(
            {"action": "load", "conversation_id": "no-such-conversation"}, {"user_id": "1"}
        )
        result = await messaging.run_character_chat_adapter(
            {"action": "message", "conversation_id": started["conversation_id"], "provider": "local-llm",
             "message": "Where?"}, {"user_id": "1"}
        )
        assert result.get("response") == "Here.", result
        with chacha_operation(independent=True), db.transaction() as conn:
            check = db.conversation_store.lock_owned_global_conversation
            assert check(started["conversation_id"], "1", conn=conn)
            assert not check(started["conversation_id"], "888", conn=conn)
        assert not pg_character_chat_owner.active
        return started, loaded, missing

    gate = asyncio.Event()
    with chacha_operation(independent=True):  # the voice command's operation
        task = asyncio.create_task(steps(gate))
    gate.set()  # the command has returned, and its operation is closed
    started, loaded, missing = await task

    assert started.get("character_name") == "Ada", started
    assert (loaded.get("conversation_id"), loaded.get("character_name")) == (started["conversation_id"], "Ada"), loaded
    assert missing.get("error") == "conversation_not_found", missing
