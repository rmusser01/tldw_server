"""ASGI coverage for ACP trigger persistence with and without an admin session store."""

import asyncio
import secrets
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import acp_triggers
from tldw_Server_API.app.core.Agent_Client_Protocol.triggers import TriggerSecretManager
from tldw_Server_API.app.core.DB_Management.ACP_Sessions_DB import ACPSessionsDB
from tldw_Server_API.app.services import admin_acp_sessions_service as sessions

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]
ROOT = "/acp/triggers"


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    """Mount the production router with a temporary database and a request user."""
    monkeypatch.setattr(sessions, "_store", None)
    monkeypatch.setenv("ACP_SESSIONS_DB_PATH", str(tmp_path / "triggers.db"))
    monkeypatch.setenv("ACP_TRIGGER_ENCRYPTION_KEY", TriggerSecretManager.generate_key())
    api = FastAPI()
    api.include_router(acp_triggers.router)
    api.dependency_overrides[acp_triggers.get_request_user] = lambda: SimpleNamespace(id=27)
    return api


async def test_crud_shares_one_schema_upgrade_and_keeps_user_scope(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    upgrades = []
    upgrade = ACPSessionsDB._upgrade_schema

    def track_upgrade(conn):
        upgrades.append(threading.get_ident())
        upgrade(conn)

    monkeypatch.setattr(ACPSessionsDB, "_upgrade_schema", staticmethod(track_upgrade))
    value = secrets.token_hex()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        created = await client.post(ROOT, json={"name": "news", "secret": value})
        assert created.status_code == 201
        resource = f"{ROOT}/{created.json()['id']}"
        assert created.json()["owner_user_id"] == 27
        listed = await client.get(ROOT)
        assert listed.json() == [created.json()]
        detail = await client.get(resource)
        assert detail.json() == created.json()
        updated = await client.put(resource, json={"enabled": False, "secret": value})
        assert updated.json()["enabled"] is False
        for response in (created, listed, detail, updated):
            assert value not in response.text
            assert "secret" not in response.text
        app.dependency_overrides[acp_triggers.get_request_user] = lambda: SimpleNamespace(id=44)
        assert (await client.get(ROOT)).json() == []
        assert (await client.get(resource)).status_code == 403
        assert (await client.put(resource, json={"enabled": True})).status_code == 403
        assert (await client.delete(resource)).status_code == 403
        app.dependency_overrides[acp_triggers.get_request_user] = lambda: SimpleNamespace(id=27)
        assert (await client.get(resource)).json()["enabled"] is False
        assert (await client.delete(resource)).json() == {"status": "deleted", "id": created.json()["id"]}
        assert (await client.get(resource)).status_code == 404
        monkeypatch.delenv("ACP_TRIGGER_ENCRYPTION_KEY")
        missing = await client.get(ROOT)
        assert missing.status_code == 503
        assert missing.json() == {"detail": "Webhook trigger encryption not configured"}
    assert len(upgrades) == 1
    assert threading.get_ident() not in upgrades


async def test_slow_concurrent_cold_read_and_write_yield_to_loop(app: FastAPI, monkeypatch: pytest.MonkeyPatch) -> None:
    """Both calls must reach storage before the event loop releases either one."""
    loop = asyncio.get_running_loop()
    entered = asyncio.Queue()
    release = threading.Event()
    stores = []

    def pause(operation):
        def wrapper(db, *args, **kwargs):
            stores.append(db)
            loop.call_soon_threadsafe(entered.put_nowait, threading.get_ident())
            if not release.wait(3):
                pytest.fail("Trigger storage blocked the event loop")
            return operation(db, *args, **kwargs)

        return wrapper

    for method in ("list_webhook_triggers", "create_webhook_trigger"):
        monkeypatch.setattr(ACPSessionsDB, method, pause(getattr(ACPSessionsDB, method)))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        read = asyncio.create_task(client.get(ROOT))
        write = asyncio.create_task(client.post(ROOT, json={"name": "news", "secret": secrets.token_hex()}))
        try:
            workers = [await asyncio.wait_for(entered.get(), 5) for _ in range(2)]
        finally:
            release.set()
            results = await asyncio.gather(read, write)
    assert [r.status_code for r in results] == [200, 201]
    assert threading.get_ident() not in workers
    assert stores[0] is stores[1]


async def test_string_user_id_and_db_path_rotation_and_store_reuse(
    app: FastAPI, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """String user IDs, DB path changes, webhook lookup, and admin store reuse all stay consistent."""
    value = secrets.token_hex()
    app.dependency_overrides[acp_triggers.get_request_user] = lambda: SimpleNamespace(id="27")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        created = await client.post(ROOT, json={"name": "string-owner", "secret": value})
        assert created.status_code == 201
        trigger_id = created.json()["id"]
        resource = f"{ROOT}/{trigger_id}"
        assert (await client.get(resource)).status_code == 200
        assert (await client.put(resource, json={"enabled": False})).status_code == 200
        # Inbound webhook uses the same app-scoped DB wrapper.
        first_db = app.state.acp_trigger_db
        disabled_hook = await client.post(f"{ROOT}/webhook/{trigger_id}", content=b"{}")
        assert disabled_hook.status_code == 400
        assert app.state.acp_trigger_db is first_db
        assert (await client.delete(resource)).status_code == 200

        # Non-numeric user IDs are rejected cleanly instead of raising 500.
        app.dependency_overrides[acp_triggers.get_request_user] = lambda: SimpleNamespace(id="not-a-number")
        assert (await client.get(ROOT)).status_code == 403

        # Changing ACP_SESSIONS_DB_PATH refreshes the cached wrapper on the same app.
        app.dependency_overrides[acp_triggers.get_request_user] = lambda: SimpleNamespace(id=27)
        second_path = str(tmp_path / "triggers_second.db")
        monkeypatch.setenv("ACP_SESSIONS_DB_PATH", second_path)
        assert (await client.get(ROOT)).status_code == 200
        assert app.state.acp_trigger_db is not first_db
        assert app.state.acp_trigger_db.db_path == str(Path(second_path).resolve())

        # When an admin session store exists, triggers reuse its DB and drop the standalone cache.
        shared_db = ACPSessionsDB(str(tmp_path / "admin_shared.db"))
        monkeypatch.setattr(sessions, "_store", SimpleNamespace(get_db=lambda: shared_db))
        from_store = await client.post(ROOT, json={"name": "store-backed", "secret": value})
        assert from_store.status_code == 201
        assert not hasattr(app.state, "acp_trigger_db")
        assert shared_db.get_webhook_trigger(from_store.json()["id"]) is not None
