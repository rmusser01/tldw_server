"""Standalone Chatbook workers own a bounded set of idle handles."""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Chatbooks.services import jobs_worker as worker


def job(owner):
    return {
        "owner_user_id": str(owner),
        "job_type": worker.OPENWEBUI_ATTACHMENT_HYDRATION_JOB_TYPE,
        "payload": {"openwebui_data_root": "sample"},
    }


@pytest.fixture
def created(monkeypatch):
    resources = []

    def create(owner):
        service = SimpleNamespace(
            owner=owner,
            db=SimpleNamespace(close_all_connections=Mock()),
            _prompts_db=SimpleNamespace(close=Mock()),
            _media_db=SimpleNamespace(close_connection=Mock()),
            _chroma_manager=SimpleNamespace(close=Mock()),
            _explainer_db=SimpleNamespace(close_all_connections=Mock()),
            run_openwebui_attachment_hydration=Mock(return_value={}),
        )
        resources.append(service)
        return service

    monkeypatch.setattr(worker, "_get_service", create)
    monkeypatch.setattr(worker, "_jobs_manager", object)
    monkeypatch.setenv("CHATBOOKS_JOBS_MAX_IDLE_SERVICES", "2")
    return resources


async def test_worker_reuses_recent_owners_and_drains_on_failure(monkeypatch, created):
    async def run(handler):
        for owner in (1, 2, 1, 3, 4, 5):
            await handler(job(owner))
            assert sum(not item.db.close_all_connections.called for item in created) <= 2
        assert len(created) == 5
        assert created[0].run_openwebui_attachment_hydration.call_count == 2
        raise RuntimeError("worker stopped")

    monkeypatch.setattr(worker, "WorkerSDK", lambda *args: SimpleNamespace(run=run))
    with pytest.raises(RuntimeError, match="worker stopped"):
        await worker.main()
    for service in created:
        service.db.close_all_connections.assert_called_once()
        service._media_db.close_connection.assert_called_once()
        service._prompts_db.close.assert_called_once()
        service._chroma_manager.close.assert_called_once()
        service._explainer_db.close_all_connections.assert_called_once()


async def test_busy_owner_survives_concurrent_use_and_eviction(monkeypatch, created):
    entered = asyncio.Event()
    release = asyncio.Event()

    async def hydrate(service, *_args):
        if service is created[0] and not entered.is_set():
            entered.set()
            await release.wait()
            service.db.close_all_connections.assert_not_called()
        return {}

    async def run(handler):
        first = asyncio.create_task(handler(job(1)))
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            for owner in (1, 2, 3, 4):
                await handler(job(owner))
            created[0].db.close_all_connections.assert_not_called()
        finally:
            release.set()
            await first

    monkeypatch.setattr(worker, "WorkerSDK", lambda *args: SimpleNamespace(run=run))
    monkeypatch.setattr(worker, "_handle_openwebui_attachment_hydration", hydrate)
    await worker.main()
    for service in created:
        service.db.close_all_connections.assert_called_once()


async def test_cancelling_direct_attempt_drains_running_thread(monkeypatch, created):
    entered = threading.Event()
    release = threading.Event()
    service = worker._get_service("1")

    def slow(**kwargs):
        entered.set()
        release.wait(timeout=5)
        return {}

    service.run_openwebui_attachment_hydration = slow
    monkeypatch.setattr(worker, "_get_service", lambda owner: service)
    task = asyncio.create_task(worker._handle_job(job(1)))
    try:
        assert await asyncio.to_thread(entered.wait, 4)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        service.db.close_all_connections.assert_not_called()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    service.db.close_all_connections.assert_called_once()


def test_service_construction_failure_releases_db(monkeypatch):
    db = SimpleNamespace(close_all_connections=Mock())
    monkeypatch.setattr(worker, "_get_db", lambda owner: db)
    monkeypatch.setattr(worker, "ChatbookService", Mock(side_effect=RuntimeError("setup failed")))
    with pytest.raises(RuntimeError, match="setup failed"):
        worker._get_service("42")
    db.close_all_connections.assert_called_once()


async def test_zero_capacity_closes_each_attempt_even_when_one_handle_fails(monkeypatch, created):
    monkeypatch.setenv("CHATBOOKS_JOBS_MAX_IDLE_SERVICES", "0")

    async def run(handler):
        for _ in range(2):
            await handler(job(1))
            created[-1].db.close_all_connections.assert_called_once()

    async def hydrate(service, *_args):
        service._media_db.close_connection.side_effect = RuntimeError("already closed")
        return {}

    monkeypatch.setattr(worker, "WorkerSDK", lambda *args: SimpleNamespace(run=run))
    monkeypatch.setattr(worker, "_handle_openwebui_attachment_hydration", hydrate)
    await worker.main()
    assert len(created) == 2


async def test_owner_mismatch_fails_before_opening_service(monkeypatch):
    called = Mock()
    monkeypatch.setattr(worker, "_get_service", called)
    with pytest.raises(worker.ChatbooksJobError, match="owner mismatch"):
        await worker._handle_job({
            "owner_user_id": "101",
            "job_type": worker.OPENWEBUI_ATTACHMENT_HYDRATION_JOB_TYPE,
            "payload": {"user_id": "202", "openwebui_data_root": "sample"},
        })
    called.assert_not_called()


async def test_real_chatbook_service_evicts_sqlite_media_backends_and_sets_scope(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
    from tldw_Server_API.app.core.DB_Management.backends import factory as backend_factory
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.DB_Management.scope_context import get_scope

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_dbs"))
    media_backends = []
    seen_scopes = []

    def real_get_service(owner: str) -> ChatbookService:
        uid = int(owner)
        db = CharactersRAGDB(db_path=str(DatabasePaths.get_chacha_db_path(uid)), client_id=owner)
        return ChatbookService(owner, db, user_id_int=uid)

    async def touch_stores(service: ChatbookService, *_args):
        seen_scopes.append((get_scope().user_id, get_scope().is_admin))
        media_db = service._get_media_db()
        media_backends.append(media_db.backend)
        return {}

    monkeypatch.setattr(worker, "_get_service", real_get_service)
    monkeypatch.setattr(worker, "_handle_openwebui_attachment_hydration", touch_stores)
    services = worker._WorkerServices(1)
    try:
        for owner in (301, 302, 303):
            await worker._handle_job(job(owner), services=services)
        assert seen_scopes == [(301, False), (302, False), (303, False)]
        with backend_factory._sqlite_registry_lock:
            registered = set(backend_factory._sqlite_backend_registry.values())
        assert media_backends[0] not in registered
        assert media_backends[1] not in registered
        assert media_backends[2] in registered
    finally:
        await services.aclose()
    with backend_factory._sqlite_registry_lock:
        registered_after = set(backend_factory._sqlite_backend_registry.values())
    assert media_backends[2] not in registered_after
