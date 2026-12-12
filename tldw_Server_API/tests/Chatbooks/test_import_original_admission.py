"""Original chat admission at the Chatbook HTTP and Jobs boundaries."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
import threading
from contextlib import closing, contextmanager
from functools import partial
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio
from fastapi import BackgroundTasks, FastAPI

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal, get_request_user
from tldw_Server_API.app.api.v1.API_Deps.jobs_deps import get_job_manager
from tldw_Server_API.app.api.v1.endpoints import chatbooks
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.Character_Chat import chacha_db_provider as provider
from tldw_Server_API.app.core.Chat import native_chat_erasure
from tldw_Server_API.app.core.Chat.native_chat_erasure import ensure_chat_erasure_binding, resolve_chat_erasure_outcome
from tldw_Server_API.app.core.Chatbooks import hydration_media_storage, openwebui_hydration
from tldw_Server_API.app.core.Chatbooks.chatbook_models import ConflictResolution, ImportJob, ImportStatus
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.Chatbooks.openwebui_hydration_jobs import (
    OPENWEBUI_ATTACHMENT_HYDRATION_JOB_TYPE,
)
from tldw_Server_API.app.core.Chatbooks.services import jobs_worker
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.chacha import native_import_residuals
from tldw_Server_API.app.core.DB_Management.chacha.native_import_residuals import (
    redact_import_chat_payloads,
    verify_import_chat_payloads_erased,
)
from tldw_Server_API.app.core.DB_Management.chacha.runtime import ChaChaRuntimeManager
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError
from tldw_Server_API.app.core.DB_Management.content_backend import clear_cached_backend
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.api import (
    check_media_exists,
    create_media_database,
    get_document_version,
)
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
from tldw_Server_API.app.core.DB_Management.media_db.legacy_maintenance import permanently_delete_item
from tldw_Server_API.app.core.DB_Management.media_db.repositories.document_versions_repository import (
    DocumentVersionsRepository,
)
from tldw_Server_API.app.core.DB_Management.media_db.schema.backends.sqlite_helpers import (
    reset_schema_verification_cache,
)
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerLeaseLost, WorkerSDK
from tldw_Server_API.app.services import core_jobs_worker
from tldw_Server_API.tests.Chat.test_native_chat_erasure import _accepted, _configure_copy_stores, _drive_to
from tldw_Server_API.tests.Chatbooks.test_openwebui_hydration_service import (
    PDF_BYTES,
    PNG_BYTES,
    _patch_allowed_roots,
    _write_openwebui_hydration_db,
)
from tldw_Server_API.tests.DB_Management.test_native_erasure_epochs import (
    persisted_receipt,
    qualify,
)
from tldw_Server_API.tests.DB_Management.test_native_erasure_epochs import (
    sqlite_receipt_setup as sqlite_receipt_setup,
)
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

pytestmark = pytest.mark.integration


@pytest.fixture
def jobs_manager(tmp_path, monkeypatch):
    path = tmp_path / "import-delivery.sqlite"
    monkeypatch.setenv("JOBS_DB_URL", f"sqlite:///{path}")
    monkeypatch.setenv("JOBS_DB_PATH", str(path))
    return JobManager(backend="sqlite", db_path=path)


@pytest.fixture(autouse=True)
def owner_runtime(monkeypatch):
    runtime = ChaChaRuntimeManager()
    monkeypatch.setattr(provider, "get_chacha_runtime", lambda: runtime)
    try:
        yield
    finally:
        runtime.close_all()
        runtime.shutdown_executor()


@pytest_asyncio.fixture
async def postgres_import_setup(sqlite_receipt_setup, pg_database_config, monkeypatch):
    """Use the official PostgreSQL database for the configured chat store."""
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgresql")
    for key in ("host", "port", "user", "password", "database"):
        monkeypatch.setenv("TLDW_CONTENT_PG_" + key.upper(), str(getattr(pg_database_config, "pg_" + key)))
    monkeypatch.delenv("TLDW_CONTENT_PG_DSN", raising=False)
    monkeypatch.delenv("POSTGRES_TEST_DSN", raising=False)
    clear_cached_backend()
    owner = await ensure_test_user(
        sqlite_receipt_setup["pool"], "pg-chatbook-owner", "pg-chatbook-owner@example.test",
    )
    db = CharactersRAGDB(DatabasePaths.get_chacha_db_path(owner), str(owner), owner_user_id=str(owner))
    try:
        assert db.backend_type.value == "postgresql"
        db.close_connection()
        yield {"db": db, "user_id": owner}
    finally:
        db.close_all_connections()
        provider.close_all_chacha_db_instances()
        clear_cached_backend()


def _app(service, user_id, manager):
    app = FastAPI()
    app.include_router(chatbooks.router, prefix="/api/v1")
    app.dependency_overrides[get_request_user] = lambda: User(id=user_id, username="import-owner")
    app.dependency_overrides[get_auth_principal] = lambda: AuthPrincipal(
        kind="user", user_id=user_id, roles=["admin"], permissions=[]
    )
    app.dependency_overrides[get_job_manager] = lambda: manager
    app.dependency_overrides[chatbooks.get_chatbook_service] = lambda: service
    app.dependency_overrides[chatbooks.get_audit_service_for_user] = lambda: None
    return app


def _close_admission(db):
    original = db.capture_chat_write_admission()
    with db.transaction() as conn:
        closed = db.native_owners.close_admission(db.client_id, expected_epoch=original.epoch, conn=conn)
    return closed


async def _reopen_jobs(manager, authority, closed):
    """Advance the disposable Jobs catalog after stale deliveries have settled."""
    await manager.close_owner_chat_copy_fence(authority.subject, closed_epoch=closed)
    assert await manager.redact_owner_chat_payloads(authority.subject, closed_epoch=closed, limit=10) > 0
    await manager.reopen_owner_chat_copy_fence(authority.subject, closed_epoch=closed)


def _openwebui_json(chat_id):
    return json.dumps([
        {
            "id": chat_id,
            "title": "Imported chat",
            "chat": {"history": {"messages": {
                "message": {"id": "message", "role": "user", "content": "Imported chat content"},
            }}},
        },
    ])


async def _run_delivery(manager, consumer, monkeypatch):
    loop = asyncio.get_running_loop()

    def stop_after_settlement(settle, stop):
        def wrapped(*args, **kwargs):
            result = settle(*args, **kwargs)
            loop.call_soon_threadsafe(stop)
            return result

        return wrapped

    if consumer == "sdk":
        sdk = WorkerSDK(manager, WorkerConfig(domain="chatbooks", queue="default", worker_id="import-test"))

        async def stop_after_delivery(*_args):
            sdk.stop()

        with monkeypatch.context() as patch:
            patch.setattr(manager, "finalize_cancelled", stop_after_settlement(manager.finalize_cancelled, sdk.stop))
            await asyncio.wait_for(
                sdk.run(
                    handler=partial(jobs_worker._handle_job, jobs_manager=manager),
                    on_failed=stop_after_delivery, on_completed=stop_after_delivery,
                ),
                timeout=45,
            )
        return

    stop = asyncio.Event()

    with monkeypatch.context() as patch:
        patch.setattr(core_jobs_worker, "JobManager", lambda: manager)
        patch.setattr(manager, "fail_job", stop_after_settlement(manager.fail_job, stop.set))
        patch.setattr(manager, "complete_job", stop_after_settlement(manager.complete_job, stop.set))
        patch.setattr(manager, "finalize_cancelled", stop_after_settlement(manager.finalize_cancelled, stop.set))
        patch.setattr(manager, "cancel_job", stop_after_settlement(manager.cancel_job, stop.set))
        await asyncio.wait_for(core_jobs_worker.run_chatbooks_core_jobs_worker(stop), timeout=45)


@pytest.mark.parametrize("kind", ["import", OPENWEBUI_ATTACHMENT_HYDRATION_JOB_TYPE])
async def test_closed_owner_cannot_accept_http_import_or_hydration(sqlite_receipt_setup, jobs_manager, kind):
    db = sqlite_receipt_setup["db"]
    service = ChatbookService(db.client_id, db, user_id_int=sqlite_receipt_setup["user_id"])
    _close_admission(db)
    app = _app(service, sqlite_receipt_setup["user_id"], jobs_manager)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        if kind == "import":
            response = await client.post(
                "/api/v1/chatbooks/import",
                data={"source_format": "openwebui_json", "async_mode": "true"},
                files={"file": ("closed.json", _openwebui_json("closed"), "application/json")},
            )
        else:
            response = await client.post(
                "/api/v1/chatbooks/openwebui/hydration/jobs",
                json={"openwebui_data_root": "/unused", "scope": {"conversation_ids": ["closed"]}},
            )
    assert response.status_code == 409, response.text
    assert "native_owner_admission_closed" in response.text
    assert not tuple(service.temp_dir.iterdir())
    assert jobs_manager.acquire_next_job(
        domain="chatbooks", queue="default", lease_seconds=60, worker_id="closed-owner-test",
    ) is None


async def test_managed_import_fenced_after_staging_cleans_unaccepted_upload(
    sqlite_receipt_setup, jobs_manager, monkeypatch,
):
    db, owner = sqlite_receipt_setup["db"], sqlite_receipt_setup["user_id"]
    service = ChatbookService(db.client_id, db, user_id_int=owner)
    service._core_jobs = jobs_manager
    app = _app(service, owner, jobs_manager)
    accept = service.import_chatbook
    staged_paths = []

    async def close_before_acceptance(**kwargs):
        staged = Path(kwargs["file_path"])
        assert staged.is_file() and kwargs["staged_upload"] is not None
        staged_paths.append(staged)
        _close_admission(db)
        return await accept(**kwargs)

    monkeypatch.setattr(service, "import_chatbook", close_before_acceptance)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/chatbooks/import",
            data={"source_format": "openwebui_json", "async_mode": "true"},
            files={"file": ("fenced.json", _openwebui_json("fenced"), "application/json")},
        )
    assert response.status_code == 409, response.text
    assert len(staged_paths) == 1 and not staged_paths[0].exists()
    assert service.count_import_jobs() == 0


async def test_managed_import_claim_requires_the_jobs_worker(sqlite_receipt_setup, jobs_manager):
    db, owner = sqlite_receipt_setup["db"], sqlite_receipt_setup["user_id"]
    service = ChatbookService(db.client_id, db, user_id_int=owner)
    service._core_jobs = jobs_manager
    app = _app(service, owner, jobs_manager)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/chatbooks/import",
            data={"source_format": "openwebui_json", "async_mode": "true"},
            files={"file": ("leased.json", _openwebui_json("leased"), "application/json")},
        )
    assert response.status_code == 200 and response.json()["success"], response.text
    job_id = response.json()["job_id"]
    job = service._get_import_job(job_id)
    with pytest.raises(ConflictError, match="native_import_managed_delivery_requires_jobs"):
        await service._import_chatbook_async(
            job_id, job.chatbook_path, None, ConflictResolution.SKIP, False, False, False,
        )
    assert service._get_import_job(job_id).status is ImportStatus.PENDING
    assert service._resolve_import_upload_path(job.chatbook_path).is_file()


@pytest.mark.parametrize("consumer", ["sdk", "core"])
async def test_workers_refuse_legacy_import_delivery_without_touching_source(
    sqlite_receipt_setup, jobs_manager, monkeypatch, consumer,
):
    db = sqlite_receipt_setup["db"]
    db.add_character_card({"name": "Worker import"})
    service = ChatbookService(db.client_id, db, user_id_int=sqlite_receipt_setup["user_id"])
    source = service.temp_dir / "legacy.json"
    source.write_text(_openwebui_json("legacy"))
    accepted = ImportJob(
        job_id="legacy-import", user_id=db.client_id, chatbook_path="temp/legacy.json", status=ImportStatus.PENDING,
    )
    service._save_import_job(accepted)
    queued = jobs_manager.create_job(
        domain="chatbooks", queue="default", job_type="import", owner_user_id=db.client_id,
        payload={
            "action": "import", "chatbooks_job_id": accepted.job_id, "source_format": "openwebui_json",
            "file_token": accepted.chatbook_path,
        },
    )

    await _run_delivery(jobs_manager, consumer, monkeypatch)

    terminal = jobs_manager.get_job(queued["id"])
    assert terminal["status"] == "failed", terminal
    assert "native_import_namespace_reference_required" in (terminal["error_message"] or terminal["last_error"])
    assert source.read_text() == _openwebui_json("legacy")
    assert service._get_import_job(accepted.job_id).status is ImportStatus.PENDING


async def test_http_hydration_persists_scope_outside_jobs_payload(sqlite_receipt_setup, jobs_manager):
    db, owner = sqlite_receipt_setup["db"], sqlite_receipt_setup["user_id"]
    service = ChatbookService(db.client_id, db, user_id_int=owner)
    app = _app(service, owner, jobs_manager)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/chatbooks/openwebui/hydration/jobs",
            json={"openwebui_data_root": "/unused", "scope": {"import_scope_id": "scope-user-a"}},
        )
    assert response.status_code == 200, response.text
    assert response.json()["job_type"] == OPENWEBUI_ATTACHMENT_HYDRATION_JOB_TYPE
    job = jobs_manager.get_job(int(response.json()["job_id"]))
    assert set(job["payload"]) == {"chatbooks_job_id", "owner_namespace_ref"}
    accepted = service._get_import_job(job["payload"]["chatbooks_job_id"])
    assert accepted.metadata["hydration_parameters"]["scope"] == {
        "import_scope_id": "scope-user-a", "conversation_ids": [], "source_user_id": None,
    }


async def test_claimed_hydration_with_missing_source_database_is_terminal(
    sqlite_receipt_setup, jobs_manager, tmp_path, monkeypatch,
):
    db, owner = sqlite_receipt_setup["db"], sqlite_receipt_setup["user_id"]
    service = ChatbookService(db.client_id, db, user_id_int=owner)
    character = db.add_character_card({"name": "Hydration worker"})
    conversation = db.add_conversation({"character_id": character, "title": "Hydration test"})
    root = tmp_path / "openwebui"
    (root / "uploads").mkdir(parents=True)
    _patch_allowed_roots(monkeypatch, root.parent)
    original = await provider.capture_owner_chat_write_admission(owner, db)
    queued = service.enqueue_openwebui_attachment_hydration(
        jobs_manager, openwebui_data_root=str(root), scope={"conversation_ids": [conversation]},
        process_supported_files=False, authority=await provider.resolve_chat_copy_authority(original),
        request_id="missing-hydration-db",
    )

    await _run_delivery(jobs_manager, "sdk", monkeypatch)

    terminal = jobs_manager.get_job(queued["id"])
    assert terminal["status"] == "failed", terminal
    accepted = service._get_import_job(queued["payload"]["chatbooks_job_id"])
    assert accepted.status is ImportStatus.FAILED
    assert accepted.started_at is not None
    assert "webui.db" in terminal["error_message"]
    app = _app(service, owner, jobs_manager)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        public = await client.get(f"/api/v1/chatbooks/openwebui/hydration/jobs/{queued['id']}")
    assert public.status_code == 200, public.text
    assert public.json()["status"] == "failed"
    assert "webui.db" in public.json()["error"]
    assert str(root) not in public.json()["error"]


def test_import_job_response_hides_original_authority_and_erasure_marker():
    job = ImportJob(
        job_id="test", user_id="1", chatbook_path="temp/archive.chatbook", status=ImportStatus.CANCELLED,
        metadata={
            "source_filename": "archive.chatbook",
            "chat_write_admission": {"owner_namespace_id": "secret"},
            "acceptance_kind": "import",
            "import_parameters": {"file_token": "temp/archive.chatbook"},
            "chat_erasure_terminal": {"owner_namespace_id": "secret"},
            "claim_lease_id": "private-lease",
            "openwebui_media_inventory_v1": {"media_uuid": "private-media"},
        },
    )
    assert chatbooks._import_job_response(job).metadata == {"source_filename": "archive.chatbook"}


async def _exercise_import_delivery(setup, manager, consumer, monkeypatch):
    """Exercise the public upload route and the worker across owner epochs."""
    db, owner = setup["db"], setup["user_id"]
    db.add_character_card({"name": "Worker import"})
    service = ChatbookService(db.client_id, db, user_id_int=owner)
    service._core_jobs = manager
    original = await provider.capture_owner_chat_write_admission(owner, db)
    authority = await provider.resolve_chat_copy_authority(original)
    app = _app(service, owner, manager)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        async def submit(chat_id):
            response = await client.post(
                "/api/v1/chatbooks/import",
                headers={"X-Request-ID": chat_id},
                data={"source_format": "openwebui_json", "async_mode": "true"},
                files={"file": (f"{chat_id}.json", _openwebui_json(chat_id), "application/json")},
            )
            assert response.status_code == 200, response.text
            accepted_id = response.json()["job_id"]
            job = manager.get_job_or_archived_by_idempotency_key(
                idempotency_key=f"chatbooks:import:{chat_id}", domain="chatbooks", queue="default",
                job_type="import", owner_user_id=db.client_id,
            )
            assert job["payload"] == {
                "action": "import", "chatbooks_job_id": accepted_id, "owner_namespace_ref": original.owner_namespace_id,
            }
            accepted = service._get_import_job(accepted_id)
            public = await client.get(f"/api/v1/chatbooks/import/jobs/{accepted_id}")
            assert public.status_code == 200, public.text
            assert public.json()["source_filename"] == f"{chat_id}.json"
            assert {"chat_write_admission", "import_parameters"}.isdisjoint(public.json()["metadata"])
            return job["id"], accepted, service._resolve_import_upload_path(accepted.chatbook_path)

        old_job, old_accepted, old_path = await submit("held-chat")
        replay_job, replay_accepted, replay_path = await submit("held-chat")
        assert (replay_job, replay_accepted, replay_path) == (old_job, old_accepted, old_path)
        accepted_upload = old_accepted.metadata.get("managed_upload")
        if accepted_upload:
            assert list(old_path.parent.parent.iterdir()) == [old_path.parent]
        assert list(old_path.parent.iterdir()) == [old_path]
        decoy = service.temp_dir / "unlinked.json"
        decoy.write_text("keep")
        closed = _close_admission(db)
        with db.transaction() as conn:
            db.native_owners.reopen_admission(db.client_id, closed_epoch=closed, conn=conn)
        await _run_delivery(manager, consumer, monkeypatch)
        terminal = manager.get_job(old_job)
        assert terminal["status"] == "failed", terminal
        assert "native_owner_epoch_stale" in (terminal["error_message"] or terminal["last_error"])
        assert service._get_import_job(old_accepted.job_id) == old_accepted
        assert not db.get_conversation_by_source_ref("openwebui", "held-chat", client_id=db.client_id)
        assert not old_path.exists()
        assert decoy.read_text() == "keep"

        await _reopen_jobs(manager, authority, closed)
        new_job, new_accepted, new_path = await submit("fresh-chat")
        await _run_delivery(manager, consumer, monkeypatch)
        terminal = manager.get_job(new_job)
        assert terminal["status"] == "completed", terminal
        accepted = service._get_import_job(new_accepted.job_id)
        assert accepted.status is ImportStatus.COMPLETED
        assert accepted.started_at is not None
        assert db.get_conversation_by_source_ref("openwebui", "fresh-chat", client_id=db.client_id)
        assert not new_path.exists()


@pytest.mark.parametrize("consumer", ["sdk", "core"])
async def test_configured_import_rejects_stale_delivery_and_accepts_fresh(
    sqlite_receipt_setup, jobs_manager, consumer, monkeypatch,
):
    await _exercise_import_delivery(sqlite_receipt_setup, jobs_manager, consumer, monkeypatch)


@pytest.mark.parametrize("consumer", ["sdk", "core"])
async def test_postgres_import_rejects_stale_delivery_and_accepts_fresh(
    postgres_import_setup, jobs_manager, consumer, monkeypatch,
):
    await _exercise_import_delivery(postgres_import_setup, jobs_manager, consumer, monkeypatch)


@pytest.mark.parametrize("consumer", ["sdk", "core"])
async def test_hydration_claim_is_durable_and_held_work_cannot_cross_epoch(
    sqlite_receipt_setup, jobs_manager, consumer, tmp_path, monkeypatch,
):
    db, owner = sqlite_receipt_setup["db"], sqlite_receipt_setup["user_id"]
    card = db.add_character_card({"name": "Hydration worker"})
    conversation = db.add_conversation({"character_id": card, "title": "Hydration worker"})
    message = db.add_message({"conversation_id": conversation, "sender": "user", "content": "Image"})
    db.add_message_metadata(
        message,
        extra={"openwebui_import": {"source_message_id": "source-msg-a", "attachment_refs": [{"id": "file-image"}]}},
    )
    root = tmp_path / "allowed" / "openwebui"
    (root / "uploads").mkdir(parents=True)
    image = root / "uploads/file-image_image.png"
    image.write_bytes(PNG_BYTES)
    _write_openwebui_hydration_db(root)
    _patch_allowed_roots(monkeypatch, root.parent)

    service = ChatbookService(db.client_id, db, user_id_int=owner)
    original = await provider.capture_owner_chat_write_admission(owner, db)
    authority = await provider.resolve_chat_copy_authority(original)
    app = _app(service, owner, jobs_manager)
    scope = {"conversation_ids": [conversation], "source_user_id": "ow-user"}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        async def submit(key):
            response = await client.post(
                "/api/v1/chatbooks/openwebui/hydration/jobs",
                headers={"X-Request-ID": key},
                json={"openwebui_data_root": str(root), "scope": scope},
            )
            assert response.status_code == 200, response.text
            job = jobs_manager.get_job(int(response.json()["job_id"]))
            accepted = service._get_import_job(job["payload"]["chatbooks_job_id"])
            assert job["payload"] == {
                "chatbooks_job_id": accepted.job_id, "owner_namespace_ref": original.owner_namespace_id,
            }
            return job["id"], accepted.job_id

        job_id, accepted_id = await submit("held-hydration")
        started, release = threading.Event(), threading.Event()
        actual_run = ChatbookService.run_openwebui_attachment_hydration

        def hold(self, **kwargs):
            started.set()
            if not release.wait(10):
                raise TimeoutError("hydration was not released")
            return actual_run(self, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(ChatbookService, "run_openwebui_attachment_hydration", hold)
            pending = asyncio.create_task(_run_delivery(jobs_manager, consumer, patch))
            try:
                assert await asyncio.to_thread(started.wait, 10), "worker did not enter hydration"
                in_progress = service._get_import_job(accepted_id)
                assert in_progress.status is ImportStatus.IN_PROGRESS
                earlier_delivery = jobs_manager.get_job(job_id)
                assert in_progress.metadata["claim_lease_id"] == earlier_delivery["lease_id"]
                with pytest.raises(WorkerLeaseLost):
                    await jobs_worker._handle_job(earlier_delivery, jobs_manager=jobs_manager)
                closed = _close_admission(db)
                with db.transaction() as conn:
                    db.native_owners.reopen_admission(db.client_id, closed_epoch=closed, conn=conn)
            finally:
                release.set()
                await pending
        terminal = jobs_manager.get_job(job_id)
        assert terminal["status"] == "failed", terminal
        assert "native_owner_epoch_stale" in (terminal["error_message"] or terminal["last_error"])
        assert service._get_import_job(accepted_id) == in_progress
        assert not db.get_message_images(message)

        await _reopen_jobs(jobs_manager, authority, closed)
        fresh, _ = await submit("fresh-hydration")
        await _run_delivery(jobs_manager, consumer, monkeypatch)
        completed = jobs_manager.get_job(fresh)
        assert completed["status"] == "completed", completed
        assert completed["result"]["hydrated_images"] == 1
        assert len(db.get_message_images(message)) == 1
        assert image.read_bytes() == PNG_BYTES


def _assert_detached_hydration_proofs(service, accepted, closed_epoch: int, media_uuids: set[str]) -> None:
    """A blocked or retried cleanup retains acceptance and the detached copy proofs."""
    current = dict(service._get_import_job(accepted.job_id).metadata)
    prepared = current.pop(native_import_residuals.HYDRATION_MEDIA_METADATA_KEY)
    assert current == accepted.metadata
    assert prepared["closed_epoch"] == closed_epoch
    proofs = prepared["metadata_proofs"]
    assert set(proofs) == media_uuids
    inventory = accepted.metadata["openwebui_media_inventory_v1"]
    copies = inventory[native_import_residuals.HYDRATION_COPIES_KEY]["copies"]
    original_history = {copy["identities"][0]: copy["history_digest"] for copy in copies}
    for media_uuid, proof in proofs.items():
        assert proof["detached"] is True
        assert proof["history"] == original_history[media_uuid]
        assert proof["provenance"]


async def _exercise_hydration_media_inventory(
    setup, receipt_setup, manager, scenario, consumer, tmp_path, monkeypatch, *, cleanup_case=None,
):
    db, owner = setup["db"], setup["user_id"]
    if cleanup_case is not None:
        qualify(db, monkeypatch)
        _configure_copy_stores(db, monkeypatch, tmp_path)
    service = ChatbookService(db.client_id, db, user_id_int=owner)
    character = db.add_character_card({"name": "Media inventory"})
    conversation = db.add_conversation({"character_id": character, "title": "Imported attachments"})
    message = db.add_message({"conversation_id": conversation, "sender": "user", "content": "See attached."})
    image_only = scenario in {"image", "wrong_claim"}
    data_root = tmp_path / "allowed" / "openwebui"
    filename, contents = ("image.png", PNG_BYTES) if image_only else ("notes.pdf", PDF_BYTES)
    source = data_root / "uploads" / filename
    source.parent.mkdir(parents=True)
    source.write_bytes(contents)
    _patch_allowed_roots(monkeypatch, data_root.parent)
    files = [{
        "id": "file-one", "filename": filename, "path": f"uploads/{filename}", "user_id": "ow-user",
        "hash": None,
    }]
    second_conversation = None
    if cleanup_case == "metadata_two_jobs":
        second_conversation = db.add_conversation({"character_id": character, "title": "Another imported attachment"})
        second_message = db.add_message({"conversation_id": second_conversation, "sender": "user", "content": "PDF"})
        db.add_message_metadata(second_message, extra={"openwebui_import": {"source_message_id": "source-msg-b"}})
        db.upsert_conversation_settings(
            second_conversation, {"openwebui_import": {"metadata": {"row_id": "source-chat-a"}}},
        )
        source.with_name("two.pdf").write_bytes(contents + b" second")
        files.append({
            "id": "file-two", "filename": "two.pdf", "path": "uploads/two.pdf", "user_id": "ow-user", "hash": None,
        })
    _write_openwebui_hydration_db(data_root, files=files)
    retained_metadata = cleanup_case is not None and cleanup_case.startswith("metadata_")
    db.add_message_metadata(
        message,
        extra={"openwebui_import": {
            "source_message_id": "source-msg-a", "attachment_refs": [] if retained_metadata else [{"id": "file-one"}],
        }},
    )
    if retained_metadata:
        numeric_source = cleanup_case in {"metadata_embedded_numeric", "metadata_embedded_ambiguous"}
        source_chat_id = "12.5" if numeric_source else "source-chat-a"
        db.upsert_conversation_settings(conversation, {"openwebui_import": {"metadata": {"row_id": source_chat_id}}})
        with closing(sqlite3.connect(data_root / "webui.db")) as source_db, source_db:
            if numeric_source:
                source_db.execute("UPDATE chat SET id=? WHERE id='source-chat-a'", (source_chat_id,))
            source_db.execute(
                "INSERT INTO chat_file (id,chat_id,file_id,message_id,user_id) VALUES (?,?,?,?,?)",
                ("link-one", source_chat_id, "file-one", "source-msg-a", "ow-user"),
            )
            if second_conversation is not None:
                source_db.execute(
                    "INSERT INTO chat_file (id,chat_id,file_id,message_id,user_id) VALUES (?,?,?,?,?)",
                    ("link-two", "source-chat-a", "file-two", "source-msg-b", "ow-user"),
                )
    storage = tmp_path / "owned"
    monkeypatch.setenv("OPENWEBUI_HYDRATION_MEDIA_STORAGE_PATH", str(storage))
    if cleanup_case is not None:
        monkeypatch.setenv("FILE_STORAGE_PATH", str(storage))
    media_db = service._get_media_db() if not image_only else None
    url = f"openwebui://user/{owner}/file/file-one"
    if scenario == "reuse":
        media_id, _, _ = media_db.add_media_with_keywords(
            url=url, title="Independent item", content="Separate library content",
            media_type="pdf", owner_user_id=owner, visibility="personal",
        )
    elif scenario == "partial":
        def unavailable(*args, **kwargs):
            raise DatabaseError("Original registration failed")

        monkeypatch.setattr(type(media_db), "insert_media_file", unavailable)
    elif scenario == "unconfirmed":
        # PostgreSQL can roll back a failed sync write while insert returns its allocated UUID.
        monkeypatch.setattr(type(media_db), "insert_media_file", lambda *args, **kwargs: str(uuid4()))

    app = _app(service, owner, manager)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/chatbooks/openwebui/hydration/jobs",
            json={
                "openwebui_data_root": str(data_root),
                "scope": {"conversation_ids": [conversation], "source_user_id": "ow-user"},
            },
        )
        assert response.status_code == 200, response.text
        job_id = int(response.json()["job_id"])
        await _run_delivery(manager, consumer, monkeypatch)
        public = await client.get(f"/api/v1/chatbooks/openwebui/hydration/jobs/{job_id}")
        assert public.status_code == 200, public.text
        if second_conversation is not None:
            second_response = await client.post(
                "/api/v1/chatbooks/openwebui/hydration/jobs",
                json={
                    "openwebui_data_root": str(data_root),
                    "scope": {"conversation_ids": [second_conversation], "source_user_id": "ow-user"},
                },
            )
            assert second_response.status_code == 200, second_response.text
            await _run_delivery(manager, consumer, monkeypatch)
            assert manager.get_job(int(second_response.json()["job_id"]))["status"] == "completed"

    job = manager.get_job(job_id)
    assert job["status"] == "completed", job
    accepted = service._get_import_job(job["payload"]["chatbooks_job_id"])
    assert accepted.status is ImportStatus.COMPLETED
    inventory = accepted.metadata["openwebui_media_inventory_v1"]
    assert inventory["job_id"] == accepted.job_id
    assert inventory["claim_lease_id"] == accepted.metadata["claim_lease_id"]
    assert inventory["admission"] == accepted.metadata["chat_write_admission"]
    assert "openwebui_media_inventory_v1" not in public.text
    assert "openwebui_registered_media_count" not in public.text
    assert str(storage) not in json.dumps(inventory)
    assert filename not in json.dumps(inventory)
    assert inventory["unqualified"] is (scenario in {"partial", "reuse", "unconfirmed"})

    if image_only or scenario == "reuse":
        assert inventory["created"] == []
    else:
        target_id = check_media_exists(media_db, url=url)
        media = media_db.get_media_by_id(target_id)
        initial = get_document_version(media_db, target_id, version_number=1, include_content=False)
        original = media_db.get_media_file(target_id)
        assert inventory["created"] == [{
            "media_uuid": media["uuid"],
            "initial_version_uuid": initial["uuid"],
            "original_file_uuid": original["uuid"] if original is not None else None,
        }]
        if scenario == "fresh":
            assert (storage / original["storage_path"]).read_bytes() == contents
        else:
            assert original is None

    if scenario == "reuse":
        assert media_db.get_media_by_id(media_id)["content"] == "Separate library content"
    if retained_metadata and cleanup_case.startswith("metadata_embedded"):
        await _exercise_embedded_hydration_metadata(
            setup, service, accepted, target_id, source, storage, cleanup_case, monkeypatch,
        )
        return
    if retained_metadata and cleanup_case.startswith("metadata_evolved"):
        await _exercise_evolved_hydration_metadata(
            setup, service, accepted, target_id, source, storage, cleanup_case, monkeypatch,
        )
        return
    if retained_metadata:
        await _exercise_retained_metadata_cleanup(
            setup, service, accepted, target_id, source, storage, cleanup_case, monkeypatch,
        )
        return
    if cleanup_case is not None:
        unrelated_id, unrelated_uuid, _ = media_db.add_media_with_keywords(
            url="https://example.test/independent", title="Retained media", content="Independent library",
            media_type="pdf", owner_user_id=owner, visibility="personal",
        )
        file_path = storage / original["storage_path"]
        file_before = file_path.stat()
        ids = {media["uuid"], initial["uuid"], original["uuid"]}
        assert ids <= {entry["entity_uuid"] for entry in media_db.get_sync_log_entries()}
        if cleanup_case == "cold_reopen":
            media_db.close_connection()
            reset_schema_verification_cache()
            media_db = create_media_database(db.client_id, db_path=str(DatabasePaths.get_media_db_path(owner)))
        if cleanup_case == "changed_live":
            media_db.mark_embeddings_error(target_id, "Fixture has unresolved embedding work.")
        else:
            assert media_db.mark_as_trash(target_id)
            assert permanently_delete_item(media_db, target_id, trash_only=True)
            assert file_path.is_file()
        if cleanup_case in {
            "shared", "shared_superseded", "shared_reader_root", "symlink",
            "catalog_view", "catalog_recreated", "other_owner", "unicode_owner",
        }:
            retained_path = original["storage_path"]
            if cleanup_case == "symlink":
                alias = storage / db.client_id / "media" / str(unrelated_id) / "retained.pdf"
                alias.parent.mkdir()
                alias.symlink_to(file_path)
                retained_path = str(alias.relative_to(storage))
            if cleanup_case in {"other_owner", "unicode_owner"}:
                other = "٢" if cleanup_case == "unicode_owner" else str(owner + 1)
                other_db = create_media_database(other, db_path=str(DatabasePaths.get_media_db_path(other)))
                other_id, _, _ = other_db.add_media_with_keywords(
                    url="https://example.test/second-owner", title="Other owner", content="Retained",
                    media_type="pdf", owner_user_id=int(other), visibility="personal",
                )
                other_db.insert_media_file(media_id=other_id, file_type="original", storage_path=retained_path)
                other_db.close_connection()
            else:
                media_db.insert_media_file(
                    media_id=unrelated_id, file_type="original", storage_path=retained_path,
                )
                independent_original = media_db.get_media_file(unrelated_id)
                if cleanup_case == "shared_superseded":
                    newer = storage / db.client_id / "media" / str(unrelated_id) / "replacement.pdf"
                    newer.parent.mkdir()
                    newer.write_bytes(b"Independent replacement")
                    media_db.insert_media_file(unrelated_id, "original", str(newer.relative_to(storage)))
                if cleanup_case == "shared_reader_root":
                    monkeypatch.setenv("FILE_STORAGE_PATH", str(tmp_path / "other-reader"))
        if cleanup_case in {"catalog_view", "catalog_recreated"}:
            with media_db.transaction() as conn:
                definition = conn.execute("SELECT sql FROM sqlite_master WHERE name='MediaFiles'").fetchone()[0]
                conn.execute("ALTER TABLE MediaFiles RENAME TO FilteredMediaFiles")
                if cleanup_case == "catalog_recreated":
                    conn.execute(definition)
                else:
                    conn.execute("CREATE VIEW MediaFiles AS SELECT * FROM FilteredMediaFiles WHERE 0")
        if cleanup_case == "catalog_handle":
            connect = SQLiteBackend.connect

            def foreign_handle(backend):
                connection = connect(backend)
                if DatabasePaths.MEDIA_DB_NAME in backend.config.sqlite_path:
                    connection.file_identity = (0, 0)
                return connection

            monkeypatch.setattr(SQLiteBackend, "connect", foreign_handle)
        if cleanup_case == "replacement":
            file_path.unlink()
            file_path.write_bytes(b"replacement")
        if cleanup_case == "renamed":
            moved = file_path.with_name("moved.pdf")
            file_path.rename(moved)
        if cleanup_case == "storage_change":
            monkeypatch.setenv("OPENWEBUI_HYDRATION_MEDIA_STORAGE_PATH", str(tmp_path / "missing-root"))
        receipt = await _accepted(setup, "hydration-media-cleanup")
        epoch = await ensure_chat_erasure_binding(receipt)
        if cleanup_case == "move_after_prepare":
            rename = hydration_media_storage.os.rename

            def fail_staging(source, destination, *args, **kwargs):
                if source == file_path.name:
                    raise OSError("fixture stopped before staging")
                return rename(source, destination, *args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(hydration_media_storage.os, "rename", fail_staging)
                with pytest.raises(ValueError, match="native_erasure_hydration_media_identity_mismatch"):
                    await _drive_to(receipt, epoch, "reopened")
            moved = file_path.parent.parent / "relocated.pdf"
            file_path.rename(moved)
            epoch = await ensure_chat_erasure_binding(receipt)
        if cleanup_case in {"changed_live", "shared_superseded", "shared_reader_root",
                            "symlink", "replacement", "storage_change", "renamed",
                            "catalog_view", "catalog_handle", "catalog_recreated", "other_owner",
                            "unicode_owner", "move_after_prepare"}:
            expected = "native_erasure_hydration_media_(retained|identity_mismatch|unqualified)"
            with pytest.raises(ValueError, match=expected):
                await _drive_to(receipt, epoch, "reopened")
            check_path = moved if cleanup_case in {"renamed", "move_after_prepare"} else file_path
            assert check_path.read_bytes() == (b"replacement" if cleanup_case == "replacement" else contents)
            assert await resolve_chat_erasure_outcome(receipt) is None
            assert ids <= {entry["entity_uuid"] for entry in media_db.get_sync_log_entries()}
        else:
            if cleanup_case == "replace_lost":
                replace = hydration_media_storage.os.replace

                def fail_replace(source, destination, *args, **kwargs):
                    if source == "receipt" and destination == "original":
                        raise OSError("fixture stopped before atomic replacement")
                    return replace(source, destination, *args, **kwargs)

                with monkeypatch.context() as patch:
                    patch.setattr(hydration_media_storage.os, "replace", fail_replace)
                    with pytest.raises(ValueError, match="native_erasure_hydration_media_identity_mismatch"):
                        await _drive_to(receipt, epoch, "reopened")
                [staged] = file_path.parent.glob(".hydration-media-removal-*/original")
                assert staged.read_bytes() == contents
                assert not file_path.exists()
                epoch = await ensure_chat_erasure_binding(receipt)
            if cleanup_case in {"ack_lost", "journal_rollback"}:
                def fail_ack(*args, **kwargs):
                    raise ValueError("fixture lost acknowledgement")

                target, operation = (
                    (native_import_residuals, "acknowledge_hydration_media_cleanup")
                    if cleanup_case == "ack_lost" else (hydration_media_storage, "retire_hydration_history")
                )
                with monkeypatch.context() as patch:
                    patch.setattr(target, operation, fail_ack)
                    with pytest.raises(ValueError, match="fixture lost acknowledgement"):
                        await _drive_to(receipt, epoch, "reopened")
                assert not file_path.exists()
                _assert_detached_hydration_proofs(service, accepted, epoch.closed_epoch, {media["uuid"]})
                epoch = await ensure_chat_erasure_binding(receipt)
            if cleanup_case == "late_copy":
                epoch, _ = await _drive_to(receipt, epoch, "verified")
                file_path.write_bytes(b"late copy")
                with pytest.raises(ValueError, match="native_erasure_hydration_media_identity_mismatch"):
                    await _drive_to(receipt, epoch, "reopened")
                assert file_path.read_bytes() == b"late copy"
                assert await resolve_chat_erasure_outcome(receipt) is None
                file_path.unlink()
            epoch, _ = await _drive_to(receipt, epoch, "reopened")
            if cleanup_case == "shared":
                from tldw_Server_API.app.core.Storage import get_storage_backend

                assert media_db.get_media_file(unrelated_id) == independent_original
                with await get_storage_backend().retrieve(independent_original["storage_path"]) as retained_file:
                    assert retained_file.read() == contents
                assert file_path.stat().st_ino == file_before.st_ino
                assert list(file_path.parent.iterdir()) == [file_path]
            else:
                assert not file_path.exists()
            assert (await resolve_chat_erasure_outcome(receipt))["completion_id"] == epoch.completion_id
            erased = service._get_import_job(accepted.job_id)
            assert erased.metadata == {"chat_erasure_terminal": receipt.subject.owner_namespace_id}
            entries = media_db.get_sync_log_entries()
            assert not (ids & {entry["entity_uuid"] for entry in entries})
            assert unrelated_uuid in {entry["entity_uuid"] for entry in entries}
            if cleanup_case == "shared":
                assert independent_original["uuid"] in {entry["entity_uuid"] for entry in entries}
        assert media_db.get_media_by_id(unrelated_id)["content"] == "Independent library"
        assert source.read_bytes() == contents
        return
    if scenario == "wrong_claim":
        inventory["claim_lease_id"] = "another-claim"
        with db.transaction() as conn:
            conn.execute(
                "UPDATE import_jobs SET metadata=? WHERE job_id=? AND user_id=?",
                (json.dumps(accepted.metadata), accepted.job_id, db.client_id),
            )

    receipt = await persisted_receipt({**receipt_setup, "user_id": owner}, db, f"hydration-inventory-{scenario}")
    closed = _close_admission(db)
    with db.transaction() as conn:
        if scenario == "image":
            assert redact_import_chat_payloads(db, receipt.subject, closed_epoch=closed, limit=4, conn=conn) == 1
            verify_import_chat_payloads_erased(db, receipt.subject, conn=conn)
        else:
            with pytest.raises(ValueError, match="native_erasure_import_external_copy_unqualified"):
                redact_import_chat_payloads(db, receipt.subject, closed_epoch=closed, limit=4, conn=conn)
    assert source.read_bytes() == contents


async def _exercise_retained_metadata_cleanup(
    setup, service, accepted, media_id, source, storage, case, monkeypatch,
):
    media_db = service._get_media_db()
    original = media_db.get_media_file(media_id)
    original_path = storage / original["storage_path"]
    original_stat = original_path.stat()
    version = get_document_version(media_db, media_id)
    metadata = json.loads(version["safe_metadata"])
    assert metadata["source_chat_id"] == "source-chat-a"
    assert metadata["source_message_id"] == "source-msg-a"
    assert metadata["hydration_job_id"]
    private_fields = {"source_chat_id", "source_message_id", "hydration_job_id"}
    clean = {key: value for key, value in metadata.items() if key not in private_fields}
    version_id = version["uuid"]

    def journal():
        # These are the ordinary MediaDB journal rows replayed for this document.
        return [entry for entry in media_db.get_sync_log_entries() if entry["entity_uuid"] == version_id]

    def add_independent_copy():
        independent, _, _ = media_db.add_media_with_keywords(
            url="https://example.test/retained-metadata", title="Independent document", media_type="pdf",
            content="Separate content", safe_metadata=json.dumps({**metadata, "source_file_id": "different-file"}),
            owner_user_id=setup["user_id"],
            visibility="personal",
        )
        return independent

    creation, = journal()
    if case == "metadata_trash":
        assert media_db.mark_as_trash(media_id)
    receipt = await _accepted(setup, "retained-hydration-metadata")
    epoch = await ensure_chat_erasure_binding(receipt)
    if case == "metadata_duplicate":
        independent_id = add_independent_copy()
        with pytest.raises(ValueError, match="native_erasure_hydration_media_retained"):
            await _drive_to(receipt, epoch, "reopened")
        assert json.loads(journal()[0]["payload"]["safe_metadata"]) == clean
        independent = json.loads(get_document_version(media_db, independent_id)["safe_metadata"])
        assert independent == {**metadata, "source_file_id": "different-file"}
        assert original_path.read_bytes() == source.read_bytes()
        assert await resolve_chat_erasure_outcome(receipt) is None
        return

    if case in {"metadata_ack_lost", "metadata_deleted_after_apply"}:
        def fail_ack(*args, **kwargs):
            raise ValueError("fixture lost metadata acknowledgment")

        with monkeypatch.context() as patch:
            patch.setattr(native_import_residuals, "acknowledge_hydration_media_cleanup", fail_ack)
            with pytest.raises(ValueError, match="fixture lost metadata acknowledgment"):
                await _drive_to(receipt, epoch, "reopened")
        assert json.loads(journal()[0]["payload"]["safe_metadata"]) == clean
        assert await resolve_chat_erasure_outcome(receipt) is None
        pending = service._get_import_job(accepted.job_id)
        assert "hydration_media_metadata_v1" in pending.metadata
        assert "hydration_media_metadata_v1" not in chatbooks._import_job_response(pending).model_dump_json()
        epoch = await ensure_chat_erasure_binding(receipt)

    if case == "metadata_deleted_before_apply":
        def stop_before_settlement(*args, **kwargs):
            raise ValueError("fixture stopped before MediaDB write")

        with monkeypatch.context() as patch:
            patch.setattr(hydration_media_storage, "settle_hydration_media", stop_before_settlement)
            with pytest.raises(ValueError, match="fixture stopped before MediaDB write"):
                await _drive_to(receipt, epoch, "reopened")
        assert journal() == [creation]
        assert "hydration_media_metadata_v1" in service._get_import_job(accepted.job_id).metadata
        epoch = await ensure_chat_erasure_binding(receipt)

    if case in {"metadata_deleted_before_apply", "metadata_deleted_after_apply"}:
        assert media_db.mark_as_trash(media_id)
        assert permanently_delete_item(media_db, media_id, trash_only=True)
        epoch, _ = await _drive_to(receipt, epoch, "reopened")
        assert (await resolve_chat_erasure_outcome(receipt))["completion_id"] == epoch.completion_id
        assert not original_path.exists()
        assert journal() == []
        assert source.read_bytes() == PDF_BYTES
        return

    if case == "metadata_late_journal":
        epoch, _ = await _drive_to(receipt, epoch, "verified")
        with media_db.transaction() as conn:
            sanitized_payload = conn.execute(
                "SELECT payload FROM sync_log WHERE change_id=?", (creation["change_id"],),
            ).fetchone()["payload"]
            conn.execute(
                "UPDATE sync_log SET payload=? WHERE change_id=?",
                (json.dumps(creation["payload"]), creation["change_id"]),
            )
        with pytest.raises(ValueError, match="native_erasure_hydration_media_"):
            await _drive_to(receipt, epoch, "reopened")
        assert await resolve_chat_erasure_outcome(receipt) is None
        with media_db.transaction() as conn:
            conn.execute("UPDATE sync_log SET payload=? WHERE change_id=?", (sanitized_payload, creation["change_id"]))

    if case == "metadata_late_trash":
        epoch, _ = await _drive_to(receipt, epoch, "verified")
        assert media_db.mark_as_trash(media_id)

    if case == "metadata_late_duplicate":
        epoch, _ = await _drive_to(receipt, epoch, "verified")
        verify_assets = native_chat_erasure._verify_settled_assets

        async def copy_after_early_verification(*args, **kwargs):
            await verify_assets(*args, **kwargs)
            add_independent_copy()

        with monkeypatch.context() as patch:
            patch.setattr(native_chat_erasure, "_verify_settled_assets", copy_after_early_verification)
            with pytest.raises(ValueError, match="native_erasure_hydration_media_retained"):
                await _drive_to(receipt, epoch, "reopened")
        assert await resolve_chat_erasure_outcome(receipt) is None
        assert original_path.read_bytes() == source.read_bytes()
        return

    if case == "metadata_terminal_catalog_change":
        epoch, _ = await _drive_to(receipt, epoch, "verified")
        replaced = False
        open_catalog = hydration_media_storage._existing_media_database
        reopen = type(setup["db"].native_erasure).reopen_verified

        @contextmanager
        def observe_catalog_change(owner):
            with open_catalog(owner) as (media_db, identity, recheck):
                def require_original_catalog():
                    if replaced:
                        raise ValueError("native_erasure_hydration_media_identity_mismatch")
                    recheck()

                yield media_db, identity, require_original_catalog

        def replace_catalog_after_update(*args, **kwargs):
            nonlocal replaced
            result = reopen(*args, **kwargs)
            replaced = True
            return result

        with monkeypatch.context() as patch:
            patch.setattr(hydration_media_storage, "_existing_media_database", observe_catalog_change)
            patch.setattr(type(setup["db"].native_erasure), "reopen_verified", replace_catalog_after_update)
            with pytest.raises(ValueError, match="native_erasure_hydration_media_identity_mismatch"):
                await _drive_to(receipt, epoch, "reopened")
        assert replaced
        assert await resolve_chat_erasure_outcome(receipt) is None

    if case == "metadata_live":
        verify_local = native_chat_erasure._verify_local_inventory

        def verify_writer_slot(*args, **kwargs):
            with closing(sqlite3.connect(media_db.db_path_str, timeout=0)) as outside:
                with pytest.raises(sqlite3.OperationalError, match="database is locked"):
                    outside.execute("BEGIN IMMEDIATE")
            return verify_local(*args, **kwargs)

        monkeypatch.setattr(native_chat_erasure, "_verify_local_inventory", verify_writer_slot)

    epoch, _ = await _drive_to(receipt, epoch, "reopened")
    assert (await resolve_chat_erasure_outcome(receipt))["completion_id"] == epoch.completion_id
    assert service._get_import_job(accepted.job_id).metadata == {
        "chat_erasure_terminal": receipt.subject.owner_namespace_id,
    }
    if case in {"metadata_trash", "metadata_late_trash"}:
        assert media_db.restore_from_trash(media_id)
    current = get_document_version(media_db, media_id)
    assert current["uuid"] == version_id
    assert current["content"] == version["content"]
    assert json.loads(current["safe_metadata"]) == clean
    events = journal()
    assert [entry["operation"] for entry in events] == ["create", "update"]
    assert [entry["version"] for entry in events] == [1, 2]
    assert events[0]["change_id"] == creation["change_id"]
    assert all(json.loads(entry["payload"]["safe_metadata"]) == clean for entry in events)
    assert media_db.get_media_file(media_id) == original
    assert (original_path.stat().st_dev, original_path.stat().st_ino) == (original_stat.st_dev, original_stat.st_ino)
    assert original_path.read_bytes() == source.read_bytes()
    if case == "metadata_two_jobs":
        second_id = check_media_exists(media_db, url=f"openwebui://user/{setup['user_id']}/file/file-two")
        second_version = get_document_version(media_db, second_id)
        assert private_fields.isdisjoint(json.loads(second_version["safe_metadata"]))
        second_original = media_db.get_media_file(second_id)
        assert (storage / second_original["storage_path"]).read_bytes() == source.with_name("two.pdf").read_bytes()


async def _exercise_evolved_hydration_metadata(setup, service, accepted, media_id, source, storage, case, monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints.media import reprocess
    from tldw_Server_API.app.api.v1.schemas.media_request_models import ReprocessMediaRequest
    from tldw_Server_API.app.core import config

    media_db = service._get_media_db()
    versions = DocumentVersionsRepository.from_legacy_db(media_db)
    original_file = media_db.get_media_file(media_id)
    original_path = storage / original_file["storage_path"]
    file_inode = original_path.stat().st_ino
    imported = get_document_version(media_db, media_id)
    hydration_metadata = json.loads(imported["safe_metadata"])
    chat_fields = {key: hydration_metadata[key] for key in ("source_chat_id", "source_message_id", "hydration_job_id")}
    assert chat_fields["source_chat_id"] == "source-chat-a"

    # Ordinary metadata edits merge on the old version and on a retained edited revision.
    assert versions.update_metadata(media_id, {"library_note": "Preserve this note"}, version_number=1)
    assert versions.update_metadata(
        media_id, {"source_message_id": "Library reference", "rating": 5}, version_number=1,
        new_version=True, content="A new library revision with independently edited content.",
    )
    assert versions.update_metadata(media_id, {"library_tag": "reading"}, version_number=2)
    edits = {"title": "A new library title"}
    historical = case == "metadata_evolved_historical_unbound"
    chunk_cleanup = case.startswith("metadata_evolved_chunk_")
    reprocessed = historical or case in {
        "metadata_evolved_reprocess", "metadata_evolved_replaced_structure", "metadata_evolved_stale_chunks",
    }
    if reprocessed:
        edits["content"] = "Processed library text for the retained original. A second sentence remains searchable."
    media_db.apply_media_item_update(media_id=media_id, fields=edits)
    media = media_db.get_media_by_id(media_id)

    if historical:
        old_chunks = [{
            "chunk_text": "An earlier library chunk.",
            "chunk_index": 0,
            "metadata": {
                "source_chat_id": chat_fields["source_chat_id"],
                "detail": {"source_message_id": chat_fields["source_message_id"], "note": "Preserve the note"},
            },
        }]
        media_db.process_unvectorized_chunks(media_id, old_chunks)
        # The same journal order can come from two separate transactions.
        media_db.update_media_reprocess_state(media_id, chunking_status="completed", reset_vector_processing=False)
        [prior_chunk] = [
            event for event in media_db.get_sync_log_entries() if event["entity"] == "UnvectorizedMediaChunks"
        ]
        assert json.loads(prior_chunk["payload"]["metadata"]) == old_chunks[0]["metadata"]

    if reprocessed:
        monkeypatch.setattr(config, "rag_enable_structure_index", lambda: True)
        response = await reprocess.reprocess_media_item(
            ReprocessMediaRequest(perform_chunking=True, generate_embeddings=False), BackgroundTasks(),
            media_id=media_id, db=media_db, current_user=User(id=setup["user_id"], username="import-owner"),
        )
        assert response.chunks_created > 0
        assert not response.embeddings_started
    if case == "metadata_evolved_replaced_structure":
        media_db.write_document_structure_index(media_id, [{
            "kind": "section", "title": "Independent structure", "level": 1,
            "start_char": 0, "end_char": 10, "order_index": 0,
        }])
    if case == "metadata_evolved_stale_chunks":
        # A state update alone does not prove that it published the retained chunks.
        media_db.update_media_reprocess_state(media_id, chunking_status="completed", reset_vector_processing=False)
    if chunk_cleanup:
        section_path = ["Library heading"]
        if case == "metadata_evolved_chunk_structure":
            section_path = [{"source_chat_id": chat_fields["source_chat_id"]}]
        expected_chunk_metadata = {
            "section_path": section_path,
            "notes": {"source_chat_id": "Independently entered source", "rating": 5},
        }
        media_db.update_media_reprocess_state(
            media_id, chunking_status="completed", reset_vector_processing=False,
            source_revision=(media["uuid"], media["version"]),
            replacement_chunks=[{
                "chunk_text": "Independent chunk text", "chunk_index": 0, "start_char": 0, "end_char": 22,
                "metadata": {**expected_chunk_metadata, **chat_fields},
            }],
        )

    def chunks():
        with media_db.read_transaction() as conn:
            return [dict(row) for row in conn.execute(
                "SELECT * FROM UnvectorizedMediaChunks WHERE media_id=? ORDER BY id", (media_id,),
            )]

    def structure():
        with media_db.read_transaction() as conn:
            return [dict(row) for row in conn.execute(
                "SELECT * FROM DocumentStructureIndex WHERE media_id=? ORDER BY id", (media_id,),
            )]

    def cleaned(raw):
        if raw is None:
            return None
        return {key: value for key, value in json.loads(raw).items()
                if key not in chat_fields or value != chat_fields[key]}

    retained_chunks = chunks()
    retained_structure = structure()
    if reprocessed or chunk_cleanup:
        assert retained_chunks
    if reprocessed:
        assert "Processed library text" in " ".join(chunk["chunk_text"] for chunk in retained_chunks)
        assert retained_structure
    if historical:
        assert prior_chunk["entity_uuid"] not in {chunk["uuid"] for chunk in retained_chunks}
    if chunk_cleanup:
        [live_chunk] = retained_chunks
        [chunk_creation] = [
            event for event in media_db.get_sync_log_entries() if event["entity_uuid"] == live_chunk["uuid"]
        ]
        assert retained_structure
    if case == "metadata_evolved_chunk_duplicate_key":
        with media_db.transaction() as conn:
            raw = conn.execute(
                "SELECT payload FROM sync_log WHERE change_id=?", (chunk_creation["change_id"],),
            ).fetchone()["payload"]
            ambiguous_payload = '{"chunk_text":"Earlier independent text",' + raw[1:]
            conn.execute(
                "UPDATE sync_log SET payload=? WHERE change_id=?", (ambiguous_payload, chunk_creation["change_id"]),
            )
    latest = get_document_version(media_db, media_id)["version_number"]
    prior = [get_document_version(media_db, media_id, version_number=i) for i in range(1, latest + 1)]
    uuids = {item["uuid"] for item in prior}
    journal = {
        row["change_id"]: row for row in media_db.get_sync_log_entries() if row["entity_uuid"] in uuids
    }
    media = media_db.get_media_by_id(media_id)
    receipt = await _accepted(setup, "evolved-openwebui-metadata")
    epoch = await ensure_chat_erasure_binding(receipt)

    if case in {
        "metadata_evolved_replaced_structure", "metadata_evolved_stale_chunks",
        "metadata_evolved_chunk_structure", "metadata_evolved_chunk_duplicate_key",
    }:
        with pytest.raises(ValueError, match="native_erasure_hydration_media_retained"):
            await _drive_to(receipt, epoch, "reopened")
        assert await resolve_chat_erasure_outcome(receipt) is None
        assert prior == [get_document_version(media_db, media_id, version_number=i) for i in range(1, latest + 1)]
        assert chunks() == retained_chunks and structure() == retained_structure
        assert original_path.read_bytes() == source.read_bytes()
        if chunk_cleanup:
            assert chunk_creation in media_db.get_sync_log_entries()
        if case == "metadata_evolved_chunk_duplicate_key":
            with media_db.read_transaction() as conn:
                assert conn.execute(
                    "SELECT payload FROM sync_log WHERE change_id=?", (chunk_creation["change_id"],),
                ).fetchone()["payload"] == ambiguous_payload
        return

    if case in {"metadata_evolved_ack_lost", "metadata_evolved_chunk_ack_lost"}:
        def stop_at_ack(*args, **kwargs):
            raise ValueError("fixture lost edited metadata acknowledgement")

        with monkeypatch.context() as patch:
            patch.setattr(native_import_residuals, "acknowledge_hydration_media_cleanup", stop_at_ack)
            with pytest.raises(ValueError, match="fixture lost edited metadata acknowledgement"):
                await _drive_to(receipt, epoch, "reopened")
        assert await resolve_chat_erasure_outcome(receipt) is None
        epoch = await ensure_chat_erasure_binding(receipt)

    if historical:
        with pytest.raises(ValueError, match="native_erasure_hydration_media_retained"):
            await _drive_to(receipt, epoch, "reopened")
        assert await resolve_chat_erasure_outcome(receipt) is None
        assert prior_chunk in media_db.get_sync_log_entries()
    elif case == "metadata_evolved_chunk_late_event":
        epoch, _ = await _drive_to(receipt, epoch, "verified")
        with media_db.transaction() as conn:
            media_db._log_sync_event(
                conn, "UnvectorizedMediaChunks", live_chunk["uuid"], "update", 3,
                {"metadata": json.dumps(expected_chunk_metadata)},
            )
        with pytest.raises(ValueError, match="native_erasure_hydration_media_retained"):
            await _drive_to(receipt, epoch, "reopened")
        assert await resolve_chat_erasure_outcome(receipt) is None
    else:
        epoch, _ = await _drive_to(receipt, epoch, "reopened")
        assert (await resolve_chat_erasure_outcome(receipt))["completion_id"] == epoch.completion_id

    for previous in prior:
        current = get_document_version(media_db, media_id, version_number=previous["version_number"])
        assert current["uuid"] == previous["uuid"]
        if previous["safe_metadata"] is None:
            assert current["safe_metadata"] is None
            assert current["version"] == previous["version"]
        else:
            assert json.loads(current["safe_metadata"]) == cleaned(previous["safe_metadata"])
            assert current["version"] == previous["version"] + 1
        assert current["content"] == previous["content"]
    after = {row["change_id"]: row for row in media_db.get_sync_log_entries() if row["entity_uuid"] in uuids}
    assert len(after) == len(journal) + 2
    for change_id, old_event in journal.items():
        new_event = after[change_id]
        old_payload = dict(old_event["payload"])
        new_payload = dict(new_event["payload"])
        rewritten = new_payload.pop("safe_metadata")
        assert (json.loads(rewritten) if rewritten is not None else None) == cleaned(old_payload.pop("safe_metadata"))
        assert new_payload == old_payload
    if chunk_cleanup:
        [current_chunk] = chunks()
        new_metadata = current_chunk["metadata"]
        assert json.loads(new_metadata) == expected_chunk_metadata
        assert current_chunk == {
            **live_chunk, "metadata": new_metadata, "version": 2, "last_modified": current_chunk["last_modified"],
        }
        chunk_events = [
            event for event in media_db.get_sync_log_entries() if event["entity_uuid"] == live_chunk["uuid"]
        ]
        assert len(chunk_events) == (3 if case == "metadata_evolved_chunk_late_event" else 2)
        create, update = chunk_events[:2]
        assert create == {**chunk_creation, "payload": {**chunk_creation["payload"], "metadata": new_metadata}}
        assert (update["operation"], update["version"], update["timestamp"]) == (
            "update", 2, current_chunk["last_modified"],
        )
        assert update["payload"] == {"metadata": new_metadata, "media_uuid": media["uuid"]}
    else:
        assert chunks() == retained_chunks
    assert media_db.get_media_by_id(media_id) == media
    assert structure() == retained_structure
    assert media_db.get_media_file(media_id) == original_file
    assert original_path.stat().st_ino == file_inode
    assert original_path.read_bytes() == source.read_bytes()


async def _exercise_embedded_hydration_metadata(setup, service, accepted, media_id, source, storage, case, monkeypatch):
    from ast import literal_eval

    from tldw_Server_API.app.core.Chatbooks.hydration_embedding_storage import guard_hydration_embeddings
    from tldw_Server_API.app.core.DB_Management.media_db.legacy_state import mark_media_as_processed
    from tldw_Server_API.app.core.DB_Management.media_vector_publication import reserve_media_generation
    from tldw_Server_API.app.core.Embeddings import media_embeddings
    from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager
    from tldw_Server_API.app.core.Embeddings.services import jobs_worker as embeddings_worker

    owner = str(setup["user_id"])
    media_db = service._get_media_db()
    original = media_db.get_media_file(media_id)
    original_path = storage / original["storage_path"]
    original_stat = original_path.stat()
    metadata = json.loads(get_document_version(media_db, media_id)["safe_metadata"])
    numeric_source = case in {"metadata_embedded_numeric", "metadata_embedded_ambiguous"}
    assert metadata["source_chat_id"] == ("12.5" if numeric_source else "source-chat-a")
    chat_fields = {key: metadata[key] for key in ("source_chat_id", "source_message_id", "hydration_job_id")}
    vector_meta = {"media_id": str(media_id), "title": "Library vector"}
    with_chunks = case.startswith("metadata_embedded_chunks_")
    if with_chunks:
        case = case.replace("metadata_embedded_chunks_", "metadata_embedded_")
        media = media_db.get_media_by_id(media_id)
        texts = ["Library text", "Second library chunk"] if case == "metadata_embedded_retry" else ["Library text"]
        media_db.update_media_reprocess_state(
            media_id, chunking_status="completed", reset_vector_processing=True,
            source_revision=(media["uuid"], media["version"]),
            replacement_chunks=[
                {"chunk_index": index, "chunk_text": text, "metadata": {"rating": 5, **chat_fields}}
                for index, text in enumerate(texts)
            ],
        )

        def read_chunks():
            with media_db.read_transaction() as conn:
                return [dict(row) for row in conn.execute(
                    "SELECT * FROM UnvectorizedMediaChunks WHERE media_id=? ORDER BY id", (media_id,),
                )]

        original_chunks = read_chunks()
        assert [chunk["chunk_text"] for chunk in original_chunks] == texts
    config = {
        "USER_DB_BASE_DIR": str(DatabasePaths.get_user_db_base_dir()),
        "chroma_client_settings": {"backend": "persistent", "anonymized_telemetry": False},
    }
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    monkeypatch.setattr(media_embeddings, "_user_embedding_config", lambda: config)
    collection_name = f"user_{owner}_media_embeddings"
    row_id = f"media_{media_id}_chunk_0"
    late_publication = case == "metadata_embedded_late_publication"
    materialized = case in {"metadata_embedded_materialized", "metadata_embedded_retry"}
    with ChromaDBManager(owner, config) as chroma:
        assert chroma.is_persistent
        if case == "metadata_embedded_detached_alias":
            _store_purged_hydration_array(chroma, chat_fields["source_chat_id"])
            assert media_db.mark_as_trash(media_id)
            assert permanently_delete_item(media_db, media_id, trash_only=True)
            receipt = await _accepted(setup, "detached-hydration-with-native-metadata")
            epoch = await ensure_chat_erasure_binding(receipt)
            epoch, _ = await _drive_to(receipt, epoch, "reopened")
            assert (await resolve_chat_erasure_outcome(receipt))["completion_id"] == epoch.completion_id
            assert not original_path.exists()
            _assert_retained_hydration_array(chroma)
            return
        versions = DocumentVersionsRepository.from_legacy_db(media_db)
        assert versions.update_metadata(media_id, {"library_note": "Retained embedding document"}, version_number=1)
        prior = get_document_version(media_db, media_id)
        if materialized:
            chroma.client.create_collection(
                collection_name, embedding_function=None,
                configuration={"hnsw": {"batch_size": 2, "sync_threshold": 2}},
            )
        initial_collection_id = None
        if case == "metadata_embedded_recreated":
            initial_collection_id = str(chroma.client.create_collection(
                collection_name, embedding_function=None, metadata={"embedding_dimension": 3},
            ).id)

        def publish(fields):
            generation = reserve_media_generation(owner, config)
            inputs = ["Library text", "Second library chunk"] if materialized else ["Library text"]
            chroma.publish_media_vectors(
                media_id, generation, texts=inputs, embeddings=[[1.0, 0.0] for _ in inputs],
                metadatas=[fields for _ in inputs], model="fixture-embedding",
            )

        def vector_snapshot():
            row = chroma.get_collection(collection_name).get(
                ids=([row_id, f"media_{media_id}_chunk_1"] if materialized else [row_id]),
                include=["documents", "embeddings", "metadatas"],
            )
            vectors = [tuple(float(value) for value in vector) for vector in row["embeddings"]]
            return row["ids"], row["documents"], vectors, row["metadatas"]

        tagged = {
            "metadata_embedded_copied", "metadata_embedded_unready",
            "metadata_embedded_retry", "metadata_embedded_foreign_writer",
        }
        keep = {"library_color": "blue"}
        fields = vector_meta
        if case == "metadata_embedded_replay":
            publish({**vector_meta, "extra": {**keep, **chat_fields}})
            fields = {**vector_meta, "extra": keep}
        elif case == "metadata_embedded_tombstone":
            publish({**vector_meta, "source_chat_id": "independent-chat"})
            fields = {**vector_meta, "source_chat_id": chat_fields["source_chat_id"]}
        elif case in tagged:
            fields = {**vector_meta, "extra": {**keep, **chat_fields}}
        elif case == "metadata_embedded_uncertain":
            fields = {**vector_meta, "extra": "{'source_chat_id': 'source-chat-a'"}
        elif case == "metadata_embedded_numeric":
            fields = {**vector_meta, "source_chat_id": 12.5, "library_score": 2.75}
        if not late_publication:
            publish(fields)
        if initial_collection_id is not None:
            assert str(chroma.get_collection(collection_name).id) != initial_collection_id
        if materialized:
            with guard_hydration_embeddings(owner, (media_id,)) as audit:
                assert audit.snapshot.collections[collection_name].kind == "materialized"
        if case == "metadata_embedded_array":
            _store_purged_hydration_array(chroma, chat_fields["source_chat_id"])
        if case == "metadata_embedded_ambiguous":
            chroma.store_in_chroma(
                "another_collection", ["Independent library text"], [[0.5, 0.5]],
                ["typed-copy"], [{"source_chat_id": "independent-chat"}], "fixture-embedding",
            )
            catalog = chroma.user_chroma_path / "chroma.sqlite3"
            with chroma.storage_access(), closing(sqlite3.connect(catalog)) as conn, conn:
                assert conn.execute(
                    "UPDATE embedding_metadata SET float_value=12.5 WHERE key='source_chat_id'",
                ).rowcount == 1
        if case == "metadata_embedded_replaced":
            chroma.store_in_chroma(
                collection_name, ["Legacy Collections text"], [[0.0, 1.0]], [row_id], [vector_meta], "fixture-embedding",
            )
        if case == "metadata_embedded_jobs":
            embeddings_worker._mark_media_embeddings_complete(user_id=owner, media_id=media_id)
        elif case != "metadata_embedded_unready" and not late_publication:
            mark_media_as_processed(media_db, media_id)
        retained = vector_snapshot() if not late_publication else None
        queue_before = _hydration_chroma_queue(chroma)

        if case == "metadata_embedded_pending":
            collection_id = str(chroma.get_collection(collection_name).id)
            with chroma.storage_access(), chroma.media_publication_database() as journal, journal:
                journal.execute("INSERT INTO pending VALUES (?,?,?)", (collection_name, media_id, collection_id))
        if case == "metadata_embedded_legacy_receipt":
            with chroma.storage_access(), chroma.media_publication_database() as journal, journal:
                journal.execute("DROP TABLE published_projection")
                journal.execute("PRAGMA user_version=1")

        untouched = {
            "metadata_embedded_pending", "metadata_embedded_replaced",
            "metadata_embedded_unready", "metadata_embedded_legacy_receipt",
        }
        receipt = await _accepted(setup, "embedding-backed-hydration-metadata")
        epoch = await ensure_chat_erasure_binding(receipt)
        if case == "metadata_embedded_foreign_writer":
            from types import SimpleNamespace

            from tldw_Server_API.app.core.DB_Management import chroma_hydration_metadata

            catalog = chroma.user_chroma_path / "chroma.sqlite3"
            foreign = storage / "foreign-chroma.sqlite3"
            with chroma.storage_access(), closing(sqlite3.connect(catalog.as_uri() + "?mode=ro", uri=True)) as current:
                with closing(sqlite3.connect(foreign)) as backup:
                    current.backup(backup)
            original_before = catalog.read_bytes()
            foreign_before = foreign.read_bytes()
            redirected = SimpleNamespace(**dict(vars(sqlite3), connect=lambda _, **opts: sqlite3.connect(
                foreign.as_uri() + "?mode=rw", **opts,
            )))
            with monkeypatch.context() as patch:
                patch.setattr(chroma_hydration_metadata, "sqlite3", redirected)
                with pytest.raises(ValueError, match="native_erasure_hydration_media_"):
                    await _drive_to(receipt, epoch, "reopened")
            assert foreign.read_bytes() == foreign_before
            assert catalog.read_bytes() == original_before
            assert await resolve_chat_erasure_outcome(receipt) is None
            epoch = await ensure_chat_erasure_binding(receipt)
        if case == "metadata_embedded_retry":
            epoch, _ = await _drive_to(receipt, epoch, "verify")

            def lose_catalog_commit_ack(*args, **kwargs):
                raise ValueError("fixture lost Chroma commitment acknowledgement")

            with monkeypatch.context() as patch:
                patch.setattr(type(setup["db"].native_erasure), "mark_verified", lose_catalog_commit_ack)
                with pytest.raises(ValueError, match="fixture lost Chroma commitment acknowledgement"):
                    await _drive_to(receipt, epoch, "reopened")
            assert await resolve_chat_erasure_outcome(receipt) is None
            assert all(literal_eval(meta["extra"]) == keep for meta in vector_snapshot()[3])
            epoch = await ensure_chat_erasure_binding(receipt)
        if case == "metadata_embedded_late_copy" or late_publication:
            epoch, _ = await _drive_to(receipt, epoch, "verified")
            verify_assets = native_chat_erasure._verify_settled_assets

            async def copy_after_first_check(*args, **kwargs):
                await verify_assets(*args, **kwargs)
                if late_publication:
                    publish({**vector_meta, "extra": chat_fields})
                else:
                    chroma.store_in_chroma(
                        "another_collection", ["Independent library text"], [[0.5, 0.5]],
                        ["unrelated"], [{"extra": chat_fields}], "fixture-embedding",
                    )

            with monkeypatch.context() as patch:
                patch.setattr(native_chat_erasure, "_verify_settled_assets", copy_after_first_check)
                with pytest.raises(ValueError, match="native_erasure_hydration_media_"):
                    await _drive_to(receipt, epoch, "reopened")
            assert await resolve_chat_erasure_outcome(receipt) is None
        elif case in untouched | {"metadata_embedded_uncertain", "metadata_embedded_ambiguous"}:
            with pytest.raises(ValueError, match="native_erasure_hydration_media_"):
                await _drive_to(receipt, epoch, "reopened")
            assert await resolve_chat_erasure_outcome(receipt) is None
        else:
            epoch, _ = await _drive_to(receipt, epoch, "reopened")
            assert (await resolve_chat_erasure_outcome(receipt))["completion_id"] == epoch.completion_id
            assert service._get_import_job(accepted.job_id).metadata == {
                "chat_erasure_terminal": receipt.subject.owner_namespace_id,
            }

        version = get_document_version(media_db, media_id)
        if with_chunks:
            events = media_db.get_sync_log_entries()
            for before, after in zip(original_chunks, read_chunks(), strict=True):
                journal = [event for event in events if event["entity_uuid"] == before["uuid"]]
                if case in untouched:
                    assert before == after
                    assert len(journal) == 1 and journal[0]["payload"]["metadata"] == before["metadata"]
                    continue
                assert json.loads(after["metadata"]) == {"rating": 5}
                assert after == {**before, "metadata": after["metadata"], "version": 2,
                                 "last_modified": after["last_modified"]}
                assert [(event["operation"], event["version"]) for event in journal] == [("create", 1), ("update", 2)]
                assert all(event["payload"]["metadata"] == after["metadata"] for event in journal)
        if case in untouched:
            assert version == prior
        if case == "metadata_embedded_pending":
            with chroma.storage_access(), chroma.media_publication_database() as journal:
                assert journal.execute("SELECT media FROM pending").fetchone() == (media_id,)
        elif not late_publication:
            cleaned = vector_snapshot()
            assert cleaned[:3] == retained[:3]
            if case in {"metadata_embedded_copied", "metadata_embedded_retry", "metadata_embedded_foreign_writer"}:
                assert cleaned[3] == [{**vector_meta, "extra": repr(keep)}] * len(retained[0])
            elif case == "metadata_embedded_tombstone":
                assert cleaned[3] == [vector_meta]
            elif case == "metadata_embedded_numeric":
                assert cleaned[3] == [{**vector_meta, "library_score": 2.75}]
            else:
                assert cleaned[3] == retained[3]
        else:
            assert vector_snapshot()[3][0]["extra"]
        if case == "metadata_embedded_array":
            _assert_retained_hydration_array(chroma)
        if case == "metadata_embedded_ambiguous":
            with chroma.storage_access(), closing(sqlite3.connect(catalog.as_uri() + "?mode=ro", uri=True)) as conn:
                assert conn.execute(
                    "SELECT string_value,float_value FROM embedding_metadata WHERE key='source_chat_id'",
                ).fetchall() == [("independent-chat", 12.5)]
        if case == "metadata_embedded_numeric":
            assert [json.loads(raw)["source_chat_id"] for *_, raw in _hydration_chroma_queue(chroma) if raw] == [None]
        if case in {"metadata_embedded_copied", "metadata_embedded_tombstone", "metadata_embedded_replay"}:
            queue_after = _hydration_chroma_queue(chroma)
            assert [row[:-1] for row in queue_after] == [row[:-1] for row in queue_before]
            assert all(value not in raw for *_, raw in queue_after if raw for value in chat_fields.values())
            if case == "metadata_embedded_tombstone":
                assert [json.loads(raw)["source_chat_id"] for *_, raw in queue_after] == ["independent-chat", None]
        if case not in untouched:
            expected = {key: value for key, value in json.loads(prior["safe_metadata"]).items() if key not in chat_fields}
            assert json.loads(version["safe_metadata"]) == expected
            assert version["content"] == prior["content"]
            for event in media_db.get_sync_log_entries():
                if event["entity_uuid"] == version["uuid"]:
                    assert json.loads(event["payload"]["safe_metadata"]).keys().isdisjoint(chat_fields)
        assert media_db.get_media_file(media_id) == original
        assert original_path.stat().st_ino == original_stat.st_ino
        assert original_path.read_bytes() == source.read_bytes()

        if case == "metadata_embedded_legacy_receipt":
            publish(vector_meta)
            epoch = await ensure_chat_erasure_binding(receipt)
            assert (await _drive_to(receipt, epoch, "reopened"))[0].phase == "reopened"
            assert json.loads(get_document_version(media_db, media_id)["safe_metadata"]).keys().isdisjoint(chat_fields)
            assert original_path.stat().st_ino == original_stat.st_ino
            assert original_path.read_bytes() == source.read_bytes()


def _store_purged_hydration_array(chroma, source_chat_id):
    """Store a live native metadata list and discard its checkpointed replay tail."""
    from contextlib import closing

    name = "another_collection"
    with chroma.storage_access():
        collection = chroma.client.create_collection(
            name, embedding_function=None, configuration={"hnsw": {"batch_size": 2, "sync_threshold": 2}},
            metadata={"source_chat_id": source_chat_id, "library_color": "blue"},
        )
        collection.upsert(
            ids=["tagged", "plain", "last"], embeddings=[[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]],
            metadatas=[{"source_chat_id": [source_chat_id, "independent-chat"]}, {"other": "value"}, {"other": "value"}],
        )
        collection_id = str(collection.id)
    path = chroma.user_chroma_path / "chroma.sqlite3"
    with chroma.storage_access(), closing(sqlite3.connect(path)) as conn, conn:
        checkpoint = conn.execute(
            """SELECT min(seen.seq_id) FROM max_seq_id seen JOIN segments segment ON segment.id=seen.segment_id
               WHERE segment.collection=? HAVING count(*)=2""",
            (collection_id,),
        ).fetchone()
        assert checkpoint is not None
        conn.execute(
            "DELETE FROM embeddings_queue WHERE topic=? AND seq_id<=?",
            (f"persistent://default/default/{collection_id}", checkpoint[0]),
        )
        assert conn.execute(
            "SELECT string_value FROM embedding_metadata_array WHERE key='source_chat_id' ORDER BY rowid",
        ).fetchall() == [(source_chat_id,), ("independent-chat",)]
        assert conn.execute(
            "SELECT 1 FROM embeddings_queue WHERE topic=? AND id='tagged'",
            (f"persistent://default/default/{collection_id}",),
        ).fetchone() is None


def _assert_retained_hydration_array(chroma):
    collection = chroma.get_collection("another_collection")
    tagged = collection.get(ids=["tagged"], include=["embeddings", "metadatas"])
    assert list(tagged["embeddings"][0]) == [1.0, 0.0]
    assert tagged["metadatas"] == [{"source_chat_id": ["independent-chat"]}]
    assert collection.metadata == {"library_color": "blue"}


def _hydration_chroma_queue(chroma):
    path = chroma.user_chroma_path / "chroma.sqlite3"
    with chroma.storage_access(), closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
        return conn.execute(
            "SELECT seq_id,operation,topic,id,vector,encoding,metadata FROM embeddings_queue ORDER BY seq_id",
        ).fetchall()

@pytest.mark.parametrize(("scenario", "consumer"), [
    ("image", "sdk"), ("wrong_claim", "sdk"), ("fresh", "core"), ("reuse", "sdk"), ("partial", "sdk"),
    ("unconfirmed", "core"),
])
async def test_hydration_media_inventory(
    sqlite_receipt_setup, jobs_manager, scenario, consumer, tmp_path, monkeypatch,
):
    await _exercise_hydration_media_inventory(
        sqlite_receipt_setup, sqlite_receipt_setup, jobs_manager, scenario, consumer, tmp_path, monkeypatch,
    )


@pytest.mark.parametrize("scenario", ["fresh", "image"])
async def test_postgres_hydration_media_inventory(
    postgres_import_setup, sqlite_receipt_setup, jobs_manager, scenario, tmp_path, monkeypatch,
):
    await _exercise_hydration_media_inventory(
        postgres_import_setup, sqlite_receipt_setup, jobs_manager, scenario, "sdk", tmp_path, monkeypatch,
    )


@pytest.mark.skipif(sys.platform != "darwin", reason="Hydration cleanup uses the qualified native APFS slot guards")
@pytest.mark.parametrize("cleanup_case", [
    "removed", "changed_live", "shared", "shared_superseded", "shared_reader_root",
    "replacement", "storage_change", "ack_lost", "journal_rollback", "late_copy",
    "symlink", "renamed", "catalog_view", "catalog_handle", "catalog_recreated", "other_owner",
    "move_after_prepare", "replace_lost", "cold_reopen", "unicode_owner",
])
async def test_configured_erasure_settles_or_preserves_hydrated_media(
    sqlite_receipt_setup, jobs_manager, cleanup_case, tmp_path, monkeypatch,
):
    await _exercise_hydration_media_inventory(
        sqlite_receipt_setup, sqlite_receipt_setup, jobs_manager, "fresh", "sdk", tmp_path, monkeypatch,
        cleanup_case=cleanup_case,
    )


@pytest.mark.skipif(sys.platform != "darwin", reason="Hydration cleanup uses the qualified native APFS slot guards")
@pytest.mark.parametrize("case", [
    "metadata_live", "metadata_trash", "metadata_ack_lost", "metadata_late_journal", "metadata_duplicate",
    "metadata_late_trash", "metadata_late_duplicate", "metadata_deleted_before_apply", "metadata_deleted_after_apply",
    "metadata_terminal_catalog_change", "metadata_two_jobs",
])
async def test_retained_openwebui_hydration_metadata_cleanup(
    sqlite_receipt_setup, jobs_manager, case, tmp_path, monkeypatch,
):
    await _exercise_hydration_media_inventory(
        sqlite_receipt_setup, sqlite_receipt_setup, jobs_manager, "fresh", "sdk", tmp_path, monkeypatch,
        cleanup_case=case,
    )


@pytest.mark.skipif(sys.platform != "darwin", reason="Hydration cleanup uses the qualified native APFS slot guards")
@pytest.mark.parametrize("case", [
    "metadata_evolved_edited", "metadata_evolved_reprocess", "metadata_evolved_ack_lost",
    "metadata_evolved_replaced_structure", "metadata_evolved_stale_chunks", "metadata_evolved_historical_unbound",
    "metadata_evolved_chunk_clear", "metadata_evolved_chunk_ack_lost", "metadata_evolved_chunk_late_event",
    "metadata_evolved_chunk_structure", "metadata_evolved_chunk_duplicate_key",
])
async def test_evolved_openwebui_hydration_metadata_cleanup(
    sqlite_receipt_setup, jobs_manager, case, tmp_path, monkeypatch,
):
    await _exercise_hydration_media_inventory(
        sqlite_receipt_setup, sqlite_receipt_setup, jobs_manager, "fresh", "sdk", tmp_path, monkeypatch,
        cleanup_case=case,
    )


@pytest.mark.skipif(sys.platform != "darwin", reason="Hydration cleanup uses the qualified native APFS slot guards")
@pytest.mark.parametrize("case", [
    "metadata_embedded_ready", "metadata_embedded_jobs", "metadata_embedded_copied", "metadata_embedded_replay",
    "metadata_embedded_pending", "metadata_embedded_late_copy", "metadata_embedded_replaced", "metadata_embedded_unready",
    "metadata_embedded_array", "metadata_embedded_materialized", "metadata_embedded_late_publication",
    "metadata_embedded_legacy_receipt", "metadata_embedded_recreated", "metadata_embedded_detached_alias",
    "metadata_embedded_tombstone", "metadata_embedded_retry", "metadata_embedded_uncertain",
    "metadata_embedded_foreign_writer",
    "metadata_embedded_numeric", "metadata_embedded_ambiguous",
    "metadata_embedded_chunks_copied", "metadata_embedded_chunks_retry",
    "metadata_embedded_chunks_jobs", "metadata_embedded_chunks_pending",
])
async def test_embedding_backed_openwebui_hydration_metadata_cleanup(
    sqlite_receipt_setup, jobs_manager, case, tmp_path, monkeypatch,
):
    await _exercise_hydration_media_inventory(
        sqlite_receipt_setup, sqlite_receipt_setup, jobs_manager, "fresh", "sdk", tmp_path, monkeypatch,
        cleanup_case=case,
    )


@pytest.mark.skipif(sys.platform != "darwin", reason="Hydration cleanup uses the qualified native APFS slot guards")
@pytest.mark.parametrize(("retention", "retained_index"), [
    ("live", 0), ("live", 1), ("trash", 0), ("alias", 0),
    ("alias_ack_lost", 0), ("alias_removed", 0), ("alias_trashed", 0), ("alias_late_replacement", 0),
])
async def test_retained_hydration_copy_does_not_block_detached_sibling_cleanup(
    sqlite_receipt_setup, jobs_manager, retention, retained_index, tmp_path, monkeypatch,
):
    setup = sqlite_receipt_setup
    db, owner = setup["db"], setup["user_id"]
    qualify(db, monkeypatch)
    _configure_copy_stores(db, monkeypatch, tmp_path)
    service = ChatbookService(db.client_id, db, user_id_int=owner)
    character = db.add_character_card({"name": "Hydration retention"})
    conversation = db.add_conversation({"character_id": character, "title": "Imported attachments"})
    message = db.add_message({"conversation_id": conversation, "sender": "user", "content": "See both attachments."})
    data_root = tmp_path / "allowed" / "openwebui"
    uploads = data_root / "uploads"
    uploads.mkdir(parents=True)
    storage = tmp_path / "owned"
    monkeypatch.setenv("OPENWEBUI_HYDRATION_MEDIA_STORAGE_PATH", str(storage))
    monkeypatch.setenv("FILE_STORAGE_PATH", str(storage))
    _patch_allowed_roots(monkeypatch, data_root.parent)
    payloads = {"first": PDF_BYTES + b" first", "second": PDF_BYTES + b" second"}
    source_files = []
    for file_id, contents in payloads.items():
        filename = f"{file_id}.pdf"
        (uploads / filename).write_bytes(contents)
        source_files.append({
            "id": file_id, "filename": filename, "path": f"uploads/{filename}", "user_id": "ow-user", "hash": None,
        })
    _write_openwebui_hydration_db(data_root, files=source_files)
    db.add_message_metadata(message, extra={
        "openwebui_import": {"attachment_refs": [{"id": file_id} for file_id in payloads]},
    })

    app = _app(service, owner, jobs_manager)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/chatbooks/openwebui/hydration/jobs",
            json={"openwebui_data_root": str(data_root), "scope": {"conversation_ids": [conversation]}},
        )
        assert response.status_code == 200, response.text
    await _run_delivery(jobs_manager, "sdk", monkeypatch)
    job = jobs_manager.get_job(int(response.json()["job_id"]))
    assert job["status"] == "completed"
    accepted = service._get_import_job(job["payload"]["chatbooks_job_id"])
    inventory = accepted.metadata["openwebui_media_inventory_v1"]
    media_db = service._get_media_db()
    media_ids = [check_media_exists(media_db, url=f"openwebui://user/{owner}/file/{key}") for key in payloads]
    assert [media_db.get_media_by_id(i)["uuid"] for i in media_ids] == [row["media_uuid"] for row in inventory["created"]]
    retained_id, detached_id = media_ids[retained_index], media_ids[1 - retained_index]
    retained_file, detached_file = (media_db.get_media_file(i) for i in (retained_id, detached_id))
    retained_path, detached_path = (storage / item["storage_path"] for item in (retained_file, detached_file))
    retained_bytes = retained_path.read_bytes()
    retained_inode = retained_path.stat().st_ino
    retained_history, detached_history = (
        set(row.values()) for row in (inventory["created"][retained_index], inventory["created"][1 - retained_index])
    )
    assert media_db.mark_as_trash(detached_id)
    assert permanently_delete_item(media_db, detached_id, trash_only=True)
    retained_by_alias = retention.startswith("alias")
    if retention == "trash" or retained_by_alias:
        assert media_db.mark_as_trash(retained_id)
    if retained_by_alias:
        assert permanently_delete_item(media_db, retained_id, trash_only=True)
        independent_id, _, _ = media_db.add_media_with_keywords(
            url="https://example.test/library", title="Library", content="Independent content",
            media_type="pdf", owner_user_id=owner, visibility="personal",
        )
        media_db.insert_media_file(independent_id, "original", retained_file["storage_path"])
        independent_file = media_db.get_media_file(independent_id)

    receipt = await _accepted(setup, "mixed-hydration-retention")
    epoch = await ensure_chat_erasure_binding(receipt)
    if retention == "alias_ack_lost":
        def fail_ack(*args, **kwargs):
            raise ValueError("fixture lost alias acknowledgement")

        with monkeypatch.context() as patch:
            patch.setattr(native_import_residuals, "acknowledge_hydration_media_cleanup", fail_ack)
            with pytest.raises(ValueError, match="fixture lost alias acknowledgement"):
                await _drive_to(receipt, epoch, "verified")
        assert retained_path.read_bytes() == retained_bytes
        assert not detached_path.exists()
        assert (retained_history | detached_history).isdisjoint(
            entry["entity_uuid"] for entry in media_db.get_sync_log_entries()
        )
        _assert_detached_hydration_proofs(
            service, accepted, epoch.closed_epoch, {item["media_uuid"] for item in inventory["created"]},
        )
        epoch = await ensure_chat_erasure_binding(receipt)
    epoch, _ = await _drive_to(receipt, epoch, "verified")
    if not retained_by_alias:
        retained_version = get_document_version(media_db, retained_id)
        assert "hydration_job_id" not in json.loads(retained_version["safe_metadata"])
    assert retained_path.read_bytes() == retained_bytes
    assert not detached_path.exists()
    remaining = {entry["entity_uuid"] for entry in media_db.get_sync_log_entries()}
    if retained_by_alias:
        assert retained_history.isdisjoint(remaining)
        assert media_db.get_media_file(independent_id) == independent_file
    else:
        assert retained_history <= remaining
    assert detached_history.isdisjoint(remaining)
    assert await resolve_chat_erasure_outcome(receipt) is None

    if retention == "alias_trashed":
        assert media_db.mark_as_trash(independent_id)
        with pytest.raises(ValueError, match="native_erasure_hydration_media_retained"):
            await _drive_to(receipt, epoch, "reopened")
        assert retained_path.stat().st_ino == retained_inode
        assert retained_path.read_bytes() == retained_bytes
        assert media_db.get_media_file(independent_id) == independent_file
        assert await resolve_chat_erasure_outcome(receipt) is None
        return

    if retention == "alias_removed":
        media_db.soft_delete_media_file(independent_file["id"], hard_delete=True)
        with pytest.raises(ValueError, match="native_erasure_hydration_media_identity_mismatch"):
            await _drive_to(receipt, epoch, "reopened")
        assert retained_path.read_bytes() == retained_bytes
        assert await resolve_chat_erasure_outcome(receipt) is None
        media_db.insert_media_file(independent_id, "original", retained_file["storage_path"])
        independent_file = media_db.get_media_file(independent_id)
    if retention == "alias_late_replacement":
        reopen = type(db.native_erasure).reopen_verified
        moved = retained_path.with_suffix(".saved")

        def replace_before_commit(*args, **kwargs):
            result = reopen(*args, **kwargs)
            retained_path.rename(moved)
            retained_path.write_bytes(b"replacement")
            return result

        with monkeypatch.context() as patch:
            patch.setattr(type(db.native_erasure), "reopen_verified", replace_before_commit)
            with pytest.raises(ValueError, match="native_erasure_hydration_media_identity_mismatch"):
                await _drive_to(receipt, epoch, "reopened")
        assert moved.read_bytes() == retained_bytes
        assert retained_path.read_bytes() == b"replacement"
        assert media_db.get_media_file(independent_id) == independent_file
        assert await resolve_chat_erasure_outcome(receipt) is None
        return
    epoch = await ensure_chat_erasure_binding(receipt)
    detached_path.write_bytes(b"late copy")
    with pytest.raises(ValueError, match="native_erasure_hydration_media_identity_mismatch"):
        await _drive_to(receipt, epoch, "reopened")
    assert detached_path.read_bytes() == b"late copy"
    assert await resolve_chat_erasure_outcome(receipt) is None
    detached_path.unlink()

    epoch, _ = await _drive_to(receipt, await ensure_chat_erasure_binding(receipt), "reopened")
    assert retained_path.read_bytes() == retained_bytes
    assert retained_path.stat().st_ino == retained_inode
    if retained_by_alias:
        assert media_db.get_media_file(independent_id) == independent_file
    assert not detached_path.exists()
    assert (await resolve_chat_erasure_outcome(receipt))["completion_id"] == epoch.completion_id
    assert service._get_import_job(accepted.job_id).metadata == {
        "chat_erasure_terminal": receipt.subject.owner_namespace_id,
    }
    for file_id, contents in payloads.items():
        assert (uploads / f"{file_id}.pdf").read_bytes() == contents


async def test_unsupported_hydration_cleanup_profile_keeps_media_and_blocks_erasure(
    sqlite_receipt_setup, jobs_manager, tmp_path, monkeypatch,
):
    monkeypatch.setattr(openwebui_hydration, "supports_hydration_media_cleanup", lambda: False)
    await _exercise_hydration_media_inventory(
        sqlite_receipt_setup, sqlite_receipt_setup, jobs_manager, "fresh", "sdk", tmp_path, monkeypatch,
    )
