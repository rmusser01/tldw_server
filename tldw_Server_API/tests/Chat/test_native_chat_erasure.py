"""Exercise request-bound erasure through the configured owner and AuthNZ stores."""

import asyncio
import sys
from dataclasses import replace
from io import BytesIO
from threading import Event
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.AuthNZ.repos.data_subject_requests_repo import AuthnzDataSubjectRequestsRepo
from tldw_Server_API.app.core.Chat.native_chat_erasure import (
    ensure_chat_erasure_binding,
    resolve_chat_erasure_outcome,
    run_chat_erasure_phase,
)
from tldw_Server_API.tests.DB_Management.test_native_erasure_epochs import (
    complete,
    persisted_receipt,
    qualify,
)
from tldw_Server_API.tests.DB_Management.test_native_erasure_epochs import (
    sqlite_receipt_setup as sqlite_receipt_setup,
)

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


async def _accepted(setup, name):
    receipt = await persisted_receipt(setup, setup["db"], name)
    repo = AuthnzDataSubjectRequestsRepo(db_pool=setup["pool"])
    receipt = await repo.start_execution(receipt.request_id, expected_revision=receipt.revision)
    return await repo.claim_category(receipt.request_id, "chat_messages", expected_revision=receipt.revision)


async def test_configured_requests_join_one_original_epoch(sqlite_receipt_setup, monkeypatch):
    db = sqlite_receipt_setup["db"]
    qualify(db, monkeypatch)
    one = await _accepted(sqlite_receipt_setup, "first")
    two = await _accepted(sqlite_receipt_setup, "second")

    first = await ensure_chat_erasure_binding(one)
    assert await ensure_chat_erasure_binding(two) == await ensure_chat_erasure_binding(one) == first
    with db.transaction() as conn:
        assert conn.execute("SELECT COUNT(*) FROM native_chat_erasure_epochs").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM native_chat_erasure_requests").fetchone()[0] == 2


async def test_binding_requires_persisted_claim_and_exact_request(sqlite_receipt_setup, monkeypatch):
    db = sqlite_receipt_setup["db"]
    qualify(db, monkeypatch)
    original = db.capture_chat_write_admission()
    recorded = await persisted_receipt(sqlite_receipt_setup, db, "recorded")
    with pytest.raises(ValueError, match="native_erasure_request_not_running"):
        await ensure_chat_erasure_binding(recorded)
    running = await _accepted(sqlite_receipt_setup, "running")
    forged = replace(running, execution_id=uuid4().hex)
    with pytest.raises(ValueError, match="native_erasure_request_mismatch"):
        await ensure_chat_erasure_binding(forged)
    assert db.capture_chat_write_admission() == original


async def test_old_request_resolves_original_completion_during_later_erasure(sqlite_receipt_setup, monkeypatch):
    db = sqlite_receipt_setup["db"]
    qualify(db, monkeypatch)
    receipt = await _accepted(sqlite_receipt_setup, "original")
    bound = await ensure_chat_erasure_binding(receipt)
    verified = complete(db, bound)
    assert await resolve_chat_erasure_outcome(receipt) is None
    with db.transaction() as conn:
        db.native_erasure.reopen_verified(bound.closed_epoch, completion_id=verified.completion_id, conn=conn)
    fresh = db.capture_chat_write_admission()
    with db.transaction() as conn:
        db.require_chat_write_admission(fresh, conn=conn)
        chat = db.add_conversation({"character_id": None, "title": "new after reopen"}, conn=conn)
    following = await ensure_chat_erasure_binding(await _accepted(sqlite_receipt_setup, "later"))

    assert await resolve_chat_erasure_outcome(receipt) == {
        "status": "completed", "deleted_count": 0,
        "completion_id": verified.completion_id, "closed_epoch": bound.closed_epoch,
    }
    assert following.closed_epoch > bound.closed_epoch
    assert db.get_conversation_by_id(chat)["title"] == "new after reopen"


async def test_phase_call_cannot_switch_to_another_request_epoch(sqlite_receipt_setup, monkeypatch):
    db = sqlite_receipt_setup["db"]
    qualify(db, monkeypatch)
    receipt = await _accepted(sqlite_receipt_setup, "phase-bound")
    bound = await ensure_chat_erasure_binding(receipt)
    with pytest.raises(ValueError, match="native_erasure_phase_stale"):
        await run_chat_erasure_phase(receipt, closed_epoch=bound.closed_epoch + 1, expected_revision=bound.revision)
    with pytest.raises(ValueError, match="native_erasure_phase_stale"):
        await run_chat_erasure_phase(receipt, closed_epoch=bound.closed_epoch, expected_revision=bound.revision + 1)
    assert await ensure_chat_erasure_binding(receipt) == bound


def _configure_copy_stores(db, monkeypatch, tmp_path):
    from tldw_Server_API.app.core.DB_Management.ResearchSessionsDB import ResearchSessionsDB
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.app.core.Sync.v2.factory import configured_sync_v2_store_for_user

    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "chat-erasure-jobs.db"))
    monkeypatch.setenv("SYNC_V2_SQLITE_PATH", str(tmp_path / "chat-erasure-sync.db"))
    JobManager()
    configured_sync_v2_store_for_user(db.client_id)
    research = ResearchSessionsDB.for_user(db.client_id)
    research.create_session(
        owner_user_id=db.client_id, query="retained research", source_policy="public_web_only",
        autonomy_mode="balanced", limits_json={},
    )


async def _drive_to(receipt, epoch, phase):
    visited = {epoch.phase}
    for _ in range(16):
        if epoch.phase == phase:
            return epoch, visited
        epoch = await run_chat_erasure_phase(receipt, closed_epoch=epoch.closed_epoch, expected_revision=epoch.revision)
        visited.add(epoch.phase)
    pytest.fail(f"Erasure did not reach {phase} from {epoch.phase}")


async def test_configured_zero_candidate_erasure_runs_every_phase(sqlite_receipt_setup, monkeypatch, tmp_path):
    db = sqlite_receipt_setup["db"]
    qualify(db, monkeypatch)
    _configure_copy_stores(db, monkeypatch, tmp_path)
    chat = db.add_conversation({"character_id": None, "title": "original chat"})
    receipt = await _accepted(sqlite_receipt_setup, "zero-candidate")
    epoch = await ensure_chat_erasure_binding(receipt)
    epoch, visited = await _drive_to(receipt, epoch, "reopened")

    assert visited == {"purge", "redact_local", "settle_assets", "redact_settled", "verify", "verified", "reopened"}
    assert (await resolve_chat_erasure_outcome(receipt))["completion_id"] == epoch.completion_id
    assert db.get_conversation_by_id(chat) is None
    assert db.capture_chat_write_admission().epoch == epoch.closed_epoch


async def test_displaced_jobs_store_keeps_owner_closed(sqlite_receipt_setup, monkeypatch, tmp_path):
    db = sqlite_receipt_setup["db"]
    qualify(db, monkeypatch)
    _configure_copy_stores(db, monkeypatch, tmp_path)
    receipt = await _accepted(sqlite_receipt_setup, "missing-jobs-store")
    epoch = await ensure_chat_erasure_binding(receipt)
    epoch, _ = await _drive_to(receipt, epoch, "redact_local")
    store = tmp_path / "chat-erasure-jobs.db"
    store.rename(tmp_path / "displaced-jobs.db")

    with pytest.raises(ValueError, match="native_jobs_chat_copy_store_unavailable"):
        await run_chat_erasure_phase(receipt, closed_epoch=epoch.closed_epoch, expected_revision=epoch.revision)
    assert await ensure_chat_erasure_binding(receipt) == epoch
    assert await resolve_chat_erasure_outcome(receipt) is None
    assert not store.exists()


async def test_late_legacy_import_copy_blocks_owner_reopen(sqlite_receipt_setup, monkeypatch, tmp_path):
    from tldw_Server_API.app.core.Chatbooks.chatbook_models import ImportJob, ImportStatus
    from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService

    db = sqlite_receipt_setup["db"]
    qualify(db, monkeypatch)
    _configure_copy_stores(db, monkeypatch, tmp_path)
    legacy = ChatbookService(db.client_id, db, user_id_int=sqlite_receipt_setup["user_id"])
    receipt = await _accepted(sqlite_receipt_setup, "late-import-copy")
    epoch = await ensure_chat_erasure_binding(receipt)
    epoch, _ = await _drive_to(receipt, epoch, "verified")
    legacy._save_import_job(ImportJob(
        job_id="late-import", user_id=db.client_id, status=ImportStatus.FAILED,
        chatbook_path=str(tmp_path / "original.chatbook"), error_message="legacy managed chat copy",
    ))

    with pytest.raises(ValueError, match="native_erasure_import_copy_incomplete"):
        await run_chat_erasure_phase(receipt, closed_epoch=epoch.closed_epoch, expected_revision=epoch.revision)
    assert await ensure_chat_erasure_binding(receipt) == epoch
    assert await resolve_chat_erasure_outcome(receipt) is None


async def _accept_managed_import(db, owner, *, cancel=False, source_format="openwebui_json"):
    import httpx

    from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
    from tldw_Server_API.app.core.Jobs.manager import JobManager
    from tldw_Server_API.tests.Chatbooks.test_chatbooks_cancellation import _make_chatbook_bytes
    from tldw_Server_API.tests.Chatbooks.test_import_original_admission import _app, _openwebui_json

    manager = JobManager()
    service = ChatbookService(db.client_id, db, user_id_int=owner)
    service._core_jobs = manager
    app = _app(service, owner, manager)
    data = {"async_mode": "true", "source_format": source_format}
    if source_format == "chatbook":
        data["import_media"] = "false"
        data["import_embeddings"] = "false"
        file = ("uploaded.chatbook", _make_chatbook_bytes(), "application/zip")
    elif source_format == "openwebui_db":
        data["selected_openwebui_user_id"] = "source-user"
        file = ("uploaded.db", b"SQLite format 3\x00staged database", "application/octet-stream")
    else:
        file = ("uploaded.json", _openwebui_json("staged-erasure"), "application/json")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/chatbooks/import", data=data, files={"file": file},
        )
        assert response.status_code == 200 and response.json()["success"], response.text
        job_id = response.json()["job_id"]
        accepted = service._get_import_job(job_id)
        assert accepted is not None
        path = service._resolve_import_upload_path(accepted.chatbook_path)
        assert path.is_file()
        state = await client.get(f"/api/v1/chatbooks/import/jobs/{job_id}")
        assert state.status_code == 200 and state.json()["chatbook_path"] == file[0], state.text
        assert "managed_upload" not in state.json()["metadata"]
        if cancel:
            cancelled = await client.delete(f"/api/v1/chatbooks/import/jobs/{job_id}")
            assert cancelled.status_code == 200 and not path.exists(), cancelled.text
            assert service.delete_import_job(job_id)
    return service, job_id, path


@pytest.mark.parametrize("cancelled_before_erasure", [False, True])
async def test_configured_erasure_removes_managed_import_upload(
    sqlite_receipt_setup, monkeypatch, tmp_path, cancelled_before_erasure,
):
    db = sqlite_receipt_setup["db"]
    qualify(db, monkeypatch)
    _configure_copy_stores(db, monkeypatch, tmp_path)
    service, job_id, path = await _accept_managed_import(
        db, sqlite_receipt_setup["user_id"], cancel=cancelled_before_erasure,
    )
    unrelated = service.import_dir / "keep.json"
    unrelated.write_text("user-owned original")

    receipt = await _accepted(sqlite_receipt_setup, "managed-import-erasure")
    epoch = await ensure_chat_erasure_binding(receipt)
    epoch, _ = await _drive_to(receipt, epoch, "reopened")

    assert not path.exists()
    assert unrelated.read_text() == "user-owned original"
    assert (await resolve_chat_erasure_outcome(receipt))["completion_id"] == epoch.completion_id
    erased = service._get_import_job(job_id)
    assert erased is not None and erased.chatbook_path == "" and erased.status.value == "cancelled"
    assert erased.metadata["chat_erasure_terminal"] == receipt.subject.owner_namespace_id
    assert "managed_upload" not in erased.metadata


async def test_managed_import_erasure_waits_for_reader_and_refuses_replacement(
    sqlite_receipt_setup, monkeypatch, tmp_path,
):
    from tldw_Server_API.app.core.Chatbooks.managed_import_uploads import ManagedImportUpload, read_managed_import

    db = sqlite_receipt_setup["db"]
    qualify(db, monkeypatch)
    _configure_copy_stores(db, monkeypatch, tmp_path)
    service, job_id, path = await _accept_managed_import(db, sqlite_receipt_setup["user_id"])
    accepted = service._get_import_job(job_id)
    upload = ManagedImportUpload.from_metadata(accepted.metadata["managed_upload"], token=accepted.chatbook_path)
    receipt = await _accepted(sqlite_receipt_setup, "busy-managed-upload")
    epoch = await ensure_chat_erasure_binding(receipt)
    with read_managed_import(db.client_id, upload):
        with pytest.raises(ValueError, match="native_erasure_import_upload_busy"):
            await _drive_to(receipt, epoch, "settle_assets")
        assert path.is_file()

    original = path.with_name("displaced-original")
    path.rename(original)
    path.write_text("replacement")
    path.chmod(0o600)
    epoch = await ensure_chat_erasure_binding(receipt)
    with pytest.raises(ValueError, match="native_erasure_import_upload_identity_mismatch"):
        await _drive_to(receipt, epoch, "settle_assets")
    assert path.read_text() == "replacement" and original.is_file()
    assert service._get_import_job(job_id).chatbook_path == accepted.chatbook_path
    assert await resolve_chat_erasure_outcome(receipt) is None


async def test_managed_import_erasure_retries_after_removal_ack_is_lost(
    sqlite_receipt_setup, monkeypatch, tmp_path,
):
    from tldw_Server_API.app.core.Chatbooks.managed_import_uploads import ManagedImportDirectory

    db = sqlite_receipt_setup["db"]
    qualify(db, monkeypatch)
    _configure_copy_stores(db, monkeypatch, tmp_path)
    service, job_id, path = await _accept_managed_import(db, sqlite_receipt_setup["user_id"])
    receipt = await _accepted(sqlite_receipt_setup, "managed-upload-removal-retry")
    epoch = await ensure_chat_erasure_binding(receipt)
    remove = ManagedImportDirectory.remove

    def lose_ack(directory, upload, *, partial=False):
        assert remove(directory, upload, partial=partial) == 1
        raise ValueError("lost managed-upload acknowledgement")

    with monkeypatch.context() as patch:
        patch.setattr(ManagedImportDirectory, "remove", lose_ack)
        with pytest.raises(ValueError, match="lost managed-upload acknowledgement"):
            await _drive_to(receipt, epoch, "settle_assets")
    assert not path.exists()
    assert service._get_import_job(job_id).metadata["managed_upload"]

    epoch = await ensure_chat_erasure_binding(receipt)
    reopened, _ = await _drive_to(receipt, epoch, "reopened")
    assert reopened.completion_id and service._get_import_job(job_id).chatbook_path == ""


@pytest.mark.parametrize("replaced_directory", [False, True])
async def test_managed_import_inventory_rechecked_before_reopen(
    sqlite_receipt_setup, monkeypatch, tmp_path, replaced_directory,
):
    db = sqlite_receipt_setup["db"]
    qualify(db, monkeypatch)
    _configure_copy_stores(db, monkeypatch, tmp_path)
    _, _, path = await _accept_managed_import(db, sqlite_receipt_setup["user_id"])
    receipt = await _accepted(sqlite_receipt_setup, "managed-upload-reopen")
    epoch = await ensure_chat_erasure_binding(receipt)
    verified, _ = await _drive_to(receipt, epoch, "verified")
    assert not path.exists()
    root = path.parent.parent
    if replaced_directory:
        root.rename(root.with_name("displaced-staging"))
        root.mkdir(mode=0o700)
        blocker = "native_erasure_import_copy_incomplete"
    else:
        (root / "unregistered").write_text("unqualified source")
        blocker = "native_erasure_import_upload_inventory_unproven"

    with pytest.raises(ValueError, match=blocker):
        await run_chat_erasure_phase(receipt, closed_epoch=verified.closed_epoch, expected_revision=verified.revision)
    assert (await ensure_chat_erasure_binding(receipt)).phase == "verified"
    assert await resolve_chat_erasure_outcome(receipt) is None
    if not replaced_directory:
        assert (root / "unregistered").read_text() == "unqualified source"


@pytest.mark.parametrize("recovery", ["before_inode_binding", "partial_copy", "ordinary_maintenance"])
async def test_managed_import_recovers_unaccepted_staging_receipt(
    sqlite_receipt_setup, monkeypatch, tmp_path, recovery,
):
    from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
    from tldw_Server_API.app.core.Chatbooks.managed_import_uploads import (
        ManagedImportUploadError,
        stage_managed_import,
    )

    db, owner = sqlite_receipt_setup["db"], sqlite_receipt_setup["user_id"]
    qualify(db, monkeypatch)
    _configure_copy_stores(db, monkeypatch, tmp_path)
    service = ChatbookService(db.client_id, db, user_id_int=owner)
    admission = db.capture_chat_write_admission()

    class InterruptedUpload:
        def read(self, _size):
            with db.transaction(preserve_existing=True) as conn:
                assert conn.execute(
                    "SELECT 1 FROM import_jobs WHERE user_id=? AND status='staging' AND history_hidden",
                    (db.client_id,),
                ).fetchone()
            if getattr(self, "started", False):
                raise OSError("interrupted upload")
            self.started = True
            return b"partial staged chat"

    with monkeypatch.context() as patch:
        if recovery == "before_inode_binding":
            def fail_binding(*_args, **_kwargs):
                raise OSError("interrupted inode binding")

            patch.setattr(
                "tldw_Server_API.app.core.DB_Management.chacha.native_import_residuals.bind_import_upload_reservation",
                fail_binding,
            )
            with pytest.raises(ManagedImportUploadError, match="native_erasure_import_upload_unavailable"):
                stage_managed_import(db, admission, BytesIO(b"never written"), source_format="openwebui_json")
        else:
            # A process exit skips in-process cleanup but leaves the committed receipt.
            patch.setattr(
                "tldw_Server_API.app.core.DB_Management.chacha.native_import_residuals.discard_unaccepted_import_upload",
                lambda *_args: None,
            )
            with pytest.raises(ManagedImportUploadError, match="native_erasure_import_upload_unavailable"):
                stage_managed_import(db, admission, InterruptedUpload(), source_format="openwebui_json")
    staged, = service.temp_dir.glob("managed-imports/*/source")
    assert staged.read_bytes() == (b"" if recovery == "before_inode_binding" else b"partial staged chat")
    assert service.count_import_jobs() == 0
    if recovery == "ordinary_maintenance":
        with db.transaction() as conn:
            conn.execute("UPDATE import_jobs SET created_at='2000-01-01' WHERE user_id=? AND status='staging'", (db.client_id,))
        assert service.cleanup_import_orphans(batch_size=1) == 1
        assert not staged.parent.exists()
        return

    receipt = await _accepted(sqlite_receipt_setup, "managed-upload-before-acceptance")
    epoch = await ensure_chat_erasure_binding(receipt)
    reopened, _ = await _drive_to(receipt, epoch, "reopened")
    assert reopened.completion_id and not staged.parent.exists()


@pytest.mark.parametrize("source_format", ["chatbook", "openwebui_db"])
async def test_managed_import_erasure_removes_worker_scratch(
    sqlite_receipt_setup, monkeypatch, tmp_path, source_format,
):
    db = sqlite_receipt_setup["db"]
    qualify(db, monkeypatch)
    _configure_copy_stores(db, monkeypatch, tmp_path)
    if source_format == "chatbook":
        import fcntl
        from pathlib import Path

        from tldw_Server_API.app.core.Chatbooks.chatbook_validators import ChatbookValidator

        validate = ChatbookValidator.validate_zip_file

        def validate_under_lease(path):
            with Path(path).open("rb") as reader:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(reader.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return validate(path)

        monkeypatch.setattr(ChatbookValidator, "validate_zip_file", validate_under_lease)
    service, job_id, path = await _accept_managed_import(
        db, sqlite_receipt_setup["user_id"], source_format=source_format,
    )
    accepted = service._get_import_job(job_id)
    admission = service.restore_import_admission(accepted, owner_user_id=service.user_id)
    active = service._core_jobs.acquire_next_job(
        domain="chatbooks", queue="default", worker_id="interrupted-reader", lease_seconds=60,
    )
    assert active is not None
    assert service._claim_import_job(job_id, accepted=accepted, admission=admission, lease_id=active["lease_id"])
    if source_format == "chatbook":
        extracts = path.parent / "unpacked"
        extracts.mkdir()
        (extracts / "chat.json").write_text("extracted chat copy")
    else:
        for name in ("source-wal", "source-shm"):
            (path.parent / name).write_text("SQLite sidecar copy")
    receipt = await _accepted(sqlite_receipt_setup, "managed-worker-scratch")
    epoch = await ensure_chat_erasure_binding(receipt)
    reopened, _ = await _drive_to(receipt, epoch, "reopened")
    assert reopened.completion_id and not path.parent.exists()


async def test_configured_restricted_postgres_owner_erasure(
    sqlite_receipt_setup, pg_restricted_backend, monkeypatch, tmp_path,
):
    from psycopg.conninfo import make_conninfo

    from tldw_Server_API.app.core.Chat.native_chat_erasure import _settle_assets
    from tldw_Server_API.app.core.Chatbooks.managed_import_uploads import stage_managed_import
    from tldw_Server_API.app.core.config import load_comprehensive_config
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.DB_Management.content_backend import get_content_backend
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

    config = pg_restricted_backend.config
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgresql")
    monkeypatch.setenv("TLDW_CONTENT_PG_DSN", make_conninfo(
        host=config.pg_host, port=config.pg_port, dbname=config.pg_database,
        user=config.pg_user, password=config.pg_password,
    ))
    pool = sqlite_receipt_setup["pool"]
    user_id = await ensure_test_user(pool, "phase-owner-pg", "phase-owner-pg@example.test")
    db = CharactersRAGDB(
        DatabasePaths.get_chacha_db_path(user_id), str(user_id), owner_user_id=str(user_id),
        backend=get_content_backend(load_comprehensive_config()),
    )
    try:
        assert db.backend_type.value == "postgresql"
        _configure_copy_stores(db, monkeypatch, tmp_path)
        qualify(db, monkeypatch)
        service, import_id, staged = await _accept_managed_import(db, user_id)
        abandoned, reservation = stage_managed_import(
            db, db.capture_chat_write_admission(), BytesIO(b"abandoned upload"), source_format="openwebui_json",
        )
        with db.transaction() as conn:
            conn.execute(
                "UPDATE import_jobs SET created_at='2000-01-01' WHERE job_id=? AND user_id=?",
                (reservation.staging_job_id, db.client_id),
            )
        with chacha_operation(independent=True):
            # The maintenance loop keeps both scans on this checkout.
            assert service.cleanup_expired_exports() == 0
            assert service.cleanup_import_orphans(batch_size=1) == 1
        assert not abandoned.parent.exists()
        with chacha_operation(independent=True), db.transaction() as conn:
            assert conn.execute(
                "SELECT 1 FROM import_jobs WHERE job_id=? AND user_id=?",
                (reservation.staging_job_id, db.client_id),
            ).fetchone() is None
        chat = db.add_conversation({"character_id": None, "title": "PostgreSQL owner chat"})
        receipt = await _accepted({"pool": pool, "db": db, "user_id": user_id}, "configured-pg-erasure")
        bound = await ensure_chat_erasure_binding(receipt)
        ready, _ = await _drive_to(receipt, bound, "redact_settled")
        assert not staged.exists()
        assert service._get_import_job(import_id).chatbook_path == ""
        entered, resume = Event(), Event()
        original_redact = type(db.native_erasure).redact_settled_operations

        def before_operation_locks(store, *args, **kwargs):
            entered.set()
            assert resume.wait(timeout=15)
            return original_redact(store, *args, **kwargs)

        with monkeypatch.context() as hooks:
            hooks.setattr(type(db.native_erasure), "redact_settled_operations", before_operation_locks)
            phase = asyncio.create_task(asyncio.to_thread(lambda: asyncio.run(_settle_assets(db, receipt, ready, pool))))
            try:
                assert await asyncio.to_thread(entered.wait, 15)
                with chacha_operation(independent=True), db.transaction() as conn:
                    row = conn.execute(
                        "SELECT state FROM native_chat_owner_lifecycle WHERE client_id=? FOR UPDATE NOWAIT",
                        (db.client_id,),
                    ).fetchone()
                    assert row["state"] == "erasing"
            finally:
                resume.set()
                verified_next = await phase
        reopened, _ = await _drive_to(receipt, verified_next, "reopened")
        assert (await resolve_chat_erasure_outcome(receipt))["completion_id"] == reopened.completion_id
        assert db.get_conversation_by_id(chat) is None
    finally:
        db.close_all_connections()


@pytest.mark.skipif(sys.platform != "darwin", reason="registered file proof covers local Darwin APFS")
@pytest.mark.parametrize("displace_at", [None, "verify", "verified", "unknown_upload"])
async def test_verifier_rechecks_registered_bytes_after_chat_graph_erasure(
    sqlite_receipt_setup, monkeypatch, tmp_path, displace_at,
):
    from PIL import Image

    from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import (
        AuthnzNativeStorageRepo,
        NativeStorageUnavailable,
    )
    from tldw_Server_API.app.services.storage_quota_service import StorageQuotaService
    from tldw_Server_API.tests.Chat.test_native_storage_configured_inventory import (
        _enroll,
        _publish_inventory_candidate,
        _subject,
    )

    db = sqlite_receipt_setup["db"]
    _configure_copy_stores(db, monkeypatch, tmp_path)
    pool = sqlite_receipt_setup["pool"]
    native, quota = AuthnzNativeStorageRepo(pool), StorageQuotaService(pool)
    subject = await _subject(native, db)
    authority = await _enroll(native, db)
    with BytesIO() as image:
        Image.new("RGB", (1, 1), "blue").save(image, format="PNG")
        transfer, _, _ = await _publish_inventory_candidate(db, native, subject, quota, image.getvalue())
    with db.transaction() as conn:
        conn.execute(
            "UPDATE native_chat_operations SET lease_expires_at=? WHERE client_id=? AND operation_id=("
            "SELECT operation_id FROM native_chat_asset_candidates WHERE client_id=? AND candidate_id=?)",
            ("2000-01-01T00:00:00+00:00", db.client_id, db.client_id, transfer["candidate_id"]),
        )
    qualify(db, monkeypatch)
    receipt = await _accepted(sqlite_receipt_setup, "with-registered-asset")
    epoch = await ensure_chat_erasure_binding(receipt)
    epoch, _ = await _drive_to(receipt, epoch, "verified" if displace_at == "verified" else "verify")

    anchor = authority.root / ".native" / "erased" / (transfer["storage_namespace_id"] + ".json")
    assert anchor.is_file()
    if displace_at:
        if displace_at == "unknown_upload":
            (authority.root / "_uploads" / "unaccounted").write_bytes(b"cannot certify physical absence")
        else:
            anchor.rename(anchor.with_name("displaced.json"))
        with pytest.raises(NativeStorageUnavailable, match="native_storage_identity_mismatch"):
            await run_chat_erasure_phase(receipt, closed_epoch=epoch.closed_epoch, expected_revision=epoch.revision)
        assert await ensure_chat_erasure_binding(receipt) == epoch
        assert await resolve_chat_erasure_outcome(receipt) is None
    else:
        reopened, _ = await _drive_to(receipt, epoch, "reopened")
        assert reopened.completion_id == (await resolve_chat_erasure_outcome(receipt))["completion_id"]
        assert await quota.native_usage(subject.user_id) == {"bytes": 0, "count": 0}
