"""The API-startup worker honors the original OpenWebUI import delivery."""

import asyncio
import json
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.Character_Chat import chacha_db_provider as provider
from tldw_Server_API.app.core.Chatbooks.chatbook_models import ImportStatus
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.Chatbooks.services import jobs_worker
from tldw_Server_API.app.services import core_jobs_worker
from tldw_Server_API.tests.Chatbooks.test_import_original_admission import (
    _run_delivery,
)
from tldw_Server_API.tests.Chatbooks.test_import_original_admission import (
    jobs_manager as jobs_manager,
)
from tldw_Server_API.tests.Chatbooks.test_import_original_admission import (
    owner_runtime as owner_runtime,
)
from tldw_Server_API.tests.Chatbooks.test_import_original_admission import (
    sqlite_receipt_setup as sqlite_receipt_setup,
)
from tldw_Server_API.tests.Chatbooks.test_openwebui_db_import_adapter import _write_openwebui_db

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
QUESTION = "What is Rowan Observatory's telescope called?"
ANSWER = "The telescope is Selene."


@pytest.fixture()
def service(sqlite_receipt_setup, jobs_manager):
    db, owner = sqlite_receipt_setup["db"], sqlite_receipt_setup["user_id"]
    db.add_character_card({"name": "Rowan import assistant"})
    service = ChatbookService(db.client_id, db, user_id_int=owner)
    service._core_jobs = jobs_manager
    return service


async def _submit(service, source, source_format):
    manager = service._core_jobs
    admission = await provider.capture_owner_chat_write_admission(service.user_id_int, service.db)
    key = str(uuid4())
    ok, message, accepted = await service.import_chatbook(
        str(source), source_format=source_format, selected_openwebui_user_id="ow-user",
        async_mode=True, admission=admission, request_id=key,
    )
    assert ok, message  # nosec B101 -- Verify actual queue acceptance.
    job = manager.get_job_or_archived_by_idempotency_key(
        idempotency_key=f"chatbooks:import:{key}", domain="chatbooks", queue="default",
        job_type="import", owner_user_id=service.user_id,
    )
    return accepted, job


async def _consume(service, queued, monkeypatch):
    await _run_delivery(service._core_jobs, "core", monkeypatch)
    return service._core_jobs.get_job(queued["id"])


def _redeliver(manager, first):
    return manager.fail_job(
        first["id"], error="redeliver after lost worker", retryable=True, backoff_seconds=0,
        worker_id=first["worker_id"], lease_id=first["lease_id"], completion_token=first["lease_id"],
        expected_uuid=first["uuid"],
    )


def source_chat():
    return {
        "title": "S02 startup Rowan",
        "history": {
            "currentId": "a",
            "messages": {
                "q": {"id": "q", "role": "user", "content": QUESTION, "timestamp": 1700000000, "childrenIds": ["a"]},
                "a": {"id": "a", "role": "assistant", "content": ANSWER, "timestamp": 1700000001, "parentId": "q"},
            },
        },
    }


@pytest.mark.parametrize("source_format", ["openwebui_json", "openwebui_db"])
async def test_startup_import_routes_actual_source_format(service, monkeypatch, source_format):
    source = service.temp_dir / ("rowan.json" if source_format == "openwebui_json" else "webui.db")
    if source_format == "openwebui_json":
        source.write_text(json.dumps([{"id": "source-rowan", "chat": source_chat()}]))
    else:
        _write_openwebui_db(
            source,
            users=[{"id": "ow-user", "name": "Alice", "email": "alice@example.test"}],
            chats=[{"id": "source-rowan", "user_id": "ow-user", "title": "S02 startup Rowan", "chat": source_chat()}],
        )
    accepted, queued = await _submit(service, source, source_format)
    terminal = await _consume(service, queued, monkeypatch)
    assert terminal["status"] == "completed", terminal  # nosec B101 -- Actual source must reach its parser.
    final = service._get_import_job(accepted)
    assert final.status is ImportStatus.COMPLETED  # nosec B101 -- Public child outcome.
    assert (
        final.total_items,
        final.processed_items,
        final.successful_items,
        final.failed_items,
        final.skipped_items,
    ) == (1, 1, 1, 0, 0)  # nosec B101 -- Progress uses chats, not messages.
    conversations = service.db.search_conversations_by_title("S02 startup Rowan")
    assert len(conversations) == 1  # nosec B101 -- One source, one destination.
    messages = service.db.get_messages_for_conversation(conversations[0]["id"])
    assert [row["content"] for row in messages] == [QUESTION, ANSWER]  # nosec B101 -- Exact source data survives.
    assert not source.exists()  # nosec B101 -- Clean up the admitted temporary upload.


async def test_startup_claimed_invalid_db_upload_fails_and_removes_only_original(service, monkeypatch):
    source = service.temp_dir / "invalid.db"
    source.write_bytes(b"not an SQLite database")
    decoy = service.temp_dir / "unrelated.db"
    decoy.write_bytes(b"preserve this file")
    accepted_id, queued = await _submit(service, source, "openwebui_db")

    terminal = await _consume(service, queued, monkeypatch)

    assert terminal["status"] == "failed", terminal  # nosec B101 -- Invalid source cannot complete.
    accepted = service._get_import_job(accepted_id)
    assert accepted.status is ImportStatus.FAILED  # nosec B101 -- Record the genuine claimed validation failure.
    assert accepted.started_at is not None  # nosec B101 -- Worker claimed it before validation.
    assert not source.exists()  # nosec B101 -- Clean up the admitted source.
    assert decoy.read_bytes() == b"preserve this file"  # nosec B101 -- Preserve unrelated files.


@pytest.mark.parametrize(
    "first_status,expected_error",
    [(ImportStatus.IN_PROGRESS, "native_import_interrupted"), (ImportStatus.FAILED, "OpenWebUI source failed")],
)
async def test_startup_redelivery_settles_original_failure_without_running_again(
    service, monkeypatch, first_status, expected_error,
):
    source = service.temp_dir / "interrupted.json"
    source.write_text(json.dumps([{"id": "interrupted", "chat": source_chat()}]))
    manager = service._core_jobs
    accepted_id, queued = await _submit(service, source, "openwebui_json")
    first = manager.acquire_next_job(
        domain="chatbooks", queue="default", lease_seconds=60, worker_id="first-worker",
    )
    if first_status is ImportStatus.IN_PROGRESS:
        run_import = Mock(side_effect=RuntimeError("Worker interrupted after claim"))
    else:
        run_import = Mock(return_value=(False, expected_error, {}))
    monkeypatch.setattr(ChatbookService, "import_openwebui_json", run_import)
    with pytest.raises((RuntimeError, jobs_worker.ChatbooksJobError)):
        await jobs_worker._handle_job(first, jobs_manager=manager)
    accepted = service._get_import_job(accepted_id)
    assert accepted.status is first_status  # nosec B101 -- Simulate a crash or missing Jobs settlement.
    assert _redeliver(manager, first)  # nosec B101 -- A later lease acquires the same registered delivery.

    terminal = await _consume(service, queued, monkeypatch)

    assert terminal["status"] == "failed", terminal  # nosec B101 -- Redelivery cannot complete or keep retrying.
    assert terminal["last_error"] == expected_error  # nosec B101 -- Bounded terminal failure.
    recovered = service._get_import_job(accepted_id)
    assert recovered.status is ImportStatus.FAILED  # nosec B101 -- Original child agrees with Jobs.
    assert recovered.started_at == accepted.started_at  # nosec B101 -- Preserve initial claim.
    assert source.exists() == (first_status is ImportStatus.IN_PROGRESS)  # nosec B101 -- Keep ambiguous source.
    run_import.assert_called_once()


async def test_lease_lost_before_import_claim_leaves_original_pending(service, monkeypatch):
    source = service.temp_dir / "lease-lost.json"
    source.write_text(json.dumps([{"id": "lease-lost", "chat": source_chat()}]))
    manager = service._core_jobs
    accepted_id, queued = await _submit(service, source, "openwebui_json")
    first = manager.acquire_next_job(domain="chatbooks", queue="default", lease_seconds=60, worker_id="paused")
    verify = manager.verify_chat_copy_delivery
    released = False

    def release_after_verify(*args, **kwargs):
        nonlocal released
        verify(*args, **kwargs)
        if not released:
            released = manager.release_job(
                first["id"], worker_id=first["worker_id"], lease_id=first["lease_id"],
            )

    with monkeypatch.context() as patch:
        patch.setattr(manager, "verify_chat_copy_delivery", release_after_verify)
        with pytest.raises(jobs_worker.WorkerLeaseLost):
            await jobs_worker._handle_job(first, jobs_manager=manager)

    assert released  # nosec B101 -- Live lease ended between load and the guarded claim.
    original = service._get_import_job(accepted_id)
    assert original.status is ImportStatus.PENDING  # nosec B101 -- The old lease could not claim or execute.
    assert source.is_file()  # nosec B101 -- Source remains available to the next lease.
    terminal = await _consume(service, queued, monkeypatch)
    assert terminal["status"] == "completed", terminal  # nosec B101 -- The real later lease can claim.


async def test_interruption_settlement_preserves_racing_original_completion(service, monkeypatch):
    source = service.temp_dir / "completed-during-recovery.json"
    source.write_text(json.dumps([{"id": "racing", "chat": source_chat()}]))
    manager = service._core_jobs
    accepted_id, queued = await _submit(service, source, "openwebui_json")
    first = manager.acquire_next_job(domain="chatbooks", queue="default", lease_seconds=60, worker_id="racing")
    monkeypatch.setattr(
        ChatbookService, "import_openwebui_json", Mock(side_effect=RuntimeError("original result interrupted")),
    )
    with pytest.raises(RuntimeError, match="original result interrupted"):
        await jobs_worker._handle_job(first, jobs_manager=manager)
    assert _redeliver(manager, first)  # nosec B101 -- Recover via a distinct real lease.

    save = ChatbookService._save_import_job

    def complete_before_failure(self, attempted):
        if attempted.error_message == "native_import_interrupted":
            original = self._get_import_job(accepted_id)
            original.status = ImportStatus.COMPLETED
            assert save(self, original)  # nosec B101 -- Prior callback won the durable terminal update.
        return save(self, attempted)

    monkeypatch.setattr(ChatbookService, "_save_import_job", complete_before_failure)
    terminal = await _consume(service, queued, monkeypatch)

    assert terminal["status"] == "completed", terminal  # nosec B101 -- Reconcile the actual original outcome.
    assert service._get_import_job(accepted_id).status is ImportStatus.COMPLETED  # nosec B101 -- No CAS overwrite.


async def test_startup_retries_an_interruption_before_claim(service, monkeypatch):
    source = service.temp_dir / "before-claim.json"
    source.write_text(json.dumps([{"id": "before-claim", "chat": source_chat()}]))
    accepted_id, queued = await _submit(service, source, "openwebui_json")
    with monkeypatch.context() as patch:
        patch.setattr(
            service._core_jobs, "verify_chat_copy_delivery", Mock(side_effect=TimeoutError("jobs catalog busy")),
        )
        deferred = await _consume(service, queued, patch)

    assert deferred["status"] == "queued", deferred  # nosec B101 -- A temporary verification failure remains retryable.
    accepted = service._get_import_job(accepted_id)
    assert accepted.status is ImportStatus.PENDING  # nosec B101 -- The failed lease never reached the claim.
    assert source.is_file()  # nosec B101 -- The next verified lease can still read its accepted input.
    completed = await _consume(service, queued, monkeypatch)
    assert completed["status"] == "completed", completed  # nosec B101 -- Real healthy retry.
    assert not source.exists()  # nosec B101 -- Successful delivery cleans its input.


@pytest.mark.parametrize("retryable,backoff", [(True, 7), (False, 1)])
async def test_startup_delegated_failures_keep_typed_retry_and_authority(monkeypatch, retryable, backoff):
    refused = jobs_worker.ChatbooksJobError("controlled claim refusal", retryable=retryable, backoff_seconds=backoff)
    monkeypatch.setattr(jobs_worker, "_handle_accepted_job", AsyncMock(side_effect=refused))
    manager = Mock()
    manager.get_job.return_value = {"status": "processing"}
    started = asyncio.Event()

    async def renew(_job_id):
        return asyncio.create_task(started.wait())

    await core_jobs_worker._run_accepted_chatbook_job(
        {"id": 42, "uuid": "startup-source-job"}, manager, "cb-core-worker", "source-lease", renew,
    )
    manager.fail_job.assert_called_once_with(
        42, error="controlled claim refusal", retryable=retryable, backoff_seconds=backoff,
        worker_id="cb-core-worker", lease_id="source-lease", completion_token="source-lease",
        expected_uuid="startup-source-job",
    )
    manager.complete_job.assert_not_called()


@pytest.mark.parametrize("when", ["before_claim", "during_import"])
async def test_startup_cancellation_never_completes(service, monkeypatch, when):
    source = service.temp_dir / "cancellation.json"
    source.write_text(json.dumps([{"id": "cancelled-chat", "chat": source_chat()}]))
    accepted, queued = await _submit(service, source, "openwebui_json")
    manager = service._core_jobs
    cancelled = []

    def cancel():
        cancelled.append(service.cancel_import_job(accepted))

    if when == "before_claim":
        acquire = manager.acquire_next_job

        def acquire_with_cancel(**kwargs):
            job = acquire(**kwargs)
            if job is not None:
                cancel()
            return job

        monkeypatch.setattr(manager, "acquire_next_job", acquire_with_cancel)
    else:
        execute = ChatbookService.import_openwebui_json

        def execute_with_cancel(self, *args, **kwargs):
            result = execute(self, *args, **kwargs)
            cancel()
            return result

        monkeypatch.setattr(ChatbookService, "import_openwebui_json", execute_with_cancel)

    terminal = await _consume(service, queued, monkeypatch)
    assert cancelled == [True]  # nosec B101 -- The actual Jobs row received cancellation.
    assert terminal["status"] == "cancelled", terminal  # nosec B101 -- No completion after cancellation.
    final = service._get_import_job(accepted)
    assert final.status is ImportStatus.CANCELLED  # nosec B101 -- Public child agrees with Jobs.
    assert (final.started_at is None) == (when == "before_claim")  # nosec B101 -- No pre-claim work.
    assert not source.exists()  # nosec B101 -- Cleanup is scoped to the accepted upload.


@pytest.mark.parametrize("source_format", ["openwebui_json", "openwebui_db"])
async def test_startup_partial_openwebui_import_is_truthfully_failed(service, monkeypatch, source_format):
    invalid = {
        "title": "S02 unsupported chat",
        "history": {
            "currentId": "tool",
            "messages": {"tool": {"id": "tool", "role": "tool", "content": "not an importable user or assistant turn"}},
        },
    }
    source = service.temp_dir / ("partial.json" if source_format == "openwebui_json" else "partial.db")
    if source_format == "openwebui_json":
        source.write_text(json.dumps([{"id": "valid", "chat": source_chat()}, {"id": "invalid", "chat": invalid}]))
    else:
        _write_openwebui_db(
            source,
            users=[{"id": "ow-user", "name": "Alice", "email": "alice@example.test"}],
            chats=[
                {"id": "valid", "user_id": "ow-user", "title": "S02 startup Rowan", "chat": source_chat()},
                {"id": "invalid", "user_id": "ow-user", "title": "S02 unsupported chat", "chat": invalid},
            ],
        )
    accepted, queued = await _submit(service, source, source_format)
    terminal = await _consume(service, queued, monkeypatch)
    assert terminal["status"] == "failed", terminal  # nosec B101 -- Partial failure cannot complete.
    assert not source.exists()  # nosec B101 -- Failed work only removes the accepted upload.
    final = service._get_import_job(accepted)
    assert final.status is ImportStatus.FAILED  # nosec B101 -- Public child agrees with Jobs failure.
    assert (
        final.total_items,
        final.processed_items,
        final.successful_items,
        final.failed_items,
        final.skipped_items,
    ) == (2, 2, 1, 1, 0)  # nosec B101 -- Preserve honest partial counts.
    assert final.metadata["imported_items"] == {"conversation": 1}  # nosec B101 -- Disclose retained successful content.
    assert final.warnings and final.error_message  # nosec B101 -- Explain recoverable failure.
    assert len(service.db.search_conversations_by_title("S02 startup Rowan")) == 1  # nosec B101 -- Successful source survives.
    assert service.db.search_conversations_by_title("S02 unsupported chat") == []  # nosec B101 -- Failed chat leaves no shell.
    corrected = source_chat()
    corrected["title"] = "S02 recovered chat"
    if source_format == "openwebui_json":
        source.write_text(json.dumps([{"id": "valid", "chat": source_chat()}, {"id": "invalid", "chat": corrected}]))
    else:
        _write_openwebui_db(
            source,
            users=[{"id": "ow-user", "name": "Alice", "email": "alice@example.test"}],
            chats=[
                {"id": "valid", "user_id": "ow-user", "title": "S02 startup Rowan", "chat": source_chat()},
                {"id": "invalid", "user_id": "ow-user", "title": "S02 recovered chat", "chat": corrected},
            ],
        )
    retry, queued = await _submit(service, source, source_format)
    repaired = await _consume(service, queued, monkeypatch)
    assert repaired["status"] == "completed", repaired  # nosec B101 -- A new request can recover.
    completed = service._get_import_job(retry)
    assert (
        completed.total_items,
        completed.processed_items,
        completed.successful_items,
        completed.failed_items,
        completed.skipped_items,
    ) == (2, 2, 1, 0, 1)  # nosec B101 -- Existing success is skipped, not duplicated.
    assert service._get_import_job(accepted).status is ImportStatus.FAILED  # nosec B101 -- Original failure remains in history.
    assert len(service.db.search_conversations_by_title("S02 startup Rowan")) == 1  # nosec B101 -- Original chat remains singular.
    assert len(service.db.search_conversations_by_title("S02 recovered chat")) == 1  # nosec B101 -- Recovery adds exactly the missing chat.


@pytest.mark.parametrize("consumer", ["sdk", "core"])
async def test_worker_preserves_durable_cancellation_without_jobs_flag(service, monkeypatch, consumer):
    source = service.temp_dir / "linked.json"
    source.write_text(json.dumps([{"id": "cancelled-chat", "chat": source_chat()}]))
    accepted_id, queued = await _submit(service, source, "openwebui_json")
    accepted = service._get_import_job(accepted_id)
    accepted.status = ImportStatus.CANCELLED
    service._save_import_job(accepted)

    await _run_delivery(service._core_jobs, consumer, monkeypatch)
    terminal = service._core_jobs.get_job(queued["id"])
    assert terminal["status"] == "cancelled", terminal  # nosec B101 -- Cancelled child cannot complete.


async def test_startup_requeued_job_is_not_dispatched_or_finalized():
    manager = Mock()
    manager.get_job.return_value = {"status": "queued"}
    renew = AsyncMock()

    await core_jobs_worker._run_accepted_chatbook_job(
        {"id": 42, "uuid": "startup-source-job"}, manager, "cb-core-worker", "source-lease", renew,
    )
    renew.assert_not_called()
    manager.complete_job.assert_not_called()
    manager.fail_job.assert_not_called()


async def test_startup_archive_preserves_progress_and_restore_defaults(service, monkeypatch):
    source = service.temp_dir / "full-account.chatbook"
    source.write_bytes(b"archive fixture")
    restore = Mock(return_value=(
        True, "restored", {"imported_items": {"media": 1, "embedding": 1}, "warnings": ["restore warning"]},
    ))
    monkeypatch.setattr(ChatbookService, "_import_chatbook_sync", restore)
    accepted_id, queued = await _submit(service, source, "chatbook")
    accepted = service._get_import_job(accepted_id)
    accepted.warnings = ["queued with archive warning"]
    service._save_import_job(accepted)

    terminal = await _consume(service, queued, monkeypatch)

    assert terminal["status"] == "completed", terminal  # nosec B101 -- Worker completed the actual Jobs row.
    assert restore.call_args.args[-2:] == (True, True)  # nosec B101 -- Omitted archive options preserve media and embeddings.
    assert restore.call_args.kwargs["admission"] == service.db.capture_chat_write_admission()  # nosec B101 -- Original provenance survived dispatch.
    final = service._get_import_job(accepted_id)
    assert final.status is ImportStatus.COMPLETED  # nosec B101 -- Public progress is terminal.
    assert final.progress_percentage == 100  # nosec B101 -- Complete progress.
    assert (final.total_items, final.processed_items) == (2, 2)  # nosec B101 -- Preserve restore counts.
    assert final.warnings == ["queued with archive warning", "restore warning"]  # nosec B101 -- Preserve warnings across completion.
    assert final.metadata["imported_items"] == {"media": 1, "embedding": 1}  # nosec B101 -- Preserve result breakdown.
