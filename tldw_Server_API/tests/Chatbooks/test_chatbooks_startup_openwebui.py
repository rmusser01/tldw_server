"""The normal API-startup worker must honor advertised non-archive Jobs."""

import asyncio
import base64
import json
from time import monotonic
from types import SimpleNamespace
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.Chatbooks.chatbook_models import ImportJob, ImportStatus
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.services import core_jobs_worker
from tldw_Server_API.app.services.lifecycle_worker_engine import LifecycleWorkerEngine
from tldw_Server_API.app.services.lifecycle_worker_specs import WorkerLifecycleContext
from tldw_Server_API.app.services.startup_primary_jobs_pollers import provide_primary_jobs_worker_specs
from tldw_Server_API.tests.Chatbooks.test_openwebui_db_import_adapter import _write_openwebui_db
from tldw_Server_API.tests.Chatbooks.test_openwebui_hydration_service import _write_openwebui_hydration_db

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
LEASE_RECEIPT = "source-lease"
QUESTION = "What is Rowan Observatory's telescope called?"
ANSWER = "The telescope is Selene."
IMAGE = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=")


@pytest.fixture
def worker_ledger(tmp_path, monkeypatch):
    """Let startup and the observing client open the same isolated Jobs file independently."""
    path = tmp_path / "jobs.db"
    monkeypatch.delenv("JOBS_DB_URL", raising=False)
    monkeypatch.setenv("JOBS_DB_PATH", str(path))
    monkeypatch.setenv("JOBS_ENFORCE_LEASE_ACK", "1")
    manager = JobManager()
    assert manager.backend == "sqlite" and manager.db_path == path
    assert manager.should_enforce_leases()
    return manager


@pytest.fixture()
def service(tmp_path, monkeypatch, worker_ledger):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    monkeypatch.setenv("OPENWEBUI_HYDRATION_MEDIA_STORAGE_PATH", str(tmp_path / "hydration-files"))
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    path = DatabasePaths.get_chacha_db_path("101")
    assert path.resolve().is_relative_to(tmp_path.resolve())
    db = CharactersRAGDB(db_path=str(path), client_id="101")
    assert db.backend_type.value == "sqlite"
    db.add_character_card({"name": "Rowan import assistant"})
    result = ChatbookService(user_id="101", user_id_int=101, db=db)
    assert result._jobs_db_path == worker_ledger.db_path
    assert result._jobs_adapter._jm.db_path == worker_ledger.db_path
    assert result._jobs_adapter._jm is not worker_ledger
    result.temp_dir = tmp_path / "uploads"
    result.import_dir = tmp_path / "imports"
    result.temp_dir.mkdir()
    result.import_dir.mkdir()
    try:
        yield result
    finally:
        if result._media_db is not None:
            result._media_db.close_connection()
        db.close_all_connections()


async def run_startup(
    service, payload, monkeypatch, *, job_type="import", cancel_after=None, core_status="processing",
    lose_lease=False, accept_completion=True, accept_failure=True, failure_status="queued", lease_id=LEASE_RECEIPT,
):
    from contextlib import nullcontext

    stop = asyncio.Event()
    outcomes = []
    reads = 0
    failed = False
    job = {
        "id": 42,
        "uuid": "startup-source-job",
        "owner_user_id": "101",
        "job_type": job_type,
        "payload": payload,
        "lease_id": lease_id,
        "lease_deadline_monotonic": monotonic() + 60,
    }

    class Jobs:
        def acquire_next_job(self, **_kwargs):
            return job

        def get_job(self, _job_id):
            nonlocal reads
            reads += 1
            if failed:
                return {
                    "status": failure_status,
                    "uuid": job["uuid"],
                    "completion_token": lease_id if failure_status in {"failed", "quarantined"} else None,
                }
            if core_status != "processing":
                stop.set()
            return {
                "status": core_status,
                "cancel_requested_at": "now" if cancel_after is not None and reads >= cancel_after else None,
            }

        def get_job_or_archived_by_uuid(self, source, *, domain, owner_user_id):
            if (source, domain, owner_user_id) == (job["uuid"], "chatbooks", job["owner_user_id"]):
                return {**job, **self.get_job(job["id"])}

        def lock_terminal_job(self, job_id, source, status):
            return nullcontext(
                failed and status in {"failed", "quarantined"}
                and (job_id, source, status) == (job["id"], job["uuid"], failure_status)
            )

        def lock_live_lease(self, job_id, _lease, *, cancel_requested=False, cancelled_uuid=None):
            if lose_lease and any((service.import_dir / ".jobs").glob("*/result.json")):
                stop.set()
                return nullcontext(False)
            row = self.get_job(job_id)
            return nullcontext(row["status"] == "processing" and bool(row["cancel_requested_at"]) == cancel_requested)

        def renew_live_lease(self, *_args, **_kwargs):
            return True

        def complete_job(self, job_id, **kwargs):
            outcomes.append(("completed", job_id, kwargs))
            stop.set()
            return accept_completion

        def fail_job(self, job_id, **kwargs):
            nonlocal failed
            failed = accept_failure
            outcomes.append(("failed", job_id, kwargs))
            stop.set()
            return accept_failure

        def finalize_cancelled(self, job_id, **kwargs):
            outcomes.append(("cancelled", job_id, kwargs))
            stop.set()
            return True

        def renew_owned_job_lease(self, *_args, **_kwargs):
            return monotonic() + 60

    monkeypatch.setattr(service, "_core_jobs", Jobs(), raising=False)
    monkeypatch.setattr(core_jobs_worker, "JobManager", Jobs)
    monkeypatch.setattr(core_jobs_worker, "_build_chacha_db_for_user", lambda _owner: service.db)
    monkeypatch.setattr(core_jobs_worker, "ChatbookService", lambda *_args, **_kwargs: service)
    monkeypatch.setenv("JOBS_POLL_INTERVAL_SECONDS", "0.01")
    await asyncio.wait_for(core_jobs_worker.run_chatbooks_core_jobs_worker(stop), timeout=5)
    return outcomes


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
    imported = ImportJob(
        job_id=str(uuid4()),
        user_id="101",
        status=ImportStatus.PENDING,
        chatbook_path=str(source),
        metadata={"source_format": source_format},
    )
    service._save_import_job(imported)
    outcomes = await run_startup(
        service,
        {
            "action": "import",
            "chatbooks_job_id": imported.job_id,
            "file_token": str(source),
            "source_format": source_format,
            "selected_openwebui_user_id": "ow-user",
            "conflict_resolution": "skip",
            "prefix_imported": False,
            "import_media": False,
            "import_embeddings": False,
        },
        monkeypatch,
    )
    assert [row[0] for row in outcomes] == ["completed"]  # nosec B101 -- Actual source must reach its parser.
    assert service._get_import_job(imported.job_id).status is ImportStatus.COMPLETED  # nosec B101 -- Public child outcome.
    final = service._get_import_job(imported.job_id)
    assert (
        final.total_items,
        final.processed_items,
        final.successful_items,
        final.failed_items,
        final.skipped_items,
    ) == (1, 1, 1, 0, 0)  # nosec B101 -- Completed progress uses chats, not zero or message counts.
    conversations = service.db.search_conversations_by_title("S02 startup Rowan")
    assert len(conversations) == 1  # nosec B101 -- One source, one destination.
    messages = service.db.get_messages_for_conversation(conversations[0]["id"])
    assert [row["content"] for row in messages] == [QUESTION, ANSWER]  # nosec B101 -- Exact source data survives.
    assert not source.exists()  # nosec B101 -- Original worker cleans the admitted temporary upload.
    assert {key: outcomes[0][2][key] for key in ("worker_id", "lease_id", "completion_token")} == {  # nosec B101 -- Verify exact lease authority.
        "worker_id": "cb-core-worker",
        "lease_id": LEASE_RECEIPT,
        "completion_token": LEASE_RECEIPT,
    }  # nosec B101 -- Completion retains lease authority.


@pytest.mark.parametrize("lose_lease", [False, True])
async def test_startup_import_replays_receipt_or_terminal_result_without_reimport(service, monkeypatch, lose_lease):
    source = service.temp_dir / "unacknowledged.json"
    source.write_text(json.dumps([{"id": "source-rowan", "chat": source_chat()}]))
    imported = ImportJob(
        job_id=str(uuid4()), user_id="101", status=ImportStatus.PENDING, chatbook_path=str(source),
    )
    service._save_import_job(imported)
    original = source.read_bytes()
    payload = {
        "action": "import", "chatbooks_job_id": imported.job_id, "file_token": str(source),
        "source_format": "openwebui_json", "conflict_resolution": "skip",
    }
    outcomes = await run_startup(service, payload, monkeypatch, lose_lease=lose_lease, accept_completion=False)
    record = service._get_import_job(imported.job_id)
    assert record.metadata["jobs_source_uuid"] == "startup-source-job"
    receipts = list((service.import_dir / ".jobs").glob("*/result.json"))
    if lose_lease:
        assert source.read_bytes() == original
        assert outcomes == []
        assert record.status is ImportStatus.IN_PROGRESS
        receipt, = receipts
        saved = json.loads(receipt.read_text())
        assert saved["source"] == "startup-source-job"
        assert saved["status"] == "completed"
        result = saved["result"]
    else:
        assert record.status is ImportStatus.COMPLETED
        assert not source.exists() and not receipts
        assert outcomes[0][:2] == ("completed", 42)
        assert outcomes[0][2]["enforce"] is True
        assert outcomes[0][2]["expected_uuid"] == "startup-source-job"
        assert outcomes[0][2]["completion_token"] == LEASE_RECEIPT
        result = record.metadata["jobs_result"]
        assert outcomes[0][2]["result"] == result

    monkeypatch.setattr(service, "import_openwebui_json", lambda *_a, **_kw: pytest.fail("duplicate import"))
    replay = await run_startup(service, payload, monkeypatch, lease_id="replacement")
    assert [row[:2] for row in replay] == [("completed", 42)]
    assert replay[0][2]["result"] == result
    assert replay[0][2]["completion_token"] == replay[0][2]["lease_id"] == "replacement"
    final = service._get_import_job(imported.job_id)
    assert final.status is ImportStatus.COMPLETED and final.successful_items == 1
    assert final.metadata["jobs_result"] == result
    assert not source.exists() and not list((service.import_dir / ".jobs").glob("*/result.json"))
    conversation, = service.db.search_conversations_by_title("S02 startup Rowan")
    messages = service.db.get_messages_for_conversation(conversation["id"])
    assert [row["content"] for row in messages] == [QUESTION, ANSWER]


async def test_startup_import_replays_validation_failure_after_rejected_ack(service, monkeypatch):
    imported = ImportJob(
        job_id=str(uuid4()), user_id="101", status=ImportStatus.PENDING, chatbook_path="not-present.json",
    )
    service._save_import_job(imported)
    payload = {
        "action": "import", "source_format": "openwebui_json", "chatbooks_job_id": imported.job_id,
        "file_token": str(service.temp_dir / "not-present.json"),
    }
    outcomes = await run_startup(service, payload, monkeypatch, accept_failure=False)
    final = service._get_import_job(imported.job_id)
    assert final.status is ImportStatus.FAILED and final.error_message
    monkeypatch.setattr(service, "import_openwebui_json", lambda *_a, **_kw: pytest.fail("retried terminal failure"))
    replay = await run_startup(service, payload, monkeypatch, lease_id="replacement")
    for rows, lease in [(outcomes, LEASE_RECEIPT), (replay, "replacement")]:
        assert [row[:2] for row in rows] == [("failed", 42)]
        details = rows[0][2]
        assert details["enforce"] is True and details["retryable"] is False
        assert details["expected_uuid"] == "startup-source-job"
        assert details["completion_token"] == details["lease_id"] == lease
        assert details["error"] == final.error_message


@pytest.mark.parametrize("failure_status", ["queued", "failed", "quarantined"])
async def test_startup_import_uses_committed_failure_disposition(service, monkeypatch, failure_status):
    from tldw_Server_API.app.core.Chatbooks.services.jobs_worker import ChatbooksJobError

    source = service.temp_dir / "retry.json"
    source.write_text("[]")
    imported = ImportJob(
        job_id=str(uuid4()), user_id="101", status=ImportStatus.PENDING, chatbook_path=str(source),
    )
    service._save_import_job(imported)

    def retryable_error(*_args):
        raise ChatbooksJobError("temporary import error", retryable=True)

    monkeypatch.setattr(service, "import_openwebui_json", retryable_error)
    outcomes = await run_startup(
        service,
        {
            "action": "import", "source_format": "openwebui_json", "chatbooks_job_id": imported.job_id,
            "file_token": str(source),
        },
        monkeypatch,
        failure_status=failure_status,
    )
    from tldw_Server_API.app.core.Chatbooks.leased_execution import sweep_import

    assert outcomes[0][2]["retryable"] is True
    assert source.read_bytes() == b"[]"
    assert service._get_import_job(imported.job_id).status is ImportStatus.IN_PROGRESS
    retired = sweep_import(service, imported.job_id, ImportStatus.IN_PROGRESS.value)
    assert retired == int(failure_status != "queued")
    final = service._get_import_job(imported.job_id)
    if failure_status == "queued":
        assert source.read_bytes() == b"[]" and final.status is ImportStatus.IN_PROGRESS
    else:
        assert not source.exists() and final.status is ImportStatus.FAILED


def _stage_hydration_case(service, tmp_path, monkeypatch):
    """Prepare an OpenWebUI upload and its imported Chatbooks attachment reference."""
    root = tmp_path / "openwebui"
    (root / "uploads").mkdir(parents=True)
    _write_openwebui_hydration_db(root)
    (root / "uploads/file-image_image.png").write_bytes(IMAGE)
    monkeypatch.setenv("INGESTION_SOURCE_ALLOWED_ROOTS", str(root))
    character = service.db.list_character_cards()[0]
    conversation = service.db.add_conversation({"title": "S02 hydration", "character_id": character["id"]})
    message = service.db.add_message({"conversation_id": conversation, "sender": "user", "content": QUESTION})
    service.db.add_message_metadata(message, extra={"openwebui_import": {"attachment_refs": [{"id": "file-image"}]}})
    payload = {
        "openwebui_data_root": str(root),
        "scope": {"conversation_ids": [conversation], "source_user_id": "ow-user"},
        "process_supported_files": False,
    }
    return payload, message


async def test_startup_runs_real_openwebui_attachment_job(service, tmp_path, monkeypatch):
    payload, message = _stage_hydration_case(service, tmp_path, monkeypatch)
    outcomes = await run_startup(
        service,
        payload,
        monkeypatch,
        job_type="openwebui_attachment_hydration",
    )
    assert [row[0] for row in outcomes] == ["completed"], outcomes  # nosec B101 -- Normal startup recognizes the real job type.
    images = service.db.get_message_images(message)
    assert len(images) == 1 and images[0]["image_data"] == IMAGE  # nosec B101 -- Actual storage, no handler stub.
    assert outcomes[0][2]["result"]["hydrated_images"] == 1  # nosec B101 -- Truthful completion data.


@pytest.mark.parametrize(
    ("legacy_env", "absent_env"),
    [("CHATBOOKS_JOBS_BACKEND", "TLDW_JOBS_BACKEND"), ("TLDW_JOBS_BACKEND", "CHATBOOKS_JOBS_BACKEND")],
)
async def test_worker_spec_consumes_chatbooks_job_with_legacy_backend(
    service, worker_ledger, tmp_path, monkeypatch, legacy_env, absent_env
):
    monkeypatch.delenv(absent_env, raising=False)
    monkeypatch.delenv("CHATBOOKS_CORE_WORKER_ENABLED", raising=False)
    monkeypatch.setenv(legacy_env, "redis")
    payload, message = _stage_hydration_case(service, tmp_path, monkeypatch)
    manager = worker_ledger
    job = manager.create_job(
        domain="chatbooks",
        queue="default",
        job_type="openwebui_attachment_hydration",
        payload=payload,
        owner_user_id="101",
    )
    context = WorkerLifecycleContext(
        app=SimpleNamespace(state=SimpleNamespace()),
        settings={},
        test_mode=True,
        route_enabled=lambda _name: True,
        logger=None,
        startup_guard_exceptions=(),
        import_exceptions=(),
    )
    spec = next(spec for spec in provide_primary_jobs_worker_specs(context) if spec.name == "core_jobs_task")
    engine = LifecycleWorkerEngine()
    session = await engine.start(context, (spec,))

    try:
        assert spec.name in session.enabled_names, session.disabled_names  # nosec B101 -- Check the built-in spec gate.
        async with asyncio.timeout(5):
            row = manager.get_job(job["id"])
            while row["status"] in {"queued", "processing"}:
                await asyncio.sleep(0.02)
                row = manager.get_job(job["id"])
    finally:
        await engine.stop_phase(session, spec.phase)
    assert row["uuid"] == job["uuid"] and str(row["owner_user_id"]) == "101"
    assert row["status"] == "completed", row  # nosec B101 -- The real Jobs row reached its terminal outcome.
    assert row["result"]["hydrated_images"] == 1  # nosec B101 -- The real handler stored the image.
    assert service.db.get_message_images(message)[0]["image_data"] == IMAGE  # nosec B101 -- Check persisted content.


@pytest.mark.parametrize("retryable,backoff", [(True, 7), (False, 1)])
async def test_startup_delegated_failures_keep_typed_retry_and_authority(service, monkeypatch, retryable, backoff):
    from tldw_Server_API.app.core.Chatbooks.services import jobs_worker

    service._save_import_job(ImportJob(job_id="controlled", user_id="101", status=ImportStatus.PENDING, chatbook_path="unused"))

    async def reject(_service, _payload, _job_id):
        raise jobs_worker.ChatbooksJobError("controlled claim refusal", retryable=retryable, backoff_seconds=backoff)

    monkeypatch.setattr(jobs_worker, "_handle_import", reject)
    outcomes = await run_startup(
        service, {"action": "import", "source_format": "openwebui_json", "chatbooks_job_id": "controlled"}, monkeypatch
    )
    assert [row[0] for row in outcomes] == ["failed"]  # nosec B101 -- No false completion after refusal.
    actual = outcomes[0][2]
    assert actual["retryable"] is retryable and actual["backoff_seconds"] == backoff  # nosec B101 -- Preserve granted retry policy.
    assert {key: actual[key] for key in ("worker_id", "lease_id", "completion_token")} == {  # nosec B101 -- Verify exact lease authority.
        "worker_id": "cb-core-worker",
        "lease_id": LEASE_RECEIPT,
        "completion_token": LEASE_RECEIPT,
    }  # nosec B101 -- Failure remains lease fenced.


@pytest.mark.parametrize("cancel_after", [1, 2])
async def test_startup_delegated_cancellation_never_completes(service, monkeypatch, cancel_after):
    from tldw_Server_API.app.core.Chatbooks.services import jobs_worker

    imported = ImportJob(job_id=str(uuid4()), user_id="101", status=ImportStatus.PENDING, chatbook_path="controlled")
    service._save_import_job(imported)
    calls = []

    async def finish(_service, _payload, _job_id, **_kwargs):
        calls.append(True)
        return {"openwebui_result": {"imported_chats": 1}}

    monkeypatch.setattr(jobs_worker, "_handle_import", finish)
    outcomes = await run_startup(
        service,
        {"action": "import", "source_format": "openwebui_json", "chatbooks_job_id": imported.job_id},
        monkeypatch,
        cancel_after=cancel_after,
    )
    assert calls == ([] if cancel_after == 1 else [True])  # nosec B101 -- Pre-cancel performs no import; mid-cancel does not rerun it.
    assert [row[0] for row in outcomes] == ["cancelled"]  # nosec B101 -- No false completion after cancellation.
    assert service._get_import_job(imported.job_id).status is ImportStatus.CANCELLED  # nosec B101 -- Public child agrees.
    assert {key: outcomes[0][2][key] for key in ("worker_id", "lease_id", "expected_uuid")} == {
        "worker_id": "cb-core-worker",
        "lease_id": LEASE_RECEIPT,
        "expected_uuid": "startup-source-job",
    }  # nosec B101 -- Cancellation is exact-job fenced.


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
    imported = ImportJob(
        job_id=str(uuid4()),
        user_id="101",
        status=ImportStatus.PENDING,
        chatbook_path=str(source),
        metadata={"source_format": source_format},
    )
    service._save_import_job(imported)
    outcomes = await run_startup(
        service,
        {
            "action": "import",
            "chatbooks_job_id": imported.job_id,
            "file_token": str(source),
            "source_format": source_format,
            "selected_openwebui_user_id": "ow-user",
            "conflict_resolution": "skip",
        },
        monkeypatch,
    )
    assert [row[0] for row in outcomes] == ["failed"]  # nosec B101 -- Partial failure is never a false completed job.
    final = service._get_import_job(imported.job_id)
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
    retry = ImportJob(
        job_id=str(uuid4()),
        user_id="101",
        status=ImportStatus.PENDING,
        chatbook_path=str(source),
        metadata={"source_format": source_format},
    )
    service._save_import_job(retry)
    repaired = await run_startup(
        service,
        {
            "action": "import",
            "chatbooks_job_id": retry.job_id,
            "file_token": str(source),
            "source_format": source_format,
            "selected_openwebui_user_id": "ow-user",
            "conflict_resolution": "skip",
        },
        monkeypatch,
    )
    assert [row[0] for row in repaired] == ["completed"]  # nosec B101 -- A new, legitimate Retry can finish.
    completed = service._get_import_job(retry.job_id)
    assert (
        completed.total_items,
        completed.processed_items,
        completed.successful_items,
        completed.failed_items,
        completed.skipped_items,
    ) == (2, 2, 1, 0, 1)  # nosec B101 -- Existing success is skipped, not duplicated.
    assert service._get_import_job(imported.job_id).status is ImportStatus.FAILED  # nosec B101 -- Original failure remains in history.
    assert len(service.db.search_conversations_by_title("S02 startup Rowan")) == 1  # nosec B101 -- Original chat remains singular.
    assert len(service.db.search_conversations_by_title("S02 recovered chat")) == 1  # nosec B101 -- Recovery adds exactly the missing chat.


async def test_startup_child_cancellation_precedes_core_cancel_flag(service, monkeypatch):
    imported = ImportJob(job_id=str(uuid4()), user_id="101", status=ImportStatus.CANCELLED, chatbook_path="unused")
    service._save_import_job(imported)
    outcomes = await run_startup(
        service,
        {"action": "import", "source_format": "openwebui_json", "chatbooks_job_id": imported.job_id},
        monkeypatch,
    )
    assert [row[0] for row in outcomes] == ["cancelled"]  # nosec B101 -- Child cancellation cannot become core completion.
    assert service._get_import_job(imported.job_id).status is ImportStatus.CANCELLED  # nosec B101 -- Preserve real stored terminal state.


async def test_startup_requeued_job_is_not_dispatched_or_finalized(service, monkeypatch):
    from tldw_Server_API.app.core.Chatbooks.services import jobs_worker

    calls = []

    async def forbidden(*_args, **_kwargs):
        calls.append(True)
        return {}

    monkeypatch.setattr(jobs_worker, "_handle_import", forbidden)
    outcomes = await run_startup(
        service,
        {"action": "import", "source_format": "openwebui_json", "chatbooks_job_id": "unused"},
        monkeypatch,
        core_status="queued",
    )
    assert calls == [] and outcomes == []  # nosec B101 -- Requeued lease belongs to the next delivery, not this worker.
