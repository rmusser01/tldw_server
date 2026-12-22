"""Real Jobs redelivery and Chatbook business state across both worker entry points."""

import asyncio
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.Chatbooks.chatbook_models import ExportJob, ExportStatus, ImportJob, ImportStatus
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.Chatbooks.services import jobs_worker as standalone
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.services import core_jobs_worker as managed
from tldw_Server_API.tests.Chatbooks.test_chatbook_import_selection import archive  # noqa: F401 -- pytest discovers the imported fixtures in this module

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


@pytest.fixture(params=("sqlite", pytest.param("postgres", marks=pytest.mark.pg_jobs)))
def ledger(request, tmp_path):
    if request.param == "postgres":
        from tldw_Server_API.tests._plugins.postgres import _temp_db_generator

        with contextmanager(_temp_db_generator)(request.getfixturevalue("pg_server")) as db:
            yield JobManager(backend="postgres", db_url=db["dsn"])
    else:
        yield JobManager(backend="sqlite", db_path=tmp_path / "jobs.db")


@pytest.fixture
def service(ledger, request, tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    backend = request.getfixturevalue("pg_restricted_backend") if ledger.backend == "postgres" else None
    with scoped_context(user_id=101, is_admin=False):
        db = CharactersRAGDB(db_path=tmp_path / "chacha.db", client_id="101", owner_user_id="101", backend=backend)
        svc = ChatbookService(user_id="101", user_id_int=101, db=db)
        svc._core_jobs = ledger
        try:
            yield svc
        finally:
            if svc._media_db is not None:
                svc._media_db.close_connection()
            db.close_all_connections()


def reclaim(ledger, claimed):
    with closing(ledger._connect()) as conn, closing(conn.cursor()) as cur:
        placeholder = "%s" if ledger.backend == "postgres" else "?"
        cur.execute(f"UPDATE jobs SET leased_until='2000-01-01 00:00:00' WHERE id={placeholder}", (claimed["id"],))  # nosec B608
        conn.commit()
    assert ledger.recover_expired_lease(claimed["id"], claimed["lease_id"])


def seed(ledger, business_id, action, **payload):
    return ledger.create_job(
        domain="chatbooks",
        queue="default",
        job_type=action,
        owner_user_id="101",
        payload={"action": action, "chatbooks_job_id": business_id, **payload},
    )


def delivery(mode, ledger, svc, monkeypatch):
    claimed = []
    stop = asyncio.Event()
    sdk = None

    class OneDelivery:
        def __getattr__(self, name):
            return getattr(ledger, name)

        def acquire_next_job(self, **kwargs):
            if claimed:
                stop.set()
                if sdk:
                    sdk.stop()
                return None
            job = ledger.acquire_next_job(**kwargs)
            if job:
                claimed.append(job)
            return job

    manager = OneDelivery()
    if mode == "managed":
        monkeypatch.setattr(managed, "JobManager", lambda: manager)
        monkeypatch.setattr(managed, "_build_chacha_db_for_user", lambda _: svc.db)
        monkeypatch.setattr(managed, "ChatbookService", lambda *args, **kwargs: svc)
        monkeypatch.setenv("JOBS_POLL_INTERVAL_SECONDS", "0.01")
        return claimed, managed.run_chatbooks_core_jobs_worker(stop)
    monkeypatch.setattr(standalone, "_get_service", lambda _: svc)
    monkeypatch.setattr(standalone, "_jobs_manager", lambda: manager)

    async def run():
        nonlocal sdk
        from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerSDK

        cfg = WorkerConfig(domain="chatbooks", queue="default", worker_id="cb-sidecar", bind_completion_token=True)
        sdk = WorkerSDK(manager, cfg)
        await sdk.run(handler=standalone._handle_job)

    return claimed, run()


@pytest.mark.parametrize("committed", [False, True], ids=["before_commit", "after_commit"])
async def test_export_save_error_preserves_only_referenced_archive(
    committed: bool, ledger, service, monkeypatch, tmp_path
) -> None:
    """A failed save must not leak an archive or remove an acknowledged download."""
    from tldw_Server_API.app.core.Chatbooks import leased_execution

    business = ExportJob(job_id=str(uuid4()), user_id="101", status=ExportStatus.PENDING, chatbook_name="source")
    service._save_export_job(business)
    service.export_dir = tmp_path / "exports"
    service.export_dir.mkdir()
    note = service.db.add_note("Archive source", "fixture")
    seed(ledger, business.job_id, "export", name="fixture", content_selections={"note": [note]})
    first = ledger.acquire_next_job(domain="chatbooks", queue="default", worker_id="A", lease_seconds=60)
    save = service._save_export_job
    promoted = []

    def fail_terminal(record, **kwargs):
        if record.status != ExportStatus.COMPLETED or not kwargs.get("active_only"):
            return save(record, **kwargs)
        promoted.append(Path(record.output_path))
        assert promoted[0].is_file()
        if committed:
            save(record, **kwargs)
        raise OSError("export save unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(service, "_save_export_job", fail_terminal)
        with pytest.raises(OSError, match="export save unavailable"):
            await leased_execution.execute(ledger, service, first, "export", standalone._handle_export)
    assert promoted[0].exists() == committed
    reclaim(ledger, first)
    _, retry = delivery("managed", ledger, service, monkeypatch)
    await asyncio.wait_for(retry, 8)
    stored = service._get_export_job(business.job_id)
    assert stored.status == ExportStatus.COMPLETED
    assert list(service.export_dir.glob("*.zip")) == [Path(stored.output_path)]
    assert Path(stored.output_path).read_bytes()
    if committed:
        assert Path(stored.output_path) == promoted[0]


@pytest.mark.parametrize("mode", ["managed", "standalone"])
async def test_expired_export_cannot_publish_or_cancel_replacement(mode, ledger, service, monkeypatch, tmp_path):
    business = ExportJob(job_id=str(uuid4()), user_id="101", status=ExportStatus.PENDING, chatbook_name="source")
    service._save_export_job(business)
    service.export_dir = tmp_path / "exports"
    service.export_dir.mkdir()
    started, finish = asyncio.Event(), asyncio.Event()
    original = service._create_chatbook_sync_wrapper
    note = service.db.add_note("Archive source", "fixture")
    produced = []

    async def make(**kwargs):
        outcome = await original(**kwargs)
        assert outcome[0], outcome[1]
        produced.append(Path(outcome[2]))
        if len(produced) == 1:
            started.set()
            await finish.wait()
        return outcome

    monkeypatch.setattr(service, "_create_chatbook_sync_wrapper", make)
    payload = {"name": "fixture", "content_selections": {"note": [note]}}
    root = seed(ledger, business.job_id, "export", **payload)
    with monkeypatch.context() as first:
        claimed, coro = delivery(mode, ledger, service, first)
        task = asyncio.create_task(coro)
        try:
            await asyncio.wait_for(started.wait(), 8)
            reclaim(ledger, claimed[0])
            assert ledger.get_job(root["id"])["status"] == "queued"
            # Let B publish before A returns its private archive.
            with monkeypatch.context() as second:
                _, winner = delivery(mode, ledger, service, second)
                await asyncio.wait_for(winner, 8)
            expected = service._get_export_job(business.job_id)
            assert expected.status == ExportStatus.COMPLETED
            artifact = Path(expected.output_path)
            contents = artifact.read_bytes()
            assert contents
        finally:
            finish.set()
            await asyncio.gather(task, return_exceptions=True)
    assert ledger.get_job(root["id"])["status"] == "completed"
    assert service._get_export_job(business.job_id).output_path == expected.output_path
    from unittest.mock import AsyncMock

    from fastapi import Request

    from tldw_Server_API.app.api.v1.endpoints import chatbooks

    download = await chatbooks.download_chatbook(
        business.job_id,
        Request({"type": "http", "headers": [], "query_string": b""}),
        service=service,
        user=chatbooks.User(id=101, username="owner"),
        audit_service=AsyncMock(),
    )
    assert download.filename.startswith("fixture_") and download.filename.endswith(".zip")
    assert download.filename in download.headers["Content-Disposition"]
    assert Path(download.path).read_bytes() == contents
    assert list(service.export_dir.glob("*.zip")) == [artifact]
    assert len(produced) == 2 and not any(path.exists() for path in produced)
    duplicate = seed(ledger, business.job_id, "export", **payload)
    _, replay = delivery(mode, ledger, service, monkeypatch)
    await asyncio.wait_for(replay, 5)
    assert ledger.get_job(duplicate["id"])["status"] == "completed"
    assert len(produced) == 2


@pytest.mark.parametrize("mode", ["managed", "standalone"])
async def test_cancelled_reader_retains_archive_and_winner_reuses_written_import(mode, ledger, service, monkeypatch):
    src = service.temp_dir / "import.chatbook"
    src.write_bytes(b"fixture")
    business = ImportJob(job_id=str(uuid4()), user_id="101", status=ImportStatus.PENDING, chatbook_path=str(src))
    service._save_import_job(business)
    started, finish = Event(), Event()
    writes = []

    def read(path, *args):
        started.set()
        assert finish.wait(8)
        writes.append(Path(path).read_bytes())
        return True, "", {"imported_items": {"note": 1}}

    monkeypatch.setattr(service, "_import_chatbook_sync", read)
    root = seed(ledger, business.job_id, "import", file_token=str(src))
    with monkeypatch.context() as first:
        claimed, coro = delivery(mode, ledger, service, first)
        task = asyncio.create_task(coro)
        try:
            assert await asyncio.to_thread(started.wait, 4)
            task.cancel()
            await asyncio.sleep(0.05)
            assert src.is_file()
            reclaim(ledger, claimed[0])
        finally:
            finish.set()
            await asyncio.gather(task, return_exceptions=True)
    with monkeypatch.context() as second:
        _, new = delivery(mode, ledger, service, second)
        await asyncio.wait_for(new, 5)
    assert ledger.get_job(root["id"])["status"] == "completed"
    assert service._get_import_job(business.job_id).status == ImportStatus.COMPLETED
    assert writes == [b"fixture"]
    assert not src.exists()
    duplicate = seed(ledger, business.job_id, "import", file_token=str(src))
    _, replay = delivery(mode, ledger, service, monkeypatch)
    await asyncio.wait_for(replay, 5)
    assert ledger.get_job(duplicate["id"])["status"] == "completed"
    assert writes == [b"fixture"]


async def test_crash_after_independent_note_commit_preserves_source_without_repeating_rename(
    ledger, service, request, monkeypatch
):
    from tldw_Server_API.app.core.Chatbooks.leased_execution import execute

    source = service.temp_dir / "notes.chatbook"
    source_archive = request.getfixturevalue("archive")
    source.write_bytes(source_archive)
    service.db.add_note("First note", "original")
    business = ImportJob(job_id=str(uuid4()), user_id="101", status=ImportStatus.PENDING, chatbook_path=str(source))
    service._save_import_job(business)
    root = seed(
        ledger,
        business.job_id,
        "import",
        file_token=str(source),
        conflict_resolution="rename",
        selection_mode="allowlist",
        content_selections={"note": ["a"]},
    )
    first = ledger.acquire_next_job(domain="chatbooks", queue="default", worker_id="reader-A", lease_seconds=60)

    class ProcessExit(BaseException):
        pass

    original = service.db.add_note

    def stopped_after_commit(*args, **kwargs):
        assert original(*args, **kwargs)
        raise ProcessExit()

    with monkeypatch.context() as patch:
        patch.setattr(service.db, "add_note", stopped_after_commit)
        with pytest.raises(ProcessExit):
            await execute(ledger, service, first, "import", standalone._handle_import)
    assert len(service.db.list_notes()) == 2
    reclaim(ledger, first)
    _, retry = delivery("managed", ledger, service, monkeypatch)
    await asyncio.wait_for(retry, 5)
    assert ledger.get_job(root["id"])["status"] == "failed"
    final = service._get_import_job(business.job_id)
    assert final.status == ImportStatus.FAILED
    assert final.metadata["import_outcome_uncertain"]
    assert source.read_bytes() == source_archive
    assert len(service.db.list_notes()) == 2


@pytest.mark.parametrize("mode", ["managed", "standalone"])
async def test_cancelled_waiter_only_waits_for_its_own_lease(mode, ledger, service, monkeypatch):
    from tldw_Server_API.app.core.Chatbooks.leased_execution import _job_key, _reader_lock

    source = service.temp_dir / "reserved.chatbook"
    source.write_bytes(b"queued")
    business = ImportJob(job_id=str(uuid4()), user_id="101", status=ImportStatus.PENDING, chatbook_path=str(source))
    service._save_import_job(business)
    root = seed(ledger, business.job_id, "import", file_token=str(source))
    key = _job_key("101", business.job_id)
    acquire = ledger.acquire_next_job
    reader = _reader_lock(service, source)
    assert reader.acquire()
    try:
        with monkeypatch.context() as p:
            claimed, run = delivery(mode, ledger, service, p)
            old = asyncio.create_task(run)
            while not claimed:
                await asyncio.sleep(0.01)
            reclaim(ledger, claimed[0])
            replacement = acquire(domain="chatbooks", queue="default", worker_id="reader-B", lease_seconds=60)
            with closing(ledger._connect()) as conn, closing(conn.cursor()) as cur:
                placeholder = "%s" if ledger.backend == "postgres" else "?"
                cur.execute(
                    f"UPDATE jobs SET cancel_requested_at=CURRENT_TIMESTAMP WHERE id={placeholder}",  # nosec B608
                    (root["id"],),
                )  # nosec B608
                conn.commit()
            await asyncio.wait_for(old, 3)
            assert source.exists()
            assert ledger.get_job(root["id"])["lease_id"] == replacement["lease_id"]
            assert not (service.import_dir / ".jobs" / key).exists()
        service._core_jobs = ledger
        assert service.cancel_import_job(business.job_id)
        assert source.exists()
    finally:
        reader.release()
    from tldw_Server_API.app.core.Chatbooks.leased_execution import CancelledChatbook, execute

    with pytest.raises(CancelledChatbook):
        await execute(ledger, service, replacement, "import", standalone._handle_import)
    assert not source.exists()


async def test_staging_sweep_respects_queued_owner_reader_and_uncertain_result(ledger, service):
    from tldw_Server_API.app.core.Chatbooks.leased_execution import _reader_lock

    def staged(name, status, **metadata):
        path = service.temp_dir / f"{name}.chatbook"
        path.write_bytes(b"archive")
        row = ImportJob(
            job_id=str(uuid4()),
            user_id="101",
            status=status,
            chatbook_path=str(path),
            created_at=datetime.now(timezone.utc) - timedelta(days=2),
            metadata=metadata,
        )
        service._save_import_job(row)
        return row, path

    queued, queued_file = staged("queued", ImportStatus.PENDING)
    seed(ledger, queued.job_id, "import", file_token=str(queued_file))
    cancelled, held = staged("cancelled", ImportStatus.CANCELLED)
    _, uncertain = staged("ambiguous", ImportStatus.FAILED, import_outcome_uncertain=True)
    stale, abandoned = staged("abandoned", ImportStatus.PENDING)
    _, finished = staged("completed", ImportStatus.COMPLETED)
    reader = _reader_lock(service, held)
    assert reader.acquire()
    try:
        assert service.cleanup_import_orphans() == 2
        assert queued_file.exists() and held.exists() and uncertain.exists()
        assert service._get_import_job(queued.job_id).status == ImportStatus.PENDING
        assert service._get_import_job(stale.job_id).status == ImportStatus.FAILED
        assert not abandoned.exists() and not finished.exists()
    finally:
        reader.release()
    assert service.cleanup_import_orphans() == 1
    assert not held.exists() and uncertain.exists()


@pytest.mark.parametrize("mode", ["managed", "standalone"])
async def test_retryable_read_before_writes_can_reopen_the_original_archived_bytes(
    mode, ledger, service, request, monkeypatch
):
    from tldw_Server_API.app.core.Chatbooks.leased_execution import execute

    source = service.temp_dir / "read-error.chatbook"
    source_archive = request.getfixturevalue("archive")
    source.write_bytes(source_archive)
    business = ImportJob(job_id=str(uuid4()), user_id="101", status=ImportStatus.VALIDATING, chatbook_path=str(source))
    service._save_import_job(business)
    root = seed(
        ledger,
        business.job_id,
        "import",
        file_token=str(source),
        selection_mode="allowlist",
        content_selections={"note": ["a"]},
    )
    first = ledger.acquire_next_job(domain="chatbooks", queue="default", worker_id="reader-A", lease_seconds=60)

    def interrupted(path, *_args):
        assert Path(path).read_bytes() == source_archive
        raise OSError("temporary read error")

    with monkeypatch.context() as patch:
        patch.setattr(service, "_import_chatbook_sync", interrupted)
        with pytest.raises(OSError, match="temporary read"):
            await execute(ledger, service, first, "import", standalone._handle_import)
    reclaim(ledger, first)
    assert source.exists()
    _, retry = delivery(mode, ledger, service, monkeypatch)
    await asyncio.wait_for(retry, 8)
    assert ledger.get_job(root["id"])["status"] == "completed"
    assert [note["title"] for note in service.db.list_notes()] == ["First note"]
    assert not source.exists()


async def test_cancel_delete_then_orphan_sweep_cannot_unlink_running_reader(ledger, service, monkeypatch):
    import os

    source = service.temp_dir / "running.chatbook"
    source.write_bytes(b"active bytes")
    os.utime(source, (0, 0))
    business = ImportJob(job_id=str(uuid4()), user_id="101", status=ImportStatus.PENDING, chatbook_path=str(source))
    service._save_import_job(business)
    started, finish = Event(), Event()

    def read(path, *_args):
        started.set()
        assert finish.wait(8)
        assert Path(path).read_bytes() == b"active bytes"
        return True, "", {"imported_items": {}}

    monkeypatch.setattr(service, "_import_chatbook_sync", read)
    root = seed(ledger, business.job_id, "import", file_token=str(source))
    _, run = delivery("managed", ledger, service, monkeypatch)
    task = asyncio.create_task(run)
    try:
        assert await asyncio.to_thread(started.wait, 4)
        assert service.cancel_import_job(business.job_id)
        assert service.delete_import_job(business.job_id)
        assert service.cleanup_import_orphans() == 0
        assert source.exists()
    finally:
        finish.set()
        await asyncio.wait_for(task, 6)
    assert ledger.get_job(root["id"])["status"] == "cancelled"
    assert not source.exists()
    assert service._get_import_job(business.job_id) is None


@pytest.mark.parametrize("terminal", ["failed", "quarantined"])
async def test_exhausted_job_releases_only_its_own_in_progress_import(ledger, service, terminal, monkeypatch):
    monkeypatch.setenv("JOBS_QUARANTINE_THRESHOLD", "1")

    def stage(name):
        path = service.temp_dir / f"{name}.chatbook"
        path.write_bytes(b"staged")
        row = ImportJob(
            job_id=str(uuid4()),
            user_id="101",
            status=ImportStatus.IN_PROGRESS,
            chatbook_path=str(path),
            created_at=datetime.now(timezone.utc) - timedelta(days=2),
        )
        service._save_import_job(row)
        return row, path

    business, source = stage("exhausted")
    unrelated, other = stage("synchronous")
    root = seed(ledger, business.job_id, "import", file_token=str(source))
    business.metadata = {"jobs_source_uuid": root["uuid"]}
    service._save_import_job(business)
    claimed = ledger.acquire_next_job(domain="chatbooks", queue="default", worker_id="A", lease_seconds=60)
    if terminal == "failed":
        ledger.fail_job(
            claimed["id"], worker_id="A", lease_id=claimed["lease_id"], error="terminal", retryable=False, enforce=True
        )
    else:
        ledger.fail_job(
            claimed["id"],
            worker_id="A",
            lease_id=claimed["lease_id"],
            error="exhausted",
            retryable=True,
            backoff_seconds=1,
            enforce=True,
        )
    assert ledger.get_job(root["id"])["status"] == terminal
    assert service.cleanup_import_orphans() == 1
    assert service._get_import_job(business.job_id).status == ImportStatus.FAILED
    assert service._get_import_job(unrelated.job_id).status == ImportStatus.IN_PROGRESS
    assert not source.exists() and other.exists()


async def test_import_reader_lock_uses_portable_staging_token(service, tmp_path):
    import os
    from copy import copy

    from tldw_Server_API.app.core.Chatbooks.leased_execution import _reader_lock

    other = copy(service)
    other.import_dir = tmp_path / "other-import-mount"
    other.temp_dir = tmp_path / "other-upload-mount"
    other.import_dir.mkdir()
    other.temp_dir.mkdir()
    source = service.temp_dir / "shared.chatbook"
    source.write_bytes(b"one archive")
    os.link(source, other.temp_dir / source.name)
    staged = _reader_lock(service, "temp/shared.chatbook")
    assert staged.acquire()
    try:
        (other.import_dir / ".jobs").symlink_to(service.import_dir / ".jobs", target_is_directory=True)
        assert not _reader_lock(other, "temp/shared.chatbook").acquire()
    finally:
        staged.release()


async def test_transient_write_intent_error_retains_archive_for_live_retry(ledger, service, request, monkeypatch):
    from tldw_Server_API.app.core.Chatbooks import leased_execution

    source = service.temp_dir / "metadata-io.chatbook"
    source.write_bytes(request.getfixturevalue("archive"))
    business = ImportJob(job_id=str(uuid4()), user_id="101", status=ImportStatus.PENDING, chatbook_path=str(source))
    service._save_import_job(business)
    seed(
        ledger,
        business.job_id,
        "import",
        file_token=str(source),
        selection_mode="allowlist",
        content_selections={"note": ["a"]},
    )
    first = ledger.acquire_next_job(domain="chatbooks", queue="default", worker_id="A", lease_seconds=60)
    write = leased_execution._write_json

    def fail_intent_only(path, data):
        if path.name == "importing.json":
            raise OSError("temporary journal storage error")
        write(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(leased_execution, "_write_json", fail_intent_only)
        with pytest.raises(leased_execution.ImportStagingUnavailable) as raised:
            await leased_execution.execute(ledger, service, first, "import", standalone._handle_import)
        assert getattr(raised.value, "retryable", True)
    assert source.exists() and service.db.list_notes() == []
    assert service._get_import_job(business.job_id).status == ImportStatus.IN_PROGRESS
    reclaim(ledger, first)
    _, retry = delivery("managed", ledger, service, monkeypatch)
    await asyncio.wait_for(retry, 8)
    assert [note["title"] for note in service.db.list_notes()] == ["First note"]
    assert not source.exists()


@pytest.mark.parametrize("newer_type", ["export", "import"])
@pytest.mark.parametrize("pinned", [False, True])
async def test_pending_duplicate_does_not_retire_a_queued_import(ledger, service, newer_type, pinned):
    """A terminal sibling cannot discard the staging file of a live import."""
    path = service.temp_dir / "needed.chatbook"
    path.write_bytes(b"archive")
    business_id = str(uuid4())
    active = seed(ledger, business_id, "import", file_token=str(path))
    sibling = seed(ledger, business_id, newer_type)
    assert ledger.cancel_job(sibling["id"])
    service._save_import_job(
        ImportJob(
            job_id=business_id,
            user_id="101",
            status=ImportStatus.PENDING,
            chatbook_path=str(path),
            created_at=datetime.now(timezone.utc) - timedelta(days=2),
            metadata={"jobs_source_uuid": sibling["uuid"]} if pinned else {},
        )
    )

    assert service.cleanup_import_orphans() == 0
    assert path.read_bytes() == b"archive"
    assert service._get_import_job(business_id).status == ImportStatus.PENDING
    assert ledger.get_job(active["id"])["status"] == "queued"


async def test_legacy_sweep_ignores_exports_without_scanning_other_jobs(ledger, service, monkeypatch):
    """An unrelated export cannot keep an abandoned legacy import alive."""
    path = service.temp_dir / "abandoned.chatbook"
    path.write_bytes(b"archive")
    business_id = str(uuid4())
    seed(ledger, business_id, "export")
    service._save_import_job(
        ImportJob(
            job_id=business_id,
            user_id="101",
            status=ImportStatus.PENDING,
            chatbook_path=str(path),
            created_at=datetime.now(timezone.utc) - timedelta(days=2),
        )
    )
    monkeypatch.setattr(ledger, "list_jobs", lambda **kwargs: pytest.fail("unexpected owner-wide scan"))

    assert service.cleanup_import_orphans() == 1
    assert service._get_import_job(business_id).status == ImportStatus.FAILED
    assert not path.exists()


async def test_unresolved_legacy_import_defers_retirement_until_classification(ledger, service, monkeypatch):
    """An unclassified active row is not proof that the staging file is abandoned."""
    from tldw_Server_API.app.core.DB_Management import jobs_chatbook_lookup

    path = service.temp_dir / "unresolved.chatbook"
    path.write_bytes(b"archive")
    business_id = str(uuid4())
    service._save_import_job(
        ImportJob(
            job_id=business_id,
            user_id="101",
            status=ImportStatus.PENDING,
            chatbook_path=str(path),
            created_at=datetime.now(timezone.utc) - timedelta(days=2),
        )
    )
    seed(ledger, "another", "import")
    with closing(ledger._connect()) as conn:
        conn.execute("UPDATE jobs SET chatbook_job_key = NULL WHERE domain = 'chatbooks'")
        conn.commit()
    with monkeypatch.context() as patch:
        patch.setattr(jobs_chatbook_lookup, "stored_chatbook_key", lambda *args: None)
        assert service.cleanup_import_orphans() == 0
        assert path.exists()
    assert service.cleanup_import_orphans() == 1
    assert not path.exists()
