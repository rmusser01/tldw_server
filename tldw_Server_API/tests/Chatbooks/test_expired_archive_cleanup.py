"""Physical export deletion can lag expiry without reviving the download."""

from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fastapi import HTTPException, Request

from tldw_Server_API.app.api.v1.endpoints.chatbooks import download_chatbook
from tldw_Server_API.app.core.Chatbooks.chatbook_models import ExportJob, ExportStatus
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def exports(request, tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    backend = (
        request.getfixturevalue("pg_restricted_backend")
        if request.param == "postgres"
        else SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "chacha.db")))
    )
    monkeypatch.setenv("JOBS_DB_URL", "sqlite:///" + str(tmp_path / "core-jobs.db"))
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "core-jobs.db"))
    with ExitStack() as cleanup, scoped_context(user_id=101, is_admin=False):
        if request.param == "sqlite":
            cleanup.callback(backend.get_pool().close_all)
        db = CharactersRAGDB(db_path=tmp_path / "chacha.db", client_id="101", owner_user_id="101", backend=backend)
        cleanup.callback(db.close_all_connections)
        yield ChatbookService("101", db)


def save_export(service, path, *, status=ExportStatus.COMPLETED, future=False, number=None):
    job = ExportJob(
        job_id=str(UUID(int=number) if number else uuid4()),
        user_id=service.user_id,
        status=status,
        chatbook_name="Example",
        output_path=str(path),
        download_url="/download/example",
        expires_at=datetime.now(timezone.utc) + timedelta(days=1 if future else -1),
    )
    service._save_export_job(job)
    return job.job_id


def test_failed_unlink_retries_once_after_service_restart(exports, monkeypatch):
    path = exports.export_dir / "retry.chatbook"
    path.write_bytes(b"example")
    job_id = save_export(exports, path)
    original = Path.unlink
    attempts = []

    def fail_once(candidate, *args, **kwargs):
        if candidate == path:
            attempts.append(candidate)
            if len(attempts) == 1:
                raise PermissionError("busy")
        return original(candidate, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_once)
    assert exports.cleanup_expired_exports(batch_size=1) == 0
    job = exports.get_export_job(job_id)
    assert job.status == ExportStatus.EXPIRED
    assert job.output_path == str(path) and path.exists()
    restarted = ChatbookService("101", exports.db)
    assert restarted.cleanup_expired_exports(batch_size=1) == 1
    assert not path.exists()
    assert restarted.get_export_job(job_id).output_path is None
    assert restarted.cleanup_expired_exports(batch_size=1) == 0
    assert len(attempts) == 2


async def test_permanent_failure_does_not_block_later_rows_or_revive_download(exports, monkeypatch, tmp_path):
    blocked = exports.export_dir / "blocked.chatbook"
    later = exports.export_dir / "later.chatbook"
    outside = tmp_path / "outside.chatbook"
    for path in [blocked, later, outside]:
        path.write_bytes(b"example")
    job_id = save_export(exports, blocked, number=1)
    missing_id = save_export(exports, exports.export_dir / "absent.chatbook", number=2)
    save_export(exports, outside, number=3)
    save_export(exports, later, number=4)
    attempts = []
    original = Path.unlink

    def block(candidate, *args, **kwargs):
        if candidate == blocked:
            attempts.append(candidate)
            raise PermissionError("busy")
        return original(candidate, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", block)
    assert exports.cleanup_expired_exports(batch_size=1) == 1
    assert outside.exists() and blocked.exists() and not later.exists()
    assert len(attempts) == 1
    monkeypatch.setenv("CHATBOOKS_ENFORCE_EXPIRY", "false")
    monkeypatch.setattr(exports._jobs_adapter, "_get_job", lambda *args, **kwargs: {"status": "completed"})
    with pytest.raises(HTTPException) as denial:
        await download_chatbook(
            job_id, Request({"type": "http", "query_string": b""}), service=exports, user=SimpleNamespace(id=101)
        )
    assert denial.value.status_code == 400
    missing = exports.get_export_job(missing_id)
    assert missing.status == ExportStatus.EXPIRED
    assert missing.output_path is None
    assert exports.cleanup_expired_exports(batch_size=1) == 0
    assert len(attempts) == 2


def test_expired_record_does_not_delete_reused_live_export_path(exports):
    path = exports.export_dir / "shared.chatbook"
    path.write_bytes(b"new export")
    old_id = save_export(exports, path, status=ExportStatus.EXPIRED)
    live_id = save_export(exports, path, future=True)
    assert exports.cleanup_expired_exports(batch_size=1) == 0
    assert path.read_bytes() == b"new export"
    assert exports.get_export_job(old_id).output_path is None
    assert exports.get_export_job(live_id).output_path == str(path)


def test_failed_acknowledgement_does_not_count_removed_file_again(exports, monkeypatch):
    path = exports.export_dir / "ack.chatbook"
    path.write_bytes(b"example")
    job_id = save_export(exports, path)
    original = exports.db.execute_query

    def fail_acknowledgement(query, *args, **kwargs):
        if query.startswith("UPDATE export_jobs SET output_path = NULL"):
            raise RuntimeError("interrupted after unlink")
        return original(query, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(exports.db, "execute_query", fail_acknowledgement)
        assert exports.cleanup_expired_exports() == 1
    assert not path.exists()
    assert exports.get_export_job(job_id).output_path == str(path)
    assert exports.cleanup_expired_exports() == 0
    assert exports.get_export_job(job_id).output_path is None


def test_unmanaged_archive_has_a_typed_cleanup_refusal(exports, tmp_path):
    """A refused cleanup must produce the domain error, without touching the file."""
    from tldw_Server_API.app.core.Chatbooks.exceptions import SecurityError

    archive = tmp_path / "unmanaged.chatbook"
    archive.write_bytes(b"keep")
    with pytest.raises(SecurityError, match="unmanaged export"):
        exports._unlink_expired_export(str(archive))
    assert archive.read_bytes() == b"keep"
