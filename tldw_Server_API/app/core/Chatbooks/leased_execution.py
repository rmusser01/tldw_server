"""Stage Chatbook results privately and publish them under the current Jobs lease."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from contextlib import nullcontext
from contextvars import ContextVar
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Callable, NoReturn

from tldw_Server_API.app.core.Infrastructure.distributed_lock import FileLock
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerLeaseLost
from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import await_owned_worker

from .chatbook_models import ExportStatus, ImportStatus
from .exceptions import SecurityError, ValidationError

_export_target: ContextVar[Callable[[Path], Path] | None] = ContextVar("chatbook_export_target", default=None)
_import_effect: ContextVar[Callable[[], None] | None] = ContextVar("chatbook_import_effect", default=None)


def export_target(default: Path) -> Path:
    choose = _export_target.get()
    return choose(default) if choose else default


class ImportStagingUnavailable(Exception):
    """The worker could not durably record its intent before touching a destination."""

    retryable = True


def starting_import_writes() -> None:
    """Remember when restarting an interrupted heterogeneous restore could duplicate data."""
    begin = _import_effect.get()
    if begin:
        try:
            begin()
        except OSError as exc:
            # Format readers translate ordinary I/O errors into a terminal import result.
            raise ImportStagingUnavailable("Chatbook import staging is temporarily unavailable") from exc


def _write_json(path: Path, payload: Any) -> None:
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as out:
        temp = Path(out.name)
        try:
            json.dump(payload, out)
            out.flush()
            os.fsync(out.fileno())
            out.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


class LostChatbookLease(WorkerLeaseLost):
    """Another delivery owns the Jobs row or its linked business record."""

    retryable = True


class CancelledChatbook(RuntimeError):
    """The current delivery observed a real cancellation request."""

    retryable = False


class _BusinessDraft:
    """Existing format handlers prepare a result without committing business or file state."""

    def __init__(self, service, record):
        self.service = service
        self.record = record

    def __getattr__(self, name):
        return getattr(self.service, name)

    def _claim_import_job(self, job_id):
        return self.record.job_id == job_id

    _claim_export_job = _claim_import_job

    def _get_import_job(self, job_id):
        return self.record if self.record.job_id == job_id else None

    _get_export_job = _get_import_job

    def _save_import_job(self, record):
        self.record = record

    _save_export_job = _save_import_job


def remove_read_archive(service, path: Path) -> None:
    """Direct format handlers own their input; leased handlers retire it after publication."""
    if not isinstance(service, _BusinessDraft):
        path.unlink(missing_ok=True)


def _terminal(record: Any, result: dict) -> dict:
    if record.status.value == "cancelled":
        raise CancelledChatbook("Chatbook cancelled")
    if record.status.value == "failed":
        from .services.jobs_worker import ChatbooksJobError

        raise ChatbooksJobError(record.error_message or "Chatbook operation failed", retryable=False)
    return result


def _result_of(record):
    metadata = getattr(record, "metadata", None) or {}
    if "jobs_result" in metadata:
        return metadata["jobs_result"]
    if record.status is ExportStatus.COMPLETED:
        return {"path": record.output_path, "download_url": record.download_url}
    return {"skipped": True, "status": record.status.value}


def _job_key(owner, business_id) -> str:
    return hashlib.sha256(f"{owner}:{business_id}".encode()).hexdigest()


def _reader_lock(service, ref):
    try:
        ref = service._build_import_file_token(service._resolve_import_archive_path(ref))
    except (SecurityError, ValidationError, ValueError, FileNotFoundError):
        pass  # A retired file may have only its original token on a replay.
    key = hashlib.sha256(str(ref).encode()).hexdigest()
    # A bounded pool of stable lock-file inodes is safe across processes and retries.
    return FileLock(service.import_dir / ".jobs" / "locks" / key[:3], timeout=0)


def _retire_import(service, record, folder):
    if (record.metadata or {}).get("import_outcome_uncertain"):
        return 0
    try:
        path = service._resolve_import_archive_path(record.chatbook_path)
    except (SecurityError, ValidationError, ValueError, FileNotFoundError):
        removed = 0  # Already removed or never admitted to the owner's staging directory.
    else:
        path.unlink(missing_ok=True)
        removed = 1
    for name in ("result.json", "importing.json"):
        (folder / name).unlink(missing_ok=True)
    return removed


def _import_source(manager, record):
    source = (record.metadata or {}).get("jobs_source_uuid")
    if source:
        job = manager.get_job_or_archived_by_uuid(source, domain="chatbooks", owner_user_id=str(record.user_id))
        if job and (job.get("payload") or {}).get("chatbooks_job_id") == record.job_id:
            return job
        return None
    if record.status == ImportStatus.IN_PROGRESS:
        return None  # Synchronous imports have no Jobs owner.
    # Older submissions did not save their Jobs UUID. Resolve their admission through
    # the owner-scoped, decrypted payload and the stable creation-time/id cursor.
    before = before_id = None
    while True:
        jobs = manager.list_jobs(
            domain="chatbooks",
            owner_user_id=str(record.user_id),
            created_before=before,
            before_id=before_id,
            limit=100,
        )
        for job in jobs:
            if (job.get("payload") or {}).get("chatbooks_job_id") == record.job_id:
                return job
        if len(jobs) < 100:
            return None
        before, before_id = jobs[-1]["created_at"], jobs[-1]["id"]


def sweep_import(service, business_id, status):
    key = _job_key(service.user_id, business_id)
    record = service._get_import_job(business_id)
    if record is None:
        return 0
    lock = _reader_lock(service, record.chatbook_path)
    if not lock.acquire():
        return 0
    try:
        record = service._get_import_job(business_id)
        if record is None or record.status.value != status:
            return 0
        if record.status in (ImportStatus.PENDING, ImportStatus.VALIDATING, ImportStatus.IN_PROGRESS):
            from tldw_Server_API.app.core.Jobs.manager import JobManager

            manager = getattr(service, "_core_jobs", None) or JobManager()
            source = _import_source(manager, record)
            if source and source["status"] not in {"cancelled", "failed", "quarantined"}:
                return 0
            if not source and record.status == ImportStatus.IN_PROGRESS:
                return 0
            guard = (
                manager.lock_terminal_job(source["id"], source["uuid"], source["status"])
                if source and not source.get("archived")
                else nullcontext(True)
            )
            with guard as matches:
                if not matches:
                    return 0
                folder = service.import_dir / ".jobs" / key
                record.status = (
                    ImportStatus.CANCELLED if source and source["status"] == "cancelled" else ImportStatus.FAILED
                )
                record.error_message = "Import ended before its worker published a result"
                if (folder / "importing.json").exists() and not (folder / "result.json").exists():
                    record.metadata["import_outcome_uncertain"] = True
                if not service._save_import_job(record, active_only=True):
                    return 0
        return _retire_import(service, record, service.import_dir / ".jobs" / key)
    finally:
        lock.release()


def retire_cancelled_import(service, record):
    key = _job_key(record.user_id, record.job_id)
    lock = _reader_lock(service, record.chatbook_path)
    if lock.acquire():
        try:
            _retire_import(service, record, service.import_dir / ".jobs" / key)
        finally:
            lock.release()


async def execute(manager, service, job: dict, action: str, handler) -> dict:
    """Use the source lease for every business commit; block only competing reads of this import."""
    payload = job["payload"]
    business_id = payload["chatbooks_job_id"]
    lease = job["lease_id"]
    job_id = int(job["id"])
    source = str(job["uuid"])
    owner = str(job["owner_user_id"])
    statuses = ImportStatus if action == "import" else ExportStatus
    active = {statuses.PENDING, statuses.IN_PROGRESS}
    if action == "import":
        active.add(ImportStatus.VALIDATING)
    get = service._get_import_job if action == "import" else service._get_export_job
    save = service._save_import_job if action == "import" else service._save_export_job
    key = _job_key(owner, business_id)
    folder = (service.import_dir if action == "import" else service.export_dir) / ".jobs" / key
    result_file, intent = folder / "result.json", folder / "importing.json"
    candidate = (
        service.export_dir / ".jobs" / (hashlib.sha256(f"{key}:{lease}".encode()).hexdigest() + ".zip")
        if action == "export"
        else None
    )
    original = get(business_id) if action == "import" else None
    if action == "import" and original is None:
        with manager.lock_live_lease(job_id, lease) as current:
            if current:
                from .services.jobs_worker import ChatbooksJobError

                raise ChatbooksJobError("Chatbook import record unavailable")
        raise LostChatbookLease("Chatbook delivery lost its lease")
    lock = _reader_lock(service, original.chatbook_path) if original else None
    download_name = None

    def stage_export(default):
        nonlocal download_name
        download_name = default.name
        return candidate

    def fenced(*, cancellation=False):
        return manager.lock_live_lease(job_id, lease, cancel_requested=cancellation)

    def checked_record():
        record = get(business_id)
        if record is None or str(record.user_id) != owner:
            raise LostChatbookLease("Chatbook business record unavailable")
        stored = (getattr(record, "metadata", None) or {}).get("jobs_source_uuid")
        if (
            stored
            and stored != source
            and record.status not in (statuses.COMPLETED, statuses.FAILED, statuses.CANCELLED)
        ):
            raise LostChatbookLease("Chatbook belongs to another Jobs source")
        return record

    def retire(record):
        if action == "import":
            _retire_import(service, record, folder)

    def active_save(record):
        if save(record, active_only=True) is False:
            current = checked_record()
            if current.status == statuses.CANCELLED:
                retire(current)
                raise CancelledChatbook("Chatbook cancelled")
            raise LostChatbookLease("Chatbook already finalized")

    def check_cancelled() -> NoReturn:
        with manager.lock_live_lease(job_id, lease, cancel_requested=True, cancelled_uuid=source) as cancelled:
            if cancelled:
                row = checked_record()
                if row.status in active or row.status == statuses.CANCELLED:
                    if row.status != statuses.CANCELLED:
                        row.status = statuses.CANCELLED
                        row.completed_at = datetime.now(timezone.utc)
                        active_save(row)
                    retire(row)
                    raise CancelledChatbook("Chatbook cancelled")
        raise LostChatbookLease("Chatbook delivery lost its lease")

    def start_writes():
        with fenced() as current:
            if current:
                if not intent.exists():
                    _write_json(intent, {"writes_started": True})
                return
        raise LostChatbookLease("Import no longer owns its Jobs lease")

    def admitted():
        with fenced() as current:
            if current:
                row = checked_record()
                if row.status not in active:
                    retire(row)
                    return row
                row.status = statuses.IN_PROGRESS
                row.started_at = row.started_at or datetime.now(timezone.utc)
                row.metadata = {**(row.metadata or {}), "jobs_source_uuid": source}
                active_save(row)
                return row
        check_cancelled()

    async def work() -> dict:
        record = admitted()
        if record.status not in active:
            return _terminal(record, _result_of(record))
        record = deepcopy(record)
        draft = _BusinessDraft(service, record)
        if action == "import" and result_file.exists():
            receipt = json.loads(result_file.read_text(encoding="utf-8"))
            if receipt["source"] != source:
                raise LostChatbookLease("Chatbook receipt belongs to another Jobs source")
            result = receipt["result"]
            for name, value in receipt["record"].items():
                setattr(record, name, value)
            record.status = statuses(receipt["status"])
        elif action == "import" and intent.exists():
            record.status = statuses.FAILED
            record.error_message = (
                "Import interrupted after destination writes began; inspect the retained archive before retrying."
            )
            record.metadata["import_outcome_uncertain"] = True
            result = {}
        else:
            export_ctx = _export_target.set(stage_export if candidate else None)
            effect_ctx = _import_effect.set(start_writes if action == "import" else None)
            try:
                try:
                    result = await handler(draft, payload, business_id)
                except LostChatbookLease:
                    check_cancelled()
                except CancelledChatbook:
                    raise
                except Exception as exc:
                    if getattr(exc, "retryable", True) and draft.record.status != statuses.FAILED:
                        with fenced() as live:
                            if live:
                                raise
                        check_cancelled()
                    record.status = statuses.FAILED
                    record.error_message = str(exc)
                    result = {}
            finally:
                _import_effect.reset(effect_ctx)
                _export_target.reset(export_ctx)
            if action == "import":
                names = (
                    "metadata",
                    "progress_percentage",
                    "total_items",
                    "processed_items",
                    "successful_items",
                    "failed_items",
                    "skipped_items",
                    "warnings",
                    "conflicts",
                    "error_message",
                )
                values = {name: getattr(record, name) for name in names if hasattr(record, name)}
                _write_json(
                    result_file, {"source": source, "result": result, "record": values, "status": record.status.value}
                )
        with fenced() as current:
            if current:
                stored = checked_record()
                if stored.status == statuses.CANCELLED:
                    retire(stored)
                    raise CancelledChatbook("Chatbook cancelled")
                if stored.status in (statuses.COMPLETED, statuses.FAILED):
                    retire(stored)
                    return _terminal(stored, _result_of(stored))
                record.completed_at = datetime.now(timezone.utc)
                promoted = None
                if (
                    action == "export"
                    and record.status == ExportStatus.COMPLETED
                    and candidate is not None
                    and candidate.exists()
                ):
                    # The exporter supplies a sanitized, timestamped, randomly suffixed filename.
                    target = service.export_dir / download_name
                    target.touch(mode=0o600, exist_ok=False)
                    try:
                        os.replace(candidate, target)
                    except OSError:
                        target.unlink(missing_ok=True)
                        raise
                    promoted = target
                    record.output_path = str(target)
                    result["path"] = str(target)
                if record.status == statuses.COMPLETED:
                    record.metadata = {**(record.metadata or {}), "jobs_source_uuid": source, "jobs_result": result}
                else:
                    record.metadata.pop("jobs_source_uuid", None)
                try:
                    active_save(record)
                except (Exception, asyncio.CancelledError):
                    if promoted is not None:
                        # The write may have committed before the caller saw an
                        # error. Only remove this attempt's ZIP if the owner row
                        # confirms it is unreferenced. A failed read returns None.
                        persisted = get(business_id)
                        if persisted is not None and persisted.output_path != str(promoted):
                            promoted.unlink(missing_ok=True)
                    raise
                retire(record)
                return _terminal(record, result)
        check_cancelled()

    if lock:
        while not lock.acquire():
            if not manager.owns_live_lease(job_id, lease):
                # Cancellation cleanup requires the same reader lock.
                with fenced(cancellation=True) as cancelling:
                    if not cancelling:
                        raise LostChatbookLease("Chatbook delivery lost its lease")
            await asyncio.sleep(0.05)
    try:
        (candidate.parent if candidate else folder).mkdir(mode=0o700, parents=True, exist_ok=True)
        return await await_owned_worker(work())
    finally:
        if candidate:
            candidate.unlink(missing_ok=True)
        if lock:
            try:
                current = get(business_id)
                if current and current.status == statuses.CANCELLED:
                    retire(current)
                elif current is None and original is not None:
                    # An explicit deletion can follow cancellation before the reader drains.
                    with manager.lock_live_lease(
                        job_id, lease, cancel_requested=True, cancelled_uuid=source
                    ) as cancelled:
                        if cancelled:
                            retire(original)
                try:
                    folder.rmdir()
                except (FileNotFoundError, OSError):
                    pass  # Durable evidence survives an interrupted import.
            finally:
                lock.release()
