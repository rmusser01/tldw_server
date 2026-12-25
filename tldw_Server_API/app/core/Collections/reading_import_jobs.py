from __future__ import annotations

import asyncio
import csv
import json
import os
import stat
import tempfile
from collections.abc import Iterator
from itertools import islice
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from loguru import logger

from tldw_Server_API.app.core.Collections.reading_importers import (
    detect_import_source,
    parse_reading_import,
)
from tldw_Server_API.app.core.Collections.reading_service import ReadingService
from tldw_Server_API.app.core.DB_Management.db_path_utils import (
    DatabasePaths,
    normalize_output_storage_filename,
)
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.exceptions import InvalidStoragePathError
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.testing import is_truthy
from tldw_Server_API.app.core.Utils.path_utils import safe_join

READING_IMPORT_DOMAIN = "reading"
READING_IMPORT_JOB_TYPE = "reading_import"


def _env_int(name: str, default: int, *, minimum: int | None = None) -> int:
    """Read an integer environment variable with fallback validation."""
    raw = os.getenv(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        logger.warning("Invalid integer for {}: {!r}; using default={}", name, raw, default)
        return default
    if minimum is not None and value < minimum:
        logger.warning("Out-of-range integer for {}: {}; minimum={}; using default={}", name, value, minimum, default)
        return default
    return value


MAX_READING_IMPORT_BYTES = _env_int("READING_IMPORT_MAX_BYTES", 10 * 1024 * 1024, minimum=1)


class ReadingImportJobError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        backoff_seconds: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        if backoff_seconds is not None:
            self.backoff_seconds = backoff_seconds


def reading_import_queue() -> str:
    queue = (os.getenv("READING_IMPORT_JOBS_QUEUE") or "default").strip()
    return queue or "default"


_READ_CHUNK_BYTES = 64 * 1024


def _atomic_write_bytes(target: Path, raw_bytes: bytes | bytearray) -> None:
    """Write staged bytes atomically via a same-directory temp file so failures never orphan partial files."""
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent,
            prefix=f".tmp_{target.name}_",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(raw_bytes)
            handle.flush()
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                logger.debug("reading_import: failed to unlink temp staged file")


def stage_reading_import_file(
    *,
    user_id: int | str,
    filename: str | None,
    raw_bytes: bytes | bytearray,
    job_uuid: UUID | None = None,
) -> Path:
    imports_dir = DatabasePaths.get_user_reading_imports_dir(user_id)
    if job_uuid is not None:
        target = imports_dir / f"reading_job_{job_uuid.hex}"
        _atomic_write_bytes(target, raw_bytes)
        return target
    imports_dir_resolved = imports_dir.resolve()
    try:
        safe_name = normalize_output_storage_filename(
            filename or "reading_import",
            allow_absolute=False,
            reject_relative_with_separators=True,
            expand_user=False,
            base_resolved=imports_dir_resolved,
            check_relative_containment=True,
        )
    except InvalidStoragePathError:
        safe_name = "reading_import"
    if not safe_name:
        safe_name = "reading_import"
    token = uuid4().hex
    target_name = f"reading_import_{token}_{safe_name}"
    target_path = safe_join(
        str(imports_dir_resolved),
        target_name,
        error_factory=lambda _exc: ReadingImportJobError("reading_import_path_escape", retryable=False),
    )
    target = Path(target_path)
    try:
        target.relative_to(imports_dir_resolved)
    except ValueError:
        safe_name = "reading_import"
        target = (imports_dir / f"reading_import_{token}_{safe_name}").resolve()
    _atomic_write_bytes(target, raw_bytes)
    return target


def resolve_reading_import_file(user_id: int | str, file_token: str) -> Path:
    token = str(file_token or "").strip()
    if not token:
        raise ReadingImportJobError("reading_import_missing_file", retryable=False)
    try:
        safe_token = normalize_output_storage_filename(
            token,
            allow_absolute=False,
            reject_relative_with_separators=True,
            expand_user=False,
        )
    except InvalidStoragePathError as exc:
        raise ReadingImportJobError("reading_import_invalid_file_token", retryable=False) from exc
    if safe_token != token:
        raise ReadingImportJobError("reading_import_invalid_file_token", retryable=False)

    imports_dir = DatabasePaths.get_user_reading_imports_dir(user_id).resolve()
    candidate = (imports_dir / safe_token).resolve()
    try:
        candidate.relative_to(imports_dir)
    except ValueError as exc:
        raise ReadingImportJobError("reading_import_path_escape", retryable=False) from exc
    try:
        st = candidate.stat()
    except FileNotFoundError as exc:
        raise ReadingImportJobError("reading_import_file_not_found", retryable=False) from exc
    if not stat.S_ISREG(st.st_mode):
        raise ReadingImportJobError("reading_import_invalid_file_token", retryable=False)
    return candidate


def _parse_payload(payload: Any) -> dict[str, Any]:
    if isinstance(payload, dict):
        return payload
    if isinstance(payload, str):
        try:
            parsed = json.loads(payload)
        except Exception:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _coerce_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return is_truthy(str(value).strip().lower())


def _resolve_user_id(job: dict[str, Any], payload: dict[str, Any]) -> int:
    owner = job.get("owner_user_id") or payload.get("user_id")
    if owner is None or str(owner).strip() == "":
        return int(DatabasePaths.get_single_user_id())
    return int(owner)


def _read_staged_import(path: Path) -> bytes:
    """Bound the actual read in chunks without upfront MAX_READING_IMPORT_BYTES allocation."""
    remaining = MAX_READING_IMPORT_BYTES + 1
    buf = bytearray()
    with path.open("rb") as stream:
        while remaining > 0:
            chunk = stream.read(min(remaining, _READ_CHUNK_BYTES))
            if not chunk:
                break
            buf.extend(chunk)
            remaining -= len(chunk)
    return bytes(buf)


async def handle_reading_import_job(job: dict[str, Any]) -> dict[str, Any]:
    payload = _parse_payload(job.get("payload"))
    user_id = _resolve_user_id(job, payload)
    file_token = payload.get("file_token") or payload.get("file_path")
    if not file_token:
        raise ReadingImportJobError("reading_import_missing_file", retryable=False)
    source = (payload.get("source") or "auto").strip().lower()
    merge_tags = _coerce_bool(payload.get("merge_tags"), True)
    filename = payload.get("filename")

    job_uuid = str(UUID(str(job["uuid"])))
    import_path = await asyncio.to_thread(_job_input_path, user_id, job_uuid, str(file_token))
    raw_bytes = await asyncio.to_thread(_read_staged_import, import_path)
    if not raw_bytes:
        raise ReadingImportJobError("reading_import_empty")
    if len(raw_bytes) > MAX_READING_IMPORT_BYTES:
        raise ReadingImportJobError("reading_import_too_large")

    try:
        if source == "auto":
            source = detect_import_source(filename, raw_bytes)
        items = parse_reading_import(raw_bytes, source=source, filename=filename)
    except (ValueError, TypeError, AttributeError, csv.Error) as exc:
        raise ReadingImportJobError(f"reading_import_invalid:{exc}") from exc

    def persist() -> dict[str, Any]:
        # Entered on the worker thread that checks out the connection; the receipt is owner-only.
        with scoped_context(user_id=int(user_id), is_admin=False):
            service = ReadingService(user_id)

            def apply(connection: Any) -> dict[str, Any]:
                result = service.import_items(
                    items=items, merge_tags=merge_tags, origin_type=source, connection=connection,
                )
                return {
                    "source": source,
                    "imported": result.imported,
                    "updated": result.updated,
                    "skipped": result.skipped,
                    "errors": result.errors,
                }

            try:
                return service.collections.apply_reading_import_once(job_uuid, apply)
            finally:
                service.collections.close()

    # Storage and other operational failures use the worker's configured retries.
    return await asyncio.to_thread(persist)


def _job_input_path(user_id: int, job_uuid: str, token: str) -> Path:
    """Adopt queued legacy filenames once so a restarted worker can locate them by UUID."""
    name = f"reading_job_{UUID(job_uuid).hex}"
    if token == name:
        return resolve_reading_import_file(user_id, token)
    if token.startswith("reading_job_"):
        raise ReadingImportJobError("reading_import_invalid_file_token")
    try:
        original = resolve_reading_import_file(user_id, token)
        return original.rename(original.with_name(name))
    except (FileNotFoundError, ReadingImportJobError) as exc:
        if isinstance(exc, ReadingImportJobError) and str(exc) != "reading_import_file_not_found":
            raise
        return resolve_reading_import_file(user_id, name)


async def cleanup_settled_reading_import(job: dict[str, Any], _outcome: object) -> None:
    """The SDK invokes this callback only after a durable terminal disposition."""
    owner = _resolve_user_id(job, _parse_payload(job.get("payload")))
    name = f"reading_job_{UUID(str(job['uuid'])).hex}"
    path = DatabasePaths.get_user_reading_imports_dir(owner) / name
    await asyncio.to_thread(path.unlink, missing_ok=True)


def staged_reading_imports() -> Iterator[Path]:
    """Enumerate only staged reading uploads, without creating owner directories."""
    base = DatabasePaths.resolve_user_db_base_dir()
    return base.glob(f"*/{DatabasePaths.READING_IMPORTS_SUBDIR}/reading_job_*")


def reclaim_settled_reading_imports(jm: JobManager, staged: Iterator[Path]) -> bool:
    """Recover a bounded batch of missed callbacks or out-of-worker cancellations."""
    try:
        batch = list(islice(staged, 32))
    except Exception as exc:
        logger.bind(error_type=type(exc).__name__).warning("Reading import cleanup enumeration deferred")
        return False
    for path in batch:
        owner = path.parent.parent.name
        token = path.name.removeprefix("reading_job_")
        if not owner.isdecimal():
            continue
        try:
            job_uuid = UUID(hex=token)
        except ValueError:
            continue
        if token != job_uuid.hex:
            continue
        try:
            if path.parent.is_symlink() or path.parent.parent.is_symlink():
                continue
            job = jm.get_job_or_archived_by_uuid(str(job_uuid), domain=READING_IMPORT_DOMAIN, owner_user_id=owner)
            if job and job.get("job_type") == READING_IMPORT_JOB_TYPE and job.get("status") in {
                "completed", "failed", "cancelled", "quarantined",
            }:
                path.unlink(missing_ok=True)
        except Exception as exc:
            logger.bind(error_type=type(exc).__name__).warning("Reading import cleanup deferred")
    return len(batch) == 32
