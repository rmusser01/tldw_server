from __future__ import annotations

import asyncio
import contextlib
import errno
import hashlib
import io
import os
import shutil
import stat
import tarfile
import tempfile
import zipfile
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

from tldw_Server_API.app.core.AuthNZ.database import await_cancellation_safe_cleanup
from tldw_Server_API.app.core.DB_Management.db_path_utils import (
    DatabasePaths,
    normalize_output_storage_filename,
)
from tldw_Server_API.app.core.Ingestion_Media_Processing.Plaintext.Plaintext_Files import (
    convert_document_to_text,
)
from tldw_Server_API.app.core.Ingestion_Sources.diffing import normalized_archive_member_paths
from tldw_Server_API.app.core.Ingestion_Sources.local_directory import (
    MEDIA_SUPPORTED_SUFFIXES,
    NOTES_SUPPORTED_SUFFIXES,
)
from tldw_Server_API.app.core.Ingestion_Sources.service import (
    create_source_artifact,
    delete_source_artifact,
    delete_source_snapshot,
    list_source_artifacts,
    list_source_snapshots,
)

SUPPORTED_ARCHIVE_SUFFIXES: frozenset[str] = frozenset(
    NOTES_SUPPORTED_SUFFIXES | MEDIA_SUPPORTED_SUFFIXES
)
_ZIP_ARCHIVE_SUFFIXES: tuple[str, ...] = (".zip",)
_TAR_ARCHIVE_SUFFIXES: tuple[str, ...] = (
    ".tar",
    ".tar.gz",
    ".tgz",
    ".tar.bz2",
    ".tbz2",
    ".tar.xz",
    ".txz",
)
ARCHIVE_UPLOAD_SUFFIXES: tuple[str, ...] = _ZIP_ARCHIVE_SUFFIXES + _TAR_ARCHIVE_SUFFIXES
_ARCHIVE_MAX_MEMBERS_ENV = "INGESTION_SOURCES_ARCHIVE_MAX_MEMBERS"
_ARCHIVE_MEMBER_MAX_BYTES_ENV = "INGESTION_SOURCES_ARCHIVE_MEMBER_MAX_BYTES"
_ARCHIVE_TOTAL_MAX_BYTES_ENV = "INGESTION_SOURCES_ARCHIVE_TOTAL_MAX_BYTES"
_DEFAULT_ARCHIVE_MAX_MEMBERS = 10_000
_DEFAULT_ARCHIVE_MEMBER_MAX_BYTES = 50 * 1024 * 1024
_DEFAULT_ARCHIVE_TOTAL_MAX_BYTES = 250 * 1024 * 1024
_ARCHIVE_READ_CHUNK_BYTES = 64 * 1024


@dataclass(frozen=True)
class _ArchiveMember:
    filename: str


@dataclass(frozen=True)
class ArchiveTextFile:
    """Private file owned by one worker invocation, never read from snapshot JSON."""

    path: Path


class _ArchiveFormatError(ValueError):
    """Raised when archive bytes do not match the requested container format."""


def _archive_limit_int(env_name: str, default: int) -> int:
    raw_value = os.getenv(env_name)
    if raw_value is None or raw_value.strip() == "":
        return default
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{env_name} must be a positive integer") from exc
    if value <= 0:
        raise ValueError(f"{env_name} must be a positive integer")
    return value


def _archive_limits() -> tuple[int, int, int]:
    return (
        _archive_limit_int(_ARCHIVE_MAX_MEMBERS_ENV, _DEFAULT_ARCHIVE_MAX_MEMBERS),
        _archive_limit_int(_ARCHIVE_MEMBER_MAX_BYTES_ENV, _DEFAULT_ARCHIVE_MEMBER_MAX_BYTES),
        _archive_limit_int(_ARCHIVE_TOTAL_MAX_BYTES_ENV, _DEFAULT_ARCHIVE_TOTAL_MAX_BYTES),
    )


def _read_archive_member_stream_limited(
    handle: Any, *, member_name: str, max_bytes: int, remaining: int, total_limit: int,
) -> bytes:
    chunks: list[bytes] = []
    total_read = 0
    while True:
        chunk = handle.read(min(_ARCHIVE_READ_CHUNK_BYTES, min(max_bytes, remaining) - total_read + 1))
        if not chunk:
            break
        total_read += len(chunk)
        if total_read > max_bytes:
            raise ValueError(
                f"Archive member '{member_name}' exceeds archive member size limit of {max_bytes} bytes"
            )
        if total_read > remaining:
            raise ValueError(f"Archive exceeds archive total uncompressed size limit of {total_limit} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


def process_pdf(file_input, *, filename: str, **kwargs):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF.PDF_Processing_Lib import (
        process_pdf as _process_pdf,
    )

    return _process_pdf(file_input, filename=filename, **kwargs)


def process_epub(file_path, **kwargs):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Books.Book_Processing_Lib import (
        process_epub as _process_epub,
    )

    return _process_epub(file_path, **kwargs)


def _is_safe_archive_member_name(member_name: str) -> bool:
    if not member_name:
        return False
    normalized = member_name.replace("\\", "/")
    if normalized.startswith("/"):
        return False
    pure_path = PurePosixPath(normalized)
    if ".." in pure_path.parts:
        return False
    return True


def _archive_kind_from_filename(filename: str) -> str | None:
    normalized = str(filename or "").strip().lower()
    if normalized.endswith(_ZIP_ARCHIVE_SUFFIXES):
        return "zip"
    if normalized.endswith(_TAR_ARCHIVE_SUFFIXES):
        return "tar"
    return None


def validate_archive_upload_filename(filename: str) -> str:
    normalized = str(filename or "").strip()
    if not normalized:
        raise ValueError("Archive upload filename is required.")
    if _archive_kind_from_filename(normalized) is None:
        supported = ", ".join(ARCHIVE_UPLOAD_SUFFIXES)
        raise ValueError(f"Unsupported archive type. Supported uploads: {supported}")
    return normalized


async def stage_archive_candidate(
    *,
    source_id: int,
    filename: str,
    current_snapshot: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "id": f"candidate-{uuid4()}",
        "source_id": int(source_id),
        "filename": filename,
        "status": "candidate",
        "previous_snapshot_id": None if current_snapshot is None else current_snapshot.get("id"),
    }


async def mark_snapshot_failed(candidate: dict[str, Any]) -> dict[str, Any]:
    candidate["status"] = "failed"
    return candidate


def _archive_members(
    source: Path | io.BytesIO,
    *,
    filename: str,
    suffixes: frozenset[str] | None,
    read_content: bool,
) -> Iterator[tuple[_ArchiveMember, bytes]]:
    """Walk metadata once and open only payloads needed by this sink."""
    kind = _archive_kind_from_filename(filename)
    if kind is None:
        kind = "zip" if zipfile.is_zipfile(source) else "tar"
        if isinstance(source, io.BytesIO):
            source.seek(0)
    max_members, member_limit, total_limit = _archive_limits()
    used = 0
    try:
        if kind == "zip":
            container = zipfile.ZipFile(source, "r")
        elif isinstance(source, Path):
            container = tarfile.open(name=str(source), mode="r|*")
        else:
            container = tarfile.open(fileobj=source, mode="r|*")
        with container as archive:
            members = archive.infolist() if kind == "zip" else iter(archive)
            for index, member in enumerate(members, 1):
                if index > max_members:
                    raise ValueError(f"Archive exceeds archive member count limit of {max_members} files")
                if kind == "zip":
                    if member.is_dir():
                        continue
                    name, size = member.filename, int(member.file_size)
                    if getattr(member, "flag_bits", 0) & 0x1:
                        raise ValueError("Encrypted ZIP archives are not supported.")
                    if stat.S_ISLNK((member.external_attr >> 16) & 0xFFFF):
                        raise ValueError(f"Archive contains symbolic link: {name}")
                else:
                    if member.isdir():
                        continue
                    name, size = member.name, int(member.size)
                    if member.issym() or member.islnk():
                        raise ValueError(f"Archive contains symbolic link: {name}")
                    if not member.isfile():
                        raise ValueError(f"Archive contains unsupported member type: {name}")
                if not _is_safe_archive_member_name(name):
                    raise ValueError(f"Archive contains unsafe path: {name}")
                if size > member_limit:
                    raise ValueError(f"Archive member '{name}' exceeds archive member size limit of {member_limit} bytes")
                if used + size > total_limit:
                    raise ValueError(f"Archive exceeds archive total uncompressed size limit of {total_limit} bytes")
                if suffixes is not None and PurePosixPath(name).suffix.lower() not in suffixes:
                    used += size
                    continue
                content = b""
                if read_content:
                    stream = archive.open(member, "r") if kind == "zip" else archive.extractfile(member)
                    if stream is None:
                        raise ValueError(f"Archive member could not be read: {name}")
                    with stream:
                        content = _read_archive_member_stream_limited(
                            stream, member_name=name, max_bytes=member_limit,
                            remaining=total_limit - used, total_limit=total_limit,
                        )
                used += max(size, len(content))
                yield _ArchiveMember(name), content
    except zipfile.BadZipFile as exc:
        raise _ArchiveFormatError(f"Invalid ZIP archive: {filename}") from exc
    except (tarfile.CompressionError, tarfile.ReadError, EOFError) as exc:
        raise _ArchiveFormatError(f"Invalid TAR archive: {filename}") from exc


def validate_archive_members(archive_bytes: bytes, *, filename: str) -> list[tuple[_ArchiveMember, bytes]]:
    """Compatibility for callers explicitly requesting every regular member's payload."""
    return list(_archive_members(io.BytesIO(archive_bytes), filename=filename, suffixes=None, read_content=True))


def build_archive_snapshot(
    members: Iterable[tuple[_ArchiveMember, bytes]],
) -> dict[str, dict[str, Any]]:
    items, failures = build_archive_snapshot_with_failures(members, sink_type="notes")
    if failures:
        first_failure = next(iter(failures.values()))
        raise ValueError(str(first_failure.get("error") or "Archive member ingestion failed."))
    return items


def _supported_archive_suffixes_for_sink(sink_type: str) -> frozenset[str]:
    if str(sink_type or "").strip().lower() == "media":
        return MEDIA_SUPPORTED_SUFFIXES
    return NOTES_SUPPORTED_SUFFIXES


def _raw_metadata_from_processing_result(
    result: dict[str, Any],
    *,
    source_format: str,
) -> dict[str, Any]:
    raw_metadata: dict[str, Any] = {"source_format": source_format}
    metadata = result.get("metadata")
    if isinstance(metadata, dict):
        raw_metadata.update(metadata)
        title = metadata.get("title")
        author = metadata.get("author")
        if title and "extracted_title" not in raw_metadata:
            raw_metadata["extracted_title"] = title
        if author and "extracted_author" not in raw_metadata:
            raw_metadata["extracted_author"] = author
    parser_used = result.get("parser_used")
    if parser_used:
        raw_metadata["parser_used"] = parser_used
    return raw_metadata


def _media_member_content_to_text(
    *,
    member_name: str,
    content: bytes,
) -> tuple[str, str, dict[str, Any]]:
    suffix = PurePosixPath(member_name).suffix.lower()
    filename = PurePosixPath(member_name).name or member_name
    if suffix == ".pdf":
        result = process_pdf(
            content,
            filename=filename,
            perform_chunking=False,
            perform_analysis=False,
        )
        if not isinstance(result, dict) or str(result.get("status") or "").strip().lower() == "error":
            raise ValueError(str((result or {}).get("error") or f"Failed to process PDF '{filename}'"))
        return (
            str(result.get("content") or ""),
            "pdf",
            _raw_metadata_from_processing_result(result, source_format="pdf"),
        )

    if suffix == ".epub":
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
                handle.write(content)
                temp_path = Path(handle.name)
            result = process_epub(
                str(temp_path),
                perform_chunking=False,
                perform_analysis=False,
            )
        finally:
            if temp_path is not None:
                with contextlib.suppress(FileNotFoundError, OSError):
                    temp_path.unlink()
        if not isinstance(result, dict) or str(result.get("status") or "").strip().lower() == "error":
            raise ValueError(str((result or {}).get("error") or f"Failed to process EPUB '{filename}'"))
        return (
            str(result.get("content") or ""),
            "epub",
            _raw_metadata_from_processing_result(result, source_format="epub"),
        )

    return _member_content_to_text(member_name=member_name, content=content, sink_type="notes")


def build_archive_snapshot_with_failures(
    members: Iterable[tuple[_ArchiveMember, bytes]],
    *,
    sink_type: str,
    text_dir: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Convert one supported member at a time, then normalize the manifest."""
    sink_type = str(sink_type or "").strip().lower()
    supported = _supported_archive_suffixes_for_sink(sink_type)
    names: list[str] = []
    items: dict[str, dict[str, Any]] = {}
    failures: dict[str, dict[str, Any]] = {}
    for member, content in members:
        name = member.filename
        suffix = PurePosixPath(name).suffix.lower()
        if suffix not in supported:
            continue
        names.append(name)
        try:
            if sink_type == "media" and suffix in {".epub", ".pdf"}:
                text, source_format, metadata = _media_member_content_to_text(member_name=name, content=content)
            else:
                text, source_format, metadata = _member_content_to_text(member_name=name, content=content, sink_type=sink_type)
        except (AttributeError, LookupError, OSError, RuntimeError, TimeoutError, TypeError, ValueError) as exc:
            items.pop(name, None)
            failures[name] = {"source_format": suffix.lstrip(".") or "unknown", "size": len(content), "error": str(exc)}
            continue
        encoded = text.encode("utf-8")
        item = {"text": text, "source_format": source_format, "raw_metadata": metadata,
                "size": len(content), "content_hash": hashlib.sha256(encoded).hexdigest()}
        if text_dir is not None:
            path = text_dir / str(len(names))
            path.write_bytes(encoded)
            item["text"] = ArchiveTextFile(path)
        failures.pop(name, None)
        items[name] = item

    paths = normalized_archive_member_paths(names)
    return (
        {paths[name]: {**item, "relative_path": paths[name]} for name, item in items.items()},
        {paths[name]: {**failure, "relative_path": paths[name]} for name, failure in failures.items()},
    )


def _member_content_to_text(
    *,
    member_name: str,
    content: bytes,
    sink_type: str,
) -> tuple[str, str, dict[str, Any]]:
    suffix = PurePosixPath(member_name).suffix.lower()
    if suffix == ".markdown":
        try:
            text_content = content.decode("utf-8")
        except UnicodeDecodeError:
            text_content = content.decode("latin-1")
        return text_content, "markdown", {}

    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
            handle.write(content)
            temp_path = Path(handle.name)
        if str(sink_type or "").strip().lower() == "media" and suffix in {".epub", ".pdf"}:
            return _media_member_content_to_text(member_name=member_name, content=content)
        return convert_document_to_text(temp_path)
    finally:
        if temp_path is not None:
            with contextlib.suppress(FileNotFoundError, OSError):
                temp_path.unlink()


def _archive_artifact_dir(*, user_id: int, source_id: int) -> Path:
    base_dir = DatabasePaths.get_user_base_directory(user_id)
    artifact_dir = base_dir / "ingestion_sources" / str(int(source_id)) / "archives"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    return artifact_dir


def archive_artifact_path(*, user_id: int, source_id: int, filename: str) -> Path:
    """Choose a unique artifact name under the source owner's storage directory."""
    safe_name = normalize_output_storage_filename(
        filename or "archive.zip",
        allow_absolute=False,
        reject_relative_with_separators=True,
        expand_user=False,
    )
    return _archive_artifact_dir(user_id=user_id, source_id=source_id) / f"{uuid4().hex}-{safe_name}"


async def persist_archive_artifact(
    db,
    *,
    user_id: int,
    source_id: int,
    snapshot_id: int,
    filename: str,
    archive_bytes: bytes,
) -> dict[str, Any]:
    storage_path = archive_artifact_path(
        user_id=user_id,
        source_id=source_id,
        filename=filename,
    )
    temp_path = storage_path.with_suffix(f"{storage_path.suffix}.tmp")
    temp_path.write_bytes(archive_bytes)
    temp_path.replace(storage_path)
    try:
        artifact = await record_archive_artifact(
            db,
            source_id=source_id,
            snapshot_id=snapshot_id,
            filename=filename,
            storage_path=storage_path,
            byte_size=len(archive_bytes),
            checksum=hashlib.sha256(archive_bytes).hexdigest(),
        )
    except BaseException:
        storage_path.unlink(missing_ok=True)
        raise
    return artifact


async def run_archive_file_io(operation: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """Join the file worker before cancellation can close or unlink its inputs."""
    return await await_cancellation_safe_cleanup(asyncio.to_thread(operation, *args, **kwargs))


def move_archive_file(source_path: Path, storage_path: Path) -> None:
    """Publish by rename, or copy across devices before the final atomic rename."""
    try:
        source_path.replace(storage_path)
        return
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise

    with contextlib.ExitStack() as cleanup:
        with tempfile.NamedTemporaryFile(dir=storage_path.parent, suffix=".tmp", delete=False) as target:
            copy_path = Path(target.name)
            cleanup.callback(copy_path.unlink, missing_ok=True)
            with source_path.open("rb") as source:
                shutil.copyfileobj(source, target, length=1024 * 1024)
        copy_path.replace(storage_path)
        source_path.unlink()


async def record_archive_artifact(
    db, *, source_id: int, snapshot_id: int, filename: str, storage_path: Path, byte_size: int, checksum: str
) -> dict[str, Any]:
    """Attach an already-prepared file to the snapshot metadata transaction."""
    return await create_source_artifact(
        db,
        source_id=source_id,
        snapshot_id=snapshot_id,
        artifact_kind="archive_upload",
        status="staged",
        storage_path=str(storage_path),
        metadata={"filename": filename or "archive.zip", "byte_size": int(byte_size), "checksum": checksum},
    )


async def persist_archive_artifact_from_file(
    db,
    *,
    user_id: int,
    source_id: int,
    snapshot_id: int,
    filename: str,
    staged_file_path: str | Path,
    byte_size: int,
    checksum: str,
) -> dict[str, Any]:
    """Consume an existing staged file for callers supplying their own connection."""
    source_path = Path(staged_file_path)
    async with contextlib.AsyncExitStack() as cleanup:
        cleanup.push_async_callback(run_archive_file_io, source_path.unlink, missing_ok=True)
        storage_path = await run_archive_file_io(
            archive_artifact_path, user_id=user_id, source_id=source_id, filename=filename
        )
        cleanup.push_async_callback(run_archive_file_io, storage_path.unlink, missing_ok=True)
        await run_archive_file_io(move_archive_file, source_path, storage_path)
        artifact = await record_archive_artifact(
            db,
            source_id=source_id,
            snapshot_id=snapshot_id,
            filename=filename,
            storage_path=storage_path,
            byte_size=byte_size,
            checksum=checksum,
        )
        cleanup.pop_all()
        return artifact


def load_archive_artifact_bytes(artifact: dict[str, Any]) -> bytes:
    storage_path = str(artifact.get("storage_path") or "").strip()
    if not storage_path:
        raise ValueError("Archive artifact is missing a storage_path.")
    path = Path(storage_path)
    if not path.exists():
        raise ValueError(f"Archive artifact is missing from storage: {path}")
    return path.read_bytes()


def build_archive_snapshot_from_bytes(
    *,
    archive_bytes: bytes,
    filename: str,
) -> dict[str, dict[str, Any]]:
    members = _archive_members(io.BytesIO(archive_bytes), filename=filename,
                               suffixes=_supported_archive_suffixes_for_sink("notes"), read_content=True)
    return build_archive_snapshot(members)


def build_archive_snapshot_from_bytes_with_failures(
    *, archive_bytes: bytes, filename: str, sink_type: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    members = _archive_members(io.BytesIO(archive_bytes), filename=filename,
                               suffixes=_supported_archive_suffixes_for_sink(sink_type), read_content=True)
    return build_archive_snapshot_with_failures(members, sink_type=sink_type)


def build_archive_snapshot_from_file(
    *, archive_path: Path, filename: str, sink_type: str, text_dir: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    members = _archive_members(archive_path, filename=filename,
                               suffixes=_supported_archive_suffixes_for_sink(sink_type), read_content=True)
    return build_archive_snapshot_with_failures(members, sink_type=sink_type, text_dir=text_dir)


def inspect_archive_candidate_file(*, archive_path: str | Path, filename: str, sink_type: str) -> dict[str, Any]:
    filename = validate_archive_upload_filename(filename)
    names = [member.filename for member, _ in _archive_members(
        Path(archive_path), filename=filename, suffixes=_supported_archive_suffixes_for_sink(sink_type),
        read_content=False,
    )]
    return {"filename": filename, "item_count": len(normalized_archive_member_paths(names))}


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_created_at(value: Any) -> datetime:
    raw = str(value or "").strip()
    if not raw:
        return _utc_now()
    try:
        return datetime.strptime(raw, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return _utc_now()


def _retention_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError):
        return default


def _remove_storage_path(storage_path: str | None) -> bool:
    if not storage_path:
        return False
    path = Path(str(storage_path))
    removed = False
    with contextlib.suppress(FileNotFoundError):
        path.unlink()
        removed = True
    current = path.parent
    for _ in range(3):
        with contextlib.suppress(OSError):
            current.rmdir()
        current = current.parent
    return removed


async def prune_archive_source_retention(
    db,
    *,
    source_id: int,
    successful_snapshots_to_keep: int | None = None,
    failed_snapshot_max_age_seconds: int | None = None,
    staged_snapshot_max_age_seconds: int | None = None,
) -> dict[str, int]:
    success_keep_count = max(
        1,
        successful_snapshots_to_keep
        if successful_snapshots_to_keep is not None
        else _retention_int("INGESTION_SOURCES_SUCCESSFUL_SNAPSHOT_RETENTION_COUNT", 3),
    )
    failed_max_age = (
        failed_snapshot_max_age_seconds
        if failed_snapshot_max_age_seconds is not None
        else _retention_int("INGESTION_SOURCES_FAILED_SNAPSHOT_RETENTION_SECONDS", 86400)
    )
    staged_max_age = (
        staged_snapshot_max_age_seconds
        if staged_snapshot_max_age_seconds is not None
        else _retention_int("INGESTION_SOURCES_STAGED_SNAPSHOT_RETENTION_SECONDS", 3600)
    )

    snapshots = await list_source_snapshots(db, source_id=source_id)
    artifacts = await list_source_artifacts(db, source_id=source_id, artifact_kind="archive_upload")
    artifacts_by_snapshot: dict[int, list[dict[str, Any]]] = {}
    for artifact in artifacts:
        snapshot_id = artifact.get("snapshot_id")
        if snapshot_id is None:
            continue
        artifacts_by_snapshot.setdefault(int(snapshot_id), []).append(artifact)

    now = _utc_now()
    success_snapshot_ids = [
        int(snapshot["id"])
        for snapshot in snapshots
        if str(snapshot.get("status") or "").strip().lower() == "success"
    ]
    kept_success_ids = set(success_snapshot_ids[:success_keep_count])

    deleted_snapshots = 0
    deleted_artifacts = 0
    deleted_files = 0
    for snapshot in snapshots:
        snapshot_id = int(snapshot["id"])
        status = str(snapshot.get("status") or "").strip().lower()
        created_at = _parse_created_at(snapshot.get("created_at"))
        age_seconds = max(0, int((now - created_at).total_seconds()))
        should_delete = False
        if status == "success":
            should_delete = snapshot_id not in kept_success_ids
        elif status in {"cancelled", "failed", "superseded"}:
            should_delete = age_seconds >= max(0, failed_max_age)
        elif status == "staged" and not snapshot["summary"].get("upload_job"):
            should_delete = age_seconds >= max(0, staged_max_age)

        if not should_delete:
            continue

        for artifact in artifacts_by_snapshot.get(snapshot_id, []):
            if _remove_storage_path(artifact.get("storage_path")):
                deleted_files += 1
            await delete_source_artifact(db, artifact_id=int(artifact["id"]))
            deleted_artifacts += 1
        # Modern upload jobs can be redelivered after content retention expires.
        # Keep their small terminal identity/result rows with the source.
        if not snapshot["summary"].get("upload_job"):
            await delete_source_snapshot(db, snapshot_id=snapshot_id)
            deleted_snapshots += 1

    return {
        "deleted_snapshots": deleted_snapshots,
        "deleted_artifacts": deleted_artifacts,
        "deleted_files": deleted_files,
    }


async def apply_archive_candidate(
    *,
    source_id: int,
    archive_bytes: bytes,
    filename: str,
    current_snapshot: dict[str, Any] | None,
) -> dict[str, Any]:
    candidate = await stage_archive_candidate(
        source_id=source_id,
        filename=filename,
        current_snapshot=current_snapshot,
    )
    try:
        items = build_archive_snapshot_from_bytes(archive_bytes=archive_bytes, filename=filename)
    except Exception:
        await mark_snapshot_failed(candidate)
        raise

    candidate["status"] = "staged"
    return {
        "candidate_snapshot": candidate,
        "items": items,
    }
