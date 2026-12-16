"""Persist the canonical bytes of one file-export Job under its immutable owner receipt."""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import shutil
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from tldw_Server_API.app.core import get_storage_service
from tldw_Server_API.app.core.AuthNZ.exceptions import StorageError
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.file_export_handoffs import FileExportHandoffs
from tldw_Server_API.app.core.Storage import generated_file_helpers
from tldw_Server_API.app.core.Storage.file_integrity import generated_file_bytes_match
from tldw_Server_API.app.core.Utils.path_utils import safe_join


def install_export_file(destination: Path, *, content: bytes | None = None, source: Path | None = None) -> None:
    """Install under an owning database lock. A new attempt can discard an interrupted staging file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged = destination.with_name(f".{destination.name}.part")
    staged.unlink(missing_ok=True)
    try:
        with staged.open("xb") as target:
            if content is not None:
                target.write(content)
            elif source is not None:
                with source.open("rb") as incoming:
                    shutil.copyfileobj(incoming, target)
            else:
                raise ValueError("An export requires bytes or a source path")
        os.replace(staged, destination)
    finally:
        staged.unlink(missing_ok=True)


def _checked_path(record: dict[str, Any], user_id: int) -> Path:
    root = DatabasePaths.get_user_outputs_dir(user_id).resolve()
    if int(record["user_id"]) != user_id or record.get("is_deleted"):
        raise StorageError("File export registration is unavailable")
    path: Path = (root / record["storage_path"]).resolve()
    if not path.is_relative_to(root) or not generated_file_bytes_match(
        path,
        expected_size=int(record["file_size_bytes"]),
        checksum=record.get("checksum"),
    ):
        raise StorageError("Registered file export bytes are unavailable")
    return path


async def registered_export(user_id: int, generation: str) -> dict[str, Any] | None:
    service = await generated_file_helpers.get_storage_service()
    repo = await service.get_generated_files_repo()
    row = await repo.get_file_by_uuid(generation)
    if row is not None:
        await asyncio.to_thread(_checked_path, row, user_id)
    return row


def _file_kind(file_type: str, export_format: str) -> tuple[str, str, str]:
    if file_type == "image":
        return "image", "image_gen", "images"
    if file_type == "data_table" and export_format in {"csv", "xls", "xlsx"}:
        return "spreadsheet", "data_tables", "spreadsheets"
    return "export", "export", "exports"


def job_filename(generation: str, export_format: str) -> str:
    """Address these bytes even if their original file_artifacts row has been purged."""
    if not re.fullmatch(r"[a-z0-9]{1,12}", export_format):
        raise ValueError("Invalid file export extension")
    return f"file_{UUID(generation)}.{export_format}"


def _contained_file(root: Path, relative: Path) -> Path:
    path = safe_join(str(root), relative.as_posix())
    if path is None:
        raise StorageError("Invalid file export location")
    return Path(path)


async def abandon_job_export(
    user_id: int,
    generation: str,
    settings: dict[str, Any],
    handoffs: FileExportHandoffs,
) -> None:
    """Remove an unpublished generation's files and refund only its own registration."""
    _, _, folder = _file_kind(settings["file_type"], settings["format"])
    try:
        filename = job_filename(generation, settings["format"])
    except ValueError:
        # A legacy Job may have an invalid requested format and could never install these bytes.
        return
    relative = Path(folder) / filename
    service = await generated_file_helpers.get_storage_service()
    async with service.file_export_transaction(user_id) as (bound, repo):
        if not await asyncio.to_thread(handoffs.needs_retirement, generation):
            return
        record: dict[str, Any] | None = await repo.get_file_by_uuid(generation)
        if record and (record["user_id"] != user_id or record["storage_path"] != relative.as_posix()):
            raise StorageError("File export registration changed owner or path")

        def remove_path(path: Path) -> None:
            path.unlink(missing_ok=True)
            path.with_name(f".{path.name}.part").unlink(missing_ok=True)

        download = _contained_file(DatabasePaths.get_user_temp_outputs_dir(user_id), Path(filename))
        await asyncio.to_thread(
            handoffs.clean_unreferenced_download, generation, filename, lambda: remove_path(download)
        )
        await asyncio.to_thread(remove_path, _contained_file(DatabasePaths.get_user_outputs_dir(user_id), relative))
        if record:
            await bound.unregister_generated_file(record["id"], hard_delete=True)


async def save_job_export(
    *,
    user_id: int,
    generation: str,
    file_id: int,
    file_type: str,
    export_format: str,
    content: bytes,
    content_type: str | None,
    expires_at: datetime | None,
    authorize: Callable[[], bool],
) -> dict[str, Any]:
    """Store exactly one generated file and charge its owner once, including ambiguous-commit replay."""
    generation = str(UUID(generation))
    category, feature, folder = _file_kind(file_type, export_format)
    filename = job_filename(generation, export_format)
    relative = Path(folder) / filename
    destination = _contained_file(DatabasePaths.get_user_outputs_dir(user_id), relative)
    service = await generated_file_helpers.get_storage_service()
    async with service.file_export_transaction(user_id) as (bound, repo):
        record: dict[str, Any] | None = await repo.get_file_by_uuid(generation)
        if record is not None:
            await asyncio.to_thread(_checked_path, record, user_id)
            return record
        if not await asyncio.to_thread(authorize):
            raise StorageError("File export is no longer pending")
        await bound.check_combined_quota(user_id, len(content), raise_on_exceed=True)
        # Wait for any in-flight local write before releasing the serialization lock on cancellation.
        writing = asyncio.create_task(asyncio.to_thread(install_export_file, destination, content=content))
        try:
            await asyncio.shield(writing)
            registered: dict[str, Any] = await bound.register_generated_file(
                user_id=user_id,
                filename=filename,
                storage_path=relative.as_posix(),
                file_category=category,
                source_feature=feature,
                file_size_bytes=len(content),
                original_filename=f"file_{file_id}.{export_format}",
                mime_type=content_type,
                checksum=hashlib.sha256(content).hexdigest(),
                source_ref=f"file_artifact:{file_id}",
                expires_at=expires_at,
                is_transient=True,
                check_quota=False,
                file_uuid=generation,
            )
            return registered
        except BaseException:
            # Registration has not left its owning transaction. A failure of the outer commit
            # itself keeps the complete, deterministic path for the next receipt lookup.
            try:
                await writing
            finally:
                destination.unlink(missing_ok=True)
            raise
