from __future__ import annotations

"""
Core helpers for sourcing media inputs (uploads, temp dirs).

This module centralizes logic that was previously implemented directly in
the former monolithic media endpoint module (TempDirManager and
save/upload helpers) so that process-only endpoints and ingestion pipelines
can share a single implementation.

Behavior is intentionally kept backwards compatible with the original helpers.
"""

import asyncio
import math
import shutil
import tempfile
import uuid
from pathlib import Path
from pathlib import Path as FilePath
from typing import Any

import aiofiles
import anyio

from tldw_Server_API.app.core.config import loaded_config_data
from tldw_Server_API.app.core.Ingestion_Media_Processing.logging_safety import exception_type_for_log
from tldw_Server_API.app.core.Ingestion_Media_Processing.Upload_Sink import (
    FileValidationError,
    FileValidator,
    ValidationResult,
    _extension_candidates,
    process_and_validate_file,
)
from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import await_owned_worker
from tldw_Server_API.app.core.Utils.Utils import logging, sanitize_filename
from tldw_Server_API.app.core.Utils.Utils import logging as logger

_VIDEO_UPLOAD_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv", ".ogm", ".webm", ".flv", ".wmv", ".mpg", ".mpeg",
}


def first_saved_filename(saved_files: Any) -> str | None:
    """Return the first upload's original name without changing caller error handling."""
    return saved_files[0].get("original_filename") if saved_files else None


class TempDirManager:
    """
    Context manager for temporary directories used during media processing.

    This is a direct extraction of the implementation previously defined in
    the endpoint-local media helpers, with behavior preserved for
    compatibility.
    """

    def __init__(self, prefix: str = "media_processing_", *, cleanup: bool = True) -> None:
        self.temp_dir_path: FilePath | None = None
        self.prefix = prefix
        self._cleanup = cleanup
        self._created = False

    def __enter__(self) -> FilePath:
        self.temp_dir_path = FilePath(tempfile.mkdtemp(prefix=self.prefix))
        self._created = True
        logging.info("Created temporary upload directory")
        return self.temp_dir_path

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._created and self.temp_dir_path and self._cleanup:
            # remove the fragile exists-check and always try to clean up
            try:
                shutil.rmtree(self.temp_dir_path, ignore_errors=True)
                logging.info("Cleaned up temporary upload directory")
            except Exception as e:  # pragma: no cover - defensive logging
                logging.error("Temporary upload directory cleanup failed (error_type={})", exception_type_for_log(e))
        self.temp_dir_path = None
        self._created = False

    def get_path(self) -> FilePath:
        """
        Return the underlying temporary directory path.

        Raises:
            RuntimeError: if the directory has not been created or was cleaned up.
        """
        if not self._created or self.temp_dir_path is None:
            raise RuntimeError("Temporary directory not created or already cleaned up.")
        return self.temp_dir_path


def _validate_saved_upload(
    local_file_path: Path,
    original_filename: str,
    file_extension: str,
    validator: FileValidator,
    expected_media_type_key: str | None,
    normalized_allowed_extensions: set[str] | None,
    skip_archive_scanning: bool,
) -> ValidationResult:
    """Keep MIME, archive and sanitizer work together on the validation worker."""
    archive_exts = {
        ".zip",
        ".tar",
        ".tgz",
        ".tar.gz",
        ".tbz2",
        ".tar.bz2",
        ".txz",
        ".tar.xz",
    }
    is_pst_ost = file_extension in {".pst", ".ost"}
    pst_accepted = normalized_allowed_extensions is not None and (
        ".pst" in normalized_allowed_extensions or ".ost" in normalized_allowed_extensions
    )

    if skip_archive_scanning and file_extension in archive_exts:
        return validator.validate_file(
            local_file_path,
            original_filename=original_filename,
            media_type_key="archive",
        )
    elif is_pst_ost and pst_accepted:
        return validator.validate_file(
            local_file_path,
            original_filename=original_filename,
            media_type_key="email",
            allowed_mimetypes_override=set(),
        )
    else:
        try:
            from tldw_Server_API.app.core.Ingestion_Media_Processing.Upload_Sink import (
                _resolve_media_type_key as _resolve_media_type_key_for_upload,
            )

            inferred_media_key = _resolve_media_type_key_for_upload(
                original_filename or str(local_file_path)
            )
        except Exception:
            inferred_media_key = None
        media_key_override = expected_media_type_key or inferred_media_key
        return process_and_validate_file(
            local_file_path,
            validator,
            original_filename=original_filename,
            media_type_key_override=media_key_override,
            preserve_original=True,
        )


async def _close_upload(file: Any) -> None:
    """Release either an async upload or a synchronous file wrapper."""
    close = getattr(file, "close", None)
    if asyncio.iscoroutinefunction(close):
        with anyio.CancelScope(shield=True):
            await close()
    elif callable(close):
        close()


async def save_uploaded_files(
    files: list[aiofiles.threadpool.binary.AsyncBufferedIOBase],  # UploadFile duck type
    temp_dir: Path,
    validator: FileValidator,
    expected_media_type_key: str | None = None,
    allowed_extensions: list[str] | None = None,
    *,
    skip_archive_scanning: bool = False,
    max_upload_bytes: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Save uploaded files to a temporary directory, validating them via FileValidator.

    Args:
        files: List of FastAPI `UploadFile`-like objects.
        temp_dir: Temporary directory where files will be written.
        validator: Shared `FileValidator` instance.
        expected_media_type_key: Optional media-type key hint used for validation.
        allowed_extensions: Optional list of allowed file extensions.
        skip_archive_scanning: When True, relaxes deep archive scanning for some types.
        max_upload_bytes: Optional server-derived bound in addition to media policy.

    Returns:
        processed_files: List of dicts for successfully saved files:
            "path" is the processing path. Each item also has "original_filename" and
            "input_ref", plus "original_path" only when sanitization created a separate file.
        file_handling_errors: List of dicts for failures:
            `{"original_filename": str, "input_ref": str, "status": "Error", "error": str}`.
    """
    if max_upload_bytes is not None and (type(max_upload_bytes) is not int or max_upload_bytes < 1):
        raise ValueError("max_upload_bytes must be a positive integer")
    processed_files: list[dict[str, Any]] = []
    file_handling_errors: list[dict[str, Any]] = []
    used_secure_names: set[str] = set()

    normalized_allowed_extensions = {ext.lower().strip() for ext in allowed_extensions} if allowed_extensions else None
    logger.debug(f"Allowed extensions for upload: {normalized_allowed_extensions}")

    for index, file in enumerate(files):
        original_filename = getattr(file, "filename", None)
        input_ref = original_filename or f"upload_{uuid.uuid4()}"
        local_file_path: Path | None = None

        try:
            if not original_filename:
                logger.warning("File upload rejected: missing filename")
                file_handling_errors.append(
                    {
                        "original_filename": "N/A",
                        "input_ref": input_ref,
                        "status": "Error",
                        "error": "File uploaded without a filename.",
                    }
                )
                continue

            original_name = FilePath(original_filename).name
            candidates = _extension_candidates(original_name)
            file_extension = (
                candidates[0] if candidates else FilePath(original_name).suffix.lower()
            )

            blocked_extensions = {
                ".exe",
                ".bat",
                ".cmd",
                ".com",
                ".scr",
                ".vbs",
                ".vbe",
                ".ws",
                ".wsf",
                ".wsc",
                ".wsh",
                ".ps1",
                ".ps1xml",
                ".ps2",
                ".ps2xml",
                ".psc1",
                ".psc2",
                ".msh",
                ".msh1",
                ".msh2",
                ".mshxml",
                ".msh1xml",
                ".msh2xml",
                ".scf",
                ".lnk",
                ".inf",
                ".reg",
                ".dll",
                ".app",
                ".sh",
                ".csh",
                ".ksh",
                ".bash",
                ".zsh",
                ".fish",
                ".jar",
                ".msi",
                ".dmg",
                ".pkg",
                ".deb",
                ".rpm",
                ".appimage",
                ".snap",
            }
            if expected_media_type_key == "code" or (normalized_allowed_extensions and ".js" in normalized_allowed_extensions):
                blocked_extensions.discard(".js")

            if file_extension in blocked_extensions:
                logger.warning("File upload rejected: dangerous extension")
                file_handling_errors.append(
                    {
                        "original_filename": original_filename,
                        "input_ref": input_ref,
                        "status": "Error",
                        "error": f"File type '{file_extension}' is not allowed for security reasons",
                    }
                )
                continue

            if normalized_allowed_extensions and not any(
                c in normalized_allowed_extensions for c in (candidates or [file_extension])
            ):
                logger.warning("File upload rejected: disallowed extension")
                file_handling_errors.append(
                    {
                        "original_filename": original_filename,
                        "input_ref": input_ref,
                        "status": "Error",
                        "error": (
                            f"Invalid file type ('{file_extension}'). "
                            f"Allowed extensions: {', '.join(allowed_extensions or [])}"
                        ),
                    }
                )
                continue

            original_stem = FilePath(original_name).stem
            if file_extension and original_name.lower().endswith(file_extension):
                original_stem = original_name[: -len(file_extension)] or original_stem
            max_total_filename_len = 200
            secure_base = sanitize_filename(
                original_stem,
                max_total_length=max_total_filename_len,
                extension=file_extension,
            )

            def _build_filename(base: str, ext: str, suffix: str | None = None, _max_len=max_total_filename_len) -> str:
                suffix_txt = f"_{suffix}" if suffix else ""
                reserved = len(suffix_txt) + len(ext)
                available = _max_len - reserved
                trunc_base = base if len(base) <= available else base[: max(1, available)]
                return f"{trunc_base}{suffix_txt}{ext}"

            secure_filename = _build_filename(secure_base, file_extension)
            counter = 0
            temp_path_to_check = temp_dir / secure_filename
            while secure_filename in used_secure_names or temp_path_to_check.exists():
                counter += 1
                secure_filename = _build_filename(secure_base, file_extension, str(counter))
                temp_path_to_check = temp_dir / secure_filename
                if counter > 100:
                    raise OSError(
                        f"Could not generate unique filename for {original_filename} after {counter} attempts."
                    )

            used_secure_names.add(secure_filename)
            local_file_path = temp_dir / secure_filename

            logger.info("Saving uploaded file")

            inferred_media_key: str | None = None
            if candidates:
                if any(c in _VIDEO_UPLOAD_EXTENSIONS for c in candidates):
                    inferred_media_key = "video"
                elif any(
                    c
                    in {
                        ".mp3",
                        ".aac",
                        ".flac",
                        ".wav",
                        ".ogg",
                        ".m4a",
                        ".wma",
                    }
                    for c in candidates
                ):
                    inferred_media_key = "audio"
                elif any(c in {".pdf"} for c in candidates):
                    inferred_media_key = "pdf"
                elif any(c in {".epub", ".mobi", ".azw"} for c in candidates):
                    inferred_media_key = "ebook"
                elif any(c in {".eml", ".mbox", ".pst", ".ost"} for c in candidates):
                    inferred_media_key = "email"
                elif any(c in {".html", ".htm", ".xhtml"} for c in candidates):
                    inferred_media_key = "html"
                elif any(c in {".xml", ".opml"} for c in candidates):
                    inferred_media_key = "xml"
                elif any(c in {".txt", ".md", ".markdown", ".docx", ".rtf", ".json"} for c in candidates):
                    inferred_media_key = "document"
                elif any(
                    c
                    in {
                        ".zip",
                        ".tar",
                        ".tgz",
                        ".tar.gz",
                        ".tbz2",
                        ".tar.bz2",
                        ".txz",
                        ".tar.xz",
                    }
                    for c in candidates
                ):
                    inferred_media_key = "archive"
                elif any(
                    c
                    in {
                        ".py",
                        ".c",
                        ".h",
                        ".cpp",
                        ".hpp",
                        ".cc",
                        ".cxx",
                        ".cs",
                        ".java",
                        ".kt",
                        ".kts",
                        ".swift",
                        ".rs",
                        ".go",
                        ".rb",
                        ".php",
                        ".pl",
                        ".lua",
                        ".sql",
                        ".yaml",
                        ".yml",
                        ".toml",
                        ".ini",
                        ".cfg",
                        ".conf",
                        ".ts",
                        ".tsx",
                        ".jsx",
                        ".js",
                    }
                    for c in candidates
                ):
                    inferred_media_key = "code"

            max_cfg_bytes: int | None = None
            try:
                size_key = expected_media_type_key or inferred_media_key
                cfg = validator.get_media_config(size_key)
                if cfg:
                    if size_key == "archive":
                        size_mb = cfg.get("archive_file_size_mb") or cfg.get("max_size_mb")
                    else:
                        size_mb = cfg.get("max_size_mb")
                    if isinstance(size_mb, (int, float)) and size_mb > 0:
                        max_cfg_bytes = int(math.ceil(size_mb)) * 1024 * 1024
            except Exception:
                max_cfg_bytes = None
            if max_cfg_bytes is None and not (inferred_media_key or expected_media_type_key):
                try:
                    media_cfg = loaded_config_data.get("media_processing", {}) if loaded_config_data else {}
                    fallback_mb = media_cfg.get("max_unknown_file_size_mb")
                    if fallback_mb is None:
                        fallback_mb = media_cfg.get("max_document_file_size_mb", 50)
                    if isinstance(fallback_mb, (int, float)) and fallback_mb > 0:
                        max_cfg_bytes = int(math.ceil(fallback_mb)) * 1024 * 1024
                except Exception:
                    max_cfg_bytes = None

            if max_upload_bytes is not None:
                max_cfg_bytes = min(max_cfg_bytes, max_upload_bytes) if max_cfg_bytes is not None else max_upload_bytes
            written = 0
            try:
                async with aiofiles.open(local_file_path, "wb") as buffer:
                    while True:
                        read_size = 1024 * 1024
                        if max_upload_bytes is not None:
                            read_size = min(read_size, max_cfg_bytes - written + 1)
                        chunk = await file.read(read_size)
                        if not chunk:
                            break
                        written += len(chunk)
                        if max_cfg_bytes and written > max_cfg_bytes:
                            raise ValueError(
                                f"File size ({written} bytes) exceeds maximum allowed size "
                                f"({max_cfg_bytes} bytes) for {inferred_media_key or 'file'}"
                            )
                        await buffer.write(chunk)
            except Exception as write_err:
                try:
                    if local_file_path is not None:
                        local_file_path.unlink(missing_ok=True)
                except OSError as unlink_err:  # pragma: no cover - defensive
                    logger.warning("Partial upload cleanup failed (error_type={})", exception_type_for_log(unlink_err))
                error_detail = (
                    str(write_err)
                    if isinstance(write_err, ValueError)
                    else "Failed to save uploaded file"
                )
                file_handling_errors.append(
                    {
                        "original_filename": original_filename,
                        "input_ref": input_ref,
                        "status": "Error",
                        "error": error_detail,
                    }
                )
                continue

            if written == 0:
                logger.warning("File upload rejected: empty content")
                file_handling_errors.append(
                    {
                        "original_filename": original_filename,
                        "input_ref": input_ref,
                        "status": "Error",
                        "error": "Uploaded file content is empty.",
                    }
                )
                try:
                    if local_file_path is not None:
                        local_file_path.unlink(missing_ok=True)
                except OSError as unlink_err:  # pragma: no cover - defensive
                    logger.warning("Empty upload cleanup failed (error_type={})", exception_type_for_log(unlink_err))
                continue

            try:
                # Only one file per batch enters the bounded AnyIO worker pool.
                # Drain the worker before the request can remove its directory.
                validation_result = await await_owned_worker(
                    anyio.to_thread.run_sync(
                        _validate_saved_upload,
                        local_file_path,
                        original_filename,
                        file_extension,
                        validator,
                        expected_media_type_key,
                        normalized_allowed_extensions,
                        skip_archive_scanning,
                    )
                )
            except FileValidationError as validation_err:
                issues = getattr(validation_err, "issues", None) or [str(validation_err)]
                logger.warning("Upload validation raised an error (error_type={}, issue_count={})", exception_type_for_log(validation_err), len(issues))
                file_handling_errors.append(
                    {
                        "original_filename": original_filename,
                        "input_ref": input_ref,
                        "status": "Error",
                        "error": f"Validation error: {'; '.join(issues)}",
                    }
                )
                if local_file_path is not None and local_file_path.exists():
                    local_file_path.unlink(missing_ok=True)
                continue
            except Exception as validation_exc:
                logger.error("Upload validation failed unexpectedly (error_type={})", exception_type_for_log(validation_exc))
                file_handling_errors.append(
                    {
                        "original_filename": original_filename,
                        "input_ref": input_ref,
                        "status": "Error",
                        "error": "File validation failed",
                    }
                )
                if local_file_path is not None and local_file_path.exists():
                    local_file_path.unlink(missing_ok=True)
                continue

            if not validation_result:
                issue_msg = "; ".join(getattr(validation_result, "issues", None) or ["Unknown validation failure"])
                logger.warning("File upload rejected: validation failed")
                file_handling_errors.append(
                    {
                        "original_filename": original_filename,
                        "input_ref": input_ref,
                        "status": "Error",
                        "error": f"Validation failed: {issue_msg}",
                    }
                )
                if local_file_path is not None and local_file_path.exists():
                    local_file_path.unlink(missing_ok=True)
                continue

            validated_path = getattr(validation_result, "file_path", None)
            working_path = validated_path if isinstance(validated_path, Path) else local_file_path
            saved = {"path": working_path, "original_filename": original_filename, "input_ref": input_ref}
            if working_path != local_file_path:
                saved["original_path"] = local_file_path
            processed_files.append(saved)
            logger.info("Uploaded file saved (bytes={})", written)

        except Exception as e:
            logger.error("Upload processing failed (error_type={})", exception_type_for_log(e))
            file_handling_errors.append(
                {
                    "original_filename": original_filename or "N/A",
                    "input_ref": input_ref,
                    "status": "Error",
                    "error": "Upload processing failed",
                }
            )
            if local_file_path is not None and local_file_path.exists():
                try:
                    local_file_path.unlink(missing_ok=True)
                    logger.debug(f"Cleaned up partially saved/failed file: {local_file_path}")
                except OSError as unlink_err:  # pragma: no cover - defensive
                    logger.warning("Failed upload cleanup failed (error_type={})", exception_type_for_log(unlink_err))
        except asyncio.CancelledError:
            # Unvisited uploads will never reach their own finally block.
            for pending in files[index + 1:]:
                try:
                    await _close_upload(pending)
                except Exception as exc:
                    logger.warning("Pending upload cleanup failed (error_type={})", exception_type_for_log(exc))
            raise
        finally:
            await _close_upload(file)

    return processed_files, file_handling_errors


__all__ = ["TempDirManager", "save_uploaded_files"]
