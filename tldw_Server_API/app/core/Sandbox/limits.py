"""Shared output and artifact limit helpers for sandbox runtimes.

This module keeps byte-cap behavior consistent across VM/helper integrations and
derives path-minimized audit metadata from the counters those helpers return.
"""

from __future__ import annotations

import errno
import fnmatch
import os
import stat
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class OutputLimitResult:
    """Bounded stdout/stderr bytes plus integer counters describing truncation."""

    stdout: bytes
    stderr: bytes
    counters: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ArtifactLimitResult:
    """Captured artifact bytes plus integer counters describing skipped files."""

    artifacts: dict[str, bytes]
    counters: dict[str, int] = field(default_factory=dict)


_OUTPUT_LIMIT_COUNTER_KEYS = (
    "output_limit_bytes",
    "stdout_bytes_original",
    "stderr_bytes_original",
    "stdout_bytes_returned",
    "stderr_bytes_returned",
    "stdout_truncated",
    "stderr_truncated",
)
_LOG_LIMIT_COUNTER_KEYS = (
    "log_limit_bytes",
    "log_truncated",
)
_ARTIFACT_LIMIT_COUNTER_KEYS = (
    "artifact_limit_file_bytes",
    "artifact_limit_total_bytes",
    "artifact_files_collected",
    "artifact_files_skipped",
    "artifact_files_excluded",
    "artifact_bytes_collected",
    "artifact_skip_file_limit",
    "artifact_skip_total_limit",
    "artifact_skip_symlink",
    "artifact_skip_nonregular",
    "artifact_skip_invalid",
    "artifact_skip_read_error",
)
_ARTIFACT_SKIP_REASON_KEYS = (
    ("artifact_skip_file_limit", "file_limit"),
    ("artifact_skip_total_limit", "total_limit"),
    ("artifact_skip_symlink", "symlink"),
    ("artifact_skip_nonregular", "nonregular"),
    ("artifact_skip_invalid", "invalid"),
    ("artifact_skip_read_error", "read_error"),
)


def cap_output_streams(
    stdout: bytes,
    stderr: bytes,
    *,
    max_output_bytes: int | None,
) -> OutputLimitResult:
    """Apply a combined stdout/stderr cap while preserving stderr diagnostics."""
    stdout_bytes = bytes(stdout or b"")
    stderr_bytes = bytes(stderr or b"")
    original_stdout = len(stdout_bytes)
    original_stderr = len(stderr_bytes)
    if max_output_bytes is None or int(max_output_bytes) <= 0:
        return OutputLimitResult(
            stdout=stdout_bytes,
            stderr=stderr_bytes,
            counters={
                "stdout_bytes_original": original_stdout,
                "stderr_bytes_original": original_stderr,
                "stdout_bytes_returned": original_stdout,
                "stderr_bytes_returned": original_stderr,
                "stdout_truncated": 0,
                "stderr_truncated": 0,
            },
        )

    cap = int(max_output_bytes)
    if original_stdout + original_stderr <= cap:
        return OutputLimitResult(
            stdout=stdout_bytes,
            stderr=stderr_bytes,
            counters={
                "output_limit_bytes": cap,
                "stdout_bytes_original": original_stdout,
                "stderr_bytes_original": original_stderr,
                "stdout_bytes_returned": original_stdout,
                "stderr_bytes_returned": original_stderr,
                "stdout_truncated": 0,
                "stderr_truncated": 0,
            },
        )

    if stdout_bytes and stderr_bytes and cap >= 2:
        stdout_budget = min(original_stdout, max(1, cap // 2))
        stderr_budget = min(original_stderr, max(1, cap - stdout_budget))
        unused = cap - stdout_budget - stderr_budget
        if unused > 0 and original_stdout > stdout_budget:
            extra = min(unused, original_stdout - stdout_budget)
            stdout_budget += extra
            unused -= extra
        if unused > 0 and original_stderr > stderr_budget:
            extra = min(unused, original_stderr - stderr_budget)
            stderr_budget += extra
    elif stdout_bytes:
        stdout_budget = min(original_stdout, cap)
        stderr_budget = 0
    else:
        stdout_budget = 0
        stderr_budget = min(original_stderr, cap)

    returned_stdout = stdout_bytes[:stdout_budget]
    returned_stderr = stderr_bytes[:stderr_budget]
    return OutputLimitResult(
        stdout=returned_stdout,
        stderr=returned_stderr,
        counters={
            "output_limit_bytes": cap,
            "stdout_bytes_original": original_stdout,
            "stderr_bytes_original": original_stderr,
            "stdout_bytes_returned": len(returned_stdout),
            "stderr_bytes_returned": len(returned_stderr),
            "stdout_truncated": int(len(returned_stdout) < original_stdout),
            "stderr_truncated": int(len(returned_stderr) < original_stderr),
        },
    )


def collect_limited_artifacts(
    workspace: str | os.PathLike[str],
    capture_patterns: list[str] | None,
    *,
    max_file_bytes: int | None,
    max_total_bytes: int | None,
    exclude_names: Iterable[str] = (),
    exclude_hidden: bool = False,
) -> ArtifactLimitResult:
    """Collect regular files under the workspace within the configured byte caps.

    Each matching special node contributes once to ``artifact_skip_nonregular``
    and ``artifact_files_skipped``. Counters retain no names or node details.
    """
    counters = artifact_limit_counter_defaults(max_file_bytes, max_total_bytes)
    patterns = [str(pattern) for pattern in (capture_patterns or []) if str(pattern or "").strip()]
    if not patterns:
        return ArtifactLimitResult(artifacts={}, counters=counters)
    excludes = {str(name).strip() for name in exclude_names if str(name).strip()}

    artifacts: dict[str, bytes] = {}
    try:
        workspace_path = Path(workspace)
        original = workspace_path.lstat()
        if stat.S_ISLNK(original.st_mode):
            _increment_artifact_skip(counters, "artifact_skip_symlink")
            return ArtifactLimitResult(artifacts={}, counters=counters)
        if not stat.S_ISDIR(original.st_mode):
            reason = "artifact_skip_invalid" if stat.S_ISREG(original.st_mode) else "artifact_skip_nonregular"
            _increment_artifact_skip(counters, reason)
            return ArtifactLimitResult(artifacts={}, counters=counters)
        workspace_root = workspace_path.resolve(strict=True)
        visited_root = False
        for root, dirs, files, directory_fd in _artifact_directories(workspace_root):
            root_path = Path(root)
            if root_path == workspace_root:
                visited_root = True
                opened = os.fstat(directory_fd) if directory_fd is not None else root_path.lstat()
                if not stat.S_ISDIR(opened.st_mode) or not os.path.samestat(original, opened):
                    _increment_artifact_skip(counters, "artifact_skip_invalid")
                    break
            if not _path_within_root(workspace_root, root_path.resolve(strict=False)):
                dirs.clear()
                continue
            dirs.sort()

            for file_name in sorted(files):
                full_path = root_path / file_name
                rel_posix = full_path.relative_to(workspace_root).as_posix()
                if not any(fnmatch.fnmatchcase(rel_posix, pattern) for pattern in patterns):
                    continue
                if not _artifact_allowed(rel_posix, exclude_names=excludes, exclude_hidden=exclude_hidden):
                    counters["artifact_files_excluded"] += 1
                    continue
                data = _read_artifact_bytes(full_path, workspace_root, directory_fd, counters)
                if data is None:
                    continue
                artifacts[rel_posix] = data
                counters["artifact_files_collected"] += 1
                counters["artifact_bytes_collected"] += len(data)
        if not visited_root:
            _increment_artifact_skip(counters, "artifact_skip_invalid")
    except OSError:
        _increment_artifact_skip(counters, "artifact_skip_read_error")

    return ArtifactLimitResult(artifacts=artifacts, counters=counters)


def build_limit_audit_metadata(resource_usage: Mapping[str, object] | None) -> dict[str, object]:
    """Derive aggregate audit metadata from integer run counters without paths."""
    if not isinstance(resource_usage, Mapping):
        return {}

    metadata: dict[str, object] = {}
    for key in _OUTPUT_LIMIT_COUNTER_KEYS + _LOG_LIMIT_COUNTER_KEYS + _ARTIFACT_LIMIT_COUNTER_KEYS:
        value = _counter_value(resource_usage.get(key))
        if value is not None:
            metadata[key] = value

    stdout_truncated = int(metadata.get("stdout_truncated", 0) or 0)
    stderr_truncated = int(metadata.get("stderr_truncated", 0) or 0)
    output_truncated = stdout_truncated > 0 or stderr_truncated > 0
    if output_truncated or any(key in metadata for key in _OUTPUT_LIMIT_COUNTER_KEYS):
        metadata["output_truncated"] = output_truncated

    skip_reasons = [reason for key, reason in _ARTIFACT_SKIP_REASON_KEYS if int(metadata.get(key, 0) or 0) > 0]
    artifact_files_skipped = int(metadata.get("artifact_files_skipped", 0) or 0)
    artifacts_limited = artifact_files_skipped > 0 or bool(skip_reasons)
    if artifacts_limited or any(key in metadata for key in _ARTIFACT_LIMIT_COUNTER_KEYS):
        metadata["artifacts_limited"] = artifacts_limited
        metadata["artifact_skip_reasons"] = skip_reasons

    return metadata


def limit_event_actions(resource_usage: Mapping[str, object] | None) -> list[str]:
    """Return aggregate audit action names for limit outcomes that affected a run."""
    metadata = build_limit_audit_metadata(resource_usage)
    actions: list[str] = []
    if bool(metadata.get("output_truncated")):
        actions.append("output_truncated")
    if int(metadata.get("log_truncated", 0) or 0) > 0:
        actions.append("log_truncated")
    if bool(metadata.get("artifacts_limited")):
        actions.append("artifacts_limited")
    return actions


def artifact_limit_counter_defaults(
    max_file_bytes: int | None,
    max_total_bytes: int | None,
) -> dict[str, int]:
    """Return the shared artifact counter schema with limit values and zero counts."""
    return {
        "artifact_limit_file_bytes": int(max_file_bytes or 0),
        "artifact_limit_total_bytes": int(max_total_bytes or 0),
        "artifact_files_collected": 0,
        "artifact_files_skipped": 0,
        "artifact_files_excluded": 0,
        "artifact_bytes_collected": 0,
        "artifact_skip_file_limit": 0,
        "artifact_skip_total_limit": 0,
        "artifact_skip_symlink": 0,
        "artifact_skip_nonregular": 0,
        "artifact_skip_invalid": 0,
        "artifact_skip_read_error": 0,
    }


def _increment_artifact_skip(counters: dict[str, int], reason_key: str) -> None:
    counters["artifact_files_skipped"] += 1
    counters[reason_key] += 1


def _artifact_read_limit(*, max_file: int, max_total: int, bytes_collected: int) -> tuple[int | None, str | None]:
    limit: int | None = None
    reason: str | None = None
    if max_file > 0:
        limit = max_file
        reason = "artifact_skip_file_limit"
    if max_total > 0:
        remaining = max_total - bytes_collected
        if remaining < 0:
            return -1, "artifact_skip_total_limit"
        if limit is None or remaining < limit:
            limit = remaining
            reason = "artifact_skip_total_limit"
    return limit, reason


def _artifact_directories(root: Path) -> Iterator[tuple[str, list[str], list[str], int | None]]:
    """Pin each parent directory with O_DIRECTORY|O_NOFOLLOW|O_NONBLOCK where supported."""
    dir_flags = getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    if hasattr(os, "fwalk") and hasattr(os, "O_DIRECTORY"):
        open_flags = os.O_RDONLY | dir_flags

        def _walk_fd(current: Path, dir_fd: int) -> Iterator[tuple[str, list[str], list[str], int | None]]:
            dirs: list[str] = []
            files: list[str] = []
            try:
                names = os.listdir(dir_fd)
            except OSError:
                return
            for name in names:
                try:
                    entry_stat = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
                except OSError:
                    continue
                if stat.S_ISDIR(entry_stat.st_mode):
                    dirs.append(name)
                else:
                    # Include regular files, symlinks, and special nodes in files so matching
                    # patterns hit _read_artifact_bytes and increment skip counters accurately.
                    files.append(name)
            yield str(current), dirs, files, dir_fd
            for dirname in list(dirs):
                try:
                    child_fd = os.open(dirname, open_flags, dir_fd=dir_fd)
                except OSError:
                    continue
                try:
                    yield from _walk_fd(current / dirname, child_fd)
                finally:
                    os.close(child_fd)

        try:
            root_fd = os.open(root, open_flags)
        except OSError:
            return
        try:
            yield from _walk_fd(root, root_fd)
        finally:
            os.close(root_fd)
    else:
        for directory, dirs, files in os.walk(root):
            yield directory, dirs, files, None


def _read_artifact_bytes(path: Path, root: Path, directory_fd: int | None, counters: dict[str, int]) -> bytes | None:
    """Read only the same regular node observed in the workspace directory."""
    name = path.name if directory_fd is not None else path
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        before = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        if stat.S_ISLNK(before.st_mode):
            _increment_artifact_skip(counters, "artifact_skip_symlink")
            return None
        if not stat.S_ISREG(before.st_mode):
            _increment_artifact_skip(counters, "artifact_skip_nonregular")
            return None
        fd = os.open(name, flags, dir_fd=directory_fd)
        try:
            opened = os.fstat(fd)
            if not stat.S_ISREG(opened.st_mode):
                _increment_artifact_skip(counters, "artifact_skip_nonregular")
                return None
            if not os.path.samestat(before, opened):
                _increment_artifact_skip(counters, "artifact_skip_invalid")
                return None
            if directory_fd is None:
                # Without a pinned parent, recheck containment and identity after open.
                if not _path_within_root(root, path.resolve(strict=True)) or not os.path.samestat(path.lstat(), opened):
                    _increment_artifact_skip(counters, "artifact_skip_invalid")
                    return None
            return _read_bounded_artifact(fd, opened.st_size, counters)
        finally:
            os.close(fd)
    except OSError as exc:
        reason = "artifact_skip_symlink" if exc.errno == errno.ELOOP else "artifact_skip_read_error"
        _increment_artifact_skip(counters, reason)
        return None


def _read_bounded_artifact(fd: int, size: int, counters: dict[str, int]) -> bytes | None:
    """Bound the read even when caps are disabled and detect growth after fstat."""
    max_file = counters["artifact_limit_file_bytes"]
    if max_file > 0 and size > max_file:
        _increment_artifact_skip(counters, "artifact_skip_file_limit")
        return None
    limit, reason = _artifact_read_limit(
        max_file=max_file,
        max_total=counters["artifact_limit_total_bytes"],
        bytes_collected=counters["artifact_bytes_collected"],
    )
    if limit is not None and size > limit:
        _increment_artifact_skip(counters, "artifact_skip_total_limit")
        return None
    # A configured ceiling can be much larger than the actual file. Read in
    # chunks with a one-byte probe so growth is still charged to the right cap.
    remaining = (limit if limit is not None else size) + 1
    chunks: list[bytes] = []
    with os.fdopen(fd, "rb", closefd=False) as handle:
        while remaining:
            chunk = handle.read(min(remaining, 64 * 1024))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
    data = b"".join(chunks)
    if limit is not None and len(data) > limit:
        _increment_artifact_skip(counters, reason or "artifact_skip_file_limit")
        return None
    if limit is None and len(data) > size:
        _increment_artifact_skip(counters, "artifact_skip_invalid")
        return None
    return data


def _counter_value(value: Any) -> int | None:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "on"}:
            return 1
        if normalized in {"false", "no", "off", ""}:
            return 0
        try:
            parsed = int(normalized)
        except ValueError:
            return None
        return parsed if parsed >= 0 else None
    return None


def _path_within_root(root: Path, path: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _artifact_allowed(path: str, *, exclude_names: set[str], exclude_hidden: bool) -> bool:
    rel = Path(path)
    if exclude_hidden and any(part.startswith(".") for part in rel.parts):
        return False
    return rel.as_posix() not in exclude_names
