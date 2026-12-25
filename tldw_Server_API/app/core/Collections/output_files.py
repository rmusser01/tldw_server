"""Reserve a separate owner-scoped file for each Collections output publication."""

from __future__ import annotations

import os
import re
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.exceptions import InvalidStoragePathError, StorageUnavailableError
from tldw_Server_API.app.core.Utils.path_utils import safe_join

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase


class OutputFileWriteError(OSError):
    """The current publication could not reserve or write its own file."""


def resolve_output_path_for_user(user_id: int, path_value: str | Path) -> Path:
    """Resolve a single output filename, rejecting nested paths and symlinks."""
    base_dir = DatabasePaths.get_user_outputs_dir(user_id)
    try:
        base = base_dir.resolve(strict=False)
    except (OSError, RuntimeError, ValueError) as exc:
        raise StorageUnavailableError("storage_unavailable") from exc

    candidate = Path(path_value)
    if candidate.is_absolute() or len(candidate.parts) != 1:
        raise InvalidStoragePathError("invalid_path")
    if not re.match(r"^[A-Za-z0-9_-]+(\.[A-Za-z0-9_-]+)*$", candidate.name):
        raise InvalidStoragePathError("invalid_path")

    try:
        joined = safe_join(str(base), candidate.name)
    except (OSError, RuntimeError, ValueError) as exc:
        raise InvalidStoragePathError("invalid_path") from exc
    if joined is None or not Path(joined).is_relative_to(base):
        raise InvalidStoragePathError("invalid_path")
    return Path(joined)


class AmbiguousOutputRegistrationError(RuntimeError):
    """Raised when DB registration status is unknown and the reserved file must stay on disk."""


@contextmanager
def reserved_output_file(proposed: Path) -> Iterator[Path]:
    """Reserve a private filename under the caller's validated output directory."""
    try:
        fd, name = tempfile.mkstemp(dir=proposed.parent, prefix=f"{proposed.stem}_", suffix=proposed.suffix)
    except OSError as exc:
        raise OutputFileWriteError("output_reservation_failed") from exc
    path = Path(name)
    try:
        os.close(fd)
        yield path
    except AmbiguousOutputRegistrationError:
        raise
    except BaseException:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.warning("output candidate cleanup failed")
        raise


def publish_output_text(
    proposed: Path,
    content: str,
    register: Callable[..., CollectionsDatabase.OutputArtifactRow],
    *,
    idempotent: bool = False,
) -> CollectionsDatabase.OutputArtifactRow:
    """Write and register on one worker, discarding a losing candidate on logical replay."""
    with reserved_output_file(proposed) as path:
        try:
            path.write_text(content, encoding="utf-8")
        except OSError as exc:
            raise OutputFileWriteError("output_write_failed") from exc
        row = register(storage_path=path.name)
        if idempotent and row.storage_path != path.name:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                logger.warning("losing output candidate cleanup failed")
        return row
