"""Reserve a separate owner-scoped file for each Collections output publication."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase


class OutputFileWriteError(OSError):
    """The current publication could not reserve or write its own file."""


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
            path.unlink()
        return row
