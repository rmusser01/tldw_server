"""Read the metadata shared by the workflow template listing and tag index."""

import json
from copy import deepcopy
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path
from threading import Lock
from typing import Any

_SUFFIX = ".workflow.json"
_lock = Lock()
_cache: dict[tuple[str] | tuple[str, int, int, int], dict[str, Any]] = {}


def _revision(entry: Traversable) -> tuple[str] | tuple[str, int, int, int]:
    """Archives are immutable during a server process. Editable installs can change."""
    if isinstance(entry, Path):
        info = entry.stat()
        return str(entry), info.st_ino, info.st_mtime_ns, info.st_size
    return (str(entry),)


def _metadata(entry: Traversable) -> dict[str, Any]:
    """Retain the filename-derived listing entry even when its JSON is malformed."""
    name = entry.name.removesuffix(_SUFFIX)
    try:
        data = json.loads(entry.read_text(encoding="utf-8"))
    except (ValueError, RecursionError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    tags = data.get("tags")
    return {
        "filename": entry.name,
        "name": name,
        "title": str(data.get("name") or "").strip() or name,
        "tags": tags if isinstance(tags, list) else [],
    }


def list_template_metadata() -> list[dict[str, Any]]:
    """Read each revision once across worker threads and discard removed entries."""
    with _lock:
        directory = resources.files("tldw_Server_API").joinpath("Samples", "Workflows")
        if not directory.is_dir():
            _cache.clear()
            return []

        current = {}
        for entry in directory.iterdir():
            if not entry.name.endswith(_SUFFIX):
                continue
            try:
                revision = _revision(entry)
                current[revision] = _cache.get(revision) or _metadata(entry)
            except OSError:
                # Retry a transient read failure next time without caching an empty result.
                continue
        _cache.clear()
        _cache.update(current)
        return deepcopy(list(current.values()))
