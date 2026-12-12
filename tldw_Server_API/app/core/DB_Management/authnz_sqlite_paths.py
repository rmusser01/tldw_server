"""SQLite target resolution shared by the AuthNZ pool and pre-config Docker startup.

Keep this module free of application imports. Docker must inspect the selected file
before importing settings or running any component that initializes storage.
"""

from __future__ import annotations

import re
from urllib.parse import parse_qsl, unquote, urlencode, urlparse
from uuid import uuid4


def resolve_sqlite_paths(url: str) -> tuple[str, bool, str | None]:
    """Give transient databases a shareable connection target for this pool."""
    target, uri, fs_path = parse_sqlite_paths(url)
    options = dict(parse_qsl(urlparse(target).query, keep_blank_values=True)) if uri else {}
    if fs_path != ":memory:" and options.get("mode") != "memory":
        return target, uri, fs_path
    if options.get("cache", "private") == "private":
        # Plain :memory: and private URI names must remain isolated from
        # other pools, even though this pool opens per-operation connections.
        options.update(mode="memory", cache="shared")
        target = f"file:authnz-{uuid4().hex}?{urlencode(options)}"
    return target, True, ":memory:"


def parse_sqlite_paths(url: str) -> tuple[str, bool, str | None]:
    """Resolve sqlite connection string, uri flag, and filesystem path.

    The provided URL is assumed to have already passed through any
    single-user fallback handling; this helper focuses purely on parsing
    SQLite and file-style URLs into a usable connection string and
    filesystem path.
    """
    parsed = urlparse(url)
    scheme = (parsed.scheme or "").lower()
    if scheme.startswith("file"):
        fs_path = parsed.path or ""
        if fs_path.startswith("//"):
            fs_path = fs_path[1:]
        fs_path = unquote(fs_path or "")
        if re.match(r"^/[A-Za-z]:[\\/]", fs_path):
            fs_path = fs_path[1:]
        return url, True, fs_path or None

    if not scheme.startswith("sqlite"):
        # Fallback: treat entire string as path
        return url, False, url

    path_part = parsed.path or ""
    netloc = parsed.netloc or ""
    combined = f"{netloc}{path_part}" if netloc else path_part
    combined = unquote(combined or "")

    if combined in (":memory:", "/:memory:"):
        filesystem_path = ":memory:"
    else:
        if path_part.startswith("//") or netloc:
            filesystem_path = "/" + combined.lstrip("/")
        elif combined.startswith("/"):
            filesystem_path = combined.lstrip("/")
        else:
            filesystem_path = combined

    if filesystem_path.startswith("///"):
        filesystem_path = filesystem_path.lstrip("/")

    if parsed.query:
        if filesystem_path.startswith("/") or filesystem_path:
            uri = f"file:{filesystem_path}?{parsed.query}"
        else:
            uri = f"file:?{parsed.query}"
        return uri, True, filesystem_path or None

    return filesystem_path, False, filesystem_path or None
