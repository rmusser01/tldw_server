"""Resolve Sync storage targets and open the selected backend."""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlencode, urlparse
from uuid import uuid4
from weakref import finalize

from tldw_Server_API.app.core.config_sections.database import sync_database_url, sync_sqlite_path
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseBackend, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Utils.path_utils import safe_join
from tldw_Server_API.app.core.Utils.sync_wire.errors import SyncStoreError

SYNC_DB_FILENAME = "Sync_v2.db"


_SQLITE_LOWERCASE_QUERY_KEYS = frozenset({"mode", "cache", "immutable", "psow", "nolock"})


def is_sqlite_file_uri(location: str) -> bool:
    """Return True when *location* uses SQLite's ``file:`` URI scheme (case-insensitive)."""
    return location.lower().startswith("file:")


def canonicalize_sqlite_file_uri(location: str) -> str:
    """Normalize a SQLite ``file:`` URI so SQLite's case-sensitive parser honors scheme and query flags."""
    if not is_sqlite_file_uri(location):
        return location
    body, frag_sep, fragment = location[5:].partition("#")
    frag_suffix = f"#{fragment}" if frag_sep else ""
    base, sep, query = body.partition("?")
    if not sep:
        return f"file:{base}{frag_suffix}"
    normalized_pairs = [
        (k.lower(), v.lower()) if k.lower() in _SQLITE_LOWERCASE_QUERY_KEYS else (k, v)
        for k, v in parse_qsl(query, keep_blank_values=True)
    ]
    return f"file:{base}?{urlencode(normalized_pairs)}{frag_suffix}"


def _uri_query_lower(query: str) -> dict[str, list[str]]:
    merged: dict[str, list[str]] = {}
    for key, val in parse_qsl(query, keep_blank_values=True):
        merged.setdefault(key.lower(), []).append(val.lower())
    return merged


def is_sqlite_memory_location(location: str) -> bool:
    """Return True when a SQLite path or ``file:`` URI targets an in-memory database."""
    if not location:
        return False
    if location == ":memory:":
        return True
    if is_sqlite_file_uri(location):
        uri = urlparse(location)
        path = unquote(uri.path)
        query = _uri_query_lower(uri.query)
        return path in {":memory:", "/:memory:"} or "memory" in query.get("mode", [])
    return False


def sqlite_file_path(location: str | None) -> Path | None:
    """Extract the local filesystem path from a SQLite path or ``file:`` URI, or None for memory."""
    if not location or is_sqlite_memory_location(location):
        return None
    if is_sqlite_file_uri(location):
        raw_path = unquote(urlparse(location).path)
        return Path(raw_path) if raw_path else None
    return Path(os.path.expanduser(location))


@dataclass(frozen=True)
class SyncStorageTarget:
    """A resolved per-user location; a PostgreSQL URL can contain credentials."""

    backend: BackendType
    location: str = field(repr=False)
    configured: bool

    @property
    def in_memory(self) -> bool:
        if self.backend != BackendType.SQLITE:
            return False
        return is_sqlite_memory_location(self.location)

    def available(self) -> bool:
        """Check the configured persistent store without opening or creating it."""
        if self.backend == BackendType.POSTGRESQL:
            return True
        path = sqlite_file_path(self.location)
        return path is not None and path.is_file()

    def database_config(self) -> DatabaseConfig:
        """Describe the selected target without opening or creating a database."""
        if self.backend == BackendType.POSTGRESQL:
            url = urlparse(self.location)
            return DatabaseConfig(
                backend_type=self.backend,
                connection_string=self.location,
                pg_host=url.hostname or "localhost",
                pg_port=int(url.port or 5432),
                pg_database=url.path.lstrip("/") or None,
                pg_user=url.username or None,
                pg_password=url.password or None,
            )
        sqlite_path = (
            canonicalize_sqlite_file_uri(self.location)
            if is_sqlite_file_uri(self.location)
            else self.location
        )
        return DatabaseConfig(backend_type=self.backend, sqlite_path=sqlite_path)

    def open_backend(self) -> DatabaseBackend:
        """Open the configured backend, keeping anonymous SQLite data alive across worker threads."""
        if self.in_memory:
            # The SQLite pool gives each worker its own connection. Keep one private database
            # alive independently of the bootstrap worker, for exactly this backend's lifetime.
            named_shared = False
            if is_sqlite_file_uri(self.location):
                uri_parts = urlparse(self.location)
                query = _uri_query_lower(uri_parts.query)
                decoded_name = unquote(uri_parts.path).strip("/")
                named_shared = (
                    "shared" in query.get("cache", [])
                    and bool(decoded_name)
                    and decoded_name != ":memory:"
                )
            uri = (
                canonicalize_sqlite_file_uri(self.location)
                if named_shared
                else f"file:sync_v2_{uuid4().hex}?mode=memory&cache=shared"
            )
            backend = SQLiteBackend(DatabaseConfig(backend_type=self.backend, sqlite_path=uri))
            anchor = sqlite3.connect(uri, uri=True, check_same_thread=False)
            finalize(backend, anchor.close)
            finalize(backend, backend.get_pool().close_all)
            return backend
        return DatabaseBackendFactory.create_backend(self.database_config())


def parse_sync_storage_target(database_url: str, sqlite_path: str, default_path: Path) -> SyncStorageTarget:
    """Apply Sync URL and path precedence, retaining the existing relative-URL base."""
    if database_url:
        url = urlparse(database_url)
        scheme = url.scheme.lower().split("+", 1)[0]
        if scheme in {"postgres", "postgresql"}:
            return SyncStorageTarget(BackendType.POSTGRESQL, database_url, True)
        if scheme not in {"sqlite", "file", ""}:
            raise SyncStoreError(f"Unsupported SYNC_V2_DATABASE_URL scheme for Sync v2: {scheme}")
        if scheme == "file":
            canonical_uri = canonicalize_sqlite_file_uri(database_url)
            uri_target = SyncStorageTarget(BackendType.SQLITE, canonical_uri, True)
            if uri_target.in_memory:
                return uri_target
        path = unquote(url.path)
        if path in {"/:memory:", ":memory:"}:
            return SyncStorageTarget(BackendType.SQLITE, ":memory:", True)
        if path.startswith("/./"):
            path = path[1:]
        if not path.startswith("/"):
            joined = safe_join(str(default_path.parent), path or default_path.name)
            if joined is None:
                raise SyncStoreError("Sync v2 SQLite URL path escapes default directory")
            path = joined
        if scheme == "file" and url.query:
            canonical_uri = canonicalize_sqlite_file_uri(f"{Path(path).resolve().as_uri()}?{url.query}")
            return SyncStorageTarget(BackendType.SQLITE, canonical_uri, True)
        return SyncStorageTarget(BackendType.SQLITE, str(path), True)
    if sqlite_path:
        path = (
            canonicalize_sqlite_file_uri(sqlite_path)
            if is_sqlite_file_uri(sqlite_path)
            else os.path.expanduser(sqlite_path)
        )
        return SyncStorageTarget(BackendType.SQLITE, path, True)
    return SyncStorageTarget(BackendType.SQLITE, str(default_path), False)


def sync_storage_target_for_user(
    user_id: int | str | None, sqlite_path: str | Path | None = None,
) -> SyncStorageTarget:
    """Read the configured target using a filesystem-side-effect-free per-user default."""
    default_path = DatabasePaths.resolve_user_base_directory(user_id) / SYNC_DB_FILENAME
    return parse_sync_storage_target(
        sync_database_url(),
        str(sqlite_path or sync_sqlite_path()),
        default_path,
    )
