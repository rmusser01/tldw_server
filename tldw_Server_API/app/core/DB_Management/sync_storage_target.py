"""Resolve Sync storage targets and open the selected backend."""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse
from uuid import uuid4
from weakref import finalize

from tldw_Server_API.app.core.config_sections.database import sync_database_url, sync_sqlite_path
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseBackend, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.security_utils import check_pg_conninfo, is_mangled_connection_string
from tldw_Server_API.app.core.Utils.path_utils import safe_join
from tldw_Server_API.app.core.Utils.sync_wire.errors import SyncStoreConfigurationError, SyncStoreError

SYNC_DB_FILENAME = "Sync_v2.db"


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
        if self.location.startswith("file:"):
            uri = urlparse(self.location)
            return uri.path in {":memory:", "/:memory:"} or parse_qs(uri.query).get("mode") == ["memory"]
        return self.location == ":memory:"

    def available(self) -> bool:
        """Check the configured persistent store without opening or creating it."""
        if self.backend == BackendType.POSTGRESQL:
            return True
        path = unquote(urlparse(self.location).path) if self.location.startswith("file:") else self.location
        return Path(path).is_file()

    def database_config(self) -> DatabaseConfig:
        """Describe the selected target without opening or creating a database."""
        if self.backend == BackendType.POSTGRESQL:
            url = urlparse(self.location)
            try:
                port = int(url.port or 5432)
            except ValueError:  # Several hosts
                port = 5432
            return DatabaseConfig(
                backend_type=self.backend,
                connection_string=self.location,
                pg_host=url.hostname or "localhost",
                pg_port=port,
                pg_database=url.path.lstrip("/") or None,
                pg_user=url.username or None,
                pg_password=url.password or None,
            )
        return DatabaseConfig(backend_type=self.backend, sqlite_path=self.location)

    def open_backend(self) -> DatabaseBackend:
        """Open the configured backend, keeping anonymous SQLite data alive across worker threads."""
        if self.in_memory:
            # The SQLite pool gives each worker its own connection. Keep one private database
            # alive independently of the bootstrap worker, for exactly this backend's lifetime.
            shared = parse_qs(urlparse(self.location).query).get("cache") == ["shared"]
            uri = self.location if shared else f"file:sync_v2_{uuid4().hex}?mode=memory&cache=shared"
            backend = SQLiteBackend(DatabaseConfig(backend_type=self.backend, sqlite_path=uri))
            anchor = sqlite3.connect(uri, uri=True, check_same_thread=False)
            finalize(backend, anchor.close)
            finalize(backend, backend.get_pool().close_all)
            return backend
        return DatabaseBackendFactory.create_backend(self.database_config())


def parse_sync_storage_target(database_url: str, sqlite_path: str, default_path: Path) -> SyncStorageTarget:
    """Apply Sync URL and path precedence, retaining the existing relative-URL base."""
    if database_url:
        if is_mangled_connection_string(database_url):
            raise SyncStoreConfigurationError(
                "SYNC_V2_DATABASE_URL is malformed: remove any quotes, use a full URL and percent-encode special "
                "characters in the password. Sync data saved with it may be in a SQLite file named after it, below "
                "the user's database directory (see TASK-18264 in CHANGELOG.md)"
            )
        url = urlparse(database_url)
        scheme = url.scheme.lower().split("+", 1)[0]
        if scheme in {"postgres", "postgresql"}:
            try:
                check_pg_conninfo(database_url)
            except ValueError as exc:
                raise SyncStoreConfigurationError(f"SYNC_V2_DATABASE_URL cannot be used: {exc}") from None
            return SyncStorageTarget(BackendType.POSTGRESQL, database_url, True)
        if scheme not in {"sqlite", "file", ""}:
            raise SyncStoreConfigurationError(
                "Unsupported SYNC_V2_DATABASE_URL scheme; use postgresql:// or sqlite:///"
            )
        if scheme == "file":
            uri_target = SyncStorageTarget(BackendType.SQLITE, database_url, True)
            if uri_target.in_memory:
                return uri_target
        path = url.path
        if path in {"/:memory:", ":memory:"}:
            return SyncStorageTarget(BackendType.SQLITE, ":memory:", True)
        if path.startswith("/./"):
            path = path[1:]
        if not path.startswith("/"):
            joined = safe_join(str(default_path.parent), path or default_path.name)
            if joined is None:
                raise SyncStoreError("Sync v2 SQLite URL path escapes default directory")
            path = joined
        return SyncStorageTarget(BackendType.SQLITE, str(path), True)
    if sqlite_path:
        path = sqlite_path if sqlite_path.startswith("file:") else os.path.expanduser(sqlite_path)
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
