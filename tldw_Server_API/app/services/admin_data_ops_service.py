# admin_data_ops_service.py
# Description: Admin data operations helpers (backups, retention policies, exports)
from __future__ import annotations

import base64
import csv
import hashlib
import heapq
import hmac
import io
import json
import os
import re
import shutil
import threading
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from stat import S_ISREG
from types import SimpleNamespace
from typing import Any
from urllib.parse import unquote, urlparse
from uuid import uuid4

from loguru import logger

from tldw_Server_API.app.core.Audit.storage_mode import resolve_audit_storage_mode
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.admin_retention_preview_counts import (
    count_retention_window,
)
from tldw_Server_API.app.core.AuthNZ.retention_policies import (
    RETENTION_POLICIES,
    apply_retention_overrides,
    upsert_retention_override,
)
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.config import load_comprehensive_config
from tldw_Server_API.app.core.config import settings as app_settings
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.content_backend import load_content_db_settings
from tldw_Server_API.app.core.DB_Management.DB_Backups import (
    create_backup,
    create_incremental_backup,
    create_postgres_backup,
    postgres_backup_conninfo,
    restore_postgres_backup,
    restore_single_db_backup,
    restore_sqlite_database_file,
)
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.exceptions import (
    InvalidBackupIdError,
    InvalidBackupPathError,
    InvalidBackupUserIdError,
    InvalidRetentionPolicyError,
    InvalidRetentionRangeError,
    UnknownBackupDatasetError,
    UnsupportedBackupBackendError,
)
from tldw_Server_API.app.core.PrivilegeMaps.snapshot_retention import count_newly_prunable_snapshots
from tldw_Server_API.app.core.Utils.path_utils import safe_join
from tldw_Server_API.app.core.Utils.Utils import get_project_relative_path


@dataclass(frozen=True)
class BackupFile:
    dataset: str
    user_id: int | None
    filename: str
    path: str
    size_bytes: int
    created_at: datetime


@dataclass(frozen=True)
class _BackupScanRow:
    """Lightweight scandir result used for sort/paginate before stat detail.

    ``BackupFile`` construction (and its per-file ``stat()`` size lookup) is
    deferred to the requested page only, so scanning stays cheap.
    """

    dataset: str
    user_id: int | None
    filename: str
    path: str
    mtime: float


DATASET_DB_RESOLVERS = {
    "media": DatabasePaths.get_media_db_path,
    "chacha": DatabasePaths.get_chacha_db_path,
    "prompts": DatabasePaths.get_prompts_db_path,
    "evaluations": DatabasePaths.get_evaluations_db_path,
    "audit": DatabasePaths.get_audit_db_path,
}
_GLOBAL_BACKUP_DATASETS = frozenset({"authnz", "postgresql"})
_BACKUP_DATASETS = frozenset(DATASET_DB_RESOLVERS) | _GLOBAL_BACKUP_DATASETS
_BACKUP_EXTENSIONS = (".db", ".sqlib", ".dump")
_RETENTION_PREVIEW_SCHEMA_VERSION = "v1"

# TTL cache for backup directory scans: repeated GET /admin/backups calls
# within this window are served from the cached scan instead of re-walking
# every dataset directory and user_<id>/ subtree.
BACKUP_SCAN_CACHE_TTL_SEC = 30.0


@dataclass(frozen=True)
class _BackupWindow:
    """An immutable newest-first prefix and the total across the entire scan."""

    scanned_at: float
    rows: tuple[_BackupScanRow, ...]
    total: int


@dataclass
class _BackupCacheState:
    generation: int = 0


_MAX_BACKUP_CACHE_WINDOW = 2000
_backup_cache: dict[tuple[str | None, int | None], _BackupWindow] = {}
_backup_cache_lock = threading.Lock()
_backup_cache_state = _BackupCacheState()


def _reset_backup_cache_for_tests() -> None:
    """Test-only hook: drop cached backup scans between isolated test envs."""
    with _backup_cache_lock:
        _backup_cache.clear()
        _backup_cache_state.generation += 1


def _invalidate_backup_cache() -> None:
    """Drop all cached backup scans after any write to the backup tree."""
    with _backup_cache_lock:
        _backup_cache.clear()
        _backup_cache_state.generation += 1


def _backup_base_dir() -> str:
    return os.environ.get("TLDW_DB_BACKUP_PATH") or get_project_relative_path("tldw_DB_Backups")


def _validate_backup_dataset(dataset: str) -> str:
    name = str(dataset or "").strip().lower()
    if name not in _BACKUP_DATASETS:
        raise UnknownBackupDatasetError("unknown_dataset")
    return name


def _normalize_user_id(user_id: int | None) -> int | None:
    if user_id is None:
        return None
    try:
        value = int(user_id)
    except (TypeError, ValueError) as exc:
        raise InvalidBackupUserIdError("invalid_user_id") from exc
    if value <= 0:
        raise InvalidBackupUserIdError("invalid_user_id")
    return value


def _backup_path_error(_: Exception | None) -> InvalidBackupPathError:
    return InvalidBackupPathError("invalid_backup_path")


def _safe_join(base_dir: str, name: str) -> str:
    resolved = safe_join(base_dir, name, error_factory=_backup_path_error)
    if resolved is None:
        raise InvalidBackupPathError("invalid_backup_path")
    return resolved


def _backup_dir_for_dataset(dataset: str, user_id: int | None) -> str:
    base_dir = _backup_base_dir()
    dataset_name = _validate_backup_dataset(dataset)
    safe_user_id = _normalize_user_id(user_id)
    if safe_user_id is not None:
        base_dir = _safe_join(base_dir, f"user_{safe_user_id}")
    return _safe_join(base_dir, dataset_name)


def _extract_backup_path(message: str) -> str | None:
    if not message:
        return None
    for prefix in ("Backup created: ", "Incremental backup created: "):
        if message.startswith(prefix):
            return message[len(prefix):].strip()
    return None


def _scan_backup_rows(dataset: str, user_id: int | None) -> Iterator[_BackupScanRow]:
    """Stream regular backup files in native directory order."""
    backup_dir = _backup_dir_for_dataset(dataset, user_id)
    if not os.path.isdir(backup_dir):
        return
    with os.scandir(backup_dir) as entries:
        for entry in entries:
            if not entry.name.endswith(_BACKUP_EXTENSIONS) or not entry.is_file(follow_symlinks=False):
                continue
            try:
                mtime = entry.stat(follow_symlinks=False).st_mtime
            except FileNotFoundError:
                continue
            yield _BackupScanRow(
                dataset=dataset, user_id=user_id, filename=entry.name, path=entry.path, mtime=mtime,
            )


def _scan_all_users_backup_rows(dataset: str) -> Iterator[_BackupScanRow]:
    """Every user's backups for a per-user dataset (admin unfiltered view)."""
    base_dir = _backup_base_dir()
    if not os.path.isdir(base_dir):
        return
    with os.scandir(base_dir) as entries:
        for entry in entries:
            if not entry.is_dir(follow_symlinks=False):
                continue
            match = re.fullmatch(r"user_(\d+)", entry.name)
            if match:
                yield from _scan_backup_rows(dataset, int(match.group(1)))


def _scan_backup_window(dataset: str | None, user_id: int | None, size: int) -> _BackupWindow:
    """Count every match but retain only the rows needed for pagination."""
    datasets = [dataset] if dataset is not None else [*DATASET_DB_RESOLVERS, "authnz"]
    total = 0

    def rows() -> Iterator[_BackupScanRow]:
        nonlocal total
        for key in datasets:
            for row in _scan_backup_rows(key, None if key == "authnz" else user_id):
                total += 1
                yield row
            if user_id is None and key != "authnz":
                for row in _scan_all_users_backup_rows(key):
                    total += 1
                    yield row

    # nlargest preserves encounter order for tied mtimes, as the full stable sort did.
    prefix = heapq.nlargest(max(1, size), rows(), key=lambda row: row.mtime)
    return _BackupWindow(time.monotonic(), tuple(prefix), total)


def _backup_file_from_row(row: _BackupScanRow) -> BackupFile | None:
    # A backup can vanish between the (TTL-cached) scan and this page build;
    # treat a vanished file as absent rather than 500-ing the whole listing.
    try:
        stat = os.stat(row.path, follow_symlinks=False)
        if not S_ISREG(stat.st_mode):
            return None
    except OSError:
        return None
    return BackupFile(
        dataset=row.dataset,
        user_id=row.user_id,
        filename=row.filename,
        path=row.path,
        size_bytes=int(stat.st_size),
        created_at=datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc),
    )


def _publish_backup_window(
    cache_key: tuple[str | None, int | None],
    window: _BackupWindow,
    start_gen: int,
) -> None:
    cached_window = (
        window
        if len(window.rows) <= _MAX_BACKUP_CACHE_WINDOW
        else _BackupWindow(
            window.scanned_at,
            window.rows[:_MAX_BACKUP_CACHE_WINDOW],
            window.total,
        )
    )
    with _backup_cache_lock:
        if _backup_cache_state.generation != start_gen:
            return
        existing = _backup_cache.get(cache_key)
        if (
            existing is None
            or time.monotonic() - existing.scanned_at >= BACKUP_SCAN_CACHE_TTL_SEC
            or len(cached_window.rows) > len(existing.rows)
            or (
                len(cached_window.rows) == len(existing.rows)
                and cached_window.scanned_at > existing.scanned_at
            )
        ):
            _backup_cache[cache_key] = cached_window


def list_backup_items(
    *,
    dataset: str | None,
    user_id: int | None,
    limit: int,
    offset: int,
) -> tuple[list[BackupFile], int]:
    validated_dataset = None if dataset is None else _validate_backup_dataset(dataset)
    safe_user_id = _normalize_user_id(user_id)
    cache_key = (validated_dataset, safe_user_id)

    end = offset + limit
    now = time.monotonic()
    with _backup_cache_lock:
        cached = _backup_cache.get(cache_key)
        start_gen = _backup_cache_state.generation
    fresh_cached = (
        cached is not None
        and now - cached.scanned_at < BACKUP_SCAN_CACHE_TTL_SEC
    )
    if fresh_cached and cached is not None and (
        offset >= cached.total or len(cached.rows) >= min(end, cached.total)
    ):
        window = cached
    elif end > _MAX_BACKUP_CACHE_WINDOW:
        if fresh_cached and cached is not None:
            # Total is already known and fresh; scan only once for the requested page window.
            window = _scan_backup_window(
                validated_dataset, safe_user_id, min(end, cached.total)
            )
        else:
            # Bound cold-cache scans first so out-of-range offsets never build an unbounded heap,
            # while still caching total + a bounded prefix for subsequent O(1) lookups.
            bounded_window = _scan_backup_window(
                validated_dataset, safe_user_id, _MAX_BACKUP_CACHE_WINDOW
            )
            _publish_backup_window(cache_key, bounded_window, start_gen)
            if (
                offset >= bounded_window.total
                or len(bounded_window.rows) >= min(end, bounded_window.total)
            ):
                window = bounded_window
            else:
                window = _scan_backup_window(
                    validated_dataset, safe_user_id, min(end, bounded_window.total)
                )
    else:
        window = _scan_backup_window(validated_dataset, safe_user_id, end)
        _publish_backup_window(cache_key, window, start_gen)

    total = window.total
    page_rows = window.rows[offset:end]
    # Rows whose file vanished between scan and page build are skipped, so a
    # page may hold fewer items than requested while `total` still reflects
    # the cached scan - the listing self-corrects at the next TTL refresh.
    page = [bf for bf in (_backup_file_from_row(row) for row in page_rows) if bf is not None]
    return page, total


def _explicit_pg_database(dsn: str | None) -> str | None:
    """Read only explicit database identity; never connect or expose a DSN."""
    if not dsn:
        return None
    try:
        from psycopg import ProgrammingError
        from psycopg.conninfo import conninfo_to_dict
    except ImportError:
        return None
    try:
        info = conninfo_to_dict(dsn)
    except (ProgrammingError, ValueError):
        return None
    if info.get("service"):
        return None
    name = info.get("dbname")
    if not name or "=" in name or name.startswith(("postgres:", "postgresql:")):
        return None
    return name


def _postgresql_database_config() -> DatabaseConfig:
    """Resolve a single explicit database covering AuthNZ, content and Jobs."""
    try:
        if any(os.getenv(key) for key in ("PGHOSTADDR", "PGPORT", "PGSERVICE", "PGOPTIONS")):
            raise ValueError("ambiguous_ambient_libpq_settings")
        auth_dsn = get_settings().DATABASE_URL
        content = load_content_db_settings(load_comprehensive_config())
        jobs_dsn = (os.getenv("JOBS_DB_URL") or "").strip()
        if (
            not auth_dsn.startswith("postgres")
            or content.backend_type != BackendType.POSTGRESQL
            or not jobs_dsn.startswith("postgres")
        ):
            raise ValueError("postgresql_colocation_required")
        configurations = [
            _config_from_postgres_url(auth_dsn),
            _config_from_postgres_url(content.database_config.postgres_connection_string()),
            _config_from_postgres_url(jobs_dsn),
        ]
        identities = {(item.pg_host, item.pg_port, item.pg_database) for item in configurations}
        if len(identities) != 1:
            raise ValueError("postgresql_colocation_required")
        return configurations[0]
    except Exception as exc:
        raise UnsupportedBackupBackendError(
            "unsupported_backup_backend:postgresql: whole-database recovery requires AuthNZ, content and Jobs "
            "to select the same explicit PostgreSQL host, port and database, without ambient PGHOSTADDR/PGPORT/PGSERVICE/PGOPTIONS overrides"
        ) from exc


def _postgresql_backup_config() -> DatabaseConfig:
    """Use optional backup-only credentials without changing the database scope."""
    target = _postgresql_database_config()
    backup_dsn = (os.getenv("TLDW_POSTGRES_BACKUP_DSN") or "").strip()
    if not backup_dsn:
        return target
    try:
        backup = _config_from_postgres_url(backup_dsn)
        if (backup.pg_host, backup.pg_port, backup.pg_database) != (target.pg_host, target.pg_port, target.pg_database):
            raise ValueError("backup_database_scope_changed")
    except Exception as exc:
        raise UnsupportedBackupBackendError(
            "unsupported_backup_backend:postgresql: backup credentials must select the same explicit host, port and database"
        ) from exc
    return backup


def _require_supported_backup_storage(dataset: str) -> None:
    """Refuse a nominal SQLite file when the dataset lives in another backend."""
    if dataset == "postgresql":
        _postgresql_database_config()
        return
    if dataset in {"media", "chacha", "evaluations"}:
        settings = load_content_db_settings(load_comprehensive_config())
        forced_media_pg = dataset == "media" and (os.getenv("CONTENT_DB_MODE") or "").strip().lower() in {
            "postgres",
            "postgresql",
        }
        if settings.backend_type != BackendType.SQLITE or forced_media_pg:
            raise UnsupportedBackupBackendError(
                f"unsupported_backup_backend:{dataset}: per-user database backup and restore "
                "support SQLite only; PostgreSQL content requires a supported ownership-aware export"
            )

    if dataset == "audit" and resolve_audit_storage_mode(app_settings) == "shared":
        raise UnsupportedBackupBackendError(
            "unsupported_backup_backend:audit: per-user backup and restore cannot operate on shared audit storage"
        )
    if dataset == "authnz":
        auth_dsn = get_settings().DATABASE_URL
        if not auth_dsn.startswith("postgres"):
            return
        auth_config = _config_from_postgres_url(auth_dsn)
        content = load_content_db_settings(load_comprehensive_config())
        other_databases: list[str | None] = []
        if content.backend_type == BackendType.POSTGRESQL:
            config = content.database_config
            other_databases.append(_explicit_pg_database(config.postgres_connection_string()))
        elif content.backend_type != BackendType.SQLITE or (os.getenv("CONTENT_DB_MODE") or "").strip().lower() in {
            "postgres",
            "postgresql",
        }:
            other_databases.append(None)
        jobs_dsn = (os.getenv("JOBS_DB_URL") or "").strip()
        if jobs_dsn.startswith("postgres"):
            other_databases.append(_explicit_pg_database(jobs_dsn))
        auth_database = auth_config.pg_database
        # shortcut: same-named databases on separate clusters stay refused until explicit whole-database scope exists.
        if any(not auth_database or not other or auth_database == other for other in other_databases):
            raise UnsupportedBackupBackendError(
                "unsupported_backup_backend:authnz: PostgreSQL snapshots cover the entire database; "
                "configure a demonstrably separate AuthNZ database before using an AuthNZ-only backup or restore"
            )

def _resolve_dataset_db_path(dataset: str, user_id: int | None) -> tuple[str, int | None]:
    dataset_name = _validate_backup_dataset(dataset)
    if dataset_name == "postgresql":
        if user_id is not None:
            raise InvalidBackupUserIdError("user_id_forbidden")
        return _postgresql_database_config().connection_string, None
    _require_supported_backup_storage(dataset_name)
    if dataset_name == "authnz":
        settings = get_settings()
        url = settings.DATABASE_URL
        parsed = urlparse(url)
        scheme = (parsed.scheme or "").lower()
        if scheme.startswith("sqlite") or scheme.startswith("file") or not scheme:
            fs_path = unquote(parsed.path or url)
            if fs_path.startswith("//"):
                fs_path = fs_path[1:]
            if re.match(r"^/[A-Za-z]:[\\/]", fs_path):
                fs_path = fs_path[1:]
            if fs_path in {":memory:", "/:memory:"}:
                return ":memory:", None
            if fs_path.startswith("/./"):
                fs_path = fs_path[1:]
            if fs_path.startswith("./"):
                fs_path = get_project_relative_path(fs_path[2:])
            fs_path = fs_path or url
            return fs_path, None
        return url, None

    resolver = DATASET_DB_RESOLVERS.get(dataset_name)
    effective_user_id = user_id if user_id is not None else DatabasePaths.get_single_user_id()
    return str(resolver(effective_user_id)), effective_user_id


def _config_from_postgres_url(url: str) -> DatabaseConfig:
    """Resolve exactly the libpq fields forwarded by the backup/restore tools."""
    try:
        info = postgres_backup_conninfo(url)
        database = info.get("dbname")
        host = info.get("host")
        user = info.get("user")
        port = int(info.get("port", "5432"))
        connect_timeout = int(info.get("connect_timeout", "10"))
        if not (database and host and user):
            raise ValueError("unsupported_connection_identity")
    except Exception as exc:
        raise UnsupportedBackupBackendError(
            "unsupported_backup_backend:authnz: backup requires an explicit PostgreSQL host, database and user; "
            "use only host, port, dbname, user, password, sslmode, sslrootcert and a positive connect_timeout"
        ) from exc
    return DatabaseConfig(
        backend_type=BackendType.POSTGRESQL,
        connection_string=url,
        pg_host=host,
        pg_port=port,
        pg_database=database,
        pg_user=user,
        pg_password=info.get("password"),
        pg_sslmode=info.get("sslmode", "prefer"),
        connect_timeout=connect_timeout,
    )

def _normalize_backup_filename(path: str) -> str:
    return os.path.basename(path)


def _validate_backup_id(backup_id: str) -> str:
    name = os.path.basename(str(backup_id or "").strip())
    if not name:
        raise InvalidBackupIdError("invalid_backup_id")
    if name != backup_id:
        raise InvalidBackupIdError("invalid_backup_id")
    if name.startswith("-"):
        raise InvalidBackupIdError("invalid_backup_id")
    if not name.endswith(_BACKUP_EXTENSIONS):
        raise InvalidBackupIdError("invalid_backup_id")
    return name


def _prune_backups(backup_dir: str, max_backups: int) -> int:
    if max_backups <= 0:
        return 0
    if not os.path.isdir(backup_dir):
        return 0
    files = [
        entry
        for entry in os.scandir(backup_dir)
        if entry.is_file(follow_symlinks=False)
        and not entry.is_symlink()
        and entry.name.endswith(_BACKUP_EXTENSIONS)
    ]
    files.sort(key=lambda entry: entry.stat().st_mtime, reverse=True)
    removed = 0
    for entry in files[max_backups:]:
        try:
            os.remove(entry.path)
            removed += 1
        except Exception as exc:
            logger.warning(f"Failed to prune backup {entry.path}: {exc}")
    return removed


@contextmanager
def _reserve_backup_output(directory: str, stem: str, extension: str) -> Iterator[tuple[str, str]]:
    """Reserve a never-published filename and a private staging directory on its filesystem."""
    while True:
        name = f"{stem}-{uuid4().hex}{extension}"
        final = os.path.join(directory, name)
        stage = os.path.join(directory, f".{name}.staging")
        try:
            os.mkdir(stage, mode=0o700)
        except FileExistsError:
            continue
        try:
            # A previous completed bundle or its surviving cache must keep its original identity.
            if os.path.lexists(final) or os.path.lexists(final + ".manifest.json"):
                continue
            yield stage, final
            return
        finally:
            shutil.rmtree(stage, ignore_errors=True)


def _publish_bundle_snapshot(private_path: str, backup_dir: str) -> str:
    """Keep the bundle's copy while publishing a complete entry for normal snapshot retention."""
    stem, extension = os.path.splitext(os.path.basename(private_path))
    with _reserve_backup_output(backup_dir, stem, extension) as (stage, final):
        filename = os.path.basename(final)
        bundle_copy = os.path.join(os.path.dirname(private_path), filename)
        os.replace(private_path, bundle_copy)
        inventory_copy = os.path.join(stage, "snapshot.partial")
        shutil.copy2(bundle_copy, inventory_copy)
        os.replace(inventory_copy, final)
        return filename


def create_backup_snapshot(
    *,
    dataset: str,
    user_id: int | None,
    backup_type: str,
    max_backups: int | None,
    bundle_staging_dir: str | None = None,
) -> BackupFile:
    """Create a normal inventory snapshot, optionally retaining an independent bundle input."""
    dataset = _validate_backup_dataset(dataset)
    db_path, effective_user_id = _resolve_dataset_db_path(dataset, user_id)
    postgres_config = _postgresql_backup_config() if dataset == "postgresql" else None
    backup_dir = _backup_dir_for_dataset(dataset, effective_user_id)
    os.makedirs(backup_dir, exist_ok=True)
    output_dir = bundle_staging_dir or backup_dir

    if dataset in _GLOBAL_BACKUP_DATASETS and str(db_path).startswith("postgres"):
        config = postgres_config or _config_from_postgres_url(db_path)
        backend = SimpleNamespace(backend_type=BackendType.POSTGRESQL, config=config)
        backup_path = create_postgres_backup(
            backend, output_dir, label=dataset, **({"timeout_seconds": 600} if dataset == "postgresql" else {})
        )
        if not backup_path or not os.path.exists(backup_path):
            raise RuntimeError(backup_path or "pg_dump failed")
        filename = _normalize_backup_filename(backup_path)
    else:
        if backup_type == "incremental":
            message = create_incremental_backup(db_path, output_dir, dataset)
        else:
            message = create_backup(db_path, output_dir, dataset)
        backup_path = _extract_backup_path(message)
        if not backup_path or not os.path.exists(backup_path):
            raise RuntimeError(message or "Backup failed")
        filename = _normalize_backup_filename(backup_path)

    if bundle_staging_dir is not None:
        filename = _publish_bundle_snapshot(backup_path, backup_dir)

    if max_backups is not None:
        _prune_backups(backup_dir, max_backups)

    # The backup tree changed (new file, possibly pruned old ones): drop
    # cached scans so the next list call re-walks the directories.
    _invalidate_backup_cache()

    stat = os.stat(os.path.join(output_dir, filename))
    return BackupFile(
        dataset=dataset,
        user_id=effective_user_id,
        filename=filename,
        path=os.path.join(backup_dir, filename),
        size_bytes=int(stat.st_size),
        created_at=datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc),
    )


def restore_backup_file(
    *, dataset: str, user_id: int | None, backup_path: str, offline_database_restore: bool = False
) -> None:
    """Restore a validated file; whole-database callers must own offline handoff."""
    dataset = _validate_backup_dataset(dataset)
    if dataset == "postgresql" and not offline_database_restore:
        raise UnsupportedBackupBackendError(
            "offline_restore_required: stop API writers and Jobs consumers and use the PostgreSQL recovery helper"
        )
    db_path, _ = _resolve_dataset_db_path(dataset, user_id)
    if dataset in _GLOBAL_BACKUP_DATASETS and str(db_path).startswith("postgres"):
        backend = SimpleNamespace(
            backend_type=BackendType.POSTGRESQL,
            config=_config_from_postgres_url(db_path),
        )
        result = restore_postgres_backup(backend, backup_path, drop_first=True)
        if result != "ok":
            raise RuntimeError(result)
        return
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    restore_sqlite_database_file(
        source_db_path=backup_path,
        target_db_path=db_path,
        lock_timeout_seconds=0.5,
    )


def restore_backup_snapshot(
    *,
    dataset: str,
    user_id: int | None,
    backup_id: str,
) -> str:
    db_path, effective_user_id = _resolve_dataset_db_path(dataset, user_id)
    backup_dir = _backup_dir_for_dataset(dataset, effective_user_id)
    backup_name = _validate_backup_id(backup_id)

    if dataset in _GLOBAL_BACKUP_DATASETS and str(db_path).startswith("postgres"):
        restore_backup_file(
            dataset=dataset,
            user_id=user_id,
            backup_path=_safe_join(backup_dir, backup_name),
        )
        return "ok"

    result = restore_single_db_backup(db_path, backup_dir, dataset, backup_name)
    if not result.startswith("Database restored"):
        raise RuntimeError(result)
    _invalidate_backup_cache()
    return result



async def list_retention_policies() -> list[dict[str, Any]]:
    settings = get_settings()
    await apply_retention_overrides(settings)
    policies = []
    for key, meta in RETENTION_POLICIES.items():
        attr = meta["attr"]
        value = getattr(settings, attr, None)
        policies.append({
            "key": key,
            "days": int(value) if value is not None else None,
            "description": meta.get("description"),
        })
    return policies


def _resolve_retention_policy_meta(policy_key: str) -> dict[str, Any]:
    meta = RETENTION_POLICIES.get(policy_key)
    if not meta:
        raise InvalidRetentionPolicyError("unknown_policy")
    return meta


def _validate_requested_retention_days(policy_key: str, days: int) -> tuple[dict[str, Any], int]:
    meta = _resolve_retention_policy_meta(policy_key)
    min_val = int(meta["min"])
    max_val = int(meta["max"])
    if days < min_val or days > max_val:
        raise InvalidRetentionRangeError("invalid_range")
    return meta, int(days)


async def _current_retention_days(policy_key: str) -> int:
    meta = _resolve_retention_policy_meta(policy_key)
    settings = get_settings()
    await apply_retention_overrides(settings)
    value = getattr(settings, meta["attr"], None)
    return int(value) if value is not None else 0


def _effective_retention_days(policy_key: str, requested_days: int) -> int:
    effective_days = int(requested_days)
    if policy_key == "privilege_snapshots_weekly":
        settings = get_settings()
        try:
            primary_days = int(getattr(settings, RETENTION_POLICIES["privilege_snapshots"]["attr"]))
            if effective_days < primary_days:
                effective_days = primary_days
        except Exception as retention_floor_error:
            logger.bind(error_type=type(retention_floor_error).__name__).debug(
                "Failed to apply privilege snapshot retention floor"
            )
    return effective_days


def _retention_preview_ttl_seconds() -> int:
    raw_value = (os.getenv("ADMIN_RETENTION_PREVIEW_TTL_SECONDS") or "900").strip()
    try:
        return max(60, int(raw_value))
    except ValueError:
        return 900


def _retention_preview_secret() -> bytes:
    settings = get_settings()
    secret_seed = (
        getattr(settings, "JWT_SECRET_KEY", None)
        or getattr(settings, "SINGLE_USER_API_KEY", None)
        or os.getenv("JWT_SECRET_TEST_KEY")
    )
    if not secret_seed:
        raise RuntimeError("preview_signature_secret_unavailable")
    pepper = getattr(settings, "API_KEY_PEPPER", None) or ""
    salt = f"{pepper}|retention-preview|{_RETENTION_PREVIEW_SCHEMA_VERSION}".encode()
    return hashlib.pbkdf2_hmac(
        "sha256",
        str(secret_seed).encode("utf-8"),
        salt,
        200_000,
        dklen=32,
    )


def build_retention_preview_signature(
    *,
    principal: AuthPrincipal,
    policy_key: str,
    current_days: int,
    new_days: int,
) -> str:
    expires_at = int((datetime.now(timezone.utc) + timedelta(seconds=_retention_preview_ttl_seconds())).timestamp())
    payload = {
        "v": _RETENTION_PREVIEW_SCHEMA_VERSION,
        "p": policy_key,
        "c": int(current_days),
        "n": int(new_days),
        "a": principal.principal_id,
        "e": expires_at,
    }
    body = base64.urlsafe_b64encode(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).decode("ascii").rstrip("=")
    digest = hmac.new(_retention_preview_secret(), body.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{body}.{digest}"


def _decode_retention_preview_signature(signature: str) -> dict[str, Any]:
    try:
        body, digest = str(signature).split(".", 1)
    except ValueError as exc:
        raise InvalidRetentionRangeError("invalid_preview_signature") from exc

    expected = hmac.new(_retention_preview_secret(), body.encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(digest, expected):
        raise InvalidRetentionRangeError("invalid_preview_signature")

    padded = body + "=" * (-len(body) % 4)
    try:
        decoded = base64.urlsafe_b64decode(padded.encode("ascii"))
        payload = json.loads(decoded.decode("utf-8"))
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        raise InvalidRetentionRangeError("invalid_preview_signature") from exc
    if not isinstance(payload, dict):
        raise InvalidRetentionRangeError("invalid_preview_signature")
    return payload


async def verify_retention_preview_signature(
    *,
    principal: AuthPrincipal,
    policy_key: str,
    days: int,
    preview_signature: str | None,
) -> None:
    if not preview_signature:
        raise InvalidRetentionRangeError("preview_signature_required")
    payload = _decode_retention_preview_signature(preview_signature)
    if payload.get("v") != _RETENTION_PREVIEW_SCHEMA_VERSION:
        raise InvalidRetentionRangeError("invalid_preview_signature")
    expires_at = int(payload.get("e") or 0)
    if expires_at < int(datetime.now(timezone.utc).timestamp()):
        raise InvalidRetentionRangeError("expired_preview_signature")
    actual_current_days = await _current_retention_days(policy_key)
    effective_days = _effective_retention_days(policy_key, days)
    if (
        payload.get("p") != policy_key
        or int(payload.get("c") or -1) != actual_current_days
        or int(payload.get("n") or -1) != effective_days
        or payload.get("a") != principal.principal_id
    ):
        raise InvalidRetentionRangeError("invalid_preview_signature")


async def preview_retention_policy(
    *,
    policy_key: str,
    current_days: int,
    days: int,
) -> dict[str, Any]:
    _, requested_days = _validate_requested_retention_days(policy_key, days)
    actual_current_days = await _current_retention_days(policy_key)
    if int(current_days) != actual_current_days:
        raise InvalidRetentionRangeError("stale_current_days")

    effective_days = _effective_retention_days(policy_key, requested_days)
    counts = {
        "audit_log_entries": 0,
        "job_records": 0,
        "backup_files": 0,
    }
    notes: list[str] = []

    if policy_key in {"privilege_snapshots", "privilege_snapshots_weekly"} and effective_days != actual_current_days:
        settings = get_settings()
        primary_days = settings.PRIVILEGE_SNAPSHOT_RETENTION_DAYS
        weekly_days = settings.PRIVILEGE_SNAPSHOT_WEEKLY_RETENTION_DAYS
        counts["job_records"] = await count_newly_prunable_snapshots(
            await get_db_pool(),
            now=datetime.now(timezone.utc),
            primary_days=primary_days,
            weekly_days=weekly_days,
            proposed_primary_days=effective_days if policy_key == "privilege_snapshots" else primary_days,
            proposed_weekly_days=effective_days if policy_key == "privilege_snapshots_weekly" else weekly_days,
        )
    elif effective_days < actual_current_days:
        now = datetime.now(timezone.utc)
        older_than = now - timedelta(days=effective_days)
        not_older_than = now - timedelta(days=actual_current_days)
        if policy_key == "audit_logs":
            counts["audit_log_entries"] = await count_retention_window(
                table="audit_logs",
                column="created_at",
                older_than=older_than,
                not_older_than=not_older_than,
            )
        elif policy_key == "usage_logs":
            counts["job_records"] = await count_retention_window(
                table="usage_log",
                column="ts",
                older_than=older_than,
                not_older_than=not_older_than,
            )
        elif policy_key == "llm_usage_logs":
            counts["job_records"] = await count_retention_window(
                table="llm_usage_log",
                column="ts",
                older_than=older_than,
                not_older_than=not_older_than,
            )
        elif policy_key in {"usage_daily", "llm_usage_daily"}:
            counts["job_records"] = await count_retention_window(
                table=policy_key,
                column="day",
                older_than=older_than.date(),
                not_older_than=not_older_than.date(),
                is_date_column=True,
            )
        else:
            notes.append("No additional backend preview counts are modeled for this policy.")

    return {
        "key": policy_key,
        "current_days": actual_current_days,
        "new_days": effective_days,
        "counts": counts,
        "notes": notes,
    }


async def update_retention_policy(policy_key: str, days: int) -> dict[str, Any]:
    meta, requested_days = _validate_requested_retention_days(policy_key, days)
    settings = get_settings()
    effective_days = _effective_retention_days(policy_key, requested_days)
    await upsert_retention_override(policy_key, effective_days)
    setattr(settings, meta["attr"], effective_days)

    return {
        "key": policy_key,
        "days": effective_days,
        "description": meta.get("description"),
    }


def _csv_text(headers: Iterable[str], rows: Iterable[Iterable[Any]]) -> str:
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(list(headers))
    for row in rows:
        writer.writerow(list(row))
    return output.getvalue()


def build_audit_log_csv(entries: Iterable[Any]) -> str:
    headers = [
        "id",
        "user_id",
        "username",
        "action",
        "resource",
        "details",
        "ip_address",
        "created_at",
    ]
    rows = []
    for entry in entries:
        created_at = getattr(entry, "created_at", None)
        rows.append([
            getattr(entry, "id", None),
            getattr(entry, "user_id", None),
            getattr(entry, "username", None),
            getattr(entry, "action", None),
            getattr(entry, "resource", None),
            json.dumps(getattr(entry, "details", None)) if getattr(entry, "details", None) is not None else None,
            getattr(entry, "ip_address", None),
            created_at.isoformat() if isinstance(created_at, datetime) else created_at,
        ])
    return _csv_text(headers, rows)


def build_audit_log_json(entries: Iterable[Any], *, total: int, limit: int, offset: int) -> str:
    payload = {
        "items": [
            entry.model_dump(mode="json") if hasattr(entry, "model_dump") else dict(entry)
            for entry in entries
        ],
        "total": total,
        "limit": limit,
        "offset": offset,
    }
    return json.dumps(payload, indent=2)


def build_users_csv(users: Iterable[dict[str, Any]]) -> str:
    headers = [
        "id",
        "uuid",
        "username",
        "email",
        "role",
        "is_active",
        "is_verified",
        "created_at",
        "last_login",
        "storage_quota_mb",
        "storage_used_mb",
    ]
    rows = []
    for user in users:
        created_at = user.get("created_at")
        last_login = user.get("last_login")
        rows.append([
            user.get("id"),
            user.get("uuid"),
            user.get("username"),
            user.get("email"),
            user.get("role"),
            user.get("is_active"),
            user.get("is_verified"),
            created_at.isoformat() if isinstance(created_at, datetime) else created_at,
            last_login.isoformat() if isinstance(last_login, datetime) else last_login,
            user.get("storage_quota_mb"),
            user.get("storage_used_mb"),
        ])
    return _csv_text(headers, rows)


def build_users_json(users: Iterable[dict[str, Any]], *, total: int, limit: int, offset: int) -> str:
    normalized = []
    for user in users:
        payload = dict(user)
        for key in ("created_at", "last_login"):
            value = payload.get(key)
            if isinstance(value, datetime):
                payload[key] = value.isoformat()
        normalized.append(payload)
    return json.dumps({
        "items": normalized,
        "total": total,
        "limit": limit,
        "offset": offset,
    }, indent=2)
