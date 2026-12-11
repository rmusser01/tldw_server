# admin_bundle_service.py
# Description: Service layer for admin backup bundle operations.
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import platform
import shutil
import sqlite3
import tempfile
import threading
import time
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import MappingProxyType
from typing import Any, Callable

from loguru import logger

from tldw_Server_API.app.core.DB_Management.DB_Backups import (
    PostgresToolTimeout,
    _sqlite_error_is_busy,
    validate_postgres_backup,
)
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.runtime.factory import (
    get_current_media_schema_version,
)
from tldw_Server_API.app.core.exceptions import (
    BundleConcurrencyError,
    BundleDiskSpaceError,
    BundleExportError,
    BundleImportError,
    BundleNotFoundError,
    BundleRateLimitError,
    BundleSchemaIncompatibleError,
    UnsupportedBackupBackendError,
)
from tldw_Server_API.app.services import admin_bundle_archive as bundle_archive
from tldw_Server_API.app.services.admin_data_ops_service import (
    _backup_base_dir,
    _backup_dir_for_dataset,
    _postgresql_database_config,
    _require_supported_backup_storage,
    _reserve_backup_output,
    _resolve_dataset_db_path,
    _validate_backup_dataset,
    create_backup_snapshot,
    restore_backup_file,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_MANIFEST_VERSION = 1
_ALL_DATASETS = ("media", "chacha", "prompts", "evaluations", "audit", "authnz")
_PER_USER_DATASETS = frozenset(_ALL_DATASETS) - {"authnz"}
_POSTGRESQL_COVERAGE = ["all_database_sql_objects_and_rows", "all_users", "jobs"]
_POSTGRESQL_EXCLUSIONS = ["local_sqlite", "uploaded_files", "models", "vector_services", "cluster_roles"]

# Concurrency: only one bundle operation at a time
_bundle_lock = threading.Lock()

# Rate limiting: 5 operations per hour per (user_id, op_type)
_rate_limit_windows: dict[tuple[int, str], list[float]] = {}
_RATE_LIMIT_MAX = 5
_RATE_LIMIT_WINDOW_SECONDS = 3600


# ---------------------------------------------------------------------------
# Dataclass
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BundleMetadata:
    bundle_id: str
    user_id: int | None
    created_at: datetime
    size_bytes: int
    datasets: tuple[str, ...]
    schema_versions: MappingProxyType[str, int | None]
    app_version: str | None
    manifest_version: int
    notes: str | None
    recovery_scope: str | None = None

    @property
    def requires_platform_admin(self) -> bool:
        return is_postgresql_bundle(
            {
                "manifest_version": self.manifest_version,
                "datasets": list(self.datasets),
                "recovery_scope": self.recovery_scope,
            }
        )


# ---------------------------------------------------------------------------
# Schema version registry
# ---------------------------------------------------------------------------
def _get_schema_versions() -> dict[str, int | None]:
    """Collect current schema versions from DB modules (lazy imports)."""
    versions: dict[str, int | None] = {}
    try:
        versions["media"] = get_current_media_schema_version()
    except Exception:
        versions["media"] = None
    try:
        from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
        versions["chacha"] = int(CharactersRAGDB._CURRENT_SCHEMA_VERSION)
    except Exception:
        versions["chacha"] = None
    try:
        from tldw_Server_API.app.core.DB_Management.Prompts_DB import PromptsDatabase
        versions["prompts"] = int(PromptsDatabase._CURRENT_SCHEMA_VERSION)
    except Exception:
        versions["prompts"] = None
    # Evaluations, audit, authnz may not expose a version constant
    for name in ("evaluations", "audit", "authnz"):
        versions.setdefault(name, None)
    return versions


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _preflight_backup_storage(
    datasets: list[str], error_type: type[BundleExportError] | type[BundleImportError]
) -> None:
    """Reject the whole request before an earlier dataset can be changed/pruned."""
    for dataset in datasets:
        try:
            _require_supported_backup_storage(_validate_backup_dataset(dataset))
        except UnsupportedBackupBackendError as exc:
            raise error_type(str(exc), error_code="unsupported_backup_backend") from exc


def _bundle_base_dir() -> str:
    base = _backup_base_dir()
    return os.path.join(base, "bundles")


def _check_rate_limit(user_id: int, op_type: str) -> None:
    """Verify the rate limit has not been exceeded (does NOT record usage)."""
    key = (user_id, op_type)
    now = time.monotonic()
    window = _rate_limit_windows.get(key, [])
    # Prune old entries
    window = [t for t in window if now - t < _RATE_LIMIT_WINDOW_SECONDS]
    _rate_limit_windows[key] = window
    if len(window) >= _RATE_LIMIT_MAX:
        oldest = min(window)
        retry_after = int(_RATE_LIMIT_WINDOW_SECONDS - (now - oldest)) + 1
        exc = BundleRateLimitError("rate_limit_exceeded")
        exc.retry_after = retry_after  # type: ignore[attr-defined]
        raise exc


def _record_rate_limit(user_id: int, op_type: str) -> None:
    """Record a successful operation against the rate limit window."""
    key = (user_id, op_type)
    now = time.monotonic()
    window = _rate_limit_windows.get(key, [])
    window.append(now)
    _rate_limit_windows[key] = window


def _existing_directory(path: str) -> Path:
    """Find the target volume without creating a missing database directory."""
    directory = Path(path).resolve()
    while not directory.exists() and directory != directory.parent:
        directory = directory.parent
    return directory


def _check_disk_space(path: str, required_bytes: int) -> None:
    usage = shutil.disk_usage(_existing_directory(path))
    if usage.free < required_bytes:
        raise BundleDiskSpaceError("insufficient_disk_space")


def _compute_sha256(file_path: str) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _check_import_disk_space(
    *,
    file_path: str,
    required_bytes: int,
    datasets: list[str],
    user_id: int | None,
    member_sizes: dict[str, int] | None = None,
) -> None:
    """Reserve headroom for staging, safety snapshots and restore on each volume."""
    costs = {
        os.path.realpath(tempfile.gettempdir()): 0,
        os.path.realpath(os.path.dirname(file_path) or "."): 0,
        os.path.realpath(_backup_base_dir()): sum((member_sizes or {}).values()),
    }
    for ds in set(datasets):
        owner = None if ds == "authnz" else user_id
        live, _ = _resolve_dataset_db_path(ds, owner)
        incoming = (member_sizes or {}).get(ds, 0)
        snapshot = incoming
        if ds == "authnz" and str(live).startswith("postgres"):
            # The PostgreSQL client inspects and restores its own private copy.
            costs[os.path.realpath(tempfile.gettempdir())] += incoming
        else:
            # The rollback journal or WAL can be as large as the existing database.
            current = sum(os.path.getsize(path) for path in (live, f"{live}-wal") if os.path.isfile(path))
            snapshot = max(incoming, current)
            directory = os.path.realpath(os.path.dirname(live) or ".")
            costs[directory] = costs.get(directory, 0) + incoming + current
        safety = os.path.realpath(_backup_dir_for_dataset(ds, owner))
        costs[safety] = costs.get(safety, 0) + snapshot

    volumes = {path: _existing_directory(path).stat().st_dev for path in costs}
    totals: dict[int, int] = {}
    for path, size in costs.items():
        volume = volumes[path]
        totals[volume] = totals.get(volume, 0) + size
    for path in sorted(costs):
        _check_disk_space(path, max(required_bytes, totals[volumes[path]]))


def _get_app_version() -> str | None:
    try:
        from importlib.metadata import version
        return version("tldw_Server_API")
    except Exception as metadata_error:
        logger.bind(error_type=type(metadata_error).__name__).debug(
            "Failed to resolve app version from package metadata"
        )
    try:
        import tomllib
        pyproject = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))),
            "pyproject.toml",
        )
        if os.path.isfile(pyproject):
            with open(pyproject, "rb") as f:
                data = tomllib.load(f)
            return data.get("project", {}).get("version")
    except Exception as pyproject_error:
        logger.bind(error_type=type(pyproject_error).__name__).debug(
            "Failed to resolve app version from pyproject"
        )
    return None


def _estimate_total_db_size(datasets: list[str], user_id: int | None) -> int:
    total = 0
    for ds in datasets:
        try:
            db_path, _ = _resolve_dataset_db_path(ds, user_id)
            if os.path.isfile(db_path):
                total += os.path.getsize(db_path)
        except Exception as size_error:
            logger.bind(error_type=type(size_error).__name__).debug(
                "Failed to estimate dataset DB size for {}",
                ds,
            )
    return max(total, 1024)  # at least 1 KB estimate


def _build_manifest(
    *,
    user_id: int | None,
    datasets: list[str],
    files: dict[str, dict[str, str]],
    schema_versions: dict[str, int | None],
    notes: str | None,
    retention_hours: int | None = None,
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "manifest_version": _MANIFEST_VERSION,
        "app_version": _get_app_version(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "user_id": user_id,
        "datasets": datasets,
        "files": files,
        "schema_versions": schema_versions,
        "notes": notes,
        "platform": {
            "os": platform.system(),
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
        },
    }
    if retention_hours is not None:
        manifest["retention_hours"] = retention_hours
    return manifest


def _validate_bundle_id(bundle_id: str) -> str:
    """Sanitize bundle_id to prevent path traversal."""
    name = os.path.basename(str(bundle_id or "").strip())
    if not name or name != bundle_id or name.startswith("-"):
        raise BundleNotFoundError("bundle_not_found")
    if not name.endswith(".zip"):
        raise BundleNotFoundError("bundle_not_found")
    return name


def _resolve_bundle_path(bundle_id: str) -> str:
    name = _validate_bundle_id(bundle_id)
    path = os.path.join(_bundle_base_dir(), name)
    if not os.path.isfile(path):
        raise BundleNotFoundError("bundle_not_found")
    return path


def _sidecar_path(zip_path: str) -> str:
    """Return the path to the sidecar manifest cache for a bundle ZIP."""
    return zip_path + ".manifest.json"


def _publish_sidecar(zip_path: str, staged_manifest: str) -> None:
    """Publish the completed ZIP's optional cache using the same manifest bytes."""
    sidecar = _sidecar_path(zip_path)
    try:
        os.replace(staged_manifest, sidecar)
        # A list/download client can delete the archive as soon as it becomes visible.
        if not os.path.exists(zip_path):
            os.remove(sidecar)
    except OSError as exc:
        logger.bind(error_type=type(exc).__name__).debug("Bundle sidecar publication unavailable")


def _read_manifest_cached(zip_path: str) -> dict[str, Any]:
    """Read manifest from sidecar cache first, falling back to the ZIP."""
    sc = _sidecar_path(zip_path)
    if os.path.isfile(sc):
        try:
            with open(sc, encoding="utf-8") as f:
                return json.loads(f.read())
        except Exception as sidecar_error:
            logger.bind(error_type=type(sidecar_error).__name__).debug(
                "Failed to read bundle sidecar manifest; falling back to ZIP"
            )
    return _read_manifest_from_zip(zip_path)


def _read_manifest_from_zip(zip_path: str, *, importing: bool = False) -> dict[str, Any]:
    with bundle_archive.open_bundle(zip_path, importing=importing) as archive:
        return bundle_archive.read_manifest(archive)


def _prune_expired_bundles(
    *,
    retention_hours: int,
    user_id: int | None,
    exclude_bundle_ids: set[str] | None = None,
    recovery_scope: str | None = None,
) -> int:
    """Delete expired bundles for a specific bundle scope.

    Scope is limited to bundles whose manifest user_id matches the provided
    user_id (including ``None`` for global bundles). Bundles with unreadable
    manifests are skipped safely and left untouched.
    """
    if retention_hours <= 0:
        return 0

    base = _bundle_base_dir()
    if not os.path.isdir(base):
        return 0

    cutoff = datetime.now(timezone.utc) - timedelta(hours=retention_hours)
    excluded = exclude_bundle_ids or set()
    removed = 0

    for entry in os.scandir(base):
        if (
            not entry.is_file(follow_symlinks=False)
            or entry.is_symlink()
            or not entry.name.endswith(".zip")
            or entry.name in excluded
        ):
            continue

        try:
            manifest = _read_manifest_from_zip(entry.path)
        except Exception as exc:
            logger.warning(
                "Skipping bundle retention cleanup for unreadable manifest {}: {}",
                entry.name,
                exc,
            )
            continue

        if manifest.get("user_id") != user_id or manifest.get("recovery_scope") != recovery_scope:
            continue

        created_raw = manifest.get("created_at")
        if not isinstance(created_raw, str):
            logger.warning(
                "Skipping bundle retention cleanup for {}: invalid created_at",
                entry.name,
            )
            continue

        try:
            created_at = datetime.fromisoformat(created_raw)
        except Exception as exc:
            logger.warning(
                "Skipping bundle retention cleanup for {}: invalid created_at ({})",
                entry.name,
                exc,
            )
            continue

        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        else:
            created_at = created_at.astimezone(timezone.utc)

        if created_at >= cutoff:
            continue

        try:
            os.remove(entry.path)
            removed += 1
        except OSError as exc:
            logger.warning("Failed to prune bundle {}: {}", entry.path, exc)
            continue

        sc = _sidecar_path(entry.path)
        if os.path.isfile(sc):
            try:
                os.remove(sc)
            except OSError:
                pass

    return removed


# ---------------------------------------------------------------------------
# Core operations
# ---------------------------------------------------------------------------
def create_bundle(
    *,
    datasets: list[str] | None,
    user_id: int | None,
    include_vector_store: bool = False,
    notes: str | None = None,
    max_backups: int | None = None,
    retention_hours: int | None = None,
    admin_user_id: int = 0,
) -> BundleMetadata:
    """Create a backup bundle ZIP containing snapshots of the requested datasets."""
    if include_vector_store:
        raise BundleExportError(
            "vector_store_export_not_supported",
            error_code="vector_store_export_not_supported",
        )

    effective_datasets = [_validate_backup_dataset(ds) for ds in (datasets or _ALL_DATASETS)]
    database_scope = effective_datasets == ["postgresql"]
    if any(ds not in _ALL_DATASETS for ds in effective_datasets) and not database_scope:
        raise BundleExportError("unsupported_bundle_dataset", error_code="unsupported_bundle_dataset")
    if database_scope and user_id is not None:
        raise BundleExportError("user_id_forbidden", error_code="user_id_forbidden")
    if len(set(effective_datasets)) != len(effective_datasets):
        raise BundleExportError("duplicate_datasets", error_code="duplicate_datasets")

    _preflight_backup_storage(effective_datasets, BundleExportError)

    # Validate user_id requirement
    per_user_requested = [ds for ds in effective_datasets if ds in _PER_USER_DATASETS]
    if per_user_requested and user_id is None:
        # Auto-resolve in single-user mode
        try:
            user_id = DatabasePaths.get_single_user_id()
        except Exception as exc:
            raise BundleExportError("user_id_required", error_code="user_id_required") from exc

    # Rate limit
    _check_rate_limit(admin_user_id, "export")

    # Estimate size and check disk space
    estimated = _estimate_total_db_size(effective_datasets, user_id)
    dest_dir = _bundle_base_dir()
    _check_disk_space(dest_dir, estimated * 2)
    os.makedirs(dest_dir, exist_ok=True)

    scope = str(user_id) if user_id is not None else "global"
    if database_scope:
        scope = "postgresql"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    stem = f"tldw-backup-bundle-{scope}-{timestamp}"
    with _reserve_backup_output(dest_dir, stem, ".zip") as (staging_dir, final_path):
        zip_name = os.path.basename(final_path)
        files_meta: dict[str, dict[str, str]] = {}

        for ds in effective_datasets:
            ds_user_id = None if ds in {"authnz", "postgresql"} else user_id
            try:
                backup_file = create_backup_snapshot(
                    dataset=ds,
                    user_id=ds_user_id,
                    backup_type="full",
                    max_backups=max_backups,
                    bundle_staging_dir=staging_dir,
                )
            except Exception as exc:
                raise BundleExportError(f"backup_failed:{ds}: {exc}") from exc

            dest = os.path.join(staging_dir, backup_file.filename)
            sha256 = _compute_sha256(dest)
            files_meta[backup_file.filename] = {
                "dataset": ds,
                "sha256": sha256,
                "hash_algorithm": "sha256",
                "size_bytes": str(backup_file.size_bytes),
            }

        schema_versions = _get_schema_versions()
        manifest = _build_manifest(
            user_id=user_id,
            datasets=effective_datasets,
            files=files_meta,
            schema_versions=schema_versions,
            notes=notes,
            retention_hours=retention_hours,
        )

        if database_scope:
            manifest.update(
                manifest_version=2,
                recovery_scope="postgresql_database",
                coverage=list(_POSTGRESQL_COVERAGE),
                exclusions=list(_POSTGRESQL_EXCLUSIONS),
            )

        manifest_path = os.path.join(staging_dir, "manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        zip_path = os.path.join(staging_dir, "bundle.partial")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(manifest_path, "manifest.json")
            for filename in files_meta:
                zf.write(os.path.join(staging_dir, filename), filename)

        stat = os.stat(zip_path)
        os.replace(zip_path, final_path)
        _publish_sidecar(final_path, manifest_path)

        if retention_hours is not None:
            try:
                pruned = _prune_expired_bundles(
                    retention_hours=retention_hours,
                    user_id=user_id,
                    exclude_bundle_ids={zip_name},
                    recovery_scope="postgresql_database" if database_scope else None,
                )
                if pruned > 0:
                    logger.info(
                        "Pruned {} expired bundle(s) for user_id={}",
                        pruned,
                        user_id,
                    )
            except Exception as exc:
                logger.warning("Bundle retention cleanup failed: {}", exc)

        _record_rate_limit(admin_user_id, "export")
        return BundleMetadata(
            bundle_id=zip_name,
            user_id=user_id,
            created_at=datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc),
            size_bytes=int(stat.st_size),
            datasets=tuple(effective_datasets),
            schema_versions=MappingProxyType(schema_versions),
            app_version=manifest.get("app_version"),
            manifest_version=manifest["manifest_version"],
            notes=notes,
            recovery_scope=manifest.get("recovery_scope"),
        )


async def create_bundle_async(
    *,
    datasets: list[str] | None,
    user_id: int | None,
    include_vector_store: bool = False,
    notes: str | None = None,
    max_backups: int | None = None,
    retention_hours: int | None = None,
    admin_user_id: int = 0,
) -> BundleMetadata:
    """Async wrapper that runs create_bundle under an atomic non-blocking lock."""
    return await _run_bundle_operation_with_lock(
        create_bundle,
        datasets=datasets,
        user_id=user_id,
        include_vector_store=include_vector_store,
        notes=notes,
        max_backups=max_backups,
        retention_hours=retention_hours,
        admin_user_id=admin_user_id,
    )


def is_postgresql_bundle(manifest: dict[str, Any]) -> bool:
    """Treat every database-scope claim as platform-only, including malformed ones."""
    datasets = manifest.get("datasets")
    return (
        manifest.get("manifest_version") == 2
        or manifest.get("recovery_scope") is not None
        or (isinstance(datasets, list) and any(str(ds).strip().lower() == "postgresql" for ds in datasets))
    )


def list_bundles(
    *,
    user_id: int | None = None,
    limit: int = 100,
    offset: int = 0,
    include_database: bool = True,
) -> tuple[list[BundleMetadata], int]:
    """List available bundles, optionally filtered by user_id."""
    base = _bundle_base_dir()
    if not os.path.isdir(base):
        return [], 0

    items: list[BundleMetadata] = []
    for entry in os.scandir(base):
        if not entry.is_file() or not entry.name.endswith(".zip"):
            continue
        try:
            manifest = _read_manifest_from_zip(entry.path)
        except Exception:
            logger.warning("Skipping unreadable bundle: {}", entry.name)
            continue

        if not include_database and is_postgresql_bundle(manifest):
            continue
        bundle_user_id = manifest.get("user_id")
        if user_id is not None and bundle_user_id != user_id:
            continue

        stat = entry.stat()
        items.append(
            BundleMetadata(
                bundle_id=entry.name,
                user_id=bundle_user_id,
                created_at=datetime.fromisoformat(manifest["created_at"])
                if manifest.get("created_at")
                else datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc),
                size_bytes=int(stat.st_size),
                datasets=tuple(manifest.get("datasets", [])),
                schema_versions=MappingProxyType(manifest.get("schema_versions", {})),
                app_version=manifest.get("app_version"),
                manifest_version=manifest.get("manifest_version", 0),
                notes=manifest.get("notes"),
                recovery_scope=manifest.get("recovery_scope"),
            )
        )

    items.sort(key=lambda m: m.created_at, reverse=True)
    total = len(items)
    return items[offset : offset + limit], total


def get_bundle_metadata(bundle_id: str) -> BundleMetadata:
    """Get metadata for a single bundle."""
    path = _resolve_bundle_path(bundle_id)
    manifest = _read_manifest_from_zip(path)
    stat = os.stat(path)
    return BundleMetadata(
        bundle_id=bundle_id,
        user_id=manifest.get("user_id"),
        created_at=datetime.fromisoformat(manifest["created_at"])
        if manifest.get("created_at")
        else datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc),
        size_bytes=int(stat.st_size),
        datasets=tuple(manifest.get("datasets", [])),
        schema_versions=MappingProxyType(manifest.get("schema_versions", {})),
        app_version=manifest.get("app_version"),
        manifest_version=manifest.get("manifest_version", 0),
        notes=manifest.get("notes"),
        recovery_scope=manifest.get("recovery_scope"),
    )


def get_bundle_path(bundle_id: str) -> str:
    """Resolve and return the filesystem path for a bundle."""
    return _resolve_bundle_path(bundle_id)


def delete_bundle(bundle_id: str) -> None:
    """Delete a bundle ZIP and its sidecar manifest from disk."""
    path = _resolve_bundle_path(bundle_id)
    os.remove(path)
    sc = _sidecar_path(path)
    if os.path.isfile(sc):
        try:
            os.remove(sc)
        except OSError:
            pass


@contextmanager
def _validated_postgresql_archive(
    file_path: str,
    manifest: dict[str, Any],
    user_id: int | None,
    *,
    staging_parent: str | None = None,
    deadline: float | None = None,
):
    """Stage and inspect the exact database dump; retain files if a child cannot stop."""
    deadline = deadline if deadline is not None else time.monotonic() + 600
    if user_id is not None:
        raise BundleImportError("user_id_forbidden", error_code="user_id_forbidden")
    try:
        files = manifest["files"]
        if (
            manifest.get("manifest_version") != 2
            or manifest.get("recovery_scope") != "postgresql_database"
            or manifest.get("user_id") is not None
            or manifest.get("datasets") != ["postgresql"]
            or manifest.get("coverage") != _POSTGRESQL_COVERAGE
            or manifest.get("exclusions") != _POSTGRESQL_EXCLUSIONS
            or not isinstance(files, dict)
            or len(files) != 1
        ):
            raise ValueError("invalid_database_scope")
        filename, metadata = next(iter(files.items()))
        if (
            not isinstance(filename, str)
            or not filename.endswith(".dump")
            or PurePosixPath(filename).name != filename
            or PureWindowsPath(filename).name != filename
            or not isinstance(metadata, dict)
            or metadata.get("dataset") != "postgresql"
            or metadata.get("hash_algorithm") != "sha256"
        ):
            raise ValueError("invalid_database_artifact")
        declared = metadata["size_bytes"]
        if isinstance(declared, (bool, float)):
            raise ValueError("invalid_database_size")
        size = int(declared)
        expected_hash = metadata["sha256"]
        if size < 32 or not isinstance(expected_hash, str) or len(expected_hash) != 64:
            raise ValueError("invalid_database_integrity")
    except (KeyError, TypeError, ValueError) as exc:
        raise BundleImportError("invalid_bundle_manifest", error_code="invalid_bundle_manifest") from exc
    try:
        _postgresql_database_config()
    except UnsupportedBackupBackendError as exc:
        raise BundleImportError(str(exc), error_code="unsupported_backup_backend") from exc
    staging = tempfile.mkdtemp(prefix="tldw_pg_bundle_", dir=staging_parent)
    preserve_staging = False
    dump_path = os.path.join(staging, "database.dump")
    try:
        try:
            with bundle_archive.open_bundle(file_path) as archive:
                if (
                    sorted(archive.namelist()) != sorted(["manifest.json", filename])
                    or archive.getinfo(filename).file_size != size
                ):
                    raise ValueError("invalid_database_members")
                _check_disk_space(staging, size)
                digest = hashlib.sha256()
                total = 0
                with archive.open(filename) as source, open(dump_path, "wb") as target:
                    header = source.read(32)
                    if not header.startswith(b"PGDMP") or len(header) != 32:
                        raise ValueError("invalid_database_dump")
                    target.write(header)
                    digest.update(header)
                    total += len(header)
                    for chunk in bundle_archive.chunks(source, size - total):
                        if time.monotonic() >= deadline:
                            raise ValueError("archive_validation_timeout")
                        target.write(chunk)
                        total += len(chunk)
                        digest.update(chunk)
                if total != size or digest.hexdigest() != expected_hash:
                    raise ValueError("database_integrity_mismatch")
        except BundleImportError:
            raise
        except (KeyError, TypeError, ValueError, OSError, zipfile.BadZipFile) as exc:
            raise BundleImportError("invalid_bundle_manifest", error_code="invalid_bundle_manifest") from exc
        status = validate_postgres_backup(dump_path, timeout_seconds=deadline - time.monotonic())
        if status != "ok":
            raise BundleImportError("invalid_postgresql_archive", error_code="invalid_postgresql_archive")
        yield dump_path
    except PostgresToolTimeout as exc:
        preserve_staging = exc.process_running
        if preserve_staging:
            logger.warning("Retaining PostgreSQL recovery staging for an unconfirmed child: {}", staging)
        raise
    finally:
        if not preserve_staging:
            shutil.rmtree(staging, ignore_errors=True)


# ---------------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------------
def _member_sizes(
    archive: zipfile.ZipFile, files: dict[str, dict[str, Any]], version: int
) -> dict[str, int]:
    """Prove exact coverage and allocate each member its own streamed byte limit."""
    names = set(archive.namelist())
    if not names.issuperset(files):
        raise BundleImportError("missing_file_in_bundle", error_code="missing_file_in_bundle")
    if names != {"manifest.json", *files}:
        raise BundleImportError("invalid_bundle_manifest", error_code="invalid_bundle_manifest")
    sizes = {}
    for name, meta in files.items():
        size = archive.getinfo(name).file_size
        declared = meta.get("size_bytes", size if version == 0 else None)
        if declared not in (size, str(size)) or isinstance(declared, (bool, float)):
            raise BundleImportError("size_verification_failed", error_code="size_verification_failed")
        sizes[meta["dataset"]] = size
    return sizes


def _stage_datasets(
    archive: zipfile.ZipFile, files: dict[str, dict[str, Any]], staging: str, user_id: int | None
) -> dict[str, str]:
    """Write only verified dataset identities, never paths supplied by an archive."""
    verified = {}
    for name, meta in files.items():
        ds = meta["dataset"]
        target, _ = _resolve_dataset_db_path(ds, None if ds == "authnz" else user_id)
        postgres = ds == "authnz" and str(target).startswith("postgres")
        expected = b"PGDMP" if postgres else b"SQLite format 3\0"
        extracted = os.path.join(staging, ds + (".dump" if postgres else ".db"))
        member = archive.getinfo(name)
        digest = hashlib.sha256()
        with archive.open(member) as source, open(extracted, "xb") as output:
            for block in bundle_archive.chunks(source, member.file_size):
                output.write(block)
                digest.update(block)
        if digest.hexdigest() != meta["sha256"]:
            raise BundleImportError("checksum_verification_failed", error_code="checksum_verification_failed")
        with open(extracted, "rb") as source:
            if source.read(len(expected)) != expected:
                raise BundleImportError(
                    f"backup_format_mismatch:{ds}: expected {'PostgreSQL custom dump' if postgres else 'SQLite backup'}; restore requires the same database backend",
                    error_code="backup_format_mismatch",
                )
        verified[ds] = extracted
    return verified


def import_bundle(
    *,
    file_path: str,
    user_id: int | None,
    dry_run: bool = False,
    allow_downgrade: bool = False,
    admin_user_id: int = 0,
) -> dict[str, Any]:
    """Import a bundle ZIP, restoring datasets.

    Returns a dict compatible with BundleImportResponse.
    """
    _check_rate_limit(admin_user_id, "import")

    if not os.path.isfile(file_path):
        raise BundleImportError("file_not_found", error_code="file_not_found")

    try:
        manifest = _read_manifest_from_zip(file_path, importing=True)
    except BundleImportError:
        raise
    except Exception as exc:
        raise BundleImportError(f"invalid_bundle: {exc}", error_code="invalid_bundle") from exc

    if not isinstance(manifest, dict):
        raise BundleImportError("invalid_bundle_manifest", error_code="invalid_bundle_manifest")
    m_version = manifest.get("manifest_version", 0)
    if not isinstance(m_version, int) or isinstance(m_version, bool) or m_version < 0:
        raise BundleImportError("invalid_bundle_manifest", error_code="invalid_bundle_manifest")
    if m_version == 2:
        with _validated_postgresql_archive(file_path, manifest, user_id):
            pass
        if not dry_run:
            raise BundleImportError(
                "offline_restore_required: use Helper_Scripts/pg_backup_restore.py restore-bundle with all API, Jobs and Scheduler clients stopped",
                error_code="offline_restore_required",
            )
        return {
            "status": "compatible",
            "datasets_restored": [],
            "safety_snapshots": {},
            "rollback_failures": [],
            "warnings": [
                "Whole database: all users, stored content and Jobs. Offline recovery only; uploaded files and external stores are excluded."
            ],
            "validations": [
                {"dataset": "postgresql", "compatible": True, "message": "Offline whole-database recovery required"}
            ],
        }
    if manifest.get("recovery_scope") is not None:
        raise BundleImportError("invalid_bundle_manifest", error_code="invalid_bundle_manifest")
    if m_version > _MANIFEST_VERSION:
        raise BundleImportError(
            "unsupported_manifest_version",
            error_code="unsupported_manifest_version",
        )

    manifest_versions = manifest.get("schema_versions", {} if m_version == 0 else None)
    datasets = manifest.get("datasets")
    files_meta = manifest.get("files")
    try:
        if (
            not isinstance(datasets, list)
            or not datasets
            or not isinstance(files_meta, dict)
            or not files_meta
            or not isinstance(manifest_versions, dict)
            or (manifest.get("app_version") is not None and not isinstance(manifest["app_version"], str))
        ):
            raise ValueError("missing_dataset_coverage")
        datasets = [_validate_backup_dataset(ds) for ds in datasets if isinstance(ds, str)]
        if len(datasets) != len(manifest["datasets"]) or len(set(datasets)) != len(datasets):
            raise ValueError("invalid_dataset_coverage")
        if any(ds not in _ALL_DATASETS for ds in datasets):
            raise ValueError("unsupported_bundle_dataset")
        file_datasets = []
        for filename, meta in files_meta.items():
            if (
                not isinstance(filename, str)
                or not filename
                or not isinstance(meta, dict)
                or not isinstance(meta.get("dataset"), str)
            ):
                raise ValueError("invalid_file_metadata")
            bundle_archive.validate_name(filename)
            if filename.casefold() == "manifest.json" or meta.get("hash_algorithm", "sha256") != "sha256":
                raise ValueError("invalid_file_metadata")
            if not isinstance(meta.get("sha256"), str) or len(meta["sha256"]) != 64:
                raise ValueError("invalid_checksum")
            meta["dataset"] = _validate_backup_dataset(meta["dataset"])
            file_datasets.append(meta["dataset"])
        if sorted(file_datasets) != sorted(datasets):
            raise ValueError("incomplete_dataset_coverage")
    except BundleImportError:
        raise
    except ValueError as exc:
        raise BundleImportError("invalid_bundle_manifest", error_code="invalid_bundle_manifest") from exc
    _preflight_backup_storage(datasets, BundleImportError)
    current_versions = _get_schema_versions()

    # Per-user datasets need a user_id
    per_user_in_bundle = [ds for ds in datasets if ds in _PER_USER_DATASETS]
    if per_user_in_bundle and user_id is None:
        try:
            user_id = DatabasePaths.get_single_user_id()
        except Exception as exc:
            raise BundleImportError("user_id_required", error_code="user_id_required") from exc

    warnings: list[str] = []
    validations: list[dict[str, Any]] = []

    # App version check
    app_version = _get_app_version()
    manifest_app_version = manifest.get("app_version")
    if manifest_app_version and app_version:
        m_major = manifest_app_version.split(".")[0] if manifest_app_version else ""
        c_major = app_version.split(".")[0] if app_version else ""
        if m_major != c_major:
            warnings.append(f"Major version mismatch: bundle={manifest_app_version}, current={app_version}")

    # Schema compatibility checks
    for ds in datasets:
        m_ver = manifest_versions.get(ds)
        c_ver = current_versions.get(ds)
        if (m_version == 1 and c_ver is not None and m_ver is None) or (
            m_ver is not None and (not isinstance(m_ver, int) or isinstance(m_ver, bool) or m_ver < 0)
        ):
            raise BundleImportError("invalid_bundle_manifest", error_code="invalid_bundle_manifest")
        validation: dict[str, Any] = {
            "dataset": ds,
            "manifest_version": m_ver,
            "current_version": c_ver,
            "compatible": True,
            "message": "ok",
        }
        if m_ver is not None and c_ver is not None:
            if m_ver > c_ver and not allow_downgrade:
                validation["compatible"] = False
                validation["message"] = f"Schema version {m_ver} is newer than current {c_ver}"
        validations.append(validation)

    incompatible = [v for v in validations if not v["compatible"]]
    if incompatible:
        if dry_run:
            return {
                "status": "incompatible",
                "datasets_restored": [],
                "warnings": warnings,
                "safety_snapshots": {},
                "validations": validations,
                "rollback_failures": [],
            }
        raise BundleSchemaIncompatibleError(f"schema_incompatible: {', '.join(v['dataset'] for v in incompatible)}")

    safety_snapshots: dict[str, str] = {}
    datasets_restored: list[str] = []
    staging_dir = None
    try:
        with bundle_archive.open_bundle(file_path) as archive:
            sizes = _member_sizes(archive, files_meta, m_version)
            _check_import_disk_space(
                file_path=file_path,
                required_bytes=0,
                datasets=datasets,
                user_id=user_id,
                member_sizes=sizes,
            )
            os.makedirs(_backup_base_dir(), exist_ok=True)
            staging_dir = tempfile.mkdtemp(prefix="tldw_bundle_import_", dir=_backup_base_dir())
            validated_files = _stage_datasets(archive, files_meta, staging_dir, user_id)

        if dry_run:
            return {
                "status": "compatible",
                "datasets_restored": [],
                "warnings": warnings,
                "safety_snapshots": {},
                "validations": validations,
                "rollback_failures": [],
            }

        for ds in datasets:
            ds_user_id = None if ds == "authnz" else user_id

            # All targets must be recoverable before the first live write.
            try:
                safety = create_backup_snapshot(
                    dataset=ds,
                    user_id=ds_user_id,
                    backup_type="full",
                    max_backups=None,
                )
                safety_snapshots[ds] = safety.filename
            except Exception as exc:
                logger.warning("Safety snapshot failed for {}", ds)
                raise BundleImportError(
                    f"safety_snapshot_failed:{ds}", error_code="safety_snapshot_failed"
                ) from exc

        for ds in datasets:
            ds_user_id = None if ds == "authnz" else user_id
            # Resolve live DB path and copy
            try:
                restore_backup_file(
                    dataset=ds,
                    user_id=ds_user_id,
                    backup_path=validated_files[ds],
                )
                datasets_restored.append(ds)
            except Exception as exc:
                logger.error("Failed to restore dataset {}: {}", ds, exc)
                # Rollback already-restored datasets
                rollback_failures: list[str] = []
                for restored_ds in datasets_restored:
                    snap_id = safety_snapshots.get(restored_ds)
                    if snap_id:
                        try:
                            from tldw_Server_API.app.services.admin_data_ops_service import (
                                restore_backup_snapshot,
                            )

                            r_user_id = None if restored_ds == "authnz" else user_id
                            restore_backup_snapshot(
                                dataset=restored_ds,
                                user_id=r_user_id,
                                backup_id=snap_id,
                            )
                        except Exception as rollback_exc:
                            logger.error("Rollback failed for {}: {}", restored_ds, rollback_exc)
                            rollback_failures.append(f"{restored_ds}: rollback operation failed")
                detail = f"restore_failed:{ds}: restore operation failed"
                if isinstance(exc, sqlite3.Error) and _sqlite_error_is_busy(exc):
                    detail = f"restore_failed:{ds}: target database is busy/locked; stop active clients and retry"
                if rollback_failures:
                    detail += f"; rollback_failures: {'; '.join(rollback_failures)}"
                import_exc = BundleImportError(
                    detail,
                    error_code="restore_failed",
                )
                if rollback_failures:
                    import_exc.rollback_failures = rollback_failures  # type: ignore[attr-defined]
                raise import_exc from exc

        _record_rate_limit(admin_user_id, "import")
        return {
            "status": "imported",
            "datasets_restored": datasets_restored,
            "warnings": warnings,
            "safety_snapshots": safety_snapshots,
            "validations": validations,
            "rollback_failures": [],
        }
    finally:
        if staging_dir is not None:
            shutil.rmtree(staging_dir, ignore_errors=True)


async def import_bundle_async(
    *,
    file_path: str,
    user_id: int | None,
    dry_run: bool = False,
    allow_downgrade: bool = False,
    admin_user_id: int = 0,
) -> dict[str, Any]:
    """Async wrapper that runs import_bundle under an atomic non-blocking lock."""
    return await _run_bundle_operation_with_lock(
        import_bundle,
        file_path=file_path,
        user_id=user_id,
        dry_run=dry_run,
        allow_downgrade=allow_downgrade,
        admin_user_id=admin_user_id,
    )


async def _run_bundle_operation_with_lock(
    operation: Callable[..., Any],
    **kwargs: Any,
) -> Any:
    """Run an operation under the global bundle lock without queuing.

    Uses an atomic non-blocking acquire so overlapping requests fail fast with
    BundleConcurrencyError instead of waiting for the lock.
    """
    if not _bundle_lock.acquire(blocking=False):
        raise BundleConcurrencyError("bundle_operation_in_progress")

    work_task: asyncio.Task[Any] | None = None
    try:
        work_task = asyncio.create_task(asyncio.to_thread(operation, **kwargs))
        return await asyncio.shield(work_task)
    except asyncio.CancelledError:
        # Keep lock ownership until the background operation exits.
        if work_task is not None:
            try:
                await work_task
            except Exception as exc:
                logger.warning(
                    "Bundle operation ended with error after cancellation: {}",
                    exc,
                )
        raise
    finally:
        _bundle_lock.release()
