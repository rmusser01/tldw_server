# Backup_Manager.py
#
# Imports:
import math
import os
import shutil
import sqlite3
import subprocess  # nosec B404 - runs only pg_dump and pg_restore, without a shell
import tempfile
import time
import urllib.parse
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseBackend, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.conversation_preference_restore_guard import (
    POSTGRES_PREFERENCE_PROBE_ARGS,
    PREFERENCE_RESTORE_BLOCKED,
    SQLITE_PREFERENCE_PROBE,
    postgres_archive_mentions_preferences,
)

# Local Imports:
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.exceptions import InvalidStoragePathError
from tldw_Server_API.app.core.Utils import recovery_fence
from tldw_Server_API.app.core.Utils.path_utils import safe_join
from tldw_Server_API.app.core.Utils.Utils import get_project_relative_path

#
# End of Imports

DB_BACKUP_RUNTIME_EXCEPTIONS = (
    sqlite3.Error,
    OSError,
    shutil.Error,
    subprocess.SubprocessError,
    ValueError,
    TypeError,
    AttributeError,
    RuntimeError,
    InvalidStoragePathError,
)


def _sqlite_error_is_busy(exc: BaseException) -> bool:
    """Return True when a SQLite exception indicates lock/busy contention."""
    text = str(exc or "").lower()
    return (
        "database is locked" in text
        or "database is busy" in text
        or "database is in use" in text
    )


_POSTGRES_TOOL_ENV = frozenset({"PGPASSWORD", "PGSSLMODE", "PGSSLROOTCERT", "PGCONNECT_TIMEOUT"})
_POSTGRES_LEGACY_AUTH_ENV = frozenset({"PGSSLCERT", "PGSSLKEY", "PGPASSFILE"})
# Saved claim checks and comparisons, with the column that names the current one. A restore can bring back other
# sources than the ones they were checked against, so it closes them and the owner runs them again (ADR-359, ADR-360).
# Their revision jumps to the current time, because the replaced history already used the next numbers.
_CHECKED_RESULTS = {"workspace_claim_ledgers": "current_run_id", "workspace_comparison_heads": "run_id"}


def _close_checked_results(target: sqlite3.Connection) -> None:
    """Close every saved check in a restored SQLite file, and refuse any run that was still pending."""
    for table, current in _CHECKED_RESULTS.items():
        if target.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)).fetchone():
            target.execute(
                f"UPDATE {table} SET {current} = NULL, "  # nosec B608 -- constants
                "revision = MAX(revision + 1, CAST(strftime('%s', 'now') AS INTEGER))"
            )
    target.commit()


def _close_checked_results_sql() -> str:
    """The same for PostgreSQL, in one transaction. Owner policies also bind the restoring role, so lift them inside it."""
    names = ", ".join(f"('{table}', '{current}')" for table, current in _CHECKED_RESULTS.items())
    return f"""DO $$
    DECLARE item record;
    BEGIN
        FOR item IN
            SELECT c.oid::regclass AS name, v.current FROM (VALUES {names}) AS v(name, current)
            JOIN pg_catalog.pg_class c ON c.relname = v.name AND c.relkind = 'r'
        LOOP
            EXECUTE format('ALTER TABLE %s NO FORCE ROW LEVEL SECURITY', item.name);
            EXECUTE format(
                'UPDATE %s SET %I = NULL, revision = GREATEST(revision + 1, extract(epoch FROM now())::bigint)',
                item.name, item.current);
            EXECUTE format('ALTER TABLE %s FORCE ROW LEVEL SECURITY', item.name);
        END LOOP;
    END $$"""  # nosec B608 -- constants


def _refuse_sqlite_preference_state(connection: sqlite3.Connection) -> None:
    """Do not restore a reserved preference relation without a recovery owner."""
    if connection.execute(SQLITE_PREFERENCE_PROBE).fetchone() != (0,):
        raise sqlite3.OperationalError(PREFERENCE_RESTORE_BLOCKED)


def _readonly_sqlite_uri(source: str, *, is_uri: bool) -> str:
    if not is_uri:
        return f"{Path(source).absolute().as_uri()}?mode=ro"
    if _sqlite_uri_to_path(source) is None:
        raise sqlite3.OperationalError("restore requires a file-backed SQLite database")
    # Keep the URI path (including encoded separators); do not use caller modes or VFS options.
    return source.split("#", 1)[0].split("?", 1)[0] + "?mode=ro"


def _refuse_sqlite_preference_file(path: str, *, is_uri: bool = False, timeout: float = 0.5) -> None:
    with closing(sqlite3.connect(_readonly_sqlite_uri(path, is_uri=is_uri), uri=True, timeout=timeout)) as connection:
        _refuse_sqlite_preference_state(connection)


def _copy_sqlite_database_via_backup(
    *,
    source_db_path: str,
    target_db_path: str,
    require_target_exclusive_lock: bool = False,
    lock_timeout_seconds: float = 0.5,
) -> None:
    """Copy SQLite database contents using SQLite's backup API.

    Restore callers inspect the pinned source and check the target under the
    existing exclusive-lock preflight before attempting to write pages.
    """
    source_path = str(source_db_path).strip()
    target_path = str(target_db_path).strip()
    if not source_path:
        raise sqlite3.OperationalError("source database path is empty")
    if not target_path:
        raise sqlite3.OperationalError("target database path is empty")

    source_is_uri = source_path.lower().startswith("file:")
    target_is_uri = target_path.lower().startswith("file:")

    # For backup artifact writes (non-restore mode), require target paths to stay
    # within the configured backup base directory. Restore-mode callers
    # intentionally target live database paths and should be validated by their
    # own DB-path validation before reaching this helper.
    target_parent = ""
    if not target_is_uri:
        normalized_target_path = os.path.realpath(os.path.abspath(target_path))
        if not require_target_exclusive_lock:
            backup_base_dir = os.path.abspath(_get_backup_base_dir())
            try:
                common = os.path.commonpath([backup_base_dir, normalized_target_path])
            except ValueError:
                raise sqlite3.OperationalError("invalid target database path") from None
            if common != backup_base_dir:
                raise sqlite3.OperationalError("target database path is outside backup directory")
        # Use the normalized path from this point forward.
        target_path = normalized_target_path

        target_parent = os.path.dirname(target_path)
        if target_parent and not require_target_exclusive_lock:
            os.makedirs(target_parent, exist_ok=True)

    timeout = max(0.0, float(lock_timeout_seconds))
    busy_timeout_ms = int(timeout * 1000)

    if require_target_exclusive_lock:
        source_path = _readonly_sqlite_uri(source_path, is_uri=source_is_uri)
        source_is_uri = True

    with closing(sqlite3.connect(source_path, timeout=timeout, uri=source_is_uri)) as source:
        source.execute(f"PRAGMA busy_timeout={busy_timeout_ms}")
        if require_target_exclusive_lock:
            # Validation and copy must read the same snapshot even in WAL mode.
            source.execute("BEGIN")
            _refuse_sqlite_preference_state(source)
            if target_parent:
                os.makedirs(target_parent, exist_ok=True)
            target_file = _sqlite_uri_to_path(target_path) if target_is_uri else target_path
            if target_file is None:
                raise sqlite3.OperationalError("restore requires a file-backed SQLite database")
            if os.path.lexists(target_file):
                # Refuse before a write-capable connection can checkpoint a retained WAL.
                _refuse_sqlite_preference_file(target_path, is_uri=target_is_uri, timeout=timeout)
        else:
            # Best-effort checkpoint to reduce WAL sidecar churn around backups.
            try:
                source.execute("PRAGMA wal_checkpoint(PASSIVE)")
            except sqlite3.OperationalError:
                pass

        with closing(sqlite3.connect(target_path, timeout=timeout, uri=target_is_uri)) as target:
            target.execute(f"PRAGMA busy_timeout={busy_timeout_ms}")
            if require_target_exclusive_lock:
                target.execute("BEGIN EXCLUSIVE")
                _refuse_sqlite_preference_state(target)
                # SQLite's backup API needs a destination with no open transaction.
                target.rollback()
            _backup_sqlite_pages(source, target, timeout)
            if require_target_exclusive_lock:
                try:
                    _close_checked_results(target)
                except sqlite3.Error as exc:
                    raise sqlite3.OperationalError(
                        "the data was restored, but its saved claim checks and comparisons are still open; "
                        "stop active clients and restore again"
                    ) from exc


def _backup_sqlite_pages(source: sqlite3.Connection, target: sqlite3.Connection, timeout: float) -> None:
    """Copy pages online, limiting how long the backup retries a busy lock."""
    busy_started_at: float | None = None

    def progress(status: int, _remaining: int, _total: int) -> None:
        nonlocal busy_started_at
        if status in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            now = time.monotonic()
            if busy_started_at is None:
                busy_started_at = now
            elif timeout > 0 and now - busy_started_at >= timeout:
                raise sqlite3.OperationalError("database is busy")
        else:
            busy_started_at = None

    source.backup(target, pages=256, progress=progress, sleep=0.05)


def backup_sqlite_database_file(source_path: Path, destination: Path) -> Path:
    """Publish a standalone snapshot to an explicit local CLI destination."""
    if destination.is_dir():
        destination = destination / source_path.name
    source_path = source_path.resolve(strict=True)
    destination = destination.resolve()
    sidecars = ("-wal", "-shm", "-journal")
    for suffix in ("", *sidecars):
        protected = Path(f"{source_path}{suffix}")
        if destination == protected or (
            destination.exists() and protected.exists() and destination.samefile(protected)
        ):
            raise ValueError("Backup destination must differ from the source database and its sidecars")

    destination.parent.mkdir(parents=True, exist_ok=True)
    # Stage next to the destination so replacement stays on the same filesystem.
    with tempfile.TemporaryDirectory(prefix=".sqlite-backup-", dir=destination.parent) as directory:
        staged = Path(directory) / "backup.db"
        staged.touch(mode=0o600)
        timeout = 0.5
        with closing(sqlite3.connect(f"{source_path.as_uri()}?mode=ro", uri=True, timeout=timeout)) as source:
            # Pin one read snapshot even if the WAL writer commits between batches.
            source.execute("BEGIN")
            source.execute("SELECT rootpage FROM sqlite_schema LIMIT 1").fetchone()
            with closing(sqlite3.connect(staged, timeout=timeout)) as target:
                _backup_sqlite_pages(source, target, timeout)
                target.execute("PRAGMA journal_mode=DELETE").fetchone()
        # Old WAL frames or a rollback journal must never be paired with a new main file.
        if any(os.path.lexists(f"{destination}{suffix}") for suffix in sidecars):
            raise ValueError("Backup destination has SQLite sidecars; close it and finish recovery before replacing it")
        if destination.exists():
            # An explicit output path can also point at a live database.
            recovery_fence.require_replacement()
            for path in (staged, destination):
                _refuse_sqlite_preference_file(str(path), timeout=timeout)
        elif recovery_fence.configured():
            # Publish without overwriting a competing creator after the existence check.
            os.link(staged, destination)
            return destination
        os.replace(staged, destination)
    return destination


def restore_sqlite_database_file(
    *,
    source_db_path: str,
    target_db_path: str,
    lock_timeout_seconds: float = 0.5,
) -> None:
    """Safely restore a target SQLite DB from a source SQLite file."""
    recovery_fence.require_replacement()
    _copy_sqlite_database_via_backup(
        source_db_path=source_db_path,
        target_db_path=target_db_path,
        require_target_exclusive_lock=True,
        lock_timeout_seconds=lock_timeout_seconds,
    )


def _safe_join(base_dir: str, name: str) -> Optional[str]:
    """
    Safely join a base directory and a path component, preventing directory traversal
    and symlink-based escapes.

    Rejects empty components and absolute paths.

    Returns the normalized, real path on success, or None on failure.
    """
    return safe_join(base_dir, name)


def _get_backup_base_dir() -> str:
    """Return the base directory used for database backups."""
    return os.environ.get("TLDW_DB_BACKUP_PATH") or get_project_relative_path("tldw_DB_Backups")


def _ensure_within_base(base_dir: str, candidate_path: str) -> Optional[str]:
    """Validate that candidate_path resolves within base_dir and return a safe path."""
    base_abs = os.path.abspath(base_dir)
    candidate_abs = os.path.abspath(candidate_path)
    try:
        rel = os.path.relpath(candidate_abs, base_abs)
    except ValueError:
        return None
    return safe_join(base_abs, rel)


def _resolve_backup_dir(backup_dir: str) -> Optional[str]:
    """Resolve a backup directory under the configured backup base."""
    raw = str(backup_dir or "").strip()
    if not raw:
        return None
    base_dir = _get_backup_base_dir()
    if os.path.isabs(raw):
        return _ensure_within_base(base_dir, raw)
    candidate_abs = os.path.abspath(raw)
    resolved = _ensure_within_base(base_dir, candidate_abs)
    if resolved:
        return resolved
    return safe_join(os.path.abspath(base_dir), raw)


def _get_allowed_db_roots() -> list[str]:
    """Return a list of allowed database root directories."""
    roots: list[str] = []
    try:
        roots.append(str(DatabasePaths.get_user_db_base_dir(allow_legacy_alias=True)))
    except (InvalidStoragePathError, OSError, RuntimeError, ValueError, TypeError) as exc:
        logger.debug("Failed to resolve user DB base dir: {}", exc)
    try:
        roots.append(get_project_relative_path("Databases"))
    except (InvalidStoragePathError, OSError, RuntimeError, ValueError, TypeError) as exc:
        logger.debug("Failed to resolve project Databases path: {}", exc)

    extra = os.environ.get("TLDW_DB_ALLOWED_BASE_DIRS")
    if extra:
        for entry in extra.split(os.pathsep):
            candidate = entry.strip()
            if not candidate:
                continue
            try:
                expanded = os.path.expanduser(candidate)
            except (OSError, ValueError, TypeError) as exc:
                logger.debug("Failed to expand DB base dir {!r}: {}", candidate, exc)
                expanded = candidate
            if os.path.isabs(expanded):
                roots.append(os.path.abspath(expanded))
            else:
                roots.append(os.path.abspath(get_project_relative_path(expanded)))

    deduped: list[str] = []
    for root in roots:
        if root not in deduped:
            deduped.append(root)
    return deduped


def _sqlite_uri_to_path(raw: str) -> Optional[str]:
    """Return filesystem path from a file: SQLite URI, or None if not applicable."""
    lowered = raw.lower()
    if not lowered.startswith("file:"):
        return None
    try:
        parsed = urllib.parse.urlparse(raw)
    except (ValueError, TypeError, AttributeError):
        return None
    if parsed.scheme != "file":
        return None
    query = (parsed.query or "").lower()
    path = urllib.parse.unquote(parsed.path or "")
    if not path or path in {":memory:", "/:memory:"} or "mode=memory" in query:
        return None
    return path


def _resolve_db_path(db_path: str) -> Optional[str]:
    """Resolve a database path within the allowed roots."""
    raw = str(db_path or "").strip()
    if not raw:
        return None
    uri_path = _sqlite_uri_to_path(raw)
    path_for_checks = uri_path if uri_path is not None else raw
    is_abs = os.path.isabs(path_for_checks)
    candidate_abs = os.path.abspath(path_for_checks)
    for base in _get_allowed_db_roots():
        resolved = _ensure_within_base(base, candidate_abs)
        if resolved:
            return resolved
        if not is_abs:
            resolved = safe_join(os.path.abspath(base), path_for_checks)
            if resolved:
                return resolved
    return None
#######################################################################################################################
#
# Functions:

_SQLITE_BACKUP_EXTS = (".db", ".sqlib")
_POSTGRES_BACKUP_EXTS = (".dump",)


def _sanitize_backup_label(label: str, fallback: str) -> str:
    """
    Sanitize a backup label so it is safe to use as a single path component.

    - Only allow alphanumerics, '-' and '_'.
    - Strip surrounding whitespace and '_' characters.
    - Truncate to a reasonable maximum length.
    - Fall back to the provided default if the result is empty or malformed.
    """
    raw = str(label or "").strip()
    # Allow only safe filename characters
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in raw)
    # Trim leading/trailing underscores to avoid odd-looking names
    cleaned = cleaned.strip("_")
    # Enforce a maximum length to avoid pathological names
    if len(cleaned) > 100:
        cleaned = cleaned[:100]
    # Ensure we end up with a non-empty, sane label
    if not cleaned or not cleaned[0].isalnum():
        return fallback
    return cleaned


def _validate_backup_name(backup_name: str, allowed_exts: tuple[str, ...]) -> Optional[str]:
    """Validate a backup filename for safety and allowed extensions."""
    name = str(backup_name or "").strip()
    if not name:
        return None
    if os.path.basename(name) != name:
        return None
    if name.startswith("-"):
        return None
    if not name.endswith(allowed_exts):
        return None
    return name


def init_backup_directory(backup_base_dir: str, db_name: str) -> str:
    """Initialize backup directory for a specific database."""
    backup_dir = _safe_join(backup_base_dir, db_name) or ""
    if not backup_dir:
        raise InvalidStoragePathError("Invalid backup directory")
    os.makedirs(backup_dir, exist_ok=True)
    return backup_dir


@contextmanager
def _staged_backup(backup_dir: str, prefix: str, extension: str) -> Iterator[tuple[str, str]]:
    """Reserve a unique ID and publish its completed file on the same filesystem."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    while True:
        with tempfile.TemporaryDirectory(dir=backup_dir, prefix=f".{prefix}_{timestamp}_") as staging:
            # The directory reserves this ID until publication. If its random suffix
            # was used by a prior completed backup, reserve another before writing.
            filename = os.path.basename(staging)[1:] + extension
            final = os.path.join(backup_dir, filename)
            if os.path.lexists(final):
                continue
            partial = os.path.join(staging, "snapshot" + extension + ".partial")
            yield partial, final
            os.replace(partial, final)
            return


def create_backup(db_path: str, backup_dir: str, db_name: str) -> str:
    """Create a full backup of the database."""
    try:
        # Guard: in-memory databases cannot be backed up to disk
        raw_db_path = str(db_path).strip()
        mem = raw_db_path
        if mem == ":memory:" or mem.startswith("file::memory:"):
            return "Cannot create backup for in-memory database"
        resolved_db_path = _resolve_db_path(raw_db_path)
        if not resolved_db_path:
            error_msg = "Invalid database path"
            logger.error(f"{error_msg}: {db_path}")
            return error_msg
        resolved_backup_dir = _resolve_backup_dir(backup_dir)
        if not resolved_backup_dir:
            error_msg = "Invalid backup directory"
            logger.error(f"{error_msg}: {backup_dir}")
            return error_msg
        is_uri = raw_db_path.lower().startswith("file:")
        db_path = resolved_db_path
        backup_dir = resolved_backup_dir
        if not os.path.exists(db_path):
            error_msg = f"Database not found: {db_path}"
            logger.error(error_msg)
            return error_msg
        os.makedirs(backup_dir, exist_ok=True)

        logger.info("Creating backup:")
        logger.info(f"  DB Path: {db_path}")
        logger.info(f"  Backup Dir: {backup_dir}")
        safe_db_name = _sanitize_backup_label(db_name, "db")
        logger.info(f"  DB Name: {safe_db_name}")

        # Create a backup using SQLite's backup API. Do not copy WAL/SHM sidecars:
        # sidecar replay against a different restore context can corrupt targets.
        source_connect_path = raw_db_path if is_uri else db_path
        with _staged_backup(backup_dir, f"{safe_db_name}_backup", ".db") as (partial, backup_file):
            _copy_sqlite_database_via_backup(source_db_path=source_connect_path, target_db_path=partial)

        logger.info(f"Backup created successfully: {backup_file}")
        return f"Backup created: {backup_file}"
    except DB_BACKUP_RUNTIME_EXCEPTIONS as e:
        error_msg = f"Failed to create backup: {str(e)}"
        logger.error(error_msg)
        return error_msg


def create_incremental_backup(db_path: str, backup_dir: str, db_name: str) -> str:
    """Create an incremental backup using VACUUM INTO."""
    try:
        raw_db_path = str(db_path).strip()
        mem = raw_db_path
        if mem == ":memory:" or mem.startswith("file::memory:"):
            return "Cannot create incremental backup for in-memory database"
        resolved_db_path = _resolve_db_path(raw_db_path)
        if not resolved_db_path:
            error_msg = "Invalid database path"
            logger.error(f"{error_msg}: {db_path}")
            return error_msg
        resolved_backup_dir = _resolve_backup_dir(backup_dir)
        if not resolved_backup_dir:
            error_msg = "Invalid backup directory"
            logger.error(f"{error_msg}: {backup_dir}")
            return error_msg
        is_uri = raw_db_path.lower().startswith("file:")
        db_path = resolved_db_path
        backup_dir = resolved_backup_dir
        if not os.path.exists(db_path):
            error_msg = f"Database not found: {db_path}"
            logger.error(error_msg)
            return error_msg
        os.makedirs(backup_dir, exist_ok=True)

        safe_db_name = _sanitize_backup_label(db_name, "db")
        source_connect_path = raw_db_path if is_uri else db_path
        with _staged_backup(backup_dir, f"{safe_db_name}_incremental", ".sqlib") as (partial, backup_file):
            with closing(sqlite3.connect(source_connect_path, uri=is_uri)) as conn:
                conn.execute("VACUUM INTO ?", (partial,))

        logger.info(f"Incremental backup created: {backup_file}")
        return f"Incremental backup created: {backup_file}"
    except DB_BACKUP_RUNTIME_EXCEPTIONS as e:
        error_msg = f"Failed to create incremental backup: {str(e)}"
        logger.error(error_msg)
        return error_msg


def list_backups(backup_dir: str) -> str:
    """List all available backups."""
    try:
        resolved_backup_dir = _resolve_backup_dir(backup_dir)
        if not resolved_backup_dir:
            error_msg = "Invalid backup directory"
            logger.error(f"{error_msg}: {backup_dir}")
            return error_msg
        backup_dir = resolved_backup_dir
        backups = [f for f in os.listdir(backup_dir)
                   if f.endswith(('.db', '.sqlib'))]
        backups.sort(reverse=True)  # Most recent first
        return "\n".join(backups) if backups else "No backups found"
    except DB_BACKUP_RUNTIME_EXCEPTIONS as e:
        error_msg = f"Failed to list backups: {str(e)}"
        logger.error(error_msg)
        return error_msg


def restore_single_db_backup(db_path: str, backup_dir: str, db_name: str, backup_name: str) -> str:
    """Restore database from a backup file."""
    try:
        recovery_fence.require_replacement()
        safe_backup_name = _validate_backup_name(backup_name, _SQLITE_BACKUP_EXTS)
        if not safe_backup_name:
            error_msg = "Invalid backup name"
            logger.error(f"{error_msg}: {backup_name}")
            return error_msg
        resolved_db_path = _resolve_db_path(db_path)
        if not resolved_db_path:
            error_msg = "Invalid database path"
            logger.error(f"{error_msg}: {db_path}")
            return error_msg
        resolved_backup_dir = _resolve_backup_dir(backup_dir)
        if not resolved_backup_dir:
            error_msg = "Invalid backup directory"
            logger.error(f"{error_msg}: {backup_dir}")
            return error_msg
        db_path = resolved_db_path
        backup_dir = resolved_backup_dir
        logger.info(f"Restoring backup: {safe_backup_name}")
        backup_path = _safe_join(backup_dir, safe_backup_name)
        if not backup_path:
            error_msg = "Invalid backup path"
            logger.error(f"{error_msg}: {safe_backup_name}")
            return error_msg
        if not os.path.exists(backup_path):
            logger.error(f"Backup file not found: {backup_name}")
            return f"Backup file not found: {backup_name}"

        if os.path.exists(db_path):
            _refuse_sqlite_preference_file(backup_path)
            _refuse_sqlite_preference_file(db_path)
            safe_db_name = _sanitize_backup_label(db_name, "db")
            with _staged_backup(backup_dir, f"{safe_db_name}_pre_restore", ".db") as (partial, current_backup):
                logger.info(f"Creating backup of current database: {current_backup}")
                _copy_sqlite_database_via_backup(source_db_path=db_path, target_db_path=partial)
        else:
            logger.info(
                f"No existing database at {db_path}; skipping pre-restore snapshot."
            )

        # Restore the backup. Fail safely if active clients hold DB locks.
        logger.info(f"Restoring database from {backup_name}")
        restore_sqlite_database_file(
            source_db_path=backup_path,
            target_db_path=db_path,
            lock_timeout_seconds=0.5,
        )

        logger.info(f"Database restored from {backup_name}")
        return f"Database restored from {backup_name}"
    except DB_BACKUP_RUNTIME_EXCEPTIONS as e:
        if _sqlite_error_is_busy(e):
            error_msg = (
                "Failed to restore backup: target database is busy/locked; "
                "stop active clients and retry"
            )
            logger.error(error_msg)
            return error_msg
        error_msg = f"Failed to restore backup: {str(e)}"
        logger.error(error_msg)
        return error_msg


def setup_backup_config(user_id: Optional[int] = None) -> dict[str, dict[str, str]]:
    """Setup configuration for database backups using centralized path utils.

    Returns a mapping of logical database names to their backup configuration.
    """
    # Standardized backup directory selection:
    # 1) TLDW_DB_BACKUP_PATH env var
    # 2) project-relative default ./tldw_DB_Backups/
    env_base = os.environ.get('TLDW_DB_BACKUP_PATH')
    backup_base_dir = env_base or get_project_relative_path('tldw_DB_Backups')
    os.makedirs(backup_base_dir, exist_ok=True)
    logger.info(f"Base backup directory: {os.path.abspath(backup_base_dir)}")

    uid = user_id if user_id is not None else DatabasePaths.get_single_user_id()

    # Resolve database paths
    db_paths = {
        'media': str(DatabasePaths.get_media_db_path(uid)),
        'chacha': str(DatabasePaths.get_chacha_db_path(uid)),
        'prompts': str(DatabasePaths.get_prompts_db_path(uid)),
        'evaluations': str(DatabasePaths.get_evaluations_db_path(uid)),
        'audit': str(DatabasePaths.get_audit_db_path(uid)),
    }

    configs: dict[str, dict[str, str]] = {}
    for name, path in db_paths.items():
        subdir = os.path.join(backup_base_dir, name)
        os.makedirs(subdir, exist_ok=True)
        logger.info(f"{name.capitalize()} backup directory: {os.path.abspath(subdir)}")
        configs[name] = {
            'db_path': path,
            'backup_dir': subdir,
            'db_name': name,
        }

    return configs


def _pg_dump_path() -> Optional[str]:
    """Return path to pg_dump binary if available, otherwise None."""
    path = shutil.which("pg_dump")
    if not path:
        logger.error("pg_dump not found on PATH. Install PostgreSQL client tools to enable backups.")
        return None
    return path


def postgres_backup_conninfo(dsn: str) -> dict[str, str]:
    """Decode explicit libpq parameters supported by both snapshot clients."""
    from psycopg import ProgrammingError
    from psycopg.conninfo import conninfo_to_dict

    try:
        info = {key: str(value) for key, value in conninfo_to_dict(dsn).items() if value is not None}
        supported = {"host", "port", "dbname", "user", "password", "sslmode", "sslrootcert", "connect_timeout"}
        database = info.get("dbname", "")
        if (
            info.keys() - supported
            or "," in info.get("host", "")
            or "=" in database
            or database.startswith(("postgres:", "postgresql:"))
            or not 0 < int(info.get("port", "5432")) < 65536
            or int(info.get("connect_timeout", "10")) <= 0
        ):
            raise ValueError
    except (ProgrammingError, ValueError):
        # Parser diagnostics can include the original credential-bearing DSN.
        raise ValueError("Unsupported PostgreSQL backup connection parameters") from None
    return info


def _postgres_tool_connection(config: DatabaseConfig, *, bounded: bool) -> tuple[list[str], str, dict[str, str]]:
    """Resolve the same target, credentials and transport settings for both tools."""
    info = postgres_backup_conninfo(config.connection_string) if config.connection_string else {}
    host = info.get("host") or config.pg_host or "localhost"
    port = str(info.get("port") or config.pg_port or 5432)
    user = info.get("user") or config.pg_user or "postgres"
    database = info.get("dbname") or config.pg_database or "tldw"
    env = os.environ.copy()
    env["PGCONNECT_TIMEOUT"] = str(info.get("connect_timeout") or config.connect_timeout or 10)
    if sslmode := info.get("sslmode") or config.pg_sslmode:
        env["PGSSLMODE"] = sslmode
    if "sslrootcert" in info:
        env["PGSSLROOTCERT"] = info["sslrootcert"]
    elif bounded:
        # Offline recovery admits the configured certificate, never an ambient override.
        env.pop("PGSSLROOTCERT", None)
    if password := info.get("password", config.pg_password):
        env["PGPASSWORD"] = password
    return ["-h", host, "-p", port, "-U", user], database, env


class PostgresToolTimeout(TimeoutError):
    """Retain uncertain tool ownership; callers must keep the target offline."""

    def __init__(self, process: subprocess.Popen, *, process_running: bool, cleanup_exceeded: bool = False):
        super().__init__(
            f"PostgreSQL tool timed out; target must remain offline (owned PID {process.pid}, running={process_running})"
        )
        self.cleanup_exceeded = cleanup_exceeded
        self.process_running = process_running
        self.process = process


def _run_postgres_tool(
    command: list[str], *, env: dict[str, str], timeout_seconds: float | None, allow_legacy_auth: bool = False
) -> subprocess.CompletedProcess:
    """Run the client, retaining ownership through shutdown when given a deadline."""
    if timeout_seconds is None:
        return subprocess.run(command, env=env, capture_output=True, text=True)  # nosec B603 -- trusted tool, no shell.
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("positive_finite_tool_timeout_required")
    deadline = time.monotonic() + timeout_seconds
    # Ambient libpq target/SQL settings must not redirect an admitted database.
    allowed = _POSTGRES_TOOL_ENV | _POSTGRES_LEGACY_AUTH_ENV if allow_legacy_auth else _POSTGRES_TOOL_ENV
    safe_env = {
        key: value
        for key, value in env.items()
        if not key.startswith("PG") or key in allowed
    }
    process = subprocess.Popen(command, env=safe_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)  # nosec B603 -- trusted tool path and explicit argument list; no shell.
    try:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(command, timeout_seconds)
        stdout, stderr = process.communicate(timeout=remaining)
    except BaseException as failure:
        try:
            process.terminate()
        except ProcessLookupError:
            pass
        cleanup_exceeded = False
        while True:
            try:
                process.communicate(timeout=15)
                break
            except (subprocess.TimeoutExpired, KeyboardInterrupt, SystemExit):
                if not cleanup_exceeded:
                    logger.error(
                        "PostgreSQL cleanup exceeded15s/interrupted; STOP, no force. Holding owned PID {} until natural exit; target stays offline",
                        process.pid,
                    )
                cleanup_exceeded = True
            except (OSError, ValueError):
                for stream in (process.stdout, process.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except OSError:
                            pass
                try:
                    process.wait(timeout=15)
                    break
                except (subprocess.TimeoutExpired, KeyboardInterrupt, SystemExit):
                    cleanup_exceeded = True
        if isinstance(failure, subprocess.TimeoutExpired):
            raise PostgresToolTimeout(process, process_running=False, cleanup_exceeded=cleanup_exceeded) from None
        raise
    if time.monotonic() >= deadline:
        raise PostgresToolTimeout(process, process_running=False)
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


def assert_postgres_database_offline(config, *, timeout_seconds: float) -> None:
    """Refuse any other target session, including idle sessions and other roles."""
    import psycopg

    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("positive_finite_inspection_timeout_required")
    timeout = min(timeout_seconds, 15)
    deadline = time.monotonic() + timeout
    try:
        with psycopg.connect(
            config.postgres_connection_string(),
            autocommit=True,
            connect_timeout=max(1, math.ceil(timeout)),
            options=f"-c default_transaction_read_only=on -c statement_timeout={max(1, int(timeout * 1000))}",
        ) as connection:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("offline_session_check_timeout")
            connection.execute(
                "SELECT set_config('statement_timeout', %s, false)", (str(max(1, int(remaining * 1000))),)
            )
            if time.monotonic() >= deadline:
                raise RuntimeError("offline_session_check_timeout")
            row = connection.execute(
                "SELECT count(*) FROM pg_stat_activity "
                "WHERE datid = (SELECT oid FROM pg_database WHERE datname = current_database()) "
                "AND pid <> pg_backend_pid()"
            ).fetchone()
            if time.monotonic() >= deadline:
                raise RuntimeError("offline_session_check_timeout")
    except (psycopg.Error, OSError) as exc:
        raise RuntimeError("offline_session_check_failed") from exc
    if row is None or row[0] is None:
        raise RuntimeError("offline_session_check_failed")
    if int(row[0]) != 0:
        raise RuntimeError("other_database_clients: stop all API, Jobs and Scheduler clients and prevent reconnection")


def validate_postgres_backup(dump_file: str, *, timeout_seconds: float) -> str:
    """Inspect the actual custom archive with pg_restore without connecting."""
    tool = shutil.which("pg_restore")
    if not tool:
        return "pg_restore not found on PATH"
    result = _run_postgres_tool(
        [tool, "--list", "--", dump_file], env=os.environ.copy(), timeout_seconds=timeout_seconds
    )
    return "ok" if result.returncode == 0 else "invalid_postgresql_archive"


def create_postgres_backup(
    backend: DatabaseBackend,
    backup_dir: str,
    *,
    label: str = "content",
    timeout_seconds: float | None = None,
) -> str:
    """Create a PostgreSQL backup using pg_dump.

    Args:
        backend: A DatabaseBackend configured for PostgreSQL
        backup_dir: Target directory for the backup artifact
        label: Logical label to include in the backup filename

    Returns:
        str: Path to the backup file on success, or an error message on failure.
    """
    if backend.backend_type != BackendType.POSTGRESQL:
        msg = "create_postgres_backup requires a PostgreSQL backend"
        logger.error(msg)
        return msg

    pg_dump = _pg_dump_path()
    if not pg_dump:
        return "pg_dump not found on PATH"

    # Extract connection parameters from the backend configuration
    config = getattr(backend, "config", None)
    if not config:
        msg = "PostgreSQL backend missing configuration; cannot perform backup"
        logger.error(msg)
        return msg

    backup_dir_real = _resolve_backup_dir(backup_dir)
    if not backup_dir_real:
        msg = "Invalid backup directory"
        logger.error(msg)
        return msg
    os.makedirs(backup_dir_real, exist_ok=True)
    safe_label = _sanitize_backup_label(label, "content")
    try:
        target, dbname, env = _postgres_tool_connection(config, bounded=timeout_seconds is not None)
        with _staged_backup(backup_dir_real, f"{safe_label}_pgdump", ".dump") as (partial, out_file):
            logger.info(f"Running pg_dump → {out_file}")
            cmd = [pg_dump, *target, "-F", "c", "--no-owner", "--no-privileges", "-f", partial, "--", dbname]
            proc = _run_postgres_tool(cmd, env=env, timeout_seconds=timeout_seconds)
            if proc.returncode:
                raise subprocess.CalledProcessError(proc.returncode, pg_dump)
        logger.info(f"PostgreSQL backup created: {out_file}")
        return out_file
    except PostgresToolTimeout:
        raise
    except subprocess.CalledProcessError as exc:
        msg = f"pg_dump failed (exit status {exc.returncode})"
        logger.error(msg)
        return msg
    except FileNotFoundError:
        msg = "pg_dump executable not found; ensure PostgreSQL client tools are installed"
        logger.error(msg)
        return msg
    except Exception:  # noqa: BLE001
        logger.error("pg_dump error")
        return "pg_dump error"


def _get_postgres_backup_base_dir(config) -> str:
    """
    Determine the base directory where PostgreSQL backups are stored for
    the given database configuration. This keeps restores confined to the
    expected backup root on disk instead of trusting user input paths.
    """
    # Reuse the same project-relative backup root used elsewhere.
    base_dir = _get_backup_base_dir()
    db_name = getattr(config, "pg_database", None) or "postgres"
    # Use a sanitized database name to avoid introducing path separators.
    safe_db_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(db_name))
    return os.path.join(base_dir, safe_db_name)


def restore_postgres_backup(
    backend: DatabaseBackend,
    dump_file: str,
    *,
    drop_first: bool = True,
    timeout_seconds: float | None = None,
) -> str:
    """Restore a PostgreSQL backup created with pg_dump (custom format).

    Args:
        backend: A DatabaseBackend configured for PostgreSQL
        dump_file: Path to a pg_dump custom-format .dump file
        drop_first: If True, use pg_restore -c to drop objects before restore

    Returns:
        str: "ok" on success or an error message on failure.
    """
    try:
        recovery_fence.require_replacement()
    except recovery_fence.Refused:
        return "offline recovery fence closed"
    if backend.backend_type != BackendType.POSTGRESQL:
        msg = "restore_postgres_backup requires a PostgreSQL backend"
        logger.error(msg)
        return msg

    pg_restore = shutil.which("pg_restore")
    if not pg_restore:
        msg = "pg_restore not found on PATH"
        logger.error(msg)
        return msg

    # Accept either a backup basename or an explicit dump path.
    backup_id = str(dump_file or "").strip()
    backup_name = _validate_backup_name(os.path.basename(backup_id), _POSTGRES_BACKUP_EXTS)
    if not backup_name:
        msg = "Invalid dump file name"
        logger.error(f"{msg}: {dump_file}")
        return msg

    config = getattr(backend, "config", None)
    if not config:
        msg = "PostgreSQL backend missing configuration; cannot perform restore"
        logger.error(msg)
        return msg

    # Support both:
    # - explicit dump paths returned by create_postgres_backup/admin flows
    # - legacy basename-only lookup under the default postgres backup directory
    backup_base_dir = _get_backup_base_dir()
    candidate_paths: list[str] = []

    has_separator = (
        os.path.sep in backup_id or (os.altsep is not None and os.altsep in backup_id) or os.path.isabs(backup_id)
    )
    if backup_id and has_separator:
        resolved_input = _ensure_within_base(backup_base_dir, backup_id)
        if resolved_input:
            candidate_paths.append(resolved_input)

    legacy_backup_dir = _get_postgres_backup_base_dir(config)
    legacy_path = _safe_join(legacy_backup_dir, backup_name)
    if legacy_path:
        candidate_paths.append(legacy_path)

    if backup_id == backup_name:
        base_path = _safe_join(backup_base_dir, backup_name)
        if base_path:
            candidate_paths.append(base_path)

    deduped_candidates: list[str] = []
    for candidate in candidate_paths:
        if candidate not in deduped_candidates:
            deduped_candidates.append(candidate)

    safe_dump_path = next((path for path in deduped_candidates if os.path.exists(path)), None)
    if not safe_dump_path:
        msg = "dump not found"
        logger.error(f"{msg}: {backup_id} (searched={deduped_candidates})")
        return f"{msg}: {backup_id}"

    try:
        psql = shutil.which("psql")
        if not psql:
            return "psql not found on PATH; PostgreSQL restore target could not be verified"
        if not os.path.isfile(safe_dump_path):
            return "invalid_postgresql_archive"
        if timeout_seconds is not None and (not math.isfinite(timeout_seconds) or timeout_seconds <= 0):
            raise ValueError("positive_finite_tool_timeout_required")
        deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds

        def remaining(*, probe: bool = False) -> float | None:
            if deadline is None:
                return 15.0 if probe else None
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("PostgreSQL restore preflight exceeded its deadline")
            return min(15.0, left) if probe else left

        target, dbname, env = _postgres_tool_connection(config, bounded=timeout_seconds is not None)
        legacy_auth = timeout_seconds is None and not _POSTGRES_LEGACY_AUTH_ENV.isdisjoint(env)
        allowed = _POSTGRES_TOOL_ENV | _POSTGRES_LEGACY_AUTH_ENV if legacy_auth else _POSTGRES_TOOL_ENV
        env = {key: value for key, value in env.items() if not key.startswith("PG") or key in allowed}
        # Legacy pathnames can be replaced between inspection and restore.
        # Both tools must consume the same private copy of the admitted archive.
        with tempfile.TemporaryDirectory(prefix="tldw-pg-restore-") as staging_dir:
            staged = Path(staging_dir) / backup_name
            with open(safe_dump_path, "rb") as source, staged.open("xb") as destination:
                while chunk := source.read(1024 * 1024):
                    remaining()
                    destination.write(chunk)
            listing = _run_postgres_tool(
                [pg_restore, "--list", "--", str(staged)],
                env={key: value for key, value in env.items() if not key.startswith("PG")},
                timeout_seconds=remaining(probe=True),
            )
            protected_archive = postgres_archive_mentions_preferences(listing.stdout)
            if listing.returncode != 0 or protected_archive is None:
                return "PostgreSQL restore archive could not be verified"
            if protected_archive:
                return PREFERENCE_RESTORE_BLOCKED
            target_probe = _run_postgres_tool(
                [psql, *target, "-d", dbname, *POSTGRES_PREFERENCE_PROBE_ARGS],
                env=env,
                timeout_seconds=remaining(probe=True),
                **({"allow_legacy_auth": True} if legacy_auth else {}),
            )
            target_state = target_probe.stdout.strip()
            if target_probe.returncode != 0 or target_state not in {"t", "f"}:
                return "PostgreSQL restore target could not be verified"
            if target_state == "t":
                return PREFERENCE_RESTORE_BLOCKED

            cmd = [pg_restore, *target, "-d", dbname, "-1", "--no-owner", "--no-privileges", "--no-password"]
            if drop_first:
                cmd.extend(["-c", "--if-exists"])  # A fresh restore target has no objects to drop.
            cmd.extend(["--", str(staged)])
            logger.info(f"Running pg_restore on {safe_dump_path} into database '{dbname}'")
            proc = _run_postgres_tool(cmd, env=env, timeout_seconds=remaining())
            if proc.returncode != 0:
                msg = f"pg_restore failed (exit status {proc.returncode})"
                logger.error(msg)
                return msg
            if any(table in listing.stdout for table in _CHECKED_RESULTS):
                closing_checks = _run_postgres_tool(
                    [psql, *target, "-d", dbname, "-Xqw", "-v", "ON_ERROR_STOP=1", "-c", _close_checked_results_sql()],
                    env=env,
                    timeout_seconds=remaining(),
                    **({"allow_legacy_auth": True} if legacy_auth else {}),
                )
                if closing_checks.returncode != 0:
                    msg = "PostgreSQL data was restored, but its saved claim checks and comparisons could not be closed"
                    logger.error(msg)
                    return msg
            logger.info("PostgreSQL restore completed successfully")
            return "ok"
    except PostgresToolTimeout:
        raise
    except FileNotFoundError:
        msg = "pg_restore executable not found; ensure PostgreSQL client tools are installed"
        logger.error(msg)
        return msg
    except Exception:  # noqa: BLE001
        logger.error("pg_restore error")
        return "pg_restore error"
