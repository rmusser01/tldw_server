# db_migration.py - Database Migration System
"""
Database migration system for tldw_server.

This module provides:
- Schema version tracking
- Migration execution (up/down)
- Backup before migration
- Rollback capabilities
- Migration history tracking

See Docs/Database_Migrations.md for SQLite upgrade and recovery support.
"""

import json
import os
import re
import sqlite3
import tempfile
from contextlib import ExitStack, closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from loguru import logger

from tldw_Server_API.app.core.config_sections.redis import redis_url_env
from tldw_Server_API.app.core.DB_Management.DB_Backups import (
    _sqlite_error_is_busy,
    restore_sqlite_database_file,
)
from tldw_Server_API.app.core.Infrastructure.distributed_lock import (
    LockAcquisitionError,
    acquire_migration_lock,
    check_migration_lock_ownership,
)
from tldw_Server_API.app.core.testing import (
    is_explicit_pytest_runtime as _is_explicit_pytest_runtime,
)
from tldw_Server_API.app.core.testing import is_test_mode as _is_test_mode
from tldw_Server_API.app.core.Utils.path_utils import resolve_path


class MigrationError(Exception):
    """Base exception for migration errors"""
    pass


class Migration:
    """Represents a single database migration"""

    def __init__(
        self,
        version: int,
        name: str,
        up_sql: str,
        down_sql: Optional[str] = None,
        description: str = "",
        idempotent: bool = False
    ):
        self.version = version
        self.name = name
        self.up_sql = up_sql
        self.down_sql = down_sql
        self.description = description
        self.idempotent = idempotent
        self.checksum = self._calculate_checksum()

    def _calculate_checksum(self) -> str:
        """Calculate checksum for migration integrity"""
        import hashlib
        content = f"{self.version}:{self.name}:{self.up_sql}:{self.down_sql or ''}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        """Convert migration to dictionary"""
        return {
            "version": self.version,
            "name": self.name,
            "description": self.description,
            "checksum": self.checksum,
            "up_sql": self.up_sql,
            "down_sql": self.down_sql,
            "idempotent": self.idempotent,
        }

    @classmethod
    def from_file(cls, filepath: Path) -> 'Migration':
        """Load migration from file"""
        with open(filepath) as f:
            data = json.load(f)

        return cls(
            version=data["version"],
            name=data["name"],
            up_sql=data["up_sql"],
            down_sql=data.get("down_sql"),
            description=data.get("description", ""),
            idempotent=bool(data.get("idempotent", False)),
        )


class DatabaseMigrator:
    """Handles database migrations for on-disk SQLite databases"""

    # Prompt Studio owns the other SQL files in this packaged directory.
    _MEDIA_CATALOG = (
        "023_transcript_run_history.sql",
        "024_claims_analytics_export_jobs.sql",
        "025_operation_owned_clone_media.sql",
        "026_finalize_staged_clone_persistence.sql",
        "027_claims_cluster_rebuild_publication.sql",
    )
    _MIGRATION_TABLE_SQL = """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            checksum TEXT NOT NULL,
            applied_at TIMESTAMP NOT NULL,
            execution_time REAL NOT NULL,
            success BOOLEAN NOT NULL DEFAULT 1,
            error_message TEXT
        )
    """

    _ADD_COLUMN_RE = re.compile(
        r"^\s*ALTER\s+TABLE\s+(?P<table>[A-Za-z0-9_]+)\s+ADD\s+COLUMN\s+(?P<column>[A-Za-z0-9_]+)\b",
        re.IGNORECASE,
    )
    _BEGIN_TRANSACTION_RE = re.compile(
        r"^\s*BEGIN(?:\s+(?:DEFERRED|IMMEDIATE|EXCLUSIVE))?(?:\s+TRANSACTION)?\s*;?\s*$",
        re.IGNORECASE,
    )
    _END_TRANSACTION_RE = re.compile(
        r"^\s*(?:COMMIT|END)(?:\s+TRANSACTION)?\s*;?\s*$",
        re.IGNORECASE,
    )
    _FOREIGN_KEYS_PRAGMA_RE = re.compile(
        r"^\s*PRAGMA\s+foreign_keys\s*(?:=\s*(?:ON|OFF|0|1)|"
        r"\(\s*(?:ON|OFF|0|1)\s*\))\s*;?\s*$",
        re.IGNORECASE,
    )

    def __init__(self, db_path: str, migrations_dir: Optional[str] = None):
        if self._is_memory_db_path(db_path):
            raise MigrationError("DatabaseMigrator does not support in-memory database paths")
        db_path_resolved = resolve_path(Path(db_path))
        self.db_path = str(db_path_resolved)
        self._db_dir = db_path_resolved.parent

        package_migrations_dir = resolve_path(
            Path(__file__).resolve().parent / "migrations"
        )
        self._migration_roots = (self._db_dir, package_migrations_dir)
        if migrations_dir is not None:
            chosen_dir = self._validate_migrations_dir(Path(migrations_dir))
            chosen_dir.mkdir(parents=True, exist_ok=True)
        elif package_migrations_dir.exists():
            chosen_dir = package_migrations_dir
        else:
            fallback_dir = self._db_dir / "migrations"
            fallback_dir.mkdir(parents=True, exist_ok=True)
            chosen_dir = fallback_dir

        self.migrations_dir = str(chosen_dir)
        self._packaged_media = chosen_dir == package_migrations_dir

        # Backup directory
        self.backup_dir = str(self._db_dir / "backups")

    @staticmethod
    def _allow_redis_file_lock_fallback() -> bool:
        """Allow Redis lock fallback only in explicit test runtimes."""
        return _is_test_mode() or _is_explicit_pytest_runtime()

    @staticmethod
    def _sqlite_column_exists(conn: sqlite3.Connection, table: str, column: str) -> bool:
        try:
            rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
        except sqlite3.Error:
            return False
        for row in rows:
            name = row["name"] if isinstance(row, sqlite3.Row) else row[1]
            if name and str(name).lower() == column.lower():
                return True
        return False

    @staticmethod
    def _sqlite_table_exists(conn: sqlite3.Connection, table: str) -> bool:
        """Check optional schema metadata without suppressing database errors."""
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ? COLLATE NOCASE",
            (table,),
        ).fetchone()
        return row is not None

    @staticmethod
    def _is_memory_db_path(db_path: str) -> bool:
        """Return True if db_path refers to an in-memory SQLite database."""
        raw = (db_path or "").strip()
        if raw == ":memory:":
            return True
        if raw.lower().startswith("file:"):
            lowered = raw.lower()
            return "mode=memory" in lowered or ":memory:" in lowered
        return False

    @staticmethod
    def _is_within_directory(path: Path, base_dir: Path) -> bool:
        """Return True if path is within base_dir."""
        try:
            path.relative_to(base_dir)
            return True
        except ValueError:
            return False

    def _validate_migrations_dir(self, migrations_dir: Path) -> Path:
        """Ensure migrations_dir stays within an approved root."""
        resolved = resolve_path(migrations_dir)
        if not any(
            self._is_within_directory(resolved, root) for root in self._migration_roots
        ):
            raise MigrationError(
                "Migrations directory must be within the database directory "
                f"or the packaged migrations path: {resolved}"
            )
        return resolved

    def _validate_backup_path(self, backup_path: str) -> Path:
        """Ensure backup_path exists, is a file, and is scoped to the backup directory."""
        resolved = resolve_path(Path(backup_path))
        backup_dir = resolve_path(Path(self.backup_dir))
        if not self._is_within_directory(resolved, backup_dir):
            raise MigrationError(
                f"Backup path is outside the backup directory: {resolved}"
            )
        if not resolved.exists():
            raise MigrationError(f"Backup not found: {resolved}")
        if not resolved.is_file():
            raise MigrationError(f"Backup path is not a file: {resolved}")
        return resolved

    @contextmanager
    def _get_connection(self, *, read_only: bool = False):
        """Get database connection with proper error handling"""
        if read_only:
            conn = sqlite3.connect(Path(self.db_path).as_uri() + "?mode=ro", uri=True)
        else:
            self._db_dir.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def initialize_migration_table(self):
        """Create migration tracking table if it doesn't exist"""
        with self._get_connection() as conn:
            conn.execute(self._MIGRATION_TABLE_SQL)
            conn.commit()
            logger.info("Migration tracking table initialized")

    def _read_current_version(self, conn: sqlite3.Connection) -> int:
        """Read either supported version registry on this connection's snapshot."""
        if self._sqlite_table_exists(conn, "schema_migrations"):
            result = conn.execute("""
                SELECT MAX(version) as version
                FROM schema_migrations
                WHERE success = 1
            """).fetchone()
            if result[0] is not None:
                return result[0]
        if self._sqlite_table_exists(conn, "schema_version"):
            result = conn.execute("SELECT version FROM schema_version LIMIT 1").fetchone()
            if result:
                return result[0]
        return 0

    def get_current_version(self, *, validate_catalog: bool = False) -> int:
        """Read the current version without adding migration state to the database."""
        if not Path(self.db_path).exists():
            return 0
        try:
            with self._get_connection(read_only=True) as conn:
                conn.execute("BEGIN")
                version = self._read_current_version(conn)
                if validate_catalog and self._packaged_media:
                    self._validate_media_source(conn, version)
                return version
        except sqlite3.Error as exc:
            raise MigrationError(f"Cannot read SQLite migration metadata: {exc}") from exc

    def get_applied_migrations(self) -> list[dict[str, Any]]:
        """Get list of applied migrations"""
        if not Path(self.db_path).exists():
            return []
        with self._get_connection(read_only=True) as conn:
            if not self._sqlite_table_exists(conn, "schema_migrations"):
                return []
            cursor = conn.execute("""
                SELECT version, name, checksum, applied_at, execution_time
                FROM schema_migrations
                WHERE success = 1
                ORDER BY version
            """)

            return [dict(row) for row in cursor]

    def load_migrations(self) -> list[Migration]:
        """Load all migrations from the migrations directory"""
        migrations = []

        logger.info(f"Loading migrations from directory: {self.migrations_dir}")

        # Check if directory exists
        if not os.path.exists(self.migrations_dir):
            logger.warning(f"Migrations directory does not exist: {self.migrations_dir}")
            return migrations

        seen_versions: dict[int, Path] = {}

        directory = Path(self.migrations_dir)
        files = (
            [directory / name for name in self._MEDIA_CATALOG]
            if self._packaged_media else sorted(directory.iterdir())
        )
        for filepath in files:
            suffix = filepath.suffix.lower()
            try:
                if suffix == ".json":
                    migration = Migration.from_file(filepath)
                elif suffix == ".sql":
                    migration = self._load_sql_migration(filepath)
                else:
                    continue
            except Exception as e:
                raise MigrationError(
                    f"Invalid migration set: {filepath.name}"
                ) from e

            if not migration:
                continue

            previous = seen_versions.get(migration.version)
            if previous:
                raise MigrationError(
                    "Duplicate migration version "
                    f"{migration.version}: {previous.name} and {filepath.name}"
                )

            migrations.append(migration)
            seen_versions[migration.version] = filepath
            logger.debug(f"Loaded migration: {migration.name} (v{migration.version})")

        # Sort by version to ensure deterministic execution order
        migrations.sort(key=lambda m: m.version)
        return migrations

    @staticmethod
    def _strip_sql_comments(sql: str) -> str:
        """Remove comments for classification while preserving quoted SQL tokens."""
        return re.sub(
            r"('(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|`(?:``|[^`])*`|\[[^\]]*\])"
            r"|--[^\n]*|/\*[\s\S]*?(?:\*/|$)",
            lambda match: match.group(1) or " ",
            sql,
        ).strip()

    @classmethod
    def _split_sql_statements(cls, sql: str) -> list[str]:
        """Split at complete SQLite statements, retaining triggers and literals."""
        statements: list[str] = []
        buffer: list[str] = []

        for char in sql:
            buffer.append(char)
            if char == ";":
                candidate = "".join(buffer).strip()
                if candidate and sqlite3.complete_statement(candidate):
                    if cls._strip_sql_comments(candidate):
                        statements.append(candidate)
                    buffer = []

        trailing = "".join(buffer).strip()
        if cls._strip_sql_comments(trailing):
            statements.append(trailing)

        return statements

    @classmethod
    def _prepare_migration_statements(
        cls,
        sql: str,
    ) -> tuple[list[str], list[str], list[str]]:
        """Separate connection PRAGMAs and a legacy outer transaction wrapper."""
        # Normalize only execution input; the original SQL remains the checksum source.
        statements = cls._split_sql_statements(sql.removeprefix("\ufeff"))
        pre_transaction: list[str] = []
        post_transaction: list[str] = []

        while statements:
            normalized = cls._strip_sql_comments(statements[0])
            if not cls._FOREIGN_KEYS_PRAGMA_RE.match(normalized):
                break
            pre_transaction.append(statements.pop(0))

        while statements:
            normalized = cls._strip_sql_comments(statements[-1])
            if not cls._FOREIGN_KEYS_PRAGMA_RE.match(normalized):
                break
            post_transaction.insert(0, statements.pop())

        # Preserve shipped SQL bytes/checksums while taking ownership of their
        # transaction. Any remaining transaction control is denied by SQLite.
        if (
            len(statements) >= 2
            and cls._BEGIN_TRANSACTION_RE.match(cls._strip_sql_comments(statements[0]))
            and cls._END_TRANSACTION_RE.match(cls._strip_sql_comments(statements[-1]))
        ):
            statements = statements[1:-1]

        return pre_transaction, statements, post_transaction

    @staticmethod
    def _authorize_migration_statement(
        action: int,
        name: Optional[str],
        value: Optional[str],
        _database: Optional[str],
        _trigger: Optional[str],
    ) -> int:
        """Let SQLite enforce ownership regardless of SQL comments or spelling."""
        if action in (sqlite3.SQLITE_TRANSACTION, sqlite3.SQLITE_SAVEPOINT):
            return sqlite3.SQLITE_DENY
        if (
            action == sqlite3.SQLITE_PRAGMA
            and name
            and name.lower() == "foreign_keys"
            and value is not None
        ):
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def _execute_migration_statements(
        self,
        conn: sqlite3.Connection,
        migration: Migration,
        direction: str,
        statements: list[str],
    ) -> None:
        """Execute complete statements, skipping already-present idempotent columns."""
        for statement in statements:
            executable_statement = self._strip_sql_comments(statement)
            if not executable_statement:
                continue
            if direction == "up" and migration.idempotent:
                match = self._ADD_COLUMN_RE.match(executable_statement)
                if match:
                    table = match.group("table")
                    column = match.group("column")
                    if self._sqlite_column_exists(conn, table, column):
                        logger.info(
                            "Skipping duplicate column {}.{} for migration {}",
                            table,
                            column,
                            migration.name,
                        )
                        continue
            conn.execute(statement)

    @staticmethod
    def _extract_version_from_sql(filepath: Path, sql: str) -> int:
        match = re.match(r"(\d+)", filepath.stem)
        if match:
            return int(match.group(1))

        for line in sql.splitlines():
            stripped = line.strip()
            if stripped.lower().startswith("-- version:"):
                try:
                    return int(stripped.split(":", 1)[1].strip())
                except ValueError:
                    break

        raise ValueError(f"Unable to determine migration version for {filepath.name}")

    @staticmethod
    def _extract_name_from_sql(filepath: Path) -> str:
        match = re.match(r"\d+_(.+)", filepath.stem)
        if match:
            return match.group(1)
        return filepath.stem

    @staticmethod
    def _extract_description_from_sql(sql: str) -> str:
        for line in sql.splitlines():
            stripped = line.strip()
            if stripped.lower().startswith("-- description:"):
                return stripped.split(":", 1)[1].strip()
        return ""

    @staticmethod
    def _extract_idempotent_from_sql(sql: str) -> bool:
        for line in sql.splitlines():
            stripped = line.strip()
            if not stripped.lower().startswith("-- idempotent:"):
                continue

            value = stripped.split(":", 1)[1].strip().lower()
            if value in {"true", "1", "yes", "on"}:
                return True
            if value in {"false", "0", "no", "off"}:
                return False
            raise ValueError(f"Invalid SQL migration idempotent metadata: {value}")

        return False

    def _load_sql_migration(self, filepath: Path) -> Optional[Migration]:
        try:
            sql_text = filepath.read_text(encoding="utf-8")
        except OSError as exc:
            raise MigrationError(
                f"Unable to read migration file: {filepath.name}"
            ) from exc

        executable_sql = self._strip_sql_comments(sql_text)
        if not executable_sql:
            logger.debug(f"Skipping SQL migration with no executable statements: {filepath.name}")
            return None

        version = self._extract_version_from_sql(filepath, sql_text)
        name = self._extract_name_from_sql(filepath)
        description = self._extract_description_from_sql(sql_text)
        idempotent = self._extract_idempotent_from_sql(sql_text)

        return Migration(
            version=version,
            name=name,
            up_sql=sql_text,
            down_sql=None,
            description=description,
            idempotent=idempotent,
        )

    def create_backup(self, description: str = "") -> str:
        """Reserve a unique snapshot and record its source before returning it."""
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        source_name = re.sub(r"[^a-zA-Z0-9_-]", "_", Path(self.db_path).name)[:40]
        safe_desc = re.sub(r"[^a-zA-Z0-9_-]", "", description)[:50]
        try:
            with self._get_connection() as source, ExitStack() as cleanup:
                source.execute("BEGIN")
                version = self._read_current_version(source)
                prefix = f"backup_{source_name}_v{version}_{timestamp}_{safe_desc}_"
                Path(self.backup_dir).mkdir(parents=True, exist_ok=True)
                fd, backup_path = tempfile.mkstemp(prefix=prefix, suffix=".db", dir=self.backup_dir)
                cleanup.callback(Path(backup_path).unlink, missing_ok=True)
                os.close(fd)
                # SQLite's online backup API includes committed WAL data.
                with closing(sqlite3.connect(backup_path)) as target:
                    source.backup(target)
                metadata = {
                    "original_path": self.db_path,
                    "backup_path": backup_path,
                    "timestamp": timestamp,
                    "version": version,
                    "description": description,
                    "size": os.path.getsize(backup_path),
                }
                sidecar = Path(backup_path + ".json")
                with sidecar.open("x", encoding="utf-8") as f:
                    cleanup.callback(sidecar.unlink, missing_ok=True)
                    json.dump(metadata, f, indent=2)
                cleanup.pop_all()
        except (sqlite3.Error, OSError) as exc:
            raise MigrationError(f"Failed to create SQLite backup: {exc}") from exc

        logger.info("Created backup: {}", backup_path)
        return backup_path

    def execute_migration(self, migration: Migration, direction: str = "up") -> float:
        """Execute a single migration"""
        sql = migration.up_sql if direction == "up" else migration.down_sql
        if direction == "down":
            if sql is None or not str(sql).strip():
                raise MigrationError(
                    f"Migration {migration.name} (v{migration.version}) does not define down_sql; downgrade is not supported."
                )
        if sql is None:
            raise MigrationError(
                f"Migration {migration.name} (v{migration.version}) does not define executable SQL."
            )
        start_time = datetime.now(timezone.utc)
        post_transaction: list[str] = []

        check_migration_lock_ownership()
        with self._get_connection() as conn:
            try:
                conn.execute(self._MIGRATION_TABLE_SQL)
                pre_transaction, statements, post_transaction = self._prepare_migration_statements(sql)

                for statement in pre_transaction:
                    conn.execute(statement)

                with conn:
                    conn.execute("BEGIN IMMEDIATE")

                    if direction == "up":
                        # Clean up any prior failed attempt for this version so retries work
                        conn.execute(
                            "DELETE FROM schema_migrations WHERE version = ? AND success = 0",
                            (migration.version,),
                        )

                    conn.set_authorizer(self._authorize_migration_statement)
                    try:
                        self._execute_migration_statements(conn, migration, direction, statements)
                    finally:
                        conn.set_authorizer(None)

                    execution_time = (datetime.now(timezone.utc) - start_time).total_seconds()

                    # Record successful migration
                    if direction == "up":
                        conn.execute("""
                            INSERT INTO schema_migrations
                            (version, name, checksum, applied_at, execution_time, success)
                            VALUES (?, ?, ?, ?, ?, 1)
                        """, (
                            migration.version,
                            migration.name,
                            migration.checksum,
                            datetime.now(timezone.utc).isoformat(sep=" "),
                            execution_time
                        ))
                    else:
                        # Remove migration record on rollback
                        conn.execute("""
                            DELETE FROM schema_migrations WHERE version = ?
                        """, (migration.version,))

                    # Update schema_version table if it exists (for compatibility with MediaDB)
                    if self._sqlite_table_exists(conn, "schema_version"):
                        if direction == "up":
                            conn.execute("UPDATE schema_version SET version = ? WHERE 1=1", (migration.version,))
                        else:
                            # On downgrade, set to previous version
                            conn.execute("UPDATE schema_version SET version = ? WHERE 1=1", (migration.version - 1,))

                    check_migration_lock_ownership()

                for statement in post_transaction:
                    try:
                        conn.execute(statement)
                    except sqlite3.Error as pragma_err:
                        logger.bind(
                            migration_name=migration.name,
                            migration_version=migration.version,
                            direction=direction,
                            phase="after_success",
                        ).opt(exception=pragma_err).warning(
                            "Failed to restore migration connection PRAGMA after success",
                        )

                logger.info(
                    f"Executed migration {migration.name} ({direction}) "
                    f"in {execution_time:.2f}s"
                )

                return execution_time

            except Exception as e:
                for statement in post_transaction:
                    try:
                        conn.execute(statement)
                    except sqlite3.Error as pragma_err:
                        logger.bind(
                            migration_name=migration.name,
                            migration_version=migration.version,
                            direction=direction,
                            phase="after_error",
                        ).opt(exception=pragma_err).warning(
                            "Failed to restore migration connection PRAGMA after error",
                        )

                # Record failed migration
                if isinstance(e, LockAcquisitionError):
                    # A successor may already be recording the same version.
                    raise
                if direction == "up":
                    try:
                        with conn:
                            check_migration_lock_ownership()
                            conn.execute("""
                                INSERT INTO schema_migrations
                                (version, name, checksum, applied_at, execution_time,
                                 success, error_message)
                                VALUES (?, ?, ?, ?, ?, 0, ?)
                                ON CONFLICT(version) DO UPDATE SET
                                    name = excluded.name, checksum = excluded.checksum,
                                    applied_at = excluded.applied_at, execution_time = excluded.execution_time,
                                    error_message = excluded.error_message
                                WHERE schema_migrations.success = 0
                            """, (
                                migration.version,
                                migration.name,
                                migration.checksum,
                                datetime.now(timezone.utc).isoformat(sep=" "),
                                (datetime.now(timezone.utc) - start_time).total_seconds(),
                                str(e)
                            ))
                            check_migration_lock_ownership()
                    except Exception as log_err:
                        logger.debug(f"Failed to log migration failure: migration={migration.name}, error={log_err}")

                raise MigrationError(
                    f"Migration {migration.name} ({direction}) failed: {e}"
                ) from e

    def migrate_to_version(
        self,
        target_version: Optional[int] = None,
        create_backup: bool = True,
        *,
        complete_media_schema: bool = False,
    ) -> dict[str, Any]:
        """Migrate to a version and optionally run Media's current-schema startup checks."""
        redis_url = redis_url_env()
        lock_dir = str(Path(self.db_path).parent)

        with acquire_migration_lock(
            lock_dir=lock_dir,
            lock_name="db_migration",
            redis_url=redis_url,
            timeout=60,
            allow_file_fallback_on_redis_error=self._allow_redis_file_lock_fallback(),
        ):
            result = self._migrate_to_version_locked(target_version, create_backup)
            if complete_media_schema and self._packaged_media and result.get("previous_version") != 0:
                from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase

                if result["current_version"] == MediaDatabase._CURRENT_SCHEMA_VERSION:
                    self._ensure_native_media_schema()
            return result

    def _migrate_to_version_locked(
        self,
        target_version: Optional[int] = None,
        create_backup: bool = True,
    ) -> dict[str, Any]:
        """Inner migration logic, called while holding the distributed lock."""
        current_version = self.get_current_version(validate_catalog=True)
        migrations = self.load_migrations()
        available_versions = [migration.version for migration in migrations]

        if target_version is None:
            # Migrate to latest
            target_version = migrations[-1].version if migrations else 0

        if self._packaged_media and current_version == 0 and target_version > 0:
            return self._bootstrap_media(target_version, create_backup)

        logger.info(
            f"Migrating from version {current_version} to {target_version}"
        )

        # Determine migrations to apply
        if target_version > current_version:
            # Upgrade
            to_apply = [
                m for m in migrations
                if current_version < m.version <= target_version
            ]
            direction = "up"
        elif target_version < current_version:
            # Downgrade
            to_apply = [
                m for m in reversed(migrations)
                if target_version < m.version <= current_version
            ]
            direction = "down"
        else:
            # Already at target version
            return {
                "status": "no_change",
                "current_version": current_version,
                "target_version": target_version,
                "migrations_applied": []
            }

        self._validate_migration_plan(
            current_version=current_version,
            target_version=target_version,
            available_versions=available_versions,
            direction=direction,
            to_apply=to_apply,
        )

        if not to_apply:
            return {
                "status": "no_migrations",
                "current_version": current_version,
                "target_version": target_version,
                "migrations_applied": [],
                "migrations_dir": self.migrations_dir,
                "available_versions": available_versions,
                "missing_versions": [],
            }

        # Create backup before migration
        backup_path = None
        if create_backup:
            backup_path = self.create_backup(
                f"before_migration_to_v{target_version}"
            )

        # Apply migrations
        applied = []
        total_time = 0.0

        try:
            for migration in to_apply:
                execution_time = self.execute_migration(migration, direction)
                applied.append({
                    "version": migration.version,
                    "name": migration.name,
                    "direction": direction,
                    "execution_time": execution_time
                })
                total_time += execution_time

            new_version = self.get_current_version()

            return {
                "status": "success",
                "previous_version": current_version,
                "current_version": new_version,
                "target_version": target_version,
                "migrations_applied": applied,
                "total_execution_time": total_time,
                "backup_path": backup_path
            }

        except Exception as e:
            logger.error(f"Migration failed: {e}")

            # Attempt rollback to original version
            if backup_path and create_backup:
                logger.info(f"Migration failed. Backup available at: {backup_path}")

            raise MigrationError(f"Migration failed: {e}") from e

    @staticmethod
    def _get_missing_versions(
        start_version: int,
        end_version: int,
        available_versions: list[int],
    ) -> list[int]:
        available_set = set(available_versions)
        return [
            version
            for version in range(start_version, end_version + 1)
            if version not in available_set
        ]

    def _validate_media_source(self, conn: sqlite3.Connection, current_version: int) -> None:
        """Recognize an empty file or a versioned Media database before upgrades."""
        from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
        from tldw_Server_API.app.core.DB_Management.media_db.schema.backends.sqlite_helpers import (
            MIN_SUPPORTED_SQLITE_MEDIA_DB_MIGRATION_VERSION,
        )

        if current_version == 0:
            existing = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE name NOT GLOB 'sqlite_*' "
                "AND name NOT IN ('schema_version', 'schema_migrations') LIMIT 1"
            ).fetchone()
            if existing:
                raise MigrationError("Cannot initialize a non-empty, unversioned file as a Media database.")
            return
        if not self._sqlite_table_exists(conn, "Media") or not self._sqlite_table_exists(conn, "schema_version"):
            raise MigrationError("The packaged migrations require a versioned Media database.")
        # A successful migration ledger can predate or diverge from the native schema version.
        native = conn.execute("SELECT version FROM schema_version LIMIT 1").fetchone()
        native_version = native[0] if native else None
        for version in (current_version, native_version):
            if not isinstance(version, int):
                raise MigrationError(f"Invalid Media schema version: {version!r}")
            if version > MediaDatabase._CURRENT_SCHEMA_VERSION:
                raise MigrationError(
                    f"Media database version {version} is newer than supported ({MediaDatabase._CURRENT_SCHEMA_VERSION})."
                )
            if version < MIN_SUPPORTED_SQLITE_MEDIA_DB_MIGRATION_VERSION:
                raise MigrationError(
                    f"Unsupported legacy Media schema version {version}. "
                    "See Docs/Database_Migrations.md for recovery."
                )
        if native_version != current_version:
            raise MigrationError(
                f"Media database version mismatch: schema_migrations is at version {current_version}, "
                f"while schema_version is at version {native_version}."
            )

    def _bootstrap_media(self, target_version: int, create_backup: bool) -> dict[str, Any]:
        """Create the current schema through the same file-backed SQLite owner as startup."""
        from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase

        current = MediaDatabase._CURRENT_SCHEMA_VERSION
        if target_version != current:
            raise MigrationError(f"A fresh Media database can only be initialized at the current version ({current}).")
        backup_path = self.create_backup(f"before_initialization_to_v{current}") if create_backup else None
        start = datetime.now(timezone.utc)
        self._ensure_native_media_schema()
        return {
            "status": "success",
            "previous_version": 0,
            "current_version": current,
            "target_version": target_version,
            "migrations_applied": [],
            "total_execution_time": (datetime.now(timezone.utc) - start).total_seconds(),
            "backup_path": backup_path,
        }

    def _ensure_native_media_schema(self) -> None:
        """Apply the current SQLite runtime schema, including the post-migration structures."""
        from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
        from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
        from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
        from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase

        backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=self.db_path))
        try:
            MediaDatabase(self.db_path, client_id="sqlite-migrator", backend=backend)
        except DatabaseError as exc:
            raise MigrationError(f"Media database initialization failed: {exc}") from exc
        finally:
            backend.get_pool().close_all()

    def _validate_migration_plan(
        self,
        *,
        current_version: int,
        target_version: int,
        available_versions: list[int],
        direction: str,
        to_apply: list[Migration],
    ) -> None:
        if direction == "up":
            missing_versions = self._get_missing_versions(
                current_version + 1,
                target_version,
                available_versions,
            )
        else:
            missing_versions = self._get_missing_versions(
                target_version + 1,
                current_version,
                available_versions,
            )

        if missing_versions:
            raise MigrationError(f"Missing migration versions: {missing_versions}")

        if direction == "down":
            missing_down_sql = [
                migration.version
                for migration in to_apply
                if migration.down_sql is None or not str(migration.down_sql).strip()
            ]
            if missing_down_sql:
                raise MigrationError(
                    "Cannot downgrade; missing down_sql for migration versions: "
                    f"{missing_down_sql}"
                )

    def rollback_to_backup(self, backup_path: str):
        """Restore a snapshot whose sidecar identifies this database as its source."""
        backup_path_resolved = self._validate_backup_path(backup_path)
        backup_path_str = str(backup_path_resolved)
        sidecar = Path(backup_path_str + ".json")
        try:
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            original = metadata["original_path"]
            if not isinstance(original, str) or not Path(original).is_absolute():
                raise ValueError("original_path must be an absolute path")
            # The writer already stored the canonical source. Resolving that old
            # path again would reinterpret a symlink created after the backup.
            if Path(original) != Path(self.db_path):
                raise MigrationError("Backup belongs to a different source database.")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise MigrationError(f"Cannot verify backup source from {sidecar.name}: {exc}") from exc

        # Create a safety backup of current state
        safety_backup = self.create_backup("before_rollback")

        try:
            # Restore via SQLite backup API to avoid unsafe raw file replacement.
            restore_sqlite_database_file(
                source_db_path=backup_path_str,
                target_db_path=self.db_path,
                lock_timeout_seconds=0.5,
            )
            logger.info(f"Rolled back to backup: {backup_path}")

            return {
                "status": "success",
                "restored_from": backup_path,
                "safety_backup": safety_backup
            }

        except sqlite3.Error as exc:
            if _sqlite_error_is_busy(exc):
                raise MigrationError(
                    "Rollback failed: target database is busy/locked; stop active clients and retry"
                ) from exc
            raise MigrationError(f"Rollback failed: {exc}") from exc
        except Exception as e:
            raise MigrationError(f"Rollback failed: {e}") from e

    def verify_migrations(self) -> list[dict[str, Any]]:
        """Verify integrity of applied migrations"""
        issues = []
        applied = self.get_applied_migrations()
        available = {m.version: m for m in self.load_migrations()}
        applied_versions = {migration_record["version"] for migration_record in applied}

        if available:
            available_versions = sorted(available)
            expected_versions = range(available_versions[0], available_versions[-1] + 1)
            missing_versions = [
                version
                for version in expected_versions
                if version not in available and version not in applied_versions
            ]

            for version in missing_versions:
                issues.append(
                    {
                        "version": version,
                        "issue": "migration_version_gap",
                        "message": (
                            f"Migration file for version {version} "
                            "is missing from the available set"
                        ),
                    }
                )

        for migration_record in applied:
            version = migration_record["version"]

            if version not in available:
                issues.append(
                    {
                        "version": version,
                        "issue": "migration_file_missing",
                        "message": f"Migration file for version {version} not found",
                    }
                )
                continue

            migration = available[version]
            if migration.checksum != migration_record["checksum"]:
                issues.append(
                    {
                        "version": version,
                        "issue": "checksum_mismatch",
                        "message": f"Checksum mismatch for migration {version}",
                        "expected": migration.checksum,
                        "actual": migration_record["checksum"],
                    }
                )

        return issues


# Convenience functions
def get_migrator(db_path: str) -> DatabaseMigrator:
    """Get a configured migrator instance"""
    return DatabaseMigrator(db_path)


def migrate_database(
    db_path: str,
    target_version: Optional[int] = None,
    create_backup: bool = True
) -> dict[str, Any]:
    """Migrate database to target version"""
    migrator = get_migrator(db_path)
    return migrator.migrate_to_version(target_version, create_backup)


__all__ = [
    'Migration',
    'MigrationError',
    'DatabaseMigrator',
    'get_migrator',
    'migrate_database'
]
