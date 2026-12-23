"""
Database migration system for handling schema changes safely.

This module provides a simple migration framework to handle database schema changes
without losing data or causing runtime detection issues.
"""

import sqlite3
from bisect import bisect_right
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from loguru import logger

from tldw_Server_API.app.core.Infrastructure.distributed_lock import check_migration_lock_ownership


class Migration:
    """Represents a single database migration."""

    def __init__(
        self, version: int, name: str, up: Callable, down: Optional[Callable] = None, *, foreign_keys_off: bool = False
    ):
        """
        Initialize a migration.

        Args:
            version: Migration version number
            name: Descriptive name for the migration
            up: Function to apply the migration
            down: Optional function to rollback the migration
            foreign_keys_off: Disable enforcement before starting a forward table rebuild
        """
        self.version = version
        self.name = name
        self.up = up
        self.down = down
        self.foreign_keys_off = foreign_keys_off

    def apply(self, conn: sqlite3.Connection) -> None:
        """Apply this migration."""
        logger.info(f"Applying migration {self.version}: {self.name}")
        self.up(conn)

    def rollback(self, conn: sqlite3.Connection) -> None:
        """Rollback this migration."""
        if self.down:
            logger.info(f"Rolling back migration {self.version}: {self.name}")
            self.down(conn)
        else:
            raise ValueError(f"No rollback defined for migration {self.version}: {self.name}")


def _keep_step_transaction(
    action: int, argument: str | None, _other: str | None, _schema: str | None, _source: str | None
) -> int:
    """Keep legacy callback commits inside the manager's transaction, including executescript's implicit commit."""
    if action == sqlite3.SQLITE_TRANSACTION:
        return sqlite3.SQLITE_IGNORE if argument == "COMMIT" else sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def _run_callback(conn: sqlite3.Connection, callback: Callable[[sqlite3.Connection], None]) -> None:
    """The manager owns this connection and its transaction. Standalone callbacks retain normal SQLite behavior."""
    conn.set_authorizer(_keep_step_transaction)
    try:
        callback(conn)
        if not conn.in_transaction:
            raise RuntimeError("Migration callback ended its owning transaction")
    finally:
        conn.set_authorizer(None)


@contextmanager
def migration_foreign_keys(conn: sqlite3.Connection, *, disable: bool) -> Iterator[None]:
    """Suspend FK enforcement for a rebuild and restore the original mode after the transaction."""
    enabled = disable and conn.execute("PRAGMA foreign_keys").fetchone()[0]
    if enabled:
        if conn.in_transaction:
            raise RuntimeError("SQLite table rebuild requires foreign keys disabled before the transaction")
        conn.execute("PRAGMA foreign_keys = OFF")
    try:
        yield
    finally:
        if enabled:
            conn.execute("PRAGMA foreign_keys = ON")


def _recorded_version(conn: sqlite3.Connection) -> int:
    return int(conn.execute("SELECT COALESCE(MAX(version), 0) FROM schema_migrations").fetchone()[0])


def _verify_ownership(check: Optional[Callable[[], None]]) -> None:
    if check is None:
        check_migration_lock_ownership()
    else:
        check()


class MigrationManager:
    """Manages database migrations."""

    def __init__(self, db_path: Path):
        """
        Initialize migration manager.

        Args:
            db_path: Path to the database file
        """
        self.db_path = db_path
        self.migrations: list[Migration] = []
        self._init_migration_table()

    def _init_migration_table(self) -> None:
        """Create migration tracking table if it doesn't exist."""
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    applied_at TIMESTAMP NOT NULL
                )
            """)
            conn.commit()

    def add_migration(self, migration: Migration) -> None:
        """Add a migration to the manager."""
        self.migrations.append(migration)
        # Keep migrations sorted by version
        self.migrations.sort(key=lambda m: m.version)

    def get_current_version(self) -> int:
        """Get the current schema version."""
        with closing(sqlite3.connect(self.db_path)) as conn:
            return _recorded_version(conn)

    def get_pending_migrations(self) -> list[Migration]:
        """Get list of migrations that haven't been applied yet."""
        current_version = self.get_current_version()
        return [m for m in self.migrations if m.version > current_version]

    def migrate(
        self,
        target_version: Optional[int] = None,
        *,
        check_ownership: Optional[Callable[[], None]] = None,
        concurrent_writers: bool = False,
    ) -> None:
        """
        Apply migrations up to target version.

        Args:
            target_version: Version to migrate to (None = latest)
            check_ownership: Verify the caller's lease before running or committing a step
            concurrent_writers: Retained for caller compatibility; versions are always rechecked under BEGIN IMMEDIATE.
        """
        _ = concurrent_writers
        current_version = self.get_current_version()

        if target_version is None:
            target_version = max([m.version for m in self.migrations]) if self.migrations else 0

        try:
            pending_versions = [m.version for m in self.migrations if m.version > current_version]
            logger.info(
                f"MigrationManager.migrate: start current={current_version}, target={target_version}, pending={pending_versions}"
            )
        except Exception as metrics_log_error:
            # Ensure instrumentation never breaks migrations
            logger.debug("Migration instrumentation logging failed", exc_info=metrics_log_error)

        if current_version >= target_version:
            logger.info(f"Database already at version {current_version}, no migrations needed")
            return

        steps = [migration for migration in self.migrations if migration.version <= target_version]
        versions = [migration.version for migration in steps]
        with closing(sqlite3.connect(self.db_path)) as conn:
            while (index := bisect_right(versions, current_version)) < len(steps):
                migration = steps[index]
                with migration_foreign_keys(conn, disable=migration.foreign_keys_off):
                    try:
                        # Begin transaction for each migration
                        logger.info(f"MigrationManager.migrate: BEGIN v={migration.version} name='{migration.name}'")
                        conn.execute("BEGIN IMMEDIATE")
                        _verify_ownership(check_ownership)
                        # A competing manager may have moved the ledger in either direction.
                        observed = _recorded_version(conn)
                        if observed != current_version:
                            conn.rollback()
                            current_version = observed
                            continue

                        # Apply migration
                        _run_callback(conn, migration.apply)

                        # Record migration
                        # Preserve the legacy space-separated, offset-free UTC SQLite value.
                        applied_at = datetime.now(timezone.utc).replace(tzinfo=None).isoformat(sep=" ")
                        conn.execute("""
                            INSERT INTO schema_migrations (version, name, applied_at)
                            VALUES (?, ?, ?)
                        """, (migration.version, migration.name, applied_at))
                        if not conn.execute(
                            "SELECT 1 FROM schema_migrations WHERE version = ? AND name = ?",
                            (migration.version, migration.name),
                        ).fetchone():
                            raise RuntimeError(f"Failed to record migration {migration.version}")

                        # Commit transaction
                        _verify_ownership(check_ownership)
                        conn.commit()
                        current_version = migration.version
                        logger.info(f"MigrationManager.migrate: COMMIT v={migration.version} ok")

                    except BaseException as e:
                        # Rollback on error
                        conn.rollback()
                        logger.error(
                            f"MigrationManager.migrate: ROLLBACK v={migration.version} name='{migration.name}' error={e}"
                        )
                        raise

        logger.info(f"MigrationManager.migrate: done target={target_version}")

    def rollback(self, target_version: int = 0, *, check_ownership: Optional[Callable[[], None]] = None) -> None:
        """
        Rollback migrations to target version.

        Args:
            target_version: Version to rollback to (0 = initial state)
            check_ownership: Verify the caller's lease before running or committing the rollback
        """
        if target_version < 0:
            raise ValueError("Rollback target must be zero or greater")
        if self.get_current_version() <= target_version:
            return
        by_version = {migration.version: migration for migration in self.migrations}
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            _verify_ownership(check_ownership)
            applied = conn.execute(
                "SELECT version, name FROM schema_migrations WHERE version > ? ORDER BY version DESC", (target_version,)
            ).fetchall()
            # Preflight the persisted history and hold its write lock through the final commit.
            for version, name in applied:
                if version not in by_version or by_version[version].down is None:
                    raise ValueError(f"No rollback defined for migration {version}: {name}")
            for version, _ in applied:
                _run_callback(conn, by_version[version].rollback)
                conn.execute("DELETE FROM schema_migrations WHERE version = ?", (version,))
                if conn.execute("SELECT 1 FROM schema_migrations WHERE version = ?", (version,)).fetchone():
                    raise RuntimeError(f"Failed to remove migration marker {version}")
            _verify_ownership(check_ownership)

        logger.info(f"Database rolled back to version {target_version}")


# ============= Evaluation Database Migrations =============

def create_evaluations_migrations(db_path: Optional[Path] = None) -> MigrationManager:
    """Create migrations for the evaluations database.

    Args:
        db_path: Optional path to database (uses default if not provided)
    """
    if db_path is None:
        db_path = Path("Databases/evaluations.db")

    def migration_001_initial_schema(conn: sqlite3.Connection):
        """Create initial evaluation tables."""
        # Create internal_evaluations table (separate from OpenAI evaluations)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS internal_evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                evaluation_id TEXT UNIQUE NOT NULL,
                evaluation_type TEXT NOT NULL,
                created_at TIMESTAMP NOT NULL,
                input_data TEXT NOT NULL,
                results TEXT NOT NULL,
                metadata TEXT
            )
        """)

        # Create indexes
        conn.execute("CREATE INDEX IF NOT EXISTS idx_type ON internal_evaluations(evaluation_type)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_created ON internal_evaluations(created_at)")

        # Create metrics table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS evaluation_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                evaluation_id TEXT NOT NULL,
                metric_name TEXT NOT NULL,
                score REAL NOT NULL,
                created_at TIMESTAMP NOT NULL,
                FOREIGN KEY (evaluation_id) REFERENCES internal_evaluations(evaluation_id)
            )
        """)

        # Create indexes for metrics table
        conn.execute("CREATE INDEX IF NOT EXISTS idx_eval_id ON evaluation_metrics(evaluation_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_metric ON evaluation_metrics(metric_name)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_metric_created ON evaluation_metrics(created_at)")

    def migration_002_add_user_support(conn: sqlite3.Connection):
        """Add user_id column for multi-user support."""
        # Check if column already exists
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(internal_evaluations)")
        columns = [col[1] for col in cursor.fetchall()]

        if 'user_id' not in columns:
            conn.execute("ALTER TABLE internal_evaluations ADD COLUMN user_id TEXT")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_user_id ON internal_evaluations(user_id)")

    def migration_003_add_status_tracking(conn: sqlite3.Connection):
        """Add status and error tracking columns."""
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(internal_evaluations)")
        columns = [col[1] for col in cursor.fetchall()]

        if 'status' not in columns:
            conn.execute("ALTER TABLE internal_evaluations ADD COLUMN status TEXT DEFAULT 'completed'")

        if 'error_message' not in columns:
            conn.execute("ALTER TABLE internal_evaluations ADD COLUMN error_message TEXT")

        if 'completed_at' not in columns:
            conn.execute("ALTER TABLE internal_evaluations ADD COLUMN completed_at TIMESTAMP")

        # Add index for status
        conn.execute("CREATE INDEX IF NOT EXISTS idx_status ON internal_evaluations(status)")

    def migration_004_add_embeddings_config(conn: sqlite3.Connection):
        """Add embeddings configuration to evaluations."""
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(internal_evaluations)")
        columns = [col[1] for col in cursor.fetchall()]

        if 'embedding_provider' not in columns:
            conn.execute("ALTER TABLE internal_evaluations ADD COLUMN embedding_provider TEXT")

        if 'embedding_model' not in columns:
            conn.execute("ALTER TABLE internal_evaluations ADD COLUMN embedding_model TEXT")

    # Create manager and add migrations
    manager = MigrationManager(db_path)

    manager.add_migration(Migration(
        1, "initial_schema",
        migration_001_initial_schema
    ))

    manager.add_migration(Migration(
        2, "add_user_support",
        migration_002_add_user_support
    ))

    manager.add_migration(Migration(
        3, "add_status_tracking",
        migration_003_add_status_tracking
    ))

    manager.add_migration(Migration(
        4, "add_embeddings_config",
        migration_004_add_embeddings_config
    ))

    return manager


def migrate_evaluations_database(db_path: Optional[Path] = None) -> None:
    """
    Apply all pending migrations to the evaluations database.

    Args:
        db_path: Optional path to database (uses default if not provided)
    """
    if db_path is None:
        db_path = Path("Databases/evaluations.db")
    else:
        try:
            if not isinstance(db_path, Path):
                db_path = Path(db_path)
        except Exception as exc:
            raise RuntimeError(f"Invalid evaluations database path: {db_path}") from exc

    # Ensure directory exists
    db_path.parent.mkdir(parents=True, exist_ok=True)

    manager = create_evaluations_migrations(db_path)

    # Benchmark requests can initialize the same per-user database concurrently.
    manager.migrate(concurrent_writers=True)

    logger.info(f"Evaluations database at version {manager.get_current_version()}")


if __name__ == "__main__":
    # Example usage
    migrate_evaluations_database()
