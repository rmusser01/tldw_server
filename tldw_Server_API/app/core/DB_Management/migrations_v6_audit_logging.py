"""
Database migration v6: Audit Logging Enhancement

Adds comprehensive audit logging tables and indexes for security monitoring
and compliance tracking in the Evaluations module.

Note on migration tracking: this module records progress in a `migrations`
table for its own bookkeeping, while the general SQLite migrator in
db_migration.py uses `schema_migrations`. Keeping both is intentional to avoid
surprising downgrades where environments don’t load the unified migrator.
If you prefer a single registry, adapt this module to upsert into
`schema_migrations` instead, but coordinate with existing backups/testing.
"""

import sqlite3
from contextlib import closing

from loguru import logger

_AUDIT_INDEXES = {
    "idx_audit_timestamp": "timestamp",
    "idx_audit_event_type": "event_type",
    "idx_audit_user_id": "user_id",
    "idx_audit_severity": "severity",
    "idx_audit_outcome": "outcome",
    "idx_audit_ip": "ip_address",
    "idx_audit_resource": "resource_type, resource_id",
    "idx_audit_endpoint": "endpoint",
    "idx_audit_session": "session_id",
    "idx_audit_user_time": "user_id, timestamp",
    "idx_audit_security": "severity, event_type, timestamp",
}


def _apply_schema(conn: sqlite3.Connection) -> None:
    """Create missing audit objects while retaining existing history and configuration."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS migrations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            version INTEGER UNIQUE NOT NULL,
            description TEXT NOT NULL,
            applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            checksum TEXT
        )
    """)
    # Create audit_events table with comprehensive structure
    conn.execute("""
        CREATE TABLE IF NOT EXISTS audit_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id TEXT UNIQUE NOT NULL,
            timestamp TIMESTAMP NOT NULL,
            event_type TEXT NOT NULL,
            severity TEXT NOT NULL,
            user_id TEXT,
            session_id TEXT,
            ip_address TEXT,
            user_agent TEXT,
            endpoint TEXT,
            method TEXT,
            resource_id TEXT,
            resource_type TEXT,
            action TEXT NOT NULL,
            outcome TEXT NOT NULL,
            details TEXT,
            metadata TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    for name, columns in _AUDIT_INDEXES.items():
        conn.execute(f"CREATE INDEX IF NOT EXISTS {name} ON audit_events({columns})")

    # Create audit configuration table for retention policies
    conn.execute("""
        CREATE TABLE IF NOT EXISTS audit_configuration (
            id INTEGER PRIMARY KEY,
            retention_days INTEGER DEFAULT 90,
            log_level TEXT DEFAULT 'INFO',
            enable_real_time_alerts BOOLEAN DEFAULT 1,
            max_events_per_user_per_hour INTEGER DEFAULT 1000,
            suspicious_ip_threshold INTEGER DEFAULT 100,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Insert default configuration
    conn.execute("""
        INSERT INTO audit_configuration (
            retention_days, log_level, enable_real_time_alerts,
            max_events_per_user_per_hour, suspicious_ip_threshold
        ) SELECT 90, 'INFO', 1, 1000, 100
        WHERE NOT EXISTS (SELECT 1 FROM audit_configuration)
    """)

    # Create audit statistics view for reporting
    conn.execute("""
        CREATE VIEW IF NOT EXISTS audit_statistics AS
        SELECT
            DATE(timestamp) as audit_date,
            event_type,
            severity,
            outcome,
            COUNT(*) as event_count,
            COUNT(DISTINCT user_id) as unique_users,
            COUNT(DISTINCT ip_address) as unique_ips
        FROM audit_events
        GROUP BY DATE(timestamp), event_type, severity, outcome
    """)

    # Create security alerts view for high-priority events
    conn.execute("""
        CREATE VIEW IF NOT EXISTS security_alerts AS
        SELECT
            event_id,
            timestamp,
            event_type,
            severity,
            user_id,
            ip_address,
            action,
            details,
            CASE
                WHEN severity = 'critical' THEN 1
                WHEN severity = 'high' THEN 2
                WHEN severity = 'medium' THEN 3
                ELSE 4
            END as priority
        FROM audit_events
        WHERE severity IN ('critical', 'high')
        ORDER BY priority, timestamp DESC
    """)

    # Add audit logging trigger for user_rate_limits table changes
    conn.execute("""
        CREATE TRIGGER IF NOT EXISTS audit_rate_limit_changes
        AFTER UPDATE ON user_rate_limits
        BEGIN
            INSERT INTO audit_events (
                event_id, timestamp, event_type, severity,
                user_id, action, outcome, resource_type, resource_id,
                details
            ) VALUES (
                lower(hex(randomblob(16))),
                datetime('now'),
                'config.tier_upgrade',
                'medium',
                NEW.user_id,
                'User tier updated from ' || OLD.tier || ' to ' || NEW.tier,
                'success',
                'user_tier',
                NEW.user_id,
                json_object(
                    'old_tier', OLD.tier,
                    'new_tier', NEW.tier,
                    'old_daily_limit', OLD.evaluations_per_day,
                    'new_daily_limit', NEW.evaluations_per_day
                )
            );
        END
    """)

    # Create audit retention cleanup function (will be called by scheduled job)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS audit_cleanup_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            cleanup_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            records_deleted INTEGER,
            retention_days INTEGER
        )
    """)

    # Update database version tracking
    conn.execute("""
        INSERT INTO migrations (
            version, description, applied_at, checksum
        ) SELECT
            6,
            'Audit logging system with comprehensive security monitoring',
            datetime('now'),
            'audit_logging_v6_' || hex(randomblob(8))
        WHERE NOT EXISTS (SELECT 1 FROM migrations WHERE version = 6)
    """)


def _verify_schema(conn: sqlite3.Connection) -> None:
    """Check the audit schema and exercise a write without leaving a probe or trigger effects."""
    required = {
        ("table", "audit_events"), ("table", "audit_configuration"), ("table", "audit_cleanup_log"),
        ("view", "audit_statistics"), ("view", "security_alerts"), ("trigger", "audit_rate_limit_changes"),
    }
    existing = set(conn.execute("SELECT type, name FROM sqlite_master"))
    missing = required - existing
    if missing:
        raise ValueError(f"Missing audit objects: {sorted(missing)}")

    indexes = {row[1] for row in conn.execute("PRAGMA index_list(audit_events)")}
    if missing_indexes := _AUDIT_INDEXES.keys() - indexes:
        raise ValueError(f"Missing audit indexes: {sorted(missing_indexes)}")

    # SQLite defers resolution of view and trigger columns until they are used.
    conn.execute("SELECT * FROM audit_statistics LIMIT 0")
    conn.execute("SELECT * FROM security_alerts LIMIT 0")
    conn.execute("EXPLAIN UPDATE user_rate_limits SET tier = tier WHERE 0")

    conn.execute("SAVEPOINT audit_migration_probe")
    try:
        result = conn.execute("""
            INSERT INTO audit_events(event_id, timestamp, event_type, severity, action, outcome)
            VALUES ('test_' || hex(randomblob(16)), datetime('now'), 'test.migration_verify',
                    'low', 'Testing audit migration', 'success')
        """)
        if result.rowcount != 1:
            raise ValueError("Audit verification event was not inserted")
    finally:
        conn.execute("ROLLBACK TO audit_migration_probe")
        conn.execute("RELEASE audit_migration_probe")


def verify_audit_migration(db_path: str) -> bool:
    """Verify a committed audit installation without retaining any changes."""
    try:
        with closing(sqlite3.connect(db_path)) as conn, conn:
            conn.execute("BEGIN")
            _verify_schema(conn)
        return True
    except Exception as exc:
        logger.error("Audit migration verification failed: {}", exc)
        return False


def migrate_audit_logging(db_path: str) -> bool:
    """Apply and verify audit v6 atomically, including its migration record."""
    try:
        with closing(sqlite3.connect(db_path)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            _apply_schema(conn)
            _verify_schema(conn)
        logger.info("Audit logging migration v6 verified successfully")
        return True
    except Exception as exc:
        logger.error("Audit logging migration failed: {}", exc)
        return False


def apply_audit_logging_migration(db_path: str) -> bool:
    """Apply the verified v6 migration to an evaluations database."""
    return migrate_audit_logging(db_path)


def rollback_audit_logging_migration(db_path: str) -> bool:
    """
    Rollback audit logging migration.

    Args:
        db_path: Path to database file

    Returns:
        True if rollback successful
    """
    try:
        with closing(sqlite3.connect(db_path)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.cursor()

            logger.info("Rolling back audit logging migration v6...")

            # Drop audit-related tables and views
            audit_objects = [
                "DROP VIEW IF EXISTS security_alerts",
                "DROP VIEW IF EXISTS audit_statistics",
                "DROP TRIGGER IF EXISTS audit_rate_limit_changes",
                "DROP TABLE IF EXISTS audit_cleanup_log",
                "DROP TABLE IF EXISTS audit_configuration",
                "DROP TABLE IF EXISTS audit_events"
            ]

            for sql in audit_objects:
                cursor.execute(sql)

            # Remove migration record
            cursor.execute("DELETE FROM migrations WHERE version = 6")

            logger.info("Audit logging migration v6 rolled back successfully")
            return True

    except Exception as e:
        logger.error(f"Failed to rollback audit logging migration: {e}")
        return False
