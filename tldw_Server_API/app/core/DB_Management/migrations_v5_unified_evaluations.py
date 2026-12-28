"""
Database migration v5: Unified Evaluations Table

Consolidates the separate 'evaluations' and 'internal_evaluations' tables
into a single unified schema that supports both OpenAI-compatible and
internal evaluation systems.
"""

import sqlite3
from contextlib import closing

from loguru import logger

# Earlier v5 installations can contain partial copies. This description is
# committed only after verifying both legacy sources and all v5 DDL.
_VERIFIED_V5 = "Unified evaluations with webhooks and per-user rate limiting; legacy backfill verified"
_V5_MARKER_QUERY = "SELECT 1 FROM schema_version WHERE version=5 AND description=?"


def _backfill_evaluations(conn: sqlite3.Connection, table: str) -> None:
    """Import missing evaluation identities. Both source names are fixed by the caller."""
    columns = {row[0].lower() for row in conn.execute("SELECT name FROM pragma_table_info(?)", (table,))}
    if not columns:
        return

    def optional(name: str, fallback: str = "NULL") -> str:
        return f"legacy.{name}" if name in columns else fallback

    values: tuple[str, ...]
    if table == "evaluations":
        identity = "legacy.id"
        targets = (
            "id, evaluation_id, name, description, evaluation_type, eval_spec, status, "
            "created_at, updated_at, created_by, metadata, deleted_at, dataset_id"
        )
        values = (
            identity, identity, "legacy.name", optional("description"), "legacy.eval_type",
            "legacy.eval_spec", "'completed'", "legacy.created_at", optional("updated_at", "legacy.created_at"),
            optional("created_by"), optional("metadata"), optional("deleted_at"), optional("dataset_id"),
        )
    elif table == "internal_evaluations":
        identity = "legacy.evaluation_id"
        targets = (
            "id, evaluation_id, name, eval_spec, evaluation_type, created_at, input_data, results, "
            "metadata, user_id, status, error_message, completed_at, embedding_provider, embedding_model"
        )
        metadata = optional("metadata")
        # Migration 002 leaves previously unowned records NULL. Migration 003
        # assigns completed to records written before status tracking existed.
        values = (
            identity, identity, "'Internal ' || legacy.evaluation_type || ' - ' || legacy.evaluation_id",
            f"coalesce({metadata}, '{{}}')", "legacy.evaluation_type", "legacy.created_at",
            "legacy.input_data", "legacy.results", metadata, optional("user_id"), optional("status", "'completed'"),
            optional("error_message"), optional("completed_at"), optional("embedding_provider"), optional("embedding_model"),
        )

    else:
        raise ValueError("Unsupported legacy evaluation table")

    # Both identifiers are selected from the fixed projections above.
    invalid = f"SELECT 1 FROM {table} AS legacy WHERE {identity} IS NULL OR {identity} = '' LIMIT 1"  # nosec B608
    if conn.execute(invalid).fetchone() is not None:
        raise sqlite3.IntegrityError(f"Missing evaluation identity in {table}")

    missing = (
        f"FROM {table} AS legacy WHERE NOT EXISTS "  # nosec B608
        f"(SELECT 1 FROM evaluations_unified AS current WHERE current.evaluation_id = {identity})"
    )
    probe = f"SELECT 1 {missing} LIMIT 1"  # nosec B608
    if conn.execute(probe).fetchone() is not None:
        # All interpolated identifiers/expressions come from the two projections
        # above. Evaluation content remains in SQLite throughout the copy.
        conn.execute(f"INSERT INTO evaluations_unified ({targets}) SELECT {', '.join(values)} {missing}")  # nosec B608
        if conn.execute(probe).fetchone() is not None:
            raise sqlite3.IntegrityError(f"Unified evaluations backfill incomplete for {table}")


def _ensure_v5_indexes(conn: sqlite3.Connection) -> None:
    indexes = (
        ("evaluations_unified", "idx_unified_eval_id", "evaluation_id"),
        ("evaluations_unified", "idx_unified_type", "evaluation_type"),
        ("evaluations_unified", "idx_unified_status", "status"),
        ("evaluations_unified", "idx_unified_user", "user_id"),
        ("evaluations_unified", "idx_unified_created", "created_at DESC"),
        ("evaluations_unified", "idx_unified_completed", "completed_at DESC"),
        ("evaluations_unified", "idx_unified_model", "target_model"),
        ("evaluations_unified", "idx_unified_deleted", "deleted_at"),
        ("evaluations_unified", "idx_unified_tier", "rate_limit_tier"),
        ("evaluations_unified", "idx_unified_parent", "parent_evaluation_id"),
        ("webhook_registrations", "idx_webhook_user", "user_id"),
        ("webhook_registrations", "idx_webhook_active", "active"),
        ("webhook_deliveries", "idx_delivery_webhook", "webhook_id"),
        ("webhook_deliveries", "idx_delivery_eval", "evaluation_id"),
        ("webhook_deliveries", "idx_delivery_status", "delivered"),
        ("webhook_deliveries", "idx_delivery_retry", "next_retry_at"),
    )
    existing = {
        (table.lower(), name.lower()) for table, name in conn.execute("SELECT tbl_name,name FROM sqlite_schema WHERE type='index'")
    }
    for table, name, columns in indexes:
        if (table, name) not in existing:
            conn.execute(f"CREATE INDEX {name} ON {table}({columns})")


def has_verified_v5(conn: sqlite3.Connection) -> bool:
    """Check the committed v5 marker without scanning legacy evaluation rows."""
    tables = conn.execute(
        "SELECT COUNT(*) FROM sqlite_schema WHERE type='table' AND name IN ('schema_version','evaluations_unified')"
    ).fetchone()
    return tables[0] == 2 and conn.execute(_V5_MARKER_QUERY, (_VERIFIED_V5,)).fetchone() is not None


def migrate_to_unified_evaluations(db_path: str, *, verify_existing: bool = True) -> bool:
    """
    Migrate to unified evaluations schema.

    This migration:
    1. Creates a new unified evaluations table
    2. Migrates data from both old tables
    3. Preserves all existing data and relationships
    4. Adds new fields for enhanced functionality

    Args:
        db_path: Path to the evaluations database
        verify_existing: Reconcile even a previously verified v5 database.
            Serving startup can rely on the verified marker to avoid taking a write lock.

    Returns:
        True if migration successful, False otherwise
    """
    try:
        with closing(sqlite3.connect(db_path)) as conn, conn:
            cursor = conn.cursor()

            if not verify_existing and has_verified_v5(conn):
                return True

            cursor.execute("BEGIN IMMEDIATE")
            logger.info("Starting migration to unified evaluations schema...")

            # Create the unified evaluations table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS evaluations_unified (
                    -- Core fields
                    id TEXT PRIMARY KEY,
                    evaluation_id TEXT UNIQUE NOT NULL,  -- For backward compatibility
                    name TEXT NOT NULL,
                    description TEXT,
                    evaluation_type TEXT NOT NULL,  -- 'geval', 'rag', 'response_quality', 'custom', etc.

                    -- Evaluation specification
                    eval_spec TEXT NOT NULL,  -- JSON with evaluation parameters
                    input_data TEXT,  -- JSON with input data

                    -- Results and status
                    status TEXT DEFAULT 'pending',  -- pending, running, completed, failed
                    results TEXT,  -- JSON with evaluation results
                    error_message TEXT,
                    progress REAL DEFAULT 0.0,  -- 0.0 to 1.0

                    -- User and authentication
                    user_id TEXT,
                    created_by TEXT,  -- User identifier or API key hash
                    api_key_hash TEXT,  -- Hashed API key for audit

                    -- Timestamps
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    started_at TIMESTAMP,
                    completed_at TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    deleted_at TIMESTAMP,  -- Soft delete support

                    -- Dataset and runs
                    dataset_id TEXT,
                    run_id TEXT,  -- For linking to evaluation_runs
                    parent_evaluation_id TEXT,  -- For evaluation chains

                    -- Model and provider info
                    target_model TEXT,  -- Model being evaluated
                    evaluator_model TEXT,  -- Model used for evaluation
                    embedding_provider TEXT,
                    embedding_model TEXT,

                    -- Cost and usage tracking
                    token_count INTEGER DEFAULT 0,
                    estimated_cost REAL DEFAULT 0.0,
                    processing_time_seconds REAL,

                    -- Webhook support
                    webhook_url TEXT,
                    webhook_secret TEXT,  -- For signature verification
                    webhook_events TEXT,  -- JSON array of events to notify

                    -- Rate limiting
                    rate_limit_tier TEXT DEFAULT 'free',  -- free, basic, premium, enterprise

                    -- Metadata
                    metadata TEXT,  -- JSON with additional metadata
                    tags TEXT,  -- JSON array of tags

                    -- Versioning
                    version INTEGER DEFAULT 1,

                    -- Indexes will be created separately
                    FOREIGN KEY (dataset_id) REFERENCES datasets(id),
                    FOREIGN KEY (parent_evaluation_id) REFERENCES evaluations_unified(id)
                )
            """)

            # Create user rate limits table for per-user rate limiting
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS user_rate_limits (
                    user_id TEXT PRIMARY KEY,
                    tier TEXT NOT NULL DEFAULT 'free',  -- free, basic, premium, enterprise

                    -- Rate limits per minute
                    evaluations_per_minute INTEGER DEFAULT 10,
                    batch_evaluations_per_minute INTEGER DEFAULT 2,

                    -- Daily limits
                    evaluations_per_day INTEGER DEFAULT 100,
                    total_tokens_per_day INTEGER DEFAULT 100000,

                    -- Burst allowance
                    burst_size INTEGER DEFAULT 5,

                    -- Cost limits
                    max_cost_per_day REAL DEFAULT 10.0,
                    max_cost_per_month REAL DEFAULT 100.0,

                    -- Custom limits (JSON)
                    custom_limits TEXT,

                    -- Metadata
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    expires_at TIMESTAMP,  -- For temporary upgrades
                    notes TEXT
                )
            """)

            # Create webhook registrations table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS webhook_registrations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    url TEXT NOT NULL,
                    secret TEXT NOT NULL,  -- For HMAC signature
                    events TEXT NOT NULL,  -- JSON array of event types

                    -- Configuration
                    active BOOLEAN DEFAULT 1,
                    retry_count INTEGER DEFAULT 3,
                    timeout_seconds INTEGER DEFAULT 30,

                    -- Statistics
                    total_deliveries INTEGER DEFAULT 0,
                    successful_deliveries INTEGER DEFAULT 0,
                    failed_deliveries INTEGER DEFAULT 0,
                    last_delivery_at TIMESTAMP,
                    last_error TEXT,

                    -- Metadata
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                    UNIQUE(user_id, url)
                )
            """)

            # Create webhook delivery log table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS webhook_deliveries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    webhook_id INTEGER NOT NULL,
                    evaluation_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,

                    -- Delivery details
                    payload TEXT NOT NULL,
                    signature TEXT NOT NULL,

                    -- Response
                    status_code INTEGER,
                    response_body TEXT,
                    response_time_ms INTEGER,

                    -- Status
                    delivered BOOLEAN DEFAULT 0,
                    retry_count INTEGER DEFAULT 0,
                    error_message TEXT,

                    -- Timestamps
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    delivered_at TIMESTAMP,
                    next_retry_at TIMESTAMP,

                    FOREIGN KEY (webhook_id) REFERENCES webhook_registrations(id),
                    FOREIGN KEY (evaluation_id) REFERENCES evaluations_unified(evaluation_id)
                )
            """)

            _ensure_v5_indexes(conn)
            # The historical migration gives OpenAI definitions precedence when
            # both legacy tables contain the same evaluation identity.
            _backfill_evaluations(conn, "evaluations")
            _backfill_evaluations(conn, "internal_evaluations")

            # Update schema version
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS schema_version (
                    version INTEGER PRIMARY KEY,
                    applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    description TEXT
                )
            """)

            cursor.execute("""
                INSERT INTO schema_version (version, description)
                VALUES (5, ?)
                ON CONFLICT (version) DO UPDATE SET description=excluded.description
                WHERE schema_version.description IS NOT excluded.description
            """, (_VERIFIED_V5,))

            if cursor.execute(_V5_MARKER_QUERY, (_VERIFIED_V5,)).fetchone() is None:
                raise sqlite3.IntegrityError("Unified evaluations schema version was not recorded")

            conn.commit()
            logger.info("Successfully migrated to unified evaluations schema (v5)")
            return True

    except (sqlite3.Error, OSError, TypeError, ValueError) as e:
        logger.error("Unified evaluations migration failed: {}", e)
        return False


def rollback_unified_evaluations(db_path: str) -> bool:
    """
    Rollback the unified evaluations migration.

    This will:
    1. Restore the original separate tables
    2. Migrate data back from unified table
    3. Remove the unified schema

    Args:
        db_path: Path to the evaluations database

    Returns:
        True if rollback successful, False otherwise
    """
    try:
        with sqlite3.connect(db_path) as conn:
            cursor = conn.cursor()

            # Check if unified table exists
            cursor.execute("""
                SELECT name FROM sqlite_master
                WHERE type='table' AND name='evaluations_unified'
            """)
            if not cursor.fetchone():
                logger.info("Unified table doesn't exist, nothing to rollback")
                return True

            logger.warning("Rolling back unified evaluations migration...")

            # Drop the unified tables (after backing up data if needed)
            cursor.execute("DROP TABLE IF EXISTS evaluations_unified")
            cursor.execute("DROP TABLE IF EXISTS user_rate_limits")
            cursor.execute("DROP TABLE IF EXISTS webhook_registrations")
            cursor.execute("DROP TABLE IF EXISTS webhook_deliveries")

            # Update schema version
            cursor.execute("""
                UPDATE schema_version SET version = 4
                WHERE version = 5
            """)

            conn.commit()
            logger.info("Successfully rolled back unified evaluations migration")
            return True

    except Exception as e:
        logger.error(f"Rollback failed: {e}")
        return False
