"""Required schedule and run-history schema for AuthNZ pool bootstrap."""

from typing import Any

_SQLITE_BACKUP_SCHEDULES_DDL = (
    """
    CREATE TABLE IF NOT EXISTS backup_schedules (
        id TEXT PRIMARY KEY,
        dataset TEXT NOT NULL,
        target_user_id INTEGER,
        target_scope_key TEXT NOT NULL,
        frequency TEXT NOT NULL,
        time_of_day TEXT NOT NULL,
        timezone TEXT NOT NULL,
        anchor_day_of_week INTEGER,
        anchor_day_of_month INTEGER,
        retention_count INTEGER NOT NULL,
        is_paused INTEGER NOT NULL DEFAULT 0,
        created_by_user_id INTEGER,
        updated_by_user_id INTEGER,
        created_at TIMESTAMP NOT NULL,
        updated_at TIMESTAMP NOT NULL,
        next_run_at TIMESTAMP,
        last_run_at TIMESTAMP,
        last_status TEXT,
        last_job_id TEXT,
        last_error TEXT,
        deleted_at TIMESTAMP
    )
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS idx_backup_schedules_target_scope_active
    ON backup_schedules(target_scope_key)
    WHERE deleted_at IS NULL
    """,
    "CREATE INDEX IF NOT EXISTS idx_backup_schedules_next_run_at ON backup_schedules(next_run_at)",
    "CREATE INDEX IF NOT EXISTS idx_backup_schedules_deleted_at ON backup_schedules(deleted_at)",
    """
    CREATE TABLE IF NOT EXISTS backup_schedule_runs (
        id TEXT PRIMARY KEY,
        schedule_id TEXT NOT NULL,
        scheduled_for TIMESTAMP NOT NULL,
        run_slot_key TEXT NOT NULL UNIQUE,
        status TEXT NOT NULL,
        job_id TEXT,
        error TEXT,
        enqueued_at TIMESTAMP,
        started_at TIMESTAMP,
        completed_at TIMESTAMP,
        FOREIGN KEY (schedule_id) REFERENCES backup_schedules(id) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_backup_schedule_runs_schedule_id ON backup_schedule_runs(schedule_id)",
    "CREATE INDEX IF NOT EXISTS idx_backup_schedule_runs_scheduled_for ON backup_schedule_runs(scheduled_for)",
)

_POSTGRES_BACKUP_SCHEDULES_DDL = (
    """
    CREATE TABLE IF NOT EXISTS backup_schedules (
        id TEXT PRIMARY KEY,
        dataset TEXT NOT NULL,
        target_user_id INTEGER NULL,
        target_scope_key TEXT NOT NULL,
        frequency TEXT NOT NULL,
        time_of_day TEXT NOT NULL,
        timezone TEXT NOT NULL,
        anchor_day_of_week INTEGER NULL,
        anchor_day_of_month INTEGER NULL,
        retention_count INTEGER NOT NULL,
        is_paused BOOLEAN NOT NULL DEFAULT FALSE,
        created_by_user_id INTEGER NULL,
        updated_by_user_id INTEGER NULL,
        created_at TIMESTAMPTZ NOT NULL,
        updated_at TIMESTAMPTZ NOT NULL,
        next_run_at TIMESTAMPTZ NULL,
        last_run_at TIMESTAMPTZ NULL,
        last_status TEXT NULL,
        last_job_id TEXT NULL,
        last_error TEXT NULL,
        deleted_at TIMESTAMPTZ NULL
    )
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS idx_backup_schedules_target_scope_active
    ON backup_schedules(target_scope_key)
    WHERE deleted_at IS NULL
    """,
    "CREATE INDEX IF NOT EXISTS idx_backup_schedules_next_run_at ON backup_schedules(next_run_at)",
    "CREATE INDEX IF NOT EXISTS idx_backup_schedules_deleted_at ON backup_schedules(deleted_at)",
    """
    CREATE TABLE IF NOT EXISTS backup_schedule_runs (
        id TEXT PRIMARY KEY,
        schedule_id TEXT NOT NULL REFERENCES backup_schedules(id) ON DELETE CASCADE,
        scheduled_for TIMESTAMPTZ NOT NULL,
        run_slot_key TEXT NOT NULL UNIQUE,
        status TEXT NOT NULL,
        job_id TEXT NULL,
        error TEXT NULL,
        enqueued_at TIMESTAMPTZ NULL,
        started_at TIMESTAMPTZ NULL,
        completed_at TIMESTAMPTZ NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_backup_schedule_runs_schedule_id ON backup_schedule_runs(schedule_id)",
    "CREATE INDEX IF NOT EXISTS idx_backup_schedule_runs_scheduled_for ON backup_schedule_runs(scheduled_for)",
)


async def install_backup_schedule_schema(conn: Any, *, postgres: bool) -> None:
    """Install required tables inside a migration transaction and propagate errors."""
    if postgres:
        await conn.execute("SELECT pg_advisory_xact_lock(hashtextextended('backup_schedules', 0))")
        statements: tuple[str, ...] = _POSTGRES_BACKUP_SCHEDULES_DDL
    else:
        # Migration 061 normally owns these tables. Shared in-memory databases
        # and legacy files may not have gone through the file migration runner.
        cursor = await conn.execute(
            """
            SELECT COUNT(*) FROM sqlite_master WHERE name IN (
                'backup_schedules', 'backup_schedule_runs', 'idx_backup_schedules_target_scope_active',
                'idx_backup_schedules_next_run_at', 'idx_backup_schedules_deleted_at',
                'idx_backup_schedule_runs_schedule_id', 'idx_backup_schedule_runs_scheduled_for'
            )
            """
        )
        (count,) = await cursor.fetchone()
        statements = () if count == len(_SQLITE_BACKUP_SCHEDULES_DDL) else _SQLITE_BACKUP_SCHEDULES_DDL
        if statements:
            await conn.execute("BEGIN IMMEDIATE")
    for statement in statements:
        await conn.execute(statement)
    # IF NOT EXISTS does not verify the shape of pre-existing tables.
    await conn.execute(
        """
        SELECT id, dataset, target_user_id, target_scope_key, frequency, time_of_day, timezone,
               anchor_day_of_week, anchor_day_of_month, retention_count, is_paused,
               created_by_user_id, updated_by_user_id, created_at, updated_at, next_run_at,
               last_run_at, last_status, last_job_id, last_error, deleted_at
        FROM backup_schedules LIMIT 0
        """
    )
    await conn.execute(
        """
        SELECT id, schedule_id, scheduled_for, run_slot_key, status, job_id, error,
               enqueued_at, started_at, completed_at
        FROM backup_schedule_runs LIMIT 0
        """
    )
