from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone as dt_timezone
from typing import Any, overload
from uuid import uuid4

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.backup_run_execution import BACKUP_RUN_STATE_DDL
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.repos._dual_backend import execute, fetch_one, fetch_value, row_dict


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


@dataclass
class AuthnzBackupSchedulesRepo:
    """Repository for platform-level backup schedule records and run claims."""

    db_pool: DatabasePool

    def _is_postgres_backend(self) -> bool:
        """Return True when the underlying DatabasePool is using PostgreSQL."""
        return bool(getattr(self.db_pool, "pool", None))

    async def ensure_schema(self) -> None:
        """Ensure backup schedule tables exist for the active backend."""
        try:
            if self._is_postgres_backend():
                from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import (
                    ensure_backup_schedules_tables_pg,
                )

                ok = await ensure_backup_schedules_tables_pg(self.db_pool)
                if not ok:
                    raise RuntimeError("PostgreSQL backup schedule schema ensure failed")
                return

            for statement in _SQLITE_BACKUP_SCHEDULES_DDL:
                await self.db_pool.execute(statement)
        except Exception:
            logger.error("AuthnzBackupSchedulesRepo.ensure_schema failed")
            raise

    @staticmethod
    def _target_scope_key(dataset: str, target_user_id: int | None) -> str:
        """Return the unique active-schedule scope key for a dataset target."""
        if target_user_id is None:
            return f"{dataset}::global"
        return f"{dataset}::user::{int(target_user_id)}"

    @staticmethod
    def _row_to_dict(row: Any) -> dict[str, Any]:
        """Normalize backend-specific row objects to plain JSON-friendly dicts."""
        data = row_dict(row)

        for text_id_field in ("id", "schedule_id", "last_job_id", "job_id"):
            if data.get(text_id_field) is not None:
                data[text_id_field] = str(data[text_id_field])

        for int_field in (
            "target_user_id",
            "anchor_day_of_week",
            "anchor_day_of_month",
            "retention_count",
            "created_by_user_id",
            "updated_by_user_id",
        ):
            if data.get(int_field) is not None:
                try:
                    data[int_field] = int(data[int_field])
                except (TypeError, ValueError):
                    pass

        if "is_paused" in data and data["is_paused"] is not None:
            data["is_paused"] = bool(data["is_paused"])

        for ts_field in (
            "created_at",
            "updated_at",
            "next_run_at",
            "last_run_at",
            "deleted_at",
            "scheduled_for",
            "enqueued_at",
            "started_at",
            "completed_at",
        ):
            value = data.get(ts_field)
            if isinstance(value, datetime):
                data[ts_field] = value.isoformat()

        return data

    @staticmethod
    def _command_touched_rows(result: Any) -> bool:
        """Return True when an UPDATE/DELETE command affected at least one row."""
        if isinstance(result, str):
            parts = result.split()
            if parts and parts[-1].isdigit():
                return int(parts[-1]) > 0
            return True
        rowcount = getattr(result, "rowcount", None)
        if isinstance(rowcount, int):
            return rowcount != 0
        return True

    @overload
    def _normalize_timestamp(self, value: str) -> str | datetime: ...

    @overload
    def _normalize_timestamp(self, value: None) -> None: ...

    def _normalize_timestamp(self, value: str | None) -> str | datetime | None:
        """Normalize timestamps for the active backend."""
        if value is None:
            return None
        parsed = datetime.fromisoformat(value)
        if self._is_postgres_backend():
            return parsed
        return parsed.isoformat()

    async def create_schedule(
        self,
        *,
        dataset: str,
        target_user_id: int | None,
        frequency: str,
        time_of_day: str,
        timezone: str,
        anchor_day_of_week: int | None,
        anchor_day_of_month: int | None,
        retention_count: int,
        created_by_user_id: int | None,
        updated_by_user_id: int | None,
        next_run_at: str | None,
    ) -> dict[str, Any]:
        """Persist a new backup schedule row and return the stored record."""
        schedule_id = str(uuid4())
        now = datetime.now(dt_timezone.utc)
        created_at = now if self._is_postgres_backend() else now.isoformat()
        next_run_param = self._normalize_timestamp(next_run_at)
        target_scope_key = self._target_scope_key(dataset, target_user_id)
        try:
            await self.db_pool.execute(
                """
                INSERT INTO backup_schedules (
                    id, dataset, target_user_id, target_scope_key, frequency, time_of_day, timezone,
                    anchor_day_of_week, anchor_day_of_month, retention_count, is_paused,
                    created_by_user_id, updated_by_user_id, created_at, updated_at, next_run_at,
                    last_run_at, last_status, last_job_id, last_error, deleted_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, NULL)
                """,
                (
                    schedule_id,
                    dataset,
                    target_user_id,
                    target_scope_key,
                    frequency,
                    time_of_day,
                    timezone,
                    anchor_day_of_week,
                    anchor_day_of_month,
                    int(retention_count),
                    False if self._is_postgres_backend() else 0,
                    created_by_user_id,
                    updated_by_user_id,
                    created_at,
                    created_at,
                    next_run_param,
                ),
            )
            row = await self.get_schedule(schedule_id, include_deleted=True)
            return row or {}
        except Exception:
            logger.error("AuthnzBackupSchedulesRepo.create_schedule failed")
            raise

    async def get_schedule(
        self,
        schedule_id: str,
        *,
        include_deleted: bool = False,
    ) -> dict[str, Any] | None:
        """Fetch a backup schedule by id."""
        try:
            if include_deleted:
                query = """
                    SELECT id, dataset, target_user_id, target_scope_key, frequency, time_of_day, timezone,
                           anchor_day_of_week, anchor_day_of_month, retention_count, is_paused,
                           created_by_user_id, updated_by_user_id, created_at, updated_at, next_run_at,
                           last_run_at, last_status, last_job_id, last_error, deleted_at
                    FROM backup_schedules
                    WHERE id = ?
                    """
            else:
                query = """
                    SELECT id, dataset, target_user_id, target_scope_key, frequency, time_of_day, timezone,
                           anchor_day_of_week, anchor_day_of_month, retention_count, is_paused,
                           created_by_user_id, updated_by_user_id, created_at, updated_at, next_run_at,
                           last_run_at, last_status, last_job_id, last_error, deleted_at
                    FROM backup_schedules
                    WHERE id = ? AND deleted_at IS NULL
                    """
            row = await self.db_pool.fetchone(query, (schedule_id,))
            return self._row_to_dict(row) if row else None
        except Exception:
            logger.error("AuthnzBackupSchedulesRepo.get_schedule failed")
            raise

    async def list_schedules(
        self,
        *,
        limit: int,
        offset: int,
        include_deleted: bool = False,
        exclude_authnz: bool = False,
    ) -> tuple[list[dict[str, Any]], int]:
        """Return a page of backup schedules and the total count."""
        try:
            if include_deleted and exclude_authnz:
                count_query = "SELECT COUNT(*) as total FROM backup_schedules WHERE dataset != ?"
                list_query = """
                    SELECT id, dataset, target_user_id, target_scope_key, frequency, time_of_day, timezone,
                           anchor_day_of_week, anchor_day_of_month, retention_count, is_paused,
                           created_by_user_id, updated_by_user_id, created_at, updated_at, next_run_at,
                           last_run_at, last_status, last_job_id, last_error, deleted_at
                    FROM backup_schedules
                    WHERE dataset != ?
                    ORDER BY updated_at DESC, created_at DESC
                    LIMIT ? OFFSET ?
                    """
                count_params: tuple[Any, ...] = ("authnz",)
                list_params: tuple[Any, ...] = ("authnz", int(limit), int(offset))
            elif include_deleted:
                count_query = "SELECT COUNT(*) as total FROM backup_schedules"
                list_query = """
                    SELECT id, dataset, target_user_id, target_scope_key, frequency, time_of_day, timezone,
                           anchor_day_of_week, anchor_day_of_month, retention_count, is_paused,
                           created_by_user_id, updated_by_user_id, created_at, updated_at, next_run_at,
                           last_run_at, last_status, last_job_id, last_error, deleted_at
                    FROM backup_schedules
                    ORDER BY updated_at DESC, created_at DESC
                    LIMIT ? OFFSET ?
                    """
                count_params = ()
                list_params = (int(limit), int(offset))
            elif exclude_authnz:
                count_query = """
                    SELECT COUNT(*) as total
                    FROM backup_schedules
                    WHERE deleted_at IS NULL AND dataset != ?
                    """
                list_query = """
                    SELECT id, dataset, target_user_id, target_scope_key, frequency, time_of_day, timezone,
                           anchor_day_of_week, anchor_day_of_month, retention_count, is_paused,
                           created_by_user_id, updated_by_user_id, created_at, updated_at, next_run_at,
                           last_run_at, last_status, last_job_id, last_error, deleted_at
                    FROM backup_schedules
                    WHERE deleted_at IS NULL AND dataset != ?
                    ORDER BY updated_at DESC, created_at DESC
                    LIMIT ? OFFSET ?
                    """
                count_params = ("authnz",)
                list_params = ("authnz", int(limit), int(offset))
            else:
                count_query = """
                    SELECT COUNT(*) as total
                    FROM backup_schedules
                    WHERE deleted_at IS NULL
                    """
                list_query = """
                    SELECT id, dataset, target_user_id, target_scope_key, frequency, time_of_day, timezone,
                           anchor_day_of_week, anchor_day_of_month, retention_count, is_paused,
                           created_by_user_id, updated_by_user_id, created_at, updated_at, next_run_at,
                           last_run_at, last_status, last_job_id, last_error, deleted_at
                    FROM backup_schedules
                    WHERE deleted_at IS NULL
                    ORDER BY updated_at DESC, created_at DESC
                    LIMIT ? OFFSET ?
                    """
                count_params = ()
                list_params = (int(limit), int(offset))

            total = int(await self.db_pool.fetchval(count_query, count_params) or 0)
            rows = await self.db_pool.fetchall(list_query, list_params)
            return [self._row_to_dict(row) for row in rows], total
        except Exception:
            logger.error("AuthnzBackupSchedulesRepo.list_schedules failed")
            raise

    async def update_schedule(
        self,
        schedule_id: str,
        *,
        frequency: str | None = None,
        time_of_day: str | None = None,
        timezone: str | None = None,
        anchor_day_of_week: int | None = None,
        anchor_day_of_month: int | None = None,
        retention_count: int | None = None,
        updated_by_user_id: int | None = None,
        next_run_at: str | None = None,
    ) -> dict[str, Any] | None:
        """Update mutable schedule fields and return the stored row."""
        current = await self.get_schedule(schedule_id, include_deleted=True)
        if not current or current.get("deleted_at") is not None:
            return None

        updated_at = datetime.now(dt_timezone.utc)
        updated_at_param = updated_at if self._is_postgres_backend() else updated_at.isoformat()
        next_run_param = self._normalize_timestamp(next_run_at) if next_run_at is not None else current.get("next_run_at")

        try:
            result = await self.db_pool.execute(
                """
                UPDATE backup_schedules
                SET frequency = ?,
                    time_of_day = ?,
                    timezone = ?,
                    anchor_day_of_week = ?,
                    anchor_day_of_month = ?,
                    retention_count = ?,
                    updated_by_user_id = ?,
                    updated_at = ?,
                    next_run_at = ?
                WHERE id = ? AND deleted_at IS NULL
                """,
                (
                    frequency if frequency is not None else current.get("frequency"),
                    time_of_day if time_of_day is not None else current.get("time_of_day"),
                    timezone if timezone is not None else current.get("timezone"),
                    anchor_day_of_week if anchor_day_of_week is not None else current.get("anchor_day_of_week"),
                    anchor_day_of_month if anchor_day_of_month is not None else current.get("anchor_day_of_month"),
                    int(retention_count) if retention_count is not None else current.get("retention_count"),
                    updated_by_user_id,
                    updated_at_param,
                    next_run_param,
                    schedule_id,
                ),
            )
            if not self._command_touched_rows(result):
                return None
            return await self.get_schedule(schedule_id, include_deleted=True)
        except Exception:
            logger.error("AuthnzBackupSchedulesRepo.update_schedule failed")
            raise

    async def pause_schedule(self, schedule_id: str, *, updated_by_user_id: int | None) -> dict[str, Any] | None:
        """Pause a schedule and return the stored row."""
        return await self._set_paused_state(schedule_id, is_paused=True, updated_by_user_id=updated_by_user_id)

    async def resume_schedule(self, schedule_id: str, *, updated_by_user_id: int | None) -> dict[str, Any] | None:
        """Resume a paused schedule and return the stored row."""
        return await self._set_paused_state(schedule_id, is_paused=False, updated_by_user_id=updated_by_user_id)

    async def _set_paused_state(
        self,
        schedule_id: str,
        *,
        is_paused: bool,
        updated_by_user_id: int | None,
    ) -> dict[str, Any] | None:
        updated_at = datetime.now(dt_timezone.utc)
        updated_at_param = updated_at if self._is_postgres_backend() else updated_at.isoformat()
        try:
            result = await self.db_pool.execute(
                """
                UPDATE backup_schedules
                SET is_paused = ?, updated_by_user_id = ?, updated_at = ?
                WHERE id = ? AND deleted_at IS NULL
                """,
                (
                    is_paused if self._is_postgres_backend() else int(is_paused),
                    updated_by_user_id,
                    updated_at_param,
                    schedule_id,
                ),
            )
            if not self._command_touched_rows(result):
                return None
            return await self.get_schedule(schedule_id, include_deleted=True)
        except Exception:
            logger.error("AuthnzBackupSchedulesRepo._set_paused_state failed")
            raise

    async def delete_schedule(self, schedule_id: str, *, deleted_at: str) -> bool:
        """Soft-delete a schedule row so active uniqueness no longer applies."""
        deleted_param = self._normalize_timestamp(deleted_at)
        try:
            result = await self.db_pool.execute(
                """
                UPDATE backup_schedules
                SET deleted_at = ?, updated_at = ?
                WHERE id = ? AND deleted_at IS NULL
                """,
                (deleted_param, deleted_param, schedule_id),
            )
            return self._command_touched_rows(result)
        except Exception:
            logger.error("AuthnzBackupSchedulesRepo.delete_schedule failed")
            raise

    async def claim_run_slot(
        self,
        *,
        schedule_id: str,
        scheduled_for: str,
        run_slot_key: str,
        enqueued_at: str,
    ) -> dict[str, Any] | None:
        """Claim a unique schedule fire slot for enqueueing."""
        run_id = str(uuid4())
        scheduled_for_param = self._normalize_timestamp(scheduled_for)
        enqueued_at_param = self._normalize_timestamp(enqueued_at)
        try:
            if self._is_postgres_backend():
                row = await self.db_pool.fetchone(
                    """
                    INSERT INTO backup_schedule_runs (
                        id, schedule_id, scheduled_for, run_slot_key, status, job_id, error,
                        enqueued_at, started_at, completed_at
                    ) VALUES (?, ?, ?, ?, ?, NULL, NULL, ?, NULL, NULL)
                    ON CONFLICT (run_slot_key) DO NOTHING
                    RETURNING id, schedule_id, scheduled_for, run_slot_key, status, job_id, error,
                              enqueued_at, started_at, completed_at
                    """,
                    (
                        run_id,
                        schedule_id,
                        scheduled_for_param,
                        run_slot_key,
                        "queued",
                        enqueued_at_param,
                    ),
                )
                return self._row_to_dict(row) if row else None

            result = await self.db_pool.execute(
                """
                INSERT OR IGNORE INTO backup_schedule_runs (
                    id, schedule_id, scheduled_for, run_slot_key, status, job_id, error,
                    enqueued_at, started_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, NULL, NULL, ?, NULL, NULL)
                """,
                (
                    run_id,
                    schedule_id,
                    scheduled_for_param,
                    run_slot_key,
                    "queued",
                    enqueued_at_param,
                ),
            )
            if not self._command_touched_rows(result):
                return None
            row = await self.db_pool.fetchone(
                """
                SELECT id, schedule_id, scheduled_for, run_slot_key, status, job_id, error,
                       enqueued_at, started_at, completed_at
                FROM backup_schedule_runs
                WHERE run_slot_key = ?
                """,
                (run_slot_key,),
            )
            return self._row_to_dict(row) if row else None
        except Exception:
            logger.error("AuthnzBackupSchedulesRepo.claim_run_slot failed")
            raise

    async def get_run_by_slot(self, slot_key: str) -> dict[str, Any] | None:
        """Recover an existing claim without changing the duplicate-claim contract."""
        row = await self.db_pool.fetchone("SELECT * FROM backup_schedule_runs WHERE run_slot_key = ?", slot_key)
        return self._row_to_dict(row) if row else None

    @asynccontextmanager
    async def _run_transaction(self, connection: Any | None = None) -> AsyncIterator[Any]:
        if connection is not None:
            # A PostgreSQL worker already owns a session-level execution lock.
            async with connection.transaction():
                yield connection
        else:
            async with self.db_pool.transaction() as conn:
                yield conn

    async def get_run(self, run_id: str) -> dict[str, Any] | None:
        """Fetch the original run-history projection, including on a pre-receipt database."""
        row = await self.db_pool.fetchone("SELECT * FROM backup_schedule_runs WHERE id = ?", run_id)
        return self._row_to_dict(row) if row else None

    async def ensure_execution_schema(self) -> None:
        """Upgrade execution metadata only when a scheduler or backup worker uses it."""
        pg = self._is_postgres_backend()
        async with self.db_pool.transaction() as conn:
            if pg:
                # Concurrent CREATE TABLE IF NOT EXISTS can race in pg_type before
                # either transaction has committed the new relation.
                await fetch_value(
                    conn, pg, "SELECT pg_advisory_xact_lock(hashtextextended('backup_schedule_run_state', 0))"
                )
            await execute(conn, pg, BACKUP_RUN_STATE_DDL)

    async def reserve_dispatch_queue(self, run_id: str, queue: str) -> str:
        """Persist one Jobs queue for every dispatcher recovering the same fire slot."""
        pg = self._is_postgres_backend()
        async with self.db_pool.transaction() as conn:
            await execute(
                conn,
                pg,
                """
                INSERT INTO backup_schedule_run_state (run_id, dispatch_queue) VALUES (?, ?)
                ON CONFLICT (run_id) DO UPDATE SET dispatch_queue = excluded.dispatch_queue
                WHERE backup_schedule_run_state.dispatch_queue IS NULL
            """,
                (run_id, queue),
            )
            row = await fetch_one(
                conn, pg, "SELECT dispatch_queue FROM backup_schedule_run_state WHERE run_id = ?", (run_id,), ()
            )
            if row is None or not isinstance(row["dispatch_queue"], str):
                raise ValueError("backup_dispatch_queue_missing")
            return row["dispatch_queue"]

    async def get_run_result(self, run_id: str, *, connection: Any | None = None) -> dict[str, Any] | None:
        sql = "SELECT result_json FROM backup_schedule_run_state WHERE run_id = ?"
        if connection is not None:
            row = await fetch_one(connection, True, sql, (run_id,), ())
        else:
            row = await self.db_pool.fetchone(sql, run_id)
        return json.loads(row["result_json"]) if row and row["result_json"] is not None else None

    async def mark_run_queued(
        self,
        *,
        run_id: str,
        job_id: str | None,
        next_run_at: str | None,
        last_run_at: str,
    ) -> dict[str, Any] | None:
        """Bind a published Job without reopening a running or terminal occurrence."""
        return await self._update_run(run_id, "queued", job_id=job_id, next_run_at=next_run_at, advance=True)

    async def mark_run_running(
        self, *, run_id: str, job_id: str | None = None, connection: Any | None = None
    ) -> dict[str, Any] | None:
        """Admit an archive attempt, binding its Job even before dispatch returns."""
        return await self._update_run(run_id, "running", job_id=job_id, connection=connection)

    async def mark_run_succeeded(
        self,
        *,
        run_id: str,
        result: dict[str, Any] | None = None,
        expected_started_at: str | None = None,
        connection: Any | None = None,
    ) -> dict[str, Any] | None:
        """Commit the result and the current occurrence summary together."""
        return await self._update_run(
            run_id, "succeeded", result=result, expected_started_at=expected_started_at, connection=connection
        )

    async def recover_completed_job(
        self, *, run_id: str, job_id: str, result: dict[str, Any], connection: Any | None = None
    ) -> dict[str, Any] | None:
        """Restore a legacy open history row from the matching terminal Jobs receipt."""
        return await self._update_run(
            run_id, "succeeded", job_id=job_id, result=result, recovered=True, connection=connection
        )

    async def recover_unsuccessful_job(
        self, *, run_id: str, job_id: str, error: str, connection: Any | None = None
    ) -> dict[str, Any] | None:
        """Close unfinished history when the exact delivery can no longer run."""
        return await self._update_run(
            run_id, "failed", job_id=job_id, error=error, recovered=True, connection=connection
        )

    async def mark_run_failed(
        self,
        *,
        run_id: str,
        error: str,
        last_status: str = "failed",
        next_run_at: str | None = None,
        last_run_at: str | None = None,
        expected_started_at: str | None = None,
        connection: Any | None = None,
    ) -> dict[str, Any] | None:
        """Keep a dispatch error or worker failure with the attempt that produced it."""
        return await self._update_run(
            run_id,
            last_status,
            error=str(error or "").strip() or "unknown_error",
            next_run_at=next_run_at,
            advance=last_run_at is not None,
            expected_started_at=expected_started_at,
            connection=connection,
        )

    async def _update_run(
        self,
        run_id: str,
        status: str,
        *,
        job_id: str | None = None,
        error: str | None = None,
        result: dict[str, Any] | None = None,
        next_run_at: str | None = None,
        advance: bool = False,
        recovered: bool = False,
        expected_started_at: str | None = None,
        connection: Any | None = None,
    ) -> dict[str, Any] | None:
        pg = self._is_postgres_backend()
        job_id_mismatch = False
        updated_run: dict[str, Any] | None = None
        async with self._run_transaction(connection) as conn:
            sql = "SELECT * FROM backup_schedule_runs WHERE id = ?"
            if pg:
                sql += " FOR UPDATE"
            run = await fetch_one(conn, pg, sql, (run_id,), ())
            if not run:
                return None
            if job_id is not None and run["job_id"] is not None and str(run["job_id"]) != str(job_id):
                job_id_mismatch = True
            elif expected_started_at is not None and (
                not run["started_at"] or _instant(run["started_at"]) != _instant(expected_started_at)
            ):
                return self._row_to_dict(run)
            else:
                now = self._normalize_timestamp(datetime.now(dt_timezone.utc).isoformat())
                old = dict(run)
                if job_id is not None and run["job_id"] is None:
                    run["job_id"] = str(job_id)
                    if status == "queued" and run["status"] in ("queued", "error"):
                        run.update(status="queued", enqueued_at=now, error=None, completed_at=None)

                if status == "running" and run["status"] in ("queued", "failed", "error", "running"):
                    # Even a reclaimed legacy 'running' record gets a distinct attempt
                    # under a stationary or backwards-moving wall clock.
                    start = _instant(now)
                    if run["started_at"] and _instant(run["started_at"]) >= start:
                        start = _instant(run["started_at"]) + timedelta(microseconds=1)
                    run.update(
                        status="running",
                        started_at=self._normalize_timestamp(start.isoformat()),
                        completed_at=None,
                        error=None,
                    )
                elif status == "succeeded" and run["status"] != "succeeded" and (run["status"] == "running" or recovered):
                    run.update(status="succeeded", completed_at=now, error=None)
                elif (
                    status == "failed"
                    and (run["status"] == "running" or (recovered and run["status"] in ("queued", "error")))
                ) or (status == "error" and run["status"] == "queued" and run["job_id"] is None):
                    run.update(status=status, completed_at=now, error=error)

                if old != run:
                    await execute(
                        conn,
                        pg,
                        """
                        UPDATE backup_schedule_runs SET status = ?, job_id = ?, enqueued_at = ?,
                            started_at = ?, completed_at = ?, error = ? WHERE id = ?
                    """,
                        (
                            run["status"],
                            run["job_id"],
                            run["enqueued_at"],
                            run["started_at"],
                            run["completed_at"],
                            run["error"],
                            run_id,
                        ),
                    )
                if result is not None and run["status"] == "succeeded":
                    await execute(
                        conn,
                        pg,
                        """
                        INSERT INTO backup_schedule_run_state (run_id, result_json) VALUES (?, ?)
                        ON CONFLICT (run_id) DO UPDATE SET result_json = excluded.result_json
                        WHERE backup_schedule_run_state.result_json IS NULL
                    """,
                        (run_id, json.dumps(result)),
                    )
                await self._sync_schedule_from_run(conn, run, now, next_run_at if advance else None)
                updated_run = self._row_to_dict(run)
        if job_id_mismatch:
            raise ValueError("job_id_mismatch")
        return updated_run

    async def _sync_schedule_from_run(
        self, conn: Any, run: dict[str, Any], now: str | datetime, next_run_at: str | None
    ) -> None:
        pg = self._is_postgres_backend()
        sql = "SELECT last_run_at, next_run_at, last_status, last_job_id, last_error FROM backup_schedules WHERE id = ?"
        if pg:
            sql += " FOR UPDATE"
        parent = await fetch_one(conn, pg, sql, (run["schedule_id"],), ())
        slot = _instant(run["scheduled_for"])
        if not parent or (parent["last_run_at"] and _instant(parent["last_run_at"]) > slot):
            return
        # A schedule edit may have installed a different due time during dispatch.
        next_due = parent["next_run_at"]
        if next_run_at is not None and next_due and _instant(next_due) == slot:
            next_due = self._normalize_timestamp(next_run_at)
        values = (run["scheduled_for"], next_due, run["status"], run["job_id"], run["error"])
        if values != tuple(
            parent[name] for name in ("last_run_at", "next_run_at", "last_status", "last_job_id", "last_error")
        ):
            await execute(
                conn,
                pg,
                """
                UPDATE backup_schedules SET last_run_at = ?, next_run_at = ?, last_status = ?,
                    last_job_id = ?, last_error = ?, updated_at = ? WHERE id = ?
            """,
                (*values, now, run["schedule_id"]),
            )


def _instant(value: str | datetime) -> datetime:
    """Compare historical SQLite ISO spellings and native PostgreSQL instants."""
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00")) if isinstance(value, str) else value
    return parsed.astimezone(dt_timezone.utc) if parsed.tzinfo else parsed.replace(tzinfo=dt_timezone.utc)
