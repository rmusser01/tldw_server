"""Count and erase one person's rows in the Jobs database and in its audit trail (ADR-374).

Everything happens in one transaction, so an interrupted erasure changes nothing and can be
run again. Finished and waiting jobs are deleted. A job that a worker holds is cancelled and its
row stays without content, because workers learn about a cancellation from that row.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sqlite3
from collections import Counter
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.sqlite_policy import configure_sqlite_connection
from tldw_Server_API.app.core.Ingestion_Media_Processing.staged_upload import erase_staged_upload

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Jobs.manager import JobManager

ERASED_REASON = "owner_data_erased"

# Tables whose rows are deleted by owner alone, in foreign-key order. The list is explicit because a
# PostgreSQL Jobs database can share its schema with other stores. A test fails when a Jobs table
# with an owner column is missing here.
OWNER_TABLES = (
    "job_workflow_effect_receipts",
    "job_workflow_roots",
    "job_idempotency_receipts",
    "job_resource_request_receipts",
    "media_ingest_upload_cancellations",
    "workspace_vector_attempts",
    "workspace_vector_epochs",
)

# What an emptied row keeps. Any other column, including one added later, is blanked.
KEPT_COLUMNS = frozenset(
    [
        *("id", "uuid", "domain", "queue", "job_type", "owner_user_id", "status", "priority", "max_retries"),
        *("expired_lease_policy", "quarantine_threshold", "claim_count", "retry_count", "acquired_at", "started_at"),
        *("created_at", "updated_at", "cancelled_at", "cancellation_reason", "resource", "resource_authority_uuid"),
        *("resource_generation", "resource_settings_json", "resource_settings_fingerprint"),
    ]
)

# Jobs without an owner belong to the only account of a single-user server. Admin webhooks are the server's.
_UNOWNED = " OR (owner_user_id IS NULL AND domain <> 'admin_webhooks')"
# Work for these waits outside the Jobs database, in a Redis message or a stored upload. An emptied row
# is the only proof that it was cancelled: a missing row can also mean another Jobs database.
_ARCHIVE_UPLOAD = (
    "(domain = 'ingestion_sources' AND job_type = 'sync' AND SUBSTR(idempotency_key, 1, 15) = 'archive-upload:')"
)
_WORK_WAITS_ELSEWHERE = f"((domain = 'embeddings' AND job_type = 'embeddings_pipeline') OR {_ARCHIVE_UPLOAD})"
_NOT_EMPTIED = "(cancellation_reason IS NULL OR cancellation_reason <> ?)"
_COUNTER_COLUMNS = {"processing": "processing_count", "quarantined": "quarantined_count"}


class _Jobs:
    """The few SQL differences between the two databases, over one open transaction."""

    def __init__(self, postgres: bool, cursor: Any) -> None:
        self.postgres = postgres
        self._cursor = cursor
        self.for_update = " FOR UPDATE" if postgres else ""
        self.recent = (
            "COALESCE(cancelled_at, updated_at) > NOW() - INTERVAL '1 day'"
            if postgres
            else "DATETIME(COALESCE(cancelled_at, updated_at)) > DATETIME('now', '-1 day')"
        )

    def run(self, statement: str, *params: Any) -> Any:
        """Execute a statement written with ``?`` placeholders; lists are for ``among``."""
        if self.postgres:
            self._cursor.execute(statement.replace("?", "%s"), params)
        else:
            self._cursor.execute(statement, [json.dumps(p) if isinstance(p, list) else p for p in params])
        return self._cursor

    def rows(self, statement: str, *params: Any) -> list[dict[str, Any]]:
        return [dict(row) for row in self.run(statement, *params).fetchall()]

    def among(self, column: str) -> str:
        """Match a column against one list parameter of any length."""
        return f"{column} = ANY(?)" if self.postgres else f"{column} IN (SELECT value FROM json_each(?))"  # nosec B608

    def has(self, table: str) -> bool:
        if self.postgres:
            return bool(self.rows("SELECT to_regclass(?) IS NOT NULL AS found", table)[0]["found"])
        return bool(self.rows("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", table))


@contextmanager
def _transaction(manager: JobManager, owner: str, *, write: bool = True) -> Iterator[_Jobs]:
    """Open one transaction that can see every row of the owner, or fail."""
    postgres = manager.backend == "postgres"
    with manager.scoped_rls_context(is_admin=True, domain_allowlist=None, owner_user_id=owner):
        conn = manager._connect()
        try:
            cursor = manager._pg_cursor(conn) if postgres else conn.cursor()
            jobs = _Jobs(postgres, cursor)
            if postgres:
                # The cursor helper continues without a scope when it cannot set one. Row security
                # would then hide the rows, and the erasure would report success.
                (scope,) = jobs.rows(
                    "SELECT current_setting('app.is_admin', true) AS admin, "
                    "current_setting('app.owner_user_id', true) AS owner"
                )
                if (scope["admin"], scope["owner"]) != ("true", owner):
                    raise RuntimeError("Jobs row-security scope could not be set")
            else:
                jobs.run("BEGIN IMMEDIATE" if write else "BEGIN")
            yield jobs
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()


def count_subject_jobs(manager: JobManager, user_id: int | str, *, include_unowned: bool = False) -> int:
    """Count the user's current and archived jobs, without rows that were already emptied."""
    owner = str(user_id)
    subject = "(owner_user_id = ?" + (_UNOWNED if include_unowned else "") + ")"
    with _transaction(manager, owner, write=False) as jobs:
        return sum(
            jobs.rows(
                f"SELECT COUNT(*) AS n FROM {table} WHERE {subject} AND {_NOT_EMPTIED}",  # nosec B608 - constants
                owner,
                ERASED_REASON,
            )[0]["n"]
            for table in ("jobs", "jobs_archive")
        )


def erase_subject_jobs(manager: JobManager, user_id: int | str, *, include_unowned: bool = False) -> int:
    """Erase the user's jobs, archive, events, attachments and receipts, and cancel running jobs.

    Args:
        manager: The Jobs database to erase from.
        user_id: The account whose rows are erased.
        include_unowned: Also erase jobs without an owner. Only for the account of a single-user server.

    Returns:
        How many current and archived jobs were erased or emptied.

    Raises:
        Exception: Any failure. The rows are unchanged, or only job files are left. Running it again finishes.
    """
    owner = str(user_id)
    subject = "(owner_user_id = ?" + (_UNOWNED if include_unowned else "") + ")"
    # Table and column names below are constants or come from the schema itself.
    with _transaction(manager, owner) as jobs:
        # Same lock order as resource admission: heads before jobs.
        jobs.rows(f"SELECT 1 FROM job_resource_heads WHERE owner_user_id = ?{jobs.for_update}", owner)  # nosec B608
        live = jobs.rows(
            "SELECT id, uuid, domain, queue, job_type, status, available_at, cancellation_reason, "  # nosec B608
            # A worker may not have read a recent cancellation yet.
            f"(status = 'processing' OR (status = 'cancelled' AND acquired_at IS NOT NULL AND {jobs.recent}) "
            f"OR (status <> 'completed' AND COALESCE({_WORK_WAITS_ELSEWHERE}, FALSE))) AS held "
            f"FROM jobs WHERE {subject} ORDER BY id{jobs.for_update}",
            owner,
        )
        archived = jobs.rows(
            f"SELECT id, uuid, domain, cancellation_reason FROM jobs_archive WHERE {subject}",  # nosec B608
            owner,
        )
        live_ids = [row["id"] for row in live]
        archived_ids = [row["id"] for row in archived if row["id"] is not None]
        # SQLite can give a pruned job's number to a new job, which may be somebody else's.
        reused = {
            row["id"] for row in jobs.rows(f"SELECT id FROM jobs WHERE {jobs.among('id')}", archived_ids)  # nosec B608
        }
        ids = [*live_ids, *(job_id for job_id in archived_ids if job_id not in reused)]
        uuids = [row["uuid"] for row in (*live, *archived) if row["uuid"]]

        for table in filter(jobs.has, OWNER_TABLES):
            jobs.run(f"DELETE FROM {table} WHERE owner_user_id = ?", owner)  # nosec B608
        jobs.run(
            f"DELETE FROM job_events WHERE owner_user_id = ? "  # nosec B608
            f"OR (owner_user_id IS NULL AND {jobs.among('job_id')})",
            owner,
            ids,
        )
        if include_unowned:
            # Events also outlive pruned jobs. Those without a job are the server's own.
            jobs.run(
                "DELETE FROM job_events WHERE owner_user_id IS NULL AND job_id IS NOT NULL "
                "AND (domain IS NULL OR domain <> 'admin_webhooks')"
            )
        jobs.run(
            f"DELETE FROM job_attachments WHERE {jobs.among('job_uuid')} "  # nosec B608
            f"OR (job_uuid IS NULL AND {jobs.among('job_id')})",
            uuids,
            ids,
        )
        jobs.run(
            f"DELETE FROM job_dependencies WHERE {jobs.among('job_uuid')} "  # nosec B608
            f"OR {jobs.among('depends_on_job_uuid')}",
            uuids,
            uuids,
        )
        jobs.run(f"DELETE FROM jobs_archive WHERE {subject}", owner)  # nosec B608

        jobs.run(
            f"DELETE FROM jobs WHERE {jobs.among('id')}",  # nosec B608
            [row["id"] for row in live if not row["held"]],
        )
        columns = [column[0] for column in jobs.run("SELECT * FROM jobs LIMIT 0").description]
        blanked = ", ".join(
            f"{name} = NULL" for name in columns if name not in KEPT_COLUMNS | {"payload", "idempotency_key"}
        )
        # Rows emptied earlier are emptied again, because a worker can write to one before it stops.
        jobs.run(
            # Pruning and several workers expect an object as the payload.
            f"UPDATE jobs SET {blanked}, payload = '{{}}', status = 'cancelled', "  # nosec B608
            "cancelled_at = COALESCE(cancelled_at, CURRENT_TIMESTAMP), cancellation_reason = ?, "
            # These are found by their key, which is a keyed digest for slides and two row numbers for uploads.
            "idempotency_key = CASE WHEN (domain = 'slides' AND job_type = 'presentation.generate') "
            f"OR {_ARCHIVE_UPLOAD} THEN idempotency_key END WHERE {jobs.among('id')}",
            ERASED_REASON,
            [row["id"] for row in live if row["held"]],
        )
        jobs.run("UPDATE job_resource_heads SET active_job_uuid = NULL WHERE owner_user_id = ?", owner)
        # An emptied row still refers to its head.
        jobs.run(
            "DELETE FROM job_resource_heads WHERE owner_user_id = ? AND NOT EXISTS (SELECT 1 FROM jobs "
            "WHERE jobs.resource_authority_uuid = job_resource_heads.authority_uuid)",
            owner,
        )
        _reduce_counters(manager, jobs, live)
        # Last, because files cannot be rolled back, and before the commit, because only these rows name them.
        user_folder = DatabasePaths.resolve_user_base_directory(owner)
        for row in (*live, *archived):
            if row["domain"] == "media_ingest" and row["uuid"]:
                erase_staged_upload(row["uuid"])
            elif row["domain"] == "audiobooks" and row["uuid"]:
                _remove_folder(user_folder / DatabasePaths.OUTPUTS_TEMP_SUBDIR / f".audiobook-{row['uuid']}")
    erased: int = sum(row["cancellation_reason"] != ERASED_REASON for row in (*live, *archived))
    # These hold only files of the user's reading import and embedding jobs, and a retry finds them again.
    # After the commit no new work starts on them, and the database is not locked meanwhile. A retry after a
    # failure here counts no jobs, so the log keeps the number.
    logger.info("Data-subject erasure removed or emptied {} job records", erased)
    _remove_folder(user_folder / DatabasePaths.READING_IMPORTS_SUBDIR)
    _remove_folder(user_folder / DatabasePaths.VECTOR_STORE_SUBDIR / "embeddings_jobs")
    return erased


# The bridge writes a job's owner into the entry's context, and some events name it only in their attributes.
_AUDIT_SUBJECT = (
    "resource_type = 'job' AND (COALESCE(context_user_id, json_extract(metadata, '$.owner_user_id')) = :owner "
    "OR (:unowned AND COALESCE(context_user_id, json_extract(metadata, '$.owner_user_id')) IS NULL "
    "AND COALESCE(json_extract(metadata, '$.domain'), '') <> 'admin_webhooks'))"
)


def erase_subject_job_audit(audit_db: str | Path, user_id: int | str, *, include_unowned: bool = False) -> int:
    """Delete the user's entries in the optional audit trail of the Jobs module.

    Args:
        audit_db: The database of the audit trail. It need not exist.
        user_id: The account whose entries are erased.
        include_unowned: Also erase entries without an owner. Only for the account of a single-user server.

    Returns:
        How many entries were deleted.

    Raises:
        Exception: Any failure. Running it again finishes.
    """
    path = Path(audit_db).resolve()
    subject = {"owner": str(user_id), "unowned": include_unowned}
    # Entries that could not be stored return from this file later, so it comes first.
    erased = asyncio.run(_erase_waiting_audit(path.parent / "audit_fallback_queue.jsonl", subject))
    if path.exists():
        with closing(sqlite3.connect(path)) as conn, conn:
            configure_sqlite_connection(conn, use_wal=False, synchronous=None)
            # The file exists before its table does.
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'audit_events'").fetchone():
                erased += conn.execute(f"DELETE FROM audit_events WHERE {_AUDIT_SUBJECT}", subject).rowcount  # nosec B608
    return erased


async def _erase_waiting_audit(queue: Path, subject: dict[str, Any]) -> int:
    """Remove the user's job entries from the file of entries that wait to be stored again."""
    if not queue.exists():
        return 0
    from tldw_Server_API.app.core.Audit.unified_audit_service import _fallback_queue_lock

    async with _fallback_queue_lock(queue):
        if not queue.exists():
            return 0
        with queue.open(encoding="utf-8") as waiting:
            lines = list(waiting)  # splitlines() would also split at characters inside an entry.
        kept = [line for line in lines if not _is_subject_audit(line, subject)]
        if len(kept) < len(lines):
            replacement = queue.with_suffix(".erasure.tmp")
            replacement.write_text("".join(kept), encoding="utf-8")
            replacement.replace(queue)
    return len(lines) - len(kept)


def _is_subject_audit(line: str, subject: dict[str, Any]) -> bool:
    """Apply the database condition to one line of the file."""
    try:
        entry = json.loads(line)
        metadata: dict[str, Any] = json.loads(entry.get("metadata") or "{}")
    except (AttributeError, TypeError, ValueError):
        return False  # Never stored again: the audit service sets damaged lines aside.
    if entry.get("resource_type") != "job":
        return False
    owner = entry.get("context_user_id") or metadata.get("owner_user_id")
    if owner is None:
        return bool(subject["unowned"] and metadata.get("domain") != "admin_webhooks")
    return bool(str(owner) == subject["owner"])


def _remove_folder(folder: Path) -> None:
    """Remove one folder of job files, which nothing would clean up once the jobs are gone."""
    if folder.is_symlink():
        logger.error("Erasure stopped: {} is a symbolic link. Remove its files and the link.", folder)
    if folder.exists():
        shutil.rmtree(folder)


def _reduce_counters(manager: JobManager, jobs: _Jobs, live: list[dict[str, Any]]) -> None:
    """Take the erased jobs out of the queue totals, as pruning does."""
    if not manager._is_truthy(os.getenv("JOBS_COUNTERS_ENABLED", "")):
        return
    totals: Counter[tuple[str, str, str, str]] = Counter()
    for row in live:
        column = _COUNTER_COLUMNS.get(row["status"])
        if row["status"] == "queued":
            column = "ready_count" if row["available_at"] is None else "scheduled_count"
        if column:
            totals[column, row["domain"], row["queue"], row["job_type"]] += 1
    for (column, *queue), number in sorted(totals.items()):
        jobs.run(
            f"UPDATE job_counters SET {column} = CASE WHEN {column} > ? THEN {column} - ? ELSE 0 END, "  # nosec B608
            "updated_at = CURRENT_TIMESTAMP WHERE domain = ? AND queue = ? AND job_type = ?",
            number,
            number,
            *queue,
        )
