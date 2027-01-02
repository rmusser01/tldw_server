from __future__ import annotations

import contextlib
import json
import sqlite3
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite
from loguru import logger

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.repos._dual_backend import load_json
from tldw_Server_API.app.core.exceptions import TransactionPassthroughError

_SCOPE_FIELD = "_intake_scope_v1"
_INITIAL_NOTES_FIELD = "_intake_notes_v1"


class DataSubjectRequestConflict(TransactionPassthroughError):
    """A client ID is already assigned to a different or unverifiable request."""

    def __init__(self) -> None:
        super().__init__("client_request_id_conflict")


class ErasureConflict(TransactionPassthroughError):
    """The recorded selection is not available for this execution."""


@dataclass
class AuthnzDataSubjectRequestsRepo:
    """Repository for AuthNZ data subject request records."""

    db_pool: DatabasePool

    def _is_postgres_backend(self) -> bool:
        """Return True when the current AuthNZ backend is PostgreSQL."""
        return bool(getattr(self.db_pool, "pool", None))

    async def ensure_schema(self) -> None:
        """Prepare the request store on first use of this pool generation."""
        await self.db_pool.initialize()
        await self.db_pool.data_subject_requests_schema.ensure(self.db_pool)

    @classmethod
    def _normalize_record(cls, row: Any) -> dict[str, Any]:
        """Normalize backend row types into JSON-friendly dicts."""
        if row is None:
            return {}

        try:
            record = dict(row) if hasattr(row, "keys") or isinstance(row, dict) else {}
        except Exception:
            record = {}

        for field in ("id", "resolved_user_id", "requested_by_user_id"):
            if field in record and record[field] is not None:
                with contextlib.suppress(Exception):
                    record[field] = int(record[field])

        record["selected_categories"] = load_json(record.get("selected_categories"), list)
        record["preview_summary"] = load_json(record.get("preview_summary"), list)
        record["coverage_metadata"] = load_json(record.get("coverage_metadata"), dict)

        record["coverage_metadata"].pop(_SCOPE_FIELD, None)
        record["coverage_metadata"].pop(_INITIAL_NOTES_FIELD, None)
        if "requested_at" in record and record["requested_at"] is not None:
            with contextlib.suppress(Exception):
                if hasattr(record["requested_at"], "isoformat"):
                    record["requested_at"] = record["requested_at"].isoformat()

        return record

    async def create_or_get_request(
        self,
        *,
        client_request_id: str,
        requester_identifier: str,
        resolved_user_id: int | None,
        request_type: str,
        status: str,
        selected_categories: list[str],
        preview_summary: list[dict[str, Any]],
        coverage_metadata: dict[str, Any] | None,
        requested_by_user_id: int | None,
        notes: str | None,
        intake_scope: str | None = None,
    ) -> dict[str, Any]:
        """Return a previous record only for the same authorized operation."""
        now = datetime.now(timezone.utc)
        selected_categories_json = json.dumps(selected_categories or [])
        preview_summary_json = json.dumps(preview_summary or [])
        coverage = dict(coverage_metadata or {})
        coverage.pop(_SCOPE_FIELD, None)
        coverage.pop(_INITIAL_NOTES_FIELD, None)
        if intake_scope:
            coverage[_SCOPE_FIELD] = intake_scope
        coverage[_INITIAL_NOTES_FIELD] = notes
        coverage_metadata_json = json.dumps(coverage)

        def replay(row: Any) -> dict[str, Any]:
            if row is None:
                raise RuntimeError("Failed to fetch persisted data subject request")
            record = self._normalize_record(row)
            raw_coverage = load_json(row["coverage_metadata"], dict)
            stored_scope = raw_coverage.get(_SCOPE_FIELD)
            stored_notes = (
                raw_coverage[_INITIAL_NOTES_FIELD]
                if _INITIAL_NOTES_FIELD in raw_coverage
                else record.get("notes")
            )
            categories = record["selected_categories"]
            if (
                resolved_user_id is None
                or record.get("resolved_user_id") != resolved_user_id
                or record.get("requested_by_user_id") != requested_by_user_id
                or (requested_by_user_id is None and not intake_scope)
                or stored_scope != intake_scope
                or record.get("request_type") != request_type
                or stored_notes != notes
                or not all(isinstance(key, str) for key in categories)
                or set(categories) != set(selected_categories)
            ):
                raise DataSubjectRequestConflict()
            return record

        try:
            async with self.db_pool.transaction() as conn:
                if self._is_postgres_backend():
                    row = await conn.fetchrow(
                        """
                        INSERT INTO data_subject_requests (
                            client_request_id,
                            requester_identifier,
                            resolved_user_id,
                            request_type,
                            status,
                            selected_categories,
                            preview_summary,
                            coverage_metadata,
                            requested_by_user_id,
                            requested_at,
                            notes
                        ) VALUES (
                            $1, $2, $3, $4, $5, $6::jsonb, $7::jsonb, $8::jsonb, $9, $10, $11
                        )
                        ON CONFLICT (client_request_id) DO NOTHING
                        RETURNING *
                        """,
                        client_request_id,
                        requester_identifier,
                        resolved_user_id,
                        request_type,
                        status,
                        selected_categories_json,
                        preview_summary_json,
                        coverage_metadata_json,
                        requested_by_user_id,
                        now,
                        notes,
                    )
                    if row is None:
                        row = await conn.fetchrow(
                            "SELECT * FROM data_subject_requests WHERE client_request_id = $1",
                            client_request_id,
                        )
                        return replay(row)
                    return self._normalize_record(row)

                inserted = await conn.execute(
                    """
                    INSERT INTO data_subject_requests (
                        client_request_id,
                        requester_identifier,
                        resolved_user_id,
                        request_type,
                        status,
                        selected_categories,
                        preview_summary,
                        coverage_metadata,
                        requested_by_user_id,
                        requested_at,
                        notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT (client_request_id) DO NOTHING
                    """,
                    (
                        client_request_id,
                        requester_identifier,
                        resolved_user_id,
                        request_type,
                        status,
                        selected_categories_json,
                        preview_summary_json,
                        coverage_metadata_json,
                        requested_by_user_id,
                        now.isoformat(),
                        notes,
                    ),
                )
                cursor = await conn.execute(
                    "SELECT * FROM data_subject_requests WHERE client_request_id = ?",
                    (client_request_id,),
                )
                row = await cursor.fetchone()
                if not inserted.rowcount:
                    return replay(row)
                if row is None:
                    raise RuntimeError("Failed to fetch persisted data subject request")
                return self._normalize_record(row)
        except DataSubjectRequestConflict:
            raise
        except Exception as exc:  # pragma: no cover - surfaced via callers
            logger.error("DSR intake failed ({})", type(exc).__name__)
            raise

    _VALID_STATUSES = {"pending", "recorded", "executing", "completed", "failed"}

    async def get_request_by_id(self, request_id: int) -> dict[str, Any] | None:
        """Return a single DSR record by primary key, or None if not found."""
        try:
            async with self.db_pool.acquire() as conn:
                if self._is_postgres_backend():
                    row = await conn.fetchrow(
                        "SELECT * FROM data_subject_requests WHERE id = $1",
                        request_id,
                    )
                    return self._normalize_record(row) if row else None

                cursor = await conn.execute(
                    "SELECT * FROM data_subject_requests WHERE id = ?",
                    (request_id,),
                )
                row = await cursor.fetchone()
                return self._normalize_record(row) if row else None
        except Exception as exc:
            logger.error(f"AuthnzDataSubjectRequestsRepo.get_request_by_id failed: {exc}")
            raise

    @contextlib.asynccontextmanager
    async def erasure_guard(self, request_id: int) -> AsyncIterator[Any]:
        """A live connection owns the work, independent of the durable checkpoints.

        Match backup execution's session lock and SQLite sidecar. A slow handler
        cannot lose a lease to a retry, and process exit releases the lock.
        """
        if self._is_postgres_backend():
            key = f"admin-dsr:{request_id}"
            async with self.db_pool.acquire() as conn:
                if not await conn.fetchval("SELECT pg_try_advisory_lock(hashtextextended($1, 0))", key):
                    raise ErasureConflict
                try:
                    yield conn
                finally:
                    await conn.fetchval("SELECT pg_advisory_unlock(hashtextextended($1, 0))", key)
            return

        db_path = self.db_pool._sqlite_fs_path
        memory = not db_path or db_path == ":memory:"
        name = (
            f"file:dsr-{request_id}?mode=memory&cache=shared"
            if memory
            else f"{Path(str(db_path)).resolve()}.dsr-{request_id}.lock"
        )
        async with aiosqlite.connect(name, uri=memory, timeout=0) as guard:
            try:
                await guard.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as exc:
                if (getattr(exc, "sqlite_errorcode", 0) & 255) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                    raise ErasureConflict from exc
                raise
            yield None

    async def update_request_status(
        self,
        request_id: int,
        new_status: str,
        *,
        connection: Any,
        user_id: int,
        categories: list[str],
        completed: dict[str, int] | None = None,
        errors: dict[str, str] | None = None,
        expected_request_type: str = "erasure",
    ) -> dict[str, int]:
        """Claim or checkpoint only the recorded, immutable DSR execution selection.

        Reuse the PostgreSQL session holding the guard. SQLite takes the AuthNZ
        writer only for a short checkpoint, never across a category handler.
        """
        if new_status not in {"executing", "completed", "failed"}:
            raise ValueError("Invalid DSR execution status")
        if expected_request_type not in {"erasure", "export"}:
            raise ValueError("Invalid DSR request type")
        progress_key = expected_request_type
        pg = self._is_postgres_backend()
        if pg and connection is None:
            raise ErasureConflict
        transaction = connection.transaction() if pg else self.db_pool.transaction()
        async with transaction as local:
            if pg:
                row = await connection.fetchrow(
                    "SELECT * FROM data_subject_requests WHERE id = $1 FOR UPDATE", request_id
                )
            else:
                cursor = await local.execute("SELECT * FROM data_subject_requests WHERE id = ?", (request_id,))
                row = await cursor.fetchone()
            record = self._normalize_record(row)
            if (
                record.get("request_type") != expected_request_type
                or record.get("resolved_user_id") != user_id
                or record.get("selected_categories") != categories
                or not categories
                or len(set(categories)) != len(categories)
            ):
                raise ErasureConflict

            previous = record["status"]
            # Public records omit the intake scope. Preserve the stored binding
            # and original requester notes across every execution checkpoint.
            metadata = load_json(row["coverage_metadata"], dict)
            progress = metadata.get(progress_key)
            if previous in {"executing", "failed"} and progress is None:
                # Pre-upgrade attempts have no receipts. They may have already
                # committed side effects or may still have an unguarded writer.
                raise ErasureConflict
            if completed is None:
                if previous not in {"recorded", "failed", "executing"} or new_status != "executing":
                    raise ErasureConflict
            elif previous != "executing":
                raise ErasureConflict

            identity = {"user_id": user_id, "categories": categories}
            if progress is not None and (not isinstance(progress, dict) or progress.get("selection") != identity):
                raise ErasureConflict
            saved = progress.get("completed") if progress else {}
            if not isinstance(saved, dict):
                raise ErasureConflict
            if completed is None:
                completed = saved if expected_request_type == "erasure" else {}
            if (
                (expected_request_type == "erasure" and not saved.items() <= completed.items())
                or not completed.keys() <= set(categories)
                or any(type(n) is not int or n < 0 for n in completed.values())
                or (new_status == "completed" and completed.keys() != set(categories))
            ):
                raise ErasureConflict

            metadata[progress_key] = {"selection": identity, "completed": completed}
            if errors:
                metadata[progress_key]["errors"] = errors
            params = (new_status, json.dumps(metadata), request_id, previous)
            if pg:
                updated = await connection.fetchval(
                    "UPDATE data_subject_requests SET status=$1, coverage_metadata=$2::jsonb "
                    "WHERE id=$3 AND status=$4 RETURNING id", *params,
                )
                if updated is None:
                    raise ErasureConflict
            else:
                cursor = await local.execute(
                    "UPDATE data_subject_requests SET status=?, coverage_metadata=? "
                    "WHERE id=? AND status=?", params,
                )
                if cursor.rowcount != 1:
                    raise ErasureConflict
            return dict(completed)

    async def list_requests(
        self,
        *,
        limit: int,
        offset: int,
        resolved_user_ids: list[int] | None = None,
        org_ids: list[int] | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Return paged request rows ordered newest-first."""
        try:
            if resolved_user_ids is not None and not resolved_user_ids:
                return [], 0
            if org_ids is not None and not org_ids:
                return [], 0

            async with self.db_pool.acquire() as conn:
                if self._is_postgres_backend():
                    where_clauses: list[str] = []
                    params: list[Any] = []

                    if resolved_user_ids is not None:
                        where_clauses.append(f"resolved_user_id = ANY(${len(params) + 1})")
                        params.append([int(value) for value in resolved_user_ids])

                    if org_ids is not None:
                        org_scope_param_index = len(params) + 1
                        # Placeholder index is int-derived; values remain parameterized.
                        org_scope_clause = f"EXISTS (SELECT 1 FROM org_members om WHERE om.user_id = data_subject_requests.resolved_user_id AND om.org_id = ANY(${org_scope_param_index}) AND om.status = 'active')"  # nosec
                        where_clauses.append(org_scope_clause)
                        params.append([int(value) for value in org_ids])

                    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
                    # where_sql is built only from fixed clauses with parameter placeholders.
                    query = f"SELECT * FROM data_subject_requests {where_sql} ORDER BY requested_at DESC, id DESC LIMIT ${len(params) + 1} OFFSET ${len(params) + 2}"  # nosec
                    count_query = f"SELECT COUNT(*) FROM data_subject_requests {where_sql}"  # nosec
                    rows = await conn.fetch(query, *params, limit, offset)
                    total = await conn.fetchval(count_query, *params)
                    return [self._normalize_record(row) for row in rows], int(total or 0)

                where_clauses: list[str] = []
                params: list[Any] = []

                if resolved_user_ids is not None:
                    placeholders = ", ".join(["?"] * len(resolved_user_ids))
                    where_clauses.append(f"resolved_user_id IN ({placeholders})")
                    params.extend(int(value) for value in resolved_user_ids)

                if org_ids is not None:
                    placeholders = ", ".join(["?"] * len(org_ids))
                    # Placeholder count is int-derived; values remain parameterized.
                    org_scope_clause = f"EXISTS (SELECT 1 FROM org_members om WHERE om.user_id = data_subject_requests.resolved_user_id AND om.org_id IN ({placeholders}) AND om.status = 'active')"  # nosec
                    where_clauses.append(org_scope_clause)
                    params.extend(int(value) for value in org_ids)

                where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
                # where_sql is built only from fixed clauses with parameter placeholders.
                query = f"SELECT * FROM data_subject_requests {where_sql} ORDER BY requested_at DESC, id DESC LIMIT ? OFFSET ?"  # nosec
                cursor = await conn.execute(
                    query,
                    (*params, limit, offset),
                )
                rows = await cursor.fetchall()
                count_query = f"SELECT COUNT(*) FROM data_subject_requests {where_sql}"  # nosec
                total_cursor = await conn.execute(
                    count_query,
                    tuple(params),
                )
                total_row = await total_cursor.fetchone()
                total = int(total_row[0]) if total_row else 0
                return [self._normalize_record(row) for row in rows], total
        except Exception as exc:  # pragma: no cover - surfaced via callers
            logger.error(f"AuthnzDataSubjectRequestsRepo.list_requests failed: {exc}")
            raise
