from __future__ import annotations

import contextlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.dsr_execution_schema import require_execution_catalog
from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import (
    DSR_BLOCK_CODES,
    DSR_CATEGORIES,
    DsrExecutionError,
    DsrExecutionReceipt,
    FrozenChatSubject,
    _counter,
    execution_json,
    execution_receipt_from_row,
    validate_category_outcome,
)
from tldw_Server_API.app.core.AuthNZ.repos._dual_backend import execute, fetch_all, fetch_one, load_json


@dataclass
class AuthnzDataSubjectRequestsRepo:
    """Repository for AuthNZ data subject request records."""

    db_pool: DatabasePool

    def _is_postgres_backend(self) -> bool:
        """Return True when the current AuthNZ backend is PostgreSQL."""
        return bool(getattr(self.db_pool, "pool", None))

    async def ensure_schema(self) -> None:
        """Ensure the DSR table exists for the current backend."""
        if self._is_postgres_backend():
            from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import (
                ensure_data_subject_requests_table_pg,
            )

            if not await ensure_data_subject_requests_table_pg(self.db_pool):
                raise DsrExecutionError("dsr_execution_catalog_unavailable")
            return

        from pathlib import Path

        from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables

        db_fs_path = getattr(self.db_pool, "_sqlite_fs_path", None) or getattr(self.db_pool, "db_path", None)
        if db_fs_path:
            ensure_authnz_tables(Path(str(db_fs_path)))
        async with self.db_pool.transaction() as conn:
            await require_execution_catalog(conn, postgres=False)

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
    ) -> dict[str, Any]:
        """Persist a request unless the client idempotency key already exists."""
        values = {
            "client_request_id": client_request_id,
            "requester_identifier": requester_identifier,
            "resolved_user_id": resolved_user_id,
            "request_type": request_type,
            "status": status,
            "selected_categories": selected_categories,
            "preview_summary": preview_summary,
            "coverage_metadata": coverage_metadata,
            "requested_by_user_id": requested_by_user_id,
            "notes": notes,
        }
        async with self.db_pool.transaction() as conn:
            row, _created = await self._create_request_on_connection(conn, values)
            if request_type == "erasure" or row["request_type"] == "erasure":
                if (
                    row["resolved_user_id"] != resolved_user_id
                    or row["request_type"] != request_type
                    or row["selected_categories"] != selected_categories
                ):
                    raise DsrExecutionError("dsr_replay_conflict")
            return row

    async def _create_request_on_connection(self, conn: Any, values: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
        """Keep existing request intake on the caller's one AuthNZ transaction."""
        postgres = self._is_postgres_backend()
        now = datetime.now(timezone.utc)
        args = (
            values["client_request_id"],
            values["requester_identifier"],
            values["resolved_user_id"],
            values["request_type"],
            values["status"],
            json.dumps(values["selected_categories"] or []),
            json.dumps(values["preview_summary"] or []),
            json.dumps(values["coverage_metadata"] or {}),
            values["requested_by_user_id"],
            now if postgres else now.isoformat(),
            values["notes"],
        )
        parameters = (
            "?, ?, ?, ?, ?, ?::jsonb, ?::jsonb, ?::jsonb, ?, ?, ?" if postgres else "?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?"
        )
        # Fixed placeholders vary only with the trusted configured backend.
        inserted = await fetch_one(
            conn,
            postgres,
            """INSERT INTO data_subject_requests (
            client_request_id,requester_identifier,resolved_user_id,request_type,status,
            selected_categories,preview_summary,coverage_metadata,requested_by_user_id,requested_at,notes
            ) VALUES ("""  # nosec B608 # fixed placeholders; values are bound
            + parameters
            + ") ON CONFLICT(client_request_id) DO NOTHING RETURNING *",
            args,
            (),
        )
        row = await fetch_one(
            conn,
            postgres,
            "SELECT * FROM data_subject_requests WHERE client_request_id=?" + (" FOR UPDATE" if postgres else ""),  # nosec B608 # fixed lock clause
            (values["client_request_id"],),
            (),
        )
        if row is None:
            raise DsrExecutionError("dsr_request_missing")
        return self._normalize_record(row), inserted is not None

    async def _execution_on_connection(
        self, conn: Any, request_id: int, *, lock: bool = False
    ) -> DsrExecutionReceipt | None:
        postgres = self._is_postgres_backend()
        table = "public.dsr_execution_receipts" if postgres else "dsr_execution_receipts"
        if postgres and lock:
            # All mutation/replay paths take the parent before its receipt.
            await fetch_one(
                conn,
                postgres,
                "SELECT id FROM data_subject_requests WHERE id=? FOR UPDATE",
                (request_id,),
                ("id",),
            )
        # Identifiers and lock clause are fixed internal values.
        row = await fetch_one(
            conn,
            postgres,
            f"SELECT * FROM {table} WHERE request_id=?" + (" FOR UPDATE" if postgres and lock else ""),  # nosec B608 # fixed table and lock
            (request_id,),
            (),
        )
        if row is None:
            return None
        receipt = execution_receipt_from_row(row)
        pool = await fetch_one(
            conn,
            postgres,
            """SELECT kind,original_entity_id,chat_owner_namespace_id
            FROM native_storage_pools WHERE pool_id=?""",
            (receipt.subject.user_pool_id,),
            (),
        )
        if (
            not pool
            or pool["kind"] != "user"
            or pool["original_entity_id"] != receipt.subject.user_id
            or pool["chat_owner_namespace_id"] != receipt.subject.owner_namespace_id
        ):
            raise DsrExecutionError("dsr_subject_authority_mismatch")
        return receipt

    async def record_erasure_request(
        self, *, request_values: Mapping[str, Any], subject: FrozenChatSubject
    ) -> DsrExecutionReceipt:
        """Commit the recorded request and frozen v1 authority together, before execution."""
        fields = {
            "client_request_id",
            "requester_identifier",
            "resolved_user_id",
            "request_type",
            "status",
            "selected_categories",
            "preview_summary",
            "coverage_metadata",
            "requested_by_user_id",
            "notes",
        }
        if (
            not isinstance(request_values, Mapping)
            or set(request_values) != fields
            or not isinstance(subject, FrozenChatSubject)
            or request_values["request_type"] != "erasure"
            or request_values["status"] != "recorded"
            or request_values["resolved_user_id"] != subject.user_id
            or type(request_values["resolved_user_id"]) is not int
            or type(request_values["client_request_id"]) is not str
            or not request_values["client_request_id"]
            or len(request_values["client_request_id"]) > 256
            or type(request_values["requester_identifier"]) is not str
            or type(request_values["selected_categories"]) is not list
            or type(request_values["preview_summary"]) is not list
            or (
                request_values["coverage_metadata"] is not None
                and type(request_values["coverage_metadata"]) is not dict
            )
            or (request_values["notes"] is not None and type(request_values["notes"]) is not str)
        ):
            raise DsrExecutionError("dsr_invalid_request")
        requester = request_values["requested_by_user_id"]
        if requester is not None:
            _counter(requester, minimum=1)
        categories = tuple(request_values["selected_categories"])
        if not categories or any(type(key) is not str or key not in DSR_CATEGORIES for key in categories):
            raise DsrExecutionError("dsr_invalid_categories")
        candidate = DsrExecutionReceipt(
            1, uuid4().hex, subject, categories, 0, "recorded", {key: {"state": "pending"} for key in categories}
        )
        postgres = self._is_postgres_backend()
        async with self.db_pool.transaction() as conn:
            await require_execution_catalog(conn, postgres=postgres)
            request = await fetch_one(
                conn,
                postgres,
                "SELECT * FROM data_subject_requests WHERE client_request_id=?" + (" FOR UPDATE" if postgres else ""),  # nosec B608 # fixed lock clause
                (request_values["client_request_id"],),
                (),
            )
            if request:
                receipt = await self._execution_on_connection(conn, request["id"], lock=True)
                if receipt is None:
                    raise DsrExecutionError("dsr_legacy_receipt_missing")
                if (
                    receipt.subject != subject
                    or receipt.categories != categories
                    or request["request_type"] != "erasure"
                ):
                    raise DsrExecutionError("dsr_replay_conflict")
                return receipt
            pool = await fetch_one(
                conn,
                postgres,
                "SELECT * FROM native_storage_pools WHERE pool_id=?" + (" FOR NO KEY UPDATE" if postgres else ""),  # nosec B608 # fixed lock clause
                (subject.user_pool_id,),
                (),
            )
            if (
                not pool
                or pool["kind"] != "user"
                or pool["user_id"] != subject.user_id
                or pool["original_entity_id"] != subject.user_id
                or pool["retired_at"] is not None
                or pool["chat_owner_namespace_id"] != subject.owner_namespace_id
            ):
                raise DsrExecutionError("dsr_subject_authority_mismatch")
            # No fresh pool creation or namespace rebinding is permitted at this boundary.
            request, created = await self._create_request_on_connection(conn, request_values)
            existing = await self._execution_on_connection(conn, request["id"], lock=True)
            if existing is not None:
                if existing.subject != subject or existing.categories != categories:
                    raise DsrExecutionError("dsr_replay_conflict")
                return existing
            if not created:
                raise DsrExecutionError("dsr_legacy_receipt_missing")
            if request["request_type"] != "erasure" or request["selected_categories"] != list(categories):
                raise DsrExecutionError("dsr_replay_conflict")
            receipt = replace(candidate, request_id=request["id"])
            table = "public.dsr_execution_receipts" if postgres else "dsr_execution_receipts"
            await execute(
                conn,
                postgres,
                f"""INSERT INTO {table}
                (request_id,execution_id,version,subject_json,categories_json,revision,state,outcomes_json)
                VALUES (?, ?, 1, ?, ?, 0, 'recorded', ?)""",  # nosec B608 # fixed table; values are bound
                (
                    receipt.request_id,
                    receipt.execution_id,
                    execution_json(asdict(subject)),
                    execution_json(list(categories)),
                    execution_json({key: dict(value) for key, value in receipt.outcomes.items()}),
                ),
            )
        return receipt

    async def get_execution(self, request_id: int) -> DsrExecutionReceipt | None:
        """Read retained authority; legacy intake has no new-protocol receipt."""
        _counter(request_id, minimum=1)
        async with self.db_pool.transaction() as conn:
            await require_execution_catalog(conn, postgres=self._is_postgres_backend())
            return await self._execution_on_connection(conn, request_id)

    async def _locked_execution(self, conn: Any, request_id: int, expected_revision: int) -> DsrExecutionReceipt:
        _counter(request_id, minimum=1)
        _counter(expected_revision)
        await require_execution_catalog(conn, postgres=self._is_postgres_backend())
        receipt = await self._execution_on_connection(conn, request_id, lock=True)
        if receipt is None:
            raise DsrExecutionError("dsr_legacy_receipt_missing")
        if receipt.revision != expected_revision:
            raise DsrExecutionError("dsr_revision_conflict")
        return receipt

    async def _save_execution(
        self, conn: Any, receipt: DsrExecutionReceipt, *, state: str, outcomes: Mapping[str, Mapping[str, Any]]
    ) -> DsrExecutionReceipt:
        updated = replace(receipt, revision=receipt.revision + 1, state=state, outcomes=outcomes)
        postgres = self._is_postgres_backend()
        table = "public.dsr_execution_receipts" if postgres else "dsr_execution_receipts"
        # The row lock and expected-revision predicate cover the same short transaction.
        rows = await fetch_all(
            conn,
            postgres,
            f"""UPDATE {table} SET revision=?, state=?, outcomes_json=?
            WHERE request_id=? AND revision=? RETURNING request_id""",  # nosec B608 # fixed table; values are bound
            (
                updated.revision,
                updated.state,
                execution_json({key: dict(value) for key, value in updated.outcomes.items()}),
                receipt.request_id,
                receipt.revision,
            ),
            ("request_id",),
        )
        if not rows:
            raise DsrExecutionError("dsr_revision_conflict")
        await execute(
            conn, postgres, "UPDATE data_subject_requests SET status=? WHERE id=?", (state, receipt.request_id)
        )
        return updated

    async def start_execution(self, request_id: int, *, expected_revision: int) -> DsrExecutionReceipt:
        """Publish executing after frozen authority; repeated start preserves observed work."""
        async with self.db_pool.transaction() as conn:
            receipt = await self._locked_execution(conn, request_id, expected_revision)
            if receipt.state == "completed":
                return receipt
            if receipt.state == "failed":
                return receipt
            if receipt.state == "executing":
                return receipt
            return await self._save_execution(conn, receipt, state="executing", outcomes=receipt.outcomes)

    async def claim_category(self, request_id: int, category: str, *, expected_revision: int) -> DsrExecutionReceipt:
        """One pending-category claimant wins; running chat resumes by its retained binding."""
        async with self.db_pool.transaction() as conn:
            receipt = await self._locked_execution(conn, request_id, expected_revision)
            if receipt.state != "executing" or category not in receipt.categories:
                raise DsrExecutionError("dsr_category_not_claimable")
            state = receipt.outcomes[category]["state"]
            if state == "running" and category == "chat_messages":
                return receipt
            if state != "pending":
                raise DsrExecutionError("dsr_category_not_claimable")
            outcomes = dict(receipt.outcomes) | {category: {"state": "running"}}
            return await self._save_execution(conn, receipt, state="executing", outcomes=outcomes)

    async def acknowledge_category(
        self, request_id: int, category: str, *, expected_revision: int, outcome: Mapping[str, Any]
    ) -> DsrExecutionReceipt:
        """Retain a bounded result; chat proof is verified by the trusted caller outside AuthNZ."""
        result = validate_category_outcome(category, outcome)
        async with self.db_pool.transaction() as conn:
            receipt = await self._locked_execution(conn, request_id, expected_revision)
            if (
                receipt.state not in {"executing", "failed"}
                or category not in receipt.categories
                or not (
                    receipt.outcomes[category]["state"] == "running"
                    or (category == "chat_messages" and receipt.outcomes[category]["state"] == "blocked_unknown")
                )
            ):
                raise DsrExecutionError("dsr_category_not_running")
            outcomes = dict(receipt.outcomes) | {category: {"state": "acknowledged", **result}}
            state = "failed" if any(value["state"] == "blocked_unknown" for value in outcomes.values()) else "executing"
            return await self._save_execution(conn, receipt, state=state, outcomes=outcomes)

    async def block_category(
        self, request_id: int, category: str, *, expected_revision: int, code: str
    ) -> DsrExecutionReceipt:
        """Persist an explicit blocker without recording exception text or content."""
        if type(code) is not str or code not in DSR_BLOCK_CODES:
            raise DsrExecutionError("dsr_invalid_blocker")
        async with self.db_pool.transaction() as conn:
            receipt = await self._locked_execution(conn, request_id, expected_revision)
            if (
                receipt.state != "executing"
                or category not in receipt.categories
                or receipt.outcomes[category]["state"] != "running"
            ):
                raise DsrExecutionError("dsr_category_not_running")
            outcomes = dict(receipt.outcomes) | {category: {"state": "blocked_unknown", "code": code}}
            return await self._save_execution(conn, receipt, state="failed", outcomes=outcomes)

    async def list_recoverable_executions(
        self, *, after_request_id: int, limit: int
    ) -> tuple[DsrExecutionReceipt, ...]:
        """Read-only bounded original-authority discovery; running alone proves no lost outcome."""
        _counter(after_request_id)
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise DsrExecutionError("dsr_invalid_page")
        postgres = self._is_postgres_backend()
        table = "public.dsr_execution_receipts" if postgres else "dsr_execution_receipts"
        async with self.db_pool.transaction() as conn:
            await require_execution_catalog(conn, postgres=postgres)
            rows = await fetch_all(
                conn,
                postgres,
                f"SELECT request_id FROM {table} WHERE request_id>? AND state!='completed' ORDER BY request_id LIMIT ?",  # nosec B608 # fixed table; values are bound
                (after_request_id, limit),
                ("request_id",),
            )
            result = []
            for row in rows:
                receipt = await self._execution_on_connection(conn, row["request_id"], lock=True)
                if receipt is not None and receipt.state != "completed":
                    result.append(receipt)
            return tuple(result)

    async def complete_execution(self, request_id: int, *, expected_revision: int) -> DsrExecutionReceipt:
        """Complete the receipt and request atomically only after every acknowledgment."""
        async with self.db_pool.transaction() as conn:
            receipt = await self._locked_execution(conn, request_id, expected_revision)
            if any(receipt.outcomes[key]["state"] != "acknowledged" for key in receipt.categories):
                raise DsrExecutionError("dsr_categories_incomplete")
            if receipt.state == "completed":
                return receipt
            if receipt.state != "executing":
                raise DsrExecutionError("dsr_execution_not_running")
            return await self._save_execution(conn, receipt, state="completed", outcomes=receipt.outcomes)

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

    async def update_request_status(
        self,
        request_id: int,
        new_status: str,
        *,
        notes: str | None = None,
    ) -> dict[str, Any] | None:
        """Update the status (and optionally notes) of a DSR record.

        Returns the updated record as a dict, or None if *request_id* does not
        exist.  Raises ``ValueError`` when *new_status* is not one of the
        recognised lifecycle states.
        """
        if new_status not in self._VALID_STATUSES:
            raise ValueError(
                f"Invalid DSR status '{new_status}'. Must be one of: {', '.join(sorted(self._VALID_STATUSES))}"
            )

        try:
            async with self.db_pool.transaction() as conn:
                await require_execution_catalog(conn, postgres=self._is_postgres_backend())
                if await self._execution_on_connection(conn, request_id, lock=True) is not None:
                    raise DsrExecutionError("dsr_execution_cas_required")
                if self._is_postgres_backend():
                    if notes is not None:
                        row = await conn.fetchrow(
                            "UPDATE data_subject_requests SET status = $1, notes = $2 WHERE id = $3 RETURNING *",
                            new_status,
                            notes,
                            request_id,
                        )
                    else:
                        row = await conn.fetchrow(
                            "UPDATE data_subject_requests SET status = $1 WHERE id = $2 RETURNING *",
                            new_status,
                            request_id,
                        )
                    return self._normalize_record(row) if row else None

                if notes is not None:
                    await conn.execute(
                        "UPDATE data_subject_requests SET status = ?, notes = ? WHERE id = ?",
                        (new_status, notes, request_id),
                    )
                else:
                    await conn.execute(
                        "UPDATE data_subject_requests SET status = ? WHERE id = ?",
                        (new_status, request_id),
                    )
                cursor = await conn.execute(
                    "SELECT * FROM data_subject_requests WHERE id = ?",
                    (request_id,),
                )
                row = await cursor.fetchone()
                return self._normalize_record(row) if row else None
        except ValueError:
            raise
        except Exception as exc:
            logger.error(f"AuthnzDataSubjectRequestsRepo.update_request_status failed: {exc}")
            raise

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
