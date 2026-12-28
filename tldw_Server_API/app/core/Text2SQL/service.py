"""Core Text2SQL orchestration service."""

from __future__ import annotations

import time
from typing import Any

from .result_budget import MAX_CELL_CHARS, normalize_budgeted_row
from .sql_guard import SqlGuard

MAX_ROWS = 500


def _resolve_max_rows(requested_max_rows: int | None, guard: SqlGuard) -> int:
    try:
        value = int(requested_max_rows or guard.default_limit)
    except (TypeError, ValueError):
        value = guard.default_limit
    if value <= 0:
        value = guard.default_limit
    return min(value, MAX_ROWS, guard.max_limit)


class Text2SQLCoreService:
    """Generate SQL from NL query, enforce policy, and execute safely."""

    def __init__(self, *, generator: Any, executor: Any, guard: SqlGuard | None = None) -> None:
        self.generator = generator
        self.executor = executor
        self.guard = guard or SqlGuard(default_limit=100, max_limit=MAX_ROWS)

    async def generate_and_execute(
        self,
        *,
        query: str,
        target_id: str,
        timeout_ms: int = 5000,
        max_rows: int | None = None,
    ) -> dict[str, Any]:
        start = time.perf_counter()
        generated = await self.generator.generate(query=query, target_id=target_id)
        sql = generated.get("sql") if isinstance(generated, dict) else None
        if not isinstance(sql, str) or not sql.strip():
            raise ValueError("SQL generator must return a non-empty 'sql' string")

        applied_max_rows = _resolve_max_rows(max_rows, self.guard)
        guarded = self.guard.validate_and_rewrite(
            sql, row_budget=applied_max_rows, dialect=getattr(self.executor, "dialect", None)
        )
        out = await self.executor.execute(guarded.sql, timeout_ms=timeout_ms, max_rows=applied_max_rows)

        raw_rows = out.get("rows", [])
        if not isinstance(raw_rows, list):
            raw_rows = []
        rows_before_budget = len(raw_rows)
        executor_truncated = bool(out.get("rows_truncated", out.get("truncated", False)))
        rows_truncated = executor_truncated or rows_before_budget > applied_max_rows
        bounded_rows = raw_rows[:applied_max_rows]

        budgeted_rows: list[Any] = []
        cells_truncated = int(out.get("cells_truncated", 0))
        for row in bounded_rows:
            normalized_row, truncated_count = normalize_budgeted_row(row)
            cells_truncated += int(truncated_count)
            budgeted_rows.append(normalized_row)

        return {
            "sql": guarded.sql,
            "columns": out["columns"],
            "rows": budgeted_rows,
            "row_count": len(budgeted_rows),
            "row_count_total": None if executor_truncated else rows_before_budget,
            "duration_ms": int((time.perf_counter() - start) * 1000),
            "guardrail": {
                "limit_injected": guarded.limit_injected,
                "limit_clamped": guarded.limit_clamped,
                "result_budget": {
                    "applied_max_rows": applied_max_rows,
                    "max_cell_chars": MAX_CELL_CHARS,
                    "rows_truncated": rows_truncated,
                    "cells_truncated": cells_truncated,
                },
            },
            "truncated": rows_truncated or cells_truncated > 0,
            "target_id": target_id,
        }
