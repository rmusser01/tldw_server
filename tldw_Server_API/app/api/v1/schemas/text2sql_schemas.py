"""Pydantic schemas for Text2SQL API endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from tldw_Server_API.app.core.Text2SQL.explicit_sql import SQL_INPUT_DESCRIPTION


class Text2SQLRequest(BaseModel):
    """Request payload for text2sql query execution."""

    query: str = Field(..., min_length=1, description=SQL_INPUT_DESCRIPTION)
    target_id: str = Field(..., min_length=1, description="Approved SQL target identifier")
    max_rows: int = Field(default=100, ge=1, le=1000)
    timeout_ms: int = Field(default=5000, ge=100, le=30000)
    include_sql: bool = Field(default=True, description="Whether to include executed SQL in response")


class Text2SQLResultBudget(BaseModel):
    """Applied response limits, omitted rows and shortened text cells."""

    applied_max_rows: int
    max_cell_chars: int
    rows_truncated: bool
    cells_truncated: int


class Text2SQLGuardrail(BaseModel):
    """Guardrail metadata describing SQL rewrite decisions."""

    limit_injected: bool = False
    limit_clamped: bool = False
    result_budget: Text2SQLResultBudget | None = None


class Text2SQLResponse(BaseModel):
    """Response payload for text2sql query execution."""

    sql: str
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    duration_ms: int
    target_id: str
    guardrail: Text2SQLGuardrail = Field(default_factory=Text2SQLGuardrail)
    truncated: bool = False
