"""Admin CSV output must preserve cell boundaries and literal spreadsheet text."""

import csv
from decimal import Decimal
from io import StringIO
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.services import admin_usage_service as usage

pytestmark = pytest.mark.unit


def _row(text: str) -> dict[str, str]:
    """Require one complete record, including any quoted returns and newlines."""
    (row,) = csv.DictReader(StringIO(text, newline=""), strict=True)
    assert None not in row
    return row


async def test_llm_usage_exports_literal_text_and_quoted_carriage_returns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(usage.admin_scope_service, "get_admin_org_ids", AsyncMock(return_value=None))
    diagnostic = '~~~\r\n=sample, "text"\n~~~'
    record = (
        1,
        "today",
        2,
        3,
        diagnostic,
        " \t+op",
        "one\rtwo",
        "\u2003=SUM(1,2)",
        200,
        -12,
        2,
        3,
        5,
        Decimal("-0.25"),
        1,
        1,
        1,
        None,
        "safe",
        "USD",
        1,
        "@request",
    )
    # A bare mock also exposes fetch(), so the report reader would bypass the SQLite cursor.
    db = SimpleNamespace(_is_sqlite=True, execute=AsyncMock())
    db.execute.return_value.fetchall.return_value = [record]
    result = await usage.export_llm_usage_csv(
        principal=AsyncMock(),
        db=db,
        user_id=None,
        provider=None,
        model=None,
        operation=None,
        status_code=None,
        start=None,
        end=None,
        limit=1,
        org_id=None,
    )
    row = _row(result)
    assert row["endpoint"] == diagnostic
    assert row["operation"] == "' \t+op"
    assert row["provider"] == "one\rtwo"
    assert row["model"] == "'\u2003=SUM(1,2)"
    assert row["request_id"] == "'@request"
    assert row["latency_ms"] == "-12"
    assert row["total_cost_usd"] == "-0.25"
    assert row["billable_input_tokens"] == ""


@pytest.mark.parametrize("daily", [True, False])
async def test_usage_summary_export_preserves_native_negative_numbers(
    monkeypatch: pytest.MonkeyPatch, daily: bool
) -> None:
    rows = [{"user_id": "  -user", "requests": -7, "day": "today"}]
    options = {"db": object(), "org_ids": None, "start": None, "end": None, "limit": 1}
    if daily:
        monkeypatch.setattr(usage, "fetch_usage_daily", AsyncMock(return_value=(rows, 1, False)))
        text = await usage.export_usage_daily_csv_text(user_id=None, **options)
    else:
        monkeypatch.setattr(usage, "fetch_usage_top", AsyncMock(return_value=rows))
        text = await usage.export_usage_top_csv_text(metric="requests", **options)
    row = _row(text)
    assert row["user_id"] == "'  -user"
    assert row["requests"] == "-7"
    assert row["bytes_in_total"] == ""
