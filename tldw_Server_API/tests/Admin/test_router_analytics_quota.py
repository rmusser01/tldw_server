"""Compare filtered admin quota reports with whole-key budget enforcement."""

from datetime import datetime, timedelta, timezone

import pytest

from tldw_Server_API.app.core.AuthNZ import virtual_keys
from tldw_Server_API.app.core.AuthNZ.membership_writer import TrustedMembershipReason, TrustedMembershipWriteContext
from tldw_Server_API.app.core.AuthNZ.orgs_teams import add_org_member
from tldw_Server_API.app.core.AuthNZ.repos import usage_repo
from tldw_Server_API.app.core.AuthNZ.repos._dual_backend import execute, fetch_value
from tldw_Server_API.app.services import admin_router_analytics_service as analytics
from tldw_Server_API.tests.Admin.test_admin_api_key_inventory_scope import directory as directory

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
NOW = datetime(2025, 5, 10, 12, 0, 0, 500000, tzinfo=timezone.utc)
URL = "/api/v1/admin/router-analytics/quota"


class Clock(datetime):
    """Freeze the repository's rolling cutoff at the report timestamp."""

    @classmethod
    def now(cls, tz=None):
        return NOW.astimezone(tz)


@pytest.fixture
async def budgets(directory, monkeypatch):
    client, principal, (first, second), keys, pool = directory
    monkeypatch.setattr(analytics, "_utcnow", lambda: NOW)
    monkeypatch.setattr(usage_repo, "datetime", Clock)
    monkeypatch.setattr(virtual_keys, "_utc_today", NOW.date)
    pg = pool.pool is not None
    key, other = int(keys[2]), int(keys[3])
    async with pool.transaction() as conn:
        owner = await fetch_value(conn, pg, "SELECT user_id FROM api_keys WHERE id = ?", [key])
        outsider = await fetch_value(conn, pg, "SELECT user_id FROM api_keys WHERE id = ?", [other])
        await execute(
            conn,
            pg,
            """
            UPDATE api_keys SET is_virtual = TRUE, llm_budget_day_tokens = 100, llm_budget_day_usd = 1,
            llm_budget_month_tokens = 150, llm_budget_month_usd = 2 WHERE id = ?
        """,
            [key],
        )
        for stamp, user, identifier, provider, model, tokens, cost in (
            (NOW - timedelta(minutes=1), owner, key, "one", "a", 60, 0.5),
            (NOW - timedelta(minutes=2), owner, key, "two", "b", 60, 0.5),
            (NOW - timedelta(days=30), owner, key, "two", "c", 30, 0.25),
            (NOW - timedelta(days=30, milliseconds=100), owner, key, "one", "a", 500, 10),
            (NOW - timedelta(minutes=2), outsider, other, "one", "a", 900, 9),
        ):
            await execute(
                conn,
                pg,
                """
                INSERT INTO llm_usage_log(ts, user_id, key_id, provider, model, total_tokens, total_cost_usd)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
                [
                    stamp.replace(tzinfo=None) if pg else stamp.isoformat(),
                    user,
                    identifier,
                    provider,
                    model,
                    tokens,
                    cost,
                ],
            )
    await add_org_member(
        org_id=second,
        user_id=owner,
        context=TrustedMembershipWriteContext(trusted_reason=TrustedMembershipReason.BOOTSTRAP),
    )
    return client, principal, first, second, key, pool


async def test_display_filters_do_not_discount_key_budgets(budgets, monkeypatch):
    client, principal, first, second, key, _ = budgets

    async def managed_orgs(_principal):
        return [first, second]

    monkeypatch.setattr(analytics.admin_scope_service, "get_admin_org_ids", managed_orgs)
    admission = await virtual_keys.is_key_over_budget(key)
    assert admission["over"] and admission["day"]["tokens"] == 120 and admission["month"]["tokens"] == 150
    for filters, selected in (({}, 120), ({"provider": "one"}, 60), ({"model": "a"}, 60)):
        response = await client.get(URL, params={"range": "1h", "token_id": key, **filters})
        assert response.status_code == 200, response.text
        (row,) = response.json()["items"]
        assert row["total_tokens"] == selected and row["requests"] == selected // 60
        assert row["over_budget"] == admission["over"]
        for window in ("day", "month"):
            for unit in ("tokens", "usd"):
                metric = row[f"{window}_{unit}"]
                assert metric["used"] == admission[window][unit]
                assert metric["exceeded"] == (metric["used"] >= metric["limit"])


async def test_scoped_report_excludes_keys_of_suspended_members(budgets):
    client, principal, first, _, key, _ = budgets
    principal.roles, principal.permissions = ["user"], ["*"]
    response = await client.get(URL, params={"range": "1h", "provider": "one", "org_id": first})
    assert response.status_code == 200, response.text
    assert [row["key_id"] for row in response.json()["items"]] == [key]


async def test_zero_budget_is_a_limit_without_a_percentage(budgets):
    client, _, _, _, key, pool = budgets
    async with pool.transaction() as conn:
        await execute(
            conn,
            pool.pool is not None,
            """
            UPDATE api_keys SET llm_budget_day_tokens = 0, llm_budget_month_tokens = NULL,
            llm_budget_day_usd = NULL, llm_budget_month_usd = NULL WHERE id = ?
        """,
            [key],
        )
    response = await client.get(URL, params={"token_id": key})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["summary"]["budgeted_keys"] == result["summary"]["keys_over_budget"] == 1
    assert result["items"][0]["day_tokens"]["utilization_pct"] is None
