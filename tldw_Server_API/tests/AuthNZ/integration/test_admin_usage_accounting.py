"""Check admin reads against the production schema and accounting writers."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest

from tldw_Server_API.tests.AuthNZ.integration.test_database_runtime_selection import _run_runtime, _runtime_env

pytestmark = pytest.mark.integration


async def read_reports() -> dict:
    """Write equal-token calls at distinct prices, with overlapping memberships."""
    from tldw_Server_API.app.core.AuthNZ.api_key_manager import APIKeyManager
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
    from tldw_Server_API.app.core.AuthNZ.initialize import bootstrap_single_user_profile, setup_database
    from tldw_Server_API.app.core.AuthNZ.orgs_teams import create_organization
    from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
    from tldw_Server_API.app.core.AuthNZ.repos.provider_usage_reservations_repo import (
        BillingScope,
        ProviderUsageReservation,
        ReservationActuals,
    )
    from tldw_Server_API.app.core.AuthNZ.repos.usage_repo import AuthnzUsageRepo
    from tldw_Server_API.app.core.AuthNZ.settings import get_settings
    from tldw_Server_API.app.core.Usage.usage_tracker import log_llm_usage
    from tldw_Server_API.app.services.admin_system_service import get_system_stats
    from tldw_Server_API.app.services.admin_usage_service import get_cost_attribution

    await setup_database()
    await bootstrap_single_user_profile()
    pool = await get_db_pool()
    try:
        user = get_settings().SINGLE_USER_FIXED_ID
        principal = AuthPrincipal(kind="user", user_id=user, roles=["admin"])
        first = (await create_organization(name="First", owner_user_id=user))["id"]
        second = (await create_organization(name="Second", owner_user_id=user))["id"]
        key = await APIKeyManager(pool).create_virtual_key(user_id=user, org_id=second, name="report")

        async def chat(model: str, cost: float, key_id: int | None = None) -> None:
            await log_llm_usage(
                user_id=user,
                key_id=key_id,
                endpoint="/chat/completions",
                operation="chat",
                provider="openrouter",
                model=model,
                status=200,
                latency_ms=1,
                prompt_tokens=10,
                completion_tokens=5,
                usage_metadata={"cost": cost},
            )

        await chat("small", 0.000012, key["id"])
        await chat("large", 0.23)
        # Control only the writer clock. All usage goes through the normal writers.
        for days in (-2, -8, 1):
            clock = (
                f"(CURRENT_TIMESTAMP AT TIME ZONE 'UTC') + INTERVAL '{days} days'"
                if pool.pool
                else f"datetime('now', '{days} days')"
            )
            with patch.object(AuthnzUsageRepo, "_usage_log_clock_sql", return_value=clock):
                await chat("large", 0.23, key["id"])

        reservation = ProviderUsageReservation(
            execution_id=str(uuid4()),
            user_id=user,
            active_team_id=None,
            active_organization_id=first,
            billing_scope=BillingScope("org", first),
            provider="openai",
            model="org-model",
            reserved_input_tokens=10,
            reserved_output_tokens=5,
            reserved_cost_units=100_000_000,
        )
        async with pool.transaction() as db:
            await AuthnzUsageRepo(pool).insert_mcp_completion_usage(
                db,
                reservation,
                ReservationActuals(10, 5, 100_000_000),
                estimated=True,
            )
        async with pool.acquire() as db:
            stats = await get_system_stats(db)
            by_user = await get_cost_attribution(principal=principal, db=db)
            by_org = await get_cost_attribution(principal=principal, db=db, group_by="org")
            with patch("tldw_Server_API.app.services.admin_scope_service.get_admin_org_ids", return_value=[second]):
                scoped = await get_cost_attribution(principal=principal, db=db)
            return {
                "scoped": scoped["items"],
                "today": stats.tokens_today.model_dump() if stats.tokens_today else None,
                "user": by_user["items"],
                "org": by_org["items"],
                "first": first,
                "second": second,
            }
    finally:
        await reset_db_pool()


@pytest.mark.parametrize("backend", ["sqlite", pytest.param("postgresql", marks=pytest.mark.postgres)])
def test_admin_usage_reads_accounting_writers(backend: str, request: pytest.FixtureRequest, tmp_path: Path) -> None:
    """Use migrated databases, with no direct test inserts into usage tables."""
    url = (
        str(request.getfixturevalue("pg_temp_db")["dsn"])
        if backend == "postgresql"
        else f"sqlite:///{tmp_path}/users.db"
    )
    env = _runtime_env(tmp_path, url, backend=backend)
    env.update(LLM_USAGE_ENABLED="true", SINGLE_USER_FIXED_ID="1055")
    result = _run_runtime(
        tmp_path,
        env,
        "import asyncio, json\n"
        "from tldw_Server_API.tests.AuthNZ.integration.test_admin_usage_accounting import read_reports\n"
        "print('RUNTIME_RESULT=' + json.dumps(asyncio.run(read_reports())))",
    )
    assert result["today"] == {"prompt": 30, "completion": 15, "total": 45}
    assert result["user"] == [
        {
            "entity_id": 1055,
            "request_count": 4,
            "prompt_tokens": 40,
            "completion_tokens": 20,
            "total_tokens": 60,
            "estimated_cost_usd": pytest.approx(0.560012),
        }
    ]
    assert result["scoped"] == [
        {
            "entity_id": 1055,
            "request_count": 2,
            "prompt_tokens": 20,
            "completion_tokens": 10,
            "total_tokens": 30,
            "estimated_cost_usd": pytest.approx(0.230012),
        }
    ]
    assert [
        (r["entity_id"], r["request_count"], r["total_tokens"], r["estimated_cost_usd"]) for r in result["org"]
    ] == [
        (result["second"], 2, 30, pytest.approx(0.230012)),
        (result["first"], 1, 15, pytest.approx(0.1)),
    ]
