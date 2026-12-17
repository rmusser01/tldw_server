"""Native PostgreSQL coverage for administrative risk settings."""

import asyncio

import pytest

from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_authnz_core_tables_pg
from tldw_Server_API.app.services import admin_settings_service as service

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
async def test_bootstrap_and_concurrent_risk_weights(test_db_pool, monkeypatch):
    async def get_pool():
        return test_db_pool

    monkeypatch.setattr(service, "_ensure_admin_settings_table", get_pool)
    assert await ensure_authnz_core_tables_pg(test_db_pool)
    assert (await service.get_risk_weights())["mfa_adoption"] == {"weight": 3, "cap": 40}
    await asyncio.gather(
        service.set_risk_weights({"mfa_adoption": {"weight": 8}}),
        service.set_risk_weights({"mfa_adoption": {"cap": 19}}),
        service.set_risk_weights({"api_key_age": {"cap": 120}}),
    )
    assert await ensure_authnz_core_tables_pg(test_db_pool)
    stored = await service.get_risk_weights()
    assert stored["mfa_adoption"] == {"weight": 8, "cap": 19}
    assert stored["api_key_age"] == {"weight": 2, "cap": 100}
