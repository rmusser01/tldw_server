"""PostgreSQL DSR claims across independent admin deliveries."""

import pytest

from tldw_Server_API.tests.helpers.dsr_execution import exercise_execution


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario", ["concurrent", "interrupt", "failure", "mismatch", "legacy_failed", "legacy_executing", "cancel"]
)
async def test_delivery_postgres(monkeypatch, isolated_test_environment, scenario):
    await exercise_execution(monkeypatch, scenario)
