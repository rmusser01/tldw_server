"""SQLite DSR claims across independent admin deliveries."""

import pytest

from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.tests.helpers.dsr_execution import exercise_execution


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario", ["concurrent", "interrupt", "failure", "mismatch", "legacy_failed", "legacy_executing", "cancel"]
)
async def test_delivery_sqlite(monkeypatch, tmp_path, fresh_services, scenario):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'users_test_dsr.db'}")
    monkeypatch.setenv("TLDW_DB_ALLOWED_BASE_DIRS", str(tmp_path))
    reset_settings()
    await exercise_execution(monkeypatch, scenario)
