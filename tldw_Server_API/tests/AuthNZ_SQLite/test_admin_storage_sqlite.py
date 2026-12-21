"""SQLite admin storage compatibility after repeat AuthNZ setup."""
from pathlib import Path

import pytest

from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.tests.helpers.admin_storage import exercise_admin_storage


@pytest.mark.integration
@pytest.mark.asyncio
async def test_admin_storage_sqlite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fresh_services) -> None:
    """Run admin operations against a new SQLite database."""
    monkeypatch.setenv("AUTH_MODE", "single_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'users.db'}")
    reset_settings()
    await exercise_admin_storage(monkeypatch, postgres=False)
