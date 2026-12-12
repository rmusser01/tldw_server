"""Check scoped history and delivery ownership on sqlite."""

import pytest

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.tests.helpers.admin_run_contract import check_attempts, check_history, check_replay, check_upgrade


@pytest.fixture
async def sqlite_pool(tmp_path, monkeypatch, fresh_services):
    """Isolate the SQLite runs from any configured auth database."""
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'auth.db'}")
    reset_settings()
    return await get_db_pool()


pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


async def test_exact_domain_history_sqlite(sqlite_pool) -> None:
    await check_history(sqlite_pool)


@pytest.mark.parametrize("kind", ["rotation", "validation"])
async def test_completed_run_replay_sqlite(sqlite_pool, kind, monkeypatch) -> None:
    await check_replay(sqlite_pool, kind, monkeypatch)


@pytest.mark.parametrize("kind", ["rotation", "validation"])
async def test_run_attempt_ownership_sqlite(sqlite_pool, kind, tmp_path, monkeypatch) -> None:
    await check_attempts(sqlite_pool, kind, tmp_path, monkeypatch)


async def test_ensure_upgrades_existing_runs_sqlite(sqlite_pool) -> None:
    await check_upgrade(sqlite_pool)
