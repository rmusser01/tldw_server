"""Telegram retention under SQLite AuthNZ."""

import pytest

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.tests.helpers.telegram_retention import check_retry, check_window

pytestmark = pytest.mark.asyncio


@pytest.fixture
async def telegram_pool(tmp_path, monkeypatch, fresh_services):
    """Use the project pool on a fresh SQLite database."""
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'users.db'}")
    reset_settings()
    pool = await get_db_pool()
    assert pool.pool is None
    yield pool
    reset_settings()


async def test_telegram_window_sqlite(telegram_pool):
    await check_window(telegram_pool)


async def test_telegram_retry_sqlite(telegram_pool, monkeypatch):
    await check_retry(telegram_pool, monkeypatch)
