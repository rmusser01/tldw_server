"""Telegram retention under PostgreSQL AuthNZ."""

import pytest

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.tests.helpers.telegram_retention import check_retry, check_window

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


async def test_telegram_window_postgres(isolated_test_environment):
    pool = await get_db_pool()
    assert pool.pool is not None
    await check_window(pool)


async def test_telegram_retry_postgres(isolated_test_environment, monkeypatch):
    pool = await get_db_pool()
    assert pool.pool is not None
    await check_retry(pool, monkeypatch)
