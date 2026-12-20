"""Regression checks for the AuthNZ reset shared by the full security lane."""

from contextlib import asynccontextmanager
from inspect import unwrap
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tldw_Server_API.app.core.Character_Chat import chacha_db_provider
from tldw_Server_API.tests.AuthNZ import conftest as auth_fixtures


@pytest.mark.asyncio
async def test_reset_does_not_start_an_unused_chacha_runtime(request, monkeypatch, fresh_services):
    lookup = Mock(wraps=chacha_db_provider.get_chacha_runtime)
    monkeypatch.setattr(chacha_db_provider, "get_chacha_runtime", lookup)

    async with asynccontextmanager(unwrap(auth_fixtures.reset_singletons))(request):
        assert fresh_services.chacha_runtime is None

    lookup.assert_not_called()
    assert fresh_services.chacha_runtime is None


@pytest.mark.asyncio
async def test_reset_drains_existing_chacha_runtimes_without_premature_close(request, fresh_services):
    before = SimpleNamespace(aclose=AsyncMock(), close_all=Mock())
    during = SimpleNamespace(aclose=AsyncMock(), close_all=Mock())
    fresh_services.chacha_runtime = before

    async with asynccontextmanager(unwrap(auth_fixtures.reset_singletons))(request):
        before.close_all.assert_not_called()
        before.aclose.assert_awaited_once_with()
        assert fresh_services.chacha_runtime is None
        fresh_services.chacha_runtime = during

    during.close_all.assert_not_called()
    during.aclose.assert_awaited_once_with()
    assert fresh_services.chacha_runtime is None
