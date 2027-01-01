"""Audit cleanup must work under strict warning policies in mixed pytest sessions."""

import sys
from contextlib import asynccontextmanager, contextmanager
from inspect import unwrap
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tldw_Server_API.app.api.v1.API_Deps import Audit_DB_Deps
from tldw_Server_API.tests.AuthNZ import conftest as auth_fixtures


@pytest.mark.asyncio
@pytest.mark.filterwarnings("error:Global shutdown is deprecated:DeprecationWarning")
async def test_reset_awaits_audit_registry_before_and_after_test(request, monkeypatch):
    shutdown = AsyncMock(wraps=Audit_DB_Deps.shutdown_all_audit_services)
    monkeypatch.setattr(Audit_DB_Deps, "shutdown_all_audit_services", shutdown)

    async with asynccontextmanager(unwrap(auth_fixtures.reset_singletons))(request):
        shutdown.assert_awaited_once_with()

    assert shutdown.await_count == 2  # nosec B101 -- pytest checks both fixture boundaries.


@pytest.mark.asyncio
async def test_reset_teardown_uses_loaded_app_cleanup(request, monkeypatch):
    cleanup = Mock(wraps=auth_fixtures._clear_loaded_app_overrides)
    with monkeypatch.context() as patch:
        async with asynccontextmanager(unwrap(auth_fixtures.reset_singletons))(request):
            patch.setitem(sys.modules, "tldw_Server_API.app.main", None)
            patch.setattr(auth_fixtures, "_clear_loaded_app_overrides", cleanup)
        cleanup.assert_called_once_with()


def test_override_cleanup_does_not_import_an_absent_app(monkeypatch):
    with monkeypatch.context() as patch:
        with contextmanager(unwrap(auth_fixtures.clear_app_overrides))():
            patch.setitem(sys.modules, "tldw_Server_API.app.main", None)


def test_override_cleanup_finds_the_app_loaded_during_the_test(monkeypatch):
    overrides = {object(): object()}
    module = SimpleNamespace(app=SimpleNamespace(dependency_overrides=overrides))
    with monkeypatch.context() as patch:
        with contextmanager(unwrap(auth_fixtures.clear_app_overrides))():
            patch.setitem(sys.modules, "tldw_Server_API.app.main", module)

    assert not overrides  # nosec B101 -- pytest verifies the live override mapping is cleared.
