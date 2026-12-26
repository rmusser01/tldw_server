from __future__ import annotations

import importlib
import sys

import pytest


pytestmark = pytest.mark.unit


def _import_shutdown_auth_db_pool():
    sys.modules.pop("tldw_Server_API.app.services.shutdown_auth_db_pool", None)
    return importlib.import_module("tldw_Server_API.app.services.shutdown_auth_db_pool")


@pytest.mark.asyncio
async def test_shutdown_auth_db_pool_closes_pool_when_not_in_pytest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shutdown_pool = _import_shutdown_auth_db_pool()
    calls: list[str] = []

    class _DBPool:
        async def close(self) -> None:
            calls.append("close")

    monkeypatch.setattr(shutdown_pool, "is_explicit_pytest_runtime", lambda: False)
    await shutdown_pool.shutdown_auth_db_pool(
        db_pool=_DBPool(),
        guard_exceptions=(RuntimeError,),
    )

    assert calls == ["close"]


@pytest.mark.asyncio
async def test_shutdown_auth_db_pool_skips_close_in_pytest(monkeypatch: pytest.MonkeyPatch) -> None:
    shutdown_pool = _import_shutdown_auth_db_pool()
    calls: list[str] = []

    class _DBPool:
        async def close(self) -> None:
            calls.append("close")

    monkeypatch.setattr(shutdown_pool, "is_explicit_pytest_runtime", lambda: True)
    await shutdown_pool.shutdown_auth_db_pool(
        db_pool=_DBPool(),
        guard_exceptions=(RuntimeError,),
    )

    assert calls == []


@pytest.mark.asyncio
async def test_shutdown_auth_db_pool_handles_guard_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    shutdown_pool = _import_shutdown_auth_db_pool()

    class _DBPool:
        async def close(self) -> None:
            raise RuntimeError("boom")

    monkeypatch.setattr(shutdown_pool, "is_explicit_pytest_runtime", lambda: False)
    await shutdown_pool.shutdown_auth_db_pool(
        db_pool=_DBPool(),
        guard_exceptions=(RuntimeError,),
    )
