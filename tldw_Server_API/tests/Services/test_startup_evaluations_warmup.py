from __future__ import annotations

import importlib
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Evaluations import connection_pool
from tldw_Server_API.app.services.shutdown_evaluations_resources import shutdown_evaluations_resources


pytestmark = pytest.mark.unit


def _import_startup_evaluations_warmup():
    sys.modules.pop("tldw_Server_API.app.services.startup_evaluations_warmup", None)
    return importlib.import_module("tldw_Server_API.app.services.startup_evaluations_warmup")


class _FakeLogger:
    def __init__(self) -> None:
        self.info_messages: list[str] = []
        self.exception_messages: list[str] = []

    def info(self, message: str) -> None:
        self.info_messages.append(str(message))

    def exception(self, message: str) -> None:
        self.exception_messages.append(str(message))


@pytest.fixture
def pool_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Exercise the real SQLite compatibility pool only inside this test."""
    path = tmp_path / "compatibility.db"
    monkeypatch.setattr(DatabasePaths, "get_evaluations_db_path", staticmethod(lambda *_: path))
    monkeypatch.setattr(connection_pool, "get_config", lambda *_: {"pool_size": 1})
    connection_pool.shutdown_evaluations_pool_if_initialized()
    try:
        yield path
    finally:
        connection_pool.shutdown_evaluations_pool_if_initialized()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
@pytest.mark.parametrize("enabled,test_mode", [(True, False), (False, False), (True, True)])
async def test_only_enabled_non_test_startup_warms_webhooks(
    monkeypatch: pytest.MonkeyPatch, pool_path: Path, backend: str, enabled: bool, test_mode: bool
) -> None:
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", backend)
    warmup = _import_startup_evaluations_warmup()
    logger = _FakeLogger()
    webhooks = Mock()
    constructor = Mock(wraps=connection_pool.EvaluationsConnectionManager)
    monkeypatch.setattr(connection_pool, "EvaluationsConnectionManager", constructor)
    monkeypatch.setattr(warmup, "_warm_evaluations_webhook_manager", webhooks)

    for _ in range(2):
        warmup.warm_lazy_evaluations_managers(
            route_enabled=lambda name: enabled and name == "evaluations",
            logger=logger,
            startup_guard_exceptions=(RuntimeError,),
            test_mode=test_mode,
        )
        await shutdown_evaluations_resources(import_exceptions=(ImportError,))

    constructor.assert_not_called()
    assert not pool_path.exists()
    expected_webhooks = 2 if (enabled and not test_mode and backend == "sqlite") else 0
    expected_logs = 2 if (enabled and not test_mode) else 0
    assert webhooks.call_count == expected_webhooks
    assert len(logger.info_messages) == expected_logs
    assert logger.exception_messages == []


@pytest.mark.asyncio
async def test_postgres_startup_does_not_create_sqlite_webhook_db(
    monkeypatch: pytest.MonkeyPatch, pool_path: Path
) -> None:
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgres")
    warmup = _import_startup_evaluations_warmup()
    logger = _FakeLogger()
    warmup.warm_lazy_evaluations_managers(
        route_enabled=lambda name: name == "evaluations",
        logger=logger,
        startup_guard_exceptions=(RuntimeError,),
        test_mode=False,
    )
    await shutdown_evaluations_resources(import_exceptions=(ImportError,))
    assert not pool_path.exists()
    assert any("PostgreSQL" in msg for msg in logger.info_messages)


def test_explicit_pool_access_initializes_once_and_shutdown_stops_maintenance(pool_path: Path) -> None:
    assert not pool_path.exists()
    with ThreadPoolExecutor(max_workers=4) as executor:
        managers = list(executor.map(lambda _: connection_pool.get_connection_manager(), range(8)))
    try:
        assert all(item is managers[0] for item in managers)
        assert pool_path.is_file()
        worker = managers[0]._pool._maintenance_task
        assert worker.is_alive()
        assert connection_pool.get_connection_stats().created_connections == 1
        connection_pool.shutdown_evaluations_pool_if_initialized()
        assert not worker.is_alive()
        connection_pool.shutdown_evaluations_pool_if_initialized()
        assert connection_pool.get_connection_manager() is not managers[0]
    finally:
        for manager in set(managers):
            if manager._pool._maintenance_task.is_alive():
                manager.shutdown()


def test_shutdown_does_not_retry_a_failed_constructor(monkeypatch: pytest.MonkeyPatch, pool_path: Path) -> None:
    constructor = Mock(side_effect=RuntimeError("pool unavailable"))
    monkeypatch.setattr(connection_pool, "EvaluationsConnectionManager", constructor)
    with pytest.raises(RuntimeError, match="pool unavailable"):
        connection_pool.get_connection_manager()
    connection_pool.shutdown_evaluations_pool_if_initialized()
    constructor.assert_called_once_with()
    assert not pool_path.exists()


def test_warm_lazy_evaluations_managers_logs_and_reraises_guard_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "sqlite")
    warmup = _import_startup_evaluations_warmup()
    logger = _FakeLogger()

    def _raise_webhook_error() -> None:
        raise RuntimeError("eval boom")

    monkeypatch.setattr(warmup, "_warm_evaluations_webhook_manager", _raise_webhook_error)

    with pytest.raises(RuntimeError, match="eval boom"):
        warmup.warm_lazy_evaluations_managers(
            route_enabled=lambda route_name: True,
            logger=logger,
            startup_guard_exceptions=(RuntimeError,),
            test_mode=False,
        )

    assert logger.exception_messages == ["Startup aborted: lazy subsystem warmup failed: eval boom"]
