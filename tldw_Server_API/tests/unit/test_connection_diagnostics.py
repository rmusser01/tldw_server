"""Check connection diagnostics at startup and failure without contacting services."""

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from loguru import logger

from tldw_Server_API.app.api.v1.endpoints import auth
from tldw_Server_API.app.core.AuthNZ import database, initialize
from tldw_Server_API.app.core.Scheduler.backends import factory, postgresql_backend, sqlite_backend
from tldw_Server_API.app.core.Scheduler.base.exceptions import BackendError
from tldw_Server_API.app.core.Scheduler.config import SchedulerConfig
from tldw_Server_API.app.core.Scheduler.scheduler import Scheduler

pytestmark = pytest.mark.unit

_PG = "postgresql://diag_user:diag_pass@localhost:5432/tasks?password=diag_query#diag_fragment"
_SQLITE = "sqlite:///diag_file.db?key=diag_query"
_INVALID = "postgresql://diag_user:diag_pass@localhost:diag_port/tasks?token=diag_token"


@pytest.fixture
def messages() -> Iterator[list[str]]:
    """Capture rendered messages, including exception text and structured extras."""
    lines: list[str] = []
    sink = logger.add(lines.append, level="DEBUG", format="{message} {extra}")
    try:
        yield lines
    finally:
        logger.remove(sink)


@pytest.mark.parametrize(("url", "label"), [(_PG, "postgresql"), (_SQLITE, "sqlite")])
@pytest.mark.asyncio
async def test_scheduler_driver_gets_original_target_even_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, messages: list[str], url: str, label: str
) -> None:
    config = SchedulerConfig(database_url=url, base_path=tmp_path)
    scheduler = Scheduler(config)
    backend = factory.create_backend(scheduler.config)
    connect = AsyncMock(side_effect=ValueError(url))
    if label == "postgresql":
        monkeypatch.setattr(postgresql_backend.asyncpg, "create_pool", connect)
        expected = url
        error = BackendError
    else:
        monkeypatch.setattr(sqlite_backend.aiosqlite, "connect", connect)
        expected = url.removeprefix("sqlite:///")
        error = sqlite_backend.ConnectionError

    with pytest.raises(error) as raised:
        await backend.connect()

    assert connect.await_args.args[0] == expected and scheduler.config.database_url == url
    assert any("Scheduler initialized" in line and label in line.lower() for line in messages)
    diagnostics = (messages, config.to_dict(), repr(config), factory.get_backend_info(config), backend.get_status())
    assert "diag_" not in str(diagnostics)
    assert "diag_" not in str(raised.value)
    # The type tells a missing grant from an unreachable server, and never holds connection details.
    assert str(raised.value).endswith("(ValueError)")


@pytest.mark.parametrize(
    "url",
    ["other://diag_user:diag_pass@host/db?key=diag_query", "sqlite:///../diag_path?key=diag_query"],
)
def test_scheduler_invalid_target_diagnostics(tmp_path: Path, messages: list[str], url: str) -> None:
    with pytest.raises((BackendError, ValueError)) as raised:
        factory.create_backend(SchedulerConfig(database_url=url, base_path=tmp_path))
    assert "diag_" not in str(raised.value) + "".join(messages)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (_PG, "postgresql"),
        (_INVALID, "postgresql"),
        ("postgresql:///db?password=diag_query", "postgresql"),
        ("postgresql://diag_user:diag_pass@[invalid", "unknown"),
        (_SQLITE, "sqlite"),
        ("file:diag_path?key=diag_query", "sqlite"),
        ("diag_unknown://diag_host", "unknown"),
        (None, "unknown"),
    ],
)
def test_authnz_setup_displays_only_backend(url: str | None, expected: str) -> None:
    assert initialize._sanitize_db_url(url) == expected


@pytest.mark.asyncio
async def test_authnz_rotation_omits_both_targets(messages: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    before = SimpleNamespace(AUTH_MODE="multi_user", DATABASE_URL=_PG)
    after = SimpleNamespace(AUTH_MODE="multi_user", DATABASE_URL=_INVALID.replace("diag_pass", "diag_new"))
    pool = SimpleNamespace(_initialized=True, settings=before, close=AsyncMock())
    services = SimpleNamespace(db_pool=pool)
    create = AsyncMock()
    monkeypatch.setattr(database, "app_services", lambda: services)
    monkeypatch.setattr(database, "get_settings", lambda: after)
    monkeypatch.setattr(database, "_create_initialized_db_pool", create)
    await database.get_db_pool()
    create.assert_awaited_once_with(after)
    assert any("previous_backend=postgresql, current_backend=postgresql" in line for line in messages)
    assert "diag_" not in "".join(messages)


@pytest.mark.asyncio
async def test_mfa_redis_initialization_failure_omits_connection_details(messages: list[str]) -> None:
    redis = "redis://diag_user:diag_pass@localhost:6379/0?password=diag_query"
    manager = SimpleNamespace(initialize=AsyncMock(side_effect=RuntimeError(redis)), redis_client=None)
    with pytest.raises(HTTPException) as raised:
        await auth._ensure_mfa_cache_available(manager, SimpleNamespace(REDIS_URL=redis))
    assert raised.value.status_code == 500
    assert any("MFA cache" in line and "redis" in line.lower() for line in messages)
    assert "diag_" not in "".join(messages) + str(raised.value)
