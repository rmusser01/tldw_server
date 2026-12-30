"""The AuthNZ fixture must reach the PostgreSQL host it is configured with, IPv6 included."""

from unittest.mock import AsyncMock, Mock
from urllib.parse import urlsplit

import pytest

from tldw_Server_API.tests._plugins import postgres
from tldw_Server_API.tests.AuthNZ import conftest as auth_fixtures


@pytest.mark.asyncio
async def test_container_start_gets_the_configured_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TLDW_TEST_NO_DOCKER", raising=False)
    monkeypatch.setattr(auth_fixtures.shutil, "which", Mock(return_value="/usr/bin/docker"))
    monkeypatch.setattr(auth_fixtures, "_can_connect_postgres", AsyncMock(side_effect=[False, True]))
    monkeypatch.setattr(postgres, "start_postgres_container", start := Mock())
    assert await auth_fixtures._ensure_postgres_available("::1", 15432, "tester", "", require_pg=True)
    assert start.call_args.args == ("/usr/bin/docker", "::1", 15432, "tester", "", "postgres")


def test_dsn_brackets_an_ipv6_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(auth_fixtures, "TEST_DB_HOST", "::1")
    url = urlsplit(auth_fixtures._pg_test_dsn("db"))
    assert (url.hostname, url.port) == ("::1", auth_fixtures.TEST_DB_PORT)
