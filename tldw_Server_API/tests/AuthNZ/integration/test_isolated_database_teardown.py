"""Check AuthNZ fixture database ownership and provider override behavior."""

import os
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

import asyncpg
import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.tests._plugins.postgres import _drop_database
from tldw_Server_API.tests.AuthNZ import conftest as auth_fixtures
from tldw_Server_API.tests.helpers.authnz_seed import unmanaged_authnz_pg_connection


@pytest.fixture
def pending_cleanup():
    pending = []
    yield pending
    if pending:
        pending[0]()
        pytest.fail("Auth fixture teardown did not drop the database at the tested boundary")


@pytest.fixture
def monkeypatch(monkeypatch, pending_cleanup):
    # The Auth fixture depends on monkeypatch, so the probe outlives its teardown.
    return monkeypatch


@pytest.mark.integration
def test_isolated_auth_database_drops_after_a_late_connection(
    isolated_test_environment, monkeypatch, pending_cleanup,
):
    _, db_name = isolated_test_environment
    if not re.fullmatch(r"tldw_test_[0-9a-f]{8}", db_name):
        pytest.fail("Expected a uniquely named Auth fixture database")
    connect = asyncpg.connect
    fixture_dsn = os.environ["TEST_DATABASE_URL"]

    def recover_fixture_database():
        # Clean up our fixture database if the regression reappears.
        url = urlsplit(fixture_dsn)
        _drop_database(
            url.hostname, url.port, unquote(url.username), unquote(url.password), db_name,
        )

    pending_cleanup.append(recover_fixture_database)

    class AdminConnection(asyncpg.Connection):
        async def execute(self, query, *args, **kwargs):
            if not query.lstrip().upper().startswith("DROP DATABASE ") or db_name not in query:
                return await super().execute(query, *args, **kwargs)

            # Connect after any separate session-termination query has finished.
            late_session = await connect(fixture_dsn, timeout=5)
            try:
                if await late_session.fetchval("SELECT current_database()") != db_name:
                    pytest.fail("Late session connected outside the Auth fixture database")
                result = await super().execute(query, *args, **kwargs)
                if await self.fetchval(
                    "SELECT EXISTS (SELECT 1 FROM pg_database WHERE datname = $1)", db_name,
                ):
                    pytest.fail("Auth fixture database still exists after teardown")
                pending_cleanup.clear()
                return result
            finally:
                await late_session.close(timeout=5)

    async def connect_with_late_session(*args, **kwargs):
        if kwargs.get("database") == "postgres":
            kwargs["connection_class"] = AdminConnection
        return await connect(*args, **kwargs)

    monkeypatch.setattr(asyncpg, "connect", connect_with_late_session)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_isolated_auth_database_drops_when_schema_setup_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Release the database even if the integration-test schema setup fails."""
    class SchemaSetupError(RuntimeError):
        """Represent a failure in fixture schema bootstrap."""

    created_database: str | None = None

    async def fail_schema_setup(connection: asyncpg.Connection) -> None:
        nonlocal created_database
        created_database = await connection.fetchval("SELECT current_database()")
        raise SchemaSetupError

    monkeypatch.setattr(auth_fixtures, "_ensure_postgres_schema_extensions", fail_schema_setup)
    fixture = auth_fixtures.isolated_test_environment.__wrapped__(monkeypatch, tmp_path)
    try:
        with pytest.raises(SchemaSetupError):
            await fixture.__anext__()
        if not created_database or not re.fullmatch(r"tldw_test_[0-9a-f]{8}", created_database):
            pytest.fail("Expected a uniquely named Auth fixture database")
        async with unmanaged_authnz_pg_connection("postgres") as admin:
            assert not await admin.fetchval(  # nosec B101
                "SELECT EXISTS (SELECT 1 FROM pg_database WHERE datname = $1)", created_database,
            )
    finally:
        await fixture.aclose()
        if created_database and re.fullmatch(r"tldw_test_[0-9a-f]{8}", created_database):
            _drop_database(
                auth_fixtures.TEST_DB_HOST, auth_fixtures.TEST_DB_PORT,
                auth_fixtures.TEST_DB_USER, auth_fixtures.TEST_DB_PASSWORD, created_database,
            )


@pytest.mark.integration
def test_isolated_auth_environment_keeps_the_override_store_off_the_pool(isolated_test_environment):
    """Keep the app's optional override refresh and expiry work off the test's AuthNZ pool."""
    from tldw_Server_API.app.core.Provider_Credentials import llm_provider_overrides as overrides

    assert overrides._OVERRIDE_REFRESH_SERVICE_TASK is None
    assert overrides._OVERRIDE_RECOVERY_TASK is None
    assert overrides._OVERRIDE_CACHE_HEALTHY is True
    assert overrides._OVERRIDE_CACHE_TTL_DISABLED_FOR_TESTS is True


@pytest.mark.integration
def test_manual_provider_refresh_keeps_the_test_snapshot_from_expiring(
    isolated_test_environment: tuple[TestClient, str],
) -> None:
    """An explicit refresh publishes its policy without restoring test snapshot expiry."""
    from tldw_Server_API.app.core.Provider_Credentials import llm_provider_overrides as overrides

    client, _ = isolated_test_environment
    refreshed = client.portal.call(overrides.refresh_llm_provider_overrides)
    with overrides._OVERRIDE_LOCK:
        overrides._OVERRIDE_CACHE_REFRESHED_AT -= overrides._OVERRIDE_MAX_STALE_SECONDS + 1

    assert client.portal.call(overrides.get_llm_provider_overrides_snapshot) == refreshed  # nosec B101
