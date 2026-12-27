"""Exercise state issuance and cleanup on the isolated AuthNZ PostgreSQL fixture."""

import pytest

from tldw_Server_API.tests.helpers.oauth_state_contract import check_oauth_admission


@pytest.mark.integration
@pytest.mark.asyncio
async def test_atomic_oauth_state_postgres(test_db_pool) -> None:
    await check_oauth_admission(test_db_pool)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_cap_survives_repeatable_read_default(test_db_pool) -> None:
    # Reconnect this disposable pool with a stricter server default. An advisory
    # lock alone cannot refresh a transaction snapshot taken before it waited.
    driver = test_db_pool.pool
    kwargs = dict(driver._connect_kwargs)
    kwargs["server_settings"] = {
        **(kwargs.get("server_settings") or {}),
        "default_transaction_isolation": "repeatable read",
    }
    driver.set_connect_args(*driver._connect_args, **kwargs)
    await driver.expire_connections()
    await check_oauth_admission(test_db_pool)
