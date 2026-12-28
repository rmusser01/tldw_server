"""PostgreSQL coverage of scoped bulk MFA status."""

import pytest

from tldw_Server_API.tests.helpers.bulk_mfa_status import exercise_bulk_mfa_status


@pytest.mark.integration
@pytest.mark.asyncio
async def test_bulk_mfa_status_postgres(test_db_pool, monkeypatch):
    await exercise_bulk_mfa_status(test_db_pool, monkeypatch)
