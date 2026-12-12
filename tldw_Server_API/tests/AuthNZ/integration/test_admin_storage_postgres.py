"""PostgreSQL admin storage initialized through the supported AuthNZ bootstrap."""
import pytest

from tldw_Server_API.tests.helpers.admin_storage import exercise_admin_storage


@pytest.mark.integration
@pytest.mark.postgres
@pytest.mark.asyncio
async def test_admin_storage_postgres(isolated_test_environment, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run admin operations without test-specific schema creation."""
    await exercise_admin_storage(monkeypatch, postgres=True)
