"""Real warm DSR service calls using new repository instances for each request."""

from typing import Any

import aiosqlite
import asyncpg
import pytest

from tldw_Server_API.app.core.AuthNZ import migrations
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos.data_subject_requests_repo import AuthnzDataSubjectRequestsRepo
from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo
from tldw_Server_API.app.services.admin_data_subject_requests_service import (
    list_data_subject_requests,
    record_data_subject_request,
)
from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user


async def assert_warm_service_access(pool: DatabasePool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Instrument both migration discovery and the driver's execute path after setup."""
    admin = await ensure_test_user(pool, "dsr-owner", role="admin")
    subject = await ensure_test_user(pool, "dsr-subject")
    principal = AuthPrincipal(kind="user", user_id=admin, roles=["admin"], is_admin=True)
    await AuthnzDataSubjectRequestsRepo(pool).ensure_schema()
    calls: list[str] = []
    discovery = migrations.check_migration_status
    driver = asyncpg.Connection if pool.pool is not None else aiosqlite.Connection
    original = driver.execute

    def observed_discovery(*args: Any, **kwargs: Any) -> dict:
        calls.append("migration discovery")
        return discovery(*args, **kwargs)

    def observed_execute(connection: Any, sql: str, *args: Any, **kwargs: Any) -> Any:
        statement = str(sql).strip().upper()
        if statement.startswith(("CREATE ", "ALTER ", "DROP ")):
            calls.append(statement.split()[0])
        return original(connection, sql, *args, **kwargs)

    monkeypatch.setattr(migrations, "check_migration_status", observed_discovery)
    monkeypatch.setattr(driver, "execute", observed_execute)
    for number in (1, 2):
        record = await record_data_subject_request(
            principal=principal,
            client_request_id=f"warm-{number}",
            requester_identifier="dsr-subject",
            request_type="export",
            categories=["media_records"],
            users_repo=AuthnzUsersRepo(pool),
            requests_repo=AuthnzDataSubjectRequestsRepo(pool),
            preview={
                "requester_identifier": "dsr-subject",
                "resolved_user_id": subject,
                "selected_categories": ["media_records"],
                "summary": [{"key": "media_records", "count": 1}],
                "coverage_metadata": {},
            },
        )
        rows, total = await list_data_subject_requests(
            principal, limit=10, offset=0, requests_repo=AuthnzDataSubjectRequestsRepo(pool)
        )
        assert total == number
        assert record in rows
    assert calls == []
