"""Check that organization membership and the platform role filter compose on both stores."""

from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints import admin
from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.membership_writer import TrustedMembershipReason, TrustedMembershipWriteContext
from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
from tldw_Server_API.app.core.AuthNZ.orgs_teams import add_org_member, create_organization_with_owner_membership
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.settings import reset_settings
from tldw_Server_API.tests.AuthNZ_SQLite._user_fixtures import create_authnz_test_user

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
@pytest.mark.parametrize(("endpoint", "rows"), [("users", "users"), ("users/export", "items")])
async def test_org_filter_uses_platform_role_for_users_and_totals(
    backend: str,
    endpoint: str,
    rows: str,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fresh_services,
) -> None:
    """The organization owner is a platform user, and the ordinary member is a platform admin."""
    url = (
        request.getfixturevalue("pg_temp_db")["dsn"] if backend == "postgres" else f"sqlite:///{tmp_path / 'users.db'}"
    )
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    reset_settings()
    pool = await get_db_pool()
    if backend == "sqlite":
        ensure_authnz_tables(Path(pool.db_path))

    owner, operator, outside = [
        await create_authnz_test_user(pool, username=name, email=f"{name}@example.test", role=role)
        for name, role in (("owner", "user"), ("operator", "admin"), ("outside", "user"))
    ]
    context = TrustedMembershipWriteContext(trusted_reason=TrustedMembershipReason.BOOTSTRAP)
    org = await create_organization_with_owner_membership(name="Selected", owner_user_id=owner, context=context)
    await add_org_member(org_id=org["id"], user_id=operator, context=context)
    await create_organization_with_owner_membership(name="Other", owner_user_id=outside, context=context)

    app = FastAPI()
    app.include_router(admin.router, prefix="/api/v1")
    app.dependency_overrides[get_auth_principal] = lambda: AuthPrincipal(kind="user", user_id=operator, roles=["admin"])
    params = {"org_id": org["id"], "role": "user", "limit": 1}
    if endpoint == "users/export":
        params["format"] = "json"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get(f"/api/v1/admin/{endpoint}", params=params)
    response.raise_for_status()
    page = response.json()
    ids = [row["id"] for row in page[rows]]
    if page["total"] != 1 or ids != [owner]:
        pytest.fail(f"Expected only platform user {owner}, got total={page['total']} and ids={ids}")
