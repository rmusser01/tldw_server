"""Controller-only serial PG adapter qualification via the official fixture.

Not executed by the Task16 implementer; no private database bootstrap here.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.api.v1.schemas.user_profile_schemas import UserProfileUpdateRequest
from tldw_Server_API.app.core.AuthNZ import database, orgs_teams
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.AuthNZ.repos import users_repo
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.DB_Management.Users_DB import UsersDB
from tldw_Server_API.app.core.UserProfiles.overrides_repo import UserProfileOverridesRepo
from tldw_Server_API.app.core.UserProfiles.pipeline.composition import (
    get_initialized_profile_service,
    initialize_profile_pipeline,
)
from tldw_Server_API.app.core.UserProfiles.version_gateway import ProfileVersionGateway
from tldw_Server_API.app.services import admin_profiles_service as admin
from tldw_Server_API.tests.AuthNZ.integration import test_stage2_profile_command_postgres as pg

stage2_command_pg = pg.stage2_command_pg
pytestmark = [pytest.mark.integration, pytest.mark.postgres]


@pytest.mark.asyncio
async def test_pg_initialized_admin_and_chatbooks_use_same_pool_service(stage2_command_pg, monkeypatch):
    pool, (actor, target, org, team) = stage2_command_pg
    users = UsersDB(pool)
    await users.initialize(ensure_schema=False)
    await users.update_user(actor, role="admin")
    for module in (database, orgs_teams, users_repo, admin):
        monkeypatch.setattr(module, "get_db_pool", AsyncMock(return_value=pool))
    root = await initialize_profile_pipeline(pool)
    assert root is await initialize_profile_pipeline(pool)
    assert get_initialized_profile_service(pool) is root.service
    principal = AuthPrincipal(
        kind="user", user_id=actor, roles=["admin", "user"], is_admin=True, active_org_id=org, active_team_id=team
    )
    before = await ProfileVersionGateway(pool).read(target)
    response, audit = await admin.update_user_profile(
        user_id=target,
        principal=principal,
        payload=UserProfileUpdateRequest(updates=[{"key": "preferences.ui.theme", "value": "paper"}]),
    )
    assert response.applied == ["preferences.ui.theme"] and audit is not None
    assert await ProfileVersionGateway(pool).read(target) > before
    restored = await ChatbookService._restore_account_state_payloads(
        SimpleNamespace(user_id_int=target), {"account_settings": {"overrides": {"preferences.ui.theme": "midnight"}}}
    )
    assert restored == {"account_profile": 0, "account_settings": 1}
    rows = await UserProfileOverridesRepo(pool).list_overrides_for_user(target)
    assert [(row["key"], row["value"]) for row in rows] == [("preferences.ui.theme", "midnight")]
