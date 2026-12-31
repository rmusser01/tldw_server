"""Exercise previously identified application boundaries independently of database policies."""

from secrets import token_urlsafe

import aiosqlite
import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints.chat_workflows import _require_run_access, _require_template_access
from tldw_Server_API.app.core.External_Sources import connectors_service


@pytest.mark.asyncio
async def test_oauth_callback_consumes_only_matching_account_and_provider():
    """Rejected callbacks leave the correct one usable exactly once."""
    async with aiosqlite.connect(":memory:") as db:
        db.row_factory = aiosqlite.Row
        state = token_urlsafe()
        await connectors_service.create_oauth_state(db, 2, "drive", state)
        for uid, provider, success in [
            (3, "drive", False),
            (2, "notion", False),
            (2, "drive", True),
            (2, "drive", False),
        ]:
            result = await connectors_service.consume_oauth_state(db, user_id=uid, provider=provider, state=state)
            assert bool(result) is success


@pytest.mark.parametrize("check", [_require_run_access, _require_template_access])
def test_chat_workflow_owner_and_tenant(check):
    """An equal numeric owner in a different tenant cannot retrieve the object."""
    row = {"user_id": "12", "tenant_id": "blue"}
    assert check(row, user_context=row) is row
    for field in row:
        with pytest.raises(HTTPException) as denied:
            check(row, user_context={**row, field: "other"})
        assert denied.value.status_code == 404
