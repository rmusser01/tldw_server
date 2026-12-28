"""Policy-specific approvals must not survive PostgreSQL FK nulling."""

import pytest

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo


@pytest.mark.integration
@pytest.mark.asyncio
async def test_approval_policy_isolation(isolated_test_environment, test_user):
    repo = McpHubRepo(await get_db_pool())
    await repo.ensure_tables()
    uid = int(test_user["id"])
    policy = await repo.create_approval_policy(
        name="isolated",
        owner_scope_type="user",
        owner_scope_id=uid,
        mode="ask_outside_profile",
        rules={},
        actor_id=uid,
    )
    policy_id = policy["id"]
    scope = {
        "context_key": f"user:{uid}|group:|persona:",
        "conversation_id": None,
        "tool_name": "notes.search",
        "scope_key": "notes",
    }
    created = await repo.create_approval_decision(
        **scope,
        approval_policy_id=policy_id,
        decision="approved",
        consume_on_match=True,
        actor_id=uid,
    )
    assert created["approval_policy_id"] == policy_id
    assert await repo.find_active_approval_decision(**scope, approval_policy_id=None) is None
    assert await repo.consume_active_approval_decision(**scope, approval_policy_id=None) is None
    assert await repo.find_active_approval_decision(**scope, approval_policy_id=policy_id)
    assert await repo.delete_approval_policy(policy_id)
    assert await repo.find_active_approval_decision(**scope, approval_policy_id=None) is None
    assert await repo.consume_active_approval_decision(**scope, approval_policy_id=None) is None
    unbound = await repo.create_approval_decision(
        **scope,
        approval_policy_id=None,
        decision="approved",
        consume_on_match=True,
        actor_id=uid,
    )
    consumed = await repo.consume_active_approval_decision(**scope, approval_policy_id=None)
    assert consumed["id"] == unbound["id"]
    assert await repo.consume_active_approval_decision(**scope, approval_policy_id=None) is None
