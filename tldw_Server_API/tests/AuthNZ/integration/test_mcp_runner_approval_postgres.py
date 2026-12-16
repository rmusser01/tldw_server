"""Exercise runner approval lookup and consumption on the AuthNZ PostgreSQL fixture."""

from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
async def test_runner_approval_round_trip_postgres(isolated_test_environment):
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
    from tldw_Server_API.app.services.mcp_hub_approval_service import McpHubApprovalService

    pool = await get_db_pool()
    assert pool.pool is not None
    repo = McpHubRepo(pool)
    await repo.ensure_tables()
    service = McpHubApprovalService(repo)
    policy = await repo.create_approval_policy(
        name="Runner approval",
        description="Approve one invocation",
        owner_scope_type="user",
        owner_scope_id=42,
        mode="ask_every_time",
        rules={"duration_options": ["once"]},
        actor_id=42,
        is_active=True,
    )
    listed = await repo.list_approval_policies(owner_scope_type="user", owner_scope_id=42)
    assert [row["id"] for row in listed] == [policy["id"]]
    args = {
        "effective_policy": {"approval_policy_id": policy["id"], "selected_assignment_id": 41},
        "tool_name": "skills.run",
        "tool_args": {"skill_name": "review"},
        "context": SimpleNamespace(user_id="42", server_auth_scope=None),
        "tool_def": None,
        "is_write": True,
        "within_effective_policy": True,
        "force_approval": True,
    }
    for session in (None, "conversation"):
        args["context"].session_id = session
        challenge = (await service.evaluate_tool_call(**args))["approval"]
        decision = await repo.create_approval_decision(
            approval_policy_id=challenge["approval_policy_id"],
            context_key=challenge["context_key"],
            conversation_id=challenge["conversation_id"],
            tool_name=challenge["tool_name"],
            scope_key=challenge["scope_key"],
            decision="approved",
            consume_on_match=True,
            actor_id=42,
        )
        assert decision["conversation_id"] == session
        assert (await service.evaluate_tool_call(**args))["reason"] == "active_approval"
        assert (await service.evaluate_tool_call(**args))["status"] == "approval_required"
