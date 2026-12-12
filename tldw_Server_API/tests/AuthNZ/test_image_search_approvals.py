"""Image-tool approvals through the real PostgreSQL AuthNZ repository."""

from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
from tldw_Server_API.app.core.AuthNZ.pg_migrations_extra import ensure_mcp_hub_tables_pg
from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo
from tldw_Server_API.app.services.mcp_hub_approval_service import (
    McpHubApprovalService,
    _context_key_for_request,
    _scope_key_for_tool_call,
)


@pytest.mark.pg_integration
@pytest.mark.parametrize("conversation_id", [None, "image-review-session"])
async def test_postgres_image_approval_is_recognized_and_consumed(isolated_test_environment, conversation_id):
    pool = await get_db_pool()
    try:
        await ensure_mcp_hub_tables_pg(pool)
        repo = McpHubRepo(pool)
        service = McpHubApprovalService(repo)
        context = SimpleNamespace(user_id="1", metadata={"conversation_id": conversation_id})
        tool_name = "web.image_sources"
        arguments = {"upload_id": 42}
        request = {
            "tool_name": tool_name,
            "tool_args": arguments,
            "context": context,
            "tool_def": None,
            "is_write": False,
            "within_effective_policy": True,
        }
        missing = await service.evaluate_tool_call(effective_policy={"approval_mode": "ask_every_time"}, **request)
        assert missing == {
            "status": "approval_required",
            "approval": {"tool_name": tool_name, "reason": "image_approval_unavailable"},
        }

        stored_policy = await repo.create_approval_policy(
            name="Image review",
            owner_scope_type="global",
            owner_scope_id=None,
            mode="ask_every_time",
            rules={},
            actor_id=None,
        )
        assert await repo.list_approval_policies(owner_scope_type="global") == [stored_policy]
        policy = {"approval_policy_id": stored_policy["id"]}
        stored = await service.record_decision(
            approval_policy_id=stored_policy["id"],
            context_key=_context_key_for_request(context),
            conversation_id=conversation_id,
            tool_name=tool_name,
            scope_key=_scope_key_for_tool_call(tool_name, arguments, image_sensitive=True),
            decision="approved",
            consume_on_match=True,
        )
        other = await service.evaluate_tool_call(
            effective_policy=policy, **(request | {"tool_args": {"upload_id": 43}})
        )
        assert other == missing
        actual = await service.evaluate_tool_call(effective_policy=policy, **request)
        assert actual["status"] == "allow" and actual["decision"]["id"] == stored["id"]
        assert await service.evaluate_tool_call(effective_policy=policy, **request) == missing
    finally:
        await pool.close()
