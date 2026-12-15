"""One rule compilation per catalogue, with fresh evaluation on the next request."""

from unittest.mock import AsyncMock, Mock

import pytest
from mcp_unified.gateway.policy_explain import GatewayPolicyExplainService, ProfileToolPreviewRequest
from mcp_unified.gateway.tool_discovery import list_profile_tools
from mcp_unified.profiles import decisions
from mcp_unified.profiles.models import MCPProfile, ProfilePolicy


@pytest.fixture
def compiler(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Count complete compilations while retaining the actual matcher."""
    counted = Mock(wraps=decisions.compile_profile_tool_policy_rules)
    monkeypatch.setattr(decisions, "compile_profile_tool_policy_rules", counted)
    return counted


def test_discovery_compiles_once_and_observes_edits(compiler: Mock) -> None:
    """Check a denied capability followed by an allowed fallback for each name."""
    names = [f"tool.{i}" for i in range(200)]
    profile = MCPProfile(
        id="catalogue",
        name="Catalogue",
        policy_document=ProfilePolicy(
            denied_tools=names[:20],
            capabilities=["read", "inspect"],
            denied_capabilities=["inspect"],
        ),
    )
    tools = [{"name": name, "capabilities": ["inspect", "read"]} for name in names]
    visible = list_profile_tools(profile, tools)["tools"]
    assert {row["tool_id"] for row in visible} == set(names[20:])
    assert compiler.call_count == 1

    profile.policy_document.denied_tools.append(names[20])
    visible = list_profile_tools(profile, tools)["tools"]
    assert {row["tool_id"] for row in visible} == set(names[21:])
    assert compiler.call_count == 2

    profile.policy_document.denied_capabilities.append("read")
    assert list_profile_tools(profile, tools)["tools"] == []
    assert compiler.call_count == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["static_policy_only", "runtime_effective"])
async def test_preview_reuses_rules_for_explanation_and_simulation(compiler: Mock, mode: str) -> None:
    """Fallback rows retain their distinct verdicts in both preview modes."""
    profile = MCPProfile(
        id="catalogue",
        name="Catalogue",
        policy_document=ProfilePolicy(allowed_tools=["file.read", "file.list"], denied_tools=["file.remove"]),
    )
    service = GatewayPolicyExplainService(
        profile_resolver=lambda _profile_id: profile,
        audit_store=AsyncMock(),
        actor_id="operator",
    )
    request = ProfileToolPreviewRequest.model_validate({"profile_id": profile.id, "mode": mode})
    response = await service.preview_profile_tools(request)
    assert response.degraded
    assert {row.tool_name: row.outcome for row in response.tools} == {
        "file.read": "allow",
        "file.list": "allow",
        "file.remove": "deny",
    }
    assert compiler.call_count == 1


def test_index_preserves_all_matching_rules_and_rejects_other_profiles() -> None:
    """The exact-name index keeps overlapping rules and stays local to the profile."""
    profile = MCPProfile(
        id="one",
        name="First",
        policy_document=ProfilePolicy.model_validate(
            {
                "allowed_tools": ["file.read", "file.list"],
                "denied_tools": ["file.read"],
                "tool_rules": [{"pattern": "file.read", "outcome": "ask"}],
            }
        ),
    )
    index = decisions.ToolRuleIndex(profile)
    denied = decisions.evaluate_profile_tool_decision(profile, "file.read", _tool_rules=index)
    assert denied.outcome == "deny"
    assert {rule.outcome for rule in denied.matched_rules} == {"ask", "allow", "deny"}
    with pytest.raises(ValueError, match="different policy document"):
        decisions.evaluate_profile_tool_decision(profile.model_copy(deep=True), "file.read", _tool_rules=index)
