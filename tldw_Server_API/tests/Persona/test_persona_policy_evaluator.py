from __future__ import annotations

from typing import Any

import pytest

from tldw_Server_API.app.core.Persona import policy_evaluator
from tldw_Server_API.app.core.Persona.policy_evaluator import (
    default_allow_rules,
    evaluate_canonical_policy,
)

pytestmark = pytest.mark.unit


def test_canonical_policy_denies_when_persona_layer_has_no_rules():
    decision = evaluate_canonical_policy(
        step_type="mcp_tool",
        action_name="media.search",
        persona_policy_rules=[],
        session_policy_rules=default_allow_rules("mcp_tool"),
        skill_policy_rules=default_allow_rules("mcp_tool"),
        session_scopes={"read", "write:preview"},
        allow_export=False,
        allow_delete=False,
    )

    assert decision["allow"] is False
    assert decision["reason_code"] == "POLICY_PERSONA_NO_RULES"


def test_canonical_policy_honors_bounded_wildcards():
    decision = evaluate_canonical_policy(
        step_type="mcp_tool",
        action_name="media.search",
        persona_policy_rules=[{"rule_kind": "mcp_tool", "rule_name": "media.*", "allowed": True}],
        session_policy_rules=default_allow_rules("mcp_tool"),
        skill_policy_rules=default_allow_rules("mcp_tool"),
        session_scopes={"read", "write:preview"},
        allow_export=False,
        allow_delete=False,
    )

    assert decision["allow"] is True
    assert decision["reason_code"] is None


def test_canonical_policy_explicit_deny_overrides_allow():
    decision = evaluate_canonical_policy(
        step_type="mcp_tool",
        action_name="media.search",
        persona_policy_rules=[
            {"rule_kind": "mcp_tool", "rule_name": "*", "allowed": True},
            {"rule_kind": "mcp_tool", "rule_name": "media.search", "allowed": False},
        ],
        session_policy_rules=default_allow_rules("mcp_tool"),
        skill_policy_rules=default_allow_rules("mcp_tool"),
        session_scopes={"read", "write:preview"},
        allow_export=False,
        allow_delete=False,
    )

    assert decision["allow"] is False
    assert decision["reason_code"] == "POLICY_PERSONA_EXPLICIT_DENY"


def test_canonical_policy_requires_session_layer_allow():
    decision = evaluate_canonical_policy(
        step_type="mcp_tool",
        action_name="media.search",
        persona_policy_rules=[{"rule_kind": "mcp_tool", "rule_name": "media.search", "allowed": True}],
        session_policy_rules=[],
        skill_policy_rules=default_allow_rules("mcp_tool"),
        session_scopes={"read", "write:preview"},
        allow_export=False,
        allow_delete=False,
    )

    assert decision["allow"] is False
    assert decision["reason_code"] == "POLICY_SESSION_NO_RULES"


def test_canonical_policy_blocks_export_when_disabled():
    decision = evaluate_canonical_policy(
        step_type="mcp_tool",
        action_name="export_report",
        persona_policy_rules=[{"rule_kind": "mcp_tool", "rule_name": "export_report", "allowed": True}],
        session_policy_rules=default_allow_rules("mcp_tool"),
        skill_policy_rules=default_allow_rules("mcp_tool"),
        session_scopes={"read", "write:preview", "write:export"},
        allow_export=False,
        allow_delete=False,
    )

    assert decision["allow"] is False
    assert decision["reason_code"] == "POLICY_EXPORT_DISABLED"


def test_canonical_policy_allows_internal_rag_query_step():
    decision = evaluate_canonical_policy(
        step_type="rag_query",
        action_name="knowledge.search",
        persona_policy_rules=[],
        session_policy_rules=[],
        skill_policy_rules=[],
        session_scopes={"read"},
        allow_export=False,
        allow_delete=False,
    )

    assert decision["allow"] is True
    assert decision["step_type"] == "rag_query"
    assert decision["effective_allowed_tools"] == ["knowledge.search"]


def test_canonical_policy_unknown_exportish_tool_does_not_escalate_scope():
    decision = evaluate_canonical_policy(
        step_type="mcp_tool",
        action_name="notes.export_preview_like",
        persona_policy_rules=[{"rule_kind": "mcp_tool", "rule_name": "notes.export_preview_like", "allowed": True}],
        session_policy_rules=default_allow_rules("mcp_tool"),
        skill_policy_rules=default_allow_rules("mcp_tool"),
        session_scopes={"read"},
        allow_export=False,
        allow_delete=False,
    )

    assert decision["allow"] is True
    assert decision["required_scope"] == "read"
    assert decision["action"] == "read"
    assert decision["reason_code"] is None


def test_canonical_policy_unknown_deleteish_tool_does_not_escalate_scope():
    decision = evaluate_canonical_policy(
        step_type="mcp_tool",
        action_name="reports.delete_preview_like",
        persona_policy_rules=[{"rule_kind": "mcp_tool", "rule_name": "reports.delete_preview_like", "allowed": True}],
        session_policy_rules=default_allow_rules("mcp_tool"),
        skill_policy_rules=default_allow_rules("mcp_tool"),
        session_scopes={"read"},
        allow_export=False,
        allow_delete=False,
    )

    assert decision["allow"] is True
    assert decision["required_scope"] == "read"
    assert decision["action"] == "read"
    assert decision["reason_code"] is None


def _workspace_decision(**overrides: Any) -> policy_evaluator.WorkspaceToolDecision:
    inputs = {
        "tool_names": ("media.search_alias", "media.search"),
        "baseline": "allow",
        "baseline_requires_confirmation": False,
        "profile_policy": {},
        "persona_policy_rules": [],
    }
    inputs.update(overrides)
    return policy_evaluator.evaluate_workspace_tool_constraints(**inputs)


def _saved_rule(rule_name: str, **fields: Any) -> dict[str, Any]:
    return {
        "rule_kind": "mcp_tool",
        "rule_name": rule_name,
        "allowed": True,
        "require_confirmation": False,
        "max_calls_per_turn": None,
        **fields,
    }


@pytest.mark.parametrize("baseline", ["deny", "ask", "conditional"])
def test_workspace_profile_preserves_stricter_baseline(baseline: str) -> None:
    decision = _workspace_decision(
        baseline=baseline,
        profile_policy={"allowed_tools": ["media.search"], "approval_mode": "allow_silently"},
    )

    assert decision.disposition == baseline


def test_workspace_conditional_baseline_preserves_mandatory_confirmation() -> None:
    decision = _workspace_decision(baseline="conditional", baseline_requires_confirmation=True)

    assert decision.disposition == "conditional"
    assert decision.requires_confirmation


def test_workspace_profile_mandatory_ask_narrows_allow() -> None:
    decision = _workspace_decision(profile_policy={"approval_mode": "ask_every_time"})

    assert decision.disposition == "ask"
    assert decision.requires_confirmation


@pytest.mark.parametrize(
    ("document", "expected"),
    [
        ({}, "allow"),
        ({"denied_tools": ["media.delete"]}, "allow"),
        ({"allowed_tools": ["media.delete"]}, "deny"),
        ({"allowed_tools": ["media.search_alias"]}, "allow"),
        ({"denied_tools": ["media.search_alias"]}, "deny"),
        ({"tool_names": ["media.delete"], "tool_patterns": ["media.search"]}, "allow"),
        (
            {"allowed_tools": ["media.search_alias"], "denied_tools": ["media.search"]},
            "deny",
        ),
    ],
)
def test_workspace_profile_restricts_canonical_tool_names(document: dict[str, Any], expected: str) -> None:
    assert _workspace_decision(profile_policy=document).disposition == expected


@pytest.mark.parametrize(
    ("rules", "expected"),
    [
        ([_saved_rule("media.delete", allowed=False)], "allow"),
        ([_saved_rule("media.delete")], "deny"),
        ([_saved_rule("media.*"), _saved_rule("media.search", allowed=False)], "deny"),
        ([_saved_rule("media.*", require_confirmation=True)], "ask"),
        ([_saved_rule("media.search_alias", require_confirmation=True)], "ask"),
        ([_saved_rule("draft", rule_kind="skill")], "allow"),
        ([_saved_rule("\u212anowledge", rule_kind="skill")], "allow"),
    ],
)
def test_workspace_persona_policy_only_narrows_hub_allow(rules: list[dict[str, Any]], expected: str) -> None:
    decision = _workspace_decision(
        profile_policy={"allowed_tools": ["media.search"], "approval_mode": "allow_silently"},
        persona_policy_rules=rules,
    )

    assert decision.disposition == expected


@pytest.mark.parametrize("selector", [" \u212anowledge.get ", "\u212anowledge.g*"])
@pytest.mark.parametrize(("tool_name", "expected"), [("knowledge.get", "deny"), ("knowledge.search", "allow")])
def test_workspace_saved_deny_selector_uses_existing_name_normalization(
    selector: str,
    tool_name: str,
    expected: str,
) -> None:
    decision = _workspace_decision(
        tool_names=(tool_name,),
        persona_policy_rules=[_saved_rule(selector, allowed=False)],
    )

    assert decision.disposition == expected


@pytest.mark.parametrize(("count", "expected"), [(0, "ask"), (2, "deny"), (None, "conditional")])
def test_workspace_persona_policy_preserves_tightest_cap_and_confirmation(
    count: int | None,
    expected: str,
) -> None:
    decision = _workspace_decision(
        persona_policy_rules=[
            _saved_rule("media.*", max_calls_per_turn=3),
            _saved_rule("media.search", max_calls_per_turn=2, require_confirmation=True),
            _saved_rule("media.delete", max_calls_per_turn=1),
        ],
        baseline_max_calls_per_turn=4,
        calls_this_turn=count,
    )

    assert decision.disposition == expected
    assert decision.max_calls_per_turn == 2
    assert decision.requires_confirmation is (expected != "deny")


def test_workspace_persona_policy_cannot_raise_baseline_cap() -> None:
    decision = _workspace_decision(
        persona_policy_rules=[_saved_rule("media.*", max_calls_per_turn=4)],
        baseline_max_calls_per_turn=1,
        calls_this_turn=1,
    )

    assert decision.disposition == "deny"
    assert decision.max_calls_per_turn == 1


@pytest.mark.parametrize(
    "document",
    [
        None,
        [],
        {"denied_tools": "media.search"},
        {"denied_tools": [None]},
        {"denied_tools": [" media.search"]},
        {"tool_patterns": ["media.search(*)"]},
        {"tool_patterns": ["media.*"]},
        {"approval_mode": "temporary_elevation_allowed"},
        {"path_scope_mode": "workspace_root"},
    ],
)
def test_workspace_profile_denies_unavailable_or_unsupported_policy(document: object) -> None:
    assert _workspace_decision(profile_policy=document).disposition == "deny"


@pytest.mark.parametrize(
    "rules",
    [
        None,
        "",
        [None],
        [_saved_rule("media search", allowed=False)],
        [_saved_rule("media.*.search", allowed=False)],
        [_saved_rule("media.search", allowed="false")],
        [_saved_rule("media.search", max_calls_per_turn=True)],
        [_saved_rule("", rule_kind="skill")],
    ],
)
def test_workspace_persona_policy_denies_unavailable_or_malformed_rules(rules: object) -> None:
    assert _workspace_decision(persona_policy_rules=rules).disposition == "deny"


@pytest.mark.parametrize("field", ["allowed", "require_confirmation", "max_calls_per_turn"])
def test_workspace_persona_policy_denies_incomplete_saved_rule(field: str) -> None:
    rule = _saved_rule("media.search")
    del rule[field]

    assert _workspace_decision(persona_policy_rules=[rule]).disposition == "deny"


@pytest.mark.parametrize(
    "overrides",
    [{"tool_names": ()}, {"baseline": "unknown"}, {"baseline_max_calls_per_turn": 0}, {"calls_this_turn": -1}],
)
def test_workspace_policy_denies_missing_authority_inputs(overrides: dict[str, Any]) -> None:
    assert _workspace_decision(**overrides).disposition == "deny"
