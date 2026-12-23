"""
Canonical persona policy evaluation.

This module centralizes policy semantics for persona agent execution so the
planner preflight and executor share the exact same allow/deny behavior.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

_VALID_RULE_KINDS = {"mcp_tool", "skill"}
_VALID_STEP_TYPES = {"mcp_tool", "skill", "rag_query", "final_answer"}
_EXPORT_TOOL_ALLOWLIST = {
    "chatbooks.export",
    "export_report",
    "media.export",
    "notes.export",
}
_DELETE_TOOL_ALLOWLIST = {
    "chats.delete",
    "delete_session",
    "media.delete",
    "notes.delete",
}
_WORKSPACE_ALLOW_KEYS = ("allowed_tools", "tool_names", "tool_patterns")
_WORKSPACE_PROFILE_KEYS = {*_WORKSPACE_ALLOW_KEYS, "denied_tools", "approval_mode"}
_EXACT_TOOL_NAME = re.compile(r"[A-Za-z0-9_.:-]{1,128}")

WorkspaceToolDisposition = Literal["allow", "ask", "deny", "conditional"]


@dataclass(frozen=True, slots=True)
class WorkspaceToolDecision:
    """Side-effect-free posture of one tool call under Workspace constraints."""

    disposition: WorkspaceToolDisposition
    max_calls_per_turn: int | None = None
    requires_confirmation: bool = False


def normalize_policy_rules(
    raw_rules: Any,
    *,
    rule_kind: str | None = None,
) -> list[dict[str, Any]]:
    """Normalize raw policy rules into a canonical list."""
    normalized_kind = str(rule_kind or "").strip().lower() or None
    if normalized_kind is not None and normalized_kind not in _VALID_RULE_KINDS:
        return []
    if not isinstance(raw_rules, list):
        return []

    out: list[dict[str, Any]] = []
    for entry in raw_rules:
        if not isinstance(entry, dict):
            continue
        kind = str(entry.get("rule_kind") or "").strip().lower()
        if kind not in _VALID_RULE_KINDS:
            continue
        if normalized_kind is not None and kind != normalized_kind:
            continue
        name = str(entry.get("rule_name") or "").strip().lower()
        if not name:
            continue
        out.append(
            {
                "rule_kind": kind,
                "rule_name": name,
                "allowed": bool(entry.get("allowed", True)),
                "require_confirmation": bool(entry.get("require_confirmation", False)),
            }
        )
    return out


def default_allow_rules(rule_kind: str) -> list[dict[str, Any]]:
    """Return a permissive wildcard rule list for an explicit policy layer."""
    kind = str(rule_kind or "").strip().lower()
    if kind not in _VALID_RULE_KINDS:
        return []
    return [
        {
            "rule_kind": kind,
            "rule_name": "*",
            "allowed": True,
            "require_confirmation": False,
        }
    ]


def _matches_rule_name(rule_name: str, action_name: str) -> bool:
    """
    Bounded wildcard matcher.

    Supported patterns:
    - "*"
    - "prefix*"
    - exact name
    """
    pattern = str(rule_name or "").strip().lower()
    target = str(action_name or "").strip().lower()
    if not pattern or not target:
        return False
    if pattern == "*":
        return True
    if "*" not in pattern:
        return pattern == target
    if pattern.count("*") != 1 or not pattern.endswith("*"):
        return False
    prefix = pattern[:-1]
    if not prefix:
        return False
    return target.startswith(prefix)


def _is_exact_tool_name(value: object) -> bool:
    return isinstance(value, str) and _EXACT_TOOL_NAME.fullmatch(value) is not None


def _workspace_profile_disposition(
    profile_policy: Mapping[str, object] | None,
    tool_names: tuple[str, ...],
) -> Literal["allow", "ask", "deny"]:
    if not isinstance(profile_policy, Mapping) or profile_policy.keys() - _WORKSPACE_PROFILE_KEYS:
        return "deny"
    approval_mode = profile_policy.get("approval_mode")
    if approval_mode not in (None, "allow_silently", "ask_every_time"):
        return "deny"

    allowlist: set[str] = set()
    for key in (*_WORKSPACE_ALLOW_KEYS, "denied_tools"):
        names = profile_policy.get(key, [])
        if not isinstance(names, list) or not all(_is_exact_tool_name(name) for name in names):
            return "deny"
        if key == "denied_tools":
            if any(name in names for name in tool_names):
                return "deny"
        else:
            allowlist.update(names)
    if allowlist and allowlist.isdisjoint(tool_names):
        return "deny"
    return "ask" if approval_mode == "ask_every_time" else "allow"


def evaluate_workspace_tool_constraints(
    *,
    tool_names: tuple[str, ...],
    baseline: WorkspaceToolDisposition,
    profile_policy: Mapping[str, object] | None,
    persona_policy_rules: Sequence[Mapping[str, object]] | None,
    baseline_requires_confirmation: bool,
    baseline_max_calls_per_turn: int | None = None,
    calls_this_turn: int | None = None,
) -> WorkspaceToolDecision:
    """Narrow a baseline decision using a loaded profile and saved Persona rules.

    The caller must supply the canonical name and all aliases from the server
    registry and validate the current owner, binding, and policy revision. The
    count and baseline cap must apply to actual dispatches of that same tool
    across aliases in the current turn. An unavailable layer denies. An empty
    supported layer adds no restriction. This calculation does not reserve
    budget or authorize dispatch by itself.
    """
    denied = WorkspaceToolDecision("deny")
    if baseline not in ("allow", "ask", "conditional") or not isinstance(baseline_requires_confirmation, bool):
        return denied
    if not isinstance(tool_names, tuple) or not tool_names or not all(map(_is_exact_tool_name, tool_names)):
        return denied
    if not isinstance(persona_policy_rules, (list, tuple)):
        return denied
    limit = baseline_max_calls_per_turn
    if limit is not None and (type(limit) is not int or limit < 1):
        return denied
    if calls_this_turn is not None and (type(calls_this_turn) is not int or calls_this_turn < 0):
        return denied

    profile = _workspace_profile_disposition(profile_policy, tool_names)
    if profile == "deny":
        return denied
    requires_confirmation = baseline_requires_confirmation or baseline == "ask" or profile == "ask"
    has_allow_rule = False
    matching_allow_rule = False
    for rule in persona_policy_rules:
        if not isinstance(rule, Mapping):
            return denied
        kind = rule.get("rule_kind")
        if kind not in ("mcp_tool", "skill") or "max_calls_per_turn" not in rule:
            return denied
        pattern = rule.get("rule_name")
        allowed = rule.get("allowed")
        confirmation = rule.get("require_confirmation")
        cap = rule["max_calls_per_turn"]
        if not isinstance(pattern, str) or not pattern.strip():
            return denied
        if not isinstance(allowed, bool) or not isinstance(confirmation, bool):
            return denied
        if cap is not None and (type(cap) is not int or cap < 1):
            return denied
        if kind == "skill":
            continue
        pattern = pattern.strip().lower()
        if pattern != "*" and not _is_exact_tool_name(pattern.removesuffix("*")):
            return denied

        has_allow_rule |= allowed
        if not any(_matches_rule_name(pattern, name) for name in tool_names):
            continue
        if not allowed:
            return denied
        matching_allow_rule = True
        requires_confirmation |= confirmation
        if cap is not None:
            limit = cap if limit is None else min(limit, cap)

    if has_allow_rule and not matching_allow_rule:
        return denied
    if limit is not None and calls_this_turn is not None and calls_this_turn >= limit:
        return WorkspaceToolDecision("deny", limit)
    if baseline == "conditional" or (limit is not None and calls_this_turn is None):
        return WorkspaceToolDecision("conditional", limit, requires_confirmation)
    return WorkspaceToolDecision("ask" if requires_confirmation else "allow", limit, requires_confirmation)


def _required_scope_for_step(step_type: str, action_name: str) -> tuple[str, str, bool]:
    normalized_step_type = str(step_type or "").strip().lower()
    normalized_action_name = str(action_name or "").strip().lower()
    if normalized_step_type == "mcp_tool" and normalized_action_name == "ingest_url":
        return "write", "write:preview", True
    if normalized_action_name in _EXPORT_TOOL_ALLOWLIST:
        return "export", "write:export", True
    if normalized_action_name in _DELETE_TOOL_ALLOWLIST:
        return "delete", "write:delete", True
    return "read", "read", False


def _evaluate_layer(
    layer_name: str,
    layer_rules: list[dict[str, Any]],
    *,
    action_name: str,
) -> dict[str, Any]:
    label = str(layer_name or "policy").strip().lower()
    code_prefix = f"POLICY_{label.upper()}"
    if not layer_rules:
        return {
            "allow": False,
            "requires_confirmation": False,
            "reason_code": f"{code_prefix}_NO_RULES",
            "reason": f"{label} policy has no rules for this action.",
            "matched_allow_patterns": [],
            "matched_deny_patterns": [],
        }

    matched_allow_patterns: list[str] = []
    matched_deny_patterns: list[str] = []
    requires_confirmation = False

    for rule in layer_rules:
        if not _matches_rule_name(str(rule.get("rule_name") or ""), action_name):
            continue
        pattern = str(rule.get("rule_name") or "").strip().lower()
        if not bool(rule.get("allowed", True)):
            matched_deny_patterns.append(pattern)
            continue
        matched_allow_patterns.append(pattern)
        requires_confirmation = requires_confirmation or bool(rule.get("require_confirmation", False))

    if matched_deny_patterns:
        return {
            "allow": False,
            "requires_confirmation": False,
            "reason_code": f"{code_prefix}_EXPLICIT_DENY",
            "reason": f"{label} policy explicitly denies this action.",
            "matched_allow_patterns": matched_allow_patterns,
            "matched_deny_patterns": matched_deny_patterns,
        }

    if not matched_allow_patterns:
        return {
            "allow": False,
            "requires_confirmation": False,
            "reason_code": f"{code_prefix}_NO_MATCH",
            "reason": f"{label} policy does not allow this action.",
            "matched_allow_patterns": [],
            "matched_deny_patterns": [],
        }

    return {
        "allow": True,
        "requires_confirmation": requires_confirmation,
        "reason_code": None,
        "reason": None,
        "matched_allow_patterns": matched_allow_patterns,
        "matched_deny_patterns": [],
    }


def evaluate_canonical_policy(
    *,
    step_type: str,
    action_name: str,
    persona_policy_rules: Any,
    session_policy_rules: Any,
    skill_policy_rules: Any = None,
    session_scopes: set[str] | None = None,
    allow_export: bool,
    allow_delete: bool,
) -> dict[str, Any]:
    """
    Evaluate canonical persona policy for a single step/action.

    Semantics:
    - deny by default
    - explicit deny beats allow
    - empty rule layer grants nothing
    - bounded wildcard support only ("*" and "prefix*")
    """
    normalized_step_type = str(step_type or "").strip().lower()
    normalized_action_name = str(action_name or "").strip().lower()
    if normalized_step_type not in _VALID_STEP_TYPES or not normalized_action_name:
        return {
            "allow": False,
            "requires_confirmation": True,
            "required_scope": "read",
            "reason_code": "POLICY_INVALID_ACTION",
            "reason": "Invalid action or step type for policy evaluation.",
            "action": "unknown",
            "step_type": normalized_step_type or "unknown",
            "rule_kind": None,
            "effective_allowed_tools": [],
        }

    action, required_scope, base_requires_confirmation = _required_scope_for_step(
        normalized_step_type,
        normalized_action_name,
    )

    if action == "export" and not allow_export:
        return {
            "allow": False,
            "requires_confirmation": True,
            "required_scope": required_scope,
            "reason_code": "POLICY_EXPORT_DISABLED",
            "reason": "Export tools are disabled by persona policy.",
            "action": action,
            "step_type": normalized_step_type,
            "rule_kind": "mcp_tool",
            "effective_allowed_tools": [],
        }
    if action == "delete" and not allow_delete:
        return {
            "allow": False,
            "requires_confirmation": True,
            "required_scope": required_scope,
            "reason_code": "POLICY_DELETE_DISABLED",
            "reason": "Delete tools are disabled by persona policy.",
            "action": action,
            "step_type": normalized_step_type,
            "rule_kind": "mcp_tool",
            "effective_allowed_tools": [],
        }

    effective_scopes = set(session_scopes or set())
    if required_scope and required_scope not in effective_scopes:
        return {
            "allow": False,
            "requires_confirmation": base_requires_confirmation,
            "required_scope": required_scope,
            "reason_code": "POLICY_SCOPE_MISSING",
            "reason": f"Missing required scope '{required_scope}'.",
            "action": action,
            "step_type": normalized_step_type,
            "rule_kind": "skill" if normalized_step_type == "skill" else "mcp_tool",
            "effective_allowed_tools": [],
        }

    # Internal persona planner step types are not governed by explicit allowlists.
    if normalized_step_type in {"rag_query", "final_answer"}:
        effective_allowed_tools = [normalized_action_name] if normalized_step_type == "rag_query" else []
        return {
            "allow": True,
            "requires_confirmation": base_requires_confirmation,
            "required_scope": required_scope,
            "reason_code": None,
            "reason": None,
            "action": action,
            "step_type": normalized_step_type,
            "rule_kind": None,
            "effective_allowed_tools": effective_allowed_tools,
        }

    rule_kind = "skill" if normalized_step_type == "skill" else "mcp_tool"

    # Keep legacy ingest_url scaffold behavior while still applying scope gates.
    if normalized_step_type == "mcp_tool" and normalized_action_name == "ingest_url":
        return {
            "allow": True,
            "requires_confirmation": True,
            "required_scope": required_scope,
            "reason_code": None,
            "reason": None,
            "action": action,
            "step_type": normalized_step_type,
            "rule_kind": rule_kind,
            "effective_allowed_tools": [normalized_action_name],
        }

    persona_rules = normalize_policy_rules(persona_policy_rules, rule_kind=rule_kind)
    session_rules = normalize_policy_rules(session_policy_rules, rule_kind=rule_kind)
    skill_rules = normalize_policy_rules(skill_policy_rules, rule_kind=rule_kind)

    persona_layer = _evaluate_layer("persona", persona_rules, action_name=normalized_action_name)
    if not persona_layer["allow"]:
        return {
            "allow": False,
            "requires_confirmation": base_requires_confirmation,
            "required_scope": required_scope,
            "reason_code": persona_layer["reason_code"],
            "reason": persona_layer["reason"],
            "action": action,
            "step_type": normalized_step_type,
            "rule_kind": rule_kind,
            "effective_allowed_tools": [],
        }

    session_layer = _evaluate_layer("session", session_rules, action_name=normalized_action_name)
    if not session_layer["allow"]:
        return {
            "allow": False,
            "requires_confirmation": base_requires_confirmation,
            "required_scope": required_scope,
            "reason_code": session_layer["reason_code"],
            "reason": session_layer["reason"],
            "action": action,
            "step_type": normalized_step_type,
            "rule_kind": rule_kind,
            "effective_allowed_tools": [],
        }

    skill_layer = _evaluate_layer("skill", skill_rules, action_name=normalized_action_name)
    if not skill_layer["allow"]:
        return {
            "allow": False,
            "requires_confirmation": base_requires_confirmation,
            "required_scope": required_scope,
            "reason_code": skill_layer["reason_code"],
            "reason": skill_layer["reason"],
            "action": action,
            "step_type": normalized_step_type,
            "rule_kind": rule_kind,
            "effective_allowed_tools": [],
        }

    return {
        "allow": True,
        "requires_confirmation": (
            base_requires_confirmation
            or bool(persona_layer["requires_confirmation"])
            or bool(session_layer["requires_confirmation"])
            or bool(skill_layer["requires_confirmation"])
        ),
        "required_scope": required_scope,
        "reason_code": None,
        "reason": None,
        "action": action,
        "step_type": normalized_step_type,
        "rule_kind": rule_kind,
        "effective_allowed_tools": [normalized_action_name] if normalized_step_type == "mcp_tool" else [],
    }
