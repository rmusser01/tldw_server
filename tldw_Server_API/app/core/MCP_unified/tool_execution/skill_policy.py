"""Positive host authorization for the effectful Skills runner."""

from typing import Any

from mcp_unified.profiles.permission_rules import compile_permission_rules, evaluate_permission_rule_decision
from mcp_unified.profiles.subjects import PermissionSubjectLimitError, extract_permission_rule_subjects

RUNNER_TOOL = "skills.run"


def has_runner_policy(policy: dict[str, Any] | None) -> bool:
    """An unassigned profile or an implicit tool allow is not an execution grant."""
    if not isinstance(policy, dict) or policy.get("enabled") is not True or policy.get("resolution_error"):
        return False
    assignment = policy.get("selected_assignment_id")
    if type(assignment) is not int or assignment <= 0 or not policy.get("allowed_tools"):
        return False
    for field in ("allowed_tools", "denied_tools"):
        patterns = policy.get(field)
        if not isinstance(patterns, list) or not all(isinstance(p, str) and p.strip() for p in patterns):
            return False
    document = policy.get("policy_document")
    return isinstance(document, dict) and bool(document.get("permission_rules"))


def runner_requires_approval(policy: dict[str, Any], skill_name: str) -> bool:
    """Raise on denial; never interpret the gateway's unmatched default as a grant."""
    document = policy["policy_document"]
    entries = document["permission_rules"]
    denied = "Skill not allowed by MCP Hub policy"
    if not isinstance(entries, list) or not all(
        isinstance(entry, dict) and entry.get("outcome") in ("allow", "ask", "deny") for entry in entries
    ):
        raise PermissionError(denied)
    try:
        rules = compile_permission_rules(document)
        subjects = extract_permission_rule_subjects(RUNNER_TOOL, {"skill_name": skill_name})
        matched_skill = False
        ask = False
        for kind, value, argv in subjects:
            decision = evaluate_permission_rule_decision(rules, subject_type=kind, value=value, argv=argv)
            if not decision.matched_rules:
                continue
            if decision.outcome not in ("allow", "ask"):
                raise PermissionError(denied)
            if kind == "skill":
                matched_skill = True
            ask |= decision.outcome == "ask"
    except (ValueError, TypeError, PermissionSubjectLimitError):
        raise PermissionError(denied) from None
    approval_id = policy.get("approval_policy_id")
    if not matched_skill or (ask and (type(approval_id) is not int or approval_id <= 0)):
        raise PermissionError(denied)
    return ask
