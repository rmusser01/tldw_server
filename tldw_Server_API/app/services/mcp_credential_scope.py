"""Validate MCP credential ownership when granting and consuming a binding."""

from __future__ import annotations

from typing import Any

from tldw_Server_API.app.core.AuthNZ.repos.managed_secret_refs_repo import ManagedSecretRefsRepo
from tldw_Server_API.app.core.AuthNZ.repos.mcp_hub_repo import McpHubRepo, parse_managed_secret_ref_id
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo


async def includes_target(repo: McpHubRepo, resource: dict[str, Any], target: dict[str, Any]) -> bool:
    """Require the same owner or a current parent relationship."""
    kind = resource.get("owner_scope_type")
    child = target.get("owner_scope_type")
    ids = {"org", "team", "user"}
    if child not in ids and child != "global":
        return False
    if child != "global" and not target.get("owner_scope_id"):
        return False
    if kind == "global":
        return resource.get("owner_scope_id") is None
    if kind not in ids or not resource.get("owner_scope_id") or child == "global":
        return False
    owner_id = int(resource["owner_scope_id"])
    child_id = int(target["owner_scope_id"])
    if kind == child:
        return owner_id == child_id
    memberships = AuthnzOrgsTeamsRepo(repo.db_pool)
    if kind == "org":
        orgs, _ = await memberships.list_organizations(org_ids=[owner_id])
        if not orgs or not orgs[0].get("is_active"):
            return False
    if kind == "org" and child == "team":
        team = await memberships.get_team(child_id)
        return bool(team and team.get("is_active") and team.get("org_id") == owner_id)
    if kind == "org" and child == "user":
        member = await memberships.get_org_member(owner_id, child_id)
        return bool(member and member.get("status") == "active")
    if kind == "team" and child == "user":
        teams = await memberships.list_active_team_memberships_for_user(child_id)
        return any(row["team_id"] == owner_id for row in teams)
    return False


async def binding_allowed(repo: McpHubRepo, binding: dict[str, Any]) -> bool:
    """Reload both sides of the grant so stale policies cannot authorize moved credentials."""
    if binding.get("binding_mode") != "grant":
        return False
    kind = binding.get("binding_target_type")
    target_id = binding.get("binding_target_id")
    if not str(target_id).isdecimal():
        return False
    if kind == "profile":
        target = await repo.get_permission_profile(int(target_id))
    elif kind == "assignment":
        target = await repo.get_policy_assignment(int(target_id))
    else:
        return False
    if not target:
        return False
    server = await repo.get_external_server(str(binding["external_server_id"]))
    if not server or not await includes_target(repo, server, target):
        return False
    ref_id = parse_managed_secret_ref_id(binding.get("credential_ref"))
    if ref_id is None:
        return binding.get("credential_ref") in ("slot", "server")
    ref = await ManagedSecretRefsRepo(repo.db_pool).get_ref(ref_id, include_revoked=True)
    return bool(ref and await includes_target(repo, ref, target))
