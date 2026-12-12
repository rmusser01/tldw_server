"""One normalized grant plan for admin preview and OIDC login reconciliation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import DEFAULT_BASE_TEAM_NAME

Grant = tuple[str, str]


def _targets(keys: set[Grant], kind: str) -> list:
    refs = [ref for key, ref in keys if key == kind]
    return sorted(refs) if kind == "role" else sorted(map(int, refs))


@dataclass
class GrantPlan:
    """Separate effective permissions from provider interests and manual protection."""

    wanted: set[Grant] = field(default_factory=set)
    held: set[Grant] = field(default_factory=set)
    owned: set[Grant] = field(default_factory=set)
    others: set[Grant] = field(default_factory=set)
    protected: set[Grant] = field(default_factory=set)
    parents: dict[Grant, Grant] = field(default_factory=dict)
    children: dict[int, set[Grant]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    resolution_failed: bool = False

    def skip_unavailable(self, kinds: set[str]) -> None:
        """Keep existing grants intact if a batch could not establish their current status."""
        self.wanted = {key for key in self.wanted if key[0] not in kinds}
        self.owned = {key for key in self.owned if key[0] not in kinds}
        self.warnings.append("Failed to resolve current grants for " + ", ".join(sorted(kinds)))

    def read_memberships(self, rows: list[dict[str, Any]]) -> None:
        """Track independent teams by parent, excluding the automatically enrolled base team."""
        for row in rows:
            org_id, team_id = row.get("org_id"), row.get("team_id")
            if org_id is None:
                continue
            if team_id is None:
                key = ("org", str(org_id))
            else:
                key = ("team", str(team_id))
                self.parents[key] = ("org", str(org_id))
                if str(row.get("team_name") or "").strip() != DEFAULT_BASE_TEAM_NAME:
                    self.children.setdefault(int(org_id), set()).add(key)
            self.held.add(key)
            if str(row.get("role") or "member").strip().lower() != "member":
                self.protected.add(key)

    def read_ownership(self, rows: list[dict[str, Any]], provider_id: int) -> None:
        """Index provenance by provider without treating every existing grant as managed."""
        for row in rows:
            kind = str(row["grant_kind"]).strip().lower()
            ref = str(row["target_ref"]).strip()
            if kind not in {"role", "team", "org"} or not ref:
                continue
            if kind != "role" and not ref.isdecimal():
                continue
            keys = self.owned if row["identity_provider_id"] == provider_id else self.others
            keys.add((kind, ref))

    def affected_organizations(self, changes: set[Grant]) -> set[int]:
        """Collect only parents whose child or direct access will actually change."""
        scopes = {self.parents.get(key, key) for key in changes}
        return {int(ref) for kind, ref in scopes if kind == "org"}

    def stale(self, revoke: bool) -> set[Grant]:
        """An unavailable team lookup cannot be interpreted as removal of a mapping."""
        if not revoke or self.resolution_failed:
            return set()
        return self.owned - self.wanted

    def removals(self, stale: set[Grant]) -> set[Grant]:
        """Only remove effective access when this is its last provider and it is still ordinary."""
        candidates = (stale & self.held) - self.others - self.protected
        return {key for key in candidates if key[0] != "org" or not self.children.get(int(key[1]), set()) - candidates}

    def preview(self, mode: str, revoke: bool) -> dict[str, Any]:
        """Preview effective changes, excluding ownership-only bookkeeping."""
        additions = self.wanted - self.held
        removals = self.removals(self.stale(revoke))
        return {
            "mode": mode,
            "would_change": bool(additions or removals),
            "grant_org_ids": _targets(additions, "org"),
            "grant_team_ids": _targets(additions, "team"),
            "grant_roles": _targets(additions, "role"),
            "revoke_org_ids": _targets(removals, "org"),
            "revoke_team_ids": _targets(removals, "team"),
            "revoke_roles": _targets(removals, "role"),
            "warnings": self.warnings,
        }


def apply_result(mode: str, applied: set[Grant], removed: set[Grant]) -> dict[str, Any]:
    """Preserve the login response including already-held grants managed by this provider."""
    return {
        "mode": mode,
        "applied": bool(applied or removed),
        "org_ids": _targets(applied, "org"),
        "team_ids": _targets(applied, "team"),
        "roles": _targets(applied, "role"),
        "revoked_org_ids": _targets(removed, "org"),
        "revoked_team_ids": _targets(removed, "team"),
        "revoked_roles": _targets(removed, "role"),
    }
