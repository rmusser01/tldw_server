"""Visibility predicates for claim rows joined to their source as Claims c, Media m."""

from __future__ import annotations

from typing import Any

from tldw_Server_API.app.core.DB_Management.scope_context import ScopeContext, get_scope


def claim_visibility(
    scope: ScopeContext | None,
    *,
    include_deleted: bool = False,
    owner_user_id: int | None = None,
    require_active_source: bool = False,
) -> tuple[str, list[Any]]:
    """Build the same claim/source and owner filters for rows, counts and fallbacks."""
    conditions = [] if include_deleted else ["c.deleted IS FALSE"]
    if require_active_source or not include_deleted:
        conditions.extend(("m.deleted IS FALSE", "m.is_trash IS FALSE"))
    params: list[Any] = []
    owner = "COALESCE(CAST(m.owner_user_id AS TEXT), m.client_id)"
    if owner_user_id is not None:
        conditions.append(f"{owner} = ?")
        params.append(str(owner_user_id))
    if scope and not scope.is_admin:
        visible = []
        if scope.user_id is not None:
            visible.append(f"(COALESCE(m.visibility, 'personal') = 'personal' AND {owner} = ?)")
            params.append(str(scope.user_id))
        if scope.team_ids:
            placeholders = ",".join("?" * len(scope.team_ids))
            visible.append(f"(m.visibility = 'team' AND m.team_id IN ({placeholders}))")
            params.extend(scope.team_ids)
        if scope.org_ids:
            placeholders = ",".join("?" * len(scope.org_ids))
            visible.append(f"(m.visibility = 'org' AND m.org_id IN ({placeholders}))")
            params.extend(scope.org_ids)
        conditions.append("(" + " OR ".join(visible) + ")" if visible else "1 = 0")
    return " AND ".join(conditions) or "1 = 1", params


def visible_cluster_members() -> tuple[str, list[Any]]:
    """The membership rows whose claim and source are visible in the current scope."""
    visible, params = claim_visibility(get_scope())
    return (
        "SELECT cm.cluster_id, cm.claim_id, cm.cluster_joined_at "  # nosec B608
        "FROM claim_cluster_membership cm JOIN Claims c ON c.id = cm.claim_id "
        f"JOIN Media m ON m.id = c.media_id WHERE {visible}",
        params,
    )


def visible_claim_clusters() -> tuple[str, list[Any]]:
    """Keep unbound labels and hide a copied canonical label when its representative is hidden."""
    visible, filters = claim_visibility(get_scope())
    return (
        "SELECT cc.id, cc.user_id, cc.summary, cc.cluster_version, cc.watchlist_count, "  # nosec B608
        "cc.created_at, cc.updated_at, rep.id AS representative_claim_id, "
        "CASE WHEN cc.representative_claim_id IS NULL OR rep.id IS NOT NULL "
        "THEN cc.canonical_claim_text END AS canonical_claim_text "
        "FROM claim_clusters cc LEFT JOIN (SELECT c.id FROM Claims c JOIN Media m ON m.id = c.media_id "
        f"WHERE {visible}) rep ON rep.id = cc.representative_claim_id",
        filters,
    )
