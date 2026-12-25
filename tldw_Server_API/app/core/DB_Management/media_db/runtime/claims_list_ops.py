"""Package-owned claims list read helper."""

from __future__ import annotations

from typing import Any

from tldw_Server_API.app.core.Utils.claims_pagination import claim_page_bounds
from tldw_Server_API.app.core.DB_Management.media_db.runtime.claims_visibility import claim_visibility
from tldw_Server_API.app.core.DB_Management.scope_context import get_scope


def list_claims(
    self,
    *,
    media_id: int | None = None,
    owner_user_id: int | None = None,
    org_id: int | None = None,
    team_id: int | None = None,
    review_status: str | None = None,
    reviewer_id: int | None = None,
    review_group: str | None = None,
    claim_cluster_id: int | None = None,
    limit: int = 100,
    offset: int = 0,
    include_lookahead: bool = False,
    include_deleted: bool = False,
) -> list[dict[str, Any]]:
    """List claims with optional media and scope filtering."""
    limit, offset = claim_page_bounds(limit, offset, include_lookahead=include_lookahead)

    visible, params = claim_visibility(get_scope(), include_deleted=include_deleted, owner_user_id=owner_user_id)
    conditions = [visible]
    if media_id is not None:
        conditions.append("c.media_id = ?")
        params.append(int(media_id))
    if org_id is not None:
        conditions.append("m.org_id = ?")
        params.append(int(org_id))
    if team_id is not None:
        conditions.append("m.team_id = ?")
        params.append(int(team_id))
    if review_status is not None:
        conditions.append("c.review_status = ?")
        params.append(str(review_status))
    if reviewer_id is not None:
        conditions.append("c.reviewer_id = ?")
        params.append(int(reviewer_id))
    if review_group is not None:
        conditions.append("c.review_group = ?")
        params.append(str(review_group))
    if claim_cluster_id is not None:
        conditions.append("c.claim_cluster_id = ?")
        params.append(int(claim_cluster_id))

    sql = (
        "SELECT c.id, c.media_id, c.chunk_index, c.span_start, c.span_end, c.claim_text, "  # nosec B608
        "c.confidence, c.extractor, c.extractor_version, c.chunk_hash, c.created_at, c.uuid, "
        "c.last_modified, c.version, c.client_id, "
        "c.review_status, c.reviewer_id, c.review_group, c.reviewed_at, "
        "c.review_notes, c.review_version, c.review_reason_code, c.claim_cluster_id, "
        "m.title AS media_title, m.visibility AS media_visibility, "
        "m.owner_user_id AS media_owner_user_id, m.org_id AS media_org_id, "
        "m.team_id AS media_team_id, m.client_id AS media_client_id "
        "FROM Claims c JOIN Media m ON c.media_id = m.id "
        f"WHERE {' AND '.join(conditions)} "
        "ORDER BY c.media_id ASC, c.chunk_index ASC, c.id ASC "
        "LIMIT ? OFFSET ?"
    )
    params.extend([limit, offset])
    rows = self.execute_query(sql, tuple(params)).fetchall()
    return [dict(row) for row in rows]
