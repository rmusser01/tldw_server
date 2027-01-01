"""Package-owned claims direct read helpers."""

from __future__ import annotations

from typing import Any

from tldw_Server_API.app.core.DB_Management.media_db.runtime.claims_visibility import claim_visibility
from tldw_Server_API.app.core.DB_Management.scope_context import get_scope


def get_claims_by_media(
    self,
    media_id: int,
    *,
    limit: int = 100,
    offset: int = 0,
    include_total: bool = False,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], int]:
    """Read claims and, when requested, count the same visible set before pagination."""
    visible, filters = claim_visibility(get_scope())
    source = f"FROM Claims c JOIN Media m ON m.id = c.media_id WHERE c.media_id = ? AND {visible}"
    params = (media_id, *filters)
    columns = (
        "c.id, c.media_id, c.chunk_index, c.span_start, c.span_end, c.claim_text, c.confidence, "
        "c.extractor, c.extractor_version, c.chunk_hash, c.created_at, c.uuid, c.last_modified, "
        "c.version, c.client_id, c.review_status, c.reviewer_id, c.review_group, c.reviewed_at, "
        "c.review_notes, c.review_version, c.review_reason_code, c.claim_cluster_id"
    )
    sql = f"SELECT {columns} {source} ORDER BY c.chunk_index ASC, c.id ASC LIMIT ? OFFSET ?"  # nosec B608
    rows = self.execute_query(sql, (*params, int(limit), max(0, int(offset)))).fetchall()
    items = [dict(row) for row in rows]
    if not include_total:
        return items
    row = self.execute_query(f"SELECT COUNT(*) AS total {source}", params).fetchone()  # nosec B608
    return items, int(row["total"])


def get_claim_with_media(
    self,
    claim_id: int,
    *,
    include_deleted: bool = False,
    require_active_source: bool = False,
) -> dict[str, Any] | None:
    """Fetch a claim by id with scoped media visibility metadata."""
    visible, params = claim_visibility(get_scope(), include_deleted=include_deleted, require_active_source=require_active_source)

    sql = (
        "SELECT c.id, c.media_id, c.chunk_index, c.span_start, c.span_end, c.claim_text, "  # nosec B608
        "c.confidence, c.extractor, c.extractor_version, c.chunk_hash, c.created_at, c.uuid, "
        "c.last_modified, c.version, c.client_id, c.deleted, "
        "c.review_status, c.reviewer_id, c.review_group, c.reviewed_at, "
        "c.review_notes, c.review_version, c.review_reason_code, c.claim_cluster_id, "
        "m.title AS media_title, m.visibility AS media_visibility, "
        "m.owner_user_id AS media_owner_user_id, m.org_id AS media_org_id, "
        "m.team_id AS media_team_id, m.client_id AS media_client_id "
        "FROM Claims c JOIN Media m ON c.media_id = m.id "
        f"WHERE c.id = ? AND {visible} "
        "LIMIT 1"
    )
    row = self.execute_query(sql, (int(claim_id), *params)).fetchone()
    return dict(row) if row else None


def get_claims_by_uuid(self, uuids: list[str]) -> list[dict[str, Any]]:
    """Fetch claims by UUID preserving backend row order."""
    if not uuids:
        return []
    placeholders = ",".join("?" * len(uuids))
    visible, filters = claim_visibility(get_scope())
    sql = (
        "SELECT c.id, c.uuid, c.media_id, c.chunk_index, c.claim_text, c.reviewer_id, c.review_group "  # nosec B608
        "FROM Claims c JOIN Media m ON m.id = c.media_id "
        f"WHERE c.uuid IN ({placeholders}) AND {visible}"
    )
    rows = self.execute_query(sql, (*uuids, *filters)).fetchall()
    return [dict(row) for row in rows]
