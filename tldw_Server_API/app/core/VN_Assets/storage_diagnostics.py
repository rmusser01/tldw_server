"""Owner-scoped VN registration totals and redacted cleanup history."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, get_args

from tldw_Server_API.app.core.VN_Assets.storage import generated_file_matches_vn_asset, generated_file_size_bytes
from tldw_Server_API.app.core.VN_Assets.vn_asset_schemas import ReviewStatus, VNAssetCleanupResponse

if TYPE_CHECKING:
    from tldw_Server_API.app.core.AuthNZ.repos.generated_files_repo import AuthnzGeneratedFilesRepo
    from tldw_Server_API.app.core.VN_Assets.service import VNAssetPackService

_PAGE_SIZE = 500


def _cleanup_summary(row: dict[str, Any]) -> dict[str, Any]:
    """Expose only counts and receipt identity, including unfinished cleanups."""
    snapshot = json.loads(row["response_json"])
    result = VNAssetCleanupResponse.model_validate(snapshot) if snapshot else VNAssetCleanupResponse(dry_run=False)
    status = "partial_failure" if result.failed_step else "completed"
    return {
        "audit_id": row["id"],
        "pack_id": row["pack_id"],
        "updated_at": str(row["updated_at"]),
        "status": "in_progress" if row["status"] == "in_progress" else status,
        "files_deleted": result.files_deleted,
        "reclaimed_bytes": result.reclaimed_bytes,
        "blocked_count": result.blocked_count,
    }


async def storage_diagnostics(service: VNAssetPackService, files_repo: AuthnzGeneratedFilesRepo) -> dict[str, Any]:
    """Aggregate live owner-matched file registrations across all retained VN items."""
    repo = service.repo
    owner = service.owner_user_id
    groups = {status: {"file_count": 0, "registered_bytes": 0} for status in get_args(ReviewStatus)}
    offset = 0
    while True:
        items = await repo.run_pack_operation(
            repo.list_storage_items,
            owner_user_id=owner,
            offset=offset,
            limit=_PAGE_SIZE,
        )
        if items:
            ids = sorted({item["generated_file_id"] for item in items})
            records = {record["id"]: record for record in await files_repo.get_files_by_ids(ids)}
            for item in items:
                group = groups.get(item["review_status"])
                record = records.get(item["generated_file_id"])
                if (
                    group is None
                    or not record
                    or not generated_file_matches_vn_asset(
                        record,
                        user_id=owner,
                        item_id=item["id"],
                    )
                ):
                    continue
                group["file_count"] += 1
                group["registered_bytes"] += generated_file_size_bytes(record)
        if len(items) < _PAGE_SIZE:
            break
        offset += len(items)

    receipts = await repo.run_pack_operation(repo.recent_owner_cleanup_receipts, owner_user_id=owner, limit=20)
    return {
        "registered_bytes": sum(group["registered_bytes"] for group in groups.values()),
        "file_count": sum(group["file_count"] for group in groups.values()),
        "by_review_status": groups,
        "cleanup_history": [_cleanup_summary(row) for row in receipts],
    }
