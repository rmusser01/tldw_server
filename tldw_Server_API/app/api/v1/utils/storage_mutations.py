"""Shared publication checks and error handling for file and trash routes."""
from __future__ import annotations

from typing import Any

from fastapi import HTTPException

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user_id
from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError, StorageError
from tldw_Server_API.app.core.AuthNZ.repos.generated_files_repo import SOURCE_FEATURE_VN_ASSETS
from tldw_Server_API.app.core.DB_Management.VNAssetPacks_DB import VNAssetPacksRepository
from tldw_Server_API.app.services.storage_quota_service import StorageQuotaService


async def _purge_owned_files(
    service: StorageQuotaService, records: list[dict[str, Any]], *, trash_only: bool = False,
) -> int:
    """Keep database and filesystem details out of permanent deletion failures."""
    try:
        return await service.purge_generated_files(records, trash_only=trash_only)
    except (DatabaseError, StorageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=500, detail="Could not permanently delete file. Retry deletion.") from exc


async def _require_import_files_published(file_records: list[dict[str, Any]], user_id: int) -> None:
    """Reject mutations of files that belong to an unfinished VN import."""
    import_ids = set()
    for record in file_records:
        if record.get("source_feature") != SOURCE_FEATURE_VN_ASSETS:
            continue
        parts = str(record.get("storage_path") or "").split("/")
        if len(parts) == 4 and parts[:2] == ["vn_assets", "imports"] and parts[2].isascii() and parts[2].isdigit():
            import_ids.add(int(parts[2]))
    if not import_ids:
        return
    db = await get_chacha_db_for_user_id(user_id)
    repo = VNAssetPacksRepository.initialized(db)
    for import_id in import_ids:
        journal = repo.get_import_journal(import_id, owner_user_id=user_id)
        if journal is None or not journal["completed_at"]:
            raise HTTPException(status_code=409, detail="vn_import_file_still_staged")
