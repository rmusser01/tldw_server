"""Owner-scoped VN script audio lookup shared by publishing and playback."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tldw_Server_API.app.core.AuthNZ.repos.generated_files_repo import AuthnzGeneratedFilesRepo


async def _default_generated_files_repo() -> AuthnzGeneratedFilesRepo:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.repos.generated_files_repo import AuthnzGeneratedFilesRepo

    return AuthnzGeneratedFilesRepo(db_pool=await get_db_pool())


async def resolve_accessible_audio_refs(
    program: Mapping[str, Any],
    *,
    files_repo: AuthnzGeneratedFilesRepo | None = None,
    owner_user_id: int,
) -> dict[str, dict[str, Any]]:
    """Resolve only live audio files owned by the script owner."""
    raw_refs = program.get("media_refs")
    if not isinstance(raw_refs, Mapping):
        return {}

    media_ref_ids: dict[str, int] = {}
    for media_ref, metadata in raw_refs.items():
        if not isinstance(media_ref, str) or not isinstance(metadata, Mapping):
            continue
        generated_file_id = metadata.get("generated_file_id")
        if isinstance(generated_file_id, int) and not isinstance(generated_file_id, bool):
            media_ref_ids[media_ref] = generated_file_id

    if not media_ref_ids:
        return {}

    if files_repo is None:
        files_repo = await _default_generated_files_repo()
    records = await files_repo.get_files_by_ids(list(set(media_ref_ids.values())))
    records_by_id = {int(record["id"]): record for record in records if record.get("id") is not None}
    resolved: dict[str, dict[str, Any]] = {}
    for media_ref, generated_file_id in media_ref_ids.items():
        record = records_by_id.get(generated_file_id)
        if record is None or not _is_accessible_audio_record(record, owner_user_id=owner_user_id):
            continue
        resolved[media_ref] = {
            "generated_file_id": generated_file_id,
            "mime_type": str(record.get("mime_type") or ""),
            "owner_user_id": owner_user_id,
        }
    return resolved


def _is_accessible_audio_record(record: Mapping[str, Any] | None, *, owner_user_id: int) -> bool:
    if not isinstance(record, Mapping):
        return False
    if int(record.get("user_id") or -1) != int(owner_user_id):
        return False
    if bool(record.get("is_deleted")):
        return False
    return str(record.get("mime_type") or "").startswith("audio/")
