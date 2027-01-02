"""Resolve explicit destination bindings against the importing owner's character database."""

from tldw_Server_API.app.core.DB_Management.VNAssetPacks_DB import VNAssetPacksRepository
from tldw_Server_API.app.core.VN_Assets.portability.constants import VNPACK_CAST_SCHEMA_VERSION


def destination_cast(
    repo: VNAssetPacksRepository,
    *,
    version: str | None,
    mode: str,
    action: str,
    lead: int | None,
    guest: int | None,
    target_pack_id: int | None,
) -> dict[str, int] | None:
    """Never infer actor identities from source IDs or a partially matched pack."""
    if version != VNPACK_CAST_SCHEMA_VERSION:
        if guest is not None:
            raise ValueError("unexpected_guest_character")
        return None
    if mode != "create_new" or target_pack_id is not None or action != "link_existing_character":
        raise ValueError("cast_requires_new_pack_and_local_characters")
    if type(lead) is not int or type(guest) is not int or min(lead, guest) < 1 or lead == guest:
        raise ValueError("distinct_cast_characters_required")
    if repo.get_character(lead) is None or repo.get_character(guest) is None:
        raise ValueError("target_character_not_found")
    return {"lead": lead, "guest": guest}
