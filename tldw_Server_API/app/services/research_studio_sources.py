"""Read generated files and Slides originals for native Research Studio exports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core.Sync_Contracts.research_studio_files import StudioSourceUnavailable


async def storage_record(file_id: int) -> dict[str, Any] | None:
    from .storage_quota_service import get_storage_service

    service = await get_storage_service()
    repo = await service.get_generated_files_repo()
    return await repo.get_file_by_id(file_id)


def presentation_snapshot(owner: int, path: Path, key: str, number: int) -> dict[str, Any]:
    """Load the requested version from the verified owner-local Slides database."""
    from ..core.Slides.slides_db import SlidesDatabase, SlidesDatabaseError, decode_presentation_version_payload

    try:
        db = SlidesDatabase(path, client_id=str(owner))
        try:
            if db.get_presentation_kind(key).content_kind != "structured_slides":
                raise ValueError("Unsupported Studio file reference")
            version = db.get_presentation_version(presentation_id=key, version=number)
            return decode_presentation_version_payload(version.payload_json)
        finally:
            db.close_connection()
    except SlidesDatabaseError as exc:
        raise StudioSourceUnavailable("Unavailable Studio presentation") from exc


def output_id(reference: object) -> int:
    from ..core.Slides.slides_assets import parse_slide_asset_ref

    return parse_slide_asset_ref(reference)[1]


def slide_body(content: str, metadata: dict[str, Any]) -> str:
    from ..core.Slides.visual_style_generation import slide_body_with_visuals, visual_blocks

    return slide_body_with_visuals(content, visual_blocks(metadata))


def export_json(deck: dict[str, Any]) -> str:
    from ..core.Slides.slides_export import export_presentation_json

    return export_presentation_json(deck)
