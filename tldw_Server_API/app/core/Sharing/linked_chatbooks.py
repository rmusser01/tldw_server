"""Resolve the owner's live Chatbook archive for a recipient preview."""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tldw_Server_API.app.core.Chatbooks.chatbook_models import ChatbookManifest, ExportStatus
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.Chatbooks.chatbook_validators import ChatbookValidator
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.exceptions import ValidationError


@dataclass(frozen=True)
class LinkedChatbook:
    name: str
    path: Path


def _archive_in(root: Path, candidate: Path) -> Path | None:
    resolved = candidate.resolve()
    return resolved if resolved.is_relative_to(root.resolve()) and resolved.is_file() else None


def resolve_chatbook(resource_id: str, owner_id: int | str, service: ChatbookService | None) -> LinkedChatbook | None:
    """Resolve a completed owner export or legacy file using owner-scoped storage."""
    if service is not None:
        job = service.get_export_job(resource_id)
        if job is not None:
            if str(job.user_id) != str(owner_id) or job.status != ExportStatus.COMPLETED or not job.output_path:
                return None
            if job.expires_at is not None:
                expires = job.expires_at
                if expires.tzinfo is None:
                    expires = expires.replace(tzinfo=timezone.utc)
                if expires <= datetime.now(timezone.utc):
                    return None
            path = _archive_in(Path(service.export_dir), Path(job.output_path))
            return LinkedChatbook(job.chatbook_name, path) if path else None
    name = Path(resource_id).name
    if not name or name in {".", ".."}:
        return None
    names = [name] if name.endswith(".chatbook") else [name, f"{name}.chatbook"]
    for root in (
        DatabasePaths.get_user_chatbooks_exports_dir(owner_id),
        DatabasePaths.get_user_chatbooks_imports_dir(owner_id),
    ):
        for filename in names:
            path = _archive_in(root, root / filename)
            if path:
                return LinkedChatbook(path.name, path)
    return None


def chatbook_preview(archive: LinkedChatbook) -> dict[str, Any] | None:
    """Project the normal manifest preview, excluding account data and archive internals."""
    valid, _ = ChatbookValidator.validate_zip_file(str(archive.path))
    if not valid:
        return None
    try:
        with zipfile.ZipFile(archive.path) as source, source.open("manifest.json") as entry:
            raw = entry.read(ChatbookValidator.MAX_MANIFEST_SIZE + 1)
        if len(raw) > ChatbookValidator.MAX_MANIFEST_SIZE:
            return None
        manifest = ChatbookManifest.from_dict(json.loads(raw))
    except (KeyError, TypeError, ValueError, OSError, ValidationError, zipfile.BadZipFile):
        return None
    counts: dict[str, int] = {}
    for item in manifest.content_items:
        kind = item.type.value
        counts[kind] = counts.get(kind, 0) + 1
    return {"name": manifest.name, "description": manifest.description, "content_counts": counts}
