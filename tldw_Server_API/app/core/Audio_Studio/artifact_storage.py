"""Resolve owned Audio Studio files for media delivery and Ready export assembly."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import TYPE_CHECKING

from tldw_Server_API.app.core.Audio_Studio.section_audio_storage import SECTION_AUDIO_ARTIFACT_TYPES
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.exceptions import (
    InvalidStoragePathError,
    InvalidStorageUserIdError,
    StoragePathValidationError,
    StorageUnavailableError,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.Collections_DB import AudioStudioArtifactRow, CollectionsDatabase


class AudioStudioArtifactPathError(ValueError):
    """Stable file-lookup error shared by API and worker."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code


def _contained_file(candidate: Path, roots: list[Path]) -> Path:
    try:
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError as exc:
        raise AudioStudioArtifactPathError(404, "audio_studio_artifact_file_not_found") from exc
    except (OSError, RuntimeError) as exc:
        raise AudioStudioArtifactPathError(400, "invalid_audio_studio_artifact_path") from exc
    if resolved.is_file():
        for root in roots:
            try:
                if resolved.is_relative_to(root.resolve(strict=True)):
                    return resolved
            except (OSError, RuntimeError):
                continue
    raise AudioStudioArtifactPathError(400, "invalid_audio_studio_artifact_path")


def _hash_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def resolve_audio_studio_artifact_allocation(user_id: int | str, storage_path: str | None) -> tuple[Path, str]:
    """Get the owner root and allocation ID before accessing a pilot audio file."""
    key = str(storage_path or "").strip()
    if re.fullmatch(r"[0-9a-f]{32}\.wav", key) is None:
        raise AudioStudioArtifactPathError(400, "invalid_audio_studio_artifact_path")
    try:
        root = DatabasePaths.resolve_audio_studio_section_audio_dir(user_id).resolve()
    except (OSError, StoragePathValidationError) as exc:
        raise AudioStudioArtifactPathError(400, "invalid_audio_studio_artifact_path") from exc
    return root, key.removesuffix(".wav")


def resolve_owned_audio_studio_artifact_path(
    *, collections_db: CollectionsDatabase, user_id: int | str, artifact: AudioStudioArtifactRow,
) -> Path:
    """Resolve a previously authorized row to a file within the owner's storage."""
    key = str(artifact.storage_path or "").strip()
    if not key or "://" in key:
        raise AudioStudioArtifactPathError(400, "invalid_audio_studio_artifact_path")
    if artifact.artifact_type in SECTION_AUDIO_ARTIFACT_TYPES:
        root, allocation_id = resolve_audio_studio_artifact_allocation(user_id, artifact.storage_path)
        candidate = root / f"{allocation_id}.wav"
        path = _contained_file(candidate, [root])
        if path != candidate:
            raise AudioStudioArtifactPathError(400, "invalid_audio_studio_artifact_path")
        return path

    roots = [DatabasePaths.get_user_base_directory(user_id) / "outputs", DatabasePaths.get_user_temp_outputs_dir(user_id)]
    path = Path(key)
    if path.is_absolute():
        return _contained_file(path, roots)
    try:
        relative_filename = collections_db.resolve_output_storage_path(key)
    except (InvalidStoragePathError, InvalidStorageUserIdError, StorageUnavailableError) as exc:
        raise AudioStudioArtifactPathError(400, "invalid_audio_studio_artifact_path") from exc
    candidates = {
        _contained_file(root / relative_filename, roots) for root in roots if (root / relative_filename).exists()
    }
    if not candidates:
        raise AudioStudioArtifactPathError(404, "audio_studio_artifact_file_not_found")
    if len(candidates) == 1:
        return next(iter(candidates))
    if re.fullmatch(r"[0-9a-fA-F]{64}", artifact.content_hash or ""):
        matches = [candidate for candidate in candidates if _hash_file(candidate) == artifact.content_hash.lower()]
        if len(matches) == 1:
            return matches[0]
    raise AudioStudioArtifactPathError(409, "audio_studio_artifact_path_ambiguous")
