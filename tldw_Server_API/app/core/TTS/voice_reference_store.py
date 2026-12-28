"""Atomic per-voice sidecars and fingerprints of the processed audio they describe."""

from __future__ import annotations

import os
import stat
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, PrivateAttr

from tldw_Server_API.app.core.Infrastructure.distributed_lock import FileLock


def file_identity(path: Path) -> str | None:
    """Return a cheap change token for a regular recording without following file symlinks."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    return f"{info.st_dev}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}:{info.st_ctime_ns}"


class VoiceReferenceMetadata(BaseModel):
    """Provider artifacts and the original values used to merge concurrent updates."""

    voice_id: str
    reference_text: str | None = None
    voice_clone_prompt_b64: str | None = None
    voice_clone_prompt_format: str | None = None
    provider_artifacts: dict[str, dict[str, Any]] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    audio_filename: str | None = None
    audio_identity: str | None = None
    _original: dict[str, Any] = PrivateAttr(default_factory=dict)

    def touch(self) -> None:
        self.updated_at = datetime.utcnow()

    def bind_audio(self, path: Path) -> None:
        """Reject a changed input instead of attaching old codes to its replacement."""
        identity = file_identity(path)
        if not identity or (self.audio_identity and self.audio_identity != identity):
            raise ValueError("Voice recording changed")
        self.audio_filename = path.name
        self.audio_identity = identity

    def matches_audio(self, document: Path) -> bool:
        """Older sidecars have no fingerprint and are upgraded at the next encode."""
        if not self.audio_identity:
            return True
        name = self.audio_filename
        if not name or Path(name).name != name:
            raise ValueError("Invalid voice filename")
        return file_identity(document.parent.parent / "processed" / name) == self.audio_identity


def read_metadata(path: Path) -> VoiceReferenceMetadata | None:
    """Read one complete version without a writer lock. Reject corrupt documents."""
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        return None
    metadata: VoiceReferenceMetadata = VoiceReferenceMetadata.model_validate_json(content)
    if metadata.voice_id != path.stem:
        raise ValueError("Voice metadata ID mismatch")
    if not metadata.matches_audio(path):
        return None
    metadata._original = metadata.model_dump()
    return metadata


def _merge(latest: VoiceReferenceMetadata, update: VoiceReferenceMetadata) -> None:
    """Apply only edited fields and provider keys, including explicit deletions."""
    before = update._original
    for field in ("reference_text", "voice_clone_prompt_b64", "voice_clone_prompt_format"):
        value = getattr(update, field)
        if value != before.get(field):
            setattr(latest, field, value)
    old = before.get("provider_artifacts", {})
    for key in old.keys() - update.provider_artifacts.keys():
        if latest.provider_artifacts.get(key) == old[key]:
            latest.provider_artifacts.pop(key, None)
    for key, value in update.provider_artifacts.items():
        if value != old.get(key):
            latest.provider_artifacts[key] = value
    if update.audio_identity:
        latest.audio_identity = update.audio_identity
        latest.audio_filename = update.audio_filename


def write_metadata(path: Path, update: VoiceReferenceMetadata) -> None:
    """Merge under a native cross-process lock and publish by same-directory rename."""
    with FileLock(path.with_suffix(".lock"), timeout=5):
        latest = read_metadata(path)
        if latest is None:
            if update._original:
                raise ValueError("Voice metadata was removed or its recording changed")
            latest = update.model_copy(deep=True)
        else:
            _merge(latest, update)
        latest.touch()
        stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
        staging = Path(stream.name)
        try:
            with stream:
                stream.write(latest.model_dump_json().encode("utf-8"))
                stream.flush()
                os.fsync(stream.fileno())
            if not latest.matches_audio(path):
                raise ValueError("Voice recording changed during encoding")
            os.replace(staging, path)
        finally:
            staging.unlink(missing_ok=True)
        if os.name == "posix":
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        update.updated_at = latest.updated_at
        update._original = update.model_dump()


def delete_metadata(path: Path) -> None:
    """Serialize removal with publication, leaving the stable lock inode in place."""
    with FileLock(path.with_suffix(".lock"), timeout=5):
        path.unlink(missing_ok=True)
