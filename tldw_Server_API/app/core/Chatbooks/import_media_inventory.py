"""Private media observations from accepted Chatbook import work."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any
from uuid import uuid4

from loguru import logger

from tldw_Server_API.app.core.DB_Management.chacha.native_ownership_types import (
    NativeAdmission,
    encode_native_admission,
)
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError

CHATBOOK_ARCHIVE_MEDIA_INVENTORY_KEY = "chatbook_archive_media_inventory_v1"
OPENWEBUI_MEDIA_INVENTORY_KEY = "openwebui_media_inventory_v1"
MAX_OBSERVED_MEDIA = 64
MAX_OBSERVED_ARTIFACTS = 64


@dataclass
class ImportedMediaCreation:
    """Producer-issued identities observed in the configured MediaDB."""

    media_uuid: str
    initial_version_uuid: str
    original_file_uuid: str | None = None
    artifact_file_uuids: list[str] = field(default_factory=list)


@dataclass
class ImportMediaInventory:
    """Track fresh creations and any unqualified external work during traversal."""

    created: list[ImportedMediaCreation] = field(default_factory=list)
    unqualified: bool = False
    finished: bool = False

    def next_initial_version_uuid(self) -> str | None:
        """Issue a creation marker while this inventory has room for a Media row."""
        return str(uuid4()) if len(self.created) < MAX_OBSERVED_MEDIA else None

    def record_creation(
        self, media_db: Any, media_id: int, media_uuid: str | None, initial_version_uuid: str | None,
        owner_user_id: int | None,
    ) -> ImportedMediaCreation | None:
        """Record an insert only when both rows show this attempt's original version and owner."""
        if media_uuid and initial_version_uuid and owner_user_id is not None:
            from tldw_Server_API.app.core.DB_Management.media_db.api import get_document_version

            try:
                initial = get_document_version(media_db, media_id, version_number=1, include_content=False) or {}
                if initial.get("uuid") == initial_version_uuid and initial.get("client_id") == str(owner_user_id):
                    media = media_db.get_media_by_id(media_id) or {}
                    if (
                        media.get("uuid") == media_uuid and media.get("owner_user_id") == owner_user_id
                        and media.get("visibility") == "personal" and media.get("client_id") == str(owner_user_id)
                    ):
                        creation = ImportedMediaCreation(media_uuid, initial_version_uuid)
                        self.created.append(creation)
                        return creation
            except (AttributeError, DatabaseError, KeyError, TypeError, ValueError):
                logger.debug("Chatbook import could not qualify the MediaDB creation")
        self.unqualified = True
        return None

    def record_artifact(
        self, creation: ImportedMediaCreation | None, media_db: Any, media_id: int, *,
        file_type: str, file_uuid: str | None, storage_path: str, owner_user_id: int | None,
    ) -> None:
        """Confirm archive file registrations within the same bounded receipt."""
        if (
            creation is None or not file_uuid
            or sum(len(row.artifact_file_uuids) for row in self.created) >= MAX_OBSERVED_ARTIFACTS
            or not has_registered_media_file(
                media_db, media_id, file_type=file_type, file_uuid=file_uuid,
                storage_path=storage_path, owner_user_id=owner_user_id,
            )
        ):
            self.unqualified = True
            return
        creation.artifact_file_uuids.append(file_uuid)

    def to_metadata(self, *, job_id: str, admission: NativeAdmission, lease_id: str) -> dict[str, Any]:
        """Bind the completed observation to the original acceptance and worker claim."""
        creations = []
        for target in self.created:
            record = asdict(target)
            if not record["artifact_file_uuids"]:
                record.pop("artifact_file_uuids")
            creations.append(record)
        return {
            "job_id": job_id,
            "admission": encode_native_admission(admission),
            "claim_lease_id": lease_id,
            "created": creations,
            "unqualified": self.unqualified,
        }


def has_registered_media_file(
    media_db: Any, media_id: int, *, file_type: str, file_uuid: str, storage_path: str,
    owner_user_id: int | None,
) -> bool:
    """Confirm the exact stored registration after the writer returns."""
    if owner_user_id is None:
        return False
    try:
        row = media_db.get_media_file(media_id, file_type)
    except (AttributeError, DatabaseError):
        return False
    return (
        row is not None and row.get("uuid") == file_uuid
        and row.get("client_id") == str(owner_user_id) and row.get("storage_path") == storage_path
    )


def proves_local_media_import(
    metadata: dict[str, Any], *, inventory_key: str, job_id: str, admission: NativeAdmission,
) -> bool:
    """Recognize only the exact empty inventory for this worker claim and owner."""
    lease_id = metadata.get("claim_lease_id")
    inventory = metadata.get(inventory_key)
    if not isinstance(lease_id, str) or not 1 <= len(lease_id) <= 128 or not isinstance(inventory, dict):
        return False
    return inventory.get("unqualified") is False and inventory == {
        "job_id": job_id,
        "admission": encode_native_admission(admission),
        "claim_lease_id": lease_id,
        "created": [],
        "unqualified": False,
    }
