"""Private media observations from accepted Chatbook import work."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from loguru import logger

from tldw_Server_API.app.core.DB_Management.chacha.native_ownership_types import (
    NativeAdmission,
    encode_native_admission,
)
from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError

CHATBOOK_ARCHIVE_MEDIA_INVENTORY_KEY = "chatbook_archive_media_inventory_v1"
OPENWEBUI_MEDIA_INVENTORY_KEY = "openwebui_media_inventory_v1"
MAX_OBSERVED_MEDIA = 64
MAX_OBSERVED_ARTIFACTS = 64
MAX_OBSERVED_CHROMA_RECORDS = 64


@dataclass
class ImportedMediaCreation:
    """Producer-issued identities observed in the configured MediaDB."""

    media_uuid: str
    initial_version_uuid: str
    original_file_uuid: str | None = None
    artifact_file_uuids: list[str] = field(default_factory=list)
    media_vector_version: int | None = None


@dataclass(frozen=True)
class ImportedChromaEmbeddings:
    """New record identities observed inside one persistent Chroma storage session."""

    collection_id: str
    storage_identity: tuple[int, int, int, int]
    record_id_hashes: list[str]


@dataclass
class ImportMediaInventory:
    """Track fresh creations and any unqualified external work during traversal."""

    created: list[ImportedMediaCreation] = field(default_factory=list)
    chroma_embeddings: list[ImportedChromaEmbeddings] = field(default_factory=list)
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
                    media = _read_owned_personal_media(media_db, media_id, owner_user_id) or {}
                    if media.get("uuid") == media_uuid:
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

    def media_vector_target(
        self, media_db: Any, media_id: int, owner_user_id: int | None,
    ) -> tuple[ImportedMediaCreation, int] | None:
        """Observe a vector target created by this archive before mutating it."""
        row = _read_owned_personal_media(media_db, media_id, owner_user_id)
        if row is None:
            return None
        creation = next((target for target in self.created if target.media_uuid == row.get("uuid")), None)
        version = row.get("version")
        if creation is None or type(version) is not int or version < 1:
            return None
        if row.get("vector_embedding") and creation.media_vector_version != version:
            return None
        return creation, version

    def record_media_vector(
        self, media_db: Any, media_id: int, owner_user_id: int | None,
        target: tuple[ImportedMediaCreation, int] | None, result: dict[str, int | str], vector: bytes,
    ) -> None:
        """Confirm the versioned vector write against a committed Media read."""
        if target is not None:
            creation, prior_version = target
            written = prior_version + 1
            row = _read_owned_personal_media(media_db, media_id, owner_user_id) or {}
            if (
                result == {"media_id": media_id, "media_uuid": creation.media_uuid, "version": written}
                and row.get("uuid") == creation.media_uuid and row.get("version") == written
                and row.get("vector_embedding") == vector
            ):
                creation.media_vector_version = written
                return
        self.unqualified = True

    def can_observe_chroma(self, record_count: int) -> bool:
        """Keep the total number of Chroma record identities bounded per import."""
        recorded = sum(len(batch.record_id_hashes) for batch in self.chroma_embeddings)
        return recorded + record_count <= MAX_OBSERVED_CHROMA_RECORDS

    def record_chroma_embeddings(
        self, collection_id: str, storage_identity: tuple[int, int, int, int], record_ids: set[str],
    ) -> None:
        """Retain opaque record digests instead of archive-supplied identifiers."""
        self.chroma_embeddings.append(ImportedChromaEmbeddings(
            collection_id=collection_id,
            storage_identity=storage_identity,
            record_id_hashes=sorted(hashlib.sha256(item_id.encode()).hexdigest() for item_id in record_ids),
        ))

    def to_metadata(self, *, job_id: str, admission: NativeAdmission, lease_id: str) -> dict[str, Any]:
        """Bind the completed observation to the original acceptance and worker claim."""
        creations = []
        for target in self.created:
            record = asdict(target)
            if not record["artifact_file_uuids"]:
                record.pop("artifact_file_uuids")
            if record["media_vector_version"] is None:
                record.pop("media_vector_version")
            creations.append(record)
        return {
            "job_id": job_id,
            "admission": encode_native_admission(admission),
            "claim_lease_id": lease_id,
            "created": creations,
            "unqualified": self.unqualified,
            **({"chroma_embeddings": [asdict(batch) for batch in self.chroma_embeddings]}
               if self.chroma_embeddings else {}),
        }


def _read_owned_personal_media(
    media_db: Any, media_id: int, owner_user_id: int | None,
) -> dict[str, Any] | None:
    """Check the actual Media row before using its version as ownership evidence."""
    if owner_user_id is None:
        return None
    try:
        row = media_db.get_media_by_id(media_id)
    except (AttributeError, DatabaseError, TypeError, ValueError):
        return None
    if (
        row is not None and row.get("owner_user_id") == owner_user_id
        and row.get("visibility") == "personal" and row.get("client_id") == str(owner_user_id)
    ):
        return row
    return None


def chroma_storage_identity(path: Path) -> tuple[int, int, int, int] | None:
    """Identify the unaliased directory and catalog without retaining their paths."""
    from tldw_Server_API.app.core.DB_Management.chroma_existing_state import chroma_catalog_identity

    try:
        return chroma_catalog_identity(path, require_single_link=True)
    except (ChromaStorageError, OSError):
        return None


def uses_local_chroma_catalog(chroma: Any, root: Path) -> bool:
    """Qualify the active local SDK rather than inferring its backend from the manager's cache."""
    try:
        config = chroma.client.get_settings()
        return (
            config.chroma_api_impl == "chromadb.api.rust.RustBindingsAPI" and config.is_persistent is True
            and Path(config.persist_directory).resolve() == root
        )
    except Exception:  # noqa: BLE001 -- Unsupported SDK settings leave ownership unqualified.
        logger.debug("Chatbook import could not qualify the active Chroma backend")
        return False


def read_chroma_record_ids(collection: Any, ids: list[str]) -> set[str] | None:
    """Read only the requested identities and refuse missing or inconsistent evidence."""
    try:
        rows = collection.get(ids=ids, include=[])["ids"]
        if isinstance(rows, list) and set(rows).issubset(ids) and len(rows) == len(set(rows)):
            return set(rows)
    except Exception:  # noqa: BLE001 -- Chroma SDK failures leave this attempt unqualified.
        logger.debug("Chatbook import could not observe Chroma record identities")
    return None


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
