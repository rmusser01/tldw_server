"""Private media observations from accepted Chatbook import work."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import execution_json
from tldw_Server_API.app.core.DB_Management.chacha.native_ownership_types import (
    NativeAdmission,
    encode_native_admission,
)
from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Chatbooks.hydration_media_storage import HydrationMediaCopy

CHATBOOK_ARCHIVE_MEDIA_INVENTORY_KEY = "chatbook_archive_media_inventory_v1"
OPENWEBUI_MEDIA_INVENTORY_KEY = "openwebui_media_inventory_v1"
OPENWEBUI_MEDIA_COUNT_KEY = "openwebui_registered_media_count"
HYDRATION_COPIES_KEY = "hydration_cleanup_v1"
HYDRATION_MEDIA_RETIREMENT_KEY = "hydration_media_retirement_v1"
HYDRATION_MEDIA_METADATA_KEY = "hydration_media_metadata_v1"
MAX_OBSERVED_MEDIA = 64
MAX_OBSERVED_ARTIFACTS = 64
MAX_OBSERVED_CHROMA_RECORDS = 64
_INVENTORY_KEYS = {"job_id", "admission", "claim_lease_id", "created", "unqualified"}
_MEDIA_KEYS = {"media_uuid", "initial_version_uuid", "original_file_uuid"}
_ARCHIVE_RETENTION_DIGEST = "library_retention_digest"
_LIBRARY_TYPES = {"media", "embedding"}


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
    archive_retention_blocked: bool = False
    hydration_copies: list[HydrationMediaCopy] = field(default_factory=list)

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

    def confirm_archive_library_retention(self, metadata: dict[str, Any]) -> None:
        """Bind independent MediaDB restores to the completed worker observation."""
        inventory = metadata.get(CHATBOOK_ARCHIVE_MEDIA_INVENTORY_KEY)
        if self.finished and not self.archive_retention_blocked and isinstance(inventory, dict):
            digest = _archive_retention_digest(metadata, inventory)
            if digest is not None:
                inventory[_ARCHIVE_RETENTION_DIGEST] = digest

    def observe_archive_media_retention(
        self, source_url: object, artifacts: list[dict[str, Any]], restored_artifacts: int, *, has_transcripts: bool,
    ) -> None:
        """Require a supported independent source and complete bundled file restores."""
        chat_origin = isinstance(source_url, str) and source_url.strip().lower().startswith(
            ("openwebui:", "chat:", "chats:"),
        )
        if chat_origin or has_transcripts or restored_artifacts != sum(bool(artifact.get("bundled")) for artifact in artifacts):
            self.archive_retention_blocked = True

    def confirm_hydration_cleanup(self, metadata: dict[str, Any], registered: int) -> None:
        """Bind a complete non-processing hydration observation to the terminal claim."""
        metadata[OPENWEBUI_MEDIA_COUNT_KEY] = registered
        inventory = metadata.get(OPENWEBUI_MEDIA_INVENTORY_KEY)
        if (
            not self.finished or self.unqualified or not isinstance(inventory, dict)
            or not 0 < registered == len(self.created) == len(self.hydration_copies)
        ):
            return
        copies = [copy.to_metadata() for copy in self.hydration_copies]
        digest = _hydration_cleanup_digest(metadata, inventory, copies)
        if digest is not None:
            inventory[HYDRATION_COPIES_KEY] = {"copies": copies, "digest": digest}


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


def _qualified_import_inventory(
    metadata: dict[str, Any], *, inventory_key: str, job_id: str, admission: NativeAdmission,
) -> dict[str, Any] | None:
    """Match a complete observation to its original import and worker claim."""
    lease_id = metadata.get("claim_lease_id")
    inventory = metadata.get(inventory_key)
    if not isinstance(lease_id, str) or not 1 <= len(lease_id) <= 128 or not isinstance(inventory, dict):
        return None
    if (
        inventory.get("unqualified") is not False
        or inventory.get("job_id") != job_id or inventory.get("claim_lease_id") != lease_id
        or inventory.get("admission") != encode_native_admission(admission)
    ):
        return None
    return inventory


def proves_local_media_import(
    metadata: dict[str, Any], *, inventory_key: str, job_id: str, admission: NativeAdmission,
) -> bool:
    """Recognize only the exact empty inventory for this worker claim and owner."""
    inventory = _qualified_import_inventory(metadata, inventory_key=inventory_key, job_id=job_id, admission=admission)
    if inventory is None or inventory.keys() != _INVENTORY_KEYS or inventory["created"] != []:
        return False
    if inventory_key == CHATBOOK_ARCHIVE_MEDIA_INVENTORY_KEY:
        restored = metadata.get("imported_items")
        return isinstance(restored, dict) and _LIBRARY_TYPES.isdisjoint(restored)
    count = metadata.get(OPENWEBUI_MEDIA_COUNT_KEY, 0)
    return type(count) is int and count == 0


def _hydration_cleanup_digest(
    metadata: dict[str, Any], observation: dict[str, Any], copies: list[dict[str, Any]],
) -> str | None:
    parameters = metadata.get("hydration_parameters")
    count = metadata.get(OPENWEBUI_MEDIA_COUNT_KEY)
    if (
        not isinstance(parameters, dict) or parameters.get("process_supported_files") is not False
        or type(count) is not int or not 1 <= count == len(copies) <= MAX_OBSERVED_MEDIA
        or observation.keys() != _INVENTORY_KEYS
    ):
        return None
    try:
        canonical = execution_json([parameters, observation, count, copies]).encode("utf-8")
    except (TypeError, ValueError, RecursionError):
        return None
    return hashlib.sha256(canonical).hexdigest()


def read_hydration_cleanup_copies(
    metadata: dict[str, Any], *, job_id: str, admission: NativeAdmission,
) -> tuple[HydrationMediaCopy, ...]:
    """Decode only the exact completed hydration receipt and its full original inventory."""
    from tldw_Server_API.app.core.Chatbooks.hydration_media_storage import HydrationMediaCopy

    inventory = _qualified_import_inventory(
        metadata, inventory_key=OPENWEBUI_MEDIA_INVENTORY_KEY, job_id=job_id, admission=admission,
    )
    failure = "native_erasure_hydration_media_unqualified"
    if inventory is None:
        raise ValueError(failure)
    observation = dict(inventory)
    cleanup = observation.pop(HYDRATION_COPIES_KEY, None)
    if type(cleanup) is not dict or cleanup.keys() != {"copies", "digest"} or type(cleanup["copies"]) is not list:
        raise ValueError(failure)
    digest = _hydration_cleanup_digest(metadata, observation, cleanup["copies"])
    if digest is None or digest != cleanup["digest"]:
        raise ValueError(failure)
    copies = tuple(HydrationMediaCopy.from_metadata(item) for item in cleanup["copies"])
    expected = [dict(zip(("media_uuid", "initial_version_uuid", "original_file_uuid"), copy.identities, strict=True))
                for copy in copies]
    if observation["created"] != expected or len({copy.media_id for copy in copies}) != len(copies):
        raise ValueError(failure)
    return copies


def _is_uuid(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 36:
        return False
    try:
        return str(UUID(value)) == value
    except ValueError:
        return False


def _valid_archive_media(row: Any) -> bool:
    if not isinstance(row, dict) or not _MEDIA_KEYS <= row.keys() <= _MEDIA_KEYS | {
        "artifact_file_uuids", "media_vector_version",
    }:
        return False
    files = row.get("artifact_file_uuids", [])
    version = row.get("media_vector_version", 2)
    return (
        _is_uuid(row["media_uuid"]) and _is_uuid(row["initial_version_uuid"])
        and row["original_file_uuid"] is None and type(version) is int and version > 1
        and isinstance(files, list) and len(files) <= MAX_OBSERVED_ARTIFACTS
        and all(_is_uuid(file) for file in files)
    )


def _archive_retention_digest(metadata: dict[str, Any], inventory: dict[str, Any]) -> str | None:
    """Match complete MediaDB observations to the original library-only restore."""
    parameters = metadata.get("import_parameters")
    restored = metadata.get("imported_items")
    if (
        inventory.keys() != _INVENTORY_KEYS or inventory["unqualified"] is not False
        or not isinstance(parameters, dict) or parameters.get("source_format") != "chatbook"
        or not isinstance(restored, dict) or any(type(count) is not int for count in restored.values())
    ):
        return None
    selections = parameters.get("content_selections")
    if (
        parameters.get("selection_mode") != "allowlist" or not isinstance(selections, dict)
        or "media" not in selections or not selections.keys() <= _LIBRARY_TYPES
        or any(not isinstance(ids, list) or not ids or not all(type(item) is str and item for item in ids)
               for ids in selections.values())
        or parameters.get("import_media") is not True
    ):
        return None
    media = inventory["created"]
    if (
        not isinstance(media, list) or not 1 <= len(media) <= min(len(selections["media"]), MAX_OBSERVED_MEDIA)
        or not all(_valid_archive_media(row) for row in media)
    ):
        return None
    expected = {"media": len(media)}
    embeds = sum("media_vector_version" in row for row in media)
    if embeds:
        if parameters.get("import_embeddings") is not True or embeds > len(selections.get("embedding", [])):
            return None
        expected["embedding"] = embeds
    files = [file for row in media for file in row.get("artifact_file_uuids", [])]
    if (
        restored != expected or len(media) != len({row["media_uuid"] for row in media})
        or not len(files) == len(set(files)) <= MAX_OBSERVED_ARTIFACTS
    ):
        return None
    try:
        proof = execution_json([parameters, inventory, restored]).encode("utf-8")
    except (TypeError, ValueError, RecursionError):
        return None
    return hashlib.sha256(proof).hexdigest()


def proves_independent_archive_restore(
    metadata: dict[str, Any], *, job_id: str, admission: NativeAdmission,
) -> bool:
    """Verify the private retention evidence without modifying the library."""
    inventory = _qualified_import_inventory(
        metadata, inventory_key=CHATBOOK_ARCHIVE_MEDIA_INVENTORY_KEY, job_id=job_id, admission=admission,
    )
    if inventory is None:
        return False
    observation = dict(inventory)
    expected = observation.pop(_ARCHIVE_RETENTION_DIGEST, None)
    return isinstance(expected, str) and len(expected) == 64 and expected == _archive_retention_digest(metadata, observation)
