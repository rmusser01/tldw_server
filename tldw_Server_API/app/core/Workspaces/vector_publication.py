"""Synchronous, provider-free workspace vector publication and settlement."""

from __future__ import annotations

import os
import re
from contextlib import nullcontext, suppress
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from stat import S_ISREG
from tempfile import TemporaryDirectory, mkstemp
from typing import Any
from uuid import uuid4

from loguru import logger

from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal
from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError
from tldw_Server_API.app.core.DB_Management.media_db.api import VectorSnapshot
from tldw_Server_API.app.core.DB_Management.media_db.errors import InputError
from tldw_Server_API.app.core.DB_Management.media_db.legacy_state import mark_media_as_processed
from tldw_Server_API.app.core.DB_Management.media_vector_proof import (
    VectorProof,
    VectorProvenance,
    VectorSearchUnavailable,
    VectorSpace,
)
from tldw_Server_API.app.core.DB_Management.media_vector_publication import PublicationAttempt, PublicationOutcome
from tldw_Server_API.app.core.Jobs.resource_contracts import ResourceAttempt, ResourceScope, settings_fingerprint
from tldw_Server_API.app.core.RAG.rag_service.vector_search_space import resolve_vector_space
from tldw_Server_API.app.core.testing import is_truthy
from tldw_Server_API.app.core.workspace_vector_contract import DOMAIN, RESOURCE, validate_vector_payload

_RECOVERY_ID_FILE = ".workspace-vector-storage-id"


def _storage() -> dict[str, Any]:
    """Use retrieval's owner root and native backend without a fallback."""
    from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import _use_in_memory
    from tldw_Server_API.app.core.Embeddings.media_embeddings import _user_embedding_config

    storage = _user_embedding_config()
    settings = storage.get("chroma_client_settings", {})
    if (
        config.settings.get("RAG", {}).get("vector_store_type", "chromadb") != "chromadb"
        or settings.get("backend", "persistent") != "persistent"
        or _use_in_memory(settings)
        or is_truthy(str(settings.get("allow_stub_fallback", "")))
        or not storage.get("USER_DB_BASE_DIR")
    ):
        raise ChromaStorageError("vector_unsupported_client", retryable=False)
    return storage


@lru_cache(maxsize=4)
def _probe(base: Path, device: int, inode: int, timeout: float) -> str:
    """Exercise SDK startup, lock, journal and supported existing-store round trip once per root."""
    from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager

    with TemporaryDirectory(dir=base) as directory:
        probe = {
            "USER_DB_BASE_DIR": directory,
            "chroma_client_settings": {"backend": "persistent", "storage_lock_timeout": timeout},
        }
        with ChromaDBManager("1", probe) as manager, manager.storage_access(), manager.media_publication_database():
            if not manager.is_persistent:
                raise ChromaStorageError("vector_unsupported_client", retryable=False)
        with journal.existing_publication_session("1", probe) as existing:
            if existing is None:
                raise ChromaStorageError("vector_configuration", retryable=False)
    return settings_fingerprint({"profile": "media-chroma-v3", "base": str(base), "device": device, "inode": inode})


def vector_storage_id() -> str:
    """Return an opaque capability identity for a compatible persistent deployment."""
    storage = _storage()
    base = Path(storage["USER_DB_BASE_DIR"]).resolve(strict=True)
    stat = base.stat()
    return _probe(
        base, stat.st_dev, stat.st_ino, float(storage.get("chroma_client_settings", {}).get("storage_lock_timeout", 5))
    )


def _create_recovery_id(path: Path) -> None:
    """Publish one complete name. Processes that start together share the first, never a partly written one."""
    descriptor, temporary = mkstemp(dir=path.parent)  # mode 0600
    try:
        with os.fdopen(descriptor, "w") as created:
            created.write(uuid4().hex)
            created.flush()
            os.fsync(created.fileno())
        with suppress(FileExistsError):
            os.link(temporary, path)
            logger.info(
                "Created {}. If it replaces a lost file, an operator must end the vector Jobs interrupted before.", path.name
            )
    finally:
        os.unlink(temporary)
    # Not every platform can open or flush a directory.
    with suppress(OSError):
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def _read_recovery_id(path: Path) -> str:
    """Accept only the exact name this module writes."""
    # Never replace an unreadable name. A new one would strand every attempt that carries the old one.
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    try:
        name = os.read(descriptor, 33) if S_ISREG(os.fstat(descriptor).st_mode) else b""
    finally:
        os.close(descriptor)  # os.fdopen would leave a directory's descriptor open
    if not re.fullmatch(rb"[0-9a-f]{32}", name):
        raise ValueError("content is not valid")
    return name.decode()


def vector_recovery_id() -> str:
    """Name this storage root for life. Unlike its path, inode or signing key, the name moves with the data."""
    root = Path(_storage()["USER_DB_BASE_DIR"])
    try:
        path = root.resolve(strict=True) / _RECOVERY_ID_FILE
        if not os.path.lexists(path):
            _create_recovery_id(path)
        return _read_recovery_id(path)
    except (OSError, ValueError) as exc:
        # str() of an OSError would add the private path.
        logger.error(
            "Cannot create or read {} ({}). It must be intact and readable, on storage that supports hard links.",
            _RECOVERY_ID_FILE, exc.strerror if isinstance(exc, OSError) else exc,
        )
        raise RuntimeError("vector_storage_unavailable") from None


def _validate(snapshot: VectorSnapshot, space: VectorSpace) -> None:
    """Enforce hard input ceilings and the same active route as generation-bound retrieval."""
    from tldw_Server_API.app.core.Embeddings.Embeddings_Server.Embeddings_Create import get_embedding_config

    if resolve_vector_space(get_embedding_config(), space.provider, space.model, space.dimensions) != space:
        raise VectorSearchUnavailable("media_vector_route_changed")
    if not 1 <= len(snapshot.chunks) <= 1024 or len({chunk.id for chunk in snapshot.chunks}) != len(snapshot.chunks):
        raise ValueError("media_vector_input_invalid")
    total = 0
    for chunk in snapshot.chunks:
        if not chunk.text.strip() or len(chunk.text) > 32768:
            raise ValueError("media_vector_input_invalid")
        size = len(chunk.text.encode("utf-8"))
        total += size
        if size > 32768 or total > 4 * 1024 * 1024:
            raise ValueError("media_vector_input_invalid")


def preflight_vectors(
    owner: str,
    snapshot: VectorSnapshot,
    space: VectorSpace,
    *,
    prepared: tuple[ResourceAttempt, dict[str, Any]] | None = None,
) -> VectorProof | None:
    """Inspect capacity, proof and any prepared generation under one owner guard."""
    _validate(snapshot, space)
    storage = _storage()
    with journal.existing_publication_session(owner, storage) as manager:
        proof = journal.inspect_publication(manager, snapshot.media_id, len(snapshot.chunks), space.dimensions)
        if prepared is not None:
            attempt, payload = prepared
            if payload["owner_user_id"] != owner:
                raise ValueError("media_vector_owner_mismatch")
            _write_target(attempt, payload, snapshot, space, guarded_storage=storage)
    if (
        proof is None
        or proof.media_uuid != snapshot.media_uuid
        or proof.input_revision != snapshot.input_revision
        or proof.chunks != len(snapshot.chunks)
    ):
        return None
    # Damage is evidence for consent, never a searchable VectorSpace.
    if proof.valid is False:
        if (
            type(proof.dimensions) is not int
            or proof.dimensions != space.dimensions
            or proof.provider != space.provider
            or proof.model != space.model
            or proof.space_fingerprint != space.space_fingerprint
        ):
            return None
        return proof
    return proof if VectorSpace.from_proof(proof) == space else None


def _identity(attempt: ResourceAttempt, payload: dict[str, Any]) -> tuple[str, str]:
    """Pin the admitted command and Jobs authority, excluding mutable lease identity."""
    command = validate_vector_payload(payload)
    owner = command["owner_user_id"]
    if attempt.binding.scope != ResourceScope(DOMAIN, owner, RESOURCE):
        raise ValueError("media_vector_owner_mismatch")
    return owner, settings_fingerprint({"payload": command, "authority_uuid": attempt.binding.authority_uuid})


def prepare_publication(
    attempt: ResourceAttempt, payload: dict[str, Any], snapshot: VectorSnapshot, space: VectorSpace
) -> None:
    """Persist the resolved numeric target before Jobs records possible paid dispatch."""
    owner, command = _identity(attempt, payload)
    if payload["media_uuid"] != snapshot.media_uuid:
        raise ValueError("media_vector_source_changed")
    _validate(snapshot, space)
    target = PublicationAttempt(
        owner, _storage(), snapshot.media_id, payload["media_generation"], attempt.job_uuid, attempt.binding.generation
    )
    with journal.existing_publication_session(owner, target.config) as manager:
        journal.inspect_publication(manager, snapshot.media_id, len(snapshot.chunks), space.dimensions)
        with journal.locked_projection(owner, target.media_id) as (_, current):
            if current() != snapshot:
                raise ValueError("media_vector_source_changed")
        journal.record_preparation(
            manager, target, command, snapshot.input_revision, settings_fingerprint(asdict(space))
        )


def _target(
    attempt: ResourceAttempt, payload: dict[str, Any], *, for_write: bool, guarded_storage: dict[str, Any] | None = None
) -> tuple[PublicationAttempt, str, str]:
    """Never rediscover a dispatched target from a potentially deleted source."""
    owner, command = _identity(attempt, payload)
    storage = _storage() if guarded_storage is None else guarded_storage
    need_guard = for_write and guarded_storage is None
    with journal.existing_publication_session(owner, storage) if need_guard else nullcontext():
        return journal.prepared_target(
            owner,
            storage,
            attempt.job_uuid,
            payload["media_generation"],
            attempt.binding.generation,
            command,
            for_write=for_write,
        )


def _write_target(
    attempt: ResourceAttempt,
    payload: dict[str, Any],
    snapshot: VectorSnapshot,
    space: VectorSpace,
    *,
    guarded_storage: dict[str, Any] | None = None,
) -> PublicationAttempt:
    """Require the exact prepared snapshot and route both before dispatch and at publication."""
    target, revision, route = _target(attempt, payload, for_write=True, guarded_storage=guarded_storage)
    if (
        target.media_id != snapshot.media_id
        or snapshot.media_uuid != payload["media_uuid"]
        or revision != snapshot.input_revision
        or route != settings_fingerprint(asdict(space))
    ):
        raise ValueError("media_vector_source_changed")
    return target


def publish_vectors(
    attempt: ResourceAttempt,
    payload: dict[str, Any],
    snapshot: VectorSnapshot,
    space: VectorSpace,
    embeddings: list[list[float]],
) -> PublicationOutcome:
    """After the Jobs cutoff, stage status and certify exactly the locked input."""
    from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager

    target = _write_target(attempt, payload, snapshot, space)
    _validate(snapshot, space)
    if len(embeddings) != len(snapshot.chunks) or any(len(values) != space.dimensions for values in embeddings):
        raise ValueError("media_vector_dimension_invalid")
    metadata = [
        {
            "media_id": str(target.media_id),
            "kind": "chunk",
            "chunk_index": i,
            "chunk_id": chunk.id,
            "embedding_provider": space.provider,
            "embedding_model": space.model,
        }
        for i, chunk in enumerate(snapshot.chunks)
    ]
    with ChromaDBManager(target.owner, target.config) as manager, manager.storage_access():
        with journal.locked_projection(target.owner, target.media_id) as (db, current):
            if current() != snapshot:
                raise ValueError("media_vector_source_changed")
            # The sync trigger requires version+1. This projection rolls back if publication fails.
            mark_media_as_processed(db, target.media_id)
            proof = manager.publish_media_vectors(
                target.media_id,
                target.generation,
                texts=[chunk.text for chunk in snapshot.chunks],
                embeddings=embeddings,
                metadatas=metadata,
                model=space.model,
                provenance=VectorProvenance(
                    snapshot.media_uuid,
                    snapshot.input_revision,
                    space.space_fingerprint,
                    target.job_uuid,
                    target.resource_authority,
                    tuple(str(chunk.id) for chunk in snapshot.chunks),
                    space.provider,
                ),
            )
    return PublicationOutcome(True, proof.generation, proof.chunks)


def recover_publication(attempt: ResourceAttempt, payload: dict[str, Any]) -> PublicationOutcome:
    """Undo and fence, or finish interrupted status projection for the exact committed generation."""
    target, revision, _ = _target(attempt, payload, for_write=False)
    outcome = journal.reconcile_generation(target)
    if not outcome.committed:
        return outcome
    with journal.existing_publication_session(target.owner, target.config) as manager:
        if manager is None:
            return outcome
        proof = journal.current_publication(manager, target.media_id)
        if not proof or proof.generation != target.generation or proof.job_uuid != target.job_uuid:
            return outcome
        with journal.locked_projection(target.owner, target.media_id) as (db, current):
            try:
                before = current()
            except InputError:
                return outcome
            if before.input_revision == revision == proof.input_revision:
                # Does nothing when the interrupted attempt already recorded it.
                mark_media_as_processed(db, target.media_id)
    return outcome
