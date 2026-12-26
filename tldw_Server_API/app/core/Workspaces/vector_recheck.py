"""Provider-free workspace vector status evidence and explicit readback."""

from __future__ import annotations

import os
from pathlib import Path

from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal
from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.api import VectorSnapshot
from tldw_Server_API.app.core.DB_Management.media_db.errors import InputError
from tldw_Server_API.app.core.DB_Management.media_vector_proof import VectorProof, VectorSearchUnavailable, VectorSpace
from tldw_Server_API.app.core.Workspaces import vector_publication as publication


def _existing_base(owner: str) -> Path | None:
    """Resolve explicit overrides before lazy settings can provision a cold root."""
    override = os.getenv("USER_DB_BASE_DIR", "").strip() or None
    base: Path = DatabasePaths.resolve_user_chroma_directory(owner, base_dir_override=override).parent.parent
    try:
        base.stat()
    except FileNotFoundError:
        return None
    return base


def _read_state(
    owner: str, media_ids: list[int], *, verify_collection: bool = True
) -> tuple[dict[int, tuple[int, bool]], dict[int, VectorProof], set[int]]:
    """Return heads (generation, tombstone) and evidence from one journal snapshot.

    Status validates the collection identity once per owner, without reading
    vectors, and finishes a write that a dead process left behind. Unchecked
    evidence is only a candidate for explicit recovery.
    """
    try:
        if not media_ids:
            return {}, {}, set()
        # Publication's config getter ensures the base directory. A first
        # admission must not provision it or require a working native backend.
        base = _existing_base(owner)
        if base is None:
            return {}, {}, set()
        try:
            storage = publication._storage()
        except ChromaStorageError:
            storage = None
        root = storage["USER_DB_BASE_DIR"] if storage else str(base)
        try:
            heads, evidence, uncertain = journal.read_publication_state(owner, media_ids, base=root)
        except ChromaStorageError as exc:
            if exc.code != "media_vector_recovery_required" or not verify_collection or storage is None:
                raise
            # A process that died while writing any item blocks status for all of them, and an owner who is
            # offered no action never starts the work that would repair it. Holding the guard proves that no
            # writer is alive; a busy one makes this fail and is left alone.
            with journal.existing_publication_session(owner, storage) as session:
                journal.current_publication(session, media_ids[0])
            heads, evidence, uncertain = journal.read_publication_state(owner, media_ids, base=root)
        if not verify_collection or not evidence:
            return heads, evidence, uncertain
        if storage is None:
            raise RuntimeError("vector_evidence_unavailable")
        from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager

        with ChromaDBManager(owner, storage, existing_only=True) as manager, manager.storage_access():
            identity = manager.client.validate(journal.media_embedding_collection(owner))
            # A writer may have advanced the head while we waited for the guard.
            return journal.bind_collection(
                identity, journal.read_publication_state(owner, media_ids, base=root)
            )
    except Exception:  # noqa: BLE001 - Native and journal errors can contain private paths or content.
        raise RuntimeError("vector_evidence_unavailable") from None


def read_vector_status_state(
    owner: str, media_ids: list[int]
) -> tuple[dict[int, tuple[int, bool]], dict[int, VectorProof], set[int]]:
    """Preserve check candidates; uncertain IDs authorize neither readiness nor paid work."""
    return _read_state(owner, media_ids)


def read_vector_state(
    owner: str, media_ids: list[int], *, verify_collection: bool = True
) -> tuple[dict[int, tuple[int, bool]], dict[int, VectorProof]]:
    """Fail closed for callers that cannot represent partial uncertainty."""
    heads, evidence, uncertain = _read_state(owner, media_ids, verify_collection=verify_collection)
    if verify_collection and uncertain:
        raise RuntimeError("vector_evidence_unavailable")
    return heads, evidence


def read_vector_heads(owner: str, media_ids: list[int]) -> dict[int, tuple[int, bool]]:
    """Include intentional deletions and unverified publications for offer binding."""
    return read_vector_state(owner, media_ids, verify_collection=False)[0]


def read_vector_evidence(owner: str, media_ids: list[int]) -> dict[int, VectorProof]:
    """Include current damaged receipts for explicit recovery, without opening Chroma."""
    return read_vector_state(owner, media_ids, verify_collection=False)[1]


def read_recheck_candidate(owner: str, media_id: int) -> tuple[VectorProof | None, Path]:
    """Bind the command to the journal that supplied its proof, never a fallback root."""
    try:
        if _existing_base(owner) is None:
            raise RuntimeError("vector_evidence_unavailable")
        root = publication._storage()["USER_DB_BASE_DIR"]
        base = DatabasePaths.resolve_user_chroma_directory(owner, base_dir_override=root).parent.parent
        _, evidence, _ = journal.read_publication_state(owner, [media_id], base=str(base))
        return evidence.get(media_id), base
    except Exception:  # noqa: BLE001 - Storage errors may contain private paths.
        raise RuntimeError("vector_evidence_unavailable") from None


def recheck_vectors(
    owner: str, snapshot: VectorSnapshot, proof: VectorProof, *, observed_root: Path | None = None
) -> VectorProof:
    """Check a previously proven generation without probing providers or provisioning storage."""
    from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager

    if (
        proof.media_id != snapshot.media_id
        or proof.media_uuid != snapshot.media_uuid
        or proof.input_revision != snapshot.input_revision
        or proof.chunks != len(snapshot.chunks)
    ):
        raise ValueError("vector_refresh_required")
    try:
        space = VectorSpace(proof.provider, proof.model, proof.dimensions, proof.space_fingerprint)
        base = observed_root if observed_root is not None else _existing_base(owner)
        if base is None:
            raise RuntimeError("vector_recheck_unavailable")
        publication._validate(snapshot, space)
        check_id = journal.begin_recheck(owner, str(base), proof)
        if observed_root is not None and check_id is None:
            raise journal.StaleVectorProof()
        storage = publication._storage()
        root = storage["USER_DB_BASE_DIR"]
        resolved = DatabasePaths.resolve_user_chroma_directory(owner, base_dir_override=root).parent.parent
        if resolved != base:
            # Only direct callers without a prior lookup may discover an override here.
            if observed_root is not None or check_id is not None:
                raise journal.StaleVectorProof()
            check_id = journal.begin_recheck(owner, str(resolved), proof)
        if check_id is None:
            raise journal.StaleVectorProof()
        with ChromaDBManager(owner, storage, existing_only=True) as manager, manager.storage_access():
            with journal.locked_projection(owner, snapshot.media_id) as (_, current):
                if current() != snapshot:
                    raise journal.StaleVectorProof()
                publication._validate(snapshot, space)
                result = journal.recheck_publication(manager, snapshot, proof, check_id)
        if result.valid != proof.valid:
            journal._invalidate(owner, snapshot.media_id)
        return result
    except (journal.StaleVectorProof, InputError, VectorSearchUnavailable):
        raise ValueError("vector_refresh_required") from None
    except Exception:  # noqa: BLE001 - SDK errors including ValueError are not evidence of damage.
        raise RuntimeError("vector_recheck_unavailable") from None
