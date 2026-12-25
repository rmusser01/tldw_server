"""Reconcile the latest committed claim against the media owner's durable vector collection."""

from __future__ import annotations

from typing import TYPE_CHECKING

from loguru import logger

from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.Claims_Extraction.claims_embeddings import claim_embedding_id
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.api import get_media_by_id, managed_media_database
from tldw_Server_API.app.core.DB_Management.media_db.runtime import claim_vector_work as work
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.Utils.claims_owner_identity import is_routable_claims_owner_id_text

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase


def _conflicting_sqlite_source(db: MediaDatabase, owner: str, media_id: int) -> bool:
    """Local ids from a foreign SQLite file cannot supersede an owner's own media."""
    if db.backend_type != BackendType.SQLITE:
        return False
    owner_path = DatabasePaths.resolve_user_db_base_dir() / owner / DatabasePaths.MEDIA_DB_NAME
    if db.db_path == owner_path:
        return False
    if owner_path.is_symlink() or owner_path.parent.is_symlink():
        raise ValueError("Aliased claim owner workspace")
    if not owner_path.exists():
        return False
    with managed_media_database(client_id=owner, db_path=str(owner_path), existing_only=True) as authoritative:
        return get_media_by_id(authoritative, media_id, include_deleted=True, include_trash=True) is not None


def reconcile_claim(db: MediaDatabase, owner: str, claim_uuid: str) -> None:
    """Embed outside a write transaction, then publish only if the snapshot still matches."""
    from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager, create_embeddings_batch

    if not is_routable_claims_owner_id_text(owner) or not config.settings.get("CLAIMS_EMBED", False):
        return
    with db.transaction(immediate=False) as conn:
        observed = work.snapshot(db, conn, owner, claim_uuid)
    if observed is None:
        return
    media, chunk, live, candidates = observed
    embedding_config = dict(config.settings.get("EMBEDDING_CONFIG") or {})
    base = config.settings.get("USER_DB_BASE_DIR")
    if not base:
        raise ValueError("Claim vector storage root is unavailable")
    app_config = {"USER_DB_BASE_DIR": base, "embedding_config": embedding_config}
    embeddings = None
    if live:
        configured = str(config.settings.get("CLAIMS_EMBED_MODEL_ID") or "").strip()
        model = (
            (configured if configured not in {'""', "''"} else "")
            or embedding_config.get("default_model_id")
            or embedding_config.get("embedding_model")
        )
        embeddings = create_embeddings_batch(
            texts=[live["claim_text"]], user_app_config=app_config, model_id_override=model
        )
        if embeddings is None or len(embeddings) != 1 or not len(embeddings[0]):
            raise ValueError("Claim embedding provider returned no vector")

    # Ingestion can hold Chroma while updating Media. Acquire locks in the same order.
    with ChromaDBManager(owner, app_config) as manager, manager.storage_access():
        if not manager.is_persistent:
            raise RuntimeError("Claim reconciliation requires persistent vector storage")
        if _conflicting_sqlite_source(db, owner, media):
            raise ValueError("Claim media id also exists in the owner workspace")
        with db.transaction() as conn:
            work.lock_chunk(db, conn, media, chunk)
            if not config.settings.get("CLAIMS_EMBED", False) or work.snapshot(db, conn, owner, claim_uuid) != observed:
                return
            collection = manager.get_or_create_collection(f"claims_for_{owner}")
            if live:
                text = live["claim_text"]
                key = claim_embedding_id(media, chunk, text)
                collection.upsert(
                    documents=[text],
                    embeddings=embeddings,
                    ids=[key],
                    metadatas=[
                        {
                            "source": "claim",
                            "media_id": str(media),
                            "chunk_index": chunk,
                            "claim_text": text,
                            "claim_id": str(live["id"]),
                        }
                    ],
                )
                candidates = candidates - {key}
            stale = work.obsolete_ids(db, conn, owner, claim_uuid, media, chunk, candidates)
            for start in range(0, len(stale), 256):
                collection.delete(ids=stale[start : start + 256])
            work.acknowledge(db, conn, owner, claim_uuid)


def deliver(owner: str, claim_uuid: str, db_path: str | None) -> None:
    """Use a worker-owned DB handle; failed or interrupted delivery remains pending."""
    if not is_routable_claims_owner_id_text(owner):
        return
    try:
        with (
            scoped_context(user_id=int(owner), is_admin=True),
            managed_media_database(
                client_id=owner,
                db_path=db_path,
                existing_only=True,
            ) as db,
        ):
            reconcile_claim(db, owner, claim_uuid)
    except Exception as exc:  # noqa: BLE001 - leave committed work for the next recovery pass.
        from tldw_Server_API.app.core.Embeddings import provider_runtime

        fields = {"error_type": type(exc).__name__}
        if provider_runtime.is_embeddings_refusal(exc):
            # Not rate-limited: while a denial lasts the 60-s sweep logs this once per pending claim (M10).
            fields["error_code"] = provider_runtime.embeddings_refusal_code(exc)
        logger.bind(**fields).warning("Claim vector reconciliation remains pending")
