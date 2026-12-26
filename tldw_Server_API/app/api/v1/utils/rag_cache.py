from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
from tldw_Server_API.app.core.RAG.rag_service.cache_invalidation import (
    collect_cache_namespaces as _collect_cache_namespaces,
)
from tldw_Server_API.app.core.RAG.rag_service.cache_invalidation import (
    invalidate_rag_caches as _core_invalidate_rag_caches,
)

_RAG_CACHE_NONCRITICAL_EXCEPTIONS = (
    AttributeError,
    LookupError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
)


def _chroma_adapter_in_memory(adapter: object) -> bool:
    from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import _use_in_memory

    cfg = getattr(adapter, "config", None)
    conn_params = getattr(cfg, "connection_params", None)
    emb_cfg = conn_params.get("embedding_config", {}) if isinstance(conn_params, Mapping) else {}
    chroma_settings = emb_cfg.get("chroma_client_settings", {}) if isinstance(emb_cfg, Mapping) else {}
    return _use_in_memory(dict(chroma_settings) if isinstance(chroma_settings, Mapping) else {})


def _delete_chroma_media_vectors_fenced(
    adapter: object,
    user_id: str,
    media_id: int,
) -> bool:
    """Fence native Chroma media deletion through ADR-123 media_vector_publication."""
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.DB_Management.media_vector_publication import (
        replace_media_vectors,
        reserve_media_generation,
    )

    manager = getattr(adapter, "manager", None)
    if manager is None or not hasattr(manager, "media_publication_database"):
        return False

    cfg = {"USER_DB_BASE_DIR": str(DatabasePaths.get_user_db_base_dir())}
    generation = reserve_media_generation(user_id, cfg)
    replace_media_vectors(
        manager,
        media_id,
        generation,
        texts=[],
        embeddings=[],
        metadatas=[],
        model="",
    )
    return True


async def delete_media_vectors(
    current_user: User | None,
    *,
    media_id: int,
    namespaces: Iterable[str] | None = None,
) -> None:
    """Best-effort vector-store cleanup for a media item."""
    # Embeddings are published under the owner ID. A cache alias such as a
    # username may identify another user's collection and cannot authorize deletion.
    if current_user is not None:
        owner = getattr(current_user, "id", None)
        if owner is None or not str(owner).strip():
            return
        owners = {str(owner)}
    else:
        owners = _collect_cache_namespaces(None, namespaces)
    if not owners:
        return

    try:
        from tldw_Server_API.app.core.config import settings as _settings
        if not isinstance(_settings, Mapping):
            return
        rag_cfg = _settings.get("RAG", {}) or {}
        if not rag_cfg.get("vector_store_type"):
            return
    except (ImportError, *_RAG_CACHE_NONCRITICAL_EXCEPTIONS) as exc:
        logger.debug("Vector cleanup skipped (settings error): {}", exc)
        return

    try:
        from tldw_Server_API.app.core.RAG.rag_service.vector_stores.factory import (
            create_from_settings_for_user,
        )
    except ImportError as exc:
        logger.debug("Vector cleanup skipped (factory import error): {}", exc)
        return

    for user_id in owners:
        try:
            adapter = create_from_settings_for_user(dict(_settings), user_id)
            if adapter is None:
                continue
            try:
                from tldw_Server_API.app.core.RAG.rag_service.vector_stores.chromadb_adapter import (
                    ChromaDBAdapter,
                )

                if isinstance(adapter, ChromaDBAdapter):
                    if not _chroma_adapter_in_memory(adapter):
                        from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
                        from tldw_Server_API.app.core.DB_Management.media_vector_publication import (
                            journal_path,
                        )

                        chroma_dir = DatabasePaths.resolve_user_chroma_directory(user_id)
                        if not (chroma_dir / "chroma.sqlite3").is_file() and not journal_path(chroma_dir).is_file():
                            continue
                    if not getattr(adapter, "_initialized", False):
                        await adapter.initialize()
                    if await asyncio.to_thread(_delete_chroma_media_vectors_fenced, adapter, user_id, media_id):
                        continue
                elif not getattr(adapter, "_initialized", False):
                    await adapter.initialize()
                collection_name = f"user_{user_id}_media_embeddings"
                await adapter.delete_by_filter(collection_name, {"media_id": str(media_id)})
            finally:
                await adapter.close()
        except Exception as exc:  # noqa: BLE001 -- post-commit best-effort vector cleanup must not fail media delete/trash with 500
            logger.debug(
                "Vector cleanup skipped for user {} media {}: {}",
                user_id,
                media_id,
                exc,
            )


def invalidate_rag_caches(
    current_user: User | None,
    *,
    namespaces: Iterable[str] | None = None,
    media_id: int | None = None,
) -> None:
    """Compatibility wrapper around the core cache invalidation helper."""

    _core_invalidate_rag_caches(
        current_user,
        namespaces=namespaces,
        media_id=media_id,
    )
