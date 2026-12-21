"""Resolve the configured vector store for a request user and embedding dimension."""

from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING

import anyio
from fastapi import HTTPException

from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management import vector_store_tuning
from tldw_Server_API.app.core.exceptions import StoragePathValidationError
from tldw_Server_API.app.core.RAG.rag_service.vector_stores import factory
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.base import (
    VectorStoreAdapter,
    VectorStoreConfig,
    VectorStoreType,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User


async def get_adapter_for_user(user: User, embedding_dim: int) -> VectorStoreAdapter:
    """Preserve the configured backend and use the dimension requested for this store."""
    uid = str(getattr(user, "id", settings.get("SINGLE_USER_FIXED_ID", "1")))
    base = factory.create_from_settings_for_user(settings, uid)
    config = getattr(base, "config", None)
    if config is None:
        requested = VectorStoreConfig(
            store_type=VectorStoreType.CHROMADB,
            connection_params={"use_default": True},
            embedding_dim=int(embedding_dim),
            user_id=uid,
        )
    else:
        requested = VectorStoreConfig(
            store_type=config.store_type,
            connection_params=config.connection_params,
            embedding_dim=int(embedding_dim),
            distance_metric=getattr(config, "distance_metric", "cosine"),
            collection_prefix=getattr(config, "collection_prefix", "unified"),
            user_id=uid,
        )
    adapter = factory.VectorStoreFactory.create_adapter(requested, initialize=False)
    config = getattr(adapter, "config", None)
    if isinstance(config, VectorStoreConfig) and config.store_type == VectorStoreType.PGVECTOR:
        try:
            override = await anyio.to_thread.run_sync(vector_store_tuning.get_ef_search, config)
        except (ImportError, OSError, sqlite3.Error, StoragePathValidationError, ValueError):
            raise HTTPException(status_code=503, detail="Vector search settings are unavailable.") from None
        if override is not None:
            apply_override = getattr(adapter, "set_ef_search", None)
            if not callable(apply_override):
                raise HTTPException(status_code=503, detail="The pgvector adapter cannot apply search settings.")
            apply_override(override)
    return adapter
