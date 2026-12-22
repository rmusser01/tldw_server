"""Resolve the configured vector store for a request user and embedding dimension."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastapi import status as http_status

import tldw_Server_API.app.api.v1.API_Deps.auth_deps as _auth_deps
from tldw_Server_API.app.core.config import settings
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
    uid = str(
        _auth_deps.resolve_user_id_for_request(
            user,
            error_status=http_status.HTTP_500_INTERNAL_SERVER_ERROR,
        )
    )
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
    return factory.VectorStoreFactory.create_adapter(requested, initialize=False)
