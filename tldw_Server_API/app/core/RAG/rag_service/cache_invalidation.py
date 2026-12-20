from __future__ import annotations

from collections.abc import Iterable

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User

from .cache_identity import partition_owner

_RAG_CACHE_NONCRITICAL_EXCEPTIONS = (
    AttributeError,
    LookupError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
)


def collect_cache_namespaces(
    current_user: User | None,
    namespaces: Iterable[str] | None = None,
) -> set[str]:
    """Collect all namespaces that should be invalidated for a request."""

    collected: set[str] = set()
    for namespace in namespaces or []:
        namespace_text = str(namespace).strip()
        if namespace_text:
            collected.add(namespace_text)
    if current_user is None:
        return collected

    username = getattr(current_user, "username", None)
    if username is not None:
        username_text = str(username).strip()
        if username_text:
            collected.add(username_text)

    user_id = getattr(current_user, "id", None)
    if user_id is not None:
        user_id_text = str(user_id).strip()
        if user_id_text:
            collected.add(user_id_text)

    return collected


def invalidate_rag_caches(
    current_user: User | None,
    *,
    namespaces: Iterable[str] | None = None,
    media_id: int | None = None,
    owner_user_id: int | str | None = None,
) -> None:
    """Best-effort RAG cache invalidation for content updates."""

    cache_namespaces = collect_cache_namespaces(current_user, namespaces)

    try:
        from tldw_Server_API.app.core.RAG.rag_service.semantic_cache import (
            clear_owner_caches,
            clear_shared_caches,
        )

        owner = getattr(current_user, "id_int", None)
        if owner is None:
            owner = getattr(current_user, "id", None)
        if owner is None and owner_user_id is not None:
            owner_text = str(owner_user_id).strip()
            if owner_text:
                owner = owner_text
        # Embedding workers pass the trusted user ID as their sole namespace.
        # Never infer it from a username or a mixed group of aliases.
        if owner is None and current_user is None and len(cache_namespaces) == 1:
            candidate = next(iter(cache_namespaces))
            if candidate.isdecimal():
                owner = candidate
        if owner is not None:
            clear_owner_caches(str(owner))
        # Legacy aliases are not trusted to name another pipeline partition.
        unscoped = current_user is None and owner_user_id is None
        for namespace in sorted(cache_namespaces):
            if unscoped or partition_owner(namespace) is None:
                clear_shared_caches(namespace=namespace)
        if unscoped and not cache_namespaces:
            clear_shared_caches(namespace=None)
    except (ImportError, *_RAG_CACHE_NONCRITICAL_EXCEPTIONS) as exc:
        logger.debug("RAG cache invalidation skipped: {}", exc)

    if media_id is None:
        return

    try:
        from tldw_Server_API.app.core.RAG.rag_service.agentic_chunker import (
            invalidate_intra_doc_vectors,
        )

        invalidate_intra_doc_vectors(str(media_id))
    except (ImportError, *_RAG_CACHE_NONCRITICAL_EXCEPTIONS) as exc:
        logger.debug("Agentic cache invalidation skipped: {}", exc)
    else:
        logger.debug("RAG cache invalidation complete for media_id={}", media_id)
