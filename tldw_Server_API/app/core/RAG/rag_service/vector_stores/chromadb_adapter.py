"""
ChromaDB implementation of the VectorStoreAdapter interface.

This module provides a ChromaDB-specific implementation that wraps
the existing ChromaDBManager functionality.
"""

import asyncio
import re
import sqlite3
from collections.abc import Iterator, Sequence, Sized
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from typing import Any, Literal, Optional, TypedDict, cast

from loguru import logger

from tldw_Server_API.app.core.DB_Management import media_vector_publication as publication
from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_vector_proof import (
    VectorSearchChanged,
    VectorSearchSnapshot,
    VectorSearchUnavailable,
    VectorSpace,
    page_size,
)
from tldw_Server_API.app.core.Embeddings.chroma_results import embedding_rows, vector_page_items

# Import existing ChromaDB implementation
from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager, validate_user_id
from tldw_Server_API.app.core.Metrics.traces import get_tracing_manager

from .base import VectorSearchResult, VectorStoreAdapter, VectorStoreConfig


class _GetOptions(TypedDict, total=False):
    where: dict[str, Any]


class ChromaDBNotInitializedError(RuntimeError):
    """Raised when the ChromaDB adapter is used before initialization."""

    def __init__(self) -> None:
        super().__init__("ChromaDB adapter not initialized")


class ChromaDBVectorsNotFoundError(ValueError):
    """Raised when requested vector IDs are missing from a collection."""

    def __init__(self, missing: list[str]) -> None:
        super().__init__(f"Vector(s) not found: {missing}")
        self.missing = missing


def _raise_missing_vectors(missing: list[str]) -> None:
    raise ChromaDBVectorsNotFoundError(missing)


class ChromaDBAdapter(VectorStoreAdapter):
    """ChromaDB implementation of the vector store adapter."""

    def __init__(self, config: VectorStoreConfig):
        """
        Initialize ChromaDB adapter.

        Args:
            config: Vector store configuration
        """
        super().__init__(config)
        self.manager: Optional[ChromaDBManager] = None
        self._require_existing = False
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def _require_manager(self) -> ChromaDBManager:
        if self.manager is None:
            raise ChromaDBNotInitializedError()
        return self.manager

    def _embedding_config(self) -> dict[str, Any]:
        """Resolve the same storage location for regular and existing-only writers."""
        from tldw_Server_API.app.core.config import settings

        config: dict[str, Any] = self.config.connection_params.get("embedding_config", {}).copy()
        try:
            config["USER_DB_BASE_DIR"] = str(DatabasePaths.get_user_db_base_dir())
        except Exception:  # noqa: BLE001 - preserve adapter initialization fallback
            config["USER_DB_BASE_DIR"] = settings.get("USER_DB_BASE_DIR")
        return config

    def _is_media_collection(self, name: str) -> bool:
        """Only the owner's generated Media collection has publication proofs."""
        owner = getattr(self.manager, "user_id", self.config.user_id) if self._initialized else self.config.user_id
        canonical: str = publication.media_embedding_collection(str(owner).strip())
        return name == canonical

    async def initialize(self) -> None:
        """Initialize ChromaDB connection."""
        try:
            # Always use a fresh manager bound to current settings (avoids cross-test leakage)
            self.manager = ChromaDBManager(
                user_id=self.config.user_id,
                user_embedding_config=self._embedding_config(),
            )

            self._initialized = True
            self._loop = asyncio.get_event_loop()
            logger.info(f"ChromaDB adapter initialized for user {self.config.user_id}")

        except Exception:  # noqa: BLE001 - surface initialization failures
            logger.error("Failed to initialize ChromaDB adapter")
            raise

    async def create_collection(self, collection_name: str, metadata: Optional[dict[str, Any]] = None) -> None:
        """
        Create a new collection in ChromaDB.

        Args:
            collection_name: Name of the collection to create
            metadata: Optional metadata for the collection
        """
        if not self._initialized:
            await self.initialize()

        try:
            manager = self._require_manager()
            # Add embedding dimension to metadata
            if metadata is None:
                metadata = {}
            metadata["embedding_dimension"] = self.config.embedding_dim

            # ChromaDBManager's get_or_create_collection handles creation
            tm = get_tracing_manager()
            with tm.span("vectorstore.chromadb.create_collection", attributes={
                "vs.collection": collection_name,
                "vs.embed_dim": int(self.config.embedding_dim),
            }):
                collection = manager.get_or_create_collection(collection_name)

            # Update metadata if provided
            if metadata and hasattr(collection, 'modify'):
                collection.modify(metadata=metadata)

            logger.info(f"Created/accessed collection '{collection_name}'")

        except Exception:
            logger.error("Failed to create ChromaDB collection")
            raise

    async def delete_collection(self, collection_name: str) -> None:
        """
        Delete a collection from ChromaDB.

        Args:
            collection_name: Name of the collection to delete
        """
        if not self._initialized:
            await self.initialize()

        try:
            manager = self._require_manager()
            canonical = self._is_media_collection(collection_name)
            lock = manager.storage_access() if canonical else nullcontext()
            guard = manager._unverified_write(collection_name) if canonical else nullcontext()
            with lock, guard:
                manager.client.delete_collection(name=collection_name)
            logger.info(f"Deleted collection '{collection_name}'")
        except Exception:
            logger.error("Failed to delete ChromaDB collection")
            raise

    async def list_collections(self) -> list[str]:
        """
        List all collections in ChromaDB.

        Returns:
            List of collection names
        """
        if not self._initialized:
            await self.initialize()

        try:
            manager = self._require_manager()
            collections = manager.client.list_collections()
            return [col.name for col in collections]
        except Exception:
            logger.error("Failed to list ChromaDB collections")
            raise

    async def upsert_vectors(
        self,
        collection_name: str,
        ids: list[str],
        vectors: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]]
    ) -> None:
        """
        Insert or update vectors in ChromaDB collection.

        Args:
            collection_name: Target collection name
            ids: Unique identifiers for each vector
            vectors: Embedding vectors
            documents: Original text documents
            metadatas: Metadata for each vector
        """
        if not self._initialized:
            await self.initialize()

        try:
            manager = self._require_manager()
            # Validate vectors
            self._validate_vectors(vectors)
            tm = get_tracing_manager()
            with tm.span("vectorstore.chromadb.upsert", attributes={
                "vs.collection": collection_name,
                "vs.count": int(len(vectors)),
                "vs.embed_dim": int(self.config.embedding_dim),
            }):
                # Store in ChromaDB using existing manager
                manager.store_in_chroma(
                    collection_name=collection_name,
                    texts=documents,
                    embeddings=vectors,
                    ids=ids,
                    metadatas=metadatas
                )
            logger.info(f"Upserted {len(vectors)} vectors to collection '{collection_name}'")
        except Exception:
            logger.error("Failed to upsert ChromaDB vectors")
            raise

    async def delete_vectors(self, collection_name: str, ids: list[str]) -> None:
        """
        Delete vectors from ChromaDB collection.

        Args:
            collection_name: Target collection name
            ids: IDs of vectors to delete
        """
        if not self._initialized:
            await self.initialize()

        try:
            manager = self._require_manager()
            canonical = self._is_media_collection(collection_name)
            with manager.storage_access() if canonical else nullcontext():
                # Preserve not-found errors without invalidating proofs on a rejected request.
                collection = manager.client.get_collection(name=collection_name)
                pages = [ids]
                if canonical and ids:
                    size = page_size(collection)
                    pages = [ids[start:start + size] for start in range(0, len(ids), size)]
                missing: list[str] = []
                for page in pages:
                    data = collection.get(ids=page, include=[])
                    existing_ids = set(data.get("ids") or []) if isinstance(data, dict) else set()
                    missing.extend(vid for vid in page if vid not in existing_ids)
                if missing:
                    _raise_missing_vectors(missing)
                with manager._unverified_write(collection_name, ids) if canonical else nullcontext():
                    for page in pages:
                        collection.delete(ids=page)
            logger.info(f"Deleted {len(ids)} vectors from collection '{collection_name}'")
        except Exception:
            logger.error("Failed to delete ChromaDB vectors")
            raise

    def _delete_media(self, media_id: int) -> None:
        """Fence late publication even when the owner has no Chroma index yet."""
        from tldw_Server_API.app.core.RAG.rag_service.cache_invalidation import invalidate_rag_caches

        owner = validate_user_id(self.config.user_id)
        try:
            if self._initialized:
                manager = self._require_manager()
                owner = str(manager.user_id)
                with manager.storage_access():
                    publication.delete_media_generation(manager, media_id)
                return

            config = self._embedding_config()
            with ChromaDBManager.existing_media_writer(owner, config) as writer:
                if writer is None:
                    publication.fence_absent_media(owner, config, media_id)
                else:
                    with writer.storage_access():
                        publication.delete_media_generation(writer, media_id)
        finally:
            # Trash can refill the cache between its initial eviction and settlement.
            invalidate_rag_caches(None, namespaces=[owner], media_id=media_id)

    async def delete_by_filter(self, collection_name: str, filter: dict[str, Any]) -> int:
        """Delete vectors by metadata filter (best-effort) in ChromaDB.

        Returns 0 when count is not available.
        """
        canonical = self._is_media_collection(collection_name)
        media_id = filter.get("media_id") if canonical and len(filter) == 1 else None
        exact = re.fullmatch(r"[1-9][0-9]*", media_id) if isinstance(media_id, str) else None
        if not self._initialized and exact is None:
            await self.initialize()
        try:
            if exact is not None:
                await asyncio.to_thread(self._delete_media, int(exact.group()))
                return 0
            manager = self._require_manager()
            if canonical:
                if not filter:
                    return 0
                with manager.storage_access():
                    collection = manager.client.get_collection(name=collection_name)
                    size = page_size(collection)
                    with manager._unverified_write(collection_name):
                        # Each deletion shifts the next matching page to offset zero.
                        while ids := collection.get(where=filter, limit=size, offset=0, include=[])["ids"]:
                            publication.delete_media_vector_ids(collection, ids)
                            if collection.get(ids=ids, include=[])["ids"]:
                                raise RuntimeError("Vector deletion incomplete")
                return 0
            collection = manager.get_or_create_collection(collection_name)
            delete = getattr(collection, 'delete', None)
            if callable(delete):
                delete(where=filter)
        except Exception:  # noqa: BLE001 - best-effort delete
            logger.error("Failed to delete ChromaDB vectors by filter")
        return 0

    # Adapter-specific helper: list vectors with pagination
    async def list_vectors_paginated(self, collection_name: str, limit: int, offset: int, filter: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        if not self._initialized:
            await self.initialize()
        manager = self._require_manager()
        collection = manager.get_or_create_collection(collection_name)
        total = 0
        try:
            total = int(collection.count())
        except Exception:  # noqa: BLE001 - count best-effort
            total = 0
        # Best-effort where filter if supported
        try:
            data = collection.get(limit=limit, offset=offset, include=["documents", "metadatas"], where=filter)
        except Exception:  # noqa: BLE001 - fallback when where unsupported
            data = collection.get(limit=limit, offset=offset, include=["documents", "metadatas"])
        items = []
        data_dict = cast(dict[str, Any], data) if isinstance(data, dict) else {}
        if data_dict.get('ids'):
            for i, vid in enumerate(data_dict['ids']):
                items.append({
                    'id': vid,
                    'content': (data_dict.get('documents') or [""])[i] if data_dict.get('documents') else "",
                    'metadata': (data_dict.get('metadatas') or [{}])[i] if data_dict.get('metadatas') else {},
                })
        return {'items': items, 'total': total}

    # Adapter-specific helper: get single vector by id
    async def get_vector(self, collection_name: str, vector_id: str) -> Optional[dict[str, Any]]:
        if not self._initialized:
            await self.initialize()
        try:
            manager = self._require_manager()
            collection = manager.client.get_collection(name=collection_name)
            data = collection.get(ids=[vector_id], include=["documents", "metadatas"])
            data_dict = cast(dict[str, Any], data) if isinstance(data, dict) else {}
            ids = data_dict.get('ids')
            if not ids:
                return None
            content = (data_dict.get('documents') or [""])[0]
            metadata = (data_dict.get('metadatas') or [{}])[0]
        except Exception:  # noqa: BLE001 - best-effort lookup
            return None
        else:
            return {'id': vector_id, 'content': content, 'metadata': metadata}

    # Adapter-specific helper: for duplication - vectors plus embeddings
    async def list_vectors_with_embeddings_paginated(self, collection_name: str, limit: int, offset: int, filter: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        if not self._initialized:
            await self.initialize()
        manager = self._require_manager()
        collection = manager.get_or_create_collection(collection_name)
        total = 0
        try:
            total = int(collection.count())
        except Exception:  # noqa: BLE001 - count best-effort
            total = 0
        options: _GetOptions = {"where": filter} if filter is not None else {}
        data = collection.get(limit=limit, offset=offset, include=["embeddings", "documents", "metadatas"], **options)
        rows = embedding_rows(data)
        if not isinstance(rows, Sized):
            # Legacy conversion-only containers kept document/ID lookup available on failure.
            try:
                rows = rows.tolist()
            except (AttributeError, TypeError, ValueError, RuntimeError):
                logger.debug("Chroma adapter failed to convert embeddings to list")
                rows = [[] for _ in data["ids"]]
            data = {**data, "embeddings": rows}
        return {"items": vector_page_items(data), "total": total}

    @contextmanager
    def _search_session(self, allowed_ids: tuple[int, ...]) -> Iterator[tuple[Any, VectorSearchSnapshot]]:
        """Resolve the native collection and its live receipts under one owner guard."""
        if not allowed_ids or any(type(mid) is not int or mid <= 0 for mid in allowed_ids):
            raise VectorSearchUnavailable("media_vector_selection_invalid")
        ids = sorted(set(allowed_ids))
        try:
            owner = validate_user_id(self.config.user_id)
            access = (
                nullcontext(self._require_manager()) if self._initialized
                else ChromaDBManager.existing_media_writer(owner, self._embedding_config())
            )
            with access as manager:
                if manager is None or manager.user_id != owner or not manager.is_persistent:
                    raise VectorSearchUnavailable("media_vector_store_unavailable")
                with manager.storage_access():
                    name = publication.media_embedding_collection(owner)
                    collection = manager.get_existing_collection_strict(name)
                    proofs = publication.read_session_proofs(manager, str(collection.id), ids)
                    if collection.name != name or proofs.keys() != set(ids):
                        raise VectorSearchUnavailable("media_vector_proof_unavailable")
                    generations = tuple(proofs[mid] for mid in ids)
                    spaces = {VectorSpace.from_proof(receipt) for receipt in generations}
                    if len(spaces) != 1:
                        raise VectorSearchUnavailable("media_vector_space_mixed")
                    yield collection, VectorSearchSnapshot(owner, tuple(ids), generations, spaces.pop())
        except VectorSearchUnavailable:
            raise
        except Exception:  # noqa: BLE001 - native errors may disclose private rows.
            raise VectorSearchUnavailable("media_vector_search_unavailable") from None

    def _still_published(self, pinned: VectorSearchSnapshot) -> bool:
        """Compare a pin with the journal alone. The search itself rechecks the native collection."""
        base = self._embedding_config()["USER_DB_BASE_DIR"]
        try:
            _, evidence, uncertain = publication.read_publication_state(
                pinned.owner, list(pinned.allowed_ids), base=base
            )
        except (ChromaStorageError, sqlite3.Error):
            # Opening the store waits for a busy writer and recovers an interrupted one, or says why it cannot.
            return False
        return not uncertain and evidence == {proof.media_id: proof for proof in pinned.generations}

    async def vector_search_snapshot(
        self, allowed_ids: tuple[int, ...], pinned: VectorSearchSnapshot | None = None
    ) -> VectorSearchSnapshot:
        """Release storage before the caller performs asynchronous query embedding.

        A request's later passes offer their pin, which spares an unchanged selection a second
        opening of the store and a second hash of its text.
        """
        def read() -> VectorSearchSnapshot:
            try:
                if (
                    pinned is not None
                    and (pinned.owner, pinned.allowed_ids) == (self.config.user_id, allowed_ids)
                    and self._still_published(pinned)
                ):
                    snapshot = pinned
                else:
                    with self._search_session(allowed_ids) as (_, snapshot):
                        pass
                hashed = pinned.sources if pinned == snapshot else ()
                sources = publication.proofs_match_sources(snapshot.owner, snapshot.generations, hashed)
            except VectorSearchUnavailable:
                raise
            except Exception:  # noqa: BLE001 - database errors may disclose private rows.
                raise VectorSearchUnavailable("media_vector_search_unavailable") from None
            if not sources:
                raise VectorSearchUnavailable("media_vector_source_changed")
            return replace(snapshot, sources=sources)

        return await asyncio.to_thread(read)

    def _scoped_search(
        self,
        collection_name: str,
        query_vector: list[float],
        k: int,
        caller_filter: Optional[dict[str, Any]],
        include_metadata: bool,
        snapshot: VectorSearchSnapshot,
    ) -> list[VectorSearchResult]:
        """Recheck every pass and rank only selected rows before releasing storage."""
        with self._search_session(snapshot.allowed_ids) as (collection, current):
            if collection_name != collection.name or snapshot.owner != current.owner:
                raise VectorSearchUnavailable("media_vector_scope_invalid")
            if snapshot != current:
                raise VectorSearchChanged("media_vector_snapshot_changed")

            counts = {str(p.media_id): p.chunks for p in current.generations}
            scope = {"media_id": {"$in": list(counts)}}
            rows = collection.query(
                query_embeddings=[current.space.query_vector(query_vector)],
                n_results=k,
                where={"$and": [scope, caller_filter]} if caller_filter else scope,
                include=["documents", "metadatas", "distances"],
            )
            results = []
            for key, text, metadata, distance in zip(
                rows["ids"][0], rows["documents"][0], rows["metadatas"][0], rows["distances"][0], strict=True,
            ):
                mid, index = metadata["media_id"], metadata["chunk_index"]
                if (
                    mid not in counts or type(index) is not int or not 0 <= index < counts[mid]
                    or key != f"media_{mid}_chunk_{index}"
                ):
                    raise VectorSearchUnavailable("media_vector_result_invalid")
                results.append(VectorSearchResult(
                    id=key, content=text, metadata=metadata if include_metadata else {},
                    score=1.0 - distance, distance=distance,
                ))
            return results

    async def search(
        self,
        collection_name: str,
        query_vector: list[float],
        k: int = 10,
        filter: Optional[dict[str, Any]] = None,
        include_metadata: bool = True,
        *,
        snapshot: VectorSearchSnapshot | None = None,
    ) -> list[VectorSearchResult]:
        """
        Search for similar vectors in ChromaDB collection.

        Args:
            collection_name: Collection to search in
            query_vector: Query embedding vector
            k: Number of results to return
            filter: Optional metadata filters
            include_metadata: Whether to include metadata in results
            snapshot: Required generation binding for scoped Media queries

        Returns:
            List of search results ordered by similarity
        """
        if snapshot is not None:
            return await asyncio.to_thread(
                self._scoped_search, collection_name, query_vector, k, filter, include_metadata, snapshot,
            )
        if not self._initialized:
            await self.initialize()

        try:
            manager = self._require_manager()
            collection = (manager.get_collection(collection_name) if self._require_existing
                          else manager.get_or_create_collection(collection_name))

            # Prepare include fields
            IncludeField = Literal["documents", "embeddings", "metadatas", "distances", "uris", "data"]
            include_fields: list[IncludeField] = ["documents", "metadatas", "distances"]
            if not include_metadata:
                include_fields.remove("metadatas")

            # Perform search
            query_embeddings: list[Sequence[float]] = [query_vector]
            results = collection.query(
                query_embeddings=query_embeddings,
                n_results=k,
                where=filter,
                include=include_fields
            )

            # Convert to VectorSearchResult format
            search_results: list[VectorSearchResult] = []
            results_dict = cast(dict[str, Any], results) if isinstance(results, dict) else {}
            ids_block = results_dict.get('ids') or []
            if ids_block and ids_block[0]:
                for i in range(len(ids_block[0])):
                    result = VectorSearchResult(
                        id=ids_block[0][i],
                        content=(results_dict.get('documents') or [[""]])[0][i] if 'documents' in results_dict else "",
                        metadata=(results_dict.get('metadatas') or [[{}]])[0][i] if 'metadatas' in results_dict else {},
                        distance=(results_dict.get('distances') or [[0.0]])[0][i] if 'distances' in results_dict else 0.0,
                        score=1.0 - (results_dict.get('distances') or [[0.0]])[0][i] if 'distances' in results_dict else 1.0
                    )
                    search_results.append(result)

        except Exception:  # noqa: BLE001 - surface as adapter error
            logger.error("Failed to search ChromaDB collection")
            raise
        else:
            return search_results

    async def multi_search(
        self,
        collection_patterns: list[str],
        query_vector: list[float],
        k: int = 10,
        filter: Optional[dict[str, Any]] = None
    ) -> list[VectorSearchResult]:
        """
        Search across multiple collections matching patterns.

        Args:
            collection_patterns: Patterns to match collection names
            query_vector: Query embedding vector
            k: Number of results per collection
            filter: Optional metadata filters

        Returns:
            Merged list of search results from all matching collections
        """
        if not self._initialized:
            await self.initialize()

        try:
            # Get all collections
            all_collections = await self.list_collections()

            # Filter collections by patterns
            matching_collections = []
            for pattern in collection_patterns:
                if pattern.endswith("*"):
                    prefix = pattern[:-1]
                    matching_collections.extend(
                        [col for col in all_collections if col.startswith(prefix)]
                    )
                else:
                    if pattern in all_collections:
                        matching_collections.append(pattern)

            # Remove duplicates
            matching_collections = list(set(matching_collections))

            if not matching_collections:
                logger.warning(f"No collections found matching patterns: {collection_patterns}")
                return []

            # Search in all matching collections
            all_results = []
            for collection_name in matching_collections:
                try:
                    results = await self.search(
                        collection_name=collection_name,
                        query_vector=query_vector,
                        k=k,
                        filter=filter,
                        include_metadata=True
                    )
                    # Add collection source to metadata
                    for result in results:
                        result.metadata["source_collection"] = collection_name
                    all_results.extend(results)
                except Exception:  # noqa: BLE001 - best-effort per-collection search
                    logger.warning("Failed to search ChromaDB collection during multi-search")
                    continue

            # Sort by score and return top k overall
            all_results.sort(key=lambda x: x.score, reverse=True)
            return all_results[:k]

        except Exception:  # noqa: BLE001 - surface as adapter error
            logger.error("Failed to perform ChromaDB multi-search")
            raise

    async def verify_existing_collection(self, collection_name: str) -> None:
        """Switch this evaluation reader to get-only lookups before accessing an existing collection."""
        root = DatabasePaths.resolve_user_chroma_directory(self.config.user_id)
        if not (root / "chroma.sqlite3").is_file():
            raise ValueError("The owner has no persistent Media vector index")
        self._require_existing = True
        if not self._initialized:
            await self.initialize()
        self._require_manager().get_collection(collection_name)

    async def get_collection_stats(self, collection_name: str) -> dict[str, Any]:
        """
        Get statistics about a ChromaDB collection.

        Args:
            collection_name: Name of the collection

        Returns:
            Dictionary with stats (count, dimension, metadata)
        """
        if not self._initialized:
            await self.initialize()

        try:
            # Use get-only call; raise if collection does not exist
            manager = self._require_manager()
            collection = manager.client.get_collection(name=collection_name)

            # Get collection count
            count = collection.count()

            # Get collection metadata
            metadata = collection.metadata if hasattr(collection, 'metadata') else {}

            # Determine dimension: prefer metadata 'embedding_dimension', else sample, else config
            dimension = None
            try:
                if metadata and "embedding_dimension" in metadata:
                    dimension = int(metadata["embedding_dimension"]) or None
            except Exception:  # noqa: BLE001 - metadata best-effort
                dimension = None
            if dimension is None and count > 0:
                sample = collection.get(limit=1, include=["embeddings"])
                emb = sample.get("embeddings") if isinstance(sample, dict) else None
                emb_list: Optional[list[Any]] = None
                if isinstance(emb, list):
                    emb_list = emb
                elif emb is not None and hasattr(emb, "tolist"):
                    try:
                        emb_list = emb.tolist()
                    except Exception:  # noqa: BLE001 - best-effort conversion
                        emb_list = None
                if emb_list:
                    try:
                        dimension = len(emb_list[0])
                    except Exception:  # noqa: BLE001 - best-effort shape inspection
                        logger.debug("Chroma adapter failed to inspect embedding shape")
            if dimension is None:
                dimension = self.config.embedding_dim
        except Exception:  # noqa: BLE001 - surface as adapter error
            logger.error("Failed to get ChromaDB collection stats")
            raise
        else:
            return {
                "name": collection_name,
                "count": count,
                "dimension": dimension,
                "metadata": metadata,
                "distance_metric": self.config.distance_metric
            }

    async def optimize_collection(self, collection_name: str) -> None:
        """
        Optimize the collection for better search performance.
        ChromaDB handles optimization internally, so this is a no-op.

        Args:
            collection_name: Name of the collection to optimize
        """
        if not self._initialized:
            await self.initialize()

        # ChromaDB handles optimization automatically
        logger.info(f"ChromaDB auto-optimizes collection '{collection_name}'")

    async def get_index_info(self, collection_name: str) -> dict[str, Any]:
        # Chroma manages internal index structures; return generic info
        stats = await self.get_collection_stats(collection_name)
        return {
            'backend': 'chroma',
            'index_type': 'managed',
            'dimension': stats.get('dimension', self.config.embedding_dim),
            'count': stats.get('count', 0),
        }

    def set_ef_search(self, value: int) -> int:
        # No-op for Chroma
        return int(value)

    async def close(self) -> None:
        """Close ChromaDB connection."""
        # ChromaDB manager handles cleanup internally
        self._initialized = False
        logger.info("ChromaDB adapter closed")
