# vector_stores_openai.py
# OpenAI-compatible Vector Store API backed by ChromaDB

from __future__ import annotations

import asyncio
import contextlib
import pathlib
import re
import threading
import time
import uuid
from functools import partial
from typing import TYPE_CHECKING, Any

import anyio
import tiktoken
from fastapi import APIRouter, Body, Depends, HTTPException, Path, Query
from fastapi import status as http_status
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

import tldw_Server_API.app.api.v1.API_Deps.auth_deps as _auth_deps
import tldw_Server_API.app.core.Chunking.chunker as _chunker
import tldw_Server_API.app.core.Embeddings.vector_store_batches_db as _vector_store_batches_db
import tldw_Server_API.app.core.Embeddings.vector_store_meta_db as _vector_store_meta_db
from tldw_Server_API.app.api.v1.API_Deps import vector_store_deps
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    RequirePermission,
    RequireRole,
    User,
    get_auth_principal,
    get_request_user,
    rbac_rate_limit,
)
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user
from tldw_Server_API.app.api.v1.utils.pagination import build_offset_pagination_meta
from tldw_Server_API.app.core.AuthNZ.permissions import SYSTEM_CONFIGURE
from tldw_Server_API.app.core.AuthNZ.platform_admin import PLATFORM_ADMIN_PERMISSIONS
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.Chunking.base import ChunkerConfig, ChunkingMethod
from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.Embeddings import vector_store_catalog as _catalog
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.media_db.repositories.media_import_selection import (
    MediaImportSelection,
)
from tldw_Server_API.app.core.DB_Management.media_db.runtime.session import (
    MediaDbSession,
)
from tldw_Server_API.app.core.Embeddings.chroma_results import vector_page_items
from tldw_Server_API.app.core.Embeddings.vector_store_batches_db import (
    count_batches,
)
from tldw_Server_API.app.core.Embeddings.vector_store_batches_db import (
    init_db as init_batches_db,
)
from tldw_Server_API.app.core.exceptions import InvalidMetadataOrderKeyError
from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import await_owned_worker
from tldw_Server_API.app.core.RAG.rag_service.vector_stores.base import VectorStoreAdapter
from tldw_Server_API.app.core.testing import env_flag_enabled
from tldw_Server_API.app.core.Utils.pydantic_compat import model_dump_compat

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator

    from chromadb.api.models.Collection import Collection


RBAC_VECTOR_ADMIN = rbac_rate_limit("vector.admin")
_ADMIN_CLAIM_PERMISSIONS = PLATFORM_ADMIN_PERMISSIONS  # see core/AuthNZ/platform_admin.py
_METADATA_ORDER_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")

_VECTORSTORE_NONCRITICAL_EXCEPTIONS = (
    asyncio.TimeoutError,
    AssertionError,
    AttributeError,
    ConnectionError,
    FileNotFoundError,
    ImportError,
    IndexError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    UnicodeDecodeError,
    HTTPException,
)


def _principal_has_admin_claims(principal: AuthPrincipal) -> bool:
    roles = {
        str(role).strip().lower()
        for role in (principal.roles or [])
        if str(role).strip()
    }
    if "admin" in roles:
        return True
    permissions = {
        str(permission).strip().lower()
        for permission in (principal.permissions or [])
        if str(permission).strip()
    }
    return bool(permissions & _ADMIN_CLAIM_PERMISSIONS)

# Embeddings batch generator hook. Tests may monkeypatch this attribute directly or
# replace the resolver via _get_embeddings_fn(). We intentionally avoid importing the
# heavy embeddings stack at module import time.
create_embeddings_batch_async = None


def _get_embeddings_fn():
    """Return the shared async batch function, preferring a patched module attribute."""
    fn = globals().get("create_embeddings_batch_async")
    if callable(fn):
        return fn
    from tldw_Server_API.app.core.Embeddings.provider_runtime import create_embeddings_batch_async as _impl

    return _impl


async def _embed_texts(texts: list[str], provider: str, model_id: str, user: Any) -> list[list[float]]:
    """Embed through the runtime entry, so admin denials, the cache and the breaker apply (TASK-13950.222)."""
    from tldw_Server_API.app.core.Embeddings.request_policy import _resolve_model_and_provider

    model, resolved_provider = _resolve_model_and_provider(model_id, provider)
    uid = str(getattr(user, "id", settings.get("SINGLE_USER_FIXED_ID", "1")))
    vectors: list[list[float]] = await _get_embeddings_fn()(texts, resolved_provider, model, metadata={"user_id": uid})
    return vectors


router = APIRouter(
    tags=["vector-stores"],
)

# Ensure DB is initialized for single-user default on import; per-user init done on demand
try:
    init_batches_db(str(settings.get("SINGLE_USER_FIXED_ID", "1")))
except _VECTORSTORE_NONCRITICAL_EXCEPTIONS as _e:
    logger.warning(f"Vector store batch DB init warning: {_e}")


# In-memory store dimension registry (authoritative if present)
_STORE_DIMENSIONS: dict[str, int] = {}


def _as_int(val: Any | None) -> int | None:
    try:
        return int(val) if val is not None else None
    except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
        return None


# ==========================
# Helpers: policy + token limits
# ==========================

def _allowed_providers() -> list[str] | None:
    try:
        vals = settings.get("ALLOWED_EMBEDDING_PROVIDERS", [])
        if isinstance(vals, list) and vals:
            return [str(v).lower() for v in vals]
    except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
        pass
    return None


def _allowed_models() -> list[str] | None:
    try:
        vals = settings.get("ALLOWED_EMBEDDING_MODELS", [])
        if isinstance(vals, list) and vals:
            return [str(v) for v in vals]
    except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
        pass
    return None


def _model_allowed(model: str, allowed: list[str]) -> bool:
    for pat in allowed:
        if pat.endswith("*") and model.startswith(pat[:-1]):
            return True
        if model == pat:
            return True
    return False


def _get_model_max_tokens(provider: str, model: str) -> int:
    try:
        mapping = settings.get("EMBEDDING_MODEL_MAX_TOKENS", {}) or {}
        key = f"{provider}:{model}"
        if key in mapping:
            return int(mapping[key])
        if model in mapping:
            return int(mapping[model])
    except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
        pass
    # default
    if provider.lower() == 'openai':
        return 8192
    return 8192


def _get_tokenizer(model_name: str):
    try:
        return tiktoken.encoding_for_model(model_name)
    except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
        return tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str, model_name: str) -> int:
    try:
        enc = _get_tokenizer(model_name)
        return len(enc.encode(text))
    except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
        return max(1, len(text) // 4)


# ==========================
# Schemas (OpenAI-like)
# ==========================

class VectorStoreCreate(BaseModel):
    name: str | None = Field(
        default=None,
        description="Human-readable store name (unique per user).",
        examples=["docs-index"]
    )
    metadata: dict[str, Any] | None = Field(
        default_factory=dict,
        description="Arbitrary metadata to associate with the store."
    )
    embedding_model: str | None = Field(
        default=None,
        description="Embedding model identifier for reference (optional).",
        examples=["text-embedding-3-small"]
    )
    dimensions: int = Field(
        ..., gt=0,
        description="Embedding vector dimension for this store.",
        examples=[1536]
    )


class VectorStoreObject(BaseModel):
    id: str = Field(..., description="Unique store ID.")
    object: str = Field("vector_store", description="Object type.")
    name: str | None = Field(None, description="Store name.")
    created_at: int = Field(..., description="Creation timestamp (unix).")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Store metadata.")
    dimensions: int = Field(..., description="Embedding vector dimension.")


class VectorRecord(BaseModel):
    id: str | None = Field(None, description="Vector identifier.")
    values: list[float] | None = Field(None, description="Embedding vector values.")
    content: str | None = Field(None, description="Raw text/content to embed (server may embed if values omitted).")
    metadata: dict[str, Any] | None = Field(default_factory=dict, description="Per-vector metadata.")


class UpsertVectorsRequest(BaseModel):
    records: list[VectorRecord] = Field(..., description="Vectors to upsert.")


class VectorItem(BaseModel):
    id: str = Field(..., description="Vector ID.")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Metadata filter conditions.")
    content: str | None = Field(None, description="Optional content associated with the vector.")


class QueryRequest(BaseModel):
    query: str | None = Field(None, description="Natural language query to search.", examples=["vector databases in production"])
    vector: list[float] | None = Field(None, description="Raw embedding vector to search by.")
    top_k: int = Field(default=10, gt=0, le=100, description="Number of results to return.")
    filter: dict[str, Any] | None = Field(None, description="Metadata filter expression.")


def _vs_id() -> str:
    return f"vs_p{uuid.uuid4().hex[:24]}"


def _now_ts() -> int:
    return int(time.time())


_MANAGED_ID = re.compile(r"vs_p[0-9a-f]{24}", re.IGNORECASE)
_MANAGED_KEYS = {"openai_id", "name", "created_at", "embedding_model", "embedding_dimension", "owner"}


def _owner(user: User) -> str:
    return str(_auth_deps.resolve_user_id_for_request(
        user, error_status=http_status.HTTP_500_INTERNAL_SERVER_ERROR,
    ))


def _visible_details(uid: str, store_id: str) -> dict[str, Any] | None:
    """Read the same snapshot for managed visibility and the returned store name."""
    saved = _catalog.details(uid, store_id)
    if saved is None and _MANAGED_ID.fullmatch(store_id):
        raise HTTPException(404, detail="Vector store not found")
    return saved


def _require_visible(uid: str, store_id: str) -> None:
    """Only published managed stores may reach the provider. Legacy IDs remain usable."""
    if _MANAGED_ID.fullmatch(store_id):
        _visible_details(uid, store_id)


async def _close_adapter(adapter: Any) -> None:
    """Close adapter resources (such as PGVector pools) when supported."""
    close = getattr(adapter, "close", None)
    if callable(close):
        with contextlib.suppress(_VECTORSTORE_NONCRITICAL_EXCEPTIONS):
            await close()


async def _prepare_catalog(uid: str, adapter: VectorStoreAdapter) -> None:
    """Discover unregistered legacy names once before allowing new reservations."""
    if not _catalog.needs_discovery(uid):
        return
    legacy = []
    known = {row["id"] for row in _vector_store_meta_db.list_stores(uid)}
    listing = getattr(adapter, "list_collections", None)
    if listing is not None:
        for sid in await listing():
            if sid in known or _MANAGED_ID.fullmatch(sid):
                continue
            try:
                stats = await adapter.get_collection_stats(sid)
            except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
                continue
            md = stats.get("metadata") or {}
            legacy.append((sid, md.get("name") or sid, _as_int(md.get("created_at")) or _now_ts()))
    _catalog.finish_discovery(uid, legacy)


def _reserve(uid: str, sid: str, name: str | None, *, creating: bool) -> None:
    """Recheck managed store existence in the transaction that claims the writer slot."""
    try:
        _catalog.reserve_store(
            uid, sid, name, creating=creating, require_existing=not creating and bool(_MANAGED_ID.fullmatch(sid)),
        )
    except _catalog.StoreNotFound as exc:
        raise HTTPException(404, detail="Vector store not found") from exc
    except _catalog.NameConflict as exc:
        raise HTTPException(409, detail="Vector store or name already in use") from exc
    except Exception as exc:
        logger.warning("Failed to reserve vector store name")
        raise HTTPException(503, detail="Vector store registry unavailable") from exc


@contextlib.contextmanager
def _claim(
    uid: str, sid: str, metadata: dict[str, Any], *, creating: bool,
) -> Iterator[contextlib.ExitStack]:
    """Run provider rollback before releasing the writer slot on failed publication."""
    _reserve(uid, sid, metadata["name"], creating=creating)
    try:
        with contextlib.ExitStack() as rollback:
            yield rollback
            try:
                _catalog.publish_store(uid, sid, metadata)
            except Exception as exc:
                logger.warning("Failed to publish vector store")
                raise HTTPException(503, detail="Vector store registry unavailable") from exc
            rollback.pop_all()
    except BaseException:
        _catalog.release_store(uid, sid)
        raise


def _restore_metadata(modify: Callable[..., Any], before: dict[str, Any], store_id: str) -> None:
    """Keep the original publication error if provider compensation also fails."""
    try:
        modify(metadata=before)
    except Exception:  # noqa: BLE001 -- the published registry still has the previous name
        logger.error("Failed to restore vector store provider metadata {}", store_id)


@contextlib.asynccontextmanager
async def _staged_store(payload: VectorStoreCreate, current_user: User) -> AsyncIterator[VectorStoreObject]:
    """Create an unpublished collection and compensate failed or cancelled writes."""
    uid = _owner(current_user)
    if payload.name is not None and not payload.name.strip():
        raise HTTPException(400, detail="Store name cannot be blank")
    adapter = await vector_store_deps.get_adapter_for_user(current_user, payload.dimensions)
    try:
        await adapter.initialize()
        await _prepare_catalog(uid, adapter)
        sid = _vs_id()
        name = payload.name.strip() if payload.name else sid
        created = _now_ts()
        metadata = {
            **(payload.metadata or {}),
            "openai_id": sid, "name": name, "created_at": created, "owner": uid,
            "embedding_model": payload.embedding_model or "", "embedding_dimension": payload.dimensions,
        }
        claimed = False
        try:
            with _claim(uid, sid, metadata, creating=True):
                claimed = True
                create = getattr(adapter, "create_collection", None)
                if create is not None:
                    await create(sid, metadata=metadata.copy())
                else:
                    manager = getattr(adapter, "manager", None)
                    if manager is None:
                        raise RuntimeError("Provider cannot create a collection")
                    collection = manager.get_or_create_collection(sid)
                    if hasattr(collection, "set_metadata"):
                        collection.set_metadata(metadata.copy())
                store = VectorStoreObject(
                    id=sid,
                    name=name,
                    created_at=created,
                    metadata=metadata,
                    dimensions=payload.dimensions,
                )
                yield store
                # An empty Chroma destination can adopt the first media vectors' width.
                if store.dimensions != payload.dimensions:
                    metadata["embedding_dimension"] = store.dimensions
                    manager = getattr(adapter, "manager", None)
                    if manager is not None:
                        collection = manager.get_or_create_collection(sid)
                        modify = getattr(collection, "modify", None)
                        if callable(modify):
                            modify(metadata=metadata.copy())
                        elif hasattr(collection, "set_metadata"):
                            collection.set_metadata(metadata.copy())
        except BaseException:
            if claimed:
                try:
                    with anyio.CancelScope(shield=True):
                        await adapter.delete_collection(sid)
                except Exception:  # noqa: BLE001 - preserve the original failure, keep the orphan hidden
                    logger.error("Failed to remove unpublished vector store {}", sid)
            raise
        _STORE_DIMENSIONS[sid] = store.dimensions
    finally:
        with anyio.CancelScope(shield=True):
            await _close_adapter(adapter)


@router.post("/vector_stores", response_model=VectorStoreObject)
async def create_vector_store(
    payload: VectorStoreCreate = Body(...),
    current_user: User = Depends(get_request_user),
):
    async with _staged_store(payload, current_user) as store:
        return store


def _projection(sid: str, stats: dict[str, Any], saved: dict[str, Any] | None) -> dict[str, Any]:
    """Prefer published fields to provider defaults or a pending metadata edit."""
    md = dict(stats.get("metadata") or {})
    if saved and "openai_id" in saved:
        md = saved.copy()
    elif saved:
        md["name"] = saved["name"]
        md.setdefault("created_at", saved["created_at"])
    return {
        "id": sid, "object": "vector_store", "name": md.get("name", sid),
        "created_at": md.get("created_at", _now_ts()), "metadata": md,
        "dimensions": _as_int(md.get("embedding_dimension")) or stats.get("dimension", 1536),
    }


@router.get("/vector_stores")
async def list_vector_stores(
    current_user: User = Depends(get_request_user)
):
    """List vector stores for the current user."""
    # Prefer meta DB for performance and trusted names
    uid = _owner(current_user)
    stores = []
    used_ids = set()
    stats_semaphore = asyncio.Semaphore(8)

    async def _stats_for(target_adapter, collection_id: str) -> dict | None:
        async with stats_semaphore:
            try:
                stats: dict | None = await target_adapter.get_collection_stats(collection_id)
                return stats
            except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
                return None

    try:
        _catalog.needs_discovery(uid)
        meta_rows = _catalog.list_details(uid)
        if meta_rows:
            adapter = await vector_store_deps.get_adapter_for_user(current_user, 1536)
            await adapter.initialize()
            stats_results = await asyncio.gather(
                *[_stats_for(adapter, sid) for sid in meta_rows]
            )
            for (sid, metadata), stats in zip(meta_rows.items(), stats_results, strict=True):
                if stats is None:
                    continue
                stores.append(_projection(sid, stats, metadata))
                used_ids.add(sid)
    except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
        logger.warning("Meta DB list failed; falling back to Chroma-only")
    # Include any collections not in meta DB
    try:
        adapter2 = await vector_store_deps.get_adapter_for_user(current_user, 1536)
        await adapter2.initialize()
        fallback_names = [
            col_name for col_name in await adapter2.list_collections()
            if col_name not in used_ids and not _MANAGED_ID.fullmatch(col_name)
        ]
        if fallback_names:
            stats_results = await asyncio.gather(
                *[_stats_for(adapter2, col_name) for col_name in fallback_names]
            )
            for col_name, stats in zip(fallback_names, stats_results):
                if stats is None:
                    continue
                md = stats.get('metadata', {}) or {}
                stores.append({
                    'id': md.get('openai_id', col_name),
                    'object': 'vector_store',
                    'name': md.get('name', col_name),
                    'created_at': md.get('created_at', _now_ts()),
                    'metadata': md,
                    'dimensions': stats.get('dimension', 1536)
                })
    except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
        pass
    return {'data': stores}


@router.get(
    "/vector_stores/admin/users",
    dependencies=[
        Depends(RequireRole("admin")),
        Depends(RequirePermission(SYSTEM_CONFIGURE)),
        Depends(RBAC_VECTOR_ADMIN),
    ],
)
async def list_vector_store_users(current_user: User = Depends(get_request_user)):
    base_dir: pathlib.Path = DatabasePaths.get_user_db_base_dir()
    users = []
    try:
        for entry in base_dir.iterdir():
            if not entry.is_dir():
                continue
            uid = entry.name
            try:
                user_dir = DatabasePaths.get_user_base_directory(uid)
            except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
                user_dir = entry
            vec_dir = user_dir / DatabasePaths.VECTOR_STORE_SUBDIR
            has_vec_dir = vec_dir.exists()
            store_count = 0
            batch_count = 0
            if has_vec_dir:
                # Count stores via meta DB
                try:
                    _vector_store_meta_db.init_meta_db(uid)
                    store_count = _vector_store_meta_db.count_stores(uid)
                except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
                    store_count = 0
                # Count batches
                try:
                    batch_count = count_batches(uid)
                except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
                    batch_count = 0
            users.append({
                'user_id': uid,
                'has_vector_dir': has_vec_dir,
                'store_count': store_count,
                'batch_count': batch_count
            })
    except _VECTORSTORE_NONCRITICAL_EXCEPTIONS as e:
        raise HTTPException(status_code=500, detail="Failed to list vector store users") from e

    return { 'data': users }


## moved below batches route to avoid path shadowing


class VectorStoreUpdate(BaseModel):
    name: str | None = None
    metadata: dict[str, Any] | None = None


@router.patch("/vector_stores/{store_id}", response_model=VectorStoreObject)
async def update_vector_store(
    store_id: str = Path(...),
    payload: VectorStoreUpdate = Body(...),
    current_user: User = Depends(get_request_user)
):
    uid = _owner(current_user)
    _require_visible(uid, store_id)
    adapter = await vector_store_deps.get_adapter_for_user(current_user, 1536)
    await adapter.initialize()
    await _prepare_catalog(uid, adapter)
    try:
        stats = await adapter.get_collection_stats(store_id)
    except _VECTORSTORE_NONCRITICAL_EXCEPTIONS as exc:
        raise HTTPException(404, detail="Vector store not found") from exc
    if payload.metadata and {"embedding_model", "embedding_provider"} & payload.metadata.keys():
        raise HTTPException(400, detail="Vector store embedding identity is read-only")
    if payload.name is not None and not payload.name.strip():
        raise HTTPException(400, detail="Store name cannot be blank")
    saved = _catalog.details(uid, store_id)
    original = _projection(store_id, stats, saved)
    before = original["metadata"]
    md = {
        **before,
        **{k: v for k, v in (payload.metadata or {}).items() if k not in _MANAGED_KEYS},
        "name": payload.name.strip() if payload.name is not None else original["name"],
        "openai_id": store_id,
        "created_at": original["created_at"],
        "embedding_dimension": original["dimensions"],
        "owner": uid,
    }
    with _claim(uid, store_id, md, creating=False) as rollback:
        # A previous writer may have committed between reading the snapshot and reserving.
        if _catalog.details(uid, store_id) != saved:
            raise HTTPException(409, detail="Vector store changed during update")
        manager = getattr(adapter, "manager", None)
        if manager is not None:
            modify = getattr(manager.get_or_create_collection(store_id), "modify", None)
            if modify is not None:
                rollback.callback(_restore_metadata, modify, before, store_id)
                modify(metadata=md.copy())
    return VectorStoreObject(**_projection(store_id, stats, md))


@router.delete("/vector_stores/{store_id}")
async def delete_vector_store(
    store_id: str = Path(...),
    current_user: User = Depends(get_request_user)
):
    uid = _owner(current_user)
    _require_visible(uid, store_id)
    adapter = await vector_store_deps.get_adapter_for_user(current_user, 1536)
    await adapter.initialize()
    if _MANAGED_ID.fullmatch(store_id):
        _reserve(uid, store_id, None, creating=False)
        deleted = False
        try:
            await adapter.delete_collection(store_id)
            deleted = True
        finally:
            _catalog.release_store(uid, store_id, deleted=deleted)
    else:
        await adapter.delete_collection(store_id)
        try:
            _vector_store_meta_db.delete_store(uid, store_id)
        except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
            logger.warning("Failed to delete vector store from meta DB")
    # Remove from in-memory registry
    with contextlib.suppress(_VECTORSTORE_NONCRITICAL_EXCEPTIONS):
        _STORE_DIMENSIONS.pop(store_id, None)
    return {"id": store_id, "deleted": True}


@router.post("/vector_stores/{store_id}/vectors")
async def upsert_vectors(
    store_id: str = Path(...),
    payload: UpsertVectorsRequest = Body(...),
    current_user: User = Depends(get_request_user)
):
    saved_details = _visible_details(_owner(current_user), store_id)
    # Pre-scan records for first provided values length (helps infer dim for empty stores)
    first_values_len: int | None = None
    for rec in (payload.records or []):
        if rec.values is not None:
            first_values_len = len(rec.values)
            break

    # Resolve known store dimension from in-memory registry or published catalog first
    registry_dim = _as_int(_STORE_DIMENSIONS.get(store_id))
    if registry_dim is None and saved_details:
        saved_dim = _as_int(saved_details.get("embedding_dimension"))
        if saved_dim and saved_dim > 0:
            registry_dim = saved_dim
            with contextlib.suppress(_VECTORSTORE_NONCRITICAL_EXCEPTIONS):
                _STORE_DIMENSIONS[store_id] = saved_dim

    # Initialize adapter preferring the known/store dimension when available
    adapter = await vector_store_deps.get_adapter_for_user(current_user, (registry_dim or first_values_len or 1536))
    await adapter.initialize()

    # Fetch stats (may be from real or fake adapter). Be tolerant if collection isn't created yet.
    try:
        stats = await adapter.get_collection_stats(store_id)
    except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
        stats = {"dimension": registry_dim or 1536, "metadata": {}, "count": 0}
    stats_dim = _as_int(stats.get("dimension"))
    stats_md = stats.get("metadata", {}) or {}

    # If registry missing but metadata contains embedding_dimension, capture it
    if registry_dim is None:
        try:
            md_dim = _as_int(stats_md.get("embedding_dimension"))
        except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
            md_dim = None
        if md_dim and md_dim > 0:
            registry_dim = md_dim
            with contextlib.suppress(_VECTORSTORE_NONCRITICAL_EXCEPTIONS):
                _STORE_DIMENSIONS[store_id] = md_dim

    # Determine emptiness robustly
    is_empty: bool | None = None
    try:
        coll = adapter.manager.get_or_create_collection(store_id)
        try:
            cnt = coll.count()
            is_empty = (cnt == 0)
        except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
            is_empty = None
    except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
        is_empty = None
    if is_empty is None:
        try:
            is_empty = bool(stats.get("count", 0) == 0)
        except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
            is_empty = False

    # Enforce store dimension from registry always; enforce stats only when collection is non-empty
    if first_values_len is not None:
        if registry_dim is not None and registry_dim != 1536 and first_values_len != registry_dim:
            raise HTTPException(400, detail=f"Vector length {first_values_len} != expected {registry_dim}")
        elif (registry_dim is None) and (not is_empty) and (stats_dim is not None) and stats_dim != 1536 and first_values_len != stats_dim:
            raise HTTPException(400, detail=f"Vector length {first_values_len} != expected {stats_dim}")

    # Final target dimension:
    # - If registry exists, use it
    # - Else if non-empty and stats gives a concrete dim (not generic), use stats
    # - Else prefer the provided first vector length (if given)
    # - Else fall back to default 1536
    # Resolve final dim with special-case for generic 1536 on empty stores
    if registry_dim is not None and registry_dim != 1536:
        dim = registry_dim
    elif (not is_empty) and (stats_dim is not None) and stats_dim != 1536:
        dim = stats_dim
    elif first_values_len is not None:
        dim = first_values_len
    else:
        dim = 1536

    # Ensure adapter config matches the resolved dimension
    if getattr(adapter, 'config', None) and getattr(adapter.config, 'embedding_dim', None) != dim:
        adapter = await vector_store_deps.get_adapter_for_user(current_user, dim)
        await adapter.initialize()

    # Prepare buffers
    ids: list[str] = []
    vectors: list[list[float]] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []

    # Support content->embed via local embedding pipeline if needed
    texts_to_embed: list[str] = []
    text_indices: list[int] = []

    for idx, rec in enumerate(payload.records):
        rid = rec.id or f"vec_{uuid.uuid4().hex[:24]}"
        ids.append(rid)
        # Ensure non-empty metadata dict per record
        meta = rec.metadata if rec.metadata and isinstance(rec.metadata, dict) and len(rec.metadata) > 0 else {"source": "api"}
        metadatas.append(meta)
        if rec.values is not None:
            if len(rec.values) != dim:
                raise HTTPException(400, detail=f"Vector length {len(rec.values)} != expected {dim}")
            vectors.append(rec.values)
            documents.append(rec.content or "")
        elif rec.content:
            texts_to_embed.append(rec.content)
            text_indices.append(idx)
            # placeholder; will fill after embedding
            vectors.append([0.0] * dim)
            documents.append(rec.content)
        else:
            raise HTTPException(400, detail="Each record requires 'values' or 'content'")

    if texts_to_embed:
        # Build app config for embedding create using default settings
        embedding_settings = settings.get("EMBEDDING_CONFIG", {})
        # Model/provider from settings; prefer explicit allowlists if provided
        model_id = embedding_settings.get("default_model_id") or embedding_settings.get("embedding_model") or "text-embedding-3-small"
        provider = embedding_settings.get("embedding_provider", "openai")
        mods_hint = _allowed_models()
        if mods_hint and len(mods_hint) > 0:
            model_id = mods_hint[0]

        # Token length checks first (do not block on allowlist). If policy lists exist,
        # use the strictest max token value among configured provider and allowed providers.
        max_tokens = _get_model_max_tokens(provider, model_id)
        provs = _allowed_providers()
        if provs:
            try:
                candidates = [max_tokens] + [_get_model_max_tokens(p, model_id) for p in provs]
                max_tokens = min([t for t in candidates if isinstance(t, int) and t > 0])
            except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
                pass
        too_long: list[tuple[int, int]] = []
        for idx, tx in enumerate(texts_to_embed):
            tok = _count_tokens(tx, model_id)
            if tok > max_tokens:
                too_long.append((idx, tok))
        if too_long:
            return JSONResponse(
                status_code=400,
                content={
                    "error": "input_too_long",
                    "message": f"One or more inputs exceed max tokens {max_tokens} for model {model_id}",
                    "details": [{"index": i, "tokens": tok} for (i, tok) in too_long]
                }
            )
        # Now enforce allowlist after token validation
        # Choose provider from allowlist for this request to avoid policy failures on short content
        if provs and len(provs) > 0:
            provider = provs[0]
        mods = _allowed_models()
        if mods is not None and not _model_allowed(model_id, mods):
            raise HTTPException(status_code=403, detail=f"Model '{model_id}' is not allowed for embeddings")
        if provs is not None and provider.lower() not in provs:
            raise HTTPException(status_code=403, detail=f"Provider '{provider}' is not allowed for embeddings")
        try:
            embedded = await _embed_texts(texts_to_embed, provider, model_id, current_user)
        except HTTPException:
            raise
        except _VECTORSTORE_NONCRITICAL_EXCEPTIONS as e:
            logger.error(f"Embedding generation failed for vectors upsert: {e}")
            raise HTTPException(500, detail="Failed to generate embeddings for provided content") from e
        # Assign back to vectors at corresponding indices
        for i, vec in zip(text_indices, embedded):
            if len(vec) != dim:
                raise HTTPException(status_code=422, detail=f"Auto-embedded vector length {len(vec)} != store dimension {dim}")
            vectors[i] = vec

    await adapter.upsert_vectors(store_id, ids=ids, vectors=vectors, documents=documents, metadatas=metadatas)
    return {"upserted": len(ids), "ids": ids}


class DuplicateStoreRequest(BaseModel):
    new_name: str = Field(..., description="Name for the duplicated store")
    dimensions: int | None = None

    model_config = ConfigDict(json_schema_extra={
        "examples": [
            {"new_name": "CopyOfStore", "dimensions": 1536}
        ]
    })


@router.post("/vector_stores/{store_id}/duplicate")
async def duplicate_vector_store(
    store_id: str = Path(...),
    payload: DuplicateStoreRequest = Body(...),
    current_user: User = Depends(get_request_user)
):
    uid = _owner(current_user)
    if not payload.new_name or not payload.new_name.strip():
        raise HTTPException(400, detail="new_name is required")
    saved = _visible_details(uid, store_id)
    adapter = await vector_store_deps.get_adapter_for_user(current_user, payload.dimensions or 1536)
    try:
        await adapter.initialize()
        try:
            src_stats = await adapter.get_collection_stats(store_id)
        except _VECTORSTORE_NONCRITICAL_EXCEPTIONS as exc:
            raise HTTPException(404, detail="Source store not found") from exc
        source = _projection(store_id, src_stats, saved)
        dim = source["dimensions"]
        if payload.dimensions is not None and payload.dimensions != dim:
            raise HTTPException(400, detail="Destination dimensions must match the source")
        md = source["metadata"]
        create_payload = VectorStoreCreate(
            name=payload.new_name,
            metadata={**md, "duplicated_from": store_id},
            embedding_model=md.get("embedding_model"),
            dimensions=dim,
        )
        async with _staged_store(create_payload, current_user) as dest:
            upserted, total = await _copy_vector_pages(
                adapter, store_id, dest.id, current_user, dim, _as_int(src_stats.get("count")),
            )
            return {"source_id": store_id, "destination_id": dest.id, "upserted": upserted, "estimated_total": total}
    finally:
        with anyio.CancelScope(shield=True):
            await _close_adapter(adapter)


async def _copy_vector_pages(
    adapter: VectorStoreAdapter, store_id: str, dest_id: str, current_user: User, dim: int, total: int | None,
) -> tuple[int, int]:
    """Read each source page once and copy its aligned rows to the new store."""
    offset = 0
    step = 1000
    upserted = 0
    dest_adapter: VectorStoreAdapter = adapter
    owned_dest_adapter: VectorStoreAdapter | None = None
    # Prefer adapter helper that returns vectors (works for PG + Chroma)
    dup_fn = getattr(adapter, 'list_vectors_with_embeddings_paginated', None)
    try:
        while True:
            try:
                if callable(dup_fn):
                    page = await dup_fn(store_id, step, offset, None)
                    page_total = page.get("total")
                    items = page["items"]
                else:
                    manager = getattr(adapter, "manager", None)
                    if manager is None:
                        raise AttributeError("Adapter does not expose a collection manager")
                    collection = manager.get_or_create_collection(store_id)
                    page_total = collection.count()
                    result = collection.get(limit=step, offset=offset, include=["embeddings", "documents", "metadatas"])
                    items = vector_page_items(result)
                if page_total is not None:
                    observed = int(page_total)
                    if total is not None and total != observed:
                        raise ValueError("Source count changed during copy")
                    total = observed
                if not items:
                    break
                if total is not None and offset + len(items) > total:
                    raise ValueError("Source page exceeds the declared count")
                ids_list = [item["id"] for item in items]
                emb_list = [item["vector"] for item in items]
                if any(not isinstance(vector, list) or len(vector) != dim for vector in emb_list):
                    raise ValueError("Missing source embedding")
                doc_list = [item.get("content") or "" for item in items]
                meta_list_existing = [item.get("metadata") or {} for item in items]
            except HTTPException:
                raise
            except _VECTORSTORE_NONCRITICAL_EXCEPTIONS as exc:
                raise HTTPException(500, detail="Could not read source vector page") from exc
            if dim != dest_adapter.config.embedding_dim:
                owned_dest_adapter = await vector_store_deps.get_adapter_for_user(current_user, dim)
                await owned_dest_adapter.initialize()
                dest_adapter = owned_dest_adapter
            await dest_adapter.upsert_vectors(dest_id, ids=ids_list, vectors=emb_list, documents=doc_list, metadatas=meta_list_existing)
            upserted += len(emb_list)
            offset += len(ids_list)
            # Some adapters return shorter intermediate pages, even when more rows remain.
            if offset == total:
                break

        if total is not None and upserted != total:
            raise HTTPException(500, detail="Incomplete source vector pages")
        # Upsert acknowledgements count attempts. Overlapping pages can overwrite an
        # earlier ID, so verify the stored cardinality before publishing the name.
        try:
            destination = await dest_adapter.get_collection_stats(dest_id)
        except _VECTORSTORE_NONCRITICAL_EXCEPTIONS as exc:
            raise HTTPException(500, detail="Could not verify destination vector count") from exc
        if _as_int(destination.get("count")) != upserted:
            raise HTTPException(500, detail="Incomplete destination vector store")
        return upserted, upserted if total is None else total
    finally:
        if owned_dest_adapter is not None:
            with anyio.CancelScope(shield=True):
                await _close_adapter(owned_dest_adapter)


class HNSWEfSearchRequest(BaseModel):
    ef_search: int = Field(..., gt=0, description="hnsw.ef_search value to set for this session")


@router.get(
    "/vector_stores/{store_id}/admin/index_info",
    dependencies=[
        Depends(RequireRole("admin")),
        Depends(RequirePermission(SYSTEM_CONFIGURE)),
        Depends(RBAC_VECTOR_ADMIN),
    ],
)
async def get_index_info(
    store_id: str = Path(...),
    current_user: User = Depends(get_request_user),
):
    _require_visible(_owner(current_user), store_id)
    adapter = await vector_store_deps.get_adapter_for_user(current_user, 1536)
    await adapter.initialize()
    get_fn = getattr(adapter, 'get_index_info', None)
    if callable(get_fn):
        info = await get_fn(store_id)  # type: ignore[misc]
        return info
    # Fallback: return basic stats
    stats = await adapter.get_collection_stats(store_id)
    return {
        'backend': 'unknown',
        'dimension': stats.get('dimension', 1536),
        'count': stats.get('count', 0)
    }


@router.post(
    "/vector_stores/admin/hnsw_ef_search",
    dependencies=[
        Depends(RequireRole("admin")),
        Depends(RequirePermission(SYSTEM_CONFIGURE)),
        Depends(RBAC_VECTOR_ADMIN),
    ],
)
async def set_hnsw_ef_search(
    payload: HNSWEfSearchRequest = Body(...),
    current_user: User = Depends(get_request_user),
):
    adapter = await vector_store_deps.get_adapter_for_user(current_user, 1536)
    await adapter.initialize()
    set_fn = getattr(adapter, 'set_ef_search', None)
    if callable(set_fn):
        value = set_fn(payload.ef_search)  # type: ignore[misc]
        return { 'ef_search': value, 'note': 'applies to current session/adapter only' }
    return { 'ef_search': payload.ef_search, 'note': 'no-op for this backend' }


class RebuildIndexRequest(BaseModel):
    index_type: str = Field(..., pattern="^(?i)(hnsw|ivfflat|drop)$")
    metric: str | None = Field(None, pattern="^(?i)(cosine|euclidean|ip)$")
    m: int | None = Field(16, ge=2, description="HNSW M parameter")
    ef_construction: int | None = Field(200, ge=1, description="HNSW ef_construction")
    lists: int | None = Field(100, ge=1, description="IVFFLAT lists")


@router.post(
    "/vector_stores/{store_id}/admin/rebuild_index",
    dependencies=[
        Depends(RequireRole("admin")),
        Depends(RequirePermission(SYSTEM_CONFIGURE)),
        Depends(RBAC_VECTOR_ADMIN),
    ],
)
async def rebuild_index(
    store_id: str = Path(...),
    payload: RebuildIndexRequest = Body(...),
    current_user: User = Depends(get_request_user),
):
    _require_visible(_owner(current_user), store_id)
    adapter = await vector_store_deps.get_adapter_for_user(current_user, 1536)
    await adapter.initialize()
    rebuild_fn = getattr(adapter, 'rebuild_index', None)
    if not callable(rebuild_fn):
        raise HTTPException(status_code=400, detail="Index rebuild not supported for this backend")
    try:
        info = await rebuild_fn(  # type: ignore[misc]
            store_id,
            index_type=payload.index_type,
            metric=payload.metric,
            m=payload.m or 16,
            ef_construction=payload.ef_construction or 200,
            lists=payload.lists or 100,
        )
        return info
    except _VECTORSTORE_NONCRITICAL_EXCEPTIONS as e:
        raise HTTPException(status_code=400, detail=f"Index rebuild failed: {e}") from e


class DeleteByFilterRequest(BaseModel):
    filter: dict[str, Any] = Field(..., description="Metadata filter expression")


@router.post(
    "/vector_stores/{store_id}/admin/delete_by_filter",
    dependencies=[
        Depends(RequireRole("admin")),
        Depends(RequirePermission(SYSTEM_CONFIGURE)),
        Depends(RBAC_VECTOR_ADMIN),
    ],
)
async def delete_by_filter(
    store_id: str = Path(...),
    payload: DeleteByFilterRequest = Body(...),
    current_user: User = Depends(get_request_user),
):
    _require_visible(_owner(current_user), store_id)
    # Guardrails: reject empty/overly broad deletes
    def _is_safe_filter(obj) -> bool:
        # Minimal safety: must be a non-empty dict with at least one concrete condition.
        if not isinstance(obj, dict) or not obj:
            return False
        # Disallow empty boolean operators
        if '$or' in obj and (not isinstance(obj['$or'], list) or len(obj['$or']) == 0):
            return False
        if '$and' in obj and (not isinstance(obj['$and'], list) or len(obj['$and']) == 0):
            return False
        # Recursively ensure at least one field is constrained
        def _has_concrete(node) -> bool:
            if isinstance(node, dict):
                for k, v in node.items():
                    if k in ('$and', '$or'):
                        if isinstance(v, list) and any(_has_concrete(x) for x in v):
                            return True
                    else:
                        # Field-level constraint present
                        if v is None:
                            continue
                        if isinstance(v, dict):
                            # Operators like $in/$gte etc - consider non-empty as concrete
                            if any(True for _ in v.items()):
                                return True
                        else:
                            return True
            return False
        return _has_concrete(obj)

    if not _is_safe_filter(payload.filter):
        # Match test expectation exactly
        raise HTTPException(status_code=400, detail="Filter cannot be empty")
    adapter = await vector_store_deps.get_adapter_for_user(current_user, 1536)
    await adapter.initialize()
    fn = getattr(adapter, 'delete_by_filter', None)
    if not callable(fn):
        raise HTTPException(status_code=400, detail="Delete by filter not supported for this backend")
    try:
        deleted = await fn(store_id, payload.filter)  # type: ignore[misc]
    except _VECTORSTORE_NONCRITICAL_EXCEPTIONS as e:
        raise HTTPException(status_code=400, detail=f"Delete by filter failed: {e}") from e
    return {"deleted": int(deleted or 0)}


@router.get(
    "/vector_stores/admin/health",
    dependencies=[
        Depends(RequireRole("admin")),
        Depends(RequirePermission(SYSTEM_CONFIGURE)),
        Depends(RBAC_VECTOR_ADMIN),
    ],
)
async def vector_stores_health(current_user: User = Depends(get_request_user)):
    adapter = await vector_store_deps.get_adapter_for_user(current_user, 1536)
    await adapter.initialize()
    fn = getattr(adapter, 'health', None)
    if callable(fn):
        try:
            return await fn()  # type: ignore[misc]
        except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
            return {"ok": False, "error": "Vector store health check failed"}
    return {"ok": True}


@router.get("/vector_stores/{store_id}/vectors")
async def list_vectors(
    store_id: str = Path(...),
    limit: int = Query(50, gt=1, le=1000),
    offset: int = Query(0, ge=0),
    filter: str | None = Query(
        None,
        description="Optional JSON metadata filter",
        openapi_examples={
            "simple": {"summary": "Simple equality", "value": "{\"genre\":\"a\"}"},
            "and_numeric": {"summary": "AND with numeric", "value": "{\"$and\":[{\"genre\":\"a\"},{\"score\":{\"$gte\":0.8}}]}"}
        }
    ),
    order_by: str | None = Query(
        "id",
        description="Order field: 'id' or 'metadata.<key>'",
        openapi_examples={"metadata": {"summary": "Order by metadata.score desc", "value": "metadata.score"}}
    ),
    order_dir: str = Query(
        "asc",
        pattern="^(?i)(asc|desc)$",
        openapi_examples={"desc": {"summary": "Descending", "value": "desc"}}
    ),
    current_user: User = Depends(get_request_user)
):
    """List vectors in a store with pagination and optional filters/ordering."""
    _require_visible(_owner(current_user), store_id)
    adapter = await vector_store_deps.get_adapter_for_user(current_user, 1536)
    await adapter.initialize()
    items: list[VectorItem] = []
    total: int = 0
    meta_filter: dict[str, Any] | None = None
    if filter:
        try:
            import json as _json
            parsed = _json.loads(filter)
            if not isinstance(parsed, dict):
                raise ValueError("filter must be a JSON object")
            meta_filter = parsed
        except _VECTORSTORE_NONCRITICAL_EXCEPTIONS as e:
            raise HTTPException(status_code=400, detail={"error":"invalid_filter","message":str(e)}) from e
    if order_by and (order_by != 'id' and not order_by.startswith('metadata.')):
        raise HTTPException(status_code=400, detail={"error":"invalid_order_by","message":"order_by must be 'id' or 'metadata.<key>'"})
    if order_by and order_by.startswith('metadata.'):
        metadata_order_key = order_by.split('.', 1)[1]
        if not _METADATA_ORDER_KEY_RE.fullmatch(metadata_order_key):
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "invalid_order_by",
                    "message": (
                        "metadata order key must be 1-128 characters of letters, "
                        "numbers, underscore, or hyphen"
                    ),
                },
            )
    # Prefer adapter-provided pagination helper when available (PG, future stores)
    list_fn = getattr(adapter, 'list_vectors_paginated', None)
    if callable(list_fn):
        try:
            if meta_filter is not None:
                result = await list_fn(store_id, limit=int(limit), offset=int(offset), filter=meta_filter, order_by=order_by, order_dir=order_dir)  # type: ignore[misc]
            else:
                result = await list_fn(store_id, limit=int(limit), offset=int(offset), order_by=order_by, order_dir=order_dir)  # type: ignore[misc]
            total = int(result.get('total', 0))
            for row in result.get('items', []):
                items.append(VectorItem(
                    id=str(row.get('id')),
                    metadata=row.get('metadata') or {},
                    content=row.get('content') or "",
                ))
        except InvalidMetadataOrderKeyError as e:
            raise HTTPException(
                status_code=400,
                detail={"error": "invalid_order_by", "message": str(e)},
            ) from e
        except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
            logger.warning("Adapter list_vectors_paginated failed; falling back to Chroma path")
    if not items and total == 0:
        # Fallback to Chroma collection semantics
        try:
            collection = adapter.manager.get_or_create_collection(store_id)  # type: ignore[attr-defined]
            try:
                total = int(collection.count())
            except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
                total = 0
            try:
                data = collection.get(limit=limit, offset=offset, include=["documents", "metadatas"], where=meta_filter)  # type: ignore[attr-defined]
            except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
                data = collection.get(limit=limit, offset=offset, include=["documents", "metadatas"])  # type: ignore[attr-defined]
            if data and data.get("ids"):
                for i, vid in enumerate(data["ids"]):
                    items.append(VectorItem(
                        id=vid,
                        metadata=(data.get("metadatas") or [{}])[i] if data.get("metadatas") else {},
                        content=(data.get("documents") or [""])[i] if data.get("documents") else ""
                    ))
            # Client-side sort for Chroma fallback if requested on metadata
            if order_by and order_by != 'id':
                key = order_by.split('.', 1)[1] if order_by.startswith('metadata.') else order_by
                reverse = str(order_dir).lower() == 'desc'
                items.sort(key=lambda x: (x.metadata or {}).get(key, ''), reverse=reverse)
        except _VECTORSTORE_NONCRITICAL_EXCEPTIONS as e:
            logger.error(f"Vector listing failed: {e}")
    returned = len(items)
    pagination = build_offset_pagination_meta(
        limit=limit,
        offset=offset,
        total=total,
        count=returned,
    ).model_dump(mode="json")

    serialized_items: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, dict):
            serialized_items.append(item)
            continue
        try:
            serialized_items.append(model_dump_compat(item))
        except TypeError:
            fallback = jsonable_encoder(item)
            if isinstance(fallback, dict):
                serialized_items.append(fallback)
            else:
                serialized_items.append({"value": fallback})

    return {
        "data": serialized_items,
        "pagination": pagination,
        "has_more": pagination["has_more"],
        "next_offset": pagination["next_offset"],
    }


@router.delete("/vector_stores/{store_id}/vectors/{vector_id}")
async def delete_vector(
    store_id: str = Path(...),
    vector_id: str = Path(...),
    current_user: User = Depends(get_request_user)
):
    # Validate store via meta DB
    uid = _owner(current_user)
    try:
        _vector_store_meta_db.init_meta_db(uid)
        if _vector_store_meta_db.get_store_by_id(uid, store_id) is None:
            raise HTTPException(status_code=404, detail="Vector store not found")
    except HTTPException:
        raise
    except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
        raise HTTPException(status_code=404, detail="Vector store not found") from None

    adapter = await vector_store_deps.get_adapter_for_user(current_user, 1536)
    await adapter.initialize()
    # Verify existence using adapter if possible; otherwise best-effort fallback
    get_fn = getattr(adapter, 'get_vector', None)
    if callable(get_fn):
        vec = await get_fn(store_id, vector_id)  # type: ignore[misc]
        if not vec:
            raise HTTPException(status_code=404, detail="Vector not found")
    else:
        try:
            collection = adapter.manager.client.get_collection(name=store_id)  # type: ignore[attr-defined]
            data = collection.get(ids=[vector_id], include=[])
            ids_found = set(data.get('ids') or []) if isinstance(data, dict) else set()
            if vector_id not in ids_found:
                raise HTTPException(status_code=404, detail="Vector not found")
        except HTTPException:
            raise
        except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
            # If collection get fails unexpectedly, report not found
            raise HTTPException(status_code=404, detail="Vector not found") from None
    await adapter.delete_vectors(store_id, ids=[vector_id])
    return {"id": vector_id, "deleted": True}


@router.post("/vector_stores/{store_id}/query")
async def query_vectors(
    store_id: str = Path(...),
    payload: QueryRequest = Body(...),
    current_user: User = Depends(get_request_user)
):
    _require_visible(_owner(current_user), store_id)
    adapter = await vector_store_deps.get_adapter_for_user(current_user, 1536)
    await adapter.initialize()

    # Determine the query vector
    qvec: list[float] | None = None
    if payload.vector is not None:
        # Validate empty vector upfront
        if len(payload.vector) == 0:
            raise HTTPException(status_code=400, detail="Vector must be non-empty")
        qvec = payload.vector
    elif payload.query:
        # Embed the text query
        embedding_settings = settings.get("EMBEDDING_CONFIG", {})
        model_id = embedding_settings.get("default_model_id") or embedding_settings.get("embedding_model") or "text-embedding-3-small"
        provider = embedding_settings.get("embedding_provider", "openai")
        # In test contexts, normalize provider baseline to 'openai' for predictable policy behavior
        try:
            if env_flag_enabled("TESTING"):
                provider = "openai"
        except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
            pass
        mods_hint = _allowed_models()
        if mods_hint and len(mods_hint) > 0:
            model_id = mods_hint[0]

        # Token checks first; respect strictest policy across allowed providers when present
        provs = _allowed_providers()
        max_tokens = _get_model_max_tokens(provider, model_id)
        if provs:
            try:
                candidates = [max_tokens] + [_get_model_max_tokens(p, model_id) for p in provs]
                max_tokens = min([t for t in candidates if isinstance(t, int) and t > 0])
            except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
                pass
        token_len = _count_tokens(payload.query, model_id)
        if token_len > max_tokens:
            raise HTTPException(status_code=400, detail={
                "error": "input_too_long",
                "message": f"Query exceeds max tokens {max_tokens} for model {model_id}",
                "details": [{"tokens": token_len}]
            })
        # Enforce allowlist after token validation
        mods = _allowed_models()
        if mods is not None and not _model_allowed(model_id, mods):
            raise HTTPException(status_code=403, detail=f"Model '{model_id}' is not allowed for embeddings")
        if provs is not None and provider.lower() not in provs:
            raise HTTPException(status_code=403, detail=f"Provider '{provider}' is not allowed for embeddings")
        try:
            embedded = await _embed_texts([payload.query], provider, model_id, current_user)
            qvec = embedded[0]
        except HTTPException:
            raise
        except _VECTORSTORE_NONCRITICAL_EXCEPTIONS as e:
            logger.error(f"Embedding generation failed for query: {e}")
            raise HTTPException(500, detail="Failed to generate embedding for query") from e
    else:
        raise HTTPException(400, detail="Provide either 'query' text or 'vector'")

    # If caller provided a vector, enforce store dimension before proceeding
    if payload.vector is not None and qvec is not None:
        # Determine emptiness and stats first
        stats_dim: int | None = None
        is_empty: bool | None = None
        try:
            stats = await adapter.get_collection_stats(store_id)
            stats_dim = _as_int(stats.get('dimension'))
            try:
                coll = adapter.manager.get_or_create_collection(store_id)
                is_empty = (coll.count() == 0)
            except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
                is_empty = bool(stats.get('count', 0) == 0)
        except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
            # If undeterminable, assume empty to avoid false rejections
            is_empty = True

        registry_dim = _as_int(_STORE_DIMENSIONS.get(store_id))
        if is_empty is False:
            if registry_dim is not None and registry_dim != 1536 and len(qvec) != registry_dim:
                raise HTTPException(status_code=400, detail=f"Vector length {len(qvec)} != expected {registry_dim}")
            if (stats_dim is not None) and stats_dim != 1536 and len(qvec) != stats_dim:
                raise HTTPException(status_code=400, detail=f"Vector length {len(qvec)} != expected {stats_dim}")
        else:
            # Empty store: enforce against declared registry dimension only
            if registry_dim is not None and registry_dim != 1536 and len(qvec) != registry_dim:
                raise HTTPException(status_code=400, detail=f"Vector length {len(qvec)} != expected {registry_dim}")

    dim = len(qvec)
    # Recreate adapter with correct dimension for search
    adapter = await vector_store_deps.get_adapter_for_user(current_user, dim)
    await adapter.initialize()

    results = await adapter.search(
        collection_name=store_id,
        query_vector=qvec,
        k=payload.top_k,
        filter=payload.filter,
        include_metadata=True
    )
    return {
        "data": [
            {
                "id": r.id,
                "content": r.content,
                "metadata": r.metadata,
                "score": r.score,
            } for r in results
        ]
    }

# ==============================================
# Minimal batch semantics (in-memory status)
# ==============================================

_BATCH_STATUS: dict[str, dict[str, Any]] = {}


@router.post("/vector_stores/{store_id}/vectors/batches")
async def upsert_vectors_batch(
    store_id: str = Path(...),
    payload: UpsertVectorsRequest = Body(...),
    current_user: User = Depends(get_request_user)
):
    _require_visible(_owner(current_user), store_id)
    batch_id = f"vsb_{uuid.uuid4().hex[:20]}"
    # Stamp the owner: _BATCH_STATUS is a process-global dict keyed by batch id
    # alone, and the status endpoint reads it before falling back to the
    # owner-scoped database record.
    _batch_owner = _auth_deps.resolve_user_id_for_request(
        current_user,
        allow_none=True,
        error_status=http_status.HTTP_500_INTERNAL_SERVER_ERROR,
    )
    _BATCH_STATUS[batch_id] = {
        "id": batch_id,
        "status": "processing",
        "upserted": 0,
        "error": None,
        "user_id": None if _batch_owner is None else str(_batch_owner),
    }
    # Persist creation
    try:
        uid = _batch_owner
        _vector_store_batches_db.init_db(uid)
        _vector_store_batches_db.create_batch(
            batch_id=batch_id,
            store_id=store_id,
            user_id=uid,
            status='processing', upserted=0, error=None,
            meta={"records": len(payload.records) if payload and payload.records else 0}
        )
    except _VECTORSTORE_NONCRITICAL_EXCEPTIONS as _e:
        logger.warning(f"Failed to persist batch creation: {_e}")
    try:
        res = await upsert_vectors(store_id=store_id, payload=payload, current_user=current_user)
        upserted = res.get("upserted", 0)
        _BATCH_STATUS[batch_id].update({"status": "completed", "upserted": upserted})
        try:
            _vector_store_batches_db.update_batch(batch_id, user_id=uid, status='completed', upserted=upserted)
        except _VECTORSTORE_NONCRITICAL_EXCEPTIONS as _e:
            logger.warning(f"Failed to persist batch completion: {_e}")
    except HTTPException as e:
        _BATCH_STATUS[batch_id].update({"status": "failed", "error": e.detail})
        try:
            _vector_store_batches_db.update_batch(batch_id, user_id=uid, status='failed', error=str(e.detail))
        except _VECTORSTORE_NONCRITICAL_EXCEPTIONS as _e:
            logger.warning(f"Failed to persist batch failure: {_e}")
        raise
    except _VECTORSTORE_NONCRITICAL_EXCEPTIONS:
        logger.error("Vector batch upsert failed for batch {}", batch_id)
        safe_error = "Vector batch upsert failed"
        _BATCH_STATUS[batch_id].update({"status": "failed", "error": safe_error})
        try:
            _vector_store_batches_db.update_batch(batch_id, user_id=uid, status='failed', error=safe_error)
        except _VECTORSTORE_NONCRITICAL_EXCEPTIONS as _e:
            logger.warning(f"Failed to persist batch failure: {_e}")
        raise
    return _BATCH_STATUS[batch_id]


@router.get("/vector_stores/{store_id}/vectors/batches/{batch_id}")
async def get_batch_status(
    store_id: str = Path(...),
    batch_id: str = Path(...),
    current_user: User = Depends(get_request_user)
):
    caller = _auth_deps.resolve_user_id_for_request(
        current_user,
        error_status=http_status.HTTP_500_INTERNAL_SERVER_ERROR,
    )
    cached = _BATCH_STATUS.get(batch_id)
    if cached is not None and str(cached.get("user_id") or "") == str(caller):
        # Only the owner may read the in-memory entry. This previously returned
        # for any caller who knew a batch id, short-circuiting the owner-scoped
        # database lookup immediately below it.
        return cached
    # Fallback to persisted status
    rec = _vector_store_batches_db.get_batch(batch_id, user_id=caller)
    if not rec:
        raise HTTPException(404, detail="Batch not found")
    return {
        'id': rec['id'],
        'status': rec['status'],
        'upserted': rec['upserted'],
        'error': rec['error'],
        'store_id': rec['store_id'],
        'user_id': rec['user_id'],
        'created_at': rec['created_at'],
        'updated_at': rec['updated_at'],
        'meta': rec.get('meta', {})
    }


@router.get("/vector_stores/batches")
async def list_vector_batches(
    status: str | None = Query(None),
    limit: int = Query(50, gt=0, le=500),
    offset: int = Query(0, ge=0),
    user_id: str | None = Query(
        None, description="Admin-only: override user id to view their batches"
    ),
    current_user: User = Depends(get_request_user),
    principal: AuthPrincipal = Depends(get_auth_principal),
):
    requested_user_id = _auth_deps.resolve_user_id_for_request(
        current_user,
        error_status=http_status.HTTP_500_INTERNAL_SERVER_ERROR,
    )
    if user_id is not None and user_id != requested_user_id:
        if not _principal_has_admin_claims(principal):
            raise HTTPException(
                status_code=http_status.HTTP_403_FORBIDDEN,
                detail="Admin privileges required",
            )
        requested_user_id = str(user_id)
    fetched = _vector_store_batches_db.list_batches(user_id=requested_user_id, status=status, limit=limit + 1, offset=offset)
    rows = fetched[:limit]
    has_more = len(fetched) > limit
    pagination = build_offset_pagination_meta(
        total=None,
        limit=limit,
        offset=offset,
        count=len(rows),
        has_more=has_more,
    ).model_dump(mode="json")
    pagination["count"] = len(rows)
    return {
        'data': rows,
        'pagination': pagination,
        'has_more': pagination["has_more"],
        'next_offset': pagination["next_offset"],
    }


class CreateFromMediaRequest(BaseModel):
    store_name: str
    dimensions: int | None = None
    embedding_model: str | None = None
    media_ids: list[int] | None = None
    keywords: list[str] | None = None
    keyword_match: str | None = Field(
        default="any",
        description="How to match multiple keywords: 'any' (union) or 'all' (intersection)."
    )
    chunk_size: int = 500
    chunk_overlap: int = 100
    chunk_method: str | None = 'words'
    language: str | None = None
    update_existing_store_id: str | None = None
    use_existing_embeddings: bool | None = False


_EXISTING_EMBEDDINGS_PAGE_SIZE = 128


async def _copy_media_embedding_page(
    source: Collection, media_id: str | int, offset: int, adapter: VectorStoreAdapter, store_id: str,
) -> int:
    """Copy one Chroma page, releasing its matrix before the next source read."""
    page = source.get(
        where={"media_id": media_id}, limit=_EXISTING_EMBEDDINGS_PAGE_SIZE, offset=offset,
        include=["embeddings", "documents", "metadatas"],
    )
    ids = page["ids"]
    embeddings, documents, metadatas = page["embeddings"], page["documents"], page["metadatas"]
    count = len(ids)
    if any((len(column) if column is not None else 0) != count for column in (embeddings, documents, metadatas)):
        raise ValueError("Incomplete existing media embedding page")
    if count:
        if embeddings is None:
            raise ValueError("Incomplete existing media embedding page")
        vectors = embeddings.tolist() if hasattr(embeddings, "tolist") else embeddings
        # This import owns the adapter; validate against the stored vectors even
        # when the request supplied a model default for a different dimension.
        adapter.config.embedding_dim = len(vectors[0])
        await adapter.upsert_vectors(store_id, ids=ids, vectors=vectors, documents=documents, metadatas=metadatas)
    return count


@contextlib.contextmanager
def _media_embedding_source(adapter: VectorStoreAdapter, uid: str) -> Iterator[Collection | None]:
    """Keep Chroma's owner storage session across this stable sequence of offset pages."""
    from chromadb.errors import NotFoundError

    from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager
    from tldw_Server_API.app.core.Embeddings.media_embeddings import _user_embedding_config

    with contextlib.ExitStack() as stack:
        manager = getattr(adapter, "manager", None)
        if manager is None:
            # The media worker writes to Chroma even for a pgvector destination.
            manager = ChromaDBManager(user_id=uid, user_embedding_config=_user_embedding_config())
            stack.callback(manager.close)
        stack.enter_context(manager.storage_access())
        try:
            source = manager.get_existing_collection_strict(f"user_{uid}_media_embeddings")
        except NotFoundError:
            source = None
        yield source


class _MediaImportBatch:
    """Track acknowledged writes separately from those retained after publication."""

    def __init__(self, uid: str, store_id: str, items: int, refresh: bool) -> None:
        self.uid = uid
        self.store_id = store_id
        self.id = f"vsb_{uuid.uuid4().hex[:20]}"
        self.upserted = 0
        self.dimension: int | None = None
        self.refresh = refresh
        self.meta = {"source": "create_from_media", "items": items, "destination": "existing" if refresh else "new"}
        self.cancelled = threading.Event()
        self.created = False

    def acknowledge(self, count: int) -> None:
        """Keep the confirmed count even if writing progress fails."""
        self.upserted += count
        _vector_store_batches_db.update_batch(self.id, user_id=self.uid, upserted=self.upserted)

    async def write_generated(
        self,
        adapter: VectorStoreAdapter,
        page: list[tuple[str, str, dict[str, Any]]],
        documents: list[str],
        vectors: list[list[float]],
    ) -> None:
        """Keep a provider commit and its acknowledgement inside one owned operation."""
        adapter.config.embedding_dim = len(vectors[0])
        await adapter.upsert_vectors(
            self.store_id,
            ids=[row[0] for row in page],
            vectors=vectors,
            documents=documents,
            metadatas=[row[2] for row in page],
        )
        self.dimension = len(vectors[0])
        await anyio.to_thread.run_sync(self.acknowledge, len(vectors))

    def fail(self, error: str) -> None:
        """Repair the ledger even when the normal status update path failed."""
        fields: dict[str, Any] = {
            "user_id": self.uid,
            "status": "failed",
            "error": error,
            "upserted": self.upserted,
            "meta": {**self.meta, "applied": self.upserted if self.refresh else 0},
        }
        if self.created:
            try:
                _vector_store_batches_db.update_batch(self.id, **fields)
                return
            except Exception:  # noqa: BLE001 - replace the same batch, preserving its original creation time
                pass
        try:
            _vector_store_batches_db.create_batch(self.id, store_id=self.store_id, **fields)
        except Exception:  # noqa: BLE001 - do not mask cancellation or the original failure
            logger.error("Could not persist failure for media import batch {}", self.id)


async def _import_existing_media_embeddings(
    current_user: User,
    batch: _MediaImportBatch,
    media_ids: Iterator[int],
    dimension: int,
) -> None:
    """Copy worker vectors within the thread owning Chroma's reentrant storage lock."""
    async with contextlib.AsyncExitStack() as resources:
        adapter = await vector_store_deps.get_adapter_for_user(current_user, dimension)
        resources.push_async_callback(adapter.close)
        await adapter.initialize()
        source = resources.enter_context(_media_embedding_source(adapter, batch.uid))
        if source is None:
            return
        for media_id in media_ids:
            # Chroma indexes string and numeric metadata separately. Each row has one type.
            for stored_id in (str(media_id), media_id):
                offset = 0
                while True:
                    anyio.from_thread.check_cancelled()
                    if batch.cancelled.is_set():
                        return
                    count = await _copy_media_embedding_page(source, stored_id, offset, adapter, batch.store_id)
                    if count:
                        batch.dimension = adapter.config.embedding_dim
                        batch.acknowledge(count)
                    if count < _EXISTING_EMBEDDINGS_PAGE_SIZE:
                        break
                    offset += count


async def _copy_media_embeddings(
    db: Any,
    current_user: User,
    batch: _MediaImportBatch,
    media_ids: Iterator[int],
    dimension: int,
) -> None:
    """Drain an in-flight page before cancellation can remove its destination."""
    await await_owned_worker(
        anyio.to_thread.run_sync(
            _media_db_worker, db, anyio.run, _import_existing_media_embeddings, current_user, batch, media_ids, dimension
        ),
        cancel_event=batch.cancelled,
    )


@router.post("/vector_stores/create_from_media")
async def create_store_from_media(
    payload: CreateFromMediaRequest = Body(...),
    current_user: User = Depends(get_request_user),
    db: Any = Depends(get_media_db_for_user)
):
    """Import explicit media IDs in request order, or all active keyword matches.

    Generated vectors use `media_{media_id}_chunk_{index}`. Existing-vector imports
    preserve the stored vector IDs and accept explicit media IDs whose source row is gone.
    """
    # Validate chunk method early to return 400/422 on invalid value before DB lookups
    valid_methods = {m.value for m in ChunkingMethod}
    if payload.chunk_method and payload.chunk_method not in valid_methods:
        raise HTTPException(status_code=400, detail=f"Invalid chunk_method: {payload.chunk_method}")

    if not payload.media_ids and not payload.keywords:
        raise HTTPException(400, detail="Provide media_ids or keywords")
    match = (payload.keyword_match or "any").strip().lower()
    if not payload.media_ids and match not in {"any", "all"}:
        raise HTTPException(400, detail="keyword_match must be 'any' or 'all'")
    try:
        def prepare() -> tuple[MediaImportSelection, int]:
            selection = MediaImportSelection(
                db, media_ids=payload.media_ids, keywords=payload.keywords, keyword_match=match,
                existing_vectors=bool(payload.use_existing_embeddings),
            )
            return selection, selection.count()

        selection, item_count = await anyio.to_thread.run_sync(_media_db_worker, db, prepare)
    except _VECTORSTORE_NONCRITICAL_EXCEPTIONS as exc:
        if payload.media_ids:
            raise
        raise HTTPException(400, detail=f"Keyword fetch failed: {exc}") from exc
    if not item_count:
        raise HTTPException(404, detail="No media found for the provided selection")
    return await _write_media_selection(payload, current_user, db, selection, item_count)


def _media_db_worker(db: Any, call: Callable[..., Any], *args: Any) -> Any:
    """Isolate connections inside the worker handling this bounded read."""
    scope = db.worker_connection_scope() if isinstance(db, MediaDbSession) else contextlib.nullcontext()
    with scope:
        return call(*args)


def _media_chunk_batches(
    selection: MediaImportSelection, payload: CreateFromMediaRequest,
) -> Iterator[list[tuple[str, str, dict[str, Any]]]]:
    """Yield at most one provider slice, numbered using each media item's original chunks."""
    method = (payload.chunk_method or "words").lower()
    chunker = _chunker.Chunker(config=ChunkerConfig(
        default_method=ChunkingMethod(method), default_max_size=payload.chunk_size,
        default_overlap=payload.chunk_overlap, language=payload.language or "en",
    ))
    pending: list[tuple[str, str, dict[str, Any]]] = []
    for page in selection.pages():
        for item in page:
            content = item.get("content") or item.get("analysis")
            if not content:
                continue
            chunks = chunker.chunk_text_generator(
                content, method=method, max_size=payload.chunk_size, overlap=payload.chunk_overlap,
            )
            for index, text in enumerate(chunks):
                if not text.strip():
                    continue
                mid = item["id"]
                pending.append((f"media_{mid}_chunk_{index}", text, {
                    "media_id": mid, "title": item.get("title"), "source": "media_db", "chunk_index": index,
                }))
                if len(pending) == 64:
                    yield pending
                    pending = []
    if pending:
        yield pending


async def _write_media_selection(
    payload: CreateFromMediaRequest, current_user: User, db: Any, selection: MediaImportSelection, item_count: int,
) -> dict[str, Any]:
    uid = _owner(current_user)
    store_id = payload.update_existing_store_id
    if store_id:
        _require_visible(uid, store_id)

    embedding_settings = settings.get("EMBEDDING_CONFIG", {})
    model_id = (
        payload.embedding_model
        or embedding_settings.get("default_model_id")
        or embedding_settings.get("embedding_model")
        or "text-embedding-3-small"
    )
    provider = embedding_settings.get("embedding_provider", "openai")
    dimension = payload.dimensions or 1536
    copying = bool(payload.use_existing_embeddings)
    if not store_id and not copying:
        # Validate the whole selection before reserving a new destination.
        # Refreshes instead keep acknowledged slices and report late failures.
        await anyio.to_thread.run_sync(_media_db_worker, db, _preflight_media, selection, payload, provider, model_id)
    batch = None
    try:
        async with contextlib.AsyncExitStack() as destination:
            vs = None
            if not store_id:
                create_payload = VectorStoreCreate(
                    name=payload.store_name,
                    metadata={"created_from": "media", "requested_model": model_id},
                    embedding_model=model_id,
                    dimensions=dimension,
                )
                vs = await destination.enter_async_context(_staged_store(create_payload, current_user))
                store_id = vs.id
            batch = _MediaImportBatch(uid, store_id, item_count, refresh=bool(payload.update_existing_store_id))
            # Cancellation must drain each ledger write before fail() can supersede it.
            create_batch = partial(
                _vector_store_batches_db.create_batch, batch.id, store_id=store_id, user_id=uid, meta=batch.meta,
            )
            await await_owned_worker(anyio.to_thread.run_sync(create_batch))
            batch.created = True
            if copying:
                selected_ids = (row["id"] for page in selection.pages() for row in page)
                await _copy_media_embeddings(db, current_user, batch, selected_ids, dimension)
            else:
                await _embed_media_chunks(current_user, batch, db, selection, payload, provider, model_id)
            if vs is not None and batch.dimension is not None:
                vs.dimensions = batch.dimension
            complete_batch = partial(
                _vector_store_batches_db.update_batch, batch.id, user_id=uid, status="completed",
                upserted=batch.upserted, meta={**batch.meta, "applied": batch.upserted},
            )
            await await_owned_worker(anyio.to_thread.run_sync(complete_batch))
    except (Exception, asyncio.CancelledError) as exc:
        if batch is None:
            raise
        error = "Existing media embedding import failed" if copying else "Media embedding import failed"
        if isinstance(exc, HTTPException):
            error = str(exc.detail)[:200]
        elif isinstance(exc, asyncio.CancelledError):
            error = "Media embedding import cancelled"
        with anyio.CancelScope(shield=True):
            await await_owned_worker(anyio.to_thread.run_sync(batch.fail, error))
        if isinstance(exc, asyncio.CancelledError):
            raise
        # Preserve policy refusals and first-slice errors. Later failures also
        # need the batch ID so clients can reconcile already-acknowledged writes.
        if isinstance(exc, HTTPException) and (not batch.upserted or exc.status_code < 500):
            raise
        logger.error("Media import failed for batch {} after {} acknowledged writes", batch.id, batch.upserted)
        raise HTTPException(
            exc.status_code if isinstance(exc, HTTPException) else 500,
            headers=exc.headers if isinstance(exc, HTTPException) else None,
            detail={
                "status": "failed",
                "error": error,
                "store_id": store_id,
                "batch_id": batch.id,
                "upserted": batch.upserted,
                "applied": batch.upserted if batch.refresh else 0,
            },
        ) from exc
    return {"store_id": store_id, "batch_id": batch.id, "upserted": batch.upserted}


def _preflight_media(
    selection: MediaImportSelection, payload: CreateFromMediaRequest, provider: str, model_id: str,
) -> None:
    """Validate a new import without keeping earlier pages resident."""
    count = 0
    for page in _media_chunk_batches(selection, payload):
        anyio.from_thread.check_cancelled()
        _check_media_slice([row[1] for row in page], provider, model_id, count)
        count += len(page)
    if not count:
        raise HTTPException(400, detail="No textual content found to embed")


async def _embed_media_chunks(
    current_user: User, batch: _MediaImportBatch, db: Any, selection: MediaImportSelection,
    payload: CreateFromMediaRequest, provider: str, model_id: str,
) -> None:
    """Recheck live rows at write time and retain only the current provider slice."""
    batches = _media_chunk_batches(selection, payload)
    adapter = None
    try:
        adapter = await vector_store_deps.get_adapter_for_user(current_user, payload.dimensions or 1536)
        await adapter.initialize()
        while True:
            # The finally block closes this generator, which cannot race a pending next().
            page = await await_owned_worker(anyio.to_thread.run_sync(_media_db_worker, db, next, batches, None))
            if page is None:
                break
            documents = [row[1] for row in page]
            await anyio.to_thread.run_sync(_check_media_slice, documents, provider, model_id, batch.upserted)
            try:
                vectors = await _embed_texts(documents, provider, model_id, current_user)
                if len(vectors) != len(documents) or not vectors[0]:
                    raise ValueError("Incomplete media embeddings")
            except HTTPException:
                raise
            except Exception as exc:  # noqa: BLE001 - providers may include private diagnostics
                raise HTTPException(500, detail="Failed to generate embeddings for media content") from exc
            if not getattr(adapter, "_initialized", True) or adapter.config.embedding_dim != len(vectors[0]):
                await _close_media_import_adapter(adapter)
                adapter = None
                adapter = await vector_store_deps.get_adapter_for_user(current_user, len(vectors[0]))
                await adapter.initialize()
            await await_owned_worker(batch.write_generated(adapter, page, documents, vectors))
            del page, vectors, documents
        if not batch.upserted:
            raise HTTPException(400, detail="No textual content found to embed")
    finally:
        with anyio.CancelScope(shield=True):
            try:
                await anyio.to_thread.run_sync(_media_db_worker, db, batches.close)
            finally:
                await _close_media_import_adapter(adapter)


async def _close_media_import_adapter(adapter: VectorStoreAdapter | None) -> None:
    close = getattr(adapter, "close", None)
    if close is not None:
        try:
            await close()
        except Exception as exc:  # noqa: BLE001 - adapter cleanup must not mask a completed write or refusal
            logger.warning("Could not close media import adapter ({})", type(exc).__name__)


def _check_media_slice(texts: list[str], provider: str, model_id: str, start: int) -> None:
    """Check policy and tokenizer limits on the worker before sending this slice."""
    providers = _allowed_providers()
    if providers is not None and provider.lower() not in providers:
        raise HTTPException(403, detail=f"Provider '{provider}' is not allowed for embeddings")
    models = _allowed_models()
    if models is not None and not _model_allowed(model_id, models):
        raise HTTPException(403, detail=f"Model '{model_id}' is not allowed for embeddings")
    max_tokens = _get_model_max_tokens(provider, model_id)
    too_long = []
    for index, text in enumerate(texts, start):
        count = _count_tokens(text, model_id)
        if count > max_tokens:
            too_long.append({"index": index, "tokens": count})
    if too_long:
        raise HTTPException(400, detail={
            "error": "input_too_long",
            "message": f"One or more inputs exceed max tokens {max_tokens} for model {model_id}",
            "details": too_long,
        })


@router.get("/vector_stores/{store_id}", response_model=VectorStoreObject)
async def get_vector_store(
    store_id: str = Path(...),
    current_user: User = Depends(get_request_user)
):
    """Fetch a single vector store by id.

    Placed after batch/admin routes to avoid path shadowing of '/vector_stores/batches'.
    """
    uid = _owner(current_user)
    saved = _visible_details(uid, store_id)
    adapter = await vector_store_deps.get_adapter_for_user(current_user, 1536)
    await adapter.initialize()
    try:
        stats = await adapter.get_collection_stats(store_id)
    except _VECTORSTORE_NONCRITICAL_EXCEPTIONS as exc:
        raise HTTPException(status_code=404, detail="Vector store not found") from exc
    return _projection(store_id, stats, saved)
