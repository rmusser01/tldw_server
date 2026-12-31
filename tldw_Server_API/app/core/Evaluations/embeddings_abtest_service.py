from __future__ import annotations

import asyncio
import contextlib
import functools
import hashlib
import json
import math
import os
import sys
import time
import uuid
from collections import Counter
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass
from itertools import batched, combinations, groupby
from operator import itemgetter
from sqlite3 import Error as SQLiteError
from typing import Any, get_args

import numpy as np
from fastapi import HTTPException
from loguru import logger

from tldw_Server_API.app.core.Chunking import Chunker, ChunkerConfig
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths, get_user_media_db_path
from tldw_Server_API.app.core.DB_Management.embeddings_abtest_schemas import (
    ABTestArm,
    EmbeddingsABTestConfig,
    SignificanceMetric,
)
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import ABTestCleanupResult, EvaluationsDatabase
from tldw_Server_API.app.core.DB_Management.jobs_exception_policy import _PG_ERRORS
from tldw_Server_API.app.core.DB_Management.media_db.runtime.validation import MediaDbLike, MediaDbReadLike
from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager
from tldw_Server_API.app.core.Evaluations.embeddings_abtest_corpus import (
    CorpusSnapshot,
    matches_evidence,
)
from tldw_Server_API.app.core.Evaluations.embeddings_abtest_corpus import (
    collection_hash as _compute_collection_hash,
)
from tldw_Server_API.app.core.Evaluations.embeddings_abtest_corpus import (
    load_snapshot as _load_snapshot,
)
from tldw_Server_API.app.core.Evaluations.embeddings_abtest_jobs import (
    ABTEST_JOBS_CLEANUP_TYPE,
    ABTEST_JOBS_DOMAIN,
    abtest_jobs_idempotency_key,
    abtest_jobs_manager,
    abtest_jobs_queue,
)
from tldw_Server_API.app.core.Evaluations.embeddings_abtest_metrics import (
    record_abtest_arm_build,
    record_abtest_run,
)
from tldw_Server_API.app.core.Evaluations.metrics_retrieval import (
    hit_at_k,
    mrr,
    ndcg,
    recall_at_k,
    resolve_hybrid_alpha,
)
from tldw_Server_API.app.core.RAG.rag_service.advanced_reranking import RerankingStrategy
from tldw_Server_API.app.core.testing import env_flag_enabled

_ABTEST_NONCRITICAL_EXCEPTIONS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    RuntimeError,
    AttributeError,
    ConnectionError,
    TimeoutError,
    json.JSONDecodeError,
)
_ABTEST_CLEANUP_EXCEPTIONS: tuple[type[BaseException], ...] = (
    *_ABTEST_NONCRITICAL_EXCEPTIONS,
    SQLiteError,
    DatabaseError,
    *_PG_ERRORS,
)


class EmbeddingsABTestRunError(RuntimeError):
    def __init__(self, message: str, *, retryable: bool = True, backoff_seconds: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        if backoff_seconds is not None:
            self.backoff_seconds = backoff_seconds


class EmbeddingsABTestPolicyError(EmbeddingsABTestRunError):
    def __init__(
        self,
        message: str,
        *,
        policy_type: str,
        status_code: int,
        details: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message, retryable=False)
        self.policy_type = policy_type
        self.status_code = status_code
        self.details = details or {}


def _raise_if_embeddings_refusal(exc: HTTPException) -> None:
    """Fail the run once with the refusal's code: a retry cannot change admin policy or the configuration.

    An unreadable override store is the exception: that run is retried, as every queued embeddings job retries it.
    """
    from tldw_Server_API.app.core.Embeddings.provider_runtime import is_embeddings_refusal

    if not is_embeddings_refusal(exc):
        return
    detail = exc.detail if isinstance(exc.detail, dict) else {"message": str(exc.detail)}
    code = str(detail.get("error_code") or "provider_request_invalid")
    if code == "credential_store_unavailable":
        raise EmbeddingsABTestRunError(f"{code}: {detail.get('message') or ''}".rstrip(), retryable=True) from None
    raise EmbeddingsABTestPolicyError(
        f"{code}: {detail.get('message') or ''}".rstrip(),
        policy_type="embeddings_runtime",
        status_code=exc.status_code,
        details={"error_code": code},
    ) from None


def _parse_abtest_quota(raw: object) -> int | None:
    if raw is None:
        return None
    try:
        value = int(str(raw).strip())
    except _ABTEST_NONCRITICAL_EXCEPTIONS:
        return None
    return value if value > 0 else None


def _load_abtest_quota(name: str) -> int | None:
    raw = os.getenv(name)
    if raw is None:
        try:
            from tldw_Server_API.app.core.config import settings as app_settings
            raw = app_settings.get(name)
        except _ABTEST_NONCRITICAL_EXCEPTIONS:
            raw = None
    return _parse_abtest_quota(raw)


def _resolve_abtest_embedding_config(app_settings: dict[str, Any]) -> dict[str, Any]:
    """Build embedding config for A/B runs with test-safe Chroma defaults."""
    raw = app_settings.get("EMBEDDING_CONFIG", {})
    embedding_config = raw.copy() if isinstance(raw, dict) else {}

    base_dir = app_settings.get("USER_DB_BASE_DIR")
    if not base_dir:
        with contextlib.suppress(*_ABTEST_NONCRITICAL_EXCEPTIONS):
            base_dir = str(DatabasePaths.get_user_db_base_dir(allow_legacy_alias=True))
    if not base_dir:
        base_dir = "Databases/user_databases"
    embedding_config["USER_DB_BASE_DIR"] = str(base_dir)

    chroma_settings = embedding_config.get("chroma_client_settings")
    if not isinstance(chroma_settings, dict):
        chroma_settings = {}
    try:
        testing_mode = env_flag_enabled("TESTING")
    except _ABTEST_NONCRITICAL_EXCEPTIONS:
        testing_mode = False
    if testing_mode:
        chroma_settings["use_in_memory_stub"] = True
    embedding_config["chroma_client_settings"] = chroma_settings
    return embedding_config


def load_snapshot(
    config: EmbeddingsABTestConfig,
    media_db: MediaDbReadLike,
    user_id: str,
    *,
    before_read: Callable[[], object] | None = None,
) -> CorpusSnapshot:
    """Supply query examples only to offline runs with no selected media."""
    examples: tuple[str, ...] = ()
    if not config.media_ids and env_flag_enabled("TESTING"):
        examples = tuple(query.text for query in config.queries)
    return _load_snapshot(config, media_db, user_id, query_examples=examples, before_read=before_read)


def _model_allowed(model: str, allowed_models: list[str]) -> bool:
    for pat in allowed_models:
        if pat.endswith("*") and model.startswith(pat[:-1]):
            return True
        if model == pat:
            return True
    return False


def _validate_arm_dimensions(config: EmbeddingsABTestConfig) -> None:
    """Apply the provider dimension policy before reuse or a paid embedding call."""
    from tldw_Server_API.app.core.Embeddings.embedding_policy import validate_dimensions_request
    from tldw_Server_API.app.core.Embeddings.request_types import EmbeddingPolicyError

    for arm in config.arms:
        if arm.dimensions is None:
            continue
        try:
            validate_dimensions_request(arm.provider, arm.model, arm.dimensions)
        except EmbeddingPolicyError as exc:
            raise EmbeddingsABTestPolicyError(str(exc), policy_type="dimensions", status_code=400) from exc


def validate_abtest_policy(config: EmbeddingsABTestConfig, *, user: object | None = None) -> None:
    try:
        from tldw_Server_API.app.core.Embeddings.request_policy import (
            _get_allowed_models,
            _get_allowed_providers,
            _should_enforce_policy,
        )
    except _ABTEST_NONCRITICAL_EXCEPTIONS:
        def _get_allowed_providers():
            return None
        def _get_allowed_models():
            return None
        def _should_enforce_policy(_user=None):
            return False

    enforce_policy = bool(_should_enforce_policy(user))
    allowed_providers = _get_allowed_providers()
    allowed_models = _get_allowed_models()

    if enforce_policy and allowed_providers is not None:
        for arm in config.arms:
            provider = (arm.provider or "").lower()
            if provider not in allowed_providers:
                raise EmbeddingsABTestPolicyError(
                    f"Provider '{arm.provider}' is not allowed",
                    policy_type="provider",
                    status_code=403,
                    details={"provider": arm.provider, "allowed_providers": allowed_providers},
                )

    if enforce_policy and allowed_models is not None:
        for arm in config.arms:
            if not _model_allowed(arm.model, allowed_models):
                raise EmbeddingsABTestPolicyError(
                    f"Model '{arm.model}' is not allowed",
                    policy_type="model",
                    status_code=403,
                    details={"model": arm.model, "allowed_models": allowed_models},
                )

    _validate_arm_dimensions(config)
    quotas = {
        "arms": (len(config.arms), "EVALS_ABTEST_MAX_ARMS"),
        "queries": (len(config.queries), "EVALS_ABTEST_MAX_QUERIES"),
        "media_ids": (len(config.media_ids), "EVALS_ABTEST_MAX_MEDIA_IDS"),
    }
    for label, (count, env_key) in quotas.items():
        limit = _load_abtest_quota(env_key)
        if limit is None:
            continue
        if count > limit:
            raise EmbeddingsABTestPolicyError(
                f"A/B test exceeds {label} quota ({count} > {limit})",
                policy_type="quota",
                status_code=429,
                details={"quota": env_key, "count": count, "limit": limit},
            )


def _compute_pipeline_hash(config: EmbeddingsABTestConfig) -> str:
    payload = {
        "retrieval": {
            "k": config.retrieval.k,
            "search_mode": config.retrieval.search_mode,
            "hybrid_alpha": config.retrieval.hybrid_alpha,
            "re_ranker": (
                {
                    "provider": config.retrieval.re_ranker.provider,
                    "model": config.retrieval.re_ranker.model,
                }
                if config.retrieval.re_ranker
                else None
            ),
        },
        "metric_level": config.metric_level,
    }
    s = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


async def _embed_texts(
    provider: str,
    model: str,
    texts: list[str],
    metadata: dict[str, Any] | None = None,
    dimensions: int | None = None,
) -> list[list[float]]:
    from tldw_Server_API.app.core.Embeddings.provider_runtime import (
        create_embeddings_batch_async,
    )
    try:
        batch = await create_embeddings_batch_async(
            texts=texts,
            provider=provider,
            model_id=model,
            metadata=metadata,
            **({"dimensions": dimensions} if dimensions is not None else {}),
        )
    except HTTPException as exc:  # the arm build and the vector queries (TASK-13950.221)
        _raise_if_embeddings_refusal(exc)
        raise
    from tldw_Server_API.app.core.Embeddings.vector_validation import validated_embedding_vectors

    vectors = validated_embedding_vectors(batch, expected=len(texts))
    if vectors is None:
        raise EmbeddingsABTestRunError("Invalid embedding batch or inconsistent vector dimensions", retryable=False)
    out: list[list[float]] = []
    for v in vectors:
        arr = np.array(v, dtype=np.float32)
        nrm = float(np.linalg.norm(arr))
        if nrm > 0:
            arr = arr / nrm
        out.append(arr.tolist())
    return out


@contextlib.contextmanager
def _translate_embedding_refusals():
    try:
        yield
    except HTTPException as exc:
        _raise_if_embeddings_refusal(exc)
        raise


async def _embed_arm(arm: ABTestArm, user_id: str, texts: list[str], *, width: int | None = None) -> list[list[float]]:
    """Use the same requested shape for both calls and verify the observed corpus width."""
    vectors = await _embed_texts(
        arm.provider, arm.model, texts, metadata={"user_id": str(user_id)},
        **({"dimensions": arm.dimensions} if arm.dimensions is not None else {}),
    )
    observed = {len(vector) for vector in vectors}
    if len(vectors) != len(texts) or len(observed) != 1 or 0 in observed or any(
        expected is not None and expected not in observed for expected in (width, arm.dimensions)
    ):
        raise EmbeddingsABTestRunError(
            "Embedding provider returned incompatible vector dimensions", retryable=False
        )
    return vectors


async def _embed_arm_query(arm: ABTestArm, user_id: str, query: str, *, width: int | None) -> list[float]:
    """Check hybrid queries against the observed corpus width, even for default dimensions."""
    vectors = await _embed_arm(arm, user_id, [query], width=width)
    return vectors[0]


def _get_model_revision(provider: str, model: str) -> dict[str, str | None]:
    meta: dict[str, str | None] = {"hf_revision": None, "onnx_sha": None}
    try:
        if provider.lower() == "huggingface":
            from tldw_Server_API.app.core.Embeddings.Embeddings_Server.Embeddings_Create import COMMIT_HASHES
            meta["hf_revision"] = COMMIT_HASHES.get(model)
        elif provider.lower() == "onnx":
            from tldw_Server_API.app.core.Embeddings.Embeddings_Server.Embeddings_Create import COMMIT_HASHES
            meta["onnx_sha"] = COMMIT_HASHES.get(model)
    except _ABTEST_NONCRITICAL_EXCEPTIONS:
        pass
    return meta


def _collection_exists(manager: ChromaDBManager, name: str) -> bool:
    try:
        return name in _collection_names(manager)
    except _ABTEST_NONCRITICAL_EXCEPTIONS:
        return False


def _collection_names(manager: ChromaDBManager):
    for collection in manager.list_collections():
        if isinstance(collection, str):
            yield collection
        elif isinstance(collection, dict):
            yield collection.get("name")
        else:
            yield getattr(collection, "name", None)


def _delete_collection_if_present(manager: ChromaDBManager, name: str) -> bool:
    try:
        manager.delete_collection(name)
    except _ABTEST_NONCRITICAL_EXCEPTIONS:
        # A process can exit after deleting bytes and before committing the DB release.
        # Only a successful inventory can confirm that retry has nothing left to remove.
        if name in _collection_names(manager):
            raise
        return False
    return True


def _abtest_reuse_candidates(db: EvaluationsDatabase, existing, test_id: str, collection_hash: str, owner):
    """Prefer the current arm, then look for a matching arm from the same actor."""
    if existing and existing.get("collection_hash") == collection_hash and existing.get("status") == "ready":
        if existing.get("collection_name"):
            yield existing
    if owner:
        donor = db.find_reusable_abtest_arm(test_id=test_id, collection_hash=collection_hash, created_by=owner)
        if donor:
            yield donor


def get_collection_manager(
    *,
    user_id: str,
    embedding_config: dict[str, Any],
    manager_factory: Any | None = None,
) -> ChromaDBManager:
    """Build the collection manager through an injectable seam for tests."""
    if manager_factory is not None:
        return manager_factory(
            user_id=str(user_id),
            embedding_config=embedding_config,
        )
    return ChromaDBManager(
        user_id=str(user_id),
        user_embedding_config=embedding_config,
    )


class _DeadlineExceeded(EmbeddingsABTestRunError):
    """The request budget is exhausted, so another Jobs attempt should not start."""

    def __init__(self) -> None:
        super().__init__("A/B evaluation exceeded limits.timeout_s", retryable=False)


def _remaining(deadline: float | None) -> float | None:
    """Check the same monotonic budget between synchronous execution steps."""
    if deadline is None:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise _DeadlineExceeded()
    return remaining


@contextlib.asynccontextmanager
async def _provider_budget(deadline: float | None) -> AsyncIterator[None]:
    """Interrupt cancellable calls without abandoning a thread holding a build reservation."""
    if deadline is None:
        yield
        return
    timer = asyncio.timeout(_remaining(deadline))
    try:
        async with timer:
            yield
    except Exception as exc:
        if timer.expired() or time.monotonic() >= deadline:
            raise _DeadlineExceeded() from exc
        raise
    # A provider may suppress cancellation or return after blocking the loop.
    if timer.expired():
        raise _DeadlineExceeded()
    _remaining(deadline)


def _publish_before_deadline(
    deadline: float, write: Callable[[], None], discard: Callable[[], bool],
) -> None:
    """Keep the build reservation locked while discarding any late vector write."""
    _remaining(deadline)
    try:
        write()
    finally:
        if time.monotonic() >= deadline:
            try:
                discard()
            except _ABTEST_CLEANUP_EXCEPTIONS as exc:
                logger.warning("Expired A/B generation needs cleanup ({})", type(exc).__name__)
            raise _DeadlineExceeded()


@dataclass
class _ArmBuild:
    """A fresh generation whose bytes are private until the DB reservation is published."""

    arm: ABTestArm
    arm_id: str
    collection_name: str
    started: float
    evidence: dict[str, Any]
    width: int = 0
    ready: bool = False

    def record(self, status: str) -> None:
        """Emit one terminal metric for this generation."""
        with contextlib.suppress(*_ABTEST_NONCRITICAL_EXCEPTIONS):
            record_abtest_arm_build(
                duration_seconds=time.monotonic() - self.started,
                status=status,
                provider=self.arm.provider,
                model=self.arm.model,
            )


async def _reserve_abtest_build(
    builds: list[_ArmBuild],
    arm: ABTestArm,
    started: float,
    evidence: dict[str, Any],
    reserve: Callable[[], tuple[str, str]],
) -> _ArmBuild:
    """Track a reservation even when cancellation arrives during its DB commit."""
    reservation = asyncio.create_task(asyncio.to_thread(reserve))
    interrupted = False
    while not reservation.done():
        try:
            await asyncio.shield(reservation)
        except asyncio.CancelledError:
            interrupted = True
    arm_id, name = reservation.result()
    if arm_id is None:
        raise EmbeddingsABTestRunError("Missing A/B build identity", retryable=False)
    build = _ArmBuild(arm, arm_id, name, started, evidence)
    builds.append(build)
    if interrupted:
        raise asyncio.CancelledError
    return build


def _embedding_batch_limit(providers: set[str], manager: ChromaDBManager | None = None) -> int:
    """Respect the provider runtime, adapter capabilities and both Chroma SDK limit APIs."""
    from tldw_Server_API.app.core.Embeddings.provider_runtime import DEFAULT_MAX_BATCH_SIZE, MAX_BATCH_SIZE
    from tldw_Server_API.app.core.LLM_Calls.embeddings_adapter_registry import get_embeddings_registry

    limits = [DEFAULT_MAX_BATCH_SIZE, MAX_BATCH_SIZE]
    if manager is not None:
        client = getattr(manager, "client", manager)
        get_limit = getattr(client, "get_max_batch_size", None)
        chroma_limit = get_limit() if callable(get_limit) else getattr(client, "max_batch_size", None)
        if chroma_limit is not None:
            limits.append(int(chroma_limit))
    for provider in providers:
        adapter = get_embeddings_registry().get_adapter(provider)
        if adapter is not None:
            limit = adapter.capabilities().get("max_batch_size")
            if limit is not None:
                limits.append(int(limit))
    if min(limits) <= 0:
        raise EmbeddingsABTestRunError("Invalid embedding batch limit", retryable=False)
    return min(limits)


_ChunkRow = tuple[str, str, dict[str, str]]


def _abtest_chunks(
    config: EmbeddingsABTestConfig,
    sources: Iterator[tuple[int, str]],
    counts: Counter[str],
    deadline: float | None = None,
) -> Iterator[_ChunkRow]:
    """Partition one source at a time and keep chunk indices local to that source."""
    options = config.chunking
    chunker = Chunker(
        config=ChunkerConfig(
            default_method=options.method,
            default_max_size=options.size,
            default_overlap=options.overlap,
            language=options.language or "en",
        )
    )
    for mid, text in sources:
        _remaining(deadline)
        counts["doc_count"] += 1
        chunks = chunker.chunk_text_with_metadata(
            text=text,
            method=options.method,
            max_size=options.size,
            overlap=options.overlap,
        )
        for index, chunk in enumerate(chunks):
            _remaining(deadline)
            counts["chunk_count"] += 1
            yield (
                f"mid{mid}_ch{index}",
                chunk.text,
                {
                    "media_id": str(mid),
                    "chunk_index": str(index),
                    "chunk_start": str(getattr(chunk.metadata, "start_char", index * (options.size - options.overlap))),
                    "chunk_end": str(getattr(chunk.metadata, "end_char", (index + 1) * options.size)),
                },
            )
        del chunks


async def _stage_abtest_batch(
    db: EvaluationsDatabase,
    manager: ChromaDBManager,
    build: _ArmBuild,
    rows: tuple[_ChunkRow, ...],
    user_id: str,
    owner: str | None,
    deadline: float | None = None,
) -> None:
    """Write one bounded batch only if this generation still owns its reservation."""
    _remaining(deadline)
    arm = build.arm
    texts = [text for _, text, _ in rows]
    with _translate_embedding_refusals():
        async with _provider_budget(deadline):
            vectors = await _embed_arm(arm, user_id, texts, width=build.width or None)
    build.width = len(vectors[0])
    metadata = {
        key: value for key, value in build.evidence.items()
        if key in {"hf_revision", "onnx_sha", "corpus_hash"} and value
    }
    metadata.update(embedding_model=arm.model, embedding_provider=arm.provider)
    write: Callable[[], None] = functools.partial(
        manager.store_in_chroma,
        collection_name=build.collection_name,
        texts=texts,
        embeddings=vectors,
        ids=[key for key, _, _ in rows],
        metadatas=[dict(fields, **metadata) for _, _, fields in rows],
    )
    if deadline is not None:
        write = functools.partial(
            _publish_before_deadline,
            deadline,
            write,
            functools.partial(_delete_collection_if_present, manager, build.collection_name),
        )
    # Recheck ownership under the existing publication lock for every upsert.
    # Leaving the arm building keeps partial collections ineligible for reuse.
    if not await asyncio.to_thread(
        db.finish_abtest_arm_build,
        arm_id=build.arm_id,
        owner=owner,
        collection_name=build.collection_name,
        status="building",
        dimensions=build.width,
        stats={},
        publish=write,
    ):
        raise EmbeddingsABTestRunError("A/B collection build was released before publication", retryable=False)


def _fail_abtest_builds(
    db: EvaluationsDatabase,
    manager: ChromaDBManager,
    builds: list[_ArmBuild],
    owner: str | None,
    error: str,
) -> None:
    """Remove partial writes inside the same ownership check that marks each arm failed."""

    def discard(name: str) -> None:
        try:
            _delete_collection_if_present(manager, name)
        except _ABTEST_CLEANUP_EXCEPTIONS:
            # Keep the failed reference so normal replacement or cleanup can retry deletion.
            logger.warning("A/B partial collection deletion deferred to cleanup for {}", name)

    for build in builds:
        if build.ready:
            continue
        try:
            db.finish_abtest_arm_build(
                arm_id=build.arm_id,
                owner=owner,
                collection_name=build.collection_name,
                status="failed",
                dimensions=build.arm.dimensions,
                stats={"error": error},
                publish=functools.partial(discard, build.collection_name) if build.width else None,
            )
        except _ABTEST_CLEANUP_EXCEPTIONS:
            logger.warning("Could not record failed A/B build for arm {}", build.arm_id)
        build.record("failed")


async def build_collections_vector_only(
    db: EvaluationsDatabase,
    config: EmbeddingsABTestConfig,
    test_id: str,
    user_id: str,
    media_db: MediaDbReadLike,
    deadline: float | None = None,
    snapshot: CorpusSnapshot | None = None,
    *,
    manager_factory: Any | None = None,
) -> list[dict[str, str]]:
    """Reuse finished arms, then stream a shared chunk sequence into all remaining arms.

    Return each arm ID, physical collection name, snapshot key and observed width.
    """
    from tldw_Server_API.app.core.config import settings as app_settings

    config = config.with_default_chunking()
    _validate_arm_dimensions(config)
    embedding_config = _resolve_abtest_embedding_config(app_settings)

    manager = get_collection_manager(
        user_id=str(user_id),
        embedding_config=embedding_config,
        manager_factory=manager_factory,
    )

    def remove_collection(name: str) -> bool:
        return _delete_collection_if_present(manager, name)

    results: list[dict[str, str]] = []
    pipeline_hash = _compute_pipeline_hash(config)
    existing_arms = {}
    for arm in db.get_abtest_arms(test_id) or []:
        try:
            idx = arm.get("arm_index")
        except AttributeError:
            continue
        if idx is None:
            continue
        try:
            existing_arms[int(idx)] = arm
        except (TypeError, ValueError):
            continue

    test_row = db.get_abtest(test_id) or {}
    created_by = test_row.get("created_by")
    if snapshot is None:
        snapshot = load_snapshot(config, media_db, user_id, before_read=lambda: _remaining(deadline))
    _remaining(deadline)
    if not snapshot.texts:
        raise EmbeddingsABTestRunError("No usable sources in the A/B corpus", retryable=False)

    builds: list[_ArmBuild] = []
    try:
        for i, arm in enumerate(config.arms):
            _remaining(deadline)
            collection_name = f"user_{user_id}_abtest_{test_id}_arm_{i}"
            revision = _get_model_revision(arm.provider, arm.model)
            collection_hash = _compute_collection_hash(config, i, corpus_hash=snapshot.digest, revision=revision)
            evidence = dict(
                revision, corpus_hash=snapshot.digest, collection_hash=collection_hash, requested_dimensions=arm.dimensions
            )
            arm_logger = logger.bind(
                test_id=test_id,
                arm_index=i,
                provider=arm.provider,
                model=arm.model,
            )
            arm_start = time.monotonic()
            arm_logger.info("Embeddings A/B collection build starting")
            arm_id = None
            if config.reuse_existing:
                for candidate in _abtest_reuse_candidates(
                    db, existing_arms.get(i), test_id, collection_hash, created_by
                ):
                    if not matches_evidence(candidate, evidence):
                        continue
                    arm_id = await asyncio.to_thread(
                        db.claim_reusable_abtest_arm,
                        test_id=test_id,
                        arm_index=i,
                        candidate=candidate,
                        owner=created_by,
                        collection_hash=collection_hash,
                        pipeline_hash=pipeline_hash,
                        dimensions=arm.dimensions,
                        collection_exists=functools.partial(_collection_exists, manager),
                        remove_collection=remove_collection,
                    )
                    if arm_id:
                        break
            if arm_id:
                arm_logger = arm_logger.bind(arm_id=arm_id)
                results.append({
                    "arm_id": arm_id, "collection_name": candidate["collection_name"],
                    "collection_hash": collection_hash, "embedding_dim": str(candidate["dimensions"]),
                })
                with contextlib.suppress(*_ABTEST_NONCRITICAL_EXCEPTIONS):
                    record_abtest_arm_build(
                        duration_seconds=time.monotonic() - arm_start,
                        status="reused",
                        provider=arm.provider,
                        model=arm.model,
                    )
                arm_logger.info("Embeddings A/B collection reused")
                continue

            reserve = functools.partial(
                db.start_abtest_arm_build,
                test_id=test_id,
                arm_index=i,
                owner=created_by,
                collection_name=collection_name,
                provider=arm.provider,
                model_id=arm.model,
                dimensions=arm.dimensions,
                collection_hash=collection_hash,
                pipeline_hash=pipeline_hash,
                remove_collection=remove_collection,
            )
            build = await _reserve_abtest_build(builds, arm, arm_start, evidence, reserve)
            results.append({
                "arm_id": build.arm_id, "collection_name": build.collection_name, "collection_hash": collection_hash,
            })

        if not builds:
            return results

        providers = {build.arm.provider for build in builds}
        limit = await asyncio.to_thread(_embedding_batch_limit, providers, manager)
        counts = Counter(doc_count=0, chunk_count=0)
        rows = _abtest_chunks(config, iter(snapshot.texts), counts, deadline=deadline)
        for batch in batched(rows, limit):
            for build in builds:
                await _stage_abtest_batch(db, manager, build, batch, user_id, created_by, deadline=deadline)

        if not counts["chunk_count"]:
            raise EmbeddingsABTestRunError("No indexable chunks in the A/B corpus", retryable=False)

        for build in builds:
            _remaining(deadline)
            if not await asyncio.to_thread(
                db.finish_abtest_arm_build,
                arm_id=build.arm_id,
                owner=created_by,
                collection_name=build.collection_name,
                status="ready",
                dimensions=build.width,
                stats=dict(counts, embedding_dim=build.width),
                metadata=dict(build.evidence, embedding_dim=build.width),
            ):
                raise EmbeddingsABTestRunError("A/B collection build was released before publication", retryable=False)
            build.ready = True
            build.record("built")
            logger.info("Embeddings A/B collection build completed for {}", build.arm_id)
    except (Exception, asyncio.CancelledError) as exc:
        await asyncio.to_thread(_fail_abtest_builds, db, manager, builds, created_by, str(exc))
        if isinstance(exc, EmbeddingsABTestRunError) or not isinstance(exc, _ABTEST_NONCRITICAL_EXCEPTIONS):
            raise
        raise EmbeddingsABTestRunError(f"Failed to build A/B collection: {exc}", retryable=True) from exc

    widths = {build.arm_id: str(build.width) for build in builds}
    for result in results:
        if result["arm_id"] in widths:
            result["embedding_dim"] = widths[result["arm_id"]]
    return results


def abtest_result_prefix(execution_id: str) -> str:
    """Namespace this execution's pair IDs within the existing result primary key."""
    digest = hashlib.sha256(execution_id.encode()).hexdigest()[:28]
    return f"res_{digest}_"


def _summarize_run(scores: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Aggregate the persisted winning observations, including concurrent deliveries."""
    measurements: dict[str, dict[str, list[float]]] = {}
    for row in scores:
        arm = measurements.setdefault(row["arm_id"], {})
        metrics = row["metrics_json"]
        if isinstance(metrics, str):
            metrics = json.loads(metrics) if metrics else {}
        if isinstance(metrics, dict):
            for key, value in metrics.items():
                if value is not None:
                    arm.setdefault(key, []).append(float(value))
        arm.setdefault("latency_ms", []).append(float(row["latency_ms"]))
    aggregates = {}
    for arm_id, values in measurements.items():
        latencies = values.pop("latency_ms", [])
        aggregates[arm_id] = {
            **{key: float(np.mean(series)) for key, series in values.items() if series},
            "judged_query_count": len(values.get("ndcg", [])),
            "query_count": len(latencies),
            "latency_ms_p50": float(np.percentile(latencies, 50)) if latencies else 0.0,
            "latency_ms_p95": float(np.percentile(latencies, 95)) if latencies else 0.0,
            "latency_ms_mean": float(np.mean(latencies)) if latencies else 0.0,
        }
    return aggregates


async def run_vector_search_and_score(
    db: EvaluationsDatabase,
    config: EmbeddingsABTestConfig,
    test_id: str,
    user_id: str,
    arm_collections: list[dict[str, str]],
    *,
    manager_factory: Any | None = None,
    media_db: MediaDbLike | None = None,
    execution_id: str | None = None,
    deadline: float | None = None,
) -> dict[str, dict[str, float]]:
    """Run vector-only search across arms and compute metrics, storing results in DB.

    Returns aggregate metrics per arm_id.
    """
    search_mode = (config.retrieval.search_mode or "vector").lower()
    if search_mode == "fts":
        raise EmbeddingsABTestRunError(
            "fts search_mode is not supported by the embeddings A/B vector retrieval path.",
            retryable=False,
        )

    manager = None

    _validate_arm_dimensions(config)
    qrows = db.get_abtest_queries(test_id)
    if not qrows:
        # fallback to config-only
        texts = [q.text for q in config.queries]
        qids = [f"q_{i}" for i in range(len(texts))]
        gt_lookup = {qids[i]: [str(x) for x in (config.queries[i].expected_chunk_ids or config.queries[i].expected_ids or [])] for i in range(len(texts))}
    else:
        texts = [r.get('text','') for r in qrows]
        qids = [r.get('query_id') for r in qrows]
        def _parse_ids(raw: str | list[Any] | None) -> list[str]:
            if not raw:
                return []
            try:
                ids = json.loads(raw) if isinstance(raw, str) else raw
                return [str(value) for value in ids] if isinstance(ids, list) else []
            except _ABTEST_NONCRITICAL_EXCEPTIONS:
                return []
        gt_lookup = {r.get('query_id'): _parse_ids(r.get('ground_truth_ids')) for r in qrows}
    prefix = abtest_result_prefix(execution_id or uuid.uuid4().hex)
    if execution_id is not None:
        await _bind_score_inputs(db, test_id, prefix, user_id, arm_collections)
    completed = {(row["arm_id"], row["query_id"]) for row in db.get_abtest_run_scores(test_id, prefix)}
    metric_level = config.metric_level or "media"
    include_media_ids = config.media_ids or None
    for i, mapping in enumerate(arm_collections):
        _remaining(deadline)
        arm_id = mapping["arm_id"]
        collection_name = mapping["collection_name"]
        k = config.retrieval.k
        pending = [(idx, qid) for idx, qid in enumerate(qids) if (arm_id, qid) not in completed]
        if not pending:
            continue
        arm = config.arms[i]
        width = int(mapping["embedding_dim"]) if mapping.get("embedding_dim") else None
        vectors: list[list[float]] = []
        query_limit = 1
        if search_mode == "vector":
            if manager is None:
                from tldw_Server_API.app.core.config import settings as app_settings
                manager = get_collection_manager(
                    user_id=str(user_id), embedding_config=_resolve_abtest_embedding_config(app_settings),
                    manager_factory=manager_factory,
                )
            _remaining(deadline)
            query_limit = await asyncio.to_thread(_embedding_batch_limit, {arm.provider})
        for position, (q_idx, qid) in enumerate(pending):
            _remaining(deadline)
            offset = position % query_limit
            if search_mode == "vector" and offset == 0:
                batch = pending[position:position + query_limit]
                with _translate_embedding_refusals():
                    async with _provider_budget(deadline):
                        vectors = await _embed_arm(arm, user_id, [texts[idx] for idx, _ in batch], width=width)
                _remaining(deadline)
            start = time.time()
            ranked: list[str] = []
            distances: list[list[float]] = [[]]
            metadatas: list[list[dict[str, Any]]] = [[]]
            documents: list[list[str]] = [[]]
            retrieval_scores: list[float] | None = None
            rerank_scores_out: list[float] | None = None
            if search_mode == 'hybrid':
                try:
                    from tldw_Server_API.app.core.RAG.rag_service.unified_pipeline import (
                        RagRunConfig,
                        _serialize_result_document,
                        run_rag_pipeline,
                    )
                    result = await run_rag_pipeline(RagRunConfig.from_kwargs(
                        query=texts[q_idx],
                        search_mode='hybrid',
                        hybrid_alpha=resolve_hybrid_alpha(config.retrieval.hybrid_alpha),
                        evaluation_query_embedder=functools.partial(_embed_arm_query, arm, user_id, width=width),
                        media_db=media_db,
                        media_db_path=get_user_media_db_path(user_id) if media_db is None else None,
                        sources=["media_db"],
                        enable_cache=False,
                        enable_generation=False,
                        enable_reranking=False,
                        top_k=k,
                        index_namespace=collection_name,
                        user_id=str(user_id),
                        include_media_ids=include_media_ids,
                    ))
                    docs = result.documents or []
                    if any(
                        error in ("document_retrieval_failed", "media_db_fallback_failed", "pipeline_failed")
                        for error in (getattr(result, "errors", None) or [])
                    ):
                        raise RuntimeError("Hybrid pipeline reported a retrieval failure")
                    for hit in docs:
                        doc = _serialize_result_document(hit)
                        md = doc["metadata"]
                        doc_id = doc["id"]
                        ranked.append(str(doc_id) if doc_id is not None else str(md.get("media_id") or ""))
                        metadatas[0].append(md)
                        documents[0].append(str(doc["content"] or ""))
                        score = doc["score"]
                        distances[0].append(1.0 - float(score) if score is not None else 0.0)
                except EmbeddingsABTestRunError:
                    raise
                except HTTPException as exc:  # the hybrid query's Media DB vector search (TASK-13950.221)
                    _raise_if_embeddings_refusal(exc)
                    raise
                except _ABTEST_NONCRITICAL_EXCEPTIONS as e:
                    raise EmbeddingsABTestRunError(f"Hybrid retrieval failed for arm {arm_id}, query {qid}") from e
            else:
                qvec = vectors[offset]
                try:
                    collection = manager.get_or_create_collection(collection_name)
                    # Chroma include: valid keys are documents, embeddings, metadatas, distances, uris, data
                    # 'ids' are returned by default and not a valid include key on some versions.
                    res = collection.query(
                        query_embeddings=[qvec],
                        n_results=k,
                        include=["documents", "metadatas", "distances"]
                    )
                    ids = res["ids"]
                    if not isinstance(ids, (list, tuple)) or (ids and not isinstance(ids[0], (list, tuple))):
                        raise ValueError("Invalid ranked IDs from the vector collection")
                    metadatas = res.get("metadatas") or [[]]
                    documents = res.get("documents") or [[]]
                    distances = res.get("distances") or [[]]
                    ranked = [str(x) for x in (ids[0] if ids else [])]
                except _ABTEST_NONCRITICAL_EXCEPTIONS as e:
                    raise EmbeddingsABTestRunError(f"Vector retrieval failed for arm {arm_id}, query {qid}") from e
                retrieval_scores = [1.0 - float(value) for value in distances[0]] if distances and distances[0] else None
                _remaining(deadline)
                # Optional rerank controlled by toggle
                if getattr(config.retrieval, 're_ranker', None) and bool(getattr(config.retrieval, 'apply_reranker', False)):
                    from tldw_Server_API.app.core.RAG.rag_service.advanced_reranking import (
                        RerankingConfig,
                        create_reranker,
                    )
                    from tldw_Server_API.app.core.RAG.rag_service.types import DataSource
                    from tldw_Server_API.app.core.RAG.rag_service.types import Document as RagDocument

                    def _map_strategy(provider: str | None, model: str | None) -> RerankingStrategy:
                        p = (provider or '').lower()
                        m = (model or '').lower()
                        # Explicit FlashRank
                        if 'flashrank' in p or 'flashrank' in m:
                            return RerankingStrategy.FLASHRANK
                        # Cross-encoder cues
                        cross_cues = [
                            'cross_encoder', 'cross-encoder', 'crossencoder',
                            'mono', 'monot5', 't5', 'ms-marco', 'msmarco',
                            'bge-reranker', 'gte-reranker', 'reranker', 're-rank', 'rerank',
                            'cohere', 'voyage', 'nv-rerank'
                        ]
                        if any(c in p for c in cross_cues) or any(c in m for c in cross_cues):
                            return RerankingStrategy.CROSS_ENCODER
                        # LLM scoring cues
                        llm_cues = ['llm', 'gpt', 'claude', 'sonnet', 'haiku', 'mistral', 'mixtral', 'gemini', 'qwen', 'command']
                        if any(c in p for c in llm_cues) or any(c in m for c in llm_cues):
                            return RerankingStrategy.LLM_SCORING
                        # Diversity/MMR
                        if 'mmr' in p or 'mmr' in m or 'diversity' in p or 'diversity' in m:
                            return RerankingStrategy.DIVERSITY
                        # Hybrid/multi
                        if 'hybrid' in p or 'hybrid' in m or 'multi' in p or 'multi' in m:
                            return RerankingStrategy.HYBRID
                        # Default
                        return RerankingStrategy.FLASHRANK

                    # Build documents and baseline scores up-front so we always record rerank_scores when toggled on
                    docs: list[RagDocument] = []
                    orig_scores: list[float] = []
                    for i2 in range(len(ranked)):
                        md = metadatas[0][i2] if metadatas and metadatas[0] else {}
                        content = documents[0][i2] if documents and documents[0] else ""
                        score = 1.0 - float(distances[0][i2]) if distances and distances[0] else 0.0
                        d = RagDocument(id=ranked[i2], content=content, metadata=md, source=DataSource.MEDIA_DB, score=score)
                        docs.append(d)
                        orig_scores.append(score)
                    # Default to original scores if reranker fails for any reason
                    rerank_scores_out = list(orig_scores)

                    try:
                        rr = config.retrieval.re_ranker
                        strat = _map_strategy(getattr(rr, 'provider', None), getattr(rr, 'model', None)) if rr else RerankingStrategy.FLASHRANK
                        rconf = RerankingConfig(strategy=strat, top_k=k, model_name=(getattr(rr, 'model', None) if rr else None))
                        reranker = await asyncio.to_thread(create_reranker, strat, rconf)
                        _remaining(deadline)
                        scored = await reranker.rerank(query=texts[q_idx], documents=list(docs), original_scores=list(orig_scores))
                        by_chunk = {chunk_id: index for index, chunk_id in enumerate(ranked)}
                        selection = [(by_chunk[str(item.document.id)], float(item.rerank_score)) for item in scored]
                        ranked = [ranked[index] for index, _ in selection]
                        metadatas = [[docs[index].metadata for index, _ in selection]]
                        documents = [[docs[index].content for index, _ in selection]]
                        if retrieval_scores is not None:
                            retrieval_scores = [retrieval_scores[index] for index, _ in selection]
                        rerank_scores_out = [score for _, score in selection]
                        distances = [[1.0 - score for _, score in selection]]
                    except _DeadlineExceeded:
                        raise
                    except _ABTEST_NONCRITICAL_EXCEPTIONS as e:
                        logger.warning(f"Reranking failed; using original ordering: {e}")
            elapsed = (time.time() - start) * 1000.0

            def _parse_media_id_from_chunk_id(rid: str) -> str | None:
                if not rid.startswith("mid"):
                    return None
                try:
                    head = rid.split("_", 1)[0]
                    return head[3:] if head.startswith("mid") else None
                except _ABTEST_NONCRITICAL_EXCEPTIONS:
                    return None

            ranked_media_ids: list[str] = []
            if metadatas and metadatas[0]:
                for idx, rid in enumerate(ranked):
                    md = metadatas[0][idx] if idx < len(metadatas[0]) else {}
                    mid = md.get("media_id") if isinstance(md, dict) else None
                    if mid is None and isinstance(rid, str):
                        mid = _parse_media_id_from_chunk_id(rid)
                    ranked_media_ids.append(str(mid) if mid is not None else str(rid))
            else:
                ranked_media_ids = [str(_parse_media_id_from_chunk_id(rid) or rid) for rid in ranked]

            ranked_for_metrics = ranked_media_ids if metric_level == "media" else ranked

            # Ground truth
            gt_ids = [
                identity for identity in gt_lookup.get(qid, [])
                if identity.startswith("mid") == (metric_level == "chunk")
            ]
            metrics: dict[str, float] = {}
            if gt_ids:
                metrics = {
                    "recall_at_k": recall_at_k(ranked_for_metrics, gt_ids, k),
                    "mrr": mrr(ranked_for_metrics, gt_ids, k),
                    "ndcg": ndcg(ranked_for_metrics, gt_ids, k),
                    "hit_at_k": hit_at_k(ranked_for_metrics, gt_ids, k),
                }
            pair = json.dumps([test_id, arm_id, qid], separators=(",", ":")).encode()
            _remaining(deadline)
            db.insert_abtest_result(
                result_id=prefix + hashlib.sha256(pair).hexdigest()[:28],
                test_id=test_id,
                arm_id=arm_id,
                query_id=qid,
                ranked_ids=ranked,
                scores=retrieval_scores,
                metrics=metrics,
                latency_ms=elapsed,
                ranked_distances=(distances[0] if distances and distances[0] else None),
                ranked_metadatas=(metadatas[0] if metadatas and metadatas[0] else None),
                ranked_documents=(documents[0] if documents and documents[0] else None),
                rerank_scores=rerank_scores_out,
            )

    return _summarize_run(db.get_abtest_run_scores(test_id, prefix))


async def _bind_score_inputs(
    db: EvaluationsDatabase, test_id: str, prefix: str, owner: str, arms: list[dict[str, str]]
) -> None:
    """Refuse to resume a partial score set with a different snapshot, revision or observed width."""
    identity = json.dumps([
        (arm["arm_id"], arm.get("collection_hash"), arm.get("embedding_dim")) for arm in arms
    ])
    if not await asyncio.to_thread(db.bind_abtest_score_inputs, test_id, prefix, identity, owner):
        raise EmbeddingsABTestRunError("A/B snapshot changed during retry. Start a new run.", retryable=False)


async def run_abtest_full(
    db: EvaluationsDatabase,
    config: EmbeddingsABTestConfig,
    test_id: str,
    user_id: str,
    media_db: MediaDbReadLike,
    *,
    execution_id: str | None = None,
) -> None:
    """Background job that builds collections and executes evaluation, updating DB progress."""
    run_start = time.monotonic()
    timeout = config.limits.timeout_s if config.limits else None
    deadline = run_start + timeout if timeout is not None else None

    run_logger = logger.bind(test_id=test_id)
    run_logger.info("Embeddings A/B test run starting")
    owner = user_id or None
    row = db.get_abtest(test_id, created_by=owner)
    # A run without an account may only touch a test that has no owner.
    if not row or (owner is None and row.get("created_by")):
        raise EmbeddingsABTestRunError("A/B test not found", retryable=False)
    try:
        execution_id = execution_id or uuid.uuid4().hex
        prefix = abtest_result_prefix(execution_id)
        started = db.set_abtest_status(
            test_id, "running", created_by=owner, stats_json={"progress": {"phase": 0.05}},
            score_run=prefix, admit_run=True,
        )
        if started is False:
            if db.get_abtest(test_id, created_by=owner) is None:
                raise EmbeddingsABTestRunError(f"A/B test not found: {test_id}", retryable=False)
            return
        validate_abtest_policy(config)
        _remaining(deadline)
        corpus = None
        if config.limits and config.limits.max_docs is not None:
            corpus = load_snapshot(config, media_db, user_id, before_read=lambda: _remaining(deadline))
            _remaining(deadline)
            if not corpus.texts:
                raise EmbeddingsABTestRunError(
                    "A/B evaluation has no usable documents within limits.max_docs", retryable=False,
                )
            config = config.model_copy(update={"media_ids": [mid for mid, _ in corpus.texts]})
        arm_info = await build_collections_vector_only(db, config, test_id, user_id, media_db, deadline, corpus)
        _remaining(deadline)
        db.set_abtest_status(
            test_id, "running", created_by=owner, stats_json={"progress": {"phase": 0.5}}, score_run=prefix,
        )
        async with _provider_budget(deadline):
            aggregates = await run_vector_search_and_score(
                db, config, test_id, user_id, arm_info, execution_id=execution_id, media_db=media_db, deadline=deadline,
            )
        sig = compute_significance(db, test_id, metric="ndcg", result_prefix=prefix, deadline=deadline)
        _remaining(deadline)
        deadline = None  # Completion and cleanup run outside the scoring budget.
        published = db.set_abtest_status(test_id, "completed", created_by=owner, score_run=prefix, stats_json={
            "aggregates": aggregates, "significance": sig, "score_run": prefix, "progress": {"phase": 1.0}
        })
        with contextlib.suppress(*_ABTEST_NONCRITICAL_EXCEPTIONS):
            record_abtest_run(duration_seconds=time.monotonic() - run_start, status="completed")
        run_logger.info("Embeddings A/B test run completed")
        if published is False:
            return
        cleanup = getattr(config, "cleanup_policy", None)
        if cleanup:
            ttl_hours = cleanup.ttl_hours
            if cleanup.on_complete:
                try:
                    await asyncio.to_thread(
                        cleanup_abtest_resources, db, user_id, test_id, delete_db=False, delete_idempotency=False,
                        created_by=owner,
                    )
                except _ABTEST_CLEANUP_EXCEPTIONS as exc:
                    # The run succeeded. Retain its results and retry only the vector cleanup.
                    logger.warning("A/B test {} needs a cleanup retry ({})", test_id, type(exc).__name__)
                    ttl_hours = 0
                else:
                    return
            if ttl_hours is not None:
                from datetime import datetime, timedelta, timezone

                try:
                    abtest_jobs_manager().create_job(
                        domain=ABTEST_JOBS_DOMAIN,
                        queue=abtest_jobs_queue(),
                        job_type=ABTEST_JOBS_CLEANUP_TYPE,
                        payload={"test_id": test_id, "user_id": user_id},
                        owner_user_id=str(user_id),
                        priority=5,
                        max_retries=1,
                        available_at=datetime.now(timezone.utc) + timedelta(hours=ttl_hours),
                        idempotency_key=abtest_jobs_idempotency_key(test_id, "cleanup"),
                    )
                except _ABTEST_CLEANUP_EXCEPTIONS as exc:
                    logger.warning("Failed to enqueue cleanup for A/B test {} ({})", test_id, type(exc).__name__)
    except Exception as exc:
        # A failed operation can skip the next checkpoint. Check the budget
        # before the worker decides whether to start another attempt.
        failed_at = time.monotonic()
        with contextlib.suppress(*_ABTEST_NONCRITICAL_EXCEPTIONS):
            record_abtest_run(duration_seconds=failed_at - run_start, status="failed")
        if deadline is not None and failed_at >= deadline and getattr(exc, "retryable", True):
            raise _DeadlineExceeded() from exc
        if not isinstance(exc, _ABTEST_NONCRITICAL_EXCEPTIONS):
            raise
        run_logger.warning(f"Embeddings A/B test run failed: {exc}")
        if isinstance(exc, EmbeddingsABTestRunError):
            raise
        raise EmbeddingsABTestRunError(f"A/B test {test_id} failed: {exc}", retryable=True) from exc


def cleanup_abtest_resources(
    db: EvaluationsDatabase,
    user_id: str,
    test_id: str,
    *,
    delete_db: bool,
    delete_idempotency: bool,
    created_by: str | None = None,
    manager_factory: Any | None = None,
    delete_key: str | None = None,
) -> ABTestCleanupResult:
    from tldw_Server_API.app.core.config import settings as app_settings

    manager = None

    def remove_collection(name: str) -> bool:
        nonlocal manager
        if manager is None:
            manager = get_collection_manager(
                user_id=str(user_id), embedding_config=_resolve_abtest_embedding_config(app_settings),
                manager_factory=manager_factory,
            )
        return _delete_collection_if_present(manager, name)

    return db.release_abtest_collections(
        test_id, owner=created_by, delete_history=delete_db, delete_idempotency=delete_idempotency,
        remove_collection=remove_collection, delete_key=delete_key,
    )


_SIGNIFICANCE_BATCH_SIZE = 512


def _sign_test_pvalue(wins: int, losses: int) -> float:
    """Return the two-sided exact fair-binomial tail, excluding ties."""
    n = wins + losses
    if abs(wins - losses) <= 1:
        return 1.0
    k = min(wins, losses)
    if k == 0:
        return math.ldexp(1.0, 1 - n)

    from scipy.special import betainc

    probability = 2 * float(betainc(n - k, k + 1, 0.5))
    if probability >= sys.float_info.min:
        return min(1.0, probability)
    # Hoeffding's two-sided bound 2 exp(-(n-2k)^2/(2n)) is below half the
    # smallest float at this threshold. Avoid large integers for certain zeros.
    if (n - 2 * k) ** 2 >= 1500 * n:
        return 0.0
    # Round the combined tail once. A one-sided CDF can already be zero here.
    denominator = 1 << (n - 1)
    term = total = math.comb(n, k)
    while k:
        # Subsequent ratios decrease; their geometric sum bounds the remainder.
        upper = total + term * k // (n - 2 * k + 1)
        if total / denominator == upper / denominator:
            break
        term = term * k // (n - k + 1)
        total += term
        k -= 1
    return total / denominator


def _observed_metric(raw: Any, metric: SignificanceMetric) -> float | None:
    """Read a finite observation from stored JSON text or native PostgreSQL JSONB."""
    try:
        metrics = json.loads(raw) if isinstance(raw, str) else raw
        if not isinstance(metrics, dict) or metric not in metrics:
            return None
        value = float(metrics[metric])
    except (TypeError, ValueError, OverflowError, RecursionError):
        return None
    return value if math.isfinite(value) else None


def compute_significance(
    db: EvaluationsDatabase,
    test_id: str,
    metric: SignificanceMetric = "ndcg",
    *,
    result_prefix: str | None = None,
    deadline: float | None = None,
) -> dict[str, dict[str, float]]:
    """Compare only paired observations and mirror each exact p-value across the matrix."""
    if metric not in get_args(SignificanceMetric):
        raise ValueError(f"Unsupported significance metric: {metric}")

    arms = [arm["arm_id"] for arm in db.get_abtest_arms(test_id)]
    matrix = {arm: dict.fromkeys(arms, 1.0) for arm in arms}
    if len(arms) < 2:
        return matrix
    if result_prefix is None:
        stats = (db.get_abtest(test_id) or {}).get("stats_json") or {}
        if isinstance(stats, str):
            try:
                stats = json.loads(stats)
            except ValueError:
                stats = {}
        result_prefix = stats.get("score_run") if isinstance(stats, dict) else None
    wins: Counter[tuple[str, str]] = Counter()
    rows = db.iter_abtest_result_metrics(test_id, _SIGNIFICANCE_BATCH_SIZE, result_prefix=result_prefix)
    for _, observations in groupby(rows, key=itemgetter(0)):
        _remaining(deadline)
        values = {}
        for _, arm, raw in observations:
            if arm in matrix and (value := _observed_metric(raw, metric)) is not None:
                values[arm] = value
        for (a, left), (b, right) in combinations(values.items(), 2):
            if left > right:
                wins[a, b] += 1
            elif right > left:
                wins[b, a] += 1

    for a, b in combinations(arms, 2):
        _remaining(deadline)
        matrix[a][b] = matrix[b][a] = _sign_test_pvalue(wins[a, b], wins[b, a])
    return matrix
