"""Validate and read back a Media generation inside the caller's storage session."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

import numpy as np

from .chroma_storage_errors import ChromaStorageError


@dataclass(frozen=True)
class VectorProvenance:
    """Independent facts resolved by the worker, never inferred from stored rows."""

    media_uuid: str
    input_revision: str
    space_fingerprint: str
    job_uuid: str
    resource_authority: int
    chunk_ids: tuple[str, ...]
    provider: str


@dataclass(frozen=True)
class VectorCandidate:
    """Ordered publication inputs, with metadata already cleaned for Chroma."""

    owner: str
    media_id: int
    generation: int
    texts: Sequence[str]
    embeddings: Sequence[Sequence[float]]
    metadatas: Sequence[Mapping[str, Any]]
    model: str
    provenance: VectorProvenance | None = None

    @property
    def ids(self) -> list[str]:
        """Return the complete canonical ID range in chunk order."""
        return [f"media_{self.media_id}_chunk_{i}" for i in range(len(self.texts))]


@dataclass(frozen=True)
class VectorProof:
    """Journal evidence; legacy and empty publications cannot certify readiness."""

    media_id: int
    generation: int
    collection_id: str
    media_uuid: str
    input_revision: str
    space_fingerprint: str
    job_uuid: str
    resource_authority: int
    chunks: int
    verified_at: str
    valid: bool
    provider: str = ""
    model: str = ""
    dimensions: int = 0
    vector_digest: str = ""


class VectorSearchUnavailable(RuntimeError):
    """Selected Media cannot be searched in one verified vector space."""


class VectorSearchChanged(VectorSearchUnavailable):
    """A new snapshot is required before another search pass."""


@dataclass(frozen=True)
class VectorSpace:
    """The full route and preprocessing identity of comparable vectors."""

    provider: str
    model: str
    dimensions: int
    space_fingerprint: str

    @classmethod
    def from_proof(cls, proof: VectorProof) -> VectorSpace:
        """Never infer missing route facts from legacy receipts or vector width."""
        if (
            proof.valid is not True
            or type(proof.dimensions) is not int
            or not 1 <= proof.dimensions <= 4096
            or not all(isinstance(s, str) and s.strip() for s in (
                proof.provider, proof.model, proof.space_fingerprint,
            ))
        ):
            raise VectorSearchUnavailable("media_vector_space_unavailable")
        return cls(proof.provider, proof.model, proof.dimensions, proof.space_fingerprint)

    def query_vector(self, values: Sequence[float]) -> list[float]:
        """Validate and freeze the query in native precision before ranking."""
        try:
            if len(values) == self.dimensions and not any(isinstance(v, (bool, np.bool_)) for v in values):
                return [float(value) for value in _vector(values)]
        except (TypeError, ValueError, OverflowError):
            raise VectorSearchUnavailable("media_vector_query_invalid") from None
        raise VectorSearchUnavailable("media_vector_query_invalid")


@dataclass(frozen=True)
class VectorSearchSnapshot:
    """Immutable search and cache binding, in ascending Media ID order."""

    owner: str
    allowed_ids: tuple[int, ...]
    generations: tuple[VectorProof, ...]
    space: VectorSpace
    # What the source text looked like when it was last hashed against these proofs.
    sources: tuple[Any, ...] = field(default=(), compare=False, repr=False)


@contextmanager
def _native_read() -> Iterator[None]:
    """Distinguish an unavailable read from verified damage to stored rows."""
    try:
        yield
    except ChromaStorageError:
        raise
    except Exception:  # noqa: BLE001 - SDK and adapter exceptions can embed private documents.
        raise ChromaStorageError("media_vector_read_unavailable", retryable=True) from None


def page_size(collection: Any) -> int:
    """Respect the native client limit through either guarded or SDK collections."""
    with _native_read():
        client = getattr(collection, "_guard", None) or getattr(collection, "_client", collection)
        getter = getattr(client, "get_max_batch_size", None)
        limit = getter() if callable(getter) else getattr(client, "max_batch_size", 128)
    if type(limit) is not int or limit < 1:
        raise ChromaStorageError("media_vector_limit_invalid", retryable=False)
    return min(128, limit)


def _vector(values: Sequence[float], *, allow_zero: bool = False) -> np.ndarray:
    """Compare in native precision, including overflow and underflow to zero."""
    raw = np.asarray(values)
    if raw.ndim != 1 or not raw.size or raw.dtype.kind not in "iuf":
        raise ValueError("media_vector_invalid")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        vector: np.ndarray = raw.astype(np.float32, copy=False)
    if not np.isfinite(vector).all() or not (allow_zero or vector.any()):
        raise ValueError("media_vector_invalid")
    return vector


def vector_digest(rows: Iterable[Sequence[float]]) -> str:
    """Bind a proof to every value in chunk order. Presence and width cannot show a changed vector."""
    digest = hashlib.sha256()
    for values in rows:
        # Adding zero gives both signs of zero, which compare equal, the same bytes.
        digest.update((_vector(values) + 0.0).astype("<f4").tobytes())
    return digest.hexdigest()


def _validate_provenance(candidate: VectorCandidate, facts: VectorProvenance) -> None:
    """Check the binding and workspace-only ceilings before native mutation."""
    fields = (
        facts.media_uuid,
        facts.input_revision,
        facts.space_fingerprint,
        facts.job_uuid,
        facts.provider,
        candidate.model,
    )
    if (
        not all(isinstance(value, str) and value.strip() for value in fields)
        or candidate.generation < 1
        or type(facts.resource_authority) is not int
        or facts.resource_authority < 1
        or not 1 <= len(candidate.texts) <= 1024
        or len(facts.chunk_ids) != len(candidate.texts)
        or not all(isinstance(key, str) and key.strip() for key in facts.chunk_ids)
        or len(set(facts.chunk_ids)) != len(facts.chunk_ids)
    ):
        raise ValueError("media_vector_provenance_invalid")

    total = 0
    for i, key in enumerate(facts.chunk_ids):
        text = candidate.texts[i]
        if not isinstance(text, str) or not text.strip() or len(text) > 32768:
            raise ValueError("media_vector_input_invalid")
        size = len(text.encode("utf-8"))
        total += size
        metadata = candidate.metadatas[i]
        if (
            size > 32768
            or total > 4 * 1024 * 1024
            or not 1 <= len(candidate.embeddings[i]) <= 4096
            or type(metadata.get("chunk_index")) is not int
            or metadata["chunk_index"] != i
            or type(metadata.get("chunk_id")) not in (int, str)
            or str(metadata["chunk_id"]) != key
            or metadata.get("embedding_model") != candidate.model
            or metadata.get("embedding_provider") != facts.provider
        ):
            raise ValueError("media_vector_mapping_invalid")


def validate_candidate(candidate: VectorCandidate) -> None:
    """Reject malformed publication input without exposing text or vector data."""
    try:
        if (
            not isinstance(candidate.owner, str)
            or not candidate.owner.strip()
            or type(candidate.media_id) is not int
            or candidate.media_id < 1
            or type(candidate.generation) is not int
            or isinstance(candidate.texts, (str, bytes))
            or not len(candidate.texts) == len(candidate.metadatas) == len(candidate.embeddings)
        ):
            raise ValueError("media_vector_input_invalid")
        if candidate.provenance is not None:
            _validate_provenance(candidate, candidate.provenance)
        width = None
        for text, metadata, values in zip(candidate.texts, candidate.metadatas, candidate.embeddings, strict=True):
            if not isinstance(text, str) or metadata.get("media_id") != str(candidate.media_id):
                raise ValueError("media_vector_input_invalid")
            # A zero vector ranks nothing, so it cannot prove a workspace. Ordinary indexing keeps it.
            dimension = len(_vector(values, allow_zero=candidate.provenance is None))
            if width is not None and width != dimension:
                raise ValueError("media_vector_dimension_invalid")
            width = dimension
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError):
        raise ValueError("media_vector_candidate_invalid") from None


def _check_page(
    candidate: VectorCandidate,
    collection: Any,
    positions: dict[str, int],
    remaining: set[str],
    limit: int,
    **query: Any,
) -> int:
    """Consume each expected row once; neither get order nor counts imply identity."""
    with _native_read():
        rows = collection.get(include=["documents", "metadatas", "embeddings"], limit=limit, **query)

    if len(rows["ids"]) > limit:
        raise ValueError("media_vector_page_invalid")
    legacy = candidate.provenance is None
    for key, text, metadata, values in zip(
        rows["ids"], rows["documents"], rows["metadatas"], rows["embeddings"], strict=True
    ):
        remaining.remove(key)
        i = positions[key]
        # Native metadata types matter for filters (True, 1 and 1.0 compare equal in Python).
        if (
            text != candidate.texts[i]
            or json.dumps(metadata, sort_keys=True, allow_nan=False)
            != json.dumps(candidate.metadatas[i], sort_keys=True, allow_nan=False)
            or not np.array_equal(_vector(values, allow_zero=legacy), _vector(candidate.embeddings[i], allow_zero=legacy))
        ):
            raise ValueError("media_vector_row_invalid")
    return len(rows["ids"])


def verify_generation(candidate: VectorCandidate, collection: Any) -> VectorProof:
    """Verify exact ID and filtered views before the caller commits publication."""
    validate_candidate(candidate)
    from .media_vector_publication import media_embedding_collection

    try:
        identity = collection.id
        if (
            collection.name != media_embedding_collection(candidate.owner)
            or not isinstance(identity, (str, UUID))
            or not str(identity).strip()
        ):
            raise ValueError("media_vector_collection_invalid")
        size = page_size(collection)
        ids = candidate.ids
        positions = {key: i for i, key in enumerate(ids)}
        for start in range(0, len(ids), size):
            page = ids[start : start + size]
            pending = set(page)
            _check_page(candidate, collection, positions, pending, len(page), ids=page)
            if pending:
                raise ValueError("media_vector_missing")

        pending = set(ids)
        offset = 0
        while True:
            limit = min(size, len(pending) + 1)
            count = _check_page(
                candidate,
                collection,
                positions,
                pending,
                limit,
                where={"media_id": str(candidate.media_id)},
                offset=offset,
            )
            if count < limit:
                break
            offset += count
        if pending or collection.id != identity:
            raise ValueError("media_vector_incomplete")
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError):
        raise ChromaStorageError("media_vector_verification_failed", retryable=False) from None

    facts = candidate.provenance
    return VectorProof(
        media_id=candidate.media_id,
        generation=candidate.generation,
        collection_id=str(identity),
        media_uuid=facts.media_uuid if facts else "",
        input_revision=facts.input_revision if facts else "",
        space_fingerprint=facts.space_fingerprint if facts else "",
        job_uuid=facts.job_uuid if facts else "",
        resource_authority=facts.resource_authority if facts else 0,
        chunks=len(ids),
        verified_at=datetime.now(timezone.utc).isoformat(),
        valid=bool(ids) and facts is not None,
        provider=facts.provider if facts else "",
        model=candidate.model if facts else "",
        dimensions=len(candidate.embeddings[0]) if ids else 0,
        vector_digest=vector_digest(candidate.embeddings) if facts else "",
    )
