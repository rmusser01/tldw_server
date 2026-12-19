"""Content identity for owner-scoped A/B vector collections."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

from tldw_Server_API.app.core.DB_Management.embeddings_abtest_schemas import ABTestChunking, EmbeddingsABTestConfig
from tldw_Server_API.app.core.DB_Management.media_db.runtime.validation import MediaDbReadLike
from tldw_Server_API.app.core.testing import env_flag_enabled


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class CorpusSnapshot:
    """Texts used by the chunker and the digest of those exact reads, including omissions."""

    texts: tuple[tuple[int, str], ...]
    digest: str


def load_snapshot(
    config: EmbeddingsABTestConfig,
    media_db: MediaDbReadLike,
    user_id: str,
    *,
    before_read: Callable[[], object] | None = None,
) -> CorpusSnapshot:
    """Read and digest each source once, independent of arm count and selection order."""
    texts = []
    manifest: list[tuple[object, ...]] = []
    maximum = config.limits.max_docs if config.limits else None
    # Select the requested prefix before deduplication. Missing sources consume their slots.
    selected = sorted(set(config.media_ids)) if maximum is None else list(dict.fromkeys(config.media_ids[:maximum]))
    for mid in selected:
        if before_read is not None:
            before_read()
        item = media_db.get_media_by_id(mid)
        if not item or item.get("deleted") or item.get("is_trash"):
            manifest.append((mid, "missing"))
            continue
        raw = item.get("content")
        content = raw.get("content") if isinstance(raw, dict) else raw
        revision = [str(item.get(k) or "") for k in ("uuid", "version", "version_id", "content_hash")]
        if not content or (maximum is not None and not str(content).strip()):
            manifest.append((mid, "empty", revision))
            continue
        text = str(content)
        texts.append((mid, text))
        manifest.append((mid, "present", revision, hashlib.sha256(text.encode()).hexdigest()))

    # Never substitute synthetic queries for a deleted or unavailable selection.
    if not config.media_ids and env_flag_enabled("TESTING"):
        for index, query in enumerate(config.queries[:maximum]):
            if maximum is not None and not query.text.strip():
                continue
            mid = 100000 + index
            texts.append((mid, query.text))
            manifest.append((mid, "synthetic", hashlib.sha256(query.text.encode()).hexdigest()))
    if maximum is not None:
        # Reordered selections with the same effective corpus share one snapshot.
        texts.sort()
        manifest.sort()
    return CorpusSnapshot(tuple(texts), _digest([str(user_id), manifest]))


def collection_hash(
    config: EmbeddingsABTestConfig,
    arm_index: int,
    *,
    corpus_hash: str = "",
    revision: dict[str, str | None] | None = None,
) -> str:
    """Hash only embedding inputs. Never serialize credentials or retain endpoint URLs."""
    from tldw_Server_API.app.core.config import settings

    arm = config.arms[arm_index]
    embedding = settings.get("EMBEDDING_CONFIG") or {}
    endpoint = None
    if arm.provider.strip().lower() == "local_api":
        endpoint = settings.get("LOCAL_API_URL")
        if not endpoint and str(embedding.get("embedding_provider")).strip().lower() == "local_api":
            endpoint = embedding.get("embedding_api_url")
    # with_default_chunking fills the optional field on historical configurations.
    chunking = cast(ABTestChunking, config.with_default_chunking().chunking)
    return _digest(
        {
            "format": 2,
            "corpus": corpus_hash or sorted(config.media_ids),
            "chunking": chunking.model_dump(),
            "arm": arm.model_dump(),
            "revision": revision,
            "endpoint": str(endpoint or ""),
            "normalization": "l2-f32",
        }
    )


def matches_evidence(row: dict[str, Any], expected: dict[str, Any]) -> bool:
    """Require positive, consistent observed width and snapshot evidence for every reuse."""

    def decode(value):
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                return {}
        return value if isinstance(value, dict) else {}

    metadata = decode(row.get("metadata_json"))
    stats = decode(row.get("stats_json"))
    width = row.get("dimensions")
    return (
        type(width) is int
        and width > 0
        and type(metadata.get("embedding_dim")) is int
        and type(stats.get("embedding_dim")) is int
        and metadata.get("embedding_dim") == stats.get("embedding_dim") == width
        and expected["requested_dimensions"] in (None, width)
        and all(key in metadata and metadata[key] == value for key, value in expected.items())
    )
