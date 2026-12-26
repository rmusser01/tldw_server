"""Agentic execution helpers for RAG evidence assembly.

This module owns the agentic-only execution helpers: query decomposition,
deterministic tool-loop assembly, ephemeral chunk construction, and the
derived-evidence boundary.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import hashlib
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from fastapi import HTTPException
from loguru import logger

from tldw_Server_API.app.core.Chat.Chat_Deps import ChatAPIError
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
from tldw_Server_API.app.core.DB_Management.scope_context import get_scope, scoped_context
from tldw_Server_API.app.core.Embeddings.provider_resolution import (
    _embedding_model_from_config,
    _embedding_model_spec_from_config,
    _embedding_provider_from_config,
    _runtime_local_embedding_call_kwargs,
    embedding_call_target,
)
from tldw_Server_API.app.core.exceptions import EmbeddingInputError, LLMQuotaExceededError
from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import (
    BoundedDaemonPool,
    DaemonCapacityError,
    await_bounded_sync_call,
)
from tldw_Server_API.app.core.LLM_Calls.structured_output import (
    StructuredOutputOptions,
    parse_structured_output,
)
from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import ByokResolutionError
from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
    PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY,
)

from .agentic_tools import make_default_registry
from .evidence_models import DerivedEvidence, RetrievedEvidence
from .hyde import (
    _credential_base_url,
    _record_embedding_degraded,
    _resolve_runtime_embedding_call,
)
from .types import Document

# Expose AnswerGenerator at module level for tests/patching parity with the chunker.
AnswerGenerator: Any
try:
    from .generation import AnswerGenerator as _AnswerGenerator

    AnswerGenerator = _AnswerGenerator
except ImportError:
    AnswerGenerator = None


_INTRA_DOC_VEC_CACHE: dict[str, Any] = {}
# A cancelled planner or sync model retains its request slot until it actually exits.
_TOOL_CAPACITY = 4
_TOOL_ADMISSION = threading.BoundedSemaphore(_TOOL_CAPACITY)
_TOOL_WORKERS = BoundedDaemonPool(_TOOL_CAPACITY)
_PENDING_TOOL_TASKS: set[asyncio.Task] = set()
_SPAN_SEPARATOR = "\n\n---\n\n"
_EMBEDDING_SECRET_FIELD_MARKERS = (
    "api_key",
    "authorization",
    "cookie",
    "credential",
    "password",
    "secret",
    "token",
)


def _bounded_provider_failure_code(exc: BaseException) -> str:
    """Map a provider failure to a stable, non-sensitive metadata code."""
    code = str(getattr(exc, "code", "") or getattr(exc, "error_code", "") or "")
    if code in {
        "invalid_provider_credentials",
        "missing_provider_credentials",
        "provider_configuration_invalid",
        "credential_store_unavailable",
        "credential_scope_revoked",
    }:
        return code
    if getattr(exc, "status_code", None) in {401, 403}:
        return "invalid_provider_credentials"
    return "provider_unavailable"


def _record_planner_degraded(
    stage_metadata: dict[str, Any] | None,
    exc: BaseException,
) -> None:
    """Record planner trust independently from embedding-stage metadata."""
    if stage_metadata is None:
        return
    stage_metadata["planner"] = {
        "failure_code": _bounded_provider_failure_code(exc),
        "verification_available": False,
    }


def _scrub_embedding_secrets(value: Any) -> Any:
    """Remove secret-bearing fields from a defensive embedding-config copy."""
    if isinstance(value, dict):
        for key in list(value):
            normalized = str(key).strip().lower().replace("-", "_")
            if any(marker in normalized for marker in _EMBEDDING_SECRET_FIELD_MARKERS):
                value.pop(key, None)
            else:
                value[key] = _scrub_embedding_secrets(value[key])
        return value
    if isinstance(value, list):
        return [_scrub_embedding_secrets(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_scrub_embedding_secrets(item) for item in value)
    attributes = getattr(value, "__dict__", None)
    if isinstance(attributes, dict):
        for name in list(attributes):
            normalized = str(name).strip().lower().replace("-", "_")
            if any(marker in normalized for marker in _EMBEDDING_SECRET_FIELD_MARKERS):
                with contextlib.suppress(AttributeError, TypeError, ValueError):
                    delattr(value, name)
            else:
                _scrub_embedding_secrets(attributes[name])
    return value


def _embedding_config_snapshot(app_config: dict[str, Any], *, scrub_secrets: bool) -> dict[str, Any]:
    """Return the single embedding configuration used for resolution and dispatch."""
    raw = app_config.get("EMBEDDING_CONFIG") or app_config.get("embedding_config") or {}
    snapshot = copy.deepcopy(raw)
    if scrub_secrets:
        snapshot = _scrub_embedding_secrets(snapshot)
    return {"embedding_config": snapshot}


def _effective_embedding_model_id(
    app_config: dict[str, Any],
    model_id_override: str | None,
) -> str:
    """Return a stable identity for the exact configured embedding model."""
    raw = app_config.get("embedding_config") or app_config.get("EMBEDDING_CONFIG") or {}
    selected = str(model_id_override or raw.get("default_model_id") or "").strip()
    model_spec = _embedding_model_spec_from_config(app_config, model_id_override)
    model_name = (
        model_spec.get("model_name_or_path")
        if isinstance(model_spec, dict)
        else getattr(model_spec, "model_name_or_path", None)
    )
    return str(model_name or selected).strip()


def _effective_embedding_endpoint(
    app_config: dict[str, Any],
    model_id_override: str | None,
) -> str:
    """Return the configured endpoint from the selected embedding snapshot."""
    model_spec = _embedding_model_spec_from_config(app_config, model_id_override)
    for field_name in ("api_url", "base_url", "api_base_url", "endpoint"):
        value = (
            model_spec.get(field_name)
            if isinstance(model_spec, dict)
            else getattr(model_spec, field_name, None)
        )
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


@dataclass
class AgenticConfig:
    """Configuration for agentic execution and evidence assembly."""

    top_k_docs: int = 3
    window_chars: int = 1200
    max_tokens_read: int = 6000
    max_tool_calls: int = 8
    extractive_only: bool = True
    quote_spans: bool = True
    enable_tools: bool = False
    use_llm_planner: bool = False
    time_budget_sec: float | None = None
    cache_ttl_sec: int = 600
    debug_trace: bool = False
    enable_query_decomposition: bool = False
    subgoal_max: int = 3
    enable_semantic_within: bool = True
    semantic_dim: int = 2048
    enable_section_index: bool = True
    prefer_structural_anchors: bool = True
    enable_table_support: bool = True
    table_trigger_keywords: tuple[str, ...] = ("table", "figure", "tabular", "dataset")
    table_min_bar_count: int = 3
    agentic_enable_vlm_late_chunking: bool = False
    agentic_vlm_backend: str | None = None
    agentic_vlm_detect_tables_only: bool = True
    agentic_vlm_max_pages: int | None = None
    agentic_vlm_late_chunk_top_k_docs: int = 2
    agentic_use_provider_embeddings_within: bool = False
    agentic_provider_embedding_model_id: str | None = None
    adaptive_budgets: bool = True
    coverage_target: float = 0.8
    min_corroborating_docs: int = 2
    max_redundancy: float = 0.9
    enable_metrics: bool = True


_STRUCT_DB: Any = None
_STRUCT_DB_LOCK = threading.Lock()


def build_agentic_execution_context(
    *,
    resolved_request: Any,
    retrieval_plan: Any,
    payload_override: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Any]:
    """Build effective agentic payload/config from canonical request contracts."""
    effective_payload = dict(payload_override or getattr(resolved_request, "payload", {}) or {})
    effective_payload["sources"] = list(getattr(retrieval_plan, "sources", ()) or ())
    effective_payload["search_mode"] = getattr(retrieval_plan, "search_mode", "hybrid")
    effective_payload["top_k"] = getattr(retrieval_plan, "top_k", 10)
    effective_payload["min_score"] = getattr(retrieval_plan, "min_score", 0.0)
    effective_payload["index_namespace"] = getattr(retrieval_plan, "index_namespace", None)

    def _payload_bool(name: str, fallback: bool = False) -> bool:
        return bool(effective_payload.get(name, fallback))

    def _payload_int(name: str, fallback: int) -> int:
        raw = effective_payload.get(name, fallback)
        try:
            return int(raw)
        except (TypeError, ValueError):
            return fallback

    def _payload_float(name: str, fallback: float) -> float:
        raw = effective_payload.get(name, fallback)
        try:
            return float(raw)
        except (TypeError, ValueError):
            return fallback

    agentic_cfg = AgenticConfig(
        top_k_docs=max(1, _payload_int("agentic_top_k_docs", 3)),
        window_chars=max(200, _payload_int("agentic_window_chars", 1200)),
        max_tokens_read=max(500, _payload_int("agentic_max_tokens_read", 6000)),
        max_tool_calls=max(1, _payload_int("agentic_max_tool_calls", 8)),
        extractive_only=_payload_bool("agentic_extractive_only", True),
        quote_spans=_payload_bool("agentic_quote_spans", True),
        enable_tools=_payload_bool("agentic_enable_tools", False),
        use_llm_planner=_payload_bool("agentic_use_llm_planner", False),
        time_budget_sec=effective_payload.get("agentic_time_budget_sec"),
        cache_ttl_sec=max(1, _payload_int("agentic_cache_ttl_sec", 600)),
        debug_trace=_payload_bool("agentic_debug_trace", False)
        or _payload_bool("debug_mode", False),
        enable_query_decomposition=_payload_bool("agentic_enable_query_decomposition", False),
        subgoal_max=max(1, _payload_int("agentic_subgoal_max", 3)),
        enable_semantic_within=_payload_bool("agentic_enable_semantic_within", True),
        enable_section_index=_payload_bool("agentic_enable_section_index", True),
        prefer_structural_anchors=_payload_bool("agentic_prefer_structural_anchors", True),
        enable_table_support=_payload_bool("agentic_enable_table_support", True),
        agentic_enable_vlm_late_chunking=_payload_bool("agentic_enable_vlm_late_chunking", False),
        agentic_vlm_backend=effective_payload.get("agentic_vlm_backend"),
        agentic_vlm_detect_tables_only=_payload_bool("agentic_vlm_detect_tables_only", True),
        agentic_vlm_max_pages=effective_payload.get("agentic_vlm_max_pages"),
        agentic_vlm_late_chunk_top_k_docs=max(1, _payload_int("agentic_vlm_late_chunk_top_k_docs", 2)),
        agentic_use_provider_embeddings_within=_payload_bool(
            "agentic_use_provider_embeddings_within", False
        ),
        agentic_provider_embedding_model_id=effective_payload.get("agentic_provider_embedding_model_id"),
        adaptive_budgets=_payload_bool("agentic_adaptive_budgets", True),
        coverage_target=_payload_float("agentic_coverage_target", 0.8),
        min_corroborating_docs=max(1, _payload_int("agentic_min_corroborating_docs", 2)),
        max_redundancy=_payload_float("agentic_max_redundancy", 0.9),
        enable_metrics=_payload_bool("agentic_enable_metrics", True),
    )

    return effective_payload, agentic_cfg


def _now() -> float:
    return time.monotonic()


def _keyword_terms(query: str) -> list[str]:
    terms = [term.lower() for term in re.findall(r"[A-Za-z0-9_-]{3,}", query or "")]
    seen: set[str] = set()
    out: list[str] = []
    for term in terms:
        if term not in seen:
            out.append(term)
            seen.add(term)
    return out[:12]


def _heading_spans(text: str, stopped: threading.Event | None = None) -> list[tuple[str, int, int]]:
    """Find heading boundaries at exact offsets in the original source."""
    lines = text.splitlines(keepends=True)
    headings: list[tuple[str, int]] = []
    position = 0
    for index, raw in enumerate(lines):
        if stopped is not None and stopped.is_set():
            return []
        line = raw.strip()
        marker = re.match(r"^(?:#{1,6}|\d+[.)])\s+(.+)", line)
        underline = lines[index + 1].strip() if index + 1 < len(lines) else ""
        if marker:
            headings.append((marker.group(1), position))
        elif line and (
            (underline and len(underline) >= min(3, len(line)) and set(underline) <= {"=", "-"})
            or (3 <= len(line) <= 80 and line.isupper())
        ):
            headings.append((line, position))
        position += len(raw)
    ends = [start for _, start in headings[1:]] + [len(text)]
    return [(title, start, end) for (title, start), end in zip(headings, ends)]


def _split_headings_and_paragraphs(
    text: str, stopped: threading.Event | None = None
) -> tuple[list[tuple[str, int, int]], list[tuple[int, int]]]:
    sections = _heading_spans(text, stopped)
    paragraphs: list[tuple[int, int]] = []
    start = 0
    for match in re.finditer(r"(?:\r\n|\r(?!\n)|\n)[ \t]*(?:\r\n|\r|\n)", text):
        if stopped is not None and stopped.is_set():
            return [], []
        end = match.start()
        if end > start:
            paragraphs.append((start, end))
        start = match.end()
    if start < len(text):
        paragraphs.append((start, len(text)))
    return sections, paragraphs


def _hash_embed(text: str, dim: int = 2048, stopped: threading.Event | None = None) -> np.ndarray:
    vector = np.zeros(dim, dtype=np.float32)
    if not text:
        return vector
    for token in re.finditer(r"[A-Za-z0-9_-]{2,}", text.lower()):
        if stopped is not None and stopped.is_set():
            break
        digest = hashlib.md5(token.group().encode("utf-8"), usedforsecurity=False).hexdigest()
        vector[int(digest, 16) % dim] += 1.0
    norm = np.linalg.norm(vector)
    if norm > 0:
        vector /= norm
    return vector


def _find_spans(text: str, terms: list[str], max_spans: int = 6, window: int = 300) -> list[tuple[int, int]]:
    if not text:
        return []

    lowered = text.lower()
    hits: list[tuple[int, int]] = []
    for term in terms:
        start = 0
        while True:
            idx = lowered.find(term, start)
            if idx == -1:
                break
            left = max(0, idx - window)
            right = min(len(text), idx + len(term) + window)
            hits.append((left, right))
            start = idx + len(term)
            if len(hits) >= max_spans * 3:
                break
        if len(hits) >= max_spans * 3:
            break

    if not hits:
        return [(0, min(len(text), window * 2))]

    hits.sort(key=lambda span: span[0])
    merged: list[tuple[int, int]] = []
    for start, end in hits:
        if not merged or start > merged[-1][1] + 20:
            merged.append((start, end))
        else:
            prev_start, prev_end = merged[-1]
            merged[-1] = (prev_start, max(prev_end, end))

    merged.sort(key=lambda span: (span[1] - span[0]), reverse=True)
    return sorted(merged[:max_spans], key=lambda span: span[0])


def _should_use_structure_index(default: bool = True) -> bool:
    try:
        from tldw_Server_API.app.core.config import rag_enable_structure_index

        return bool(rag_enable_structure_index(default=default))
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        return default


def _get_media_db_for_structure() -> Any:
    """Return a MediaDatabase instance bound to the configured content backend."""
    global _STRUCT_DB
    with _STRUCT_DB_LOCK:
        if _STRUCT_DB is not None:
            return _STRUCT_DB

        try:
            from tldw_Server_API.app.core.config import load_comprehensive_config as _load_cfg
            from tldw_Server_API.app.core.DB_Management.content_backend import get_content_backend as _get_cb
            from tldw_Server_API.app.core.DB_Management.media_db.api import (
                create_media_database,
            )

            cfg = _load_cfg()
            backend = _get_cb(cfg) if cfg else None
            if backend is None:
                return None

            _STRUCT_DB = create_media_database(
                "agentic_toolbox",
                db_path=":memory:",
                backend=backend,
            )
        except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError):
            return None
        return _STRUCT_DB


def _lookup_section_from_structure_index(doc: Document, heading: str) -> tuple[int, int] | None:
    if not heading or not _should_use_structure_index():
        return None

    metadata = doc.metadata if isinstance(doc.metadata, dict) else {}
    media_id = metadata.get("media_id")
    if media_id is None:
        return None

    try:
        db = _get_media_db_for_structure()
        if db is None:
            return None
        result = db.lookup_section_by_heading(int(str(media_id)), heading)
    except DatabaseError as exc:
        logger.warning(
            "Structure index lookup failed for document_id={} section_title={}: {}",
            doc.id,
            heading,
            exc,
        )
        return None
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return None

    if not isinstance(result, tuple) or len(result) < 2:
        return None

    start = int(result[0])
    end = int(result[1])
    if 0 <= start < end:
        return (start, end)
    return None


def build_agentic_derived_evidence(
    *,
    retrieved_evidence: RetrievedEvidence,
    synthetic_chunk: Any,
    derived_from_document_ids: Sequence[str],
    coarse_docs_window: Sequence[Any],
) -> DerivedEvidence:
    metadata = dict(retrieved_evidence.metadata)
    metadata["coarse_docs"] = list(coarse_docs_window)
    return DerivedEvidence(
        retrieved=retrieved_evidence,
        documents=[*retrieved_evidence.documents, synthetic_chunk],
        metadata=metadata,
        citations=list(metadata.get("chunk_citations", []) or []),
        verification_report=metadata.get("verification_report"),
        derived_from_document_ids=tuple(str(document_id) for document_id in derived_from_document_ids),
    )


class _EvidenceBudget:
    """Keep printable source spans and separators inside the four-character token estimate."""

    def __init__(self, cfg: Any):
        self.remaining = max(0, int(cfg.max_tokens_read)) * 4
        self.spans: list[tuple[Document, int, int]] = []

    @property
    def available(self) -> int:
        return self.remaining - (len(_SPAN_SEPARATOR) if self.spans else 0)

    def append(self, doc: Document, start: int, end: int) -> str:
        text = doc.content or ""
        start = max(0, start)
        end = min(len(text), end, start + max(0, self.available))
        source = text[start:end]
        snippet = source.strip()
        if not snippet:
            return ""
        start += len(source) - len(source.lstrip())
        self.remaining = self.available - len(snippet)
        self.spans.append((doc, start, start + len(snippet)))
        return snippet

    def render(self, toolbox=None) -> tuple[str, list[dict[str, Any]]]:
        parts, provenance = [], []
        for doc, start, end in self.spans:
            snippet = doc.content[start:end]
            parts.append(snippet)
            span = {
                "document_id": doc.id,
                "title": (doc.metadata or {}).get("title"),
                "start": start,
                "end": end,
                "snippet_preview": snippet[:120],
            }
            if toolbox is not None:
                span["section_title"] = toolbox.section_title_for(doc, start)
            provenance.append(span)
        return _SPAN_SEPARATOR.join(parts), provenance


def _fallback(docs: list[Document], cfg: Any) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    budget = _EvidenceBudget(cfg)
    if docs:
        budget.append(docs[0], 0, cfg.window_chars)
    text, provenance = budget.render()
    return text, provenance, []


def assemble_ephemeral_chunk(
    docs: list[Document],
    query: str,
    cfg: Any,
) -> tuple[str, list[dict[str, Any]]]:
    terms = _keyword_terms(query)
    budget = _EvidenceBudget(cfg)
    for doc in docs[: max(1, cfg.top_k_docs)]:
        if budget.available <= 0:
            break
        text = doc.content or ""
        for start, end in _find_spans(text, terms, max_spans=4, window=cfg.window_chars // 4):
            snippet = budget.append(doc, start, end)
            if snippet and getattr(cfg, "enable_metrics", False):
                with contextlib.suppress(ImportError, AttributeError, RuntimeError, TypeError, ValueError):
                    from tldw_Server_API.app.core.Metrics.metrics_manager import increment_counter, observe_histogram

                    observe_histogram("agentic_span_length_chars", float(len(snippet)), labels={"phase": "assemble"})
                    increment_counter(
                        "span_bytes_read_total", float(len(snippet.encode("utf-8"))), labels={"tool": "heuristic"}
                    )
            if budget.available <= 0:
                break
    return budget.render() if budget.spans else _fallback(docs, cfg)[:2]


class AgenticToolbox:
    """Deterministic tool primitives used by the tool loop."""

    def __init__(
        self,
        docs: list[Document],
        cfg: Any,
        *,
        query: str = "",
        embedding_app_config: dict[str, Any] | None = None,
        embedding_provider: str | None = None,
        embedding_model_id: str = "",
        embedding_call_kwargs: dict[str, Any] | None = None,
        provider_embeddings_allowed: bool = True,
        stage_metadata: dict[str, Any] | None = None,
        stopped: threading.Event | None = None,
    ):
        self.docs = docs
        self.cfg = cfg
        self.query = query
        self.embedding_app_config = embedding_app_config or {"embedding_config": {}}
        self.embedding_provider = str(embedding_provider or "").strip().lower()
        self.embedding_model_id = str(embedding_model_id or "").strip()
        self.embedding_call_kwargs = embedding_call_kwargs or {}
        self.provider_embeddings_allowed = provider_embeddings_allowed
        self.stage_metadata = stage_metadata
        self.provider_embedding_used = False
        self.stopped = stopped or threading.Event()
        self.cache_updates: dict[str, Any] = {}
        self._goal_vectors: dict[str, Any] = {}
        self._sections: dict[str, list[tuple[str, int, int]]] = {}
        self._paragraphs: dict[str, list[tuple[int, int]]] = {}
        self._para_vecs: dict[str, list[Any]] = {}
        self._query_vecs: dict[str, Any] = {}
        if getattr(cfg, "enable_section_index", True) or getattr(cfg, "enable_semantic_within", True):
            self._build_indexes()
            if stopped is None:
                _INTRA_DOC_VEC_CACHE.update(self.cache_updates)

    def _build_indexes(self) -> None:
        for doc in self.docs:
            if self.stopped.is_set():
                break
            text = doc.content or ""
            sections, paragraphs = _split_headings_and_paragraphs(text, self.stopped)
            self._sections[doc.id] = sections
            self._paragraphs[doc.id] = paragraphs
            if getattr(self.cfg, "enable_semantic_within", True):
                if (
                    getattr(self.cfg, "agentic_use_provider_embeddings_within", False)
                    and self.provider_embeddings_allowed
                ):
                    try:
                        endpoint = str(
                            _credential_base_url(self.embedding_call_kwargs.get(PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY))
                            or self.embedding_call_kwargs.get("base_url_override")
                            or _effective_embedding_endpoint(
                                self.embedding_app_config,
                                getattr(self.cfg, "agentic_provider_embedding_model_id", None),
                            )
                            or ""
                        )
                        endpoint_identity = hashlib.sha256(endpoint.encode("utf-8")).hexdigest() if endpoint else ""
                        spec = _embedding_model_spec_from_config(
                            self.embedding_app_config, self.cfg.agentic_provider_embedding_model_id
                        )
                        dimensions = (
                            spec.get("dimensions") if isinstance(spec, dict) else getattr(spec, "dimensions", None)
                        )
                        key = (
                            f"{doc.id}|{len(text)}|{hash(text)}|"
                            f"{self.embedding_provider}|{self.embedding_model_id}|"
                            f"{endpoint_identity}|{self.cfg.agentic_provider_embedding_model_id}|{dimensions}|prov"
                        )
                        cache_allowed = (
                            self.embedding_call_kwargs.get("credentials_resolved") is not True
                            and PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY not in self.embedding_call_kwargs
                        )
                        cached = _INTRA_DOC_VEC_CACHE.get(key) if cache_allowed else None
                        if cached is not None:
                            from tldw_Server_API.app.core.Embeddings.provider_runtime import (
                                _refuse_admin_denied_provider,
                            )

                            # Cached vectors still require the same current model policy as a fresh batch.
                            provider, model, _, _ = embedding_call_target(
                                self.embedding_app_config, self.cfg.agentic_provider_embedding_model_id
                            )
                            _refuse_admin_denied_provider(provider, model)
                            cached_query, query_vector, paragraphs_vectors = cached
                            if cached_query == self.query:
                                self._goal_vectors[self.query] = query_vector
                            if self.query not in self._goal_vectors:
                                self._goal_vectors[self.query] = self._embed([self.query])[0]
                            self._query_vecs[doc.id] = self._goal_vectors[self.query]
                            self._para_vecs[doc.id] = paragraphs_vectors
                        else:
                            vectors = self._embed([self.query] + [text[start:end] for start, end in paragraphs])
                            self._query_vecs[doc.id] = self._goal_vectors[self.query] = vectors[0]
                            self._para_vecs[doc.id] = vectors[1:]
                        if cache_allowed:
                            self.cache_updates[key] = (self.query, self._query_vecs[doc.id], self._para_vecs[doc.id])
                        continue
                    except (
                        HTTPException,  # an admin denial: recorded with its code, never swallowed silently
                        EmbeddingInputError,
                        ImportError,
                        AttributeError,
                        ConnectionError,
                        OSError,
                        RuntimeError,
                        TypeError,
                        ValueError,
                        TimeoutError,
                    ) as exc:
                        _record_embedding_degraded(self.stage_metadata, exc)
                        self.provider_embeddings_allowed = False
                if self.stopped.is_set():
                    break
                self._para_vecs[doc.id] = self._hash_paragraphs(doc)

    def _embed(self, texts: list[str]) -> list[np.ndarray]:
        from tldw_Server_API.app.core.Embeddings import provider_runtime

        if self.stopped.is_set():
            raise TimeoutError("Agentic indexing stopped")
        provider, model, api_key, api_url = embedding_call_target(
            self.embedding_app_config, self.cfg.agentic_provider_embedding_model_id
        )
        kwargs = self.embedding_call_kwargs
        # A scoped snapshot is scrubbed of secrets: the key and endpoint resolved in the async frame replace its own.
        if "api_key_override" in kwargs:
            api_key = kwargs["api_key_override"]
        if "base_url_override" in kwargs:
            api_url = kwargs["base_url_override"]
        rows = provider_runtime.create_embeddings_batch_blocking(
            texts,
            provider,
            model,
            api_key=api_key,
            api_url=api_url,
            cache_scope_sensitive=kwargs.get("credentials_resolved") is True,
            credentials=kwargs.get(PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY),
        )
        vectors = np.asarray(rows, dtype=np.float32)
        if vectors.ndim != 2 or len(vectors) != len(texts) or not vectors.shape[1] or not np.isfinite(vectors).all():
            raise ValueError("Invalid paragraph embedding batch")
        self.provider_embedding_used = True
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return list(vectors / np.where(norms > 0, norms, 1))

    def _hash_paragraphs(self, doc: Document) -> list[np.ndarray]:
        vectors = []
        for start, end in self._paragraphs[doc.id]:
            if self.stopped.is_set():
                break
            vectors.append(_hash_embed(doc.content[start:end], self.cfg.semantic_dim, self.stopped))
        return vectors

    def search_within(self, doc: Document, query: str, max_hits: int = 8, window: int = 300) -> list[tuple[int, int]]:
        if doc.id not in self._para_vecs:
            return _find_spans(doc.content or "", _keyword_terms(query), max_spans=max_hits, window=window)
        vectors = self._para_vecs[doc.id]
        if not vectors or self.stopped.is_set():
            return []
        query_vector = None
        if doc.id in self._query_vecs and self.provider_embeddings_allowed:
            try:
                if query not in self._goal_vectors:
                    self._goal_vectors[query] = self._embed([query])[0]
                candidate = self._goal_vectors[query]
                if candidate.shape != vectors[0].shape:
                    raise ValueError("Embedding query and paragraph dimensions differ")
                query_vector = candidate
            except (
                HTTPException,
                EmbeddingInputError,
                ImportError,
                AttributeError,
                ConnectionError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as exc:
                _record_embedding_degraded(self.stage_metadata, exc)
                self.provider_embeddings_allowed = False
        if query_vector is None:
            if doc.id in self._query_vecs:
                del self._query_vecs[doc.id]
                self._para_vecs[doc.id] = vectors = self._hash_paragraphs(doc)
            query_vector = _hash_embed(query, self.cfg.semantic_dim, self.stopped)
        scores = [float(np.dot(query_vector, vector)) for vector in vectors]
        ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:max_hits]
        return [self._paragraphs[doc.id][index] for index in ranked]

    def open_section(self, doc: Document, heading: str) -> tuple[int, int] | None:
        structure_span = _lookup_section_from_structure_index(doc, heading)
        if structure_span is not None:
            return structure_span

        sections = self._sections.get(doc.id)
        if sections is None:
            sections = _heading_spans(doc.content or "")
        return next(((start, end) for title, start, end in sections if heading.lower() in title.lower()), None)

    def expand_window(self, doc: Document, start: int, end: int, delta: int = 200) -> tuple[int, int]:
        text = doc.content or ""
        return (max(0, start - delta), min(len(text), end + delta))

    def quote_spans(self, doc: Document, spans: list[tuple[int, int]]) -> list[str]:
        text = doc.content or ""
        return [text[start:end] for start, end in spans]

    def section_title_for(self, doc: Document, start: int) -> str | None:
        for title, section_start, section_end in self._sections.get(doc.id) or []:
            if section_start <= start < section_end:
                return title
        return None

    def looks_table(self, text: str) -> bool:
        if not text:
            return False
        bars = text.count("|")
        tabs = text.count("\t")
        nums = len(re.findall(r"\d", text))
        return bars >= int(getattr(self.cfg, "table_min_bar_count", 3) or 3) or tabs >= 2 or (nums >= 10 and ("|" in text or "\t" in text))


def decompose_query(query: str, cfg: Any) -> list[str]:
    q = (query or "").strip()
    if not q:
        return []
    parts = re.split(r"\b(?:and then|then|and|,|;|\?)\b", q, flags=re.IGNORECASE)
    subgoals = [part.strip() for part in parts if part and len(part.strip()) >= 3]
    max_subgoals = int(getattr(cfg, "subgoal_max", 0) or 0)
    if max_subgoals and len(subgoals) > max_subgoals:
        subgoals = subgoals[:max_subgoals]
    return subgoals or [q]


async def tool_loop(
    docs: list[Document],
    query: str,
    cfg: Any,
    *,
    credential_runtime: Any = None,
    stage_metadata: dict[str, Any] | None = None,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Bound all tool work from admission through final evidence publication."""
    deadline = _now() + cfg.time_budget_sec if cfg.time_budget_sec is not None else None
    eligible = docs[: max(1, cfg.top_k_docs)]
    if not eligible or cfg.max_tokens_read <= 0:
        return "", [], []
    admission = _TOOL_ADMISSION
    if not admission.acquire(blocking=False):
        if stage_metadata is not None:
            stage_metadata["tool_status"] = "capacity_exhausted"
        return _fallback(eligible, cfg)
    stopped = threading.Event()
    local_metadata: dict[str, Any] = {}
    task = asyncio.create_task(
        _run_tool_loop(eligible, query, cfg, credential_runtime, local_metadata, stopped, deadline)
    )
    task.add_done_callback(lambda _: admission.release())
    try:
        done, _ = await asyncio.wait({task}, timeout=max(0, deadline - _now()) if deadline is not None else None)
        if task in done and (deadline is None or _now() < deadline):
            result, cache_updates = task.result()
            _INTRA_DOC_VEC_CACHE.update(cache_updates)
            if stage_metadata is not None:
                stage_metadata.update(local_metadata)
            return result
        reason = "time_budget_exhausted"
    except DaemonCapacityError:
        reason = "capacity_exhausted"
    finally:
        stopped.set()
        if not task.done():
            _PENDING_TOOL_TASKS.add(task)
            task.cancel()
            task.add_done_callback(_forget_tool_task)
        elif not task.cancelled():
            task.exception()
    if stage_metadata is not None:
        stage_metadata["tool_status"] = reason
    return _fallback(eligible, cfg)


def _forget_tool_task(task: asyncio.Task) -> None:
    _PENDING_TOOL_TASKS.discard(task)
    if not task.cancelled():
        task.exception()


def _embedding_setup(cfg: AgenticConfig, scoped: bool):
    # Importing the provider registry can itself perform substantial cold setup.
    from tldw_Server_API.app.core.Embeddings.Embeddings_Server.Embeddings_Create import get_embedding_config

    config = get_embedding_config()
    override = cfg.agentic_provider_embedding_model_id
    provider = _embedding_provider_from_config(config, override)
    kwargs = {}
    if scoped and provider in {"local", "local_api"}:
        kwargs = _runtime_local_embedding_call_kwargs(config, provider, override)
    snapshot = _embedding_config_snapshot(config, scrub_secrets=scoped)
    if scoped and provider not in {"openai", "local", "local_api"}:
        kwargs = _runtime_local_embedding_call_kwargs(snapshot, provider, override)
    return (
        snapshot,
        provider,
        _effective_embedding_model_id(config, override),
        _embedding_model_from_config(config, override),
        kwargs,
    )


async def _tool_worker(operation: Callable[[], Any], *, on_cancel_result=None) -> Any:
    # Copy the database authorization scope, not request-owned connection contexts.
    scope = get_scope()

    def run():
        if scope is None:
            return operation()
        with scoped_context(**asdict(scope)):
            return operation()

    return await await_bounded_sync_call(
        run,
        pool=_TOOL_WORKERS,
        exhaustion_message="Agentic worker capacity exhausted",
        on_cancel_result=on_cancel_result,
    )


async def _run_tool_loop(
    docs: list[Document],
    query: str,
    cfg: AgenticConfig,
    credential_runtime: Any,
    stage_metadata: dict[str, Any],
    stopped: threading.Event,
    deadline: float | None,
) -> tuple[tuple[str, list[dict[str, Any]], list[dict[str, Any]]], dict[str, Any]]:
    embedding_call_kwargs: dict[str, Any] = {}
    embedding_app_config: dict[str, Any] = {"embedding_config": {}}
    embedding_provider: str | None = None
    embedding_model_id = ""
    handle = None
    provider_embeddings_allowed = True
    if cfg.agentic_use_provider_embeddings_within and cfg.enable_semantic_within:
        try:
            (
                embedding_app_config,
                embedding_provider,
                embedding_model_id,
                model,
                embedding_call_kwargs,
            ) = await _tool_worker(lambda: _embedding_setup(cfg, credential_runtime is not None))
            if credential_runtime is not None and embedding_provider == "openai":
                handle, embedding_call_kwargs = await _resolve_runtime_embedding_call(
                    credential_runtime, embedding_provider, model
                )
        except (asyncio.CancelledError, DaemonCapacityError):
            raise
        except (
            ByokResolutionError,
            AttributeError,
            ConnectionError,
            ImportError,
            OSError,
            RuntimeError,
            TimeoutError,
            TypeError,
            ValueError,
        ) as exc:
            _record_embedding_degraded(stage_metadata, exc)
            provider_embeddings_allowed = False

    def build():
        return AgenticToolbox(
            docs,
            cfg,
            query=query,
            embedding_app_config=embedding_app_config,
            embedding_provider=embedding_provider,
            embedding_model_id=embedding_model_id,
            embedding_call_kwargs=embedding_call_kwargs,
            provider_embeddings_allowed=provider_embeddings_allowed,
            stage_metadata=stage_metadata,
            stopped=stopped,
        )

    async def mark_provider_use(toolbox: AgenticToolbox) -> None:
        if handle is not None and toolbox.provider_embedding_used:
            await credential_runtime.mark_used(handle)

    tb = await _tool_worker(build, on_cancel_result=mark_provider_use)
    await mark_provider_use(tb)

    def time_left() -> bool:
        return not stopped.is_set() and (deadline is None or _now() < deadline)

    planned_headings: list[str] = []
    planned_terms: list[str] = []
    if getattr(cfg, "use_llm_planner", False) and time_left():
        try:
            planner_cls = AnswerGenerator
            if planner_cls is None:
                raise RuntimeError("AnswerGenerator is unavailable")
            planner_kwargs: dict[str, Any] = {"model": None}
            if credential_runtime is not None:
                planner_kwargs["credential_runtime"] = credential_runtime
            planner = await _tool_worker(lambda: planner_cls(**planner_kwargs))
            if not time_left():
                return _fallback(docs, cfg), {}
            gen = await planner.generate(query=query, context="", prompt_template="default", max_tokens=200)
            text = gen.get("answer", "") if isinstance(gen, dict) else str(gen)
            payload = parse_structured_output(
                text,
                options=StructuredOutputOptions(parse_mode="lenient", strip_think_tags=True),
            )
            obj: dict[str, Any] | None = None
            if isinstance(payload, dict):
                obj = payload
            elif isinstance(payload, list):
                for item in payload:
                    if isinstance(item, dict):
                        obj = item
                        break
            if obj is not None:
                if isinstance(obj.get("headings"), list):
                    planned_headings = [str(item)[:80] for item in obj["headings"]][:5]
                if isinstance(obj.get("keywords"), list):
                    planned_terms = [str(item)[:40] for item in obj["keywords"]][:8]
        except DaemonCapacityError:
            raise
        except (ByokResolutionError, ChatAPIError, LLMQuotaExceededError) as exc:
            _record_planner_degraded(stage_metadata, exc)
            planned_headings = []
            planned_terms = []
        except (ImportError, AttributeError, ConnectionError, RuntimeError, TypeError, ValueError, TimeoutError):
            planned_headings = []
            planned_terms = []

    if not time_left():
        return _fallback(docs, cfg), {}
    result = await _tool_worker(lambda: _select_spans(tb, docs, query, cfg, planned_terms, planned_headings, time_left))
    return result, tb.cache_updates


def _select_spans(
    tb: AgenticToolbox,
    docs: list[Document],
    query: str,
    cfg: AgenticConfig,
    planned_terms: list[str],
    planned_headings: list[str],
    time_left: Callable[[], bool],
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    registry = make_default_registry(tb)
    budget = _EvidenceBudget(cfg)
    max_steps = min(100, max(1, int(cfg.max_tool_calls)))
    assembled = budget.spans
    steps = 0
    tool_trace: list[dict[str, Any]] = []
    subgoals = decompose_query(query, cfg) if getattr(cfg, "enable_query_decomposition", False) else [query]

    def _compute_progress_metrics() -> dict[str, Any]:
        coverage = 0.0
        unique_docs = 0
        redundancy = 0.0
        try:
            terms = _keyword_terms(query)
            assembled_text = "\n".join([(doc.content or "")[start:end] for doc, start, end in assembled])
            term_hits = sum(1 for term in terms if term.lower() in (assembled_text or "").lower())
            coverage = term_hits / max(1, len(terms))
            unique_docs = len({getattr(doc, "id", "") for doc, _, _ in assembled})
            raw = 0
            merged = 0
            per_doc: dict[str, list[tuple[int, int]]] = {}
            for doc, start, end in assembled:
                per_doc.setdefault(getattr(doc, "id", ""), []).append((int(start), int(end)))
            for ranges in per_doc.values():
                ranges = sorted(ranges, key=lambda span: span[0])
                raw += sum(end - start for start, end in ranges)
                merged_ranges: list[tuple[int, int]] = []
                for start, end in ranges:
                    if not merged_ranges or start > merged_ranges[-1][1]:
                        merged_ranges.append((start, end))
                    else:
                        prev_start, prev_end = merged_ranges[-1]
                        merged_ranges[-1] = (prev_start, max(prev_end, end))
                merged += sum(end - start for start, end in merged_ranges)
            redundancy = 1.0 - (merged / max(1, raw))
        except (TypeError, ValueError, AttributeError):
            pass
        return {"coverage": coverage, "unique_docs": unique_docs, "redundancy": redundancy}

    for goal in subgoals:
        if budget.available <= 0 or steps >= max_steps or not time_left():
            break
        for doc in docs:
            if budget.available <= 0 or steps >= max_steps or not time_left():
                break
            local_query = " ".join([goal] + planned_terms) if planned_terms else goal

            t0 = time.time()
            search = registry.get("search_within")
            hits = search(doc, local_query, max_hits=4, window=int(getattr(cfg, "window_chars", 1200) / 4)) if search else tb.search_within(doc, local_query, max_hits=4, window=int(getattr(cfg, "window_chars", 1200) / 4))
            t1 = time.time()
            if getattr(cfg, "enable_metrics", False):
                with contextlib.suppress(ImportError, AttributeError, RuntimeError, TypeError, ValueError):
                    from tldw_Server_API.app.core.Metrics.metrics_manager import increment_counter, observe_histogram

                    increment_counter("agentic_tool_calls_total", 1, labels={"tool": "search_within"})
                    observe_histogram("agentic_tool_duration_seconds", (t1 - t0), labels={"tool": "search_within"})

            if getattr(cfg, "enable_table_support", True) and any(keyword in local_query.lower() for keyword in getattr(cfg, "table_trigger_keywords", ())):
                hits = sorted(hits, key=lambda rng: int(not tb.looks_table((doc.content or "")[rng[0]:rng[1]])))

            if not hits and planned_headings:
                for heading in planned_headings[:3]:
                    t0 = time.time()
                    open_section = registry.get("open_section")
                    section = open_section(doc, heading) if open_section else tb.open_section(doc, heading)
                    t1 = time.time()
                    if getattr(cfg, "enable_metrics", False):
                        with contextlib.suppress(ImportError, AttributeError, RuntimeError, TypeError, ValueError):
                            from tldw_Server_API.app.core.Metrics.metrics_manager import (
                                increment_counter,
                                observe_histogram,
                            )

                            increment_counter("agentic_tool_calls_total", 1, labels={"tool": "open_section"})
                            observe_histogram("agentic_tool_duration_seconds", (t1 - t0), labels={"tool": "open_section"})
                    if section:
                        hits = [section]
                        break

            for start, end in hits:
                if steps >= max_steps or not time_left():
                    break
                t0 = time.time()
                expand_window = registry.get("expand_window")
                expanded_start, expanded_end = (
                    expand_window(doc, start, end, delta=100)
                    if expand_window
                    else tb.expand_window(doc, start, end, delta=100)
                )
                t1 = time.time()
                if getattr(cfg, "enable_metrics", False):
                    with contextlib.suppress(ImportError, AttributeError, RuntimeError, TypeError, ValueError):
                        from tldw_Server_API.app.core.Metrics.metrics_manager import (
                            increment_counter,
                            observe_histogram,
                        )

                        increment_counter("agentic_tool_calls_total", 1, labels={"tool": "expand_window"})
                        observe_histogram("agentic_tool_duration_seconds", (t1 - t0), labels={"tool": "expand_window"})
                steps += 1
                snippet = budget.append(doc, expanded_start, expanded_end)
                if not snippet:
                    continue
                _, expanded_start, expanded_end = assembled[-1]
                if getattr(cfg, "enable_metrics", False):
                    with contextlib.suppress(ImportError, AttributeError, RuntimeError, TypeError, ValueError):
                        from tldw_Server_API.app.core.Metrics.metrics_manager import (
                            increment_counter,
                            observe_histogram,
                        )

                        observe_histogram("agentic_span_length_chars", float(len(snippet)), labels={"phase": "tool"})
                        increment_counter("span_bytes_read_total", float(len(snippet.encode("utf-8"))), labels={"tool": "expand_window"})
                if getattr(cfg, "debug_trace", False):
                    tool_trace.append(
                        {
                            "tool": "expand_window",
                            "doc_id": getattr(doc, "id", ""),
                            "start": int(expanded_start),
                            "end": int(expanded_end),
                            "duration_ms": int((t1 - t0) * 1000.0),
                            "bytes": int(len(snippet.encode("utf-8"))),
                            "reason": "around-hit",
                        }
                    )
                if budget.available <= 0:
                    break

                if getattr(cfg, "adaptive_budgets", True):
                    progress = _compute_progress_metrics()
                    if (
                        progress.get("coverage", 0.0) >= float(getattr(cfg, "coverage_target", 1.0) or 1.0)
                        and progress.get("unique_docs", 0) >= int(getattr(cfg, "min_corroborating_docs", 1) or 1)
                    ):
                        steps = max_steps
                        break

    if not assembled and docs:
        budget.append(docs[0], 0, cfg.window_chars)
    text, provenance = budget.render(tb)
    return text, provenance, tool_trace


__all__ = [
    "AgenticConfig",
    "AgenticToolbox",
    "AnswerGenerator",
    # Exported for legacy tests and monkeypatch hooks; not part of the public API.
    "_get_media_db_for_structure",
    "assemble_ephemeral_chunk",
    "build_agentic_derived_evidence",
    "build_agentic_execution_context",
    "decompose_query",
    "tool_loop",
]
