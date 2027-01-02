# database_retrievers.py
"""
Database-specific retrievers for the RAG service.

This module provides specialized retrieval strategies for different data sources,
including media database, notes, prompts, and character cards.
"""

import asyncio
import contextlib
import copy
import heapq
import json
import re
import sqlite3
import threading
import time
import urllib.parse as _urlparse
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Awaitable, Iterator
from dataclasses import dataclass, replace
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Optional

from loguru import logger

from tldw_Server_API.app.core.Chat.Chat_Deps import (
    ChatAPIError,
    ChatAuthenticationError,
    ChatConfigurationError,
    ChatProviderError,
)
from tldw_Server_API.app.core.Chat.knowledge_save import visible_knowledge_text
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.backends.fts_translator import FTSQueryTranslator, _tokenize_sqlite_fts_query
from tldw_Server_API.app.core.DB_Management.chacha.chat_history_queries import (
    get_chat_history_metadata,
    search_chat_history,
)
from tldw_Server_API.app.core.DB_Management.chacha.selected_notes import NOTE_ID_BATCH_SIZE, read_selected_notes
from tldw_Server_API.app.core.DB_Management.Kanban_DB import KanbanDB
from tldw_Server_API.app.core.DB_Management.media_db.api import (
    create_media_database,
    get_document_version,
    search_media,
)
from tldw_Server_API.app.core.DB_Management.media_db.errors import (
    DatabaseError as MediaDatabaseError,
)
from tldw_Server_API.app.core.DB_Management.media_db.repositories.media_search_repository import (
    append_sqlite_media_visibility,
)
from tldw_Server_API.app.core.DB_Management.media_db.runtime.claims_visibility import claim_visibility
from tldw_Server_API.app.core.DB_Management.scope_context import get_scope
from tldw_Server_API.app.core.Embeddings.chroma_results import queue_store_work
from tldw_Server_API.app.core.Embeddings.provider_resolution import (
    _embedding_model_from_config,
    _embedding_model_spec_from_config,
    _embedding_provider_from_config,
)
from tldw_Server_API.app.core.exceptions import EmbeddingInputError
from tldw_Server_API.app.core.Kanban.vector_search import create_kanban_vector_search
from tldw_Server_API.app.core.Media.page_provenance import page_map_for_content, page_spans_for_range
from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import ByokResolutionError
from tldw_Server_API.app.core.RAG.exceptions import RAGDatabaseError
from tldw_Server_API.app.core.testing import is_production_like_env

from .hyde import _embed_texts_via_runtime
from .retrieval_plan import RetrievalPlan
from .types import DataSource, Document
from .utils import get_float_env as _get_float_env
from .utils import normalize_scores as _normalize_scores
from .vector_stores import (
    VectorStoreAdapter,
    create_from_settings_for_user,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


# Late-chunking: one shared lazy Chunker (strategy registration is
# construction work) and an env-capped document budget — re-chunking is CPU
# work on the event loop otherwise.
_LATE_CHUNKER: Any = None
_LATE_CHUNKER_LOCK = __import__("threading").Lock()


def _get_late_chunker():
    global _LATE_CHUNKER
    with _LATE_CHUNKER_LOCK:
        if _LATE_CHUNKER is None:
            from tldw_Server_API.app.core.Chunking.chunker import Chunker

            _LATE_CHUNKER = Chunker()
        return _LATE_CHUNKER


def reset_late_chunker() -> None:
    """Test hook."""
    global _LATE_CHUNKER
    with _LATE_CHUNKER_LOCK:
        _LATE_CHUNKER = None


# Query-embedding memoization: the same query text is embedded up to 4x per
# pipeline run (main pass + expansion variants + follow-ups + HyDE) and repeats
# across requests. Bounded, lock-guarded process LRU keyed on
# (provider, model_id, base_url, dimension, text digest).
_QUERY_EMBEDDING_CACHE: "OrderedDict[tuple[str, str, str, str, str], Any]" = OrderedDict()
_QUERY_EMBEDDING_CACHE_LOCK = threading.Lock()
_QUERY_EMBEDDING_CACHE_MAX = 128


def _copy_query_embedding(vector: Any) -> Any:
    """Return a defensive copy of a cached embedding vector."""
    if hasattr(vector, "copy") and callable(vector.copy):
        return vector.copy()
    if isinstance(vector, tuple):
        return tuple(vector)
    try:
        return list(vector)
    except TypeError:
        return vector


def _query_embedding_cache_key(
    text: str,
    model_id: Any,
    *,
    provider: Any = None,
    base_url: Any = None,
    dimension: Any = None,
) -> tuple[str, str, str, str, str]:
    import hashlib

    return (
        str(provider or "").strip().lower(),
        str(model_id or "").strip(),
        str(base_url or "").strip(),
        str(dimension if dimension is not None else "").strip(),
        hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


def get_cached_query_embedding(
    text: str,
    model_id: Any,
    *,
    provider: Any = None,
    base_url: Any = None,
    dimension: Any = None,
) -> Any | None:
    key = _query_embedding_cache_key(
        text,
        model_id,
        provider=provider,
        base_url=base_url,
        dimension=dimension,
    )
    with _QUERY_EMBEDDING_CACHE_LOCK:
        if key in _QUERY_EMBEDDING_CACHE:
            _QUERY_EMBEDDING_CACHE.move_to_end(key)
            return _copy_query_embedding(_QUERY_EMBEDDING_CACHE[key])
    return None


def put_cached_query_embedding(
    text: str,
    model_id: Any,
    vector: Any,
    *,
    provider: Any = None,
    base_url: Any = None,
    dimension: Any = None,
) -> None:
    key = _query_embedding_cache_key(
        text,
        model_id,
        provider=provider,
        base_url=base_url,
        dimension=dimension,
    )
    stored = _copy_query_embedding(vector)
    with _QUERY_EMBEDDING_CACHE_LOCK:
        _QUERY_EMBEDDING_CACHE[key] = stored
        _QUERY_EMBEDDING_CACHE.move_to_end(key)
        while len(_QUERY_EMBEDDING_CACHE) > _QUERY_EMBEDDING_CACHE_MAX:
            _QUERY_EMBEDDING_CACHE.popitem(last=False)


def _effective_query_embedding_model(embedding_config: Any, model_id_override: Any) -> Any:
    """Resolve the model identity that dimensions the query-embedding cache key.

    ``get_embedding_config()`` returns ``{"embedding_config": {"default_model_id": ...}}``
    (a dict-of-dict) — attribute access is always None, and a None override must
    not collapse the key dimension or a global provider/model rotation would
    serve stale-dimension vectors for repeated queries.
    """
    if model_id_override:
        return model_id_override
    if isinstance(embedding_config, dict):
        inner = embedding_config.get("embedding_config")
        if isinstance(inner, dict):
            return inner.get("default_model_id") or inner.get("embedding_model")
        return embedding_config.get("default_model_id")
    return getattr(embedding_config, "default_model_id", None)


def _resolve_query_embedding_cache_scope(
    embedding_config: Any,
    model_id_override: Any,
    call_kwargs: Optional[dict[str, Any]] = None,
) -> tuple[Optional[str], Any, Optional[str], Any]:
    """Resolve (provider, model_id, base_url, dimension) for query-embedding cache scoping."""
    model_id = _effective_query_embedding_model(embedding_config, model_id_override)
    kwargs = call_kwargs if isinstance(call_kwargs, dict) else {}
    provider: Optional[str] = None
    model_spec: Any = None
    inner: dict[str, Any] = {}
    if isinstance(embedding_config, dict):
        raw_inner = embedding_config.get("embedding_config") or embedding_config.get("EMBEDDING_CONFIG")
        if isinstance(raw_inner, dict):
            inner = raw_inner
        provider = _embedding_provider_from_config(embedding_config, model_id_override)
        model_spec = _embedding_model_spec_from_config(embedding_config, model_id_override)
    else:
        provider = getattr(embedding_config, "provider", None)

    def _spec_field(spec: Any, *names: str) -> Any:
        for name in names:
            val = spec.get(name) if isinstance(spec, dict) else getattr(spec, name, None)
            if val is not None and val != "":
                return val
        return None

    base_url = (
        kwargs.get("base_url_override")
        or kwargs.get("api_url")
        or _spec_field(model_spec, "api_url", "base_url")
        or inner.get("api_url")
        or inner.get("base_url")
    )
    dimension = (
        kwargs.get("dimensions")
        if kwargs.get("dimensions") is not None
        else kwargs.get("dimension")
    )
    if dimension is None:
        dimension = _spec_field(model_spec, "dimension", "dimensions", "embedding_dim")
    if dimension is None:
        dimension = inner.get("dimension") if inner.get("dimension") is not None else inner.get("embedding_dim")

    return (
        str(provider).strip().lower() if provider else None,
        model_id,
        str(base_url).strip() if base_url else None,
        dimension,
    )


def clear_query_embedding_cache() -> None:
    """Test/config-rotation hook."""
    with _QUERY_EMBEDDING_CACHE_LOCK:
        _QUERY_EMBEDDING_CACHE.clear()


class DatabasePathError(ValueError):
    """Raised when a database path is invalid."""

    def __init__(self, message: str = "Invalid database path") -> None:
        super().__init__(message)


class PathNormalizationError(DatabasePathError):
    """Raised when a database path cannot be normalized."""

    def __init__(self) -> None:
        super().__init__("Database path normalization failed")


class InvalidFileUriError(DatabasePathError):
    """Raised when a file:// URI is malformed."""

    def __init__(self) -> None:
        super().__init__("Invalid file URI for database path")


class UnsupportedDatabaseSchemeError(DatabasePathError):
    """Raised when a database path uses an unsupported URI scheme."""

    def __init__(self) -> None:
        super().__init__("Unsupported URI scheme in database path")


class PathTraversalError(DatabasePathError):
    """Raised when path traversal patterns are detected."""

    def __init__(self) -> None:
        super().__init__("Path traversal patterns (..) are not allowed")


class PathResolutionError(DatabasePathError):
    """Raised when a database path cannot be resolved."""

    def __init__(self) -> None:
        super().__init__("Database path resolution failed")


class SuspiciousDatabasePathError(DatabasePathError):
    """Raised when suspicious path patterns are detected."""

    def __init__(self) -> None:
        super().__init__("suspicious pattern detected in database path")


class RestrictedDatabasePathError(DatabasePathError):
    """Raised when a restricted directory is referenced."""

    def __init__(self) -> None:
        super().__init__("Access to restricted directory is not allowed")


class MissingDatabasePathError(DatabasePathError):
    """Raised when no database path is provided."""

    def __init__(self) -> None:
        super().__init__("db_path is required")


class RawSqlFallbackDisabledError(RuntimeError):
    """Raised when raw SQL fallback is disabled in production mode."""

    def __init__(self, retriever_name: str) -> None:
        super().__init__(
            f"Raw SQL fallback is disabled in production for {retriever_name}. Provide a database adapter."
        )


_RESIDUAL_ENCODED_PATH_CONTROL_RE = re.compile(r"%(?:2e|2f|5c)", re.IGNORECASE)
_SQLITE_FTS_UNSAFE_PUNCTUATION_RE = re.compile(r"[^\w\s\"*]", re.UNICODE)


def _normalize_sqlite_memory_path(path: str) -> Optional[str]:
    """Return a canonical SQLite in-memory spec, or None when path is file-backed."""
    raw = str(path).strip()
    if not raw:
        return None

    lowered = raw.lower()
    if raw == ":memory:":
        return ":memory:"

    if lowered.startswith("file::memory:"):
        return raw

    if lowered.startswith("file:") and "mode=memory" in lowered:
        return raw

    if raw.startswith("file://"):
        try:
            parsed = _urlparse.urlparse(raw)
        except (TypeError, ValueError):
            return None
        extracted_path = _urlparse.unquote(parsed.path or "")
        query = parsed.query or ""
        if extracted_path in {":memory:", "/:memory:"}:
            return f"file::memory:?{query}" if query else ":memory:"
        if "mode=memory" in query.lower():
            return f"file::memory:?{query}" if query else ":memory:"

    return None


def _extract_file_uri_path(raw: str) -> str:
    """Extract the filesystem path from a file URI without query parameters."""
    parsed = _urlparse.urlparse(raw)
    extracted_path = _urlparse.unquote(parsed.path or "")
    netloc = _urlparse.unquote(parsed.netloc or "")
    if netloc:
        if re.match(r"^[A-Za-z]:", netloc):
            extracted_path = f"{netloc}{extracted_path}"
        elif extracted_path:
            extracted_path = f"//{netloc}{extracted_path}"
        else:
            extracted_path = netloc
    if re.match(r"^/[A-Za-z]:[/\\]", extracted_path):
        extracted_path = extracted_path[1:]
    return extracted_path


def _sanitize_media_fts_query(query: Optional[str]) -> Optional[str]:
    """Normalize FTS syntax without changing the initial query's retrieval intent."""
    if query is None:
        return None
    try:
        text = str(query).strip()
    except (TypeError, ValueError):
        return query
    if not text:
        return text
    if text.startswith('"') and text.endswith('"'):
        return text
    if "-" in text and " " not in text:
        return f'"{text}"'
    if _SQLITE_FTS_UNSAFE_PUNCTUATION_RE.search(text):
        text = _SQLITE_FTS_UNSAFE_PUNCTUATION_RE.sub(" ", text)
        text = re.sub(r"\s+", " ", text).strip()
    return text


_MEDIA_FALLBACK_STOP_WORDS = {
    "a",
    "about",
    "according",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "chapter",
    "did",
    "do",
    "does",
    "document",
    "doing",
    "during",
    "each",
    "explain",
    "explains",
    "fight",
    "for",
    "from",
    "how",
    "in",
    "into",
    "is",
    "it",
    "its",
    "mention",
    "mentions",
    "major",
    "new",
    "of",
    "on",
    "or",
    "propose",
    "proposes",
    "issue",
    "issues",
    "reveal",
    "reveals",
    "said",
    "says",
    "tell",
    "than",
    "that",
    "the",
    "their",
    "them",
    "there",
    "these",
    "they",
    "this",
    "those",
    "to",
    "toward",
    "under",
    "was",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}

_MEDIA_ANSWER_DIRECTIVE_RE = re.compile(
    r"\b(?:give|provide|return|write)\s+"
    r"(?:(?:a|an|the|brief|concise|short|detailed|neutral|factual|balanced|clear)\s+){0,6}"
    r"(?:answer|response|summary|explanation)\b|"
    r"\b(?:cite|include)\s+(?:the\s+)?(?:supporting\s+)?(?:passages|sources|citations|page\s+numbers)\b|"
    r"\b(?:cite|citing)\s+(?:(?:its|their|the|relevant|supporting|printed|physical|pdf|and)\s+){0,8}pages?\b|"
    r"[.!?;]\s+use\s+only\s+(?:the\s+)?selected\s+(?:pdf|source|document)s?\b|"
    r"[.!?;]\s+(?:quote|cite)\b",
    re.IGNORECASE,
)
_MEDIA_QUOTE_REQUEST_PREFIX_RE = re.compile(
    r"^(?:please\s+)?quote\s+"
    r"(?:(?:a|an|the|original|opening|initial|exact|relevant|supporting)\s+){0,6}"
    r"(?:proposal|recommendation|statement|passage|text|wording)\s+(?:about|on|regarding|for)\s+",
    re.IGNORECASE,
)
_MEDIA_NAMED_CHAPTER_RE = re.compile(r"\b((?:[A-Z][a-z]+\s+){2,5}[A-Z][a-z]+)\s+(?:chapter|section)\b")
_MEDIA_REQUEST_WORDS = {"could", "would", "will", "please", "kindly", "need", "want", "like", "help"}
_MEDIA_FTS_SCOPE_RE = re.compile(r"\b(?:title|content|chunk_text)\s*:", re.IGNORECASE)
_MEDIA_PROSE_RE = re.compile(
    r"\?|\b(?:an|the|is|are|was|were|do|does|did|can|could|will|would|should|how|what|when|where|which|who|why|"
    r"of|in|to|for|about)\b",
    re.IGNORECASE,
)


def _has_explicit_fts_syntax(query: str) -> bool:
    """Keep deliberate phrases, operators, scopes and prefixes strict."""
    # Parenthesized subdivision identifiers attached to a numbered legal citation
    # are not grouping operators. Keep all other query syntax strict.
    query = re.sub(
        r"(?i:\bsections?|\bsec\.|§)\s*\d+(?:\.\d+)*(?:\((?:[a-zA-Z]|[ivxlcdmIVXLCDM]{2,8}|\d{1,6})\)){1,8}",
        " ", query,
    )
    if re.search(r'["*()^]|\b(?:AND|OR|NOT|NEAR)\b', query):
        return True
    # URLs and ordinary text use colons too. Only the indexed columns are scopes.
    return _MEDIA_FTS_SCOPE_RE.search(query) is not None


def _is_strict_fts_query(query: str) -> bool:
    """A miss stays a miss for a deliberate expression, not for prose that contains quotes, brackets or capitals."""
    return _has_explicit_fts_syntax(query) and _MEDIA_PROSE_RE.search(re.sub(r'"[^"]*"', " ", query)) is None


# A minus directly before a bracket excludes the group. Quoted text is consumed whole and stays as it is.
_FTS_TEXT_OPERATOR_RE = re.compile(r'"(?:[^"]|"")*"|[&|]|(?<!\S)-(?=\()')
_FTS_TEXT_OPERATORS = {"&": " ", "|": " OR ", "-": "NOT "}
_FTS_BOOLEAN_OPERATORS = frozenset({"AND", "OR", "NOT"})


def _explicit_sqlite_fts_query(query: str, columns: dict[str, str]) -> str:
    """Translate deliberate search syntax, and keep brackets and "&" that are part of the text as text.

    The translator reads "&" as PostgreSQL syntax and every bracket as a group, but FTS5 rejects a group next to a
    word without an operator between them. "Act (1990)" and "AT&T" would find nothing.
    """
    query = _FTS_TEXT_OPERATOR_RE.sub(lambda match: _FTS_TEXT_OPERATORS.get(match[0], match[0]), query)
    parts = _tokenize_sqlite_fts_query(query)

    def opens_group(before: str) -> bool:
        return before in {"NOT", "NEAR"} or (before.endswith(":") and before.strip("-:").lower() in columns)

    # Brackets group something only around an operator, or after NOT, NEAR or a column name.
    text_brackets: set[int] = set()
    opened: list[list[Any]] = []
    for index, part in enumerate(parts):
        if part == "(":
            opened.append([index, index > 0 and opens_group(parts[index - 1]), False])
        elif part in _FTS_BOOLEAN_OPERATORS and opened:
            opened[-1][2] = True
        elif part == ")":
            start, named, has_operator = opened.pop() if opened else (index, False, False)
            if not named and not has_operator:
                text_brackets |= {start, index}
            elif opened:
                opened[-1][2] = opened[-1][2] or has_operator
    text_brackets.update(start for start, _, _ in opened)

    words: list[str] = []
    for index, part in enumerate(parts):
        if index in text_brackets:
            continue
        before = words[-1] if words else "("
        if (
            part == "(" and before not in _FTS_BOOLEAN_OPERATORS | {"(", "+"} and not opens_group(before)
        ) or (before == ")" and part not in _FTS_BOOLEAN_OPERATORS | {")", "+", "("}):
            words.append("AND")
        words.append(part)
    return FTSQueryTranslator.normalize_query(" ".join(words), "sqlite", columns)


def _topic_after_request(query: str) -> Optional[str]:
    """Return X from "Could you write a summary of X", or None when the topic comes first."""
    directive = _MEDIA_ANSWER_DIRECTIVE_RE.search(query)
    if directive is None:
        return None
    lead = _derive_bounded_media_term_query(query[:directive.start()], max_terms=32)
    if lead and not _MEDIA_REQUEST_WORDS.issuperset(lead.split(" OR ")):
        return None
    return query[directive.end():].strip() or None


def _derive_bounded_media_term_query(query: Optional[str], *, max_terms: int = 3) -> Optional[str]:
    if query is None:
        return None
    try:
        raw_text = str(query).strip()
    except (TypeError, ValueError):
        return None
    if not raw_text:
        return None

    # Presentation instructions are not source-search facets. Spell correction
    # may remove '?' punctuation, so recognize the imperative clause itself.
    raw_text = _MEDIA_QUOTE_REQUEST_PREFIX_RE.sub("", raw_text, count=1)
    directive = _MEDIA_ANSWER_DIRECTIVE_RE.search(raw_text)
    if directive and directive.start() > 0:
        raw_text = raw_text[:directive.start()]
    # Keep the literal token for compact spellings while admitting "FY 2014"
    # and "(FY) 2014" on indexes that do not split FY2014.
    raw_text = re.sub(r"\bFY(\d{4})\b", r"\g<0> \1", raw_text, flags=re.I)
    candidates = re.findall(r"[A-Za-z0-9']+", raw_text)
    filtered_terms: list[str] = []
    seen: set[str] = set()
    for token in candidates:
        normalized = token.strip("'").lower()
        short_acronym = 2 <= len(token) <= 3 and token.isalpha() and token.isupper() and normalized != "not"
        if (len(normalized) < 4 and not short_acronym) or normalized in _MEDIA_FALLBACK_STOP_WORDS or normalized in seen:
            continue
        seen.add(normalized)
        filtered_terms.append(normalized)

    # Named organizations often use their initials in body paragraphs while
    # repeating the full name in page headers. This is an additional bounded
    # search term, never a replacement for the supplied name.
    for match in _MEDIA_NAMED_CHAPTER_RE.finditer(raw_text):
        initials = "".join(word[0] for word in match[1].split()).lower()
        if initials not in seen:
            seen.add(initials)
            filtered_terms.append(initials)

    if not filtered_terms:
        return None

    if len(filtered_terms) <= max_terms:
        return " OR ".join(filtered_terms)

    selected_terms: set[str] = {filtered_terms[0], filtered_terms[-1]}
    middle_terms = filtered_terms[1:-1]
    if middle_terms and len(selected_terms) < max_terms:
        ranked_middle_terms = sorted(
            middle_terms,
            key=lambda term: (-len(term), filtered_terms.index(term)),
        )
        for term in ranked_middle_terms:
            selected_terms.add(term)
            if len(selected_terms) >= max_terms:
                break

    ordered_terms = [term for term in filtered_terms if term in selected_terms]
    return " OR ".join(ordered_terms)


def _extract_media_query_terms(query: Optional[str], *, max_terms: int = 8, min_term_length: int = 3) -> list[str]:
    if query is None:
        return []
    try:
        raw_text = str(query).strip().lower()
    except (TypeError, ValueError):
        return []
    if not raw_text:
        return []

    terms: list[str] = []
    seen: set[str] = set()
    for token in re.findall(r"[A-Za-z0-9']+", raw_text):
        normalized = token.strip("'")
        if len(normalized) < min_term_length or normalized in _MEDIA_FALLBACK_STOP_WORDS or normalized in seen:
            continue
        seen.add(normalized)
        terms.append(normalized)
        if len(terms) >= max_terms:
            break
    return terms


def _score_media_chunk_text(
    chunk_text: str,
    query_terms: list[str],
    *,
    title: Optional[str] = None,
) -> float:
    if not query_terms:
        return 0.0

    combined_text = f"{title or ''}\n{chunk_text}".lower()
    doc_terms = {
        token.strip("'") for token in re.findall(r"[A-Za-z0-9']+", combined_text) if len(token.strip("'")) >= 3
    }

    matched_score = 0.0
    total_occurrences = 0.0
    for term in query_terms:
        if term in combined_text:
            matched_score += 1.0
            total_occurrences += min(combined_text.count(term), 3) * 0.05
            continue

        if len(term) < 5:
            continue

        best_similarity = 0.0
        for doc_term in doc_terms:
            if abs(len(doc_term) - len(term)) > 2:
                continue
            similarity = SequenceMatcher(None, term, doc_term).ratio()
            if similarity > best_similarity:
                best_similarity = similarity
        if best_similarity >= 0.76:
            matched_score += 0.9 * best_similarity
            total_occurrences += 0.03

    return (matched_score / max(len(query_terms), 1)) + min(total_occurrences, 0.25)


def _natural_media_term_root(term: str) -> str:
    """Normalize common English inflections without broad fuzzy substring matches."""
    root = term
    if re.fullmatch(r"fy\d{4}", term):
        return term[2:]
    if len(term) >= 7 and term.endswith(("ces", "ves")):
        # Match office/offices and conservative/conservatives symmetrically.
        root = term[:-2]
    elif len(term) >= 7 and term.endswith("ing"):
        root = term[:-3]
    elif len(term) >= 6 and term.endswith("ed"):
        root = term[:-2]
    elif len(term) >= 6 and (
        term.endswith("e") or (term.endswith("s") and not term.endswith(("ss", "us", "is")))
    ):
        root = term[:-1]
    if term.endswith(("ing", "ed")) and len(root) >= 5 and root[-1] == root[-2] and root[-1] in "bdgmnprt":
        root = root[:-1]
    return root


def _natural_media_chunk_query(terms: list[str]) -> str:
    """Use bounded trusted prefixes for inflections on the unstemmed chunk index."""
    return " OR ".join(
        root + "*" if root != term and not root.isdigit() else term
        for term in terms
        for root in [_natural_media_term_root(term)]
    )


_COMPARISON_TERMS = {"agree", "disagree", "compare", "contrast", "alternative", "opposing", "differ"}
_COUNTERPOINT = re.compile(r"^(?:[\w,]+\s+){0,4}(?:however|in contrast|on the other hand|by contrast|yet)\b", re.I)


def _score_natural_media_chunk(content: str, metadata: dict[str, Any], terms: list[str], bm25_score: float) -> float:
    """Rank a bounded candidate pool by topic coverage and usable passage text."""
    # Repeated terms inside link targets must not outweigh the visible evidence.
    visible_text = re.sub(r"https?://\S+", "", content)
    words = re.findall(r"[A-Za-z0-9']+", visible_text.lower())
    body = [_natural_media_term_root(word) for word in words]
    body_terms = set(body)
    ancestry = metadata.get("ancestry_titles")
    section = " ".join(item for item in ancestry if isinstance(item, str)) if isinstance(ancestry, list) else ""
    section += " " + str(metadata.get("section_title") or "")
    section_terms = {_natural_media_term_root(word) for word in re.findall(r"[A-Za-z0-9']+", section.lower())}
    ordered = list(dict.fromkeys(_natural_media_term_root(term) for term in terms))
    query_terms = set(ordered)
    denominator = max(len(query_terms), 1)
    coverage = len(query_terms & (body_terms | section_terms)) / denominator
    body_coverage = len(query_terms & body_terms) / denominator
    section_coverage = len(query_terms & section_terms) / denominator
    # Reward intact compounds once. Repeating a phrase cannot buy a higher rank.
    pairs = set(zip(ordered, ordered[1:]))
    intact = bool(pairs and any(pair in pairs for pair in zip(body, body[1:])))
    counterpoint = (
        not _COMPARISON_TERMS.isdisjoint(terms)
        and len(query_terms & body_terms) >= 2
        and _COUNTERPOINT.match(visible_text.strip()) is not None
    )
    # For comparisons a topical counterargument is as useful as full
    # body-term coverage. An intact phrase is a smaller tie-breaker.
    relevance = (
        0.5 * coverage + 0.2 * body_coverage + 0.15 * section_coverage
        + 0.1 * min(len(words) / 60, 1) + 0.05 * bm25_score
    )
    return min(1.0, relevance + 0.08 * intact + 0.2 * counterpoint)


def _comparison_agency(query: str, terms: list[str]) -> str | None:
    """Recognize an explicit second subject in a natural comparison, not incidental uppercase text."""
    if not re.search(r"\b(?:compare|contrast)\b", query, re.I):
        return None
    match = re.search(r"\b(?i:and|versus|vs\.?)\s+(?:the\s+)?([A-Z]{2,10})\b", query)
    if match and match[1].lower() in terms:
        return match[1]
    return None


def _rank_comparison_subjects(docs: list[Document], query: str, agency: str) -> list[Document]:
    """Reserve one lexical hit per explicit subject before the usual hybrid fusion."""
    subject = re.compile(rf"\b{re.escape(agency)}\s+(?:should|must|shall|is|would|will|can)\b", re.I)
    role = re.compile(r"\b(?:roles?|responsible|responsibilities|duties|charged with)\b", re.I)
    left = query.split(agency, 1)[0].lower()
    words = left.split()
    pairs = [f"{a} {b}" for a, b in zip(words, words[1:]) if len(a) > 3 and len(b) > 3]

    def role_match(doc: Document) -> int:
        body = doc.content.lower()
        if not role.search(body):
            return 0
        heading = re.sub(r"[#*_]", "", str(doc.metadata.get("section_title") or "")).strip().lower()
        if len(heading.split()) >= 2 and heading in left and heading in body:
            return 2
        return int(any(pair in body for pair in pairs))

    named = [doc for doc in docs if subject.search(doc.content)]
    duties = max(docs, key=role_match, default=None)
    if not named or duties is None or not role_match(duties):
        return docs
    # Favor an explicit statement of duty over passing mentions in the background.
    direct = max(named, key=lambda doc: (
        bool(re.search(rf"\b{re.escape(agency)}\s+(?:should|must|shall)\b", doc.content, re.I)), doc.score
    ))
    chosen = [duties, direct]
    by_id = {doc.id: doc for doc in chosen}
    return [*by_id.values(), *(doc for doc in docs if doc.id not in by_id)]


def _rank_media_fragments(docs: list[Document], terms: list[str]) -> list[Document]:
    """Keep an adjacent premise near a continuation without extending either citation."""
    compare = not _COMPARISON_TERMS.isdisjoint(terms)
    by_end = {
        (d.metadata["media_id"], d.end_char): d for d in docs
        if d.metadata.get("media_id") is not None and isinstance(d.end_char, int)
    }
    for doc in sorted(docs, key=lambda d: d.start_char or 0):
        if not isinstance(doc.start_char, int):
            continue
        opening = doc.content.lstrip()
        contrast = compare and _COUNTERPOINT.match(opening)
        continuation = re.match(r"(?:and|or|but|which|that)\b", opening)
        if not (contrast or continuation):
            continue
        # Allow a short printed page header only for a sentence split after
        # a comma. Contrast across unrelated paragraphs is weaker evidence.
        for gap in range(97 if continuation else 5):
            lead = by_end.get((doc.metadata.get("media_id"), doc.start_char - gap))
            if lead is None:
                continue
            if continuation and len(lead.content) <= 64 and re.fullmatch(r"[\w &-]+", lead.content.strip()):
                continue  # A printed header can be its own candidate.
            if (gap <= 4 and contrast) or (continuation and lead.content.rstrip().endswith(",")):
                lead.score = max(lead.score, doc.score - 0.001)
            break
    return sorted(docs, key=lambda doc: doc.score, reverse=True)


_SQL_INPUT_PREFIX_RE = re.compile(
    r"^(?:\s|--[^\n]*\n|/\*.*?\*/)*(select|with)\b",
    flags=re.IGNORECASE | re.DOTALL,
)


def _coerce_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit() or (stripped.startswith("-") and stripped[1:].isdigit()):
            try:
                return int(stripped)
            except (TypeError, ValueError):
                return None
    return None


def _get_metadata_value(metadata: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in metadata and metadata.get(key) is not None:
            return metadata.get(key)
        citation = metadata.get("citation")
        if isinstance(citation, dict) and citation.get(key) is not None:
            return citation.get(key)
        dotted_key = f"citation.{key}"
        if dotted_key in metadata and metadata.get(dotted_key) is not None:
            return metadata.get(dotted_key)
    return None


def _finalize_vector_documents(documents: list[Document]) -> list[Document]:
    for doc in documents:
        doc.metadata = {**doc.metadata, "retrieval_method": "vector", "chunk_id": str(doc.id)}
        _apply_location_metadata(doc)
    return documents


def _apply_location_metadata(document: Document) -> None:
    metadata = document.metadata or {}

    if document.start_char is None:
        start_val = _get_metadata_value(metadata, "start_char", "start_index", "start_offset", "paragraph_start", "chunk_start")
        start_int = _coerce_int(start_val)
        if start_int is not None:
            document.start_char = start_int

    if document.end_char is None:
        end_val = _get_metadata_value(metadata, "end_char", "end_index", "end_offset", "paragraph_end", "chunk_end")
        end_int = _coerce_int(end_val)
        if end_int is not None:
            document.end_char = end_int

    if document.chunk_index is None:
        chunk_val = _get_metadata_value(metadata, "chunk_index")
        chunk_int = _coerce_int(chunk_val)
        if chunk_int is not None:
            document.chunk_index = chunk_int

    if document.total_chunks is None:
        total_val = _get_metadata_value(metadata, "total_chunks")
        total_int = _coerce_int(total_val)
        if total_int is not None:
            document.total_chunks = total_int

    if document.page_number is None:
        page_val = _get_metadata_value(metadata, "page_number", "page", "page_no")
        page_int = _coerce_int(page_val)
        if page_int is not None:
            document.page_number = page_int

    if document.paragraph_number is None:
        para_val = _get_metadata_value(metadata, "paragraph_number", "paragraph")
        para_int = _coerce_int(para_val)
        if para_int is not None:
            document.paragraph_number = para_int

    if document.section_title is None:
        section_val = _get_metadata_value(metadata, "section_title", "section")
        if section_val is None:
            section_path = metadata.get("section_path")
            if isinstance(section_path, str) and section_path.strip():
                section_val = section_path.split(" > ")[-1]
        if isinstance(section_val, str) and section_val.strip():
            document.section_title = section_val.strip()


@dataclass
class RetrievalConfig:
    """Configuration for database retrieval."""

    max_results: int = 20
    min_score: float = 0.0
    use_fts: bool = True
    use_vector: bool = True
    include_metadata: bool = True
    date_filter: Optional[tuple[datetime, datetime]] = None
    tags_filter: Optional[list[str]] = None
    source_filter: Optional[list[str]] = None
    # FTS search level: media-level (default) or chunk-level (UnvectorizedMediaChunks)
    fts_level: Literal["media", "chunk"] = "media"
    # Query-scoped text late chunking: bypass stored chunks and rechunk
    # matched media in memory without persisting replacements.
    enable_text_late_chunking: bool = False
    chunk_method: Optional[str] = None
    chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None
    chunk_language: Optional[str] = None
    require_existing_index: bool = False
    hybrid_alpha: float = 0.7
    query_vector: list[float] | None = None


_SLIDES_SOURCE_TRUNCATED = "_standalone_source_projection_truncated"
_SLIDES_SOURCE_PREFORMATTED = "_standalone_source_preformatted"
_SLIDES_SOURCE_FULL_CHARS = "_standalone_source_full_chars"
_SLIDES_SOURCE_PROJECTION_KEY = "_standalone_source_projection_key"
_SLIDES_SOURCE_INVALID_TEXT = "_standalone_source_invalid_text"


def _build_slides_source_fts_query(query: str) -> str | None:
    """Translate natural-language input into inert SQLite FTS5 terms."""
    terms = re.findall(r"[^\W_]+", query, flags=re.UNICODE)
    if not terms:
        return None
    return " ".join(f'"{term}"' for term in terms)


def _allocate_slides_source_projection_caps(
    documents: list[Document],
    *,
    total_chars: int,
    separator_chars: int,
) -> tuple[list[Document], list[int]]:
    """Max-min allocate one bounded text budget, redistributing unused shares."""
    if isinstance(total_chars, bool) or not isinstance(total_chars, int) or total_chars < 1:
        raise ValueError("total_chars must be a positive integer")
    if isinstance(separator_chars, bool) or not isinstance(separator_chars, int) or separator_chars < 0:
        raise ValueError("separator_chars must be a non-negative integer")
    if not documents:
        return [], []

    per_document_floor = separator_chars + 1
    selected_count = min(
        len(documents),
        (total_chars + separator_chars) // per_document_floor,
    )
    selected = documents[:selected_count]
    content_budget = total_chars - (separator_chars * max(0, selected_count - 1))
    full_lengths: list[int] = []
    for document in selected:
        full_chars = document.metadata.get(_SLIDES_SOURCE_FULL_CHARS)
        if isinstance(full_chars, bool) or not isinstance(full_chars, int) or full_chars < 1:
            raise ValueError("Invalid source candidate character length.")
        full_lengths.append(full_chars)

    caps = [0] * selected_count
    remaining_budget = content_budget
    remaining_indices = sorted(
        range(selected_count),
        key=lambda index: (full_lengths[index], index),
    )
    while remaining_indices:
        fair_share = remaining_budget // len(remaining_indices)
        shortest_index = remaining_indices[0]
        if full_lengths[shortest_index] <= fair_share:
            caps[shortest_index] = full_lengths[shortest_index]
            remaining_budget -= caps[shortest_index]
            remaining_indices.pop(0)
            continue
        base, extra = divmod(remaining_budget, len(remaining_indices))
        for position, index in enumerate(sorted(remaining_indices)):
            caps[index] = base + int(position < extra)
        break
    return selected, caps


def _slides_source_db_error(
    message: str,
    *,
    database_name: str,
    db: Any,
    exc: BaseException,
) -> RAGDatabaseError:
    """Normalize a slides-source DB failure, naming the backend and the cause type.

    Only the exception class is included: driver messages can echo SQL or params.

    SQL splicing convention for the slides-source methods (media, notes, chats):
    ``retrieve_slides_source_candidates_v1`` writes one SQL string per backend, so
    each branch is an f-string; ``project_slides_source_documents_v1`` shares one
    template across backends and fills the backend-specific fragments with
    ``str.format``. Every splice is a fixed expression, never user input, and a
    template left un-interpolated reaches PostgreSQL as a literal ``{`` (TASK-13292).
    """
    backend = getattr(getattr(db, "backend_type", None), "value", "unknown")
    return RAGDatabaseError(
        f"{message} (backend={backend}, cause={type(exc).__name__})",
        database_name=database_name,
        operation_type="slides_source_retrieval",
    )


def _slides_source_requested_values(count: int) -> str:
    """Return a fixed-placeholder derived table for at most 100 candidates."""
    if not 1 <= count <= 100:
        raise ValueError("Projection request count must be between 1 and 100.")
    first = "SELECT ? AS projection_key, ? AS projection_cap, ? AS projection_order"
    return " UNION ALL ".join([first, *("SELECT ?, ?, ?" for _ in range(count - 1))])


def _read_slides_source_candidate_rows(cursor: Any) -> list[dict[str, Any]]:
    """Read metadata-only candidates and fail closed on invalid source text."""
    columns = [column[0] for column in cursor.description] if cursor.description else []
    rows: list[dict[str, Any]] = []
    while True:
        raw_row = cursor.fetchone()
        if raw_row is None:
            break
        row = (
            dict(raw_row)
            if isinstance(raw_row, dict)
            else {columns[index]: raw_row[index] for index in range(len(columns))}
        )
        if "source_text" in row:
            raise ValueError("Candidate query returned source text.")
        invalid_text = row.get(_SLIDES_SOURCE_INVALID_TEXT)
        if not isinstance(invalid_text, (bool, int)) or invalid_text not in (0, 1):
            raise ValueError("Invalid source text validation marker.")
        if invalid_text:
            raise ValueError("Invalid source text.")
        full_chars = row.get(_SLIDES_SOURCE_FULL_CHARS)
        if isinstance(full_chars, bool) or not isinstance(full_chars, int) or full_chars < 1:
            raise ValueError("Invalid source candidate character length.")
        rows.append(row)
    return rows


def _read_slides_source_projection_rows(
    cursor: Any,
    *,
    max_materialized_chars: int,
) -> list[dict[str, Any]]:
    """Read already SQL-bounded single-field source projections."""
    columns = [column[0] for column in cursor.description] if cursor.description else []
    rows: list[dict[str, Any]] = []
    materialized_chars = 0
    while True:
        raw_row = cursor.fetchone()
        if raw_row is None:
            break
        row = (
            dict(raw_row)
            if isinstance(raw_row, dict)
            else {columns[index]: raw_row[index] for index in range(len(columns))}
        )
        source_text = row.get("source_text")
        projection_cap = row.get("projection_cap")
        if isinstance(projection_cap, bool) or not isinstance(projection_cap, int) or projection_cap < 1:
            raise ValueError("Invalid source projection cap.")
        invalid_text = row.get(_SLIDES_SOURCE_INVALID_TEXT)
        if not isinstance(invalid_text, (bool, int)) or invalid_text not in (0, 1):
            raise ValueError("Invalid source text validation marker.")
        if invalid_text:
            raise ValueError("Invalid source text.")
        if not isinstance(source_text, str) or "\x00" in source_text or len(source_text) > projection_cap:
            raise ValueError("Invalid bounded source projection.")
        materialized_chars += len(source_text)
        if materialized_chars > max_materialized_chars:
            raise ValueError("Source projection exceeded its aggregate bound.")
        truncated = row.get(_SLIDES_SOURCE_TRUNCATED)
        if not isinstance(truncated, (bool, int)) or truncated not in (0, 1):
            raise ValueError("Invalid source projection truncation marker.")
        row[_SLIDES_SOURCE_TRUNCATED] = bool(truncated)
        rows.append(row)
    return rows


_RETRIEVAL_PLAN_SEARCH_MODES = frozenset({"fts", "vector", "hybrid"})
_RETRIEVAL_PLAN_SOURCE_ALIASES = {
    "character": DataSource.CHARACTER_CARDS,
    "characters": DataSource.CHARACTER_CARDS,
    "character_cards": DataSource.CHARACTER_CARDS,
    "character_cards_db": DataSource.CHARACTER_CARDS,
    "chats": DataSource.CHAT_HISTORY,
    "chat": DataSource.CHAT_HISTORY,
    "chat_history": DataSource.CHAT_HISTORY,
    "chat_history_db": DataSource.CHAT_HISTORY,
    "conversation": DataSource.CHAT_HISTORY,
    "conversations": DataSource.CHAT_HISTORY,
    "notes_db": DataSource.NOTES,
    "media": DataSource.MEDIA_DB,
    "media_db_path": DataSource.MEDIA_DB,
    "kanban_db": DataSource.KANBAN,
    "task_board": DataSource.KANBAN,
    "task_boards": DataSource.KANBAN,
    "tasks": DataSource.KANBAN,
    "prompt": DataSource.PROMPTS,
    "prompts_db": DataSource.PROMPTS,
    "worldbook": DataSource.WORLD_BOOKS,
    "worldbooks": DataSource.WORLD_BOOKS,
    "world_book": DataSource.WORLD_BOOKS,
    "world_books_db": DataSource.WORLD_BOOKS,
    "dictionary": DataSource.DICTIONARIES,
    "chat_dictionary": DataSource.DICTIONARIES,
    "chat_dictionaries": DataSource.DICTIONARIES,
    "chat_dictionaries_db": DataSource.DICTIONARIES,
}


def _normalize_plan_sources(plan: RetrievalPlan) -> list[DataSource]:
    normalized: list[DataSource] = []
    for raw_source in plan.sources:
        try:
            if isinstance(raw_source, DataSource):
                source = raw_source
            else:
                source_text = str(raw_source).strip().lower()
                source = _RETRIEVAL_PLAN_SOURCE_ALIASES.get(source_text) or DataSource(source_text)
        except (TypeError, ValueError):
            continue
        if source not in normalized:
            normalized.append(source)
    return normalized


def _config_from_retrieval_plan(
    config: Optional[RetrievalConfig],
    plan: RetrievalPlan,
) -> RetrievalConfig:
    effective = replace(config or RetrievalConfig())

    try:
        plan_top_k = int(plan.top_k)
    except (TypeError, ValueError):
        plan_top_k = int(effective.max_results or 10)
    effective.max_results = max(1, plan_top_k)

    try:
        effective.min_score = float(plan.min_score)
    except (TypeError, ValueError):
        pass

    search_mode = str(plan.search_mode or "").strip().lower()
    if search_mode in _RETRIEVAL_PLAN_SEARCH_MODES:
        effective.use_fts = search_mode in {"fts", "hybrid"}
        effective.use_vector = search_mode in {"vector", "hybrid"}

    return effective


def _index_namespace_from_retrieval_plan(
    plan: RetrievalPlan,
    sources: list[DataSource],
) -> Optional[str]:
    if plan.index_namespace is not None:
        return plan.index_namespace
    if DataSource.MEDIA_DB in sources:
        return plan.collection_names.get(DataSource.MEDIA_DB.value)
    return None


class BaseRetriever(ABC):
    """Base class for database-specific retrievers."""

    def __init__(
        self, db_path: Optional[str], config: Optional[RetrievalConfig] = None, *, db_adapter: Optional[Any] = None
    ) -> None:
        """Initialise the retriever with optional backend adapters."""
        self.config = config or RetrievalConfig()
        self._db_adapter = db_adapter
        self.db_path = self._validate_path(db_path) if db_path else None
        self._production_mode = is_production_like_env()
        # In production, prefer adapters over any raw SQL fallbacks
        if self._production_mode and self._db_adapter is None:
            logger.warning(
                f"Production mode active: no DB adapter provided for {self.__class__.__name__}. "
                "Raw SQL fallback is disabled and calls will fail without an adapter."
            )
        if self._db_adapter is None and self.db_path is None:
            raise MissingDatabasePathError()

    def _validate_path(self, path: Optional[str]) -> Optional[str]:
        """Validate and normalise database paths while guarding against traversal.

        Accepts strings or pathlib.Path instances for convenience.
        """
        if path is None:
            return None
        # Normalise non-string inputs (e.g., pathlib.Path) early
        try:
            if not isinstance(path, str):
                path = str(path)
        except (TypeError, ValueError) as exc:
            logger.error(f"Path normalization error for '{path}': {exc}")
            raise PathNormalizationError() from exc

        memory_path = _normalize_sqlite_memory_path(path)
        if memory_path is not None:
            return memory_path

        # Handle URI schemes - only allow file:// and validate the path component
        if "://" in path:
            if path.startswith("file://"):
                # Extract and decode the path component
                extracted_path = _extract_file_uri_path(path)
                extracted_parts = [part.lower() for part in extracted_path.split("/") if part]
                if (
                    extracted_path.startswith("/")
                    and extracted_parts
                    and extracted_parts[0] in {"etc", "proc", "sys", "dev", "boot", "root"}
                ):
                    raise RestrictedDatabasePathError()
                # Recursively validate the extracted path (this will catch traversal, etc.)
                validated = self._validate_path(extracted_path)
                if validated is None:
                    raise InvalidFileUriError()
                # Return only the validated absolute path - drop query params and URI scheme
                # This prevents SQLite URI mode options that could be dangerous
                return validated
            else:
                # Reject non-file URI schemes (http://, ftp://, etc.)
                scheme = path.split("://")[0]
                logger.warning(f"Rejected unsupported URI scheme: {scheme}")
                raise UnsupportedDatabaseSchemeError()

        # Check for path traversal sequences BEFORE resolving
        # This catches attempts like "../../../etc/passwd" before they get normalized
        if _RESIDUAL_ENCODED_PATH_CONTROL_RE.search(path):
            logger.warning(f"Residual encoded path-control sequence detected in: {path}")
            raise SuspiciousDatabasePathError()
        normalized_input_path = path.replace("\\", "/")
        if normalized_input_path.startswith("/"):
            first_component = normalized_input_path.split("/", 2)[1].lower()
            if first_component in {"etc", "proc", "sys", "dev", "boot", "root"}:
                raise RestrictedDatabasePathError()
        if ".." in path:
            logger.warning(f"Path traversal attempt detected in: {path}")
            raise PathTraversalError()

        try:
            path_obj = Path(path)
            abs_path = path_obj.resolve()
            path_str = str(abs_path)
        except (OSError, RuntimeError, ValueError) as exc:
            logger.error(f"Path validation error for '{path}': {exc}")
            raise PathResolutionError() from exc

        # Check for suspicious system paths in the resolved path
        suspicious_patterns = [
            "/etc/",
            "/proc/",
            "/sys/",
            "\\System32\\",
            "\\Windows\\",
        ]
        for pattern in suspicious_patterns:
            if pattern in path_str:
                logger.warning(f"Suspicious path pattern detected: {pattern} in {path_str}")
                raise SuspiciousDatabasePathError()
        if abs_path.parts and abs_path.parts[0] == "/" and len(abs_path.parts) > 1:
            restricted_dirs = ["etc", "proc", "sys", "dev", "boot", "root"]
            if abs_path.parts[1] in restricted_dirs:
                raise RestrictedDatabasePathError()
        parent_dir = abs_path.parent
        if not parent_dir.exists():
            logger.warning(f"Parent directory does not exist: {parent_dir}")
        return str(abs_path)

    @abstractmethod
    async def retrieve(
        self,
        query: str,
        **kwargs: Any,
    ) -> list[Document]:
        """Retrieve documents from database."""
        raise NotImplementedError

    @abstractmethod
    async def get_metadata(self, doc_id: str) -> dict[str, Any]:
        """Get metadata for a document."""
        raise NotImplementedError

    def _execute_query(self, query: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        """Execute SQL query and return results as dictionaries."""
        if self._db_adapter is not None:
            try:
                execute_query = getattr(self._db_adapter, "execute_query", None)
                if not callable(execute_query):
                    logger.error("DB adapter missing execute_query()")
                    return []
                cursor = execute_query(query, params)
                if cursor is None:
                    return []
                fetched = cursor.fetchall() or []
                return [dict(row) if not isinstance(row, dict) else row for row in fetched]
            except (AttributeError, OSError, RuntimeError, TypeError, ValueError, sqlite3.Error) as exc:
                logger.error(f"Backend query error: {exc}")
                return []
        # Disallow raw SQL fallback in production to honor project DB abstraction policy
        if getattr(self, "_production_mode", False):
            raise RawSqlFallbackDisabledError(self.__class__.__name__)
        if not self.db_path:
            logger.error("No database path available for direct query execution.")
            return []
        try:
            # Avoid logging raw SQL and params in production to reduce leakage risk
            if not getattr(self, "_production_mode", False):
                logger.debug(f"Executing query: {query[:100]}...")
                logger.debug(f"With params: {params}")
                logger.debug(f"Database path: {self.db_path}")
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute(query, params)
                results = cursor.fetchall()
                logger.debug(f"Query returned {len(results)} results")
                return [dict(row) for row in results]
        except (sqlite3.Error, OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.error(f"Database query error: {exc}")
            if not getattr(self, "_production_mode", False):
                logger.error(f"Query was: {query}")
                logger.error(f"Params were: {params}")
                logger.error(f"Database path: {self.db_path}")
            return []

    async def _execute_query_async(
        self,
        query: str,
        params: tuple[Any, ...] = (),
    ) -> list[dict[str, Any]]:
        """Execute a synchronous backend query without blocking the event loop."""
        return await asyncio.to_thread(self._execute_query, query, params)


class MediaDBRetriever(BaseRetriever):
    """Retriever for Media_DB (main content database)."""

    def __init__(
        self,
        db_path: Optional[str],
        config: Optional[RetrievalConfig] = None,
        user_id: str = "0",
        media_db: Optional[Any] = None,
        credential_runtime: Any = None,
    ) -> None:
        """Initialize MediaDBRetriever with optional vector store."""
        super().__init__(db_path, config, db_adapter=media_db)
        # Prefer an explicit adapter, otherwise try to attach the canonical media DB adapter.
        attached = None
        own = False
        if media_db is None:
            attached = self._maybe_attach_media_db(self.db_path)
            own = attached is not None
        self.media_db = media_db or attached
        self._db_adapter = self.media_db
        self._own_media_db = own
        self.user_id = user_id
        self.credential_runtime = credential_runtime
        self.vector_warnings: set[str] = set()
        self.vector_store: Optional[VectorStoreAdapter] = None
        if self.config.use_vector:
            self._initialize_vector_store()

    def _maybe_attach_media_db(self, db_path: Optional[str]):
        """Best-effort: attach a content DB adapter when a canonical media DB path is provided.

        This enables robust retrieval in tests/CI where only the sqlite path is provided.
        """
        if not db_path:
            return None
        try:
            # Defensive re-validation in case callers bypass BaseRetriever.
            validated_path = self._validate_path(db_path)
            if not validated_path:
                return None
            return create_media_database("rag_service", db_path=validated_path)
        except MediaDatabaseError as exc:
            message = str(exc).lower()
            if "no such column" in message or "schema" in message:
                logger.debug("Skipping Media DB adapter attach for incompatible schema: {}", exc)
                return None
            raise
        except (
            AttributeError,
            OSError,
            RuntimeError,
            TypeError,
            sqlite3.Error,
        ):
            return None

    def close(self):
        try:
            if self._own_media_db and self.media_db is not None:
                close_fn = getattr(self.media_db, "close_connection", None)
                if callable(close_fn):
                    close_fn()
        except (AttributeError, RuntimeError, TypeError, ValueError):
            pass

    def _initialize_vector_store(self):
        """Initialize vector store adapter if configured."""
        try:
            # Try to get vector store from settings
            from tldw_Server_API.app.core.config import settings

            settings_dict: dict[str, Any] = dict(settings)
            self.vector_store = create_from_settings_for_user(settings_dict, self.user_id)
            if self.vector_store is not None:
                logger.info(f"Vector store adapter initialized for MediaDBRetriever with user_id={self.user_id}")
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as e:
            logger.warning(f"Could not initialize vector store: {e}")
            self.vector_store = None

    async def retrieve_slides_source_candidates_v1(
        self,
        *,
        query: str,
        owner_user_id: str,
        top_k: int,
    ) -> list[Document]:
        """Search owner-local chunk FTS while returning metadata only."""
        if self.media_db is None:
            raise RAGDatabaseError(
                "The owner-local media database is unavailable.",
                database_name="media",
                operation_type="slides_source_retrieval",
            )
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if not isinstance(owner_user_id, str) or not owner_user_id.strip():
            raise ValueError("owner_user_id must be a non-empty string")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 100:
            raise ValueError("top_k must be an integer between 1 and 100")

        backend_type = getattr(self.media_db, "backend_type", None)
        formatted_text = """
            '# ' || COALESCE(NULLIF(TRIM(m.title), ''), CAST(u.uuid AS TEXT), 'source') || '

' || COALESCE(u.chunk_text, '')
        """
        if backend_type == BackendType.SQLITE:
            fts_query = _build_slides_source_fts_query(query)
            if fts_query is None:
                return []
            sql = f"""
                SELECT
                    u.uuid AS chunk_uuid,
                    u.media_id,
                    LENGTH({formatted_text}) AS _standalone_source_full_chars,
                    INSTR({formatted_text}, CHAR(0)) > 0 AS _standalone_source_invalid_text,
                    u.chunk_index,
                    bm25(unvectorized_chunks_fts) AS rank
                FROM unvectorized_chunks_fts
                JOIN UnvectorizedMediaChunks u ON unvectorized_chunks_fts.rowid = u.id
                JOIN Media m ON u.media_id = m.id
                WHERE unvectorized_chunks_fts MATCH ?
                  AND m.deleted = 0
                  AND m.is_trash = 0
                  AND u.deleted = 0
                  AND (m.owner_user_id IS NULL OR CAST(m.owner_user_id AS TEXT) = ?)
                ORDER BY rank ASC, u.id ASC
                LIMIT ?
            """  # nosec B608 - fixed expression only.
            params = (
                fts_query,
                owner_user_id.strip(),
                top_k,
            )
        else:
            sql = f"""
                SELECT
                    u.uuid AS chunk_uuid,
                    u.media_id,
                    LENGTH({formatted_text}) AS _standalone_source_full_chars,
                    FALSE AS _standalone_source_invalid_text,
                    u.chunk_index,
                    ts_rank(
                        u.unvectorized_chunks_fts_tsv,
                        plainto_tsquery('english', ?)
                    ) AS rank
                FROM unvectorizedmediachunks u
                JOIN media m ON u.media_id = m.id
                WHERE m.deleted = FALSE
                  AND m.is_trash = FALSE
                  AND u.deleted = FALSE
                  AND COALESCE(CAST(m.owner_user_id AS TEXT), m.client_id) = ?
                  AND u.unvectorized_chunks_fts_tsv @@ plainto_tsquery('english', ?)
                ORDER BY rank DESC, u.id ASC
                LIMIT ?
            """  # nosec B608 - fixed expression only.
            params = (
                query,
                owner_user_id.strip(),
                query,
                top_k,
            )

        try:
            cursor = self.media_db.execute_query(
                sql,
                params,
                log_errors=False,
            )
            rows = _read_slides_source_candidate_rows(cursor)
        except Exception as exc:  # noqa: BLE001 - closed boundary normalizes DB failures
            raise _slides_source_db_error(
                "Media source candidate retrieval failed.",
                database_name="media",
                db=self.media_db,
                exc=exc,
            ) from None

        raw_ranks: list[float] = []
        for row in rows:
            try:
                raw_ranks.append(float(row.get("rank") or 0.0))
            except (TypeError, ValueError):
                raw_ranks.append(0.0)
        scores = _normalize_scores(
            [-rank for rank in raw_ranks] if backend_type == BackendType.SQLITE else raw_ranks,
            method="minmax",
        )
        documents: list[Document] = []
        for row, score in zip(rows, scores):
            metadata: dict[str, Any] = {
                "media_id": str(row.get("media_id")),
                "chunk_index": int(row.get("chunk_index") or 0),
                "source": "media_db",
                _SLIDES_SOURCE_FULL_CHARS: row[_SLIDES_SOURCE_FULL_CHARS],
                _SLIDES_SOURCE_PROJECTION_KEY: str(row.get("chunk_uuid")),
            }
            documents.append(
                Document(
                    id=str(row.get("chunk_uuid")),
                    content="",
                    source=DataSource.MEDIA_DB,
                    metadata=metadata,
                    score=float(score),
                    chunk_index=metadata["chunk_index"],
                )
            )
        return documents

    async def project_slides_source_documents_v1(
        self,
        *,
        projections: list[tuple[Document, int]],
        owner_user_id: str,
    ) -> list[Document]:
        """Fetch selected media text once, bounded by caller-provided caps."""
        if self.media_db is None:
            raise RAGDatabaseError(
                "The owner-local media database is unavailable.",
                database_name="media",
                operation_type="slides_source_retrieval",
            )
        if not isinstance(owner_user_id, str) or not owner_user_id.strip():
            raise ValueError("owner_user_id must be a non-empty string")
        if not projections:
            return []
        values_sql = _slides_source_requested_values(len(projections))
        params: list[Any] = []
        for order, (candidate, char_cap) in enumerate(projections):
            projection_key = candidate.metadata.get(_SLIDES_SOURCE_PROJECTION_KEY)
            if candidate.source is not DataSource.MEDIA_DB or not isinstance(projection_key, str) or not projection_key:
                raise ValueError("Invalid media source candidate.")
            if isinstance(char_cap, bool) or not isinstance(char_cap, int) or char_cap < 1:
                raise ValueError("Invalid media source projection cap.")
            params.extend((projection_key, char_cap, order))

        formatted_text = """
            '# ' || COALESCE(NULLIF(TRIM(m.title), ''), CAST(u.uuid AS TEXT), 'source') || '

' || COALESCE(u.chunk_text, '')
        """
        backend_type = getattr(self.media_db, "backend_type", None)
        invalid_text = "INSTR({formatted_text}, CHAR(0)) > 0" if backend_type == BackendType.SQLITE else "FALSE"
        owner_filter = (
            "(m.owner_user_id IS NULL OR CAST(m.owner_user_id AS TEXT) = ?)"
            if backend_type == BackendType.SQLITE
            else "COALESCE(CAST(m.owner_user_id AS TEXT), m.client_id) = ?"
        )
        sql = """
            SELECT
                requested.projection_order,
                requested.projection_cap,
                SUBSTR({formatted_text}, 1, requested.projection_cap) AS source_text,
                LENGTH({formatted_text}) > requested.projection_cap AS _standalone_source_projection_truncated,
                {invalid_text} AS _standalone_source_invalid_text
            FROM ({values_sql}) AS requested
            JOIN {chunks_table} u ON CAST(u.uuid AS TEXT) = requested.projection_key
            JOIN {media_table} m ON u.media_id = m.id
            WHERE m.deleted = {false_value}
              AND m.is_trash = {false_value}
              AND u.deleted = {false_value}
              AND {owner_filter}
            ORDER BY requested.projection_order ASC
        """.format(  # nosec B608 - placeholders and fixed identifiers only.
            values_sql=values_sql,
            formatted_text=formatted_text,
            invalid_text=invalid_text.format(formatted_text=formatted_text),
            chunks_table=(
                "UnvectorizedMediaChunks" if backend_type == BackendType.SQLITE else "unvectorizedmediachunks"
            ),
            media_table="Media" if backend_type == BackendType.SQLITE else "media",
            false_value="0" if backend_type == BackendType.SQLITE else "FALSE",
            owner_filter=owner_filter,
        )
        params.append(owner_user_id.strip())
        try:
            cursor = self.media_db.execute_query(
                sql,
                tuple(params),
                log_errors=False,
            )
            rows = _read_slides_source_projection_rows(
                cursor,
                max_materialized_chars=sum(cap for _, cap in projections),
            )
        except Exception as exc:  # noqa: BLE001 - closed boundary normalizes DB failures
            raise _slides_source_db_error(
                "Bounded media source projection failed.",
                database_name="media",
                db=self.media_db,
                exc=exc,
            ) from None

        documents: list[Document] = []
        seen_orders: set[int] = set()
        for row in rows:
            order = row.get("projection_order")
            if (
                isinstance(order, bool)
                or not isinstance(order, int)
                or not 0 <= order < len(projections)
                or order in seen_orders
            ):
                raise RAGDatabaseError(
                    "Bounded media source projection failed.",
                    database_name="media",
                    operation_type="slides_source_retrieval",
                ) from None
            seen_orders.add(order)
            candidate, _ = projections[order]
            metadata = dict(candidate.metadata)
            metadata.pop(_SLIDES_SOURCE_FULL_CHARS, None)
            metadata.pop(_SLIDES_SOURCE_PROJECTION_KEY, None)
            metadata[_SLIDES_SOURCE_PREFORMATTED] = True
            if row.get(_SLIDES_SOURCE_TRUNCATED):
                metadata[_SLIDES_SOURCE_TRUNCATED] = True
            documents.append(
                replace(
                    candidate,
                    content=row["source_text"],
                    metadata=metadata,
                )
            )
        return documents

    async def retrieve_slides_source_documents_v1(
        self,
        *,
        query: str,
        owner_user_id: str,
        max_source_chars: int,
        top_k: int,
    ) -> list[Document]:
        """Run strict bounded chunk FTS without media-level or vector fallback."""
        if isinstance(max_source_chars, bool) or not isinstance(max_source_chars, int) or max_source_chars < 1:
            raise ValueError("max_source_chars must be a positive integer")
        candidates = await self.retrieve_slides_source_candidates_v1(
            query=query,
            owner_user_id=owner_user_id,
            top_k=top_k,
        )
        selected, caps = _allocate_slides_source_projection_caps(
            candidates,
            total_chars=max_source_chars,
            separator_chars=0,
        )
        return await self.project_slides_source_documents_v1(
            projections=list(zip(selected, caps)),
            owner_user_id=owner_user_id,
        )

    async def retrieve(self, query: str, media_type: Optional[str] = None, **kwargs) -> list[Document]:
        """Keep synchronous database and chunk work off the request event loop."""
        cancelled = threading.Event()
        try:
            # "Could you write a summary of X" asks about X: its other words would find unrelated sources.
            topic = _topic_after_request(query)
            documents = await asyncio.to_thread(
                self._retrieve_sync, topic or query, media_type, _cancelled=cancelled, **kwargs,
            )
            if topic and not documents:
                documents = await asyncio.to_thread(
                    self._retrieve_sync, query, media_type, _cancelled=cancelled, **kwargs,
                )
            return documents
        finally:
            cancelled.set()

    def _retrieve_sync(self, query: str, media_type: Optional[str] = None, **kwargs) -> list[Document]:
        """Retrieve documents using the adapter's worker-local database connection."""
        cancelled = kwargs.get("_cancelled")
        if cancelled is not None and cancelled.is_set():
            return []
        if self.media_db is not None:
            # Branch on FTS level when FTS search is enabled
            try:
                if self.config.use_fts and getattr(self.config, "fts_level", "media") == "chunk":
                    if "enable_text_late_chunking" in kwargs:
                        prefer_text_late_chunking = bool(kwargs.get("enable_text_late_chunking"))
                    else:
                        prefer_text_late_chunking = bool(getattr(self.config, "enable_text_late_chunking", False))
                    if prefer_text_late_chunking:
                        media_documents = self._retrieve_via_backend(
                            query,
                            media_type,
                            apply_min_score=False,
                            **kwargs,
                        )
                        late_chunk_documents = self._late_chunk_media_documents(
                            query,
                            media_documents,
                            **kwargs,
                        )
                        if late_chunk_documents:
                            return late_chunk_documents
                        return media_documents
                    if not re.search(r"\w", query):
                        return []
                    chunk_documents, chunk_raw_count = self._retrieve_chunk_fts_with_stats(query, media_type, **kwargs)
                    if cancelled is not None and cancelled.is_set():
                        return []
                    if chunk_raw_count > 0:
                        return chunk_documents
                    strict = _is_strict_fts_query(query)
                    if strict and not _MEDIA_FTS_SCOPE_RE.search(query):
                        return []
                    term_query = None if strict else _derive_bounded_media_term_query(
                        query, max_terms=32 if kwargs.get("allowed_media_ids") else 8,
                    )
                    if term_query:
                        # The bounded natural compiler has already admitted any
                        # two-letter terms as explicit uppercase acronyms.
                        fallback_terms = _extract_media_query_terms(term_query, max_terms=32, min_term_length=2)
                        # PostgreSQL already stems its English tsvector; its
                        # tsquery parser does not accept a lone SQLite prefix.
                        candidate_query = (
                            _natural_media_chunk_query(fallback_terms)
                            if getattr(self.media_db, "backend_type", None) == BackendType.SQLITE
                            else term_query
                        )
                        agency = _comparison_agency(query, fallback_terms) if kwargs.get("allowed_media_ids") else None
                        chunk_documents, chunk_raw_count = self._retrieve_chunk_fts_with_stats(
                            candidate_query, media_type,
                            _fallback_query_terms=fallback_terms, _comparison_pool=bool(agency), **kwargs,
                        )
                        if agency and chunk_documents and not (cancelled and cancelled.is_set()):
                            # The broad OR query can exhaust its candidate pool on just one actor.
                            # Reuse the same visibility, media, date and minimum-score constraints.
                            focused, _ = self._retrieve_chunk_fts_with_stats(
                                agency.lower(), media_type, _fallback_query_terms=fallback_terms,
                                _comparison_pool=True, **kwargs,
                            )
                            unique = {doc.id: doc for doc in [*focused, *chunk_documents]}
                            pooled = sorted(unique.values(), key=lambda doc: doc.score, reverse=True)
                            limit = kwargs.get("query_max_results", self.config.max_results)
                            chunk_documents = _rank_comparison_subjects(pooled, query, agency)[:limit]
                        if cancelled is not None and cancelled.is_set():
                            return []
                        if chunk_raw_count > 0:
                            return chunk_documents
                    media_documents = self._retrieve_via_backend(
                        query,
                        media_type,
                        apply_min_score=False,
                        **kwargs,
                    )
                    if cancelled is not None and cancelled.is_set():
                        return []
                    # A search miss is not evidence that persisted chunks need rebuilding. The chunk index
                    # has no titles, so a prepared source that only matches by title gives its opening.
                    prepared = [doc for doc in media_documents if self.media_db.has_unvectorized_chunks(int(doc.id))]
                    if prepared and len(prepared) == len(media_documents):
                        if not _MEDIA_FTS_SCOPE_RE.search(query):
                            # The full text can match where the stored chunks do not. That says nothing about the opening.
                            prepared = self._retrieve_via_backend(
                                query, media_type, apply_min_score=False, _search_fields=["title"], **kwargs,
                            )
                        return self._opening_passages(prepared, **kwargs)
                    media_documents = [doc for doc in media_documents if doc not in prepared]
                    late_chunk_documents = self._late_chunk_media_documents(
                        query,
                        media_documents,
                        **kwargs,
                    )
                    if late_chunk_documents:
                        return late_chunk_documents
                    return media_documents
            except (AttributeError, RuntimeError, TypeError, ValueError):
                # Fall back gracefully to media-level
                pass
            return self._retrieve_via_backend(query, media_type, **kwargs)

        documents = []

        # Build FTS query
        fts_query = self._build_fts_query(query)

        # Column weights for bm25(title, content)
        title_w = 2.0
        content_w = 1.0
        try:
            from tldw_Server_API.app.core.config import settings as _settings

            # Allow nested RAG.FTS config or flat vars
            title_w = float(
                (_settings.get("RAG", {}) or {}).get("fts_title_weight", _settings.get("FTS_TITLE_WEIGHT", 2.0))
            )
            content_w = float(
                (_settings.get("RAG", {}) or {}).get("fts_content_weight", _settings.get("FTS_CONTENT_WEIGHT", 1.0))
            )
        except (AttributeError, RuntimeError, TypeError, ValueError):
            pass

        # Build SQL with filters
        sql = """
            SELECT
                m.id,
                m.title,
                m.content,
                m.type,
                m.url,
                m.ingestion_date,
                m.transcription_model,
                bm25(media_fts, ?, ?) as rank
            FROM media_fts
            JOIN media m ON media_fts.rowid = m.id
            WHERE media_fts MATCH ?
        """

        params = [title_w, content_w, fts_query]

        # Add media type filter
        if media_type:
            sql += " AND m.type = ?"
            params.append(media_type)

        # Add date filter
        if self.config.date_filter:
            start_date, end_date = self.config.date_filter
            sql += " AND m.ingestion_date BETWEEN ? AND ?"
            params.extend([start_date.isoformat(), end_date.isoformat()])

        # Optional restriction to specific media IDs
        allowed_media_ids = kwargs.get("allowed_media_ids")
        if allowed_media_ids and isinstance(allowed_media_ids, (list, tuple)):
            if not all(isinstance(mid, (int, str)) for mid in allowed_media_ids):
                raise ValueError("allowed_media_ids must be a list of ints or strings.")

            int_ids = [mid for mid in allowed_media_ids if isinstance(mid, int)]
            uuid_ids = [mid for mid in allowed_media_ids if isinstance(mid, str) and mid]
            filter_parts: list[str] = []

            if int_ids:
                placeholders = ",".join(["?"] * len(int_ids))
                filter_parts.append(f"m.id IN ({placeholders})")
                params.extend(int_ids)
            if uuid_ids:
                placeholders = ",".join(["?"] * len(uuid_ids))
                filter_parts.append(f"m.uuid IN ({placeholders})")
                params.extend(uuid_ids)
            if filter_parts:
                sql += f" AND ({' OR '.join(filter_parts)})"

        visibility_conditions: list[str] = []
        append_sqlite_media_visibility(visibility_conditions, params)
        for condition in visibility_conditions:
            sql += " AND " + condition

        # Add ordering and limit (bm25: lower is better on SQLite)
        sql += " ORDER BY rank ASC LIMIT ?"
        params.append(kwargs.get("query_max_results", self.config.max_results))

        # Execute query and normalize scores to [0,1] (higher is better)
        rows = list(self._execute_query(sql, tuple(params)))
        raw_scores = [float(r["rank"]) if r["rank"] is not None else 0.0 for r in rows]
        # bm25 (SQLite) is lower-better; invert before normalization
        inv_scores = [-s for s in raw_scores]
        norm = _normalize_scores(inv_scores, method="minmax") if rows else []

        # Convert to documents and apply min_score threshold on normalized scores
        min_score = float(self.config.min_score or 0.0)
        for row, score in zip(rows, norm):
            if score < min_score:
                continue
            doc = Document(
                id=str(row["id"]),
                content=row["content"] or "",
                source=DataSource.MEDIA_DB,
                metadata={
                    "title": row.get("title"),
                    "media_type": row.get("type"),
                    "url": row.get("url"),
                    "created_at": row.get("ingestion_date"),
                    "transcription_model": row.get("transcription_model"),
                    "source": "media_db",
                    "source_id": str(row["id"]),
                    "source_type": "media_db",
                    "evidence_origin": "local_library",
                },
                score=float(score),
            )
            documents.append(doc)
        logger.debug(f"Retrieved {len(documents)} documents from Media_DB (normalized scores)")

        return documents

    def _retrieve_chunk_fts(self, query: str, media_type: Optional[str], **kwargs) -> list[Document]:
        documents, _raw_count = self._retrieve_chunk_fts_with_stats(query, media_type, **kwargs)
        return documents

    def _late_chunk_media_documents(
        self,
        query: str,
        media_documents: list[Document],
        **kwargs,
    ) -> list[Document]:
        if not media_documents:
            return []

        cancelled = kwargs.get("_cancelled")
        if cancelled is not None and cancelled.is_set():
            return []

        chunk_method = str(kwargs.get("chunk_method") or getattr(self.config, "chunk_method", None) or "sentences")
        chunk_size = (
            _coerce_int(kwargs.get("chunk_size") or kwargs.get("max_chunk_size"))
            or _coerce_int(getattr(self.config, "chunk_size", None))
            or 500
        )
        chunk_overlap = (
            _coerce_int(kwargs.get("chunk_overlap")) or _coerce_int(getattr(self.config, "chunk_overlap", None)) or 50
        )
        chunk_language = kwargs.get("chunk_language") or getattr(self.config, "chunk_language", None)
        query_terms = _extract_media_query_terms(query)

        try:
            chunker = _get_late_chunker()
        except ImportError:
            logger.debug("Late chunk media retrieval skipped because Chunker is unavailable")
            return []
        except (AttributeError, RuntimeError, ValueError) as exc:
            logger.debug(f"Late chunk media retrieval skipped because Chunker could not initialize: {exc}")
            return []

        try:
            import os as _os

            late_chunk_doc_cap = max(1, int(_os.getenv("RAG_LATE_CHUNK_MAX_DOCS", "5") or 5))
        except (TypeError, ValueError):
            late_chunk_doc_cap = 5
        late_chunk_docs: list[Document] = []
        max_results = kwargs.get("query_max_results", self.config.max_results)
        media_documents = media_documents[: max(1, min(max_results, late_chunk_doc_cap))]
        # Large sources require ingestion-time chunks; never silently inspect a prefix.
        if any(len(doc.content or "") > 200_000 for doc in media_documents):
            raise RAGDatabaseError(
                "Prepare stored chunks for these sources before searching their full text.",
                database_name="media", operation_type="late_chunk",
            )
        for parent_rank, media_doc in enumerate(media_documents):
            if cancelled is not None and cancelled.is_set():
                return []
            parent_text = str(media_doc.content or "")
            if not parent_text:
                continue

            try:
                flat_chunks = chunker.chunk_text_hierarchical_flat(
                    parent_text,
                    method=chunk_method,
                    max_size=chunk_size,
                    overlap=chunk_overlap,
                    language=chunk_language,
                )
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug(
                    "Late chunking failed for media document {}: {}",
                    media_doc.id,
                    exc,
                )
                continue

            if not isinstance(flat_chunks, list) or not flat_chunks:
                continue

            total_chunks = len(flat_chunks)
            parent_score = float(getattr(media_doc, "score", 0.0) or 0.0)
            for idx, chunk_item in enumerate(flat_chunks):
                if cancelled is not None and cancelled.is_set():
                    return []
                if not isinstance(chunk_item, dict):
                    continue
                chunk_text = str(chunk_item.get("text") or "").strip()
                if not chunk_text:
                    continue

                chunk_metadata = chunk_item.get("metadata") or {}
                if not isinstance(chunk_metadata, dict):
                    chunk_metadata = {}

                md: dict[str, Any] = dict(media_doc.metadata or {})
                md.update(
                    {
                        "media_id": str(media_doc.id),
                        "chunk_index": idx,
                        "total_chunks": total_chunks,
                        "retrieval_mode": "late_chunk",
                        "source": "media_db",
                    }
                )

                for key in ("start_offset", "start_index"):
                    if key in chunk_metadata and chunk_metadata.get(key) is not None:
                        md["start_char"] = chunk_metadata.get(key)
                        break
                for key in ("end_offset", "end_index"):
                    if key in chunk_metadata and chunk_metadata.get(key) is not None:
                        md["end_char"] = chunk_metadata.get(key)
                        break
                for key in ("chunk_type", "paragraph_kind", "section_path", "ancestry_titles"):
                    if key in chunk_metadata and chunk_metadata.get(key) is not None and key not in md:
                        md[key] = chunk_metadata.get(key)

                page_spans = page_spans_for_range(md.get("page_map"), md.get("start_char"), md.get("end_char"))
                if page_spans:
                    md["page_spans"] = page_spans
                    md["page_number"] = page_spans[0]["page_number"]

                chunk_score = _score_media_chunk_text(
                    chunk_text,
                    query_terms,
                    title=str(media_doc.metadata.get("title") or ""),
                )
                combined_score = (parent_score * 0.1) + (chunk_score * 0.9)
                # Earlier parent matches and earlier chunks should win ties.
                combined_score -= (parent_rank * 0.0001) + (idx * 0.00001)

                doc = Document(
                    id=f"late_chunk:{media_doc.id}:{idx}",
                    content=chunk_text,
                    source=DataSource.MEDIA_DB,
                    metadata=md,
                    score=combined_score,
                    source_document_id=str(media_doc.id),
                    source_document_metadata=dict(media_doc.metadata or {}),
                    parent_id=str(media_doc.id),
                    chunk_index=idx,
                    total_chunks=total_chunks,
                    start_char=md.get("start_char"),
                    end_char=md.get("end_char"),
                )
                _apply_location_metadata(doc)
                late_chunk_docs.append(doc)

        late_chunk_docs.sort(key=lambda item: float(getattr(item, "score", 0.0)), reverse=True)
        return late_chunk_docs[:max_results]

    def _retrieve_chunk_fts_with_stats(
        self,
        query: str,
        media_type: Optional[str],
        **kwargs,
    ) -> tuple[list[Document], int]:
        """Retrieve chunk-level matches using FTS5 over UnvectorizedMediaChunks.

        For SQLite: uses virtual table `unvectorized_chunks_fts`.
        For Postgres: uses tsvector column on `unvectorized_media_chunks` (created via backend).
        """
        if self.media_db is None:
            return [], 0

        fallback_terms = kwargs.get("_fallback_query_terms")
        # Rerank only natural-question fallback. Explicit FTS expressions retain
        # their exact matching and scoring policy, including score thresholds.
        comparison_pool = bool(kwargs.get("_comparison_pool") and fallback_terms)
        max_results = kwargs.get("query_max_results", self.config.max_results)
        candidate_limit = 256 if comparison_pool else 128 if fallback_terms else max_results
        backend_type = getattr(self.media_db, "backend_type", None)
        params: list[Any] = []
        if backend_type == BackendType.SQLITE:
            # Build SQLite FTS query and SQL
            fts_query = self._build_fts_query(query)
            sql = """
                SELECT
                    u.uuid AS chunk_uuid,
                    u.id   AS chunk_rowid,
                    u.media_id,
                    u.chunk_text,
                    u.start_char,
                    u.end_char,
                    u.chunk_type,
                    u.chunk_index,
                    u.metadata AS chunk_metadata,
                    m.title,
                    m.type AS media_type,
                    m.url,
                    bm25(unvectorized_chunks_fts) AS rank
                FROM unvectorized_chunks_fts
                JOIN UnvectorizedMediaChunks u ON unvectorized_chunks_fts.rowid = u.id
                JOIN Media m ON u.media_id = m.id
                WHERE unvectorized_chunks_fts MATCH ?
                  AND m.deleted = 0 AND m.is_trash = 0 AND u.deleted = 0
            """
            params.append(fts_query)
        else:
            # Postgres tsquery path over generated tsvector column
            tsquery = FTSQueryTranslator.normalize_query(query, "postgresql")
            sql = (
                "SELECT "
                " u.uuid AS chunk_uuid, u.id AS chunk_rowid, u.media_id, u.chunk_text,"
                " u.start_char, u.end_char, u.chunk_type, u.chunk_index, u.metadata AS chunk_metadata,"
                " m.title, m.type AS media_type, m.url,"
                " ts_rank(u.unvectorized_chunks_fts_tsv, to_tsquery('english', ?)) AS rank"
                " FROM unvectorizedmediachunks u"
                " JOIN media m ON u.media_id = m.id"
                " WHERE m.deleted = 0 AND m.is_trash = 0 AND u.deleted = 0"
                "   AND u.unvectorized_chunks_fts_tsv @@ to_tsquery('english', ?)"
            )
            params.extend([tsquery, tsquery])
        if media_type:
            sql += " AND m.type = ?"
            params.append(media_type)

        # Optional restriction to specific media IDs
        allowed_media_ids = kwargs.get("allowed_media_ids")
        if allowed_media_ids and isinstance(allowed_media_ids, (list, tuple)):
            if not all(isinstance(mid, (int, str)) for mid in allowed_media_ids):
                raise ValueError("allowed_media_ids must be a list of ints or strings.")

            int_ids = [mid for mid in allowed_media_ids if isinstance(mid, int)]
            uuid_ids = [mid for mid in allowed_media_ids if isinstance(mid, str) and mid]
            filter_parts: list[str] = []

            if int_ids:
                placeholders = ",".join(["?"] * len(int_ids))
                filter_parts.append(f"m.id IN ({placeholders})")
                params.extend(int_ids)
            if uuid_ids:
                placeholders = ",".join(["?"] * len(uuid_ids))
                filter_parts.append(f"m.uuid IN ({placeholders})")
                params.extend(uuid_ids)
            if filter_parts:
                sql += f" AND ({' OR '.join(filter_parts)})"

        # Optional date filter against Media.ingestion_date
        if self.config.date_filter:
            start_date, end_date = self.config.date_filter
            sql += " AND m.ingestion_date BETWEEN ? AND ?"
            params.extend([start_date.isoformat(), end_date.isoformat()])

        if backend_type == BackendType.SQLITE:
            visibility_conditions: list[str] = []
            append_sqlite_media_visibility(visibility_conditions, params)
            for condition in visibility_conditions:
                sql += " AND " + condition

        # Order by relevance: SQLite bm25 prefers ASC; Postgres ts_rank prefers DESC
        if backend_type == BackendType.SQLITE:
            sql += " ORDER BY rank ASC LIMIT ?"
        else:
            sql += " ORDER BY rank DESC LIMIT ?"
        params.append(candidate_limit)

        try:
            execute_query = getattr(self.media_db, "execute_query", None)
            if not callable(execute_query):
                logger.error("Media DB adapter missing execute_query() for chunk FTS")
                return [], 0
            cursor = execute_query(sql, tuple(params))
            rows = cursor.fetchall() if cursor is not None else []
        except MediaDatabaseError:
            # Stray quotes and capitalized AND/OR/NOT can be invalid syntax. Search the words instead, once.
            words = " ".join(re.findall(r"\w+", query.lower()))
            if words and words != query:
                return self._retrieve_chunk_fts_with_stats(words, media_type, **kwargs)
            raise RAGDatabaseError(
                "Media search failed.", database_name="media", operation_type="search",
            ) from None
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.error(f"Chunk FTS query failed: {exc}")
            return [], 0

        docs: list[Document] = []

        # Normalize scores to [0,1] (higher is better)
        norm_scores: list[float] = []
        if rows:
            row_maps = [r if isinstance(r, dict) else dict(r) for r in rows]
            raw_vals: list[float] = []
            for rm in row_maps:
                rv = rm.get("rank")
                try:
                    raw_vals.append(float(rv) if rv is not None else 0.0)
                except (TypeError, ValueError):
                    raw_vals.append(0.0)
            if backend_type == BackendType.SQLITE:
                inv = [-v for v in raw_vals]
                norm_scores = _normalize_scores(inv, method="minmax")
            else:
                norm_scores = _normalize_scores(raw_vals, method="minmax")
        else:
            row_maps = []

        min_score = float(self.config.min_score or 0.0)
        for row, score_val in zip(row_maps, norm_scores):
            if not fallback_terms and float(score_val) < min_score:
                continue

            doc = self._chunk_document(row, float(score_val))
            if fallback_terms:
                doc.score = _score_natural_media_chunk(doc.content, doc.metadata, fallback_terms, float(score_val))
                if doc.score < min_score:
                    continue
            docs.append(doc)

        if fallback_terms:
            docs = _rank_media_fragments(docs, fallback_terms)[:candidate_limit if comparison_pool else max_results]
        return docs, len(rows)

    def _chunk_document(self, row: dict[str, Any], score: float) -> Document:
        """Build a passage from one stored chunk joined with its source."""
        md: dict[str, Any] = {}
        if self.config.include_metadata:
            md = {
                "title": row.get("title"),
                "media_type": row.get("media_type"),
                "url": row.get("url"),
                "media_id": str(row.get("media_id")) if row.get("media_id") is not None else None,
                "chunk_type": row.get("chunk_type"),
                "chunk_index": int(row.get("chunk_index") or 0),
                "start_char": row.get("start_char"),
                "end_char": row.get("end_char"),
                "source": "media_db",
            }

            # Optionally enrich with nearest section info from DocumentStructureIndex
            try:
                from tldw_Server_API.app.core.config import rag_enable_structure_index  # lazy import

                _enable_si = rag_enable_structure_index()
            except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
                _enable_si = True
            if _enable_si:
                try:
                    mid_raw = md.get("media_id")
                    st = md.get("start_char")
                    if self.media_db and mid_raw is not None and st is not None:
                        mid = int(str(mid_raw))
                        st_i = int(st)
                        lookup_section = getattr(self.media_db, "lookup_section_for_offset", None)
                        sec = lookup_section(mid, st_i) if callable(lookup_section) else None
                        if isinstance(sec, dict):
                            md["section_title"] = sec.get("title")
                            md["section_start"] = sec.get("start_char")
                            md["section_end"] = sec.get("end_char")
                            # Paragraph bounds default to chunk bounds
                            md.setdefault("paragraph_start", md.get("start_char"))
                            md.setdefault("paragraph_end", md.get("end_char"))
                except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
                    pass

            raw_meta = row.get("chunk_metadata")
            if raw_meta is not None:
                extra_meta: Optional[dict[str, Any]] = None
                try:
                    if isinstance(raw_meta, dict):
                        extra_meta = raw_meta
                    elif isinstance(raw_meta, (bytes, bytearray)):
                        extra_meta = json.loads(raw_meta.decode("utf-8", "ignore"))
                    elif isinstance(raw_meta, str):
                        extra_meta = json.loads(raw_meta)
                except (json.JSONDecodeError, UnicodeDecodeError, TypeError, ValueError):
                    extra_meta = None
                if isinstance(extra_meta, dict):
                    for key, value in extra_meta.items():
                        if key not in md and value is not None:
                            md[key] = value

        # Source identity comes from the owning row, even without descriptive metadata.
        md.update({
            "media_id": str(row["media_id"]),
            "source_id": str(row["media_id"]),
            "source_type": "media_db",
            "evidence_origin": "local_library",
        })
        doc = Document(
            id=str(row.get("chunk_uuid")),
            content=row.get("chunk_text") or "",
            source=DataSource.MEDIA_DB,
            metadata=md,
            score=score,
            start_char=md.get("start_char"),
            end_char=md.get("end_char"),
            chunk_index=md.get("chunk_index"),
        )
        _apply_location_metadata(doc)
        return doc

    def _opening_passages(self, media_documents: list[Document], **kwargs) -> list[Document]:
        """Return the first stored chunks of each source, sharing the result limit between them."""
        if self.media_db is None:
            return []
        limit = kwargs.get("query_max_results", self.config.max_results)
        share = max(1, limit // max(1, len(media_documents)))
        passages: list[Document] = []
        for media_doc in media_documents[:limit]:
            rows = self.media_db.execute_query(
                "SELECT u.uuid AS chunk_uuid, u.media_id, u.chunk_text, u.start_char, u.end_char, u.chunk_type,"
                " u.chunk_index, u.metadata AS chunk_metadata, m.title, m.type AS media_type, m.url"
                " FROM UnvectorizedMediaChunks u JOIN Media m ON u.media_id = m.id"
                " WHERE u.media_id = ? AND u.deleted = 0 ORDER BY u.chunk_index LIMIT ?",
                (int(media_doc.id), share),
            ).fetchall()
            passages.extend(self._chunk_document(dict(row), media_doc.score) for row in rows)
        return passages

    def _retrieve_via_backend(
        self,
        query: str,
        media_type: Optional[str],
        *,
        apply_min_score: bool = True,
        **kwargs,
    ) -> list[Document]:
        if self.media_db is None:
            return []
        date_range = None
        if self.config.date_filter:
            start, end = self.config.date_filter
            date_range = {"start_date": start, "end_date": end}
        media_types = [media_type] if media_type else None
        sort_by = "relevance" if self.config.use_fts else "last_modified_desc"
        backend_type = getattr(self.media_db, "backend_type", None)
        search_query = query
        if backend_type == BackendType.SQLITE:
            if self.config.use_fts and _MEDIA_FTS_SCOPE_RE.search(query):
                # The sanitizer drops the colon, and would then look for the word "title" itself.
                results, _ = self._search_media_db(
                    search_query=_explicit_sqlite_fts_query(
                        query, {"title": "title", "content": "content", "chunk_text": "content"},
                    ),
                    media_types=media_types, date_range=date_range, sort_by=sort_by, **kwargs,
                )
                if results or _is_strict_fts_query(query):
                    return self._build_media_documents(
                        results, backend_type=backend_type, apply_min_score=apply_min_score,
                    )
            search_query = _sanitize_media_fts_query(query) or query
        results, raw_row_count = self._search_media_db(
            search_query=search_query,
            media_types=media_types,
            date_range=date_range,
            sort_by=sort_by,
            **kwargs,
        )
        if apply_min_score:
            documents = self._build_media_documents(results, backend_type=backend_type)
        else:
            documents = self._build_media_documents(
                results,
                backend_type=backend_type,
                apply_min_score=False,
            )
        if documents or not self.config.use_fts or raw_row_count > 0:
            return documents
        if _is_strict_fts_query(query):
            return documents

        # An explicit source allowlist bounds broader terms without discarding later question facets.
        fallback_query = _derive_bounded_media_term_query(
            query,
            max_terms=32 if kwargs.get("allowed_media_ids") else 3,
        )
        if not fallback_query:
            return documents
        if _sanitize_media_fts_query(fallback_query) == search_query:
            return documents
        return self._retrieve_media_term_fallback(
            fallback_query,
            media_type,
            apply_min_score=apply_min_score,
            **kwargs,
        )

    def _search_media_db(
        self,
        *,
        search_query: str,
        media_types: Optional[list[str]],
        date_range: Optional[dict[str, datetime]],
        sort_by: str,
        **kwargs,
    ) -> tuple[list[dict[str, Any]], int]:
        if self.media_db is None:
            return [], 0

        try:
            allowed_media_ids = kwargs.get("allowed_media_ids")
            results, _total = search_media(
                self.media_db,
                search_query=search_query,
                search_fields=kwargs.get("_search_fields") or ["title", "content"],
                media_types=media_types,
                date_range=date_range,
                media_ids_filter=list(allowed_media_ids) if allowed_media_ids else None,
                sort_by=sort_by,
                results_per_page=kwargs.get("query_max_results", self.config.max_results),
                page=1,
                include_trash=False,
                include_deleted=False,
            )
        except (MediaDatabaseError, AttributeError, ConnectionError, OSError, RuntimeError, TypeError, ValueError) as exc:
            # As in the chunk search: ordinary punctuation can be invalid syntax. Search the words instead, once.
            words = " ".join(re.findall(r"\w+", str(search_query).lower()))
            if isinstance(exc, MediaDatabaseError) and not words:
                return [], 0
            if isinstance(exc, MediaDatabaseError) and words != search_query:
                return self._search_media_db(
                    search_query=words, media_types=media_types, date_range=date_range, sort_by=sort_by, **kwargs,
                )
            raise RAGDatabaseError(
                "Media search failed.", database_name="media", operation_type="search",
            ) from None

        return results, len(results)

    def _build_media_documents(
        self,
        results: list[dict[str, Any]],
        *,
        backend_type: Any,
        apply_min_score: bool = True,
    ) -> list[Document]:
        documents: list[Document] = []

        # Normalize scores across results to [0,1] (higher is better)
        raw_vals: list[float] = []
        for row in results:
            rv = row.get("relevance_score")
            if rv is None:
                rv = row.get("rank")
            try:
                raw_vals.append(float(rv) if rv is not None else 0.0)
            except (TypeError, ValueError):
                raw_vals.append(0.0)
        if backend_type == BackendType.SQLITE:
            inv = [-v for v in raw_vals]
            norm_vals = _normalize_scores(inv, method="minmax") if raw_vals else []
        else:
            norm_vals = _normalize_scores(raw_vals, method="minmax") if raw_vals else []

        min_score = float(self.config.min_score or 0.0) if apply_min_score else 0.0
        for row, score_val in zip(results, norm_vals):
            if float(score_val) < min_score:
                continue
            metadata = {}
            if self.config.include_metadata:
                metadata = {
                    "title": row.get("title"),
                    "media_type": row.get("type"),
                    "url": row.get("url"),
                    "created_at": row.get("ingestion_date"),
                    "transcription_model": row.get("transcription_model"),
                    "last_modified": row.get("last_modified"),
                    "source": "media_db",
                }
            # Use numeric media ID for Document.id to match callers/tests that
            # expect Media DB identifiers, and keep uuid in metadata if needed.
            doc_id = row.get("id")
            metadata.update({
                "source_id": str(doc_id),
                "source_type": "media_db",
                "evidence_origin": "local_library",
            })
            title_text = (row.get("title") or "").strip()
            body_text = row.get("content") or ""
            safe_metadata = row.get("safe_metadata") or {}
            if not safe_metadata and self.media_db is not None and doc_id is not None:
                version = get_document_version(self.media_db, media_id=int(doc_id), include_content=True)
                safe_metadata = (version or {}).get("safe_metadata") or {}
                if version and isinstance(version.get("content"), str):
                    body_text = version["content"]
            if isinstance(safe_metadata, str):
                try:
                    safe_metadata = json.loads(safe_metadata)
                except (TypeError, ValueError):
                    safe_metadata = {}
            page_map = page_map_for_content(safe_metadata, body_text)
            if page_map:
                metadata.update(page_map=page_map, page_count=len(page_map))
                content_text = body_text
            elif title_text and (not body_text or title_text.lower() not in body_text.lower()):
                body_text = body_text.strip()
                content_text = f"{title_text}\n{body_text}" if body_text else title_text
            else:
                content_text = body_text.strip() or title_text
            documents.append(
                Document(
                    id=str(doc_id),
                    content=content_text,
                    source=DataSource.MEDIA_DB,
                    metadata=metadata,
                    score=float(score_val),
                )
            )
        documents.sort(key=lambda doc: getattr(doc, "score", 0.0), reverse=True)
        for doc in documents:
            _apply_location_metadata(doc)
        return documents

    def _retrieve_media_term_fallback(
        self,
        fallback_query: str,
        media_type: Optional[str],
        *,
        apply_min_score: bool = True,
        **kwargs,
    ) -> list[Document]:
        backend_type = getattr(self.media_db, "backend_type", None)
        search_query = _sanitize_media_fts_query(fallback_query) or fallback_query
        results, _raw_row_count = self._search_media_db(
            search_query=search_query,
            media_types=[media_type] if media_type else None,
            date_range=self.config.date_filter
            and {
                "start_date": self.config.date_filter[0],
                "end_date": self.config.date_filter[1],
            },
            sort_by="relevance" if self.config.use_fts else "last_modified_desc",
            **kwargs,
        )
        if apply_min_score:
            return self._build_media_documents(results, backend_type=backend_type)
        return self._build_media_documents(
            results,
            backend_type=backend_type,
            apply_min_score=False,
        )

    async def retrieve_with_keywords(self, query: str, keywords: list[str]) -> list[Document]:
        """Retrieve with additional keyword filtering."""
        # Get base results
        documents = await self.retrieve(query)

        # Filter by keywords
        if keywords:
            filtered_docs = []
            for doc in documents:
                content_lower = doc.content.lower()
                if any(keyword.lower() in content_lower for keyword in keywords):
                    filtered_docs.append(doc)
            documents = filtered_docs

        return documents

    async def _retrieve_fts(self, query: str, media_type: Optional[str] = None, **kwargs) -> list[Document]:
        """Internal method for FTS retrieval (same as retrieve)."""
        return await self.retrieve(query, media_type, **kwargs)

    @staticmethod
    def _normalize_allowed_media_ids_for_vector_filter(
        allowed_media_ids: Any,
    ) -> list[str]:
        if not isinstance(allowed_media_ids, (list, tuple)):
            return []

        normalized: list[str] = []
        for candidate in allowed_media_ids:
            try:
                media_id_str = str(int(candidate))
            except (TypeError, ValueError):
                continue
            if media_id_str not in normalized:
                normalized.append(media_id_str)
        return normalized

    @staticmethod
    def _build_allowed_media_vector_filter(
        allowed_media_ids: Any,
    ) -> Optional[dict[str, Any]]:
        normalized_ids = MediaDBRetriever._normalize_allowed_media_ids_for_vector_filter(allowed_media_ids)
        if not normalized_ids:
            return None
        if len(normalized_ids) == 1:
            return {"media_id": normalized_ids[0]}
        return {"media_id": {"$in": normalized_ids}}

    @staticmethod
    def _merge_vector_filters(
        base_filter: Optional[dict[str, Any]],
        scoped_filter: Optional[dict[str, Any]],
    ) -> dict[str, Any]:
        if not base_filter:
            return scoped_filter or {}
        if not scoped_filter:
            return base_filter
        return {"$and": [base_filter, scoped_filter]}

    @staticmethod
    def _extract_collection_metadatas(payload: Any) -> list[dict[str, Any]]:
        if not isinstance(payload, dict):
            return []
        raw_metadatas = payload.get("metadatas")
        if not isinstance(raw_metadatas, list):
            return []
        if raw_metadatas and isinstance(raw_metadatas[0], list):
            flattened: list[dict[str, Any]] = []
            for block in raw_metadatas:
                if not isinstance(block, list):
                    continue
                flattened.extend(item for item in block if isinstance(item, dict))
            return flattened
        return [item for item in raw_metadatas if isinstance(item, dict)]

    def _resolve_scoped_query_embedding_override(
        self,
        *,
        collection_name: Optional[str],
        allowed_media_ids: Any,
    ) -> Optional[str]:
        if not collection_name:
            return None

        scoped_filter = self._build_allowed_media_vector_filter(allowed_media_ids)
        scoped_media_ids = set(self._normalize_allowed_media_ids_for_vector_filter(allowed_media_ids))
        if not scoped_filter or not scoped_media_ids:
            return None

        vector_store = self.vector_store
        manager = getattr(vector_store, "manager", None) if vector_store is not None else None
        if manager is None:
            return None

        get_collection = getattr(manager, "get_collection", None)
        get_or_create_collection = (
            None if self.config.require_existing_index else getattr(manager, "get_or_create_collection", None)
        )
        if not callable(get_collection) and not callable(get_or_create_collection):
            return None

        try:
            if callable(get_collection):
                collection = get_collection(collection_name)
            elif callable(get_or_create_collection):
                collection = get_or_create_collection(collection_name)
            else:
                return None
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            if not callable(get_or_create_collection):
                logger.debug(
                    "Unable to inspect vector collection '{}' for scoped embedding metadata: {}",
                    collection_name,
                    exc,
                )
                return None
            try:
                # Fresh Chroma clients can momentarily miss a just-written collection;
                # fall back to the same access path used by vector search.
                collection = get_or_create_collection(collection_name)
            except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as fallback_exc:
                logger.debug(
                    "Unable to inspect vector collection '{}' for scoped embedding metadata: {}",
                    collection_name,
                    fallback_exc,
                )
                return None

        get_items = getattr(collection, "get", None)
        if not callable(get_items):
            return None

        try:
            metadata_payload = get_items(
                where=scoped_filter,
                include=["metadatas"],
                limit=5,
            )
        except TypeError:
            try:
                metadata_payload = get_items(include=["metadatas"], limit=5)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug(
                    "Vector metadata lookup fallback failed for collection '{}': {}",
                    collection_name,
                    exc,
                )
                return None
        except (AttributeError, RuntimeError, ValueError) as exc:
            logger.debug(
                "Vector metadata lookup failed for collection '{}': {}",
                collection_name,
                exc,
            )
            return None

        metadatas = self._extract_collection_metadatas(metadata_payload)
        if scoped_media_ids:
            metadatas = [item for item in metadatas if str(item.get("media_id")) in scoped_media_ids]

        model_overrides: set[str] = set()
        for metadata in metadatas:
            embedding_model = str(metadata.get("embedding_model") or "").strip()
            if not embedding_model:
                continue
            embedding_provider = str(metadata.get("embedding_provider") or "").strip()
            if embedding_provider:
                model_overrides.add(f"{embedding_provider}:{embedding_model}")
            else:
                model_overrides.add(embedding_model)

        if len(model_overrides) == 1:
            return next(iter(model_overrides))

        if len(model_overrides) > 1:
            logger.warning(
                "Scoped media selection spans multiple embedding models in collection '{}': {}",
                collection_name,
                sorted(model_overrides),
            )
        return None

    async def _memoized_query_embedding(
        self,
        query: str,
        *,
        user_app_config: Any,
        model_id_override: Any,
        credential_runtime: Any = None,
    ) -> list[Any]:
        """The query's embedding, served from the process-wide memo when it has one.

        Only a miss calls the embedding provider; the vector it returns is then
        recorded under the effective model, so a repeated query skips the provider.
        A call made with the caller's own credentials bypasses the memo both
        ways: the vector then depends on who is asking, and the provider call is
        where those credentials are checked.
        """

        async def embed() -> list[Any]:
            return await _embed_texts_via_runtime(
                [query],
                user_app_config,
                credential_runtime=credential_runtime,
                model_id_override=model_id_override,
            )

        if credential_runtime is not None:
            return await embed()
        provider, effective_model_id, base_url, dimension = _resolve_query_embedding_cache_scope(
            user_app_config,
            model_id_override,
        )
        cached_vector = get_cached_query_embedding(
            query,
            effective_model_id,
            provider=provider,
            base_url=base_url,
            dimension=dimension,
        )
        if cached_vector is not None:
            # The memo must not outlive an admin denial: check the policy the runtime would apply before its cache.
            from tldw_Server_API.app.core.Embeddings.provider_runtime import _refuse_admin_denied_provider

            if provider:
                canonical = "local_api" if provider == "local" else provider
                model = _embedding_model_from_config(user_app_config, model_id_override)
                _refuse_admin_denied_provider(canonical, f"{canonical}:{model}" if model else None)
            return [cached_vector]
        embeddings = await embed()
        if embeddings and embeddings[0]:
            put_cached_query_embedding(
                query,
                effective_model_id,
                embeddings[0],
                provider=provider,
                base_url=base_url,
                dimension=dimension,
            )
        return embeddings

    async def _retrieve_vector(self, query: str, media_type: Optional[str] = None, **kwargs) -> list[Document]:
        """Retrieve documents using vector search without changing shared defaults.

        Args:
            query: Search query text
            media_type: Optional media type filter
            query_max_results: Per-call limit, also forwarded to FTS fallback.

        Returns:
            List of documents from vector search
        """
        allow_fts_fallback = kwargs.pop("allow_fts_fallback", True)
        vector_store = self.vector_store
        if vector_store is None:
            self.vector_warnings.add("unavailable")
            logger.warning("Vector store not initialized, falling back to FTS")
            return await self._retrieve_fts(query, media_type, **kwargs) if allow_fts_fallback else []

        try:
            # Allow callers to provide a precomputed query vector (e.g., HyDE)
            provided_vector = kwargs.get("query_vector", self.config.query_vector)
            # Initialize vector store if needed
            if not vector_store._initialized:
                await vector_store.initialize()

            # Search collection selection; support multi-search via wildcard/list namespace
            index_namespace = kwargs.get("index_namespace")
            multi_namespace: Optional[list[str]] = None
            collection_name: Optional[str] = None
            if index_namespace:
                # If a list/tuple of patterns provided, use multi_search
                if isinstance(index_namespace, (list, tuple)):
                    multi_namespace = [str(x) for x in index_namespace]
                # If a single string contains a wildcard, treat as pattern
                elif isinstance(index_namespace, str) and ("*" in index_namespace or "?" in index_namespace):
                    multi_namespace = [index_namespace]
                else:
                    # Use provided namespace directly (already includes user prefix if desired)
                    collection_name = str(index_namespace)
            else:
                # Default: user-specific media collection
                collection_name = f"user_{self.user_id}_media_embeddings"

            # Get embedding for query (or use provided)
            if provided_vector is not None:
                query_vector = provided_vector
            else:
                provider: str | None = None
                try:
                    # Import only when we actually need to generate embeddings to avoid
                    # side effects (e.g., duplicate Prometheus collectors in tests)
                    from tldw_Server_API.app.core.Embeddings.Embeddings_Server.Embeddings_Create import (
                        get_embedding_config,
                    )

                    user_app_config = get_embedding_config()
                    allowed_media_ids = kwargs.get("allowed_media_ids")
                    model_id_override = await queue_store_work(
                        self.user_id,
                        lambda: self._resolve_scoped_query_embedding_override(
                            collection_name=collection_name,
                            allowed_media_ids=allowed_media_ids,
                        ),
                        getattr(getattr(vector_store, "manager", None), "client", None),
                    ) if allowed_media_ids else None
                    provider = _embedding_provider_from_config(
                        user_app_config,
                        model_id_override,
                    )
                    credential_runtime = getattr(self, "credential_runtime", None)
                    embeddings = await self._memoized_query_embedding(
                        query,
                        user_app_config=user_app_config,
                        model_id_override=model_id_override,
                        credential_runtime=credential_runtime,
                    )

                    if not embeddings or not embeddings[0]:
                        if self.config.require_existing_index:
                            raise ValueError("Fixed vector retrieval received no query embedding")
                        if credential_runtime is not None and provider == "openai":  # ran on the caller's handle
                            raise ChatProviderError(
                                "Embedding provider returned no query vector.",
                                provider=provider,
                            )
                        self.vector_warnings.add("unavailable")
                        logger.error("Failed to generate query embedding")
                        return []

                    query_vector = embeddings[0]
                    if hasattr(query_vector, "tolist"):
                        query_vector = query_vector.tolist()
                except EmbeddingInputError as exc:
                    if self.config.require_existing_index:
                        raise
                    self.vector_warnings.add("query_too_long" if exc.code == "input_too_long" else "unavailable")
                    logger.warning("Query embedding skipped (code={})", exc.code)
                    return []
                except (ByokResolutionError, ChatAPIError):
                    if self.config.require_existing_index or getattr(self, "credential_runtime", None) is not None:
                        raise
                    self.vector_warnings.add("unavailable")
                    logger.error("Failed to generate query embedding")
                    return []
                except (
                    ImportError,
                    AttributeError,
                    ConnectionError,
                    OSError,
                    RuntimeError,
                    TimeoutError,
                    TypeError,
                    ValueError,
                ) as exc:
                    if self.config.require_existing_index:
                        raise
                    from tldw_Server_API.app.core.Embeddings.async_embeddings import (
                        EmbeddingCredentialError,
                        EmbeddingEndpointError,
                        EmbeddingProviderError,
                    )

                    if (
                        getattr(self, "credential_runtime", None) is not None
                        and isinstance(exc, EmbeddingCredentialError)
                    ):
                        raise ChatConfigurationError(
                            "Embedding provider credentials are not configured.",
                            provider=exc.provider or provider or "unknown",
                            error_code="missing_provider_credentials",
                        ) from None
                    if (
                        getattr(self, "credential_runtime", None) is not None
                        and isinstance(exc, EmbeddingEndpointError)
                    ):
                        raise ChatConfigurationError(
                            "Embedding provider endpoint is not configured.",
                            provider=exc.provider or provider or "unknown",
                            error_code="provider_configuration_invalid",
                        ) from None
                    if (
                        getattr(self, "credential_runtime", None) is not None
                        and isinstance(exc, EmbeddingProviderError)
                    ):
                        provider_name = exc.provider or provider or "unknown"
                        if exc.code == "authentication":
                            raise ChatAuthenticationError(
                                "Embedding provider authentication failed.",
                                provider=provider_name,
                            ) from exc
                        raise ChatProviderError(
                            "Embedding provider request failed.",
                            provider=provider_name,
                        ) from exc
                    if (
                        getattr(self, "credential_runtime", None) is not None
                        and provider == "openai"
                        and isinstance(exc, (ImportError, AttributeError, TypeError, ValueError))
                    ):
                        raise ChatConfigurationError(
                            "Embedding provider configuration is invalid.",
                            provider=provider,
                        ) from exc
                    if getattr(self, "credential_runtime", None) is not None and provider == "openai":
                        raise ChatProviderError(
                            "Embedding provider request failed.",
                            provider=provider,
                        ) from exc
                    self.vector_warnings.add("unavailable")
                    logger.error("Failed to generate query embedding")
                    return []

            # Build filter for vector search
            base_filter: dict[str, Any] = {}
            if media_type:
                base_filter["media_type"] = media_type

            # Optional rich JSONB filter to be combined with base_filter
            metadata_filter = kwargs.get("metadata_filter")
            if isinstance(metadata_filter, dict) and metadata_filter:
                if base_filter:
                    # Combine via AND to preserve both constraints
                    base_filter = {"$and": [base_filter, metadata_filter]}
                else:
                    base_filter = metadata_filter
            base_filter = self._merge_vector_filters(
                base_filter if base_filter else None,
                self._build_allowed_media_vector_filter(kwargs.get("allowed_media_ids")),
            )

            # HYDE-aware retrieval and merge
            try:
                from tldw_Server_API.app.core.config import settings as _settings  # late import

                hyde_enabled = bool(_settings.get("HYDE_ENABLED", False))
                hyde_only_if_needed = bool(_settings.get("HYDE_ONLY_IF_NEEDED", True))
                hyde_score_floor = float(_settings.get("HYDE_SCORE_FLOOR", 0.30) or 0.30)
                hyde_k_frac = float(_settings.get("HYDE_K_FRACTION", 0.5) or 0.5)
                hyde_weight = float(_settings.get("HYDE_WEIGHT_QUESTION_MATCH", 0.05) or 0.05)
            except (AttributeError, RuntimeError, TypeError, ValueError):
                hyde_enabled = False
                hyde_only_if_needed = True
                hyde_score_floor = 0.30
                hyde_k_frac = 0.5
                hyde_weight = 0.05

            k = int(kwargs.get("query_max_results", self.config.max_results) or 10)

            async def _search_with_filter(kind_filter: Optional[str], k_: int):
                # Merge kind filter with base_filter
                f: Optional[dict[str, Any]]
                if kind_filter:
                    f = {"$and": [base_filter, {"kind": kind_filter}]} if base_filter else {"kind": kind_filter}
                else:
                    f = base_filter if base_filter else None

                try:
                    # Multi-namespace search when patterns provided
                    if multi_namespace:
                        return await vector_store.multi_search(
                            collection_patterns=multi_namespace,
                            query_vector=query_vector,
                            k=k_,
                            filter=f,
                        )
                    # Single collection search
                    if collection_name is None:
                        return []
                    return await vector_store.search(
                        collection_name=collection_name,
                        query_vector=query_vector,
                        k=k_,
                        filter=f,
                        include_metadata=True,
                    )
                except (AttributeError, ConnectionError, OSError, RuntimeError, TypeError, ValueError) as exc:
                    if self.config.require_existing_index:
                        raise
                    logger.debug(f"Vector search with filter {f} failed, reason={exc}")
                    # The search without a kind filter is the last resort: nothing makes up for it.
                    if kind_filter is None:
                        self.vector_warnings.add("unavailable")
                    return []

            # 1) Baseline chunk search (prefer kind='chunk', fallback to no kind filter)
            base_results = await _search_with_filter("chunk", k)
            if not base_results:
                base_results = await _search_with_filter(None, k)

            # Optional early exit
            max_base = max((r.score for r in base_results), default=0.0)
            if not hyde_enabled or (hyde_only_if_needed and len(base_results) >= k and max_base >= hyde_score_floor):
                # Convert and return baseline
                documents: list[Document] = []
                allowed_media_ids = kwargs.get("allowed_media_ids")
                allowed_set = {int(x) for x in allowed_media_ids} if allowed_media_ids else None
                for result in base_results:
                    doc_media_id = result.metadata.get("media_id", result.id)
                    try:
                        doc_media_id_int = int(str(doc_media_id))
                    except (TypeError, ValueError):
                        doc_media_id_int = None
                    if allowed_set is not None and (doc_media_id_int is None or doc_media_id_int not in allowed_set):
                        continue
                    documents.append(
                        Document(
                            id=str(result.id),
                            content=result.content,
                            metadata=result.metadata,
                            score=result.score,
                            source=DataSource.MEDIA_DB,
                        )
                    )
                logger.debug(f"Retrieved {len(documents)} documents from vector search (baseline)")
                return _finalize_vector_documents(documents)

            # 2) HYDE search on question vectors
            k_hyde = max(1, int(k * hyde_k_frac))
            hyde_results = await _search_with_filter("hyde_q", k_hyde)

            # 3) Merge - two modes: media-level (default) and optional chunk-level (by parent_chunk_id)
            try:
                dedupe_by_parent = bool(_settings.get("HYDE_DEDUPE_BY_PARENT", False))
            except (AttributeError, TypeError, ValueError):
                dedupe_by_parent = False

            if not dedupe_by_parent:
                # Media-level merge (default)
                best_score: dict[str, float] = {}
                doc_map: dict[str, Document] = {}

                def _maybe_add_media(result_obj):
                    # Convert VectorSearchResult to Document (id=media_id preferred)
                    d_id = result_obj.metadata.get("media_id", result_obj.id)
                    d = Document(
                        id=str(result_obj.id),
                        content=result_obj.content,
                        metadata=result_obj.metadata,
                        score=result_obj.score,
                        source=DataSource.MEDIA_DB,
                    )
                    if d_id not in doc_map:
                        doc_map[d_id] = d
                    prev = best_score.get(d_id, 0.0)
                    if d.score > prev:
                        best_score[d_id] = d.score
                        doc_map[d_id].score = d.score

                # Add baseline first
                for r in base_results:
                    _maybe_add_media(r)

                # Add/adjust HYDE
                for r in hyde_results:
                    adj = min(1.0, r.score + hyde_weight)
                    d_id = r.metadata.get("media_id", r.id)
                    prev = best_score.get(d_id, 0.0)
                    if adj > prev:
                        best_score[d_id] = adj
                        if d_id in doc_map:
                            doc_map[d_id].score = adj
                        else:
                            doc_map[d_id] = Document(
                                id=str(r.id),
                                content=r.content,
                                metadata=r.metadata,
                                score=adj,
                                source=DataSource.MEDIA_DB,
                            )

                allowed_media_ids = kwargs.get("allowed_media_ids")
                allowed_set = {int(x) for x in allowed_media_ids} if allowed_media_ids else None
                merged = list(doc_map.values())
                if allowed_set is not None:
                    tmp = []
                    for d in merged:
                        try:
                            mid = int(str(d.metadata.get("media_id", d.id)))
                        except (TypeError, ValueError):
                            mid = None
                        if mid is not None and mid in allowed_set:
                            tmp.append(d)
                    merged = tmp
                merged.sort(key=lambda d: d.score, reverse=True)
                documents = merged[:k]
                logger.debug(f"Retrieved {len(documents)} documents from vector search (HYDE merged, media-level)")
                return _finalize_vector_documents(documents)

            # Chunk-level merge (by parent_chunk_id)
            # Build best-per-parent maps for base and HYDE
            base_by_parent: dict[str, tuple[float, Any]] = {}
            for r in base_results:
                parent = str(r.metadata.get("parent_chunk_id") or r.id)
                sc = float(r.score)
                if parent not in base_by_parent or sc > base_by_parent[parent][0]:
                    base_by_parent[parent] = (sc, r)

            hyde_by_parent: dict[str, tuple[float, Any]] = {}
            for r in hyde_results:
                parent = str(r.metadata.get("parent_chunk_id") or r.id)
                sc = min(1.0, float(r.score) + hyde_weight)
                if parent not in hyde_by_parent or sc > hyde_by_parent[parent][0]:
                    hyde_by_parent[parent] = (sc, r)

            # Combine per parent key
            chunk_keys = set(base_by_parent.keys()) | set(hyde_by_parent.keys())
            chunk_docs: list[Document] = []
            for ck in chunk_keys:
                base_tuple = base_by_parent.get(ck)
                hyde_tuple = hyde_by_parent.get(ck)
                base_sc = base_tuple[0] if base_tuple else 0.0
                hyde_sc = hyde_tuple[0] if hyde_tuple else 0.0
                best_sc = max(base_sc, hyde_sc)
                # Prefer base result's metadata/content when present; else use HYDE
                src = base_tuple[1] if base_tuple else (hyde_tuple[1] if hyde_tuple else None)
                if not src:
                    continue
                d = Document(
                    id=str(src.id),
                    content=src.content,
                    metadata=src.metadata,
                    score=best_sc,
                    source=DataSource.MEDIA_DB,
                )
                chunk_docs.append(d)

            # Apply allowed_media_ids filter
            allowed_media_ids = kwargs.get("allowed_media_ids")
            allowed_set = {int(x) for x in allowed_media_ids} if allowed_media_ids else None
            if allowed_set is not None:
                filtered: list[Document] = []
                for d in chunk_docs:
                    try:
                        mid = int(str(d.metadata.get("media_id", d.id)))
                    except (TypeError, ValueError):
                        mid = None
                    if mid is not None and mid in allowed_set:
                        filtered.append(d)
                chunk_docs = filtered

            chunk_docs.sort(key=lambda d: d.score, reverse=True)
            documents = chunk_docs[:k]
            logger.debug(f"Retrieved {len(documents)} documents from vector search (HYDE merged, chunk-level)")
            return _finalize_vector_documents(documents)

        except (ByokResolutionError, ChatAPIError):
            if self.config.require_existing_index or getattr(self, "credential_runtime", None) is not None:
                raise
            self.vector_warnings.add("unavailable")
            logger.error("Vector search failed")
            return await self._retrieve_fts(query, media_type, **kwargs) if allow_fts_fallback else []
        except (AttributeError, ConnectionError, OSError, RuntimeError, TypeError, ValueError) as e:
            if self.config.require_existing_index:
                raise
            self.vector_warnings.add("unavailable")
            logger.error(f"Vector search failed: {e}")
            # Fallback to FTS
            return await self._retrieve_fts(query, media_type, **kwargs) if allow_fts_fallback else []

    async def retrieve_hybrid(
        self, query: str, media_type: Optional[str] = None, alpha: float = 0.7, **kwargs
    ) -> list[Document]:
        """
        Retrieve documents using hybrid search (FTS + Vector).

        Args:
            query: Search query
            media_type: Optional media type filter
            alpha: Weight for vector search (0=FTS only, 1=Vector only)

        Returns:
            Merged and re-ranked documents
        """
        query_limit = kwargs.get("query_max_results")
        if alpha == 0:
            fts_docs = await self._retrieve_fts(query, media_type, **kwargs)
            return self._reciprocal_rank_fusion(fts_docs, [], alpha, limit=query_limit)
        if alpha == 1:
            vector_docs = await self._retrieve_vector(query, media_type, allow_fts_fallback=False, **kwargs)
            return self._reciprocal_rank_fusion([], vector_docs, alpha, limit=query_limit)

        async def _read_component(
            search: Awaitable[list[Document]],
        ) -> list[Document] | RAGDatabaseError:
            try:
                return await search
            except RAGDatabaseError as error:
                if self.config.require_existing_index:
                    raise
                return error

        # Retain usable documents across database failures. Provider/credential
        # errors and cancellation still propagate immediately through gather.
        fts_task = self._retrieve_fts(query, media_type, **kwargs)
        vector_task = self._retrieve_vector(query, media_type, **kwargs)

        results = await asyncio.gather(
            _read_component(fts_task), _read_component(vector_task)
        )
        fts_docs, vector_docs = [
            [] if isinstance(result, RAGDatabaseError) else result for result in results
        ]
        if any(isinstance(result, RAGDatabaseError) for result in results) and not (
            fts_docs or vector_docs
        ):
            raise RAGDatabaseError(
                "Media search failed.", database_name="media", operation_type="search"
            )

        # Merge using reciprocal rank fusion
        return self._reciprocal_rank_fusion(fts_docs, vector_docs, alpha, limit=query_limit)

    def _reciprocal_rank_fusion(
        self, fts_docs: list[Document], vector_docs: list[Document], alpha: float = 0.7, k: int = 60,
        *, limit: int | None = None,
    ) -> list[Document]:
        """
        Merge FTS and vector results using reciprocal rank fusion.

        Args:
            fts_docs: Documents from FTS search
            vector_docs: Documents from vector search
            alpha: Weight for vector search (0=FTS only, 1=Vector only)
            k: Constant for RRF (typically 60)
            limit: Per-query result cap, defaulting to the shared configuration.

        Returns:
            Merged and re-ranked documents
        """
        # Zero-weight lanes must not contribute evidence. Keep insertion order
        # for deterministic equal-score ties across separately keyed indexes.
        fts_docs = fts_docs if alpha < 1 else []
        vector_docs = vector_docs if alpha > 0 else []
        fts_scores: dict[str, float] = {}
        vector_scores: dict[str, float] = {}
        doc_map: dict[str, Document] = {}
        for docs, scores in ((fts_docs, fts_scores), (vector_docs, vector_scores)):
            for rank, doc in enumerate(docs):
                scores.setdefault(doc.id, 1.0 / (k + rank + 1))
                doc_map.setdefault(doc.id, doc)
        final_scores = {
            doc_id: (1 - alpha) * fts_scores.get(doc_id, 0) + alpha * vector_scores.get(doc_id, 0)
            for doc_id in doc_map
        }
        sorted_ids = sorted(final_scores, key=final_scores.__getitem__, reverse=True)
        limit = max(0, self.config.max_results if limit is None else limit)
        selected: set[str] = set()
        if limit >= 2 and fts_docs and vector_docs:
            # Different chunkers use different IDs. Weighted RRF can otherwise
            # fill the entire cap from one lane even when both were requested.
            selected.update((fts_docs[0].id, vector_docs[0].id))
        for doc_id in sorted_ids:
            if len(selected) >= limit:
                break
            selected.add(doc_id)
        merged_docs = []
        for doc_id in sorted_ids:
            if doc_id in selected:
                doc = doc_map[doc_id]
                doc.score = final_scores[doc_id]
                merged_docs.append(doc)

        logger.debug(f"Hybrid search merged {len(merged_docs)} documents")
        return merged_docs

    async def get_metadata(self, doc_id: str) -> dict[str, Any]:
        """Get full metadata for a media item."""
        aggregator = "GROUP_CONCAT(t.name)"
        media_adapter = getattr(self, "media_db", None)
        if media_adapter is not None and getattr(media_adapter, "backend_type", None) == BackendType.POSTGRESQL:
            aggregator = "STRING_AGG(t.name, ',')"
        metadata_sql_template = """
            SELECT
                m.*,
                {aggregator} as tags,
                COUNT(DISTINCT ma.id) as analysis_count
            FROM media m
            LEFT JOIN media_tags mt ON m.id = mt.media_id
            LEFT JOIN tags t ON mt.tag_id = t.id
            LEFT JOIN media_analysis ma ON m.id = ma.media_id
            WHERE m.id = ?
            GROUP BY m.id
        """
        sql = metadata_sql_template.format_map(locals())  # nosec B608

        results = self._execute_query(sql, (doc_id,))

        if results:
            row = results[0]
            return {
                "id": row["id"],
                "title": row["title"],
                "media_type": row["media_type"],
                "url": row["url"],
                "tags": row["tags"].split(",") if row["tags"] else [],
                "analysis_count": row["analysis_count"],
                "created_at": row["created_at"],
            }

        return {}

    def _build_fts_query(self, query: str) -> str:
        """Build FTS5 query with proper escaping and hyphen/unicode handling.

        - If multiple tokens or hyphens present, use a quoted phrase to preserve order.
        - Otherwise, apply prefix match (token*).
        - Escape embedded quotes for FTS5.
        """
        text = (query or "").strip()
        if not text:
            return "*"
        if _has_explicit_fts_syntax(text):
            # The chunk index has one column. Other "word:" prefixes are text, except a title scope, which it lacks.
            return _explicit_sqlite_fts_query(
                text, {"chunk_text": "chunk_text", "content": "chunk_text", "title": "title"},
            )
        # Normalize quotes
        safe = text.replace('"', '""')
        # Heuristic: phrase if contains whitespace, hyphens, or parentheses/quotes
        if any(ch in safe for ch in [" ", "-", "(", ")", "'", "\u2013", "\u2014"]):
            return f'"{safe}"'
        # Single token: prefix. Punctuation such as "supervision?" is only valid inside quotes.
        return f"{safe}*" if re.fullmatch(r"\w+", safe) else f'"{safe}"*'


class NotesDBRetriever(BaseRetriever):
    """Retriever for notes database."""

    def __init__(
        self,
        db_path: Optional[str],
        config: Optional[RetrievalConfig] = None,
        *,
        chacha_db: Optional["CharactersRAGDB"] = None,
    ) -> None:
        super().__init__(db_path, config, db_adapter=chacha_db)
        self.chacha_db = chacha_db

    async def retrieve_slides_source_candidates_v1(
        self,
        *,
        query: str,
        owner_user_id: str,
        top_k: int,
    ) -> list[Document]:
        """Search owner-local note FTS while returning metadata only."""
        from tldw_Server_API.app.core.DB_Management.notes_deletion_home import require_existing_product_owner

        require_existing_product_owner(self.chacha_db)
        if self.chacha_db is None:
            raise RAGDatabaseError(
                "The owner-local notes database is unavailable.",
                database_name="notes",
                operation_type="slides_source_retrieval",
            )
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if not isinstance(owner_user_id, str) or not owner_user_id.strip():
            raise ValueError("owner_user_id must be a non-empty string")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 100:
            raise ValueError("top_k must be an integer between 1 and 100")

        is_postgres = getattr(self.chacha_db, "backend_type", None) == BackendType.POSTGRESQL
        formatted_text = """
            '# ' || COALESCE(NULLIF(TRIM(n.title), ''), CAST(n.id AS TEXT), 'source') || '

' || COALESCE(n.content, '')
        """
        if is_postgres:
            sql = f"""
                SELECT
                    n.id,
                    LENGTH({formatted_text}) AS _standalone_source_full_chars,
                    FALSE AS _standalone_source_invalid_text,
                    n.last_modified AS updated_at,
                    ts_rank(n.notes_fts_tsv, plainto_tsquery('english', ?)) AS rank
                FROM notes n
                WHERE n.deleted = FALSE
                  AND n.client_id = ?
                  AND n.notes_fts_tsv @@ plainto_tsquery('english', ?)
                ORDER BY rank DESC, n.last_modified DESC, n.id ASC
                LIMIT ?
            """  # nosec B608 - fixed expression only.
            params: tuple[Any, ...] = (
                query,
                owner_user_id.strip(),
                query,
                top_k,
            )
        else:
            fts_query = _build_slides_source_fts_query(query)
            if fts_query is None:
                return []
            sql = f"""
                SELECT
                    n.id,
                    LENGTH({formatted_text}) AS _standalone_source_full_chars,
                    INSTR({formatted_text}, CHAR(0)) > 0 AS _standalone_source_invalid_text,
                    n.last_modified AS updated_at,
                    bm25(notes_fts) AS rank
                FROM notes_fts
                JOIN notes n ON notes_fts.rowid = n.rowid
                WHERE notes_fts MATCH ?
                  AND n.deleted = 0
                ORDER BY rank ASC, n.last_modified DESC, n.id ASC
                LIMIT ?
            """  # nosec B608 - fixed expression only.
            params = (
                fts_query,
                top_k,
            )
        try:
            cursor = self.chacha_db.execute_query(
                sql,
                params,
                log_params=False,
                log_errors=False,
            )
            rows = _read_slides_source_candidate_rows(cursor)
        except Exception as exc:  # noqa: BLE001 - closed boundary normalizes DB failures
            raise _slides_source_db_error(
                "Note source candidate retrieval failed.",
                database_name="notes",
                db=self.chacha_db,
                exc=exc,
            ) from None

        raw_ranks: list[float] = []
        for row in rows:
            try:
                raw_ranks.append(float(row.get("rank") or 0.0))
            except (TypeError, ValueError):
                raw_ranks.append(0.0)
        scores = _normalize_scores(
            raw_ranks if is_postgres else [-rank for rank in raw_ranks],
            method="minmax",
        )
        documents: list[Document] = []
        for row, score in zip(rows, scores):
            note_id = str(row.get("id"))
            metadata: dict[str, Any] = {
                "note_id": note_id,
                "updated_at": row.get("updated_at"),
                "source": "notes_db",
                _SLIDES_SOURCE_FULL_CHARS: row[_SLIDES_SOURCE_FULL_CHARS],
                _SLIDES_SOURCE_PROJECTION_KEY: note_id,
            }
            documents.append(
                Document(
                    id=f"note_{note_id}",
                    content="",
                    source=DataSource.NOTES,
                    metadata=metadata,
                    score=float(score),
                )
            )
        return documents

    async def project_slides_source_documents_v1(
        self,
        *,
        projections: list[tuple[Document, int]],
        owner_user_id: str,
    ) -> list[Document]:
        """Fetch selected note text once, bounded by caller-provided caps."""
        if self.chacha_db is None:
            raise RAGDatabaseError(
                "The owner-local notes database is unavailable.",
                database_name="notes",
                operation_type="slides_source_retrieval",
            )
        if not isinstance(owner_user_id, str) or not owner_user_id.strip():
            raise ValueError("owner_user_id must be a non-empty string")
        if not projections:
            return []
        values_sql = _slides_source_requested_values(len(projections))
        params: list[Any] = []
        for order, (candidate, char_cap) in enumerate(projections):
            projection_key = candidate.metadata.get(_SLIDES_SOURCE_PROJECTION_KEY)
            if candidate.source is not DataSource.NOTES or not isinstance(projection_key, str) or not projection_key:
                raise ValueError("Invalid note source candidate.")
            if isinstance(char_cap, bool) or not isinstance(char_cap, int) or char_cap < 1:
                raise ValueError("Invalid note source projection cap.")
            params.extend((projection_key, char_cap, order))

        is_postgres = getattr(self.chacha_db, "backend_type", None) == BackendType.POSTGRESQL
        formatted_text = """
            '# ' || COALESCE(NULLIF(TRIM(n.title), ''), CAST(n.id AS TEXT), 'source') || '

' || COALESCE(n.content, '')
        """
        owner_clause = "AND n.client_id = ?" if is_postgres else ""
        sql = """
            SELECT
                requested.projection_order,
                requested.projection_cap,
                SUBSTR({formatted_text}, 1, requested.projection_cap) AS source_text,
                LENGTH({formatted_text}) > requested.projection_cap AS _standalone_source_projection_truncated,
                {invalid_text} AS _standalone_source_invalid_text
            FROM ({values_sql}) AS requested
            JOIN notes n ON CAST(n.id AS TEXT) = requested.projection_key
            WHERE n.deleted = {false_value}
              {owner_clause}
            ORDER BY requested.projection_order ASC
        """.format(  # nosec B608 - placeholders and fixed expressions only.
            values_sql=values_sql,
            formatted_text=formatted_text,
            invalid_text=("FALSE" if is_postgres else f"INSTR({formatted_text}, CHAR(0)) > 0"),
            false_value="FALSE" if is_postgres else "0",
            owner_clause=owner_clause,
        )
        if is_postgres:
            params.append(owner_user_id.strip())
        try:
            cursor = self.chacha_db.execute_query(
                sql,
                tuple(params),
                log_params=False,
                log_errors=False,
            )
            rows = _read_slides_source_projection_rows(
                cursor,
                max_materialized_chars=sum(cap for _, cap in projections),
            )
        except Exception as exc:  # noqa: BLE001 - closed boundary normalizes DB failures
            raise _slides_source_db_error(
                "Bounded note source projection failed.",
                database_name="notes",
                db=self.chacha_db,
                exc=exc,
            ) from None

        documents: list[Document] = []
        seen_orders: set[int] = set()
        for row in rows:
            order = row.get("projection_order")
            if (
                isinstance(order, bool)
                or not isinstance(order, int)
                or not 0 <= order < len(projections)
                or order in seen_orders
            ):
                raise RAGDatabaseError(
                    "Bounded note source projection failed.",
                    database_name="notes",
                    operation_type="slides_source_retrieval",
                ) from None
            seen_orders.add(order)
            candidate, _ = projections[order]
            metadata = dict(candidate.metadata)
            metadata.pop(_SLIDES_SOURCE_FULL_CHARS, None)
            metadata.pop(_SLIDES_SOURCE_PROJECTION_KEY, None)
            metadata[_SLIDES_SOURCE_PREFORMATTED] = True
            if row.get(_SLIDES_SOURCE_TRUNCATED):
                metadata[_SLIDES_SOURCE_TRUNCATED] = True
            documents.append(
                replace(
                    candidate,
                    content=row["source_text"],
                    metadata=metadata,
                )
            )
        return documents

    async def retrieve_slides_source_documents_v1(
        self,
        *,
        query: str,
        owner_user_id: str,
        max_source_chars: int,
        top_k: int,
    ) -> list[Document]:
        """Return strict bounded note matches from the owner-local database."""
        if isinstance(max_source_chars, bool) or not isinstance(max_source_chars, int) or max_source_chars < 1:
            raise ValueError("max_source_chars must be a positive integer")
        candidates = await self.retrieve_slides_source_candidates_v1(
            query=query,
            owner_user_id=owner_user_id,
            top_k=top_k,
        )
        selected, caps = _allocate_slides_source_projection_caps(
            candidates,
            total_chars=max_source_chars,
            separator_chars=0,
        )
        return await self.project_slides_source_documents_v1(
            projections=list(zip(selected, caps)),
            owner_user_id=owner_user_id,
        )

    async def retrieve(self, query: str, notebook_id: Optional[int] = None, **kwargs) -> list[Document]:
        """Retrieve from notes database."""
        from tldw_Server_API.app.core.DB_Management.notes_deletion_home import require_existing_product_owner

        require_existing_product_owner(self.chacha_db)
        allowed_note_ids = self._normalize_allowed_note_ids(kwargs.get("allowed_note_ids"))
        if allowed_note_ids:
            return await asyncio.to_thread(self._retrieve_allowed_notes, allowed_note_ids, notebook_id, query)

        if self.chacha_db is not None and not self.config.tags_filter:
            return await asyncio.to_thread(self._retrieve_via_chacha, query, notebook_id)

        documents = []

        # Build SQL query compatible with ChaChaNotes schema (no notebooks/tags tables)
        sql = """
            SELECT
                n.id,
                n.title,
                n.content,
                n.created_at,
                n.last_modified AS updated_at
            FROM notes n
            WHERE n.deleted = 0 AND (n.title LIKE ? OR n.content LIKE ?)
        """
        params: list[Any] = [f"%{query}%", f"%{query}%"]

        # Order and limit
        sql += " ORDER BY n.last_modified DESC LIMIT ?"
        params.append(self.config.max_results)

        # Execute query
        results = self._execute_query(sql, tuple(params))

        # Convert to documents
        for row in results:
            documents.append(
                self._row_to_document(row, score=self._text_match_score(query, row))
            )

        # Sort by score
        documents.sort(key=lambda x: x.score, reverse=True)

        logger.debug(f"Retrieved {len(documents)} documents from Notes_DB")

        return documents

    @staticmethod
    def _normalize_allowed_note_ids(value: Any) -> list[str]:
        """Normalize an explicit note ID restriction into a stable string list."""
        if not isinstance(value, (list, tuple)):
            return []
        ids = (str(item or "").strip() for item in value)
        return list(dict.fromkeys(note_id for note_id in ids if note_id))

    def _retrieve_allowed_notes(
        self, ids: list[str], notebook_id: Optional[int], query: str = ""
    ) -> list[Document]:
        """Rank all eligible notes by relevance, breaking ties in selection order."""

        def candidates() -> Iterator[Document]:
            for start in range(0, len(ids), NOTE_ID_BATCH_SIZE):
                batch = ids[start : start + NOTE_ID_BATCH_SIZE]
                if self.chacha_db is not None:
                    rows = self.chacha_db.get_notes_by_ids(batch, include_deleted=False)
                    if notebook_id is not None:
                        rows = [row for row in rows if row.get("notebook_id") == notebook_id]
                else:
                    rows = read_selected_notes(self._execute_query, batch, notebook_id)
                by_id = {str(row["id"]): row for row in rows}
                for note_id in batch:
                    row = by_id.get(note_id)
                    if row is not None:
                        yield self._row_to_document(row, score=self._text_match_score(query, row))

        # Keep only K documents plus the current batch in memory. A later batch
        # can still contain a better match even when the prefix already filled K.
        return heapq.nlargest(int(self.config.max_results), candidates(), key=lambda doc: doc.score)

    @staticmethod
    def _text_match_score(query: str, row: dict[str, Any]) -> float:
        """Score a note row against the query: title match 1.0, content match 0.5.

        The same formula the unrestricted notes path has always used, lifted here so
        the include-list paths can share it instead of stamping 1.0 on everything.

        An empty query scores every row equally at 1.0: there is no relevance to
        measure, so claiming a difference would be worse than claiming none.
        """
        needle = (query or "").strip().lower()
        if not needle:
            return 1.0
        title = str(row.get("title") or "").lower()
        content = str(row.get("content") or "").lower()
        return (1.0 if needle in title else 0.0) + (0.5 if needle in content else 0.0)

    def _row_to_document(self, row: dict[str, Any], *, score: float) -> Document:
        """Convert a note row into the RAG document shape."""
        updated_at = row.get("updated_at", row.get("last_modified"))
        note_id = str(row["id"])
        return Document(
            id=f"note_{note_id}",
            content=f"# {row.get('title')}\n\n{row.get('content', '')}",
            source=DataSource.NOTES,
            metadata={
                "note_id": note_id,
                "source_id": note_id,
                "source_type": "notes",
                "title": row.get("title"),
                "notebook": row.get("notebook_name"),
                "notebook_id": row.get("notebook_id"),
                "created_at": row.get("created_at"),
                "updated_at": updated_at,
                "source": "notes_db",
                "chunk_type": "text",
            },
            score=score,
        )

    def _retrieve_via_chacha(self, query: str, notebook_id: Optional[int]) -> list[Document]:
        if self.chacha_db is None:
            return []
        try:
            results = self.chacha_db.search_notes(query, limit=int(self.config.max_results), match_any=True)
        except (AttributeError, ConnectionError, OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.error(f"ChaCha notes search failed: {exc}")
            return []
        documents: list[Document] = []
        # Normalize backend-provided ranks (if present) to [0,1]
        ranks = []
        for r in results:
            rv = r.get("rank")
            if rv is None:
                rv = r.get("bm25_score")
            try:
                ranks.append(float(rv) if rv is not None else None)
            except (TypeError, ValueError):
                ranks.append(None)
        norm_map = {}
        if any(v is not None for v in ranks):
            vals = [v for v in ranks if v is not None]
            if getattr(self.chacha_db, "backend_type", None) == BackendType.POSTGRESQL:
                scaled = _normalize_scores(vals, method="minmax")
            else:
                scaled = _normalize_scores([-v for v in vals], method="minmax")
            it = iter(scaled)
            for idx, v in enumerate(ranks):
                if v is not None:
                    norm_map[idx] = float(next(it))
        min_score = float(self.config.min_score or 0.0)
        for idx, row in enumerate(results):
            if notebook_id and row.get("notebook_id") != notebook_id:
                continue
            score_val = norm_map.get(idx, 0.75)
            if score_val < min_score:
                continue
            metadata = {}
            if self.config.include_metadata:
                metadata = {
                    "title": row.get("title"),
                    "notebook": row.get("notebook_name"),
                    "notebook_id": row.get("notebook_id"),
                    "created_at": row.get("created_at"),
                    "updated_at": row.get("updated_at"),
                    "source": "notes_db",
                }
            document = self._row_to_document(row, score=float(score_val))
            if metadata:
                document.metadata = {**document.metadata, **metadata}
            documents.append(document)
        documents.sort(key=lambda x: getattr(x, "score", 0.0), reverse=True)
        return documents

    async def get_metadata(self, doc_id: str) -> dict[str, Any]:
        """Get metadata for a note."""
        # Extract numeric ID
        note_id = doc_id.replace("note_", "")

        aggregator = "GROUP_CONCAT(t.name)"
        if self.chacha_db is not None and getattr(self.chacha_db, "backend_type", None) == BackendType.POSTGRESQL:
            aggregator = "STRING_AGG(t.name, ',')"
        metadata_sql_template = """
            SELECT
                n.*,
                nb.name as notebook_name,
                {aggregator} as tags
            FROM notes n
            LEFT JOIN notebooks nb ON n.notebook_id = nb.id
            LEFT JOIN note_tags nt ON n.id = nt.note_id
            LEFT JOIN tags t ON nt.tag_id = t.id
            WHERE n.id = ?
            GROUP BY n.id
        """
        sql = metadata_sql_template.format_map(locals())  # nosec B608

        results = self._execute_query(sql, (note_id,))

        if results:
            row = results[0]
            return {
                "id": row["id"],
                "title": row["title"],
                "notebook": row["notebook_name"],
                "tags": row["tags"].split(",") if row["tags"] else [],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }

        return {}


class KanbanDBRetriever(BaseRetriever):
    """Retriever for Kanban cards."""

    _FTS_WEIGHT = _get_float_env("KANBAN_SEARCH_FTS_WEIGHT", 0.6)
    _VECTOR_WEIGHT = _get_float_env("KANBAN_SEARCH_VECTOR_WEIGHT", 0.4)
    _VECTOR_ONLY_WEIGHT = _get_float_env("KANBAN_SEARCH_VECTOR_ONLY_WEIGHT", 0.3)

    def __init__(
        self,
        db_path: Optional[str],
        config: Optional[RetrievalConfig] = None,
        *,
        user_id: str = "0",
        kanban_db: Optional[KanbanDB] = None,
    ) -> None:
        super().__init__(db_path, config, db_adapter=kanban_db)
        self._owns_db = False
        self.kanban_db = kanban_db
        self.user_id = self._resolve_user_id(user_id)
        if self.kanban_db is None and self.db_path is not None:
            self.kanban_db = KanbanDB(
                db_path=str(self.db_path), user_id=self.user_id, vector_search_factory=create_kanban_vector_search
            )
            self._owns_db = True

    @staticmethod
    def _resolve_user_id(user_id: Optional[str]) -> str:
        raw = str(user_id).strip() if user_id is not None else ""
        return raw or "0"

    def _get_db(self) -> KanbanDB:
        if self.kanban_db is None:
            if self.db_path is None:
                raise MissingDatabasePathError()
            self.kanban_db = KanbanDB(
                db_path=str(self.db_path), user_id=self.user_id, vector_search_factory=create_kanban_vector_search
            )
            self._owns_db = True
        return self.kanban_db

    async def retrieve(
        self,
        query: str,
        *,
        board_id: Optional[int] = None,
        label_ids: Optional[list[int]] = None,
        priority: Optional[str] = None,
        include_archived: bool = False,
        **kwargs: Any,
    ) -> list[Document]:
        if not query or not str(query).strip():
            return []
        db = self._get_db()
        limit = int(getattr(self.config, "max_results", 20) or 20)

        # Vector and hybrid modes embed through the runtime's blocking bridge (TASK-13950.222): off the event loop.
        if getattr(self.config, "use_vector", False) and getattr(self.config, "use_fts", True):
            cards = await asyncio.to_thread(
                self._hybrid_search,
                db,
                query=query,
                board_id=board_id,
                label_ids=label_ids,
                priority=priority,
                include_archived=include_archived,
                limit=limit,
            )
        elif getattr(self.config, "use_vector", False):
            cards = await asyncio.to_thread(
                self._vector_search,
                db,
                query=query,
                board_id=board_id,
                label_ids=label_ids,
                priority=priority,
                include_archived=include_archived,
                limit=limit,
            )
        else:
            cards = self._fts_search(
                db,
                query=query,
                board_id=board_id,
                label_ids=label_ids,
                priority=priority,
                include_archived=include_archived,
                limit=limit,
            )

        return self._cards_to_documents(cards, min_score=float(self.config.min_score or 0.0))

    def _fts_search(
        self,
        db: KanbanDB,
        *,
        query: str,
        board_id: Optional[int],
        label_ids: Optional[list[int]],
        priority: Optional[str],
        include_archived: bool,
        limit: int,
    ) -> list[dict[str, Any]]:
        cards, _ = db.search_cards(
            query=query,
            board_id=board_id,
            label_ids=label_ids,
            priority=priority,
            include_archived=include_archived,
            limit=limit,
            offset=0,
        )
        total = max(len(cards), 1)
        for idx, card in enumerate(cards):
            card["relevance_score"] = 1.0 - (idx / total)
        return cards

    def _vector_search(
        self,
        db: KanbanDB,
        *,
        query: str,
        board_id: Optional[int],
        label_ids: Optional[list[int]],
        priority: Optional[str],
        include_archived: bool,
        limit: int,
    ) -> list[dict[str, Any]]:
        vector_search = db.get_vector_search()
        if vector_search is None or not getattr(vector_search, "available", False):
            return self._fts_search(
                db,
                query=query,
                board_id=board_id,
                label_ids=label_ids,
                priority=priority,
                include_archived=include_archived,
                limit=limit,
            )
        results = vector_search.search(
            query=query,
            board_id=board_id,
            priority=priority,
            limit=limit,
        )
        if not results:
            return []
        card_ids = [r["card_id"] for r in results if r.get("card_id")]
        score_map = {r["card_id"]: r.get("relevance_score", 0.0) for r in results if r.get("card_id")}
        cards = db.get_cards_by_ids(
            card_ids=card_ids,
            include_deleted=False,
            include_archived=include_archived,
        )
        filtered = self._filter_by_labels(cards, label_ids)
        for card in filtered:
            card["relevance_score"] = score_map.get(card["id"], 0.0)
        filtered.sort(key=lambda c: c.get("relevance_score", 0.0), reverse=True)
        return filtered[:limit]

    def _hybrid_search(
        self,
        db: KanbanDB,
        *,
        query: str,
        board_id: Optional[int],
        label_ids: Optional[list[int]],
        priority: Optional[str],
        include_archived: bool,
        limit: int,
    ) -> list[dict[str, Any]]:
        fts_cards = self._fts_search(
            db,
            query=query,
            board_id=board_id,
            label_ids=label_ids,
            priority=priority,
            include_archived=include_archived,
            limit=limit * 2,
        )
        vector_search = db.get_vector_search()
        if vector_search is None or not getattr(vector_search, "available", False):
            return fts_cards[:limit]
        vector_results = vector_search.search(
            query=query,
            board_id=board_id,
            priority=priority,
            limit=limit * 2,
        )
        if not vector_results:
            return fts_cards[:limit]
        vector_scores = {r["card_id"]: r.get("relevance_score", 0.0) for r in vector_results if r.get("card_id")}
        combined: list[dict[str, Any]] = []
        seen: set[int] = set()
        for _idx, card in enumerate(fts_cards):
            card_id = card["id"]
            if card_id in seen:
                continue
            seen.add(card_id)
            fts_score = card.get("relevance_score", 0.0)
            vector_score = vector_scores.get(card_id, 0.0)
            card["relevance_score"] = (self._FTS_WEIGHT * fts_score) + (self._VECTOR_WEIGHT * vector_score)
            combined.append(card)
        extra_ids = [cid for cid in vector_scores if cid not in seen]
        if extra_ids:
            extra_cards = db.get_cards_by_ids(
                card_ids=extra_ids,
                include_deleted=False,
                include_archived=include_archived,
            )
            extra_cards = self._filter_by_labels(extra_cards, label_ids)
            for card in extra_cards:
                card["relevance_score"] = self._VECTOR_ONLY_WEIGHT * vector_scores.get(card["id"], 0.0)
            combined.extend(extra_cards)
        combined.sort(key=lambda c: c.get("relevance_score", 0.0), reverse=True)
        return combined[:limit]

    @staticmethod
    def _filter_by_labels(cards: list[dict[str, Any]], label_ids: Optional[list[int]]) -> list[dict[str, Any]]:
        if not label_ids:
            return list(cards)
        required = set(label_ids)
        filtered = []
        for card in cards:
            card_label_ids = {label.get("id") for label in card.get("labels", []) if label.get("id") is not None}
            if required.issubset(card_label_ids):
                filtered.append(card)
        return filtered

    def _cards_to_documents(self, cards: list[dict[str, Any]], *, min_score: float) -> list[Document]:
        documents: list[Document] = []
        for card in cards:
            score = float(card.get("relevance_score") or 0.0)
            if score < min_score:
                continue
            content_parts = [card.get("title") or ""]
            description = card.get("description") or ""
            if description:
                content_parts.append(description)
            labels = card.get("labels") or []
            label_names = [label.get("name") for label in labels if label.get("name")]
            if label_names:
                content_parts.append("Labels: " + ", ".join(label_names))
            content = "\n\n".join([p for p in content_parts if p]).strip()
            documents.append(
                Document(
                    id=f"kanban_card_{card.get('id')}",
                    content=content,
                    source=DataSource.KANBAN,
                    metadata={
                        "card_id": card.get("id"),
                        "card_uuid": card.get("uuid"),
                        "board_id": card.get("board_id"),
                        "board_name": card.get("board_name"),
                        "list_id": card.get("list_id"),
                        "list_name": card.get("list_name"),
                        "due_date": card.get("due_date"),
                        "priority": card.get("priority"),
                        "created_at": card.get("created_at"),
                        "updated_at": card.get("updated_at"),
                        "source": "kanban",
                    },
                    score=score,
                )
            )
        documents.sort(key=lambda d: getattr(d, "score", 0.0), reverse=True)
        return documents

    async def get_metadata(self, doc_id: str) -> dict[str, Any]:
        """Get metadata for a Kanban card document."""
        if not doc_id:
            return {}

        card_id_str = doc_id
        if doc_id.startswith("kanban_card_"):
            card_id_str = doc_id.replace("kanban_card_", "", 1)

        try:
            card_id = int(card_id_str)
        except (TypeError, ValueError):
            logger.debug(f"KanbanDBRetriever.get_metadata received non-numeric doc_id: {doc_id}")
            return {}

        try:
            db = self._get_db()
            card = db.get_card_with_details(card_id, include_deleted=False) or db.get_card(
                card_id, include_deleted=False
            )
            if not card:
                return {}
            metadata = dict(card)
            metadata.setdefault("source", "kanban")
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug(f"KanbanDBRetriever metadata lookup failed for {doc_id}: {exc}")
        else:
            return metadata
        return {}

    def close(self) -> None:
        if self._owns_db and self.kanban_db is not None:
            try:
                self.kanban_db.close()
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug(f"KanbanDBRetriever close error: {exc}")
            finally:
                self.kanban_db = None
                self._owns_db = False


class PromptsDBRetriever(BaseRetriever):
    """Retriever for prompts database."""

    def __init__(
        self,
        db_path: Optional[str],
        config: Optional[RetrievalConfig] = None,
        *,
        chacha_db: Optional["CharactersRAGDB"] = None,
        prompts_db: Optional[Any] = None,
    ) -> None:
        super().__init__(db_path, config, db_adapter=prompts_db or chacha_db)
        self.prompts_db = prompts_db or chacha_db

    def _document_from_prompt_row(
        self,
        row: dict[str, Any],
        query_terms: list[str],
    ) -> Document:
        name = str(row.get("name") or "(Untitled prompt)")
        details = str(row.get("details") or "")
        system_prompt = str(row.get("system_prompt") or "")
        user_prompt = str(row.get("user_prompt") or "")
        searchable_parts = [name, details, system_prompt, user_prompt]
        matched_terms = sum(1 for term in query_terms if any(term in part.lower() for part in searchable_parts if part))
        usage_count = _coerce_int(row.get("usage_count")) or 0
        score = min(
            1.0,
            (matched_terms / max(len(query_terms), 1)) + min(usage_count / 100.0, 0.2),
        )

        prompt_id = row.get("id")
        content = (f"**{name}**\n\n" f"{details}\n\n" f"System:\n{system_prompt}\n\n" f"User:\n{user_prompt}").strip()
        return Document(
            id=f"prompt_{prompt_id}",
            content=content,
            source=DataSource.PROMPTS,
            metadata={
                "prompt_id": prompt_id,
                "name": name,
                "author": row.get("author"),
                "uuid": row.get("uuid"),
                "version": row.get("version"),
                "usage_count": usage_count,
                "last_modified": row.get("last_modified"),
                "source": "prompts",
            },
            score=float(score),
        )

    async def retrieve(
        self,
        query: str,
        category: Optional[str] = None,
        **kwargs: Any,
    ) -> list[Document]:
        """
        Retrieve from prompts database.

        Args:
            query: Search query
            category: Optional category filter

        Returns:
            List of retrieved documents
        """
        search_prompts = getattr(self.prompts_db, "search_prompts", None)
        max_results = int(self.config.max_results)
        query_terms = [term for term in re.findall(r"[A-Za-z0-9']+", query.lower()) if term]
        if callable(search_prompts):
            try:
                results, _total = await asyncio.to_thread(
                    search_prompts,
                    search_query=query,
                    search_fields=["name", "details", "system_prompt", "user_prompt"],
                    page=1,
                    results_per_page=max_results,
                    include_deleted=False,
                )
                documents = [self._document_from_prompt_row(dict(row), query_terms) for row in results]
                documents.sort(key=lambda doc: doc.score, reverse=True)
                return documents
            except (AttributeError, OSError, RuntimeError, TypeError, ValueError, sqlite3.Error) as exc:
                logger.debug(f"PromptsDatabase search_prompts failed; falling back to SQL search: {exc}")

        # Build SQL query
        sql = """
            SELECT
                p.id,
                p.name,
                p.author,
                p.details,
                p.system_prompt,
                p.user_prompt,
                p.uuid,
                p.last_modified,
                p.version,
                p.usage_count
            FROM Prompts p
            WHERE p.deleted = 0
              AND (
                p.name LIKE ?
                OR p.details LIKE ?
                OR p.system_prompt LIKE ?
                OR p.user_prompt LIKE ?
              )
        """

        params: list[Any] = [f"%{query}%"] * 4

        sql += " ORDER BY p.usage_count DESC, p.last_modified DESC LIMIT ?"
        params.append(max_results)

        # Execute query
        results = await self._execute_query_async(sql, tuple(params))

        # Convert to documents
        documents = [self._document_from_prompt_row(row, query_terms) for row in results]

        # Sort by score
        documents.sort(key=lambda x: x.score, reverse=True)

        logger.debug(f"Retrieved {len(documents)} documents from Prompts_DB")

        return documents

    async def get_metadata(self, doc_id: str) -> dict[str, Any]:
        """Get metadata for a prompt."""
        prompt_id = doc_id.replace("prompt_", "")

        sql = "SELECT * FROM Prompts WHERE id = ?"
        results = self._execute_query(sql, (prompt_id,))

        if results:
            row = results[0]
            return dict(row)

        return {}


class ChatHistoryRetriever(BaseRetriever):
    """Retriever for chat conversation messages."""

    _EXCLUDED_CONVERSATION_SOURCES = {"knowledge_qa"}

    def __init__(
        self,
        db_path: Optional[str],
        config: Optional[RetrievalConfig] = None,
        *,
        chacha_db: Optional["CharactersRAGDB"] = None,
    ) -> None:
        super().__init__(db_path, config, db_adapter=chacha_db)
        self.chacha_db = chacha_db
        self._excluded_source_cache: dict[str, bool] = {}

    async def retrieve_slides_source_candidates_v1(
        self,
        *,
        query: str,
        owner_user_id: str,
        top_k: int,
    ) -> list[Document]:
        """Search owner-local chat FTS while returning metadata only."""
        if self.chacha_db is None:
            raise RAGDatabaseError(
                "The owner-local chat database is unavailable.",
                database_name="chats",
                operation_type="slides_source_retrieval",
            )
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if not isinstance(owner_user_id, str) or not owner_user_id.strip():
            raise ValueError("owner_user_id must be a non-empty string")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 100:
            raise ValueError("top_k must be an integer between 1 and 100")

        is_postgres = getattr(self.chacha_db, "backend_type", None) == BackendType.POSTGRESQL
        formatted_text = "COALESCE(NULLIF(m.sender, ''), 'unknown') || ': ' || m.content"
        if is_postgres:
            sql = f"""
                SELECT
                    m.id,
                    m.conversation_id,
                    LENGTH({formatted_text}) AS _standalone_source_full_chars,
                    FALSE AS _standalone_source_invalid_text,
                    m.timestamp,
                    ts_rank(m.messages_fts_tsv, plainto_tsquery('english', ?)) AS rank
                FROM messages m
                JOIN conversations conv ON conv.id = m.conversation_id
                WHERE m.deleted = FALSE
                  AND conv.deleted = FALSE
                  AND m.content IS NOT NULL
                  AND m.content != ''
                  AND COALESCE(conv.source, '') != ?
                  AND conv.client_id = ?
                  AND m.messages_fts_tsv @@ plainto_tsquery('english', ?)
                ORDER BY rank DESC, m.timestamp DESC, m.last_modified DESC, m.id ASC
                LIMIT ?
            """  # nosec B608 - fixed expression only.
            params: tuple[Any, ...] = (
                query,
                "knowledge_qa",
                owner_user_id.strip(),
                query,
                top_k,
            )
        else:
            fts_query = _build_slides_source_fts_query(query)
            if fts_query is None:
                return []
            sql = f"""
                SELECT
                    m.id,
                    m.conversation_id,
                    LENGTH({formatted_text}) AS _standalone_source_full_chars,
                    INSTR({formatted_text}, CHAR(0)) > 0 AS _standalone_source_invalid_text,
                    m.timestamp,
                    bm25(messages_fts) AS rank
                FROM messages_fts
                JOIN messages m ON messages_fts.rowid = m.rowid
                JOIN conversations conv ON conv.id = m.conversation_id
                WHERE messages_fts MATCH ?
                  AND m.deleted = 0
                  AND conv.deleted = 0
                  AND m.content IS NOT NULL
                  AND m.content != ''
                  AND COALESCE(conv.source, '') != ?
                ORDER BY rank ASC, m.timestamp DESC, m.last_modified DESC, m.id ASC
                LIMIT ?
            """  # nosec B608 - fixed expression only.
            params = (
                fts_query,
                "knowledge_qa",
                top_k,
            )
        try:
            cursor = self.chacha_db.execute_query(
                sql,
                params,
                log_params=False,
                log_errors=False,
            )
            rows = _read_slides_source_candidate_rows(cursor)
        except Exception as exc:  # noqa: BLE001 - closed boundary normalizes DB failures
            raise _slides_source_db_error(
                "Chat source candidate retrieval failed.",
                database_name="chats",
                db=self.chacha_db,
                exc=exc,
            ) from None

        raw_ranks: list[float] = []
        for row in rows:
            try:
                raw_ranks.append(float(row.get("rank") or 0.0))
            except (TypeError, ValueError):
                raw_ranks.append(0.0)
        scores = _normalize_scores(
            raw_ranks if is_postgres else [-rank for rank in raw_ranks],
            method="minmax",
        )
        documents: list[Document] = []
        for row, score in zip(rows, scores):
            message_id = str(row.get("id"))
            metadata: dict[str, Any] = {
                "message_id": message_id,
                "conversation_id": row.get("conversation_id"),
                "timestamp": row.get("timestamp"),
                "source": "chats",
                _SLIDES_SOURCE_FULL_CHARS: row[_SLIDES_SOURCE_FULL_CHARS],
                _SLIDES_SOURCE_PROJECTION_KEY: message_id,
            }
            documents.append(
                Document(
                    id=f"chat_{message_id}",
                    content="",
                    source=DataSource.CHAT_HISTORY,
                    metadata=metadata,
                    score=float(score),
                )
            )
        return documents

    async def project_slides_source_documents_v1(
        self,
        *,
        projections: list[tuple[Document, int]],
        owner_user_id: str,
    ) -> list[Document]:
        """Fetch selected chat text once, bounded by caller-provided caps."""
        if self.chacha_db is None:
            raise RAGDatabaseError(
                "The owner-local chat database is unavailable.",
                database_name="chats",
                operation_type="slides_source_retrieval",
            )
        if not isinstance(owner_user_id, str) or not owner_user_id.strip():
            raise ValueError("owner_user_id must be a non-empty string")
        if not projections:
            return []
        values_sql = _slides_source_requested_values(len(projections))
        params: list[Any] = []
        for order, (candidate, char_cap) in enumerate(projections):
            projection_key = candidate.metadata.get(_SLIDES_SOURCE_PROJECTION_KEY)
            if (
                candidate.source is not DataSource.CHAT_HISTORY
                or not isinstance(projection_key, str)
                or not projection_key
            ):
                raise ValueError("Invalid chat source candidate.")
            if isinstance(char_cap, bool) or not isinstance(char_cap, int) or char_cap < 1:
                raise ValueError("Invalid chat source projection cap.")
            params.extend((projection_key, char_cap, order))

        is_postgres = getattr(self.chacha_db, "backend_type", None) == BackendType.POSTGRESQL
        formatted_text = "COALESCE(NULLIF(m.sender, ''), 'unknown') || ': ' || m.content"
        owner_clause = "AND conv.client_id = ?" if is_postgres else ""
        sql = """
            SELECT
                requested.projection_order,
                requested.projection_cap,
                SUBSTR({formatted_text}, 1, requested.projection_cap) AS source_text,
                LENGTH({formatted_text}) > requested.projection_cap AS _standalone_source_projection_truncated,
                {invalid_text} AS _standalone_source_invalid_text
            FROM ({values_sql}) AS requested
            JOIN messages m ON CAST(m.id AS TEXT) = requested.projection_key
            JOIN conversations conv ON conv.id = m.conversation_id
            WHERE m.deleted = {false_value}
              AND conv.deleted = {false_value}
              AND m.content IS NOT NULL
              AND m.content != ''
              AND COALESCE(conv.source, '') != ?
              {owner_clause}
            ORDER BY requested.projection_order ASC
        """.format(  # nosec B608 - placeholders and fixed expressions only.
            values_sql=values_sql,
            formatted_text=formatted_text,
            invalid_text=("FALSE" if is_postgres else f"INSTR({formatted_text}, CHAR(0)) > 0"),
            false_value="FALSE" if is_postgres else "0",
            owner_clause=owner_clause,
        )
        params.append("knowledge_qa")
        if is_postgres:
            params.append(owner_user_id.strip())
        try:
            cursor = self.chacha_db.execute_query(
                sql,
                tuple(params),
                log_params=False,
                log_errors=False,
            )
            rows = _read_slides_source_projection_rows(
                cursor,
                max_materialized_chars=sum(cap for _, cap in projections),
            )
        except Exception as exc:  # noqa: BLE001 - closed boundary normalizes DB failures
            raise _slides_source_db_error(
                "Bounded chat source projection failed.",
                database_name="chats",
                db=self.chacha_db,
                exc=exc,
            ) from None

        documents: list[Document] = []
        seen_orders: set[int] = set()
        for row in rows:
            order = row.get("projection_order")
            if (
                isinstance(order, bool)
                or not isinstance(order, int)
                or not 0 <= order < len(projections)
                or order in seen_orders
            ):
                raise RAGDatabaseError(
                    "Bounded chat source projection failed.",
                    database_name="chats",
                    operation_type="slides_source_retrieval",
                ) from None
            seen_orders.add(order)
            candidate, _ = projections[order]
            metadata = dict(candidate.metadata)
            metadata.pop(_SLIDES_SOURCE_FULL_CHARS, None)
            metadata.pop(_SLIDES_SOURCE_PROJECTION_KEY, None)
            metadata[_SLIDES_SOURCE_PREFORMATTED] = True
            if row.get(_SLIDES_SOURCE_TRUNCATED):
                metadata[_SLIDES_SOURCE_TRUNCATED] = True
            documents.append(
                replace(
                    candidate,
                    content=row["source_text"],
                    metadata=metadata,
                )
            )
        return documents

    async def retrieve_slides_source_documents_v1(
        self,
        *,
        query: str,
        owner_user_id: str,
        max_source_chars: int,
        top_k: int,
    ) -> list[Document]:
        """Return strict bounded active chat-message matches without blobs."""
        if isinstance(max_source_chars, bool) or not isinstance(max_source_chars, int) or max_source_chars < 1:
            raise ValueError("max_source_chars must be a positive integer")
        candidates = await self.retrieve_slides_source_candidates_v1(
            query=query,
            owner_user_id=owner_user_id,
            top_k=top_k,
        )
        selected, caps = _allocate_slides_source_projection_caps(
            candidates,
            total_chars=max_source_chars,
            separator_chars=0,
        )
        return await self.project_slides_source_documents_v1(
            projections=list(zip(selected, caps)),
            owner_user_id=owner_user_id,
        )

    def _is_excluded_conversation_source(self, conversation_id: Any) -> bool:
        """Return whether a conversation should be hidden from chat evidence."""
        if not conversation_id:
            return False
        cache_key = str(conversation_id)
        cached = self._excluded_source_cache.get(cache_key)
        if cached is not None:
            return cached
        try:
            rows = self._execute_query(
                "SELECT source FROM conversations WHERE id = ? LIMIT 1",
                (cache_key,),
            )
        except (AttributeError, ConnectionError, OSError, RuntimeError, TypeError, ValueError, sqlite3.Error) as exc:
            logger.debug(f"Could not resolve conversation source for chat retrieval: {exc}")
            return False
        for row in rows:
            source = str(row.get("source") or "").strip().lower()
            excluded = source in self._EXCLUDED_CONVERSATION_SOURCES
            self._excluded_source_cache[cache_key] = excluded
            return excluded
        self._excluded_source_cache[cache_key] = False
        return False

    async def retrieve(self, query: str, **kwargs: Any) -> list[Document]:
        documents: list[Document] = []
        max_results = int(self.config.max_results)
        rows = await asyncio.to_thread(
            search_chat_history,
            self._execute_query,
            query,
            db_adapter=self._db_adapter,
            limit=max_results,
        )
        for row in rows:
            visible = visible_knowledge_text(row.get("content") or "")
            if not visible:
                continue
            documents.append(
                Document(
                    id=f"chat_{row['id']}",
                    content=f"[{row.get('sender')}]: {visible}",
                    source=DataSource.CHAT_HISTORY,
                    metadata={
                        "message_id": row.get("id"),
                        "conversation_id": row.get("conversation_id"),
                        "sender": row.get("sender"),
                        "timestamp": row.get("timestamp"),
                        "character_id": row.get("character_id"),
                        "character_name": row.get("character_name"),
                        "conversation_source": row.get("conversation_source"),
                        "title": row.get("conversation_title") or "Untitled conversation",
                        "source_type": "chats",
                        "source_id": str(row["conversation_id"]),
                        "type": "chat_message",
                        "source": "chats",
                    },
                    score=0.5,
                )
            )
        if documents:
            return documents

        if self.chacha_db is not None:
            try:
                msg_rows = await asyncio.to_thread(
                    self.chacha_db.search_messages_by_content,
                    query,
                    limit=max_results,
                )
                for row in msg_rows:
                    conv_id = row.get("conversation_id")
                    if self._is_excluded_conversation_source(conv_id):
                        continue
                    visible = visible_knowledge_text(row.get("content") or "")
                    if not visible:
                        continue

                    documents.append(
                        Document(
                            id=f"chat_{row['id']}",
                            content=f"{row.get('sender')}: {visible}",
                            source=DataSource.CHAT_HISTORY,
                            metadata={
                                "message_id": row.get("id"),
                                "conversation_id": conv_id,
                                "title": row.get("conversation_title") or "Untitled conversation",
                                "source_type": "chats",
                                "source_id": str(conv_id),
                                "sender": row.get("sender"),
                                "timestamp": row.get("timestamp"),
                                "character_id": row.get("character_id"),
                                "character_name": row.get("character_name"),
                                "type": "chat_message",
                                "source": "chats",
                            },
                            score=0.5,
                        )
                    )
                return documents
            except (
                AttributeError,
                ConnectionError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
                sqlite3.Error,
            ) as exc:
                logger.debug(f"ChaCha chat search failed: {exc}")
        return documents

    async def get_metadata(self, doc_id: str) -> dict[str, Any]:
        chat_id = doc_id.replace("chat_", "")
        return get_chat_history_metadata(
            self._execute_query,
            chat_id,
            db_adapter=self._db_adapter,
        )


class WorldBooksRetriever(BaseRetriever):
    """Retriever for world books and lorebook entries."""

    async def retrieve(self, query: str, **kwargs: Any) -> list[Document]:
        max_results = int(self.config.max_results)
        is_postgres = getattr(self._db_adapter, "backend_type", None) == BackendType.POSTGRESQL
        owner_clause = "AND wb.client_id = ?" if is_postgres else ""
        sql = f"""
            SELECT
                wb.id AS world_book_id,
                wb.name AS world_book_name,
                wb.description AS world_book_description,
                e.id AS entry_id,
                e.keywords,
                e.content,
                e.priority,
                e.metadata,
                e.enabled
            FROM world_book_entries e
            JOIN world_books wb ON e.world_book_id = wb.id
            WHERE wb.deleted = 0
              AND wb.enabled = 1
              AND e.enabled = 1
              {owner_clause}
              AND (
                wb.name LIKE ?
                OR wb.description LIKE ?
                OR e.keywords LIKE ?
                OR e.content LIKE ?
                OR e.metadata LIKE ?
              )
            ORDER BY e.priority DESC, e.id DESC
            LIMIT ?
        """  # nosec B608 - fixed owner predicate; every value remains bound.
        owner_params = (str(self._db_adapter.client_id),) if is_postgres else ()
        rows = await self._execute_query_async(sql, (*owner_params, *([f"%{query}%"] * 5), max_results))
        documents: list[Document] = []
        query_lower = query.lower()
        for row in rows:
            keywords = row.get("keywords") or ""
            content = row.get("content") or ""
            name = row.get("world_book_name") or "(Untitled world book)"
            description = row.get("world_book_description") or ""
            matched_fields = sum(
                1
                for value in (name, description, keywords, content, row.get("metadata") or "")
                if query_lower in str(value).lower()
            )
            priority = _coerce_int(row.get("priority")) or 0
            documents.append(
                Document(
                    id=f"world_book_entry_{row['entry_id']}",
                    content=(f"# {name}\n\n" f"{description}\n\n" f"Keywords: {keywords}\n\n" f"{content}").strip(),
                    source=DataSource.WORLD_BOOKS,
                    metadata={
                        "world_book_id": row.get("world_book_id"),
                        "world_book_name": name,
                        "entry_id": row.get("entry_id"),
                        "keywords": keywords,
                        "priority": priority,
                        "source": "world_books",
                    },
                    score=min(1.0, (matched_fields / 5.0) + min(priority / 100.0, 0.2)),
                )
            )
        documents.sort(key=lambda doc: doc.score, reverse=True)
        return documents

    async def get_metadata(self, doc_id: str) -> dict[str, Any]:
        entry_id = doc_id.replace("world_book_entry_", "")
        is_postgres = getattr(self._db_adapter, "backend_type", None) == BackendType.POSTGRESQL
        owner_clause = "AND wb.client_id = ?" if is_postgres else ""
        owner_params = (str(self._db_adapter.client_id),) if is_postgres else ()
        rows = self._execute_query(
            f"""
            SELECT e.*, wb.name AS world_book_name
            FROM world_book_entries e
            JOIN world_books wb ON e.world_book_id = wb.id
            WHERE e.id = ?
              {owner_clause}
            """,  # nosec B608 - fixed owner predicate; every value remains bound.
            (entry_id, *owner_params),
        )
        return dict(rows[0]) if rows else {}


class ChatDictionariesRetriever(BaseRetriever):
    """Retriever for chat dictionaries and dictionary entries."""

    def __init__(
        self,
        db_path: Optional[str],
        config: Optional[RetrievalConfig] = None,
        *,
        chacha_db: Optional["CharactersRAGDB"] = None,
        db_adapter: Optional[Any] = None,
    ) -> None:
        super().__init__(db_path, config, db_adapter=db_adapter or chacha_db)
        self.chacha_db = chacha_db or db_adapter

    async def retrieve(self, query: str, **kwargs: Any) -> list[Document]:
        max_results = int(self.config.max_results)
        sql = """
            SELECT
                d.id AS dictionary_id,
                d.name AS dictionary_name,
                d.description,
                e.id AS entry_id,
                e.key,
                e.content,
                e.group_name
            FROM dictionary_entries e
            JOIN chat_dictionaries d ON e.dictionary_id = d.id
            WHERE d.deleted = 0
              AND d.is_active = 1
              AND e.enabled = 1
              AND (
                d.name LIKE ?
                OR d.description LIKE ?
                OR e.key LIKE ?
                OR e.content LIKE ?
                OR e.group_name LIKE ?
              )
            ORDER BY e.id ASC
            LIMIT ?
        """
        rows = await self._execute_query_async(sql, (*([f"%{query}%"] * 5), max_results))
        documents: list[Document] = []
        query_lower = query.lower()
        for row in rows:
            dictionary_name = row.get("dictionary_name") or "(Untitled dictionary)"
            key = row.get("key") or ""
            content = row.get("content") or ""
            fields = (
                dictionary_name,
                row.get("description") or "",
                key,
                content,
                row.get("group_name") or "",
            )
            matched_fields = sum(1 for value in fields if query_lower in str(value).lower())
            documents.append(
                Document(
                    id=f"dictionary_entry_{row['entry_id']}",
                    content=(f"# {dictionary_name}\n\n" f"Key: {key}\n\n" f"{content}").strip(),
                    source=DataSource.DICTIONARIES,
                    metadata={
                        "dictionary_id": row.get("dictionary_id"),
                        "dictionary_name": dictionary_name,
                        "entry_id": row.get("entry_id"),
                        "key": key,
                        "group_name": row.get("group_name"),
                        "source": "dictionaries",
                    },
                    score=matched_fields / 5.0,
                )
            )
        documents.sort(key=lambda doc: doc.score, reverse=True)
        return documents

    async def get_metadata(self, doc_id: str) -> dict[str, Any]:
        entry_id = doc_id.replace("dictionary_entry_", "")
        rows = self._execute_query(
            """
            SELECT e.*, d.name AS dictionary_name
            FROM dictionary_entries e
            JOIN chat_dictionaries d ON e.dictionary_id = d.id
            WHERE e.id = ?
            """,
            (entry_id,),
        )
        return dict(rows[0]) if rows else {}


def _format_character_evidence(row: dict[str, Any]) -> str:
    """Keep Character evidence readable in the plain-text source preview."""
    sections = [row.get("name") or "(Unnamed)"]
    for field, label in (
        ("description", "Description"),
        ("personality", "Personality"),
        ("scenario", "Scenario"),
        ("first_message", "First Message"),
    ):
        value = row.get(field)
        if value and value.strip():
            sections.append(f"{label}: {value}")
    return "\n\n".join(sections)


class CharacterCardsRetriever(BaseRetriever):
    """Retriever for character cards and chats."""

    def __init__(
        self,
        db_path: Optional[str],
        config: Optional[RetrievalConfig] = None,
        *,
        chacha_db: Optional["CharactersRAGDB"] = None,
    ) -> None:
        super().__init__(db_path, config, db_adapter=chacha_db)
        self.chacha_db = chacha_db

    async def retrieve(self, query: str, include_chats: bool = True, **kwargs) -> list[Document]:
        """
        Retrieve from character cards and chats.

        Args:
            query: Search query
            include_chats: Whether to include chat messages

        Returns:
            List of retrieved documents
        """
        documents: list[Document] = []

        # Prefer backend-aware path via ChaCha DB (leverages Postgres FTS when available)
        if self.chacha_db is not None:
            try:
                limit_cards = max(1, self.config.max_results // 2)
                card_rows = self.chacha_db.search_character_cards(query, limit=limit_cards)
                # Normalize ranks if provided by backend (Postgres ts_rank or SQLite-derived)
                raw_ranks = []
                for r in card_rows:
                    rv = r.get("rank")
                    try:
                        raw_ranks.append(float(rv) if rv is not None else None)
                    except (TypeError, ValueError):
                        raw_ranks.append(None)
                norm_map = {}
                if any(v is not None for v in raw_ranks):
                    vals = [v for v in raw_ranks if v is not None]
                    if getattr(self.chacha_db, "backend_type", None) == BackendType.POSTGRESQL:
                        scaled = _normalize_scores(vals, method="minmax")
                    else:
                        scaled = _normalize_scores([-v for v in vals], method="minmax")
                    it = iter(scaled)
                    for idx, v in enumerate(raw_ranks):
                        if v is not None:
                            norm_map[idx] = float(next(it))
                min_score = float(self.config.min_score or 0.0)
                for idx, row in enumerate(card_rows):
                    name = row.get("name") or "(Unnamed)"
                    score_val = norm_map.get(idx, 0.75)
                    if score_val < min_score:
                        continue

                    content = _format_character_evidence(row)
                    doc = Document(
                        id=f"character_{row['id']}",
                        content=content,
                        source=DataSource.CHARACTER_CARDS,
                        metadata={
                            "name": name,
                            "title": name,
                            "source_type": "characters",
                            "source_id": str(row["id"]),
                            "creator": row.get("creator"),
                            "version": row.get("version"),
                            "type": "character_card",
                            "source": "characters",
                        },
                        score=float(score_val),
                    )
                    documents.append(doc)

                if include_chats:
                    limit_msgs = max(1, self.config.max_results // 2)
                    msg_rows = self.chacha_db.search_messages_by_content(query, limit=limit_msgs)
                    for row in msg_rows:
                        visible = visible_knowledge_text(row.get("content") or "")
                        if not visible:
                            continue
                        character_name = None
                        character_id = None
                        conv_id = row.get("conversation_id")
                        if conv_id:
                            conv = self.chacha_db.get_conversation_by_id(conv_id)
                            if conv and conv.get("character_id") is not None:
                                character_id_val = conv.get("character_id")
                                character_id_int = _coerce_int(character_id_val)
                                if character_id_int is not None:
                                    character_id = character_id_int
                                    card = self.chacha_db.get_character_card_by_id(character_id_int)
                                    if card:
                                        character_name = card.get("name")

                        content = f"{row.get('sender')}: {visible}"
                        metadata = {
                            "title": row.get("conversation_title") or "Untitled conversation",
                            "source_type": "chats",
                            "source_id": str(conv_id),
                            "sender": row.get("sender"),
                            "timestamp": row.get("timestamp"),
                            "character_id": character_id,
                            "character_name": character_name,
                            "type": "chat_message",
                            "source": "characters",
                        }
                        doc = Document(
                            id=f"chat_{row['id']}",
                            content=content,
                            source=DataSource.CHARACTER_CARDS,
                            metadata=metadata,
                            score=0.5,
                        )
                        documents.append(doc)

            except (AttributeError, ConnectionError, OSError, RuntimeError, TypeError, ValueError) as e:
                if getattr(self.chacha_db, "backend_type", None) == BackendType.POSTGRESQL:
                    logger.warning(
                        "ChaCha backend search failed under PostgreSQL backend; skipping legacy fallback: {}",
                        e,
                    )
                    raise
                logger.debug(f"ChaCha backend search failed; falling back to legacy SQL: {e}")
            else:
                documents.sort(key=lambda x: x.score, reverse=True)
                logger.debug(f"Retrieved {len(documents)} Character/Chat documents via ChaCha backend")
                return documents

        # Legacy SQLite-style path
        # Search character cards
        card_sql = """
            SELECT
                cc.id,
                cc.name,
                cc.description,
                cc.personality,
                cc.first_message,
                cc.system_prompt,
                cc.scenario,
                cc.creator,
                cc.version
            FROM character_cards cc
            WHERE cc.deleted = 0 AND (
                cc.name LIKE ?
                OR cc.description LIKE ?
                OR cc.personality LIKE ?
                OR cc.scenario LIKE ?
                OR cc.system_prompt LIKE ?
            )
            LIMIT ?
        """
        params = [f"%{query}%"] * 5 + [self.config.max_results // 2]
        card_results = self._execute_query(card_sql, tuple(params))
        for row in card_results:
            content = _format_character_evidence(row)
            matches = sum(
                [
                    query.lower() in (row[field] or "").lower()
                    for field in ["name", "description", "personality", "scenario", "system_prompt"]
                ]
            )
            score = matches / 5.0 if matches else 0.0
            doc = Document(
                id=f"character_{row['id']}",
                content=content,
                source=DataSource.CHARACTER_CARDS,
                metadata={
                    "name": row["name"],
                    "title": row["name"],
                    "source_type": "characters",
                    "source_id": str(row["id"]),
                    "creator": row["creator"],
                    "version": row["version"],
                    "type": "character_card",
                    "source": "characters",
                },
                score=score,
            )
            documents.append(doc)

        if include_chats:
            chat_sql = """
                SELECT
                    m.id,
                    m.conversation_id,
                    m.content,
                    m.sender,
                    m.timestamp,
                    conv.character_id,
                    conv.title AS conversation_title,
                    cc.name as character_name
                FROM messages m
                JOIN conversations conv ON m.conversation_id = conv.id
                LEFT JOIN character_cards cc ON conv.character_id = cc.id
                WHERE m.deleted = 0 AND conv.deleted = 0 AND m.content LIKE ?
                ORDER BY m.timestamp DESC
                LIMIT ?
            """
            chat_params = [f"%{query}%", self.config.max_results // 2]
            chat_results = self._execute_query(chat_sql, tuple(chat_params))
            for row in chat_results:
                visible = visible_knowledge_text(row.get("content") or "")
                if not visible:
                    continue
                content = f"[{row['sender']}]: {visible}"
                doc = Document(
                    id=f"chat_{row['id']}",
                    content=content,
                    source=DataSource.CHAT_HISTORY,
                    metadata={
                        "title": row.get("conversation_title") or "Untitled conversation",
                        "source_type": "chats",
                        "source_id": str(row["conversation_id"]),
                        "sender": row["sender"],
                        "timestamp": row["timestamp"],
                        "character": row["character_name"],
                        "type": "chat_message",
                        "source": "characters",
                    },
                    score=0.5,
                )
                documents.append(doc)

        documents.sort(key=lambda x: x.score, reverse=True)
        logger.debug(f"Retrieved {len(documents)} documents from Character Cards")
        return documents

    async def get_metadata(self, doc_id: str) -> dict[str, Any]:
        """Get metadata for a character card or chat."""
        if doc_id.startswith("character_"):
            card_id = doc_id.replace("character_", "")
            sql = "SELECT * FROM character_cards WHERE id = ?"
            results = self._execute_query(sql, (card_id,))
        elif doc_id.startswith("chat_"):
            chat_id = doc_id.replace("chat_", "")
            sql = """
                SELECT cm.*, cs.character_id, cc.name as character_name
                FROM chat_messages cm
                JOIN chat_sessions cs ON cm.session_id = cs.id
                LEFT JOIN character_cards cc ON cs.character_id = cc.id
                WHERE cm.id = ?
            """
            results = self._execute_query(sql, (chat_id,))
        else:
            return {}

        if results:
            return dict(results[0])

        return {}


class _PassThroughSqlGenerator:
    """Temporary SQL generator used by SQLRetriever until NL generation is added."""

    async def generate(self, *, query: str, target_id: str) -> dict[str, str]:
        _ = target_id
        sql = str(query or "").strip()
        if not sql:
            raise ValueError("Query must not be empty")
        if not sql.lower().startswith(("select", "with")):
            raise ValueError("sql_generation_failed: provide SQL beginning with SELECT or WITH")
        return {"sql": sql}


class SQLRetriever(BaseRetriever):
    """Retriever that executes read-only SQL and maps result rows to RAG documents."""

    def __init__(
        self,
        db_path: Optional[str],
        config: Optional[RetrievalConfig] = None,
        *,
        service: Optional[Any] = None,
        target_id: str = "media_db",
        timeout_ms: int = 5000,
        max_rows: int = 100,
        allow_nl_generation: bool = False,
    ) -> None:
        super().__init__(db_path, config, db_adapter=service)
        self.target_id = target_id
        self.timeout_ms = int(timeout_ms)
        self.max_rows = int(max_rows)
        self.allow_nl_generation = bool(allow_nl_generation)
        self._service = service or self._build_default_service()

    @staticmethod
    def _looks_like_sql(query: str) -> bool:
        return bool(_SQL_INPUT_PREFIX_RE.match(str(query or "")))

    def _emit_counter(self, outcome: str, reason: Optional[str] = None) -> None:
        labels: dict[str, str] = {"outcome": str(outcome)}
        if reason:
            labels["reason"] = str(reason)
        try:
            from tldw_Server_API.app.core.Metrics.metrics_manager import increment_counter

            increment_counter("rag_sql_retriever_requests_total", labels=labels)
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
            pass

    def _emit_duration(self, duration_seconds: float, outcome: str) -> None:
        try:
            from tldw_Server_API.app.core.Metrics.metrics_manager import observe_histogram

            observe_histogram(
                "rag_sql_retriever_duration_seconds",
                value=max(0.0, float(duration_seconds)),
                labels={"outcome": str(outcome)},
            )
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
            pass

    def _emit_rows(self, row_count: int, outcome: str) -> None:
        try:
            from tldw_Server_API.app.core.Metrics.metrics_manager import observe_histogram

            observe_histogram(
                "rag_sql_retriever_rows_returned",
                value=max(0.0, float(row_count)),
                labels={"outcome": str(outcome)},
            )
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
            pass

    def _build_default_service(self) -> Optional[Any]:
        if not self.db_path:
            return None
        try:
            from tldw_Server_API.app.core.Text2SQL.executor import SqliteReadOnlyExecutor
            from tldw_Server_API.app.core.Text2SQL.service import Text2SQLCoreService

            return Text2SQLCoreService(
                generator=_PassThroughSqlGenerator(),
                executor=SqliteReadOnlyExecutor(self.db_path),
            )
        except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError):
            return None

    async def retrieve(self, query: str, **kwargs) -> list[Document]:
        started = time.perf_counter()
        query_text = str(query or "").strip()
        service = self._service
        if service is None:
            self._emit_counter("unavailable", reason="service_missing")
            self._emit_duration(time.perf_counter() - started, outcome="unavailable")
            return []
        if not query_text:
            self._emit_counter("empty_query")
            self._emit_duration(time.perf_counter() - started, outcome="empty_query")
            return []
        if not self.allow_nl_generation and not self._looks_like_sql(query_text):
            self._emit_counter("non_sql_input")
            self._emit_duration(time.perf_counter() - started, outcome="non_sql_input")
            return []

        target_id = str(kwargs.get("sql_target_id") or self.target_id)
        timeout_ms = kwargs.get("timeout_ms", self.timeout_ms)
        try:
            timeout_ms = int(timeout_ms)
        except (TypeError, ValueError):
            timeout_ms = self.timeout_ms
        try:
            max_rows = int(kwargs.get("max_rows", self.max_rows))
        except (TypeError, ValueError):
            max_rows = self.max_rows
        if max_rows <= 0:
            max_rows = self.max_rows
        if self.config.max_results:
            max_rows = min(max_rows, int(self.config.max_results))

        try:
            result = await service.generate_and_execute(
                query=query_text,
                target_id=target_id,
                timeout_ms=timeout_ms,
                max_rows=max_rows,
            )
        except (
            AttributeError,
            ConnectionError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
            asyncio.TimeoutError,
        ) as exc:
            self._emit_counter("error", reason=type(exc).__name__)
            self._emit_duration(time.perf_counter() - started, outcome="error")
            logger.debug(f"SQL retrieval failed: {exc}")
            return []

        rows = result.get("rows", [])
        if not isinstance(rows, list):
            return []
        columns = [str(value) for value in result.get("columns", [])]

        docs: list[Document] = []
        capped_rows = rows[: int(self.config.max_results or len(rows))]
        total = max(1, len(capped_rows))
        for index, row in enumerate(capped_rows):
            if isinstance(row, dict):
                row_data = {str(key): value for key, value in row.items()}
            else:
                row_data = {"value": row}
            content = json.dumps(row_data, ensure_ascii=True, sort_keys=True)
            score = 1.0 - (float(index) / float(total))
            docs.append(
                Document(
                    id=f"sql:{target_id}:{index}",
                    content=content,
                    source=DataSource.SQL,
                    metadata={
                        "source": "sql",
                        "sql": str(result.get("sql", "")),
                        "columns": columns,
                        "target_id": target_id,
                        "row_index": index,
                        "row_count": int(result.get("row_count", len(capped_rows))),
                        "guardrail": result.get("guardrail", {}),
                        "truncated": bool(result.get("truncated", False)),
                    },
                    score=score,
                )
            )
        self._emit_counter("success")
        self._emit_duration(time.perf_counter() - started, outcome="success")
        self._emit_rows(len(docs), outcome="success")
        return docs

    async def get_metadata(self, doc_id: str) -> dict[str, Any]:
        return {"doc_id": doc_id, "source": "sql", "target_id": self.target_id}


class MultiDatabaseRetriever:
    """Orchestrates retrieval across multiple databases."""

    def __init__(
        self,
        db_paths: dict[str, str],
        user_id: str = "0",
        *,
        media_db: Optional[Any] = None,
        media_config: Optional[RetrievalConfig] = None,
        chacha_db: Optional[Any] = None,
        prompts_db: Optional[Any] = None,
        sql_retriever: Optional[BaseRetriever] = None,
        credential_runtime: Any = None,
    ):
        """
        Initialize multi-database retriever.

        Args:
            db_paths: Mapping of database names to paths
            user_id: User ID for vector store access
            media_config: Media retrieval policy applied before optional vector-store initialization.
        """
        self.retrievers: dict[DataSource, BaseRetriever] = {}
        self.credential_runtime = credential_runtime

        # Initialize retrievers for available databases
        media_db_path = db_paths.get("media_db")
        if media_db_path is not None or media_db is not None:
            self.retrievers[DataSource.MEDIA_DB] = MediaDBRetriever(
                media_db_path,
                config=media_config,
                user_id=user_id,
                media_db=media_db,
                credential_runtime=credential_runtime,
            )

        if "notes_db" in db_paths or chacha_db is not None:
            if chacha_db is None:
                from tldw_Server_API.app.core.DB_Management.notes_deletion_home import require_owner_notes_reads
                from tldw_Server_API.app.core.DB_Management.notes_purge_cleanup import _product_for

                if require_owner_notes_reads(str(user_id)):
                    # Use the recovered owner's open descriptor for every query.
                    chacha_db = _product_for(str(user_id))
            self.retrievers[DataSource.NOTES] = NotesDBRetriever(
                db_paths.get("notes_db"),
                chacha_db=chacha_db,
            )

        if "prompts_db" in db_paths or prompts_db is not None:
            self.retrievers[DataSource.PROMPTS] = PromptsDBRetriever(
                db_paths.get("prompts_db"),
                prompts_db=prompts_db,
            )

        character_db_path = db_paths.get("character_cards_db") or db_paths.get("notes_db")
        if character_db_path or chacha_db is not None:
            self.retrievers[DataSource.CHARACTER_CARDS] = CharacterCardsRetriever(
                character_db_path,
                chacha_db=chacha_db,
            )
            self.retrievers[DataSource.CHAT_HISTORY] = ChatHistoryRetriever(
                character_db_path,
                chacha_db=chacha_db,
            )
        world_books_db_path = db_paths.get("world_books_db") or character_db_path
        if world_books_db_path:
            self.retrievers[DataSource.WORLD_BOOKS] = WorldBooksRetriever(
                world_books_db_path,
                db_adapter=chacha_db,
            )
        dictionaries_db_path = db_paths.get("chat_dictionaries_db") or character_db_path
        if dictionaries_db_path:
            self.retrievers[DataSource.DICTIONARIES] = ChatDictionariesRetriever(
                dictionaries_db_path,
                db_adapter=chacha_db,
            )
        if "kanban_db" in db_paths:
            self.retrievers[DataSource.KANBAN] = KanbanDBRetriever(
                db_paths["kanban_db"],
                user_id=user_id,
            )
        # Optional: Claims retriever if provided
        if "claims_db" in db_paths:
            try:
                self.retrievers[DataSource.CLAIMS] = ClaimsRetriever(db_paths["claims_db"])
            except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as e:
                logger.debug(f"ClaimsRetriever init skipped: {e}")
        if sql_retriever is not None:
            self.retrievers[DataSource.SQL] = sql_retriever

    # Resource management
    def close(self) -> None:
        try:
            for retr in list(self.retrievers.values()):
                close_fn = getattr(retr, "close", None)
                if callable(close_fn):
                    with contextlib.suppress(AttributeError, RuntimeError, TypeError, ValueError):
                        close_fn()
        finally:
            self.retrievers.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        with contextlib.suppress(AttributeError, RuntimeError, TypeError, ValueError):
            self.close()
        # Do not suppress exceptions
        return False

    def __del__(self):
        with contextlib.suppress(AttributeError, RuntimeError, TypeError, ValueError):
            self.close()

    async def retrieve(
        self,
        query: str,
        *,
        sources: Optional[list[DataSource]] = None,
        config: Optional[RetrievalConfig] = None,
        index_namespace: Optional[str] = None,
        retrieval_plan: Optional[RetrievalPlan] = None,
        # Optional per-source restrictions
        allowed_media_ids: Optional[list[int]] = None,
        allowed_note_ids: Optional[list[str]] = None,
        source_failures: Optional[set[DataSource]] = None,
    ) -> list[Document]:
        """
        Retrieve documents from one or more configured data sources.

        Args:
            query: The search query
            sources: Optional explicit list of `DataSource` to query. Defaults to all configured.
            config: Optional `RetrievalConfig` to apply to each retriever
            index_namespace: Optional namespace for vector stores
            source_failures: Optional request-owned collector for failed sources.

        Returns:
            A list of `Document` objects sorted by score (desc), capped by config.max_results if provided.
        """
        plan_sources: list[DataSource] = []
        if retrieval_plan is not None:
            plan_sources = _normalize_plan_sources(retrieval_plan)
            if plan_sources:
                sources = plan_sources
            config = _config_from_retrieval_plan(config, retrieval_plan)
            index_namespace = _index_namespace_from_retrieval_plan(
                retrieval_plan,
                plan_sources,
            )

        # Normalize the sources list
        ds_list: list[DataSource]
        if sources is None:
            ds_list = list(self.retrievers.keys())
        else:
            # Allow callers to pass strings; normalize to DataSource
            ds_list = []
            for s in sources:
                if isinstance(s, DataSource):
                    ds_list.append(s)
                else:
                    try:
                        ds_list.append(DataSource(str(s)))
                    except (ValueError, TypeError):
                        continue

        documents: list[Document] = []
        tasks: list[Any] = []
        task_sources: list[DataSource] = []

        async def _run_with_config(
            retriever: BaseRetriever,
            operation: Any,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            if config is None:
                return await operation(*args, **kwargs)
            operation_name = getattr(operation, "__name__", None)
            if isinstance(operation_name, str) and hasattr(retriever, operation_name):
                call_retriever = copy.copy(retriever)
                call_retriever.config = config
                return await getattr(call_retriever, operation_name)(*args, **kwargs)
            previous_config = getattr(retriever, "config", None)
            retriever.config = config
            try:
                return await operation(*args, **kwargs)
            finally:
                retriever.config = previous_config

        # Prepare async tasks for each source
        for src in ds_list:
            retr = self.retrievers.get(src)
            if retr is None:
                continue
            task_sources.append(src)

            # Prefer hybrid/vector when requested and available for Media DB
            if (
                isinstance(retr, MediaDBRetriever)
                and config is not None
                and getattr(config, "use_vector", False)
                and getattr(config, "use_fts", False)
                and hasattr(retr, "retrieve_hybrid")
            ):
                tasks.append(
                    _run_with_config(
                        retr,
                        retr.retrieve_hybrid,
                        query=query,
                        alpha=config.hybrid_alpha,
                        index_namespace=index_namespace,
                        allowed_media_ids=allowed_media_ids,
                    )
                )
            elif (
                isinstance(retr, MediaDBRetriever)
                and config is not None
                and getattr(config, "use_vector", False)
                and hasattr(retr, "_retrieve_vector")
            ):
                tasks.append(
                    _run_with_config(
                        retr,
                        retr._retrieve_vector,
                        query,
                        index_namespace=index_namespace,
                        allowed_media_ids=allowed_media_ids,
                    )
                )
            elif (
                isinstance(retr, MediaDBRetriever)
                and config is not None
                and getattr(config, "use_fts", True)
                and hasattr(retr, "_retrieve_fts")
            ):
                tasks.append(
                    _run_with_config(
                        retr,
                        retr._retrieve_fts,
                        query,
                        allowed_media_ids=allowed_media_ids,
                    )
                )
            else:
                # Generic retrieve; pass through allowed IDs where applicable
                if isinstance(retr, NotesDBRetriever):
                    tasks.append(
                        _run_with_config(
                            retr,
                            retr.retrieve,
                            query,
                            allowed_note_ids=allowed_note_ids,
                        )
                    )
                elif isinstance(retr, MediaDBRetriever):
                    tasks.append(
                        _run_with_config(
                            retr,
                            retr.retrieve,
                            query,
                            allowed_media_ids=allowed_media_ids,
                        )
                    )
                elif isinstance(retr, CharacterCardsRetriever):
                    tasks.append(
                        _run_with_config(
                            retr,
                            retr.retrieve,
                            query,
                            include_chats=False,
                        )
                    )
                else:
                    tasks.append(_run_with_config(retr, retr.retrieve, query))

        # Execute all retrievals concurrently
        had_source_failure = False
        if tasks:
            try:
                results = await asyncio.gather(*tasks, return_exceptions=True)
            except (RuntimeError, TypeError, ValueError) as error:
                logger.bind(
                    operation="multi_database_retrieval",
                    exception_type=type(error).__name__,
                    source_count=len(task_sources),
                ).error("Multi-database retrieval failed (error={})", type(error).__name__)
                had_source_failure = True
                if source_failures is not None:
                    source_failures.update(task_sources)
                results = []
        else:
            results = []

        # Filter out failures, keeping each source's results in their own list. The
        # grouping is what makes rank-based fusion possible below; flattening first
        # throws away the only information that tells the two scales apart.
        from tldw_Server_API.app.core.Embeddings.provider_runtime import is_embeddings_refusal

        per_source: list[list[Document]] = []
        for source, res in zip(task_sources, results):
            if (
                getattr(self, "credential_runtime", None) is not None
                and isinstance(res, (ByokResolutionError, ChatAPIError))
            ) or is_embeddings_refusal(res):
                # An embeddings refusal (admin policy, bad configuration) is the request's answer, not a source outage.
                raise res
            if isinstance(res, Exception):
                if config is not None and config.require_existing_index:
                    raise res
                # Keep diagnostics useful without logging SQL, credentials, or queries
                # carried in exception messages or traceback locals.
                logger.bind(
                    operation="multi_database_retrieval",
                    source=source.value,
                    exception_type=type(res).__name__,
                ).error(
                    "Database source retrieval failed (source={}, error={})",
                    source.value, type(res).__name__,
                )
                # Skip failed sources (partial success expected)
                had_source_failure = True
                if source_failures is not None:
                    source_failures.add(source)
                continue
            if isinstance(res, list) and res:
                per_source.append(res)
                documents.extend(res)

        if had_source_failure and not documents:
            raise RAGDatabaseError(
                "Document retrieval failed.", operation_type="search",
            ) from None

        documents = self._order_across_sources(per_source, documents)
        if config is not None and getattr(config, "max_results", None):
            documents = documents[: int(config.max_results)]

        return documents

    def _order_across_sources(
        self,
        per_source: list[list[Document]],
        documents: list[Document],
    ) -> list[Document]:
        """Order documents drawn from several sources without comparing raw scores.

        The sources do not share a scale. Across the retrievers here, `score` is
        min-max normalised (media, chunk FTS, vector), a constant 1.0 (both notes
        paths), a constant 0.5 (chat history, character cards, SQL) or a constant
        0.6/0.4 (claims). Sorting them together compared numbers that mean different
        things, and the constants won.

        Worked example, from the review that found this: sources=["media_db","notes"]
        with top_k=10 and an include list of 20 note ids. _retrieve_allowed_notes_via_sql
        returns notes ordered by last_modified with no text match required at all, and
        stamps every one score=1.0. Media is min-max normalised, so exactly one media
        document reaches 1.0. The global sort put all 20 notes at or above every media
        document, and the top-10 cut returned notes only -- zero media documents,
        including the best BM25 matches -- after which generation answered from
        documents never scored for relevance at all. The same flaw decided ordinary
        ties by dict insertion order, since min-max maps every source's best hit to
        exactly 1.0 and list.sort is stable.

        Reciprocal rank fusion uses only each document's RANK WITHIN ITS OWN SOURCE, so
        no calibration between scales is needed. Each source keeps its own ordering,
        which is self-consistent; only the interleaving changes.

        Scores are rescaled onto (0, 1] rather than left as raw RRF values (~0.016 at
        rank 1), because callers depend on that range: unified_pipeline re-sorts by
        score and caps to top_k in three places, applies a [0,1]-bounded boost
        (min(1.0, score * 1.1 + 0.02)), and Research/providers/local.py returns the
        value in an API response. Rescaling keeps the fused order under those re-sorts
        while leaving the range they assume intact.

        Single-source results are returned untouched: their scores are meaningful
        within one scale, there is nothing to fuse, and rank-based scores would be a
        loss of fidelity. This is a cross-source fix only.

        One further change when fusing: a document returned by two sources now appears
        once, with its ranks summed, where the global sort listed it twice. That is
        standard RRF and matches the existing _reciprocal_rank_fusion, but it means a
        multi-source result set can be shorter than before for the same inputs.

        See Docs/ADR/053-rag-cross-source-fusion.md.
        """
        if len(per_source) < 2:
            documents.sort(key=lambda d: getattr(d, "score", 0.0), reverse=True)
            return documents

        k = 60  # standard RRF damping; rank 1 contributes 1/61, rank 2 1/62, ...
        fused: dict[str, float] = {}
        first_seen: dict[str, Document] = {}
        for docs in per_source:
            for rank, doc in enumerate(docs, start=1):
                key = getattr(doc, "id", None)
                if key is None:
                    key = f"_anon:{id(doc)}"
                fused[key] = fused.get(key, 0.0) + 1.0 / (k + rank)
                first_seen.setdefault(key, doc)

        ordered = sorted(
            first_seen.values(),
            key=lambda d: fused[getattr(d, "id", None) or f"_anon:{id(d)}"],
            reverse=True,
        )

        # Rescale onto (0, 1], preserving the fused order.
        top = max(fused.values())
        if top > 0:
            for doc in ordered:
                key = getattr(doc, "id", None) or f"_anon:{id(doc)}"
                try:
                    doc.score = fused[key] / top
                except (AttributeError, TypeError):
                    # A frozen or exotic Document: order still holds, score is stale.
                    pass
        return ordered

    async def retrieve_from_plan(
        self,
        plan: RetrievalPlan,
        *,
        source_failures: Optional[set[DataSource]] = None,
        **kwargs: Any,
    ) -> list[Document]:
        """Retrieve documents using a normalized retrieval plan."""

        return await self.retrieve(
            plan.query,
            retrieval_plan=plan,
            source_failures=source_failures,
            **kwargs,
        )

    async def retrieve_with_fusion(
        self,
        query: str,
        *,
        sources: Optional[list[DataSource]] = None,
        fusion_method: str = "rrf",
    ) -> list[Document]:
        """Retrieve from multiple sources and fuse results."""
        # Collect per-source results
        source_results: dict[DataSource, list[Document]] = {}
        ds_list = list(self.retrievers.keys()) if sources is None else sources
        for src in ds_list:
            retr = self.retrievers.get(src)
            if retr is None:
                continue
            try:
                docs = await retr.retrieve(query)
            except (AttributeError, ConnectionError, OSError, RuntimeError, TypeError, ValueError):
                docs = []
            source_results[src] = docs

        # Apply fusion
        if fusion_method == "rrf":
            return self._reciprocal_rank_fusion(source_results)
        if fusion_method == "weighted":
            return self._weighted_fusion(source_results)
        if fusion_method == "max":
            return self._max_fusion(source_results)

        # Default: simple concatenation
        all_docs: list[Document] = []
        for docs in source_results.values():
            all_docs.extend(docs)
        return sorted(all_docs, key=lambda x: getattr(x, "score", 0.0), reverse=True)

    def _reciprocal_rank_fusion(
        self,
        source_results: dict[DataSource, list[Document]],
        k: int = 60,
    ) -> list[Document]:
        doc_scores: dict[str, dict[str, Any]] = {}
        for _source, docs in source_results.items():
            for rank, doc in enumerate(docs, 1):
                if doc.id not in doc_scores:
                    doc_scores[doc.id] = {"doc": doc, "score": 0.0}
                doc_scores[doc.id]["score"] += 1.0 / (k + rank)

        fused_docs: list[Document] = [
            Document(
                id=item["doc"].id,
                content=item["doc"].content,
                source=item["doc"].source,
                metadata=item["doc"].metadata,
                score=float(item["score"]),
            )
            for item in sorted(doc_scores.values(), key=lambda x: x["score"], reverse=True)
        ]
        return fused_docs

    def _weighted_fusion(
        self,
        source_results: dict[DataSource, list[Document]],
        weights: Optional[dict[DataSource, float]] = None,
    ) -> list[Document]:
        weights = weights or {
            DataSource.MEDIA_DB: 1.0,
            DataSource.NOTES: 0.8,
            DataSource.PROMPTS: 0.6,
            DataSource.CHARACTER_CARDS: 0.5,
            DataSource.KANBAN: 0.85,
            DataSource.SQL: 0.9,
        }
        doc_scores: dict[str, dict[str, Any]] = {}
        for source, docs in source_results.items():
            w = weights.get(source, 1.0)
            for doc in docs:
                if doc.id not in doc_scores:
                    doc_scores[doc.id] = {"doc": doc, "score": 0.0}
                doc_scores[doc.id]["score"] += float(getattr(doc, "score", 0.0)) * w
        fused_docs: list[Document] = [
            Document(
                id=item["doc"].id,
                content=item["doc"].content,
                source=item["doc"].source,
                metadata=item["doc"].metadata,
                score=float(item["score"]),
            )
            for item in sorted(doc_scores.values(), key=lambda x: x["score"], reverse=True)
        ]
        return fused_docs

    def _max_fusion(
        self,
        source_results: dict[DataSource, list[Document]],
    ) -> list[Document]:
        doc_map: dict[str, Document] = {}
        for _source, docs in source_results.items():
            for doc in docs:
                existing = doc_map.get(doc.id)
                if existing is None or float(getattr(doc, "score", 0.0)) > float(getattr(existing, "score", 0.0)):
                    doc_map[doc.id] = doc
        return sorted(doc_map.values(), key=lambda d: getattr(d, "score", 0.0), reverse=True)


class ClaimsRetriever(BaseRetriever):
    """Retriever for Claims table (ingestion-time factual statements)."""

    def __init__(
        self, db_path: Optional[str], config: Optional[RetrievalConfig] = None, *, media_db: Optional[Any] = None
    ) -> None:
        super().__init__(db_path, config, db_adapter=media_db)
        attached = None
        own = False
        if media_db is None:
            attached = self._maybe_attach_media_db(self.db_path)
            own = attached is not None
        self.media_db = media_db or attached
        self._db_adapter = self.media_db
        self._own_media_db = own

    def _maybe_attach_media_db(self, db_path: Optional[str]):
        if not db_path:
            return None
        try:
            # Defensive re-validation in case callers bypass BaseRetriever.
            validated_path = self._validate_path(db_path)
            if not validated_path:
                return None
            return create_media_database("rag_service", db_path=validated_path)
        except (
            AttributeError,
            OSError,
            RuntimeError,
            TypeError,
            sqlite3.Error,
        ):
            return None

    def close(self):
        try:
            if self._own_media_db and self.media_db is not None:
                close_fn = getattr(self.media_db, "close_connection", None)
                if callable(close_fn):
                    close_fn()
        except (AttributeError, RuntimeError, TypeError, ValueError):
            pass

    async def retrieve(self, query: str, **kwargs) -> list[Document]:
        if self.media_db is not None:
            return self._retrieve_via_media_backend(query)

        documents: list[Document] = []
        visible, filters = claim_visibility(get_scope())
        like_sql = (
            "SELECT c.id, c.media_id, c.chunk_index, c.claim_text "  # nosec B608
            "FROM Claims c JOIN Media m ON m.id = c.media_id "
            f"WHERE c.claim_text LIKE ? AND {visible} LIMIT ?"
        )
        try:
            # Try FTS on claims_fts first
            sql = (
                "SELECT c.id, c.media_id, c.chunk_index, c.claim_text "  # nosec B608
                "FROM claims_fts JOIN Claims c ON claims_fts.rowid = c.id "
                "JOIN Media m ON m.id = c.media_id "
                f"WHERE claims_fts MATCH ? AND {visible} LIMIT ?"
            )
            params = (query, *filters, int(self.config.max_results))
            rows = self._execute_query(sql, params)
            for r in rows:
                doc_id = f"claim_{r['id']}"
                content = r["claim_text"]
                documents.append(
                    Document(
                        id=doc_id,
                        content=content,
                        metadata={
                            "media_id": r["media_id"],
                            "chunk_index": r["chunk_index"],
                            "source": "claim",
                        },
                        source=DataSource.CLAIMS,
                        score=0.6,
                    )
                )
            if not documents:
                # Fallback to LIKE if FTS returns no rows
                sql = like_sql
                params = (f"%{query}%", *filters, int(self.config.max_results))
                rows = self._execute_query(sql, params)
                for r in rows:
                    doc_id = f"claim_{r['id']}"
                    content = r["claim_text"]
                    documents.append(
                        Document(
                            id=doc_id,
                            content=content,
                            metadata={
                                "media_id": r["media_id"],
                                "chunk_index": r["chunk_index"],
                                "source": "claim",
                            },
                            source=DataSource.CLAIMS,
                            score=0.4,
                        )
                    )
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as e:
            logger.debug(f"Claims FTS failed, fallback to LIKE: {e}")
            sql = like_sql
            params = (f"%{query}%", *filters, int(self.config.max_results))
            rows = self._execute_query(sql, params)
            for r in rows:
                doc_id = f"claim_{r['id']}"
                content = r["claim_text"]
                documents.append(
                    Document(
                        id=doc_id,
                        content=content,
                        metadata={
                            "media_id": r["media_id"],
                            "chunk_index": r["chunk_index"],
                            "source": "claim",
                        },
                        source=DataSource.CLAIMS,
                        score=0.4,
                    )
                )
        return documents

    def _retrieve_via_media_backend(self, query: str) -> list[Document]:
        if self.media_db is None:
            return []
        try:
            results = self.media_db.search_claims(query, limit=int(self.config.max_results))
        except (AttributeError, ConnectionError, OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.error(f"MediaDatabase claims search failed: {exc}")
            return []
        documents: list[Document] = []
        min_score = float(self.config.min_score or 0.0)
        backend_type = getattr(self.media_db, "backend_type", None)
        for row in results:
            score = row.get("relevance_score") if isinstance(row, dict) else None
            try:
                score_val = float(score) if score is not None else 0.0
            except (TypeError, ValueError):
                score_val = 0.0
            if backend_type == BackendType.SQLITE:
                # SQLite bm25 returns lower (often negative) values for better matches.
                score_val = -score_val
            if score_val < min_score:
                continue
            metadata = {
                "media_id": row.get("media_id"),
                "chunk_index": row.get("chunk_index"),
                "source": "claim",
            }
            documents.append(
                Document(
                    id=f"claim_{row.get('id')}",
                    content=row.get("claim_text") or "",
                    metadata=metadata,
                    source=DataSource.CLAIMS,
                    score=score_val if score_val else 0.4,
                )
            )
        return documents

    async def get_metadata(self, doc_id: str) -> dict[str, Any]:
        try:
            cid = doc_id.replace("claim_", "")
            visible, filters = claim_visibility(get_scope())
            sql = f"SELECT c.* FROM Claims c JOIN Media m ON m.id = c.media_id WHERE c.id = ? AND {visible}"  # nosec B608
            rows = self._execute_query(sql, (cid, *filters))
            return dict(rows[0]) if rows else {}
        except (AttributeError, TypeError, ValueError):
            return {}

    # (no second retrieve method inside ClaimsRetriever)


# ---------------------------------------------------------------------------
# Backward compatibility aliases for test suites expecting older names
try:
    # Some tests import MediaDatabaseRetriever; map to MediaDBRetriever for compatibility
    MediaDatabaseRetriever = MediaDBRetriever
except (NameError, AttributeError):
    pass


# Pipeline integration function
async def retrieve_from_databases(context: Any, **kwargs) -> Any:
    """Retrieve documents from configured databases for pipeline."""
    config = context.config.get("database_retrieval", {})

    # Get database paths from config
    db_paths = config.get("db_paths", {})
    if not db_paths:
        logger.warning("No database paths configured")
        return context

    # Create multi-database retriever
    retriever = MultiDatabaseRetriever(db_paths)

    # Configure retrieval
    retrieval_config = RetrievalConfig(
        max_results=config.get("max_results", 20),
        min_score=config.get("min_score", 0.0),
        use_fts=config.get("use_fts", True),
        include_metadata=config.get("include_metadata", True),
    )

    # Get sources to search
    sources = config.get("sources")
    if sources:
        sources = [DataSource[s.upper()] for s in sources]

    # Retrieve with fusion if enabled
    if config.get("use_fusion", True):
        documents = await retriever.retrieve_with_fusion(
            query=context.query, sources=sources, fusion_method=config.get("fusion_method", "rrf")
        )
    else:
        documents = await retriever.retrieve(query=context.query, sources=sources, config=retrieval_config)

    # Update context
    context.documents = documents
    context.metadata["database_retrieval"] = {
        "sources_searched": [s.value for s in (sources or retriever.retrievers.keys())],
        "documents_retrieved": len(documents),
        "fusion_used": config.get("use_fusion", True),
    }

    logger.info(f"Retrieved {len(documents)} documents from databases")

    return context
