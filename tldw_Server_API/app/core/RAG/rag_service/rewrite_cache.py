"""
Lightweight persistent cache for query → effective rewrite(s).

Index the latest candidates by owner and intent cluster, with optional expiry
and a one-time import of attributable JSONL history.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path

from loguru import logger

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.rewrite_store import RewriteStore


def _exception_type_name(exc: BaseException) -> str:
    return type(exc).__name__


def _safe_path(user_id: str | None) -> Path:
    """Return the legacy path, which also names the SQLite sidecar."""
    return _resolve_path(user_id)[0]


def _resolve_path(user_id: str | None) -> tuple[Path, bool]:
    try:
        base = os.getenv("RAG_REWRITE_CACHE_PATH")
        path = Path(base) if base else DatabasePaths.get_user_rewrite_cache_path(user_id)
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.error("Rewrite cache: failed to resolve cache path: {}", _exception_type_name(exc))
        raise
    else:
        return path, bool(base)


def _is_relative_to(path: Path, base: Path) -> bool:
    try:
        resolved_path = path.resolve()
        resolved_base = base.resolve()
    except (OSError, RuntimeError, ValueError):
        return False
    try:
        return resolved_path.is_relative_to(resolved_base)
    except AttributeError:
        try:
            resolved_path.relative_to(resolved_base)
        except ValueError:
            return False
        else:
            return True


def _normalize_query(q: str) -> str:
    try:
        q = (q or "").strip().lower()
        # Remove punctuation and collapse spaces
        out = []
        prev_space = False
        for ch in q:
            if ch.isalnum():
                out.append(ch)
                prev_space = False
            else:
                if not prev_space:
                    out.append(" ")
                    prev_space = True
        return "".join(out).strip()
    except (AttributeError, TypeError, ValueError) as exc:
        logger.warning("Rewrite cache: failed to normalize query; returning fallback: {}", _exception_type_name(exc))
        return q or ""


def _cluster_id(
    query: str,
    intent: str | None = None,
    corpus: str | None = None,
    strategies: list[str] | None = None,
) -> str:
    if strategies is None:
        key = f"{intent or 'unknown'}|{corpus or 'default'}|{_normalize_query(query)}"
    else:
        # Rewrites preserve literal case and punctuation and depend on the enabled providers.
        key = json.dumps([query, intent, corpus, strategies], ensure_ascii=False)
    return hashlib.sha1(key.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]


def _record(action: str, intent: str | None, corpus: str | None, reason: str | None = None) -> None:
    """Keep the existing hit, miss and write counters independent of cache availability."""
    try:
        from tldw_Server_API.app.core.Metrics.metrics_manager import increment_counter

        labels = {"corpus": str(corpus or ""), "intent": str(intent or "")}
        if reason:
            labels["reason"] = reason
        increment_counter(f"rag_rewrite_cache_{action}_total", 1, labels=labels)
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        logger.debug("Rewrite cache metrics unavailable")


class RewriteCache:
    """Query rewrites scoped by authenticated identity even when the path is shared."""

    def __init__(
        self,
        path: str | None = None,
        half_life_hours: float = 72.0,
        user_id: str | None = None,
        ttl_hours: float | None = None,
    ) -> None:
        from tldw_Server_API.app.core.AuthNZ.settings import get_settings

        auth = get_settings()
        single = auth.AUTH_MODE == "single_user"
        owner = str(user_id).strip() if user_id is not None else ""
        if not owner:
            if not single:
                raise ValueError("A rewrite cache owner is required in multi-user mode")
            owner = str(auth.SINGLE_USER_FIXED_ID)
        source, shared = _resolve_path(owner) if path is None else (Path(path), True)
        # The first reader of a shared override cannot claim its unlabelled history.
        partition = f"{auth.AUTH_MODE}:{owner}"
        legacy_owner: str | None = partition
        if shared:
            legacy_owner = f"single_user:{auth.SINGLE_USER_FIXED_ID}" if single else None
        self.path = str(source)
        self._store = RewriteStore(source, partition, legacy_owner)
        self.db_path = self._store.path
        # All candidates in a cluster share one weight and timestamp. Decay cannot
        # change their insertion order. Keep the public constructor compatible.
        self.half_life = max(1.0, float(half_life_hours))
        try:
            ttl_env = os.getenv("RAG_REWRITE_CACHE_TTL_HOURS")
            ttl_default = float(ttl_env) if ttl_env is not None else None
        except (TypeError, ValueError):
            ttl_default = None
        self.ttl_hours = float(ttl_hours) if ttl_hours is not None else ttl_default
        self._pending: tuple[str, list[str], float] | None = None

    def _cutoff(self, now: float) -> float | None:
        return None if self.ttl_hours is None else now - self.ttl_hours * 3600

    def get(
        self,
        query: str,
        *,
        intent: str | None = None,
        corpus: str | None = None,
        strategies: list[str] | None = None,
    ) -> list[str] | None:
        """Fetch at most five candidates without retaining a stale process-wide snapshot."""
        key = _cluster_id(query, intent=intent, corpus=corpus, strategies=strategies)
        now = time.time()
        cutoff = self._cutoff(now)
        try:
            values, expired = self._store.get(key, now, cutoff)
        except (OSError, sqlite3.Error, ValueError) as exc:
            logger.warning("Failed to read rewrite cache: {}", _exception_type_name(exc))
            values, expired = None, False
        pending = self._pending
        if pending and pending[0] == key and (cutoff is None or pending[2] >= cutoff):
            values = list(dict.fromkeys((values or []) + pending[1]))
        if values is None:
            _record("misses", intent, corpus, "expired" if expired else "empty")
            return None
        if values:
            _record("hits", intent, corpus)
        else:
            _record("misses", intent, corpus, "empty_rewrites")
        return values[:5]

    def put(
        self,
        query: str,
        rewrites: list[str],
        *,
        intent: str | None = None,
        corpus: str | None = None,
        strategies: list[str] | None = None,
    ) -> None:
        """Persist a bounded merge and retain the last update locally if storage fails."""
        if not rewrites:
            return
        key = _cluster_id(query, intent=intent, corpus=corpus, strategies=strategies)
        now = time.time()
        try:
            self._store.put(key, rewrites, now, self._cutoff(now))
        except (OSError, sqlite3.Error, RuntimeError, TypeError, ValueError) as exc:
            self._pending = (key, rewrites[-20:], now)
            logger.warning("Failed to persist rewrite cache: {}", _exception_type_name(exc))
        else:
            self._pending = None
            _record("puts", intent, corpus)
