"""
Per-user lightweight personalization store for RAG.

- Stores doc-level priors and implicit interactions (click/expand/copy)
  under <USER_DB_BASE_DIR>/<user_id>/rag_personalization.json (defaults to repo-root Databases/user_databases)
- Provides a simple boosting function to adjust document scores.

This avoids cross-tenant leakage by isolating data per user.
"""

from __future__ import annotations

import contextlib
import errno
import json
import os
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.Infrastructure.distributed_lock import (
    _acquire_platform_file_lock,
    _release_platform_file_lock,
)


@dataclass
class Prior:
    score: float
    last_updated: float
    corpus: str | None = None


_MAX_EVENT_LOG = 200
_MAX_LIST_ITEMS = 50


def _empty_store() -> dict[str, Any]:
    return {"priors": {}, "events": {}, "pairs": {}, "event_log": []}


_PERSISTENCE_FAILURES = (OSError, ValueError, TypeError, RuntimeError, AttributeError, OverflowError)
_LOCK_TIMEOUT = 2.0


@contextlib.contextmanager
def _event_lock(path: Path) -> Iterator[None]:
    """Lock a stable sidecar, since each publication replaces the data inode."""
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path.with_suffix(".lock"), flags, 0o600)
    try:
        deadline = time.monotonic() + _LOCK_TIMEOUT
        while True:
            try:
                _acquire_platform_file_lock(fd)
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Personalization store busy") from None
                time.sleep(min(remaining, 0.01))
        try:
            yield
        finally:
            # A cleanup error cannot undo os.replace. Returning failure now invites a duplicate retry.
            try:
                _release_platform_file_lock(fd)
            except OSError:
                logger.warning("Failed releasing personalization lock")
    finally:
        try:
            os.close(fd)
        except OSError:
            logger.warning("Failed closing personalization lock")


def _read(path: Path) -> dict[str, Any]:
    """Fill in missing legacy fields, refusing to overwrite damaged history."""
    try:
        stream = path.open("r", encoding="utf-8")
    except FileNotFoundError:
        return _empty_store()
    with stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError("Invalid personalization data")
    for name, default in _empty_store().items():
        if not isinstance(data.setdefault(name, default), type(default)):
            raise ValueError("Invalid personalization field")
    return data


def _publish(path: Path, data: dict[str, Any]) -> None:
    """Publish only complete, flushed JSON from the owner's directory."""
    temporary = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=".rag_personalization-",
        suffix=".tmp",
        delete=False,
    )
    published = False
    try:
        with temporary:
            json.dump(data, temporary, allow_nan=False)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary.name, path)
        published = True
    finally:
        if not published:
            Path(temporary.name).unlink(missing_ok=True)


def _apply_event(data: dict[str, Any], event: dict[str, Any], impression: list[str]) -> None:
    """Change a private candidate snapshot, preserving the original scoring and pair semantics."""
    kind, doc_id = event["event_type"], event["doc_id"]
    events = data["events"]
    events[kind] = int(events.get(kind, 0)) + 1
    if doc_id:
        prior = data["priors"].setdefault(doc_id, {"corpus": event["corpus"]})
        prior["score"] = min(5.0, float(prior.get("score", 0.0)) + (0.1 if kind == "expand" else 0.2))
        prior["last_updated"] = event["ts"]
        if event["corpus"]:
            prior["corpus"] = event["corpus"]
        if kind in {"click", "copy"}:
            for other in impression:
                if other == doc_id:
                    break
                key = f"{doc_id}|{other}"
                data["pairs"][key] = int(data["pairs"].get(key, 0)) + 1
    data["event_log"].append(event)
    del data["event_log"][:-_MAX_EVENT_LOG]


class UserPersonalizationStore:
    """Read a scoring snapshot and merge each new event with the latest committed history."""

    def __init__(self, user_id: str | None, *, load_snapshot: bool = True) -> None:
        base = DatabasePaths.get_user_base_directory(user_id).resolve(strict=False)
        self.path = (base / "rag_personalization.json").resolve(strict=False)
        try:
            self.path.relative_to(base)
        except ValueError as exc:
            raise ValueError("personalization path escapes user directory") from exc
        base.mkdir(parents=True, exist_ok=True)
        self.user_id = self.path.parent.name
        self._data = _empty_store()
        if load_snapshot:
            try:
                self._data = _read(self.path)
            except _PERSISTENCE_FAILURES:
                logger.warning("Failed loading personalization data")

    def record_event(
        self,
        *,
        event_type: str,
        doc_id: str | None,
        corpus: str | None = None,
        impression: list[str] | None = None,
        chunk_ids: list[str] | None = None,
        rank: int | None = None,
        session_id: str | None = None,
        conversation_id: str | None = None,
        message_id: str | None = None,
        dwell_ms: int | None = None,
        query: str | None = None,
    ) -> bool:
        """Return True only when this event has been published."""
        try:
            with _event_lock(self.path):
                data = _read(self.path)
                event = {
                    "ts": time.time(),
                    "event_type": event_type,
                    "doc_id": doc_id,
                    "chunk_ids": (chunk_ids or [])[:_MAX_LIST_ITEMS],
                    "rank": rank,
                    "dwell_ms": dwell_ms,
                    "session_id": session_id,
                    "conversation_id": conversation_id,
                    "message_id": message_id,
                    "corpus": corpus,
                    "query": query,
                    "impression_list": (impression or [])[:_MAX_LIST_ITEMS],
                }
                _apply_event(data, event, impression or [])
                _publish(self.path, data)
                self._data = data
        except _PERSISTENCE_FAILURES:
            logger.warning("Failed saving personalization")
            return False
        return True

    def get_prior(self, doc_id: str) -> float:
        try:
            p = self._data.get("priors", {}).get(doc_id)
            if not p:
                return 0.0
            # Simple recency decay (half-life ~ 7 days)
            half_life_days = float(os.getenv("RAG_PERSONALIZATION_HALF_LIFE_DAYS", "7"))
            dt = max(0.0, time.time() - float(p.get("last_updated", 0.0)))
            decay = pow(0.5, dt / (half_life_days * 86400.0)) if half_life_days > 0 else 1.0
            return float(p.get("score", 0.0)) * float(decay)
        except Exception:
            return 0.0

    def boost_documents(self, documents: list[Any], *, corpus: str | None = None) -> list[Any]:
        # Adjust scores by a bounded additive boost based on priors
        try:
            weight = float(os.getenv("RAG_PERSONALIZATION_WEIGHT", "0.1"))
        except Exception:
            weight = 0.1
        boosted = []
        for d in documents:
            try:
                if hasattr(d, "id"):
                    did = d.id
                elif isinstance(d, dict):
                    did = d.get("id")
                else:
                    did = None

                if hasattr(d, "score"):
                    base = float(d.score)
                elif isinstance(d, dict):
                    base = float(d.get("score", 0.0))
                else:
                    base = 0.0
                prior_data = self._data.get("priors", {}).get(str(did)) if did is not None else None
                if corpus and prior_data and prior_data.get("corpus") != corpus:
                    prior = 0.0
                else:
                    prior = self.get_prior(str(did)) if did is not None else 0.0
                new_score = base + (weight * prior)
                if hasattr(d, "score"):
                    d.score = new_score
                elif isinstance(d, dict):
                    d["score"] = new_score
                boosted.append(d)
            except Exception:
                boosted.append(d)
        # Keep ordering by updated score
        with contextlib.suppress(Exception):
            boosted.sort(
                key=lambda x: getattr(x, "score", x.get("score", 0.0) if isinstance(x, dict) else 0.0), reverse=True
            )
        return boosted
