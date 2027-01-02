from __future__ import annotations

import os
import sqlite3
import threading
import time
from collections import Counter
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from queue import Empty, Queue
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.Chunking import chunk_for_embedding
from tldw_Server_API.app.core.Claims_Extraction.budget_guard import resolve_claims_job_budget
from tldw_Server_API.app.core.Claims_Extraction.ingestion_claims import (
    extract_claims_for_chunks,
    store_claims,
)
from tldw_Server_API.app.core.Claims_Extraction.monitoring import (
    record_claims_rebuild_metrics,
)
from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.config_sections.rag import claims_monitoring_system_user_id_env
from tldw_Server_API.app.core.DB_Management.db_path_utils import get_user_media_db_path
from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
from tldw_Server_API.app.core.DB_Management.media_db.runtime import defaults as media_db_runtime_defaults
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.exceptions import LLMPolicyRefusal, LLMQuotaExceededError
from tldw_Server_API.app.core.Usage.llm_roots import llm_call_root
from tldw_Server_API.app.core.Usage.quota_checks import as_quota_user_id

_CLAIMS_REBUILD_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = (
    AssertionError,
    AttributeError,
    ConnectionError,
    DatabaseError,
    LookupError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    sqlite3.Error,
)

_TIMESTAMP_PARSE_EXCEPTIONS: tuple[type[BaseException], ...] = (
    OSError,
    OverflowError,
    TypeError,
    ValueError,
)


@dataclass
class ClaimsRebuildTask:
    media_id: int
    db_path: str
    # The user the rebuild reads and writes media as, and whose LLM calls are recorded and quota-checked (ADR-067).
    owner_user_id: int | str | None = None


def get_claims_monitoring_system_user_id() -> int:
    """Use the same configured health database for rebuild writers and readers."""
    try:
        override = claims_monitoring_system_user_id_env()
        return int(override if override is not None else settings.get("CLAIMS_MONITORING_SYSTEM_USER_ID", 0))
    except (TypeError, ValueError):
        return 0


def _format_timestamp(ts: float | None) -> str | None:
    if not ts:
        return None
    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    except _TIMESTAMP_PARSE_EXCEPTIONS:
        return None


def claims_rebuild_scope(owner_user_id: int | str | None) -> AbstractContextManager[Any]:
    """Let background rebuild work see its owner's media under PostgreSQL row security.

    SQLite gets no scope: each owner has a separate file, and a scope would hide
    claims on media saved under a worker's client ID, so their review
    notifications would be lost. An owner that is not a number gets none either;
    on PostgreSQL its media then stays hidden and the rebuild is skipped.
    """
    # ponytail: personal media only; add the owner's team and org ids if shared media needs rebuilds.
    user_id = as_quota_user_id(owner_user_id)
    if user_id is None or not media_db_runtime_defaults.postgres_content_mode:
        return nullcontext()
    return scoped_context(user_id=user_id, is_admin=False)


def rebuild_claims_for_media(*, db_path: str, media_id: int) -> dict[str, Any]:
    """Rebuild persisted claims for one media item and return an outcome summary."""
    media_id = int(media_id)
    with managed_media_database(
        client_id=str(settings.get("SERVER_CLIENT_ID", "SERVER_API_V1")),
        db_path=str(db_path),
        initialize=False,
        suppress_close_exceptions=_CLAIMS_REBUILD_NONCRITICAL_EXCEPTIONS,
    ) as db:
        media = db.get_media_by_id(media_id, include_deleted=False, include_trash=False)
        if not media:
            logger.warning(f"Claims rebuild: media_id={media_id} not found")
            return {"outcome": "skipped", "reason": "media_missing", "media_id": media_id}
        content = media.get("content") or ""
        title = media.get("title") or f"media_{media_id}.txt"
        chunks = chunk_for_embedding(content, file_name=title)
        max_per = int(settings.get("CLAIMS_MAX_PER_CHUNK", 3))
        mode = str(settings.get("CLAIM_EXTRACTOR_MODE", "heuristic"))
        budget = resolve_claims_job_budget(settings=settings)
        claims = extract_claims_for_chunks(
            chunks,
            extractor_mode=mode,
            max_per_chunk=max_per,
            budget=budget,
        )
        if not claims:
            logger.info(f"Claims rebuild: no claims extracted for media_id={media_id}")
            with db.transaction():
                deleted = db.soft_delete_claims_for_media(media_id)
            return {
                "outcome": "ok",
                "reason": "no_claims_extracted",
                "media_id": media_id,
                "deleted": int(deleted),
                "inserted": 0,
            }
        chunk_text_map: dict[int, str] = {}
        for ch in chunks:
            meta = (ch or {}).get("metadata", {}) or {}
            idx = int(meta.get("chunk_index") or meta.get("index") or 0)
            chunk_text_map[idx] = (ch or {}).get("text") or (ch or {}).get("content") or ""
        # store_claims replaces atomically and notifies reviewers after its commit, so no transaction here.
        counts: dict[str, int] = {}
        inserted = store_claims(
            db,
            media_id=media_id,
            chunk_texts_by_index=chunk_text_map,
            claims=claims,
            extractor=mode,
            replace=True,
            counts=counts,
        )
        deleted = counts["deleted"]
        logger.info(f"Claims rebuild: media_id={media_id} deleted={deleted} inserted={inserted}")
        return {
            "outcome": "ok",
            "media_id": media_id,
            "deleted": int(deleted),
            "inserted": int(inserted),
        }


class ClaimsRebuildService:
    """Rebuild media claims in a bounded pool of background threads.

    Stop lets already claimed work finish. Pending and newly submitted work
    stays queued in FIFO order until an explicit start after every worker exits.
    """

    def __init__(self, worker_threads: int = 1):
        self._queue: Queue[ClaimsRebuildTask] = Queue()
        self._lifecycle = threading.Condition()
        self._threads: list[threading.Thread] = []
        self._retiring: set[threading.Thread] = set()
        self._stop = threading.Event()
        self._worker_threads = max(1, int(worker_threads))
        # Stats
        self._pending: Counter[tuple[str, int]] = Counter()
        self._stats_lock = threading.Lock()
        self._stats = {"enqueued": 0, "processed": 0, "failed": 0}
        self._last_heartbeat_ts = 0.0
        self._last_processed_ts = 0.0
        self._last_failure: dict[str, Any] | None = None
        self._last_health_persist_ts = 0.0
        self._health_lock = threading.Lock()
        self._health_db_initialized = False

    def start(self) -> None:
        """Start one worker pool unless an existing pool is running or stopping."""
        with self._lifecycle:
            if any(thread.is_alive() for thread in self._threads):
                return
            self._threads.clear()
            self._retiring.clear()
            self._stop.clear()
            for i in range(self._worker_threads):
                thread = threading.Thread(target=self._worker_loop, name=f"claims-rebuild-{i}", daemon=True)
                thread.start()
                self._threads.append(thread)
        logger.info(f"ClaimsRebuildService started with {self._worker_threads} thread(s)")

    def stop(self) -> None:
        """Stop admitting work to workers and spend at most one second joining the pool."""
        with self._lifecycle:
            self._stop.set()
            workers = tuple(self._threads)
            self._lifecycle.notify_all()

        deadline = time.monotonic() + 1.0
        for thread in workers:
            if thread is not threading.current_thread():
                thread.join(timeout=max(0.0, deadline - time.monotonic()))

        with self._lifecycle:
            # Another start may already own a new pool. Never remove its workers.
            self._threads = [thread for thread in self._threads if thread.is_alive()]
            pending = sum(thread.is_alive() for thread in workers)
        if pending:
            logger.warning("ClaimsRebuildService stopping with {} worker(s) still active", pending)
            return
        stats = self.get_stats()
        logger.info(
            "ClaimsRebuildService stopped (enqueued={enq}, processed={proc}, failed={fail}, queue_len={q})",
            enq=stats.get("enqueued", 0),
            proc=stats.get("processed", 0),
            fail=stats.get("failed", 0),
            q=self._queue.qsize(),
        )

    def submit(self, media_id: int, db_path: str, owner_user_id: int | str | None = None) -> None:
        """Submit an explicit rebuild, including follow-ups to an active extraction."""
        self._enqueue_batch([media_id], db_path, owner_user_id, scheduled=False)

    def submit_scheduled_batch(
        self, media_ids: Sequence[int], *, db_path: str, owner_user_id: int | str | None
    ) -> None:
        """Queue scheduled IDs once across overlapping scans and in-flight work."""
        self._enqueue_batch(media_ids, db_path, owner_user_id, scheduled=True)

    def _enqueue_batch(
        self, media_ids: Sequence[int], db_path: str, owner_user_id: int | str | None, *, scheduled: bool
    ) -> None:
        path = ":memory:" if str(db_path) == ":memory:" else os.path.realpath(db_path)
        tasks = [ClaimsRebuildTask(int(media_id), path, owner_user_id) for media_id in media_ids]
        accepted = 0
        with self._lifecycle, self._stats_lock:
            for task in tasks:
                key = (path, task.media_id)
                if scheduled and key in self._pending:
                    continue
                self._queue.put_nowait(task)
                self._pending[key] += 1
                accepted += 1
            self._stats["enqueued"] += accepted
            self._lifecycle.notify(accepted)
        if accepted:
            record_claims_rebuild_metrics(queue_size=self._queue.qsize())
            self._persist_health(force=scheduled)

    def _persist_health(self, *, force: bool = False) -> None:
        # Serialize the snapshot with the write so an older writer cannot finish last.
        with self._health_lock:
            now = time.monotonic()
            if not force and now - self._last_health_persist_ts < 5.0:
                return
            self._last_health_persist_ts = now
            self._write_health()

    def _write_health(self) -> None:
        queue_size = self._queue.qsize()
        user_id = get_claims_monitoring_system_user_id()
        should_initialize = not self._health_db_initialized
        try:
            with managed_media_database(
                client_id=str(settings.get("SERVER_CLIENT_ID", "SERVER_API_V1")),
                db_path=get_user_media_db_path(user_id),
                initialize=should_initialize,
                suppress_close_exceptions=_CLAIMS_REBUILD_NONCRITICAL_EXCEPTIONS,
            ) as db:
                if should_initialize:
                    self._health_db_initialized = True
                with self._stats_lock:
                    failure = self._last_failure or {}
                    last_processed = self._last_processed_ts
                db.upsert_claims_monitoring_health(
                    user_id=str(user_id),
                    queue_size=queue_size,
                    worker_count=self.get_worker_count(),
                    last_worker_heartbeat=_format_timestamp(self._last_heartbeat_ts),
                    last_processed_at=_format_timestamp(last_processed),
                    last_failure_at=_format_timestamp(failure.get("timestamp")),
                    last_failure_reason=failure.get("error"),
                )
        except Exception as exc:  # noqa: BLE001 - best effort; it must not end the worker or fail a submit
            if should_initialize and not self._health_db_initialized:
                logger.debug("Claims rebuild health persistence DB setup failed: {}", exc)
            else:
                logger.debug("Claims rebuild health persistence failed: {}", exc)

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            self._touch_heartbeat()
            # Heartbeat persistence may block. Check stop again and claim a task
            # under the same lock, releasing it before any provider or storage work.
            with self._lifecycle:
                if self._stop.is_set():
                    break
                try:
                    task = self._queue.get_nowait()
                except Empty:
                    self._lifecycle.wait(timeout=0.5)
                    continue
            start_time = time.time()
            failed = False
            try:
                logger.debug(
                    "Processing claims rebuild task media_id={mid}, queue_size={qsize}",
                    mid=task.media_id,
                    qsize=self._queue.qsize(),
                )
                self._process_task(task)
                with self._stats_lock:
                    self._stats["processed"] += 1
                    self._last_processed_ts = time.time()
                record_claims_rebuild_metrics(
                    processed=1,
                    duration_s=time.time() - start_time,
                    queue_size=self._queue.qsize(),
                )
            # Any error fails this task only; uncaught, it would end a worker thread that nothing restarts.
            except Exception as e:  # noqa: BLE001 - thread boundary, recorded as a failed rebuild
                if isinstance(e, (LLMQuotaExceededError, LLMPolicyRefusal)):
                    # The owner's limit or a moderation refusal, not a fault: a warning, and no details in the shared health row.
                    error = "llm_quota_exceeded" if isinstance(e, LLMQuotaExceededError) else "llm_policy_refused"
                    logger.warning(f"Claims rebuild refused for media_id={task.media_id}: {error}")
                else:
                    error = str(e)
                    logger.error(f"Claims rebuild failed for media_id={task.media_id} ({type(e).__name__}): {e}")
                failed = True
                with self._stats_lock:
                    self._stats["failed"] += 1
                    self._last_failure = {
                        "media_id": task.media_id,
                        "error": error,
                        "timestamp": time.time(),
                    }
                record_claims_rebuild_metrics(
                    failed=1,
                    duration_s=time.time() - start_time,
                    queue_size=self._queue.qsize(),
                )
            finally:
                key = (task.db_path, task.media_id)
                with self._stats_lock:
                    self._pending[key] -= 1
                    if not self._pending[key]:
                        del self._pending[key]
                    drained = not self._pending
                try:
                    self._persist_health(force=failed or drained)
                finally:
                    self._queue.task_done()
        # Exclude retiring workers from the final health snapshot. Keep their
        # thread handles until exit so start cannot overlap the final writes.
        with self._lifecycle:
            self._retiring.add(threading.current_thread())
        self._persist_health(force=True)

    def _process_task(self, task: ClaimsRebuildTask) -> None:
        with claims_rebuild_scope(task.owner_user_id), llm_call_root(task.owner_user_id):
            rebuild_claims_for_media(db_path=task.db_path, media_id=task.media_id)

    def get_stats(self) -> dict[str, int]:
        with self._stats_lock:
            return dict(self._stats)

    def get_queue_length(self) -> int:
        return self._queue.qsize()

    def get_worker_count(self) -> int:
        with self._lifecycle:
            return sum(thread.is_alive() and thread not in self._retiring for thread in self._threads)

    def get_health(self) -> dict[str, Any]:
        return {
            "queue_length": self.get_queue_length(),
            "workers": self.get_worker_count(),
            "last_heartbeat_ts": self._last_heartbeat_ts,
            "last_processed_ts": self._last_processed_ts or None,
            "last_failure": self._last_failure,
        }

    def _touch_heartbeat(self) -> None:
        self._last_heartbeat_ts = time.time()
        record_claims_rebuild_metrics(heartbeat_ts=self._last_heartbeat_ts)
        self._persist_health()


# Module-level singleton for convenience
_service_singleton: ClaimsRebuildService | None = None
_singleton_lock = threading.Lock()


def get_claims_rebuild_service() -> ClaimsRebuildService:
    global _service_singleton
    with _singleton_lock:
        if _service_singleton is None:
            service = ClaimsRebuildService(worker_threads=1)
            service.start()
            _service_singleton = service
        return _service_singleton
