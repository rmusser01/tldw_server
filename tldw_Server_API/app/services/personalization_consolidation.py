"""
Personalization Consolidation Service

Periodic job to embed recent events, update topic profiles, and distill memories.
Stage 1 scaffold: topic scoring from event tags, no embedding integration yet.
"""
from __future__ import annotations

import asyncio
import sqlite3
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone

from loguru import logger

from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.Personalization_DB import PersonalizationDB
from tldw_Server_API.app.core.Metrics import get_metrics_registry
from tldw_Server_API.app.core.Personalization.companion_derivations import refresh_companion_knowledge_cards
from tldw_Server_API.app.core.Personalization.companion_user_ids import (
    open_companion_database,
    resolve_existing_companion_storage_user_id,
)

_PERSONALIZATION_CONSOLIDATION_NONCRITICAL_EXCEPTIONS = (
    AttributeError,
    ConnectionError,
    KeyError,
    OSError,
    RuntimeError,
    sqlite3.Error,
    TimeoutError,
    TypeError,
    ValueError,
)


def _resolve_user_storage_id(user_id: str) -> str:
    """Return the shared personalization storage id for logical user ids."""
    return resolve_existing_companion_storage_user_id(user_id)


@dataclass
class ConsolidationConfig:
    interval_seconds: int = 1800  # default 30 minutes


@dataclass(frozen=True)
class ConsolidationTarget:
    logical_user_id: str
    storage_user_id: str


class PersonalizationConsolidationService:
    def __init__(self, config: ConsolidationConfig | None = None):
        self.config = config or ConsolidationConfig()
        self._task: asyncio.Task | None = None
        self._shutdown = asyncio.Event()
        self._last_tick: dict[str, str] = {}

    async def start(self) -> asyncio.Task | None:
        while self._task and not self._task.done():
            if not self._shutdown.is_set():
                return self._task
            await asyncio.shield(self._task)
        self._shutdown = asyncio.Event()
        self._task = asyncio.create_task(self._run_loop(), name="personalization_consolidation_loop")
        logger.info("Personalization consolidation service started (scaffold)")
        return self._task

    async def stop(self) -> None:
        self._shutdown.set()
        if self._task:
            try:
                await asyncio.shield(self._task)
            except _PERSONALIZATION_CONSOLIDATION_NONCRITICAL_EXCEPTIONS as e:
                logger.debug(f"Personalization consolidation stop wait failed: {e}")
                try:
                    get_metrics_registry().increment(
                        "app_warning_events_total",
                        labels={"component": "personalization", "event": "stop_wait_failed"},
                    )
                except _PERSONALIZATION_CONSOLIDATION_NONCRITICAL_EXCEPTIONS:
                    logger.debug("metrics increment failed for personalization stop_wait_failed")
        logger.info("Personalization consolidation service stopped (scaffold)")

    async def trigger_consolidation(self, user_id: str | None = None) -> bool:
        """One-off consolidation for a user."""
        try:
            if not user_id:
                user_id = str(settings.get("SINGLE_USER_FIXED_ID", "1"))
            await asyncio.to_thread(self._consolidate_user, user_id)
            return True
        except _PERSONALIZATION_CONSOLIDATION_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(f"Consolidation trigger failed: {e}")
            try:
                get_metrics_registry().increment(
                    "app_warning_events_total",
                    labels={"component": "personalization", "event": "trigger_failed"},
                )
            except _PERSONALIZATION_CONSOLIDATION_NONCRITICAL_EXCEPTIONS:
                logger.debug("metrics increment failed for personalization trigger_failed")
            return False

    async def _run_loop(self) -> None:
        while not self._shutdown.is_set():
            try:
                logger.debug("Consolidation tick")
                targets = await asyncio.to_thread(self._enumerate_user_targets)
                for target in targets:
                    if self._shutdown.is_set():
                        break
                    try:
                        await asyncio.to_thread(
                            self._consolidate_user,
                            target.logical_user_id,
                            storage_user_id=target.storage_user_id,
                            require_opt_in=True,
                        )
                    except _PERSONALIZATION_CONSOLIDATION_NONCRITICAL_EXCEPTIONS as exc:
                        self._record_loop_error(exc)
            except _PERSONALIZATION_CONSOLIDATION_NONCRITICAL_EXCEPTIONS as exc:
                self._record_loop_error(exc)
            try:
                await asyncio.wait_for(self._shutdown.wait(), timeout=self.config.interval_seconds)
            except asyncio.TimeoutError:
                continue

    @staticmethod
    def _record_loop_error(exc: Exception) -> None:
        logger.warning("Personalization consolidation failed: {}", type(exc).__name__)
        try:
            get_metrics_registry().increment(
                "app_exception_events_total",
                labels={"component": "personalization", "event": "loop_error"},
            )
        except _PERSONALIZATION_CONSOLIDATION_NONCRITICAL_EXCEPTIONS:
            logger.debug("metrics increment failed for personalization loop_error")

    def _consolidate_user(
        self,
        user_id: str,
        *,
        storage_user_id: str | None = None,
        require_opt_in: bool = False,
    ) -> None:
        """Publish the owner's complete refresh and record its successful commit."""
        db = self._get_user_db(user_id, storage_user_id=storage_user_id)
        with db.transaction(immediate=True) as conn:
            if require_opt_in and not db.profile_is_enabled(conn, user_id):
                return
            events = db.list_recent_events(user_id)
            db.write_topic_scores(conn, user_id=user_id, scores=self._score_topics_from_events(events))
            refresh_companion_knowledge_cards(db, conn, user_id=user_id)
        self._last_tick[str(user_id)] = datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _enumerate_user_ids() -> list[int]:
        """Scan user_databases/ for per-user subdirectories.

        Falls back to ``DatabasePaths.get_single_user_id()`` when no
        directories are found (single-user mode).  Matches the canonical
        pattern used by ``outputs_purge_scheduler`` and other services.
        """
        try:
            base = DatabasePaths.get_user_db_base_dir()
        except _PERSONALIZATION_CONSOLIDATION_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(f"personalization: failed to resolve user db base dir: {exc}")
            try:
                get_metrics_registry().increment(
                    "app_warning_events_total",
                    labels={"component": "personalization", "event": "user_db_dir_read_failed"},
                )
            except _PERSONALIZATION_CONSOLIDATION_NONCRITICAL_EXCEPTIONS:
                logger.debug("metrics increment failed for personalization user_db_dir_read_failed")
            return []

        uids: list[int] = []
        for p in base.iterdir():
            if p.is_dir():
                try:
                    uids.append(int(p.name))
                except (TypeError, ValueError) as exc:
                    logger.debug(f"personalization: skipping non-int user dir {p.name}: {exc}")
                    try:
                        get_metrics_registry().increment(
                            "app_warning_events_total",
                            labels={"component": "personalization", "event": "invalid_user_dir_name"},
                        )
                    except _PERSONALIZATION_CONSOLIDATION_NONCRITICAL_EXCEPTIONS:
                        logger.debug("metrics increment failed for personalization invalid_user_dir_name")

        if not uids:
            try:
                uids = [DatabasePaths.get_single_user_id()]
            except _PERSONALIZATION_CONSOLIDATION_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug(f"personalization: failed to derive single_user_id: {exc}")
                try:
                    get_metrics_registry().increment(
                        "app_warning_events_total",
                        labels={"component": "personalization", "event": "single_user_id_fallback_failed"},
                    )
                except _PERSONALIZATION_CONSOLIDATION_NONCRITICAL_EXCEPTIONS:
                    logger.debug("metrics increment failed for personalization single_user_id_fallback_failed")
                uids = []

        return sorted(set(uids))

    @staticmethod
    def _enumerate_user_targets() -> list[ConsolidationTarget]:
        """Return logical users paired with the storage IDs that own their DBs."""
        try:
            base = DatabasePaths.get_user_db_base_dir()
        except _PERSONALIZATION_CONSOLIDATION_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(f"personalization: failed to resolve user db base dir: {exc}")
            try:
                get_metrics_registry().increment(
                    "app_warning_events_total",
                    labels={"component": "personalization", "event": "user_db_dir_read_failed"},
                )
            except _PERSONALIZATION_CONSOLIDATION_NONCRITICAL_EXCEPTIONS:
                logger.debug("metrics increment failed for personalization user_db_dir_read_failed")
            return []

        targets: list[ConsolidationTarget] = []
        for path in base.iterdir():
            if not path.is_dir():
                continue
            storage_user_id = path.name
            if not storage_user_id.isdigit():
                logger.debug(f"personalization: skipping non-int user dir {storage_user_id}")
                try:
                    get_metrics_registry().increment(
                        "app_warning_events_total",
                        labels={"component": "personalization", "event": "invalid_user_dir_name"},
                    )
                except _PERSONALIZATION_CONSOLIDATION_NONCRITICAL_EXCEPTIONS:
                    logger.debug("metrics increment failed for personalization invalid_user_dir_name")
                continue
            db_path = path / DatabasePaths.PERSONALIZATION_DB_NAME
            if not db_path.is_file():
                continue
            try:
                db = PersonalizationDB.for_path(db_path)
                logical_user_ids = db.list_profile_user_ids()
            except _PERSONALIZATION_CONSOLIDATION_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug(f"personalization: failed to inspect profile ids for {storage_user_id}: {exc}")
                try:
                    get_metrics_registry().increment(
                        "app_warning_events_total",
                        labels={"component": "personalization", "event": "profile_id_scan_failed"},
                    )
                except _PERSONALIZATION_CONSOLIDATION_NONCRITICAL_EXCEPTIONS:
                    logger.debug("metrics increment failed for personalization profile_id_scan_failed")
                continue
            for logical_user_id in logical_user_ids:
                targets.append(
                    ConsolidationTarget(
                        logical_user_id=str(logical_user_id),
                        storage_user_id=_resolve_user_storage_id(logical_user_id),
                    )
                )

        if not targets:
            try:
                logical_user_id = str(DatabasePaths.get_single_user_id())
                targets = [
                    ConsolidationTarget(
                        logical_user_id=logical_user_id,
                        storage_user_id=_resolve_user_storage_id(logical_user_id),
                    )
                ]
            except _PERSONALIZATION_CONSOLIDATION_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug(f"personalization: failed to derive single_user_id: {exc}")
                try:
                    get_metrics_registry().increment(
                        "app_warning_events_total",
                        labels={"component": "personalization", "event": "single_user_id_fallback_failed"},
                    )
                except _PERSONALIZATION_CONSOLIDATION_NONCRITICAL_EXCEPTIONS:
                    logger.debug("metrics increment failed for personalization single_user_id_fallback_failed")
                targets = []

        return sorted(
            set(targets),
            key=lambda target: (target.logical_user_id, target.storage_user_id),
        )

    def get_status(self) -> dict:
        """Return service status including last consolidation ticks."""
        running = bool(self._task and not self._task.done())
        last = dict(self._last_tick)
        return {"running": running, "last_ticks": last, "user_count": len(last)}

    @staticmethod
    def _get_user_db(user_id: str, *, storage_user_id: str | None = None) -> PersonalizationDB:
        # An enumerated path may have become stale since the scan.
        return open_companion_database(user_id)

    @staticmethod
    def _score_topics_from_events(events: list[dict]) -> dict[str, float]:
        tags: list[str] = []
        for e in events:
            tags.extend([t for t in (e.get("tags") or []) if isinstance(t, str)])
        c = Counter(tags)
        if not c:
            return {}
        maxc = max(c.values()) or 1
        return {k: v / maxc for k, v in c.items()}


_singleton: PersonalizationConsolidationService | None = None


def get_consolidation_service() -> PersonalizationConsolidationService:
    global _singleton
    if _singleton is None:
        _singleton = PersonalizationConsolidationService()
    return _singleton
