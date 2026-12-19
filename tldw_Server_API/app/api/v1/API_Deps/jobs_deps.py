"""JobManager dependency helpers with caching."""

from __future__ import annotations

import os
import threading
from functools import lru_cache
from pathlib import Path

from loguru import logger

from tldw_Server_API.app.core.Jobs.manager import JobManager

MAX_CACHED_JOB_MANAGER_INSTANCES = 4

_job_manager_lock = threading.Lock()


@lru_cache(maxsize=MAX_CACHED_JOB_MANAGER_INSTANCES)
def _build_job_manager(db_url: str, db_path: str | None) -> JobManager:
    """Cache by PostgreSQL DSN or by SQLite URL and the worker's actual file path."""
    if db_url.startswith("postgres"):
        return JobManager(backend="postgres", db_url=db_url)
    return JobManager(backend="sqlite", db_path=Path(db_path) if db_path else None, db_url=db_url or None)


def get_job_manager() -> JobManager:
    """Resolve the same Jobs backend as the workers, with one manager per configuration."""
    db_url = (os.getenv("JOBS_DB_URL") or "").strip()
    if db_url and not db_url.startswith(("postgres", "sqlite")):
        logger.warning("Unexpected JOBS_DB_URL scheme. Falling back to SQLite.")
        db_url = ""
    # SQLite URLs select the backend. Only JOBS_DB_PATH chooses the SQLite file.
    db_path = None if db_url.startswith("postgres") else (os.getenv("JOBS_DB_PATH") or "").strip() or None
    # lru_cache alone permits concurrent construction on a cold miss.
    with _job_manager_lock:
        return _build_job_manager(db_url, db_path)


def try_get_job_manager() -> JobManager | None:
    """Resolve the Jobs manager for non-critical status paths without failing requests."""
    try:
        return get_job_manager()
    except Exception as exc:  # noqa: BLE001 - optional paths must tolerate any backend startup failure
        logger.warning("Jobs manager unavailable: {}", type(exc).__name__)
        return None
