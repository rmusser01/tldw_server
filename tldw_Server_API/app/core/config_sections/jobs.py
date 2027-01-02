from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

from tldw_Server_API.app.core.testing import is_truthy

from .precedence import resolve
from .types import ConfigParserLike

_TRUE_VALUES = {"1", "true", "yes", "y", "on"}
_FALSE_VALUES = {"0", "false", "no", "n", "off"}


@dataclass(frozen=True)
class JobsConfig:
    prune_enforce: bool
    prune_interval_sec: int
    prune_dry_run: bool
    prune_domain: list[str]
    prune_queue: list[str]
    prune_job_type: list[str]
    retention_days_terminal: int | None
    retention_days_nonterminal: int
    retention_days_completed: int
    retention_days_failed: int
    retention_days_cancelled: int
    retention_days_quarantined: int


def _get_raw(
    config_parser: ConfigParserLike,
    env_map: Mapping[str, str],
    *,
    env_key: str,
    option: str,
    default: str,
) -> str:
    resolved = resolve((env_key,), (("Jobs", option),), config_parser=config_parser, env=env_map, default=default)
    text = str(resolved.value)
    return text if resolved.source == "env" else (text.strip() or default)


def _parse_bool(raw: object, default: bool) -> bool:
    text = str(raw).strip().lower()
    if not text:
        return default
    if text in _TRUE_VALUES:
        return True
    if text in _FALSE_VALUES:
        return False
    return default


def _parse_int(raw: object, default: int) -> int:
    text = str(raw).strip()
    if not text:
        return default
    try:
        return int(text)
    except (TypeError, ValueError):
        return default


def _parse_int_optional(raw: object) -> int | None:
    text = str(raw).strip()
    if not text:
        return None
    try:
        return int(text)
    except (TypeError, ValueError):
        return None


def _parse_csv(raw: object) -> list[str]:
    text = str(raw).strip()
    if not text:
        return []
    return [item.strip() for item in text.split(",") if item.strip()]


@dataclass(frozen=True)
class CodeGraphJobLimits:
    """Upper bounds set on the worker, independently of queued foreground settings."""

    max_files: int
    max_bytes: int
    max_seconds: int

    @classmethod
    def load(cls) -> CodeGraphJobLimits:
        """Read positive job caps, refusing malformed worker configuration."""
        limits = cls(
            max_files=int(resolve(("CODEGRAPH_JOBS_MAX_FILES",)).value or 10_000),
            max_bytes=int(resolve(("CODEGRAPH_JOBS_MAX_BYTES",)).value or 1_000_000_000),
            max_seconds=int(resolve(("CODEGRAPH_JOBS_MAX_SECONDS",)).value or 300),
        )
        if min(limits.max_files, limits.max_bytes, limits.max_seconds) < 1:
            raise ValueError("CodeGraph worker limits must be positive")
        return limits


def data_tables_jobs_queue() -> str:
    """Resolve the queue shared by Data Tables admission and the worker."""
    return (resolve(("DATA_TABLES_JOBS_QUEUE",)).value or "default").strip()


def media_ingest_jobs_queue() -> str:
    """Resolve the primary queue shared by MCP media admission and the media ingest worker."""
    return (
        (resolve(("MEDIA_INGEST_JOBS_QUEUE",)).value or "").strip()
        or (resolve(("MEDIA_INGEST_JOBS_DEFAULT_QUEUE",)).value or "").strip()
        or "default"
    )


def jobs_backend_cache_key() -> tuple[str, str]:
    """Return the normalized (JOBS_DB_URL, JOBS_DB_PATH) pair for bounded JobManager caching."""
    db_url = (resolve(("JOBS_DB_URL",)).value or "").strip()
    db_path = (resolve(("JOBS_DB_PATH",)).value or "").strip()
    return (db_url, db_path)


def load_jobs_config(
    config_parser: ConfigParserLike,
    env: Mapping[str, str] | None = None,
) -> JobsConfig:
    env_map: Mapping[str, str] = env if env is not None else os.environ

    prune_enforce = _parse_bool(
        _get_raw(config_parser, env_map, env_key="JOBS_PRUNE_ENFORCE", option="prune_enforce", default="false"),
        False,
    )
    prune_interval_sec = _parse_int(
        _get_raw(
            config_parser,
            env_map,
            env_key="JOBS_PRUNE_INTERVAL_SEC",
            option="prune_interval_sec",
            default="86400",
        ),
        86400,
    )
    prune_dry_run = _parse_bool(
        _get_raw(config_parser, env_map, env_key="JOBS_PRUNE_DRY_RUN", option="prune_dry_run", default="false"),
        False,
    )
    prune_domain = _parse_csv(
        _get_raw(config_parser, env_map, env_key="JOBS_PRUNE_DOMAIN", option="prune_domain", default="")
    )
    prune_queue = _parse_csv(
        _get_raw(config_parser, env_map, env_key="JOBS_PRUNE_QUEUE", option="prune_queue", default="")
    )
    prune_job_type = _parse_csv(
        _get_raw(config_parser, env_map, env_key="JOBS_PRUNE_JOB_TYPE", option="prune_job_type", default="")
    )
    retention_days_terminal = _parse_int_optional(
        _get_raw(
            config_parser,
            env_map,
            env_key="JOBS_RETENTION_DAYS_TERMINAL",
            option="retention_days_terminal",
            default="",
        )
    )
    retention_days_nonterminal = _parse_int(
        _get_raw(
            config_parser,
            env_map,
            env_key="JOBS_RETENTION_DAYS_NONTERMINAL",
            option="retention_days_nonterminal",
            default="0",
        ),
        0,
    )
    retention_days_completed = _parse_int(
        _get_raw(
            config_parser,
            env_map,
            env_key="JOBS_RETENTION_DAYS_COMPLETED",
            option="retention_days_completed",
            default="30",
        ),
        30,
    )
    retention_days_failed = _parse_int(
        _get_raw(
            config_parser,
            env_map,
            env_key="JOBS_RETENTION_DAYS_FAILED",
            option="retention_days_failed",
            default="60",
        ),
        60,
    )
    retention_days_cancelled = _parse_int(
        _get_raw(
            config_parser,
            env_map,
            env_key="JOBS_RETENTION_DAYS_CANCELLED",
            option="retention_days_cancelled",
            default="60",
        ),
        60,
    )
    retention_days_quarantined = _parse_int(
        _get_raw(
            config_parser,
            env_map,
            env_key="JOBS_RETENTION_DAYS_QUARANTINED",
            option="retention_days_quarantined",
            default="90",
        ),
        90,
    )

    return JobsConfig(
        prune_enforce=prune_enforce,
        prune_interval_sec=prune_interval_sec,
        prune_dry_run=prune_dry_run,
        prune_domain=prune_domain,
        prune_queue=prune_queue,
        prune_job_type=prune_job_type,
        retention_days_terminal=retention_days_terminal,
        retention_days_nonterminal=retention_days_nonterminal,
        retention_days_completed=retention_days_completed,
        retention_days_failed=retention_days_failed,
        retention_days_cancelled=retention_days_cancelled,
        retention_days_quarantined=retention_days_quarantined,
    )


def jobs_db_url_env() -> str | None:
    return resolve(("JOBS_DB_URL",), blank_env=True).value


def jobs_lease_max_seconds() -> int:
    """Parse the live lease cap with the same fallback for an empty value."""
    return int(resolve(("JOBS_LEASE_MAX_SECONDS",), blank_env=True).value or "3600")


def jobs_counters_enabled() -> bool:
    return is_truthy(resolve(("JOBS_COUNTERS_ENABLED",)).value)


def jobs_events_outbox_enabled() -> bool:
    return is_truthy(resolve(("JOBS_EVENTS_OUTBOX",)).value)


def jobs_payload_read_keys() -> tuple[str, str]:
    """Read both keys on demand, without keeping secrets in the settings snapshot."""
    return (
        resolve(("WORKFLOWS_ARTIFACT_ENC_KEY",), blank_env=True).value or "",
        resolve(("JOBS_CRYPTO_SECONDARY_KEY",), blank_env=True).value or "",
    )


def persona_visual_portability_worker_enabled() -> bool:
    raw = resolve(("PERSONA_VISUAL_PORTABILITY_WORKER_ENABLED",)).value
    return (raw or "").strip().lower() in {"1", "true", "yes", "on"}
