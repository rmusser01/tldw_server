"""
Audio usage quotas and tracking.

Provides per-user tiered limits for:
- daily transcription minutes
- concurrent streaming connections
- concurrent audio jobs (batch pipeline)
- per-request max file size

Backed by the AuthNZ database via DatabasePool for durable daily minute tracking.
In-process maps are used for concurrency caps (MVP, single-process safety).
"""

from __future__ import annotations

import asyncio
import configparser
import contextlib
import math
import os
import uuid
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date, datetime, timezone
from functools import lru_cache
from weakref import WeakKeyDictionary, WeakSet

from loguru import logger

from tldw_Server_API.app.core.Audio.quota_helpers import EXPECTED_DB_EXC
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, await_cancellation_safe_cleanup, get_db_pool
from tldw_Server_API.app.core.config import usage_quotas_enabled
from tldw_Server_API.app.core.exceptions import AudioQuotaStoreUnavailable
from tldw_Server_API.app.core.Usage import concurrency_quota
from tldw_Server_API.app.core.Usage.quota_resolver import user_quota

try:
    from tldw_Server_API.app.core.Metrics.metrics_manager import MetricDefinition, MetricType, get_metrics_registry
except ImportError:  # pragma: no cover
    get_metrics_registry = None  # type: ignore
    MetricDefinition = None  # type: ignore
    MetricType = None  # type: ignore

try:
    # Generic daily ledger (canonical store for daily minutes when available)
    from tldw_Server_API.app.core.DB_Management.Resource_Daily_Ledger import (
        LedgerEntry,
        ResourceDailyLedger,
    )
except ImportError:  # pragma: no cover
    ResourceDailyLedger = None  # type: ignore
    LedgerEntry = None  # type: ignore

_AUDIO_QUOTA_NONCRITICAL_EXCEPTIONS = (
    asyncio.TimeoutError,
    AssertionError,
    AttributeError,
    ConnectionError,
    FileNotFoundError,
    ImportError,
    IndexError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    UnicodeDecodeError,
    configparser.Error,
    *EXPECTED_DB_EXC,
    AudioQuotaStoreUnavailable,
)


# Default tier limits (can be extended later via configuration or DB)
TIER_LIMITS = {
    "free": {
        "daily_minutes": 30.0,
        "concurrent_streams": 1,
        "concurrent_jobs": 1,
        "max_file_size_mb": 25,
    },
    "standard": {
        "daily_minutes": 300.0,
        "concurrent_streams": 3,
        "concurrent_jobs": 3,
        "max_file_size_mb": 100,
    },
    "premium": {
        "daily_minutes": None,  # unlimited
        "concurrent_streams": 10,
        "concurrent_jobs": 10,
        "max_file_size_mb": 500,
    },
}


_audio_minutes_consume_locks: dict[int, asyncio.Lock] = {}
_audio_minutes_consume_locks_lock = asyncio.Lock()


async def _get_audio_minutes_consume_lock(user_id: int) -> asyncio.Lock:
    """Return the per-user lock used by fallback minute consumption."""
    uid = int(user_id)
    async with _audio_minutes_consume_locks_lock:
        lock = _audio_minutes_consume_locks.get(uid)
        if lock is None:
            lock = asyncio.Lock()
            _audio_minutes_consume_locks[uid] = lock
        return lock


async def _cleanup_audio_minutes_consume_lock(user_id: int, expected_lock: asyncio.Lock) -> None:
    """Remove an idle fallback minute-consume lock from the per-user lock map."""
    uid = int(user_id)
    async with _audio_minutes_consume_locks_lock:
        lock = _audio_minutes_consume_locks.get(uid)
        if lock is expected_lock and not lock.locked():
            _audio_minutes_consume_locks.pop(uid, None)


@lru_cache(maxsize=1)
def _get_stream_ttl_seconds() -> int:
    """
    Determine the TTL (in seconds) to use for Redis stream counters.

    Checks for a value in this order: the AUDIO_STREAM_TTL_SECONDS environment variable, the
    Audio-Quota stream_ttl_seconds config setting, then a hard default of 120. The resulting
    value is clamped to the inclusive range 30-3600.

    Returns:
        int: TTL in seconds (clamped to 30-3600).
    """
    # 1) Environment variable override
    val_env = os.getenv("AUDIO_STREAM_TTL_SECONDS")
    if val_env:
        try:
            v = int(val_env)
            return max(30, min(3600, v))
        except (TypeError, ValueError):
            logger.debug("Audio stream TTL: invalid AUDIO_STREAM_TTL_SECONDS")
    # 2) Config default
    try:
        from tldw_Server_API.app.core.config import load_comprehensive_config  # lazy import
        cfg = load_comprehensive_config()
        if cfg and cfg.has_section('Audio-Quota'):
            try:
                v = int(cfg.get('Audio-Quota', 'stream_ttl_seconds', fallback='120'))
            except (TypeError, ValueError, configparser.Error):
                logger.debug("Audio stream TTL: invalid config value")
                v = 120
            return max(30, min(3600, v))
    except (OSError, RuntimeError, configparser.Error, TypeError, ValueError):
        logger.debug("Audio stream TTL: failed to load config")
    # 3) Hard default
    return 120


def clear_stream_ttl_cache() -> None:
    """Clear the cached TTL value so subsequent calls re-read configuration.

    Use this after reloading application configuration or changing
    AUDIO_STREAM_TTL_SECONDS at runtime.
    """
    try:
        _get_stream_ttl_seconds.cache_clear()  # type: ignore[attr-defined]
    except _AUDIO_QUOTA_NONCRITICAL_EXCEPTIONS:
        # If decoration is missing for any reason, ignore
        pass


def _metrics_set_gauge(name: str, value: float, labels: dict[str, str]) -> None:
    """
    Register and update a gauge metric under both underscore and dot-name variants and set its value with provided labels.

    Attempts to register and set the gauge for the canonical metric name (underscores) and a backward-compatible alias (dots). Any errors during registration or setting are suppressed so the call never raises. `labels` must map label names to their string values; `value` is converted to float before setting.
    """
    try:
        if not get_metrics_registry or not MetricDefinition or not MetricType:
            return
        reg = get_metrics_registry()
        # Canonical metric name: underscores
        canonical = name
        # Backward-compat alias with dots
        alias = name.replace('_', '.') if '_' in name else name
        for metric_name in (canonical, alias):
            with contextlib.suppress(*_AUDIO_QUOTA_NONCRITICAL_EXCEPTIONS):
                reg.register_metric(
                    MetricDefinition(
                        name=metric_name,
                        type=MetricType.GAUGE,
                        description=metric_name,
                        labels=list(labels.keys()),
                    )
                )
            reg.set_gauge(metric_name, float(value), labels)
    except _AUDIO_QUOTA_NONCRITICAL_EXCEPTIONS:
        pass


def _metrics_increment(name: str, labels: dict[str, str]) -> None:
    """
    Increment a counter metric in the metrics registry for a given metric name and label set.

    Attempts to register and increment two metric name variants: the provided name and a dot-separated alias (underscores replaced with dots). If a metrics registry is unavailable or any error occurs, the function does nothing and does not raise.

    Parameters:
        name (str): Base metric name to increment (e.g., "audio_jobs_active").
        labels (Dict[str, str]): Mapping of label names to values to attach to the metric.
    """
    try:
        if not get_metrics_registry or not MetricDefinition or not MetricType:
            return
        reg = get_metrics_registry()
        canonical = name
        alias = name.replace('_', '.') if '_' in name else name
        for metric_name in (canonical, alias):
            with contextlib.suppress(*_AUDIO_QUOTA_NONCRITICAL_EXCEPTIONS):
                reg.register_metric(
                    MetricDefinition(
                        name=metric_name,
                        type=MetricType.COUNTER,
                        description=metric_name,
                        labels=list(labels.keys()),
                    )
                )
            reg.increment(metric_name, 1, labels)
    except _AUDIO_QUOTA_NONCRITICAL_EXCEPTIONS:
        pass


_schema_ready: WeakSet[DatabasePool] = WeakSet()
_schema_locks: WeakKeyDictionary[DatabasePool, asyncio.Lock] = WeakKeyDictionary()


async def _ensure_tables(pool: DatabasePool) -> None:
    """Provision each pool once, allowing another caller to retry after interruption."""
    if pool in _schema_ready:
        return
    lock = _schema_locks.setdefault(pool, asyncio.Lock())
    async with lock:
        if pool in _schema_ready:
            return
        try:
            await _create_audio_tables(pool)
        except _AUDIO_QUOTA_NONCRITICAL_EXCEPTIONS:
            logger.debug("audio_usage_daily ensure failed")
            return
        _schema_ready.add(pool)


async def _create_audio_tables(pool: DatabasePool) -> None:
    """Create the legacy usage and tier tables on their first use."""
    # Create tables separately to satisfy SQLite single-statement execution
    if pool.pool:
        if await pool.fetchval(
            "SELECT to_regclass('public.audio_usage_daily') IS NOT NULL "
            "AND to_regclass('public.audio_user_tiers') IS NOT NULL"
        ):
            return
        await pool.execute(
            """
            CREATE TABLE IF NOT EXISTS audio_usage_daily (
                user_id INTEGER NOT NULL,
                day DATE NOT NULL,
                minutes_used DOUBLE PRECISION NOT NULL DEFAULT 0,
                jobs_started INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (user_id, day)
            )
            """
        )
    else:
        await pool.execute(
            """
            CREATE TABLE IF NOT EXISTS audio_usage_daily (
                user_id INTEGER NOT NULL,
                day TEXT NOT NULL,
                minutes_used REAL NOT NULL DEFAULT 0,
                jobs_started INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (user_id, day)
            )
            """
        )
    await pool.execute(
        """
        CREATE TABLE IF NOT EXISTS audio_user_tiers (
            user_id INTEGER PRIMARY KEY,
            tier TEXT NOT NULL
        )
        """
    )


async def get_user_tier(user_id: int) -> str:
    """Return user tier string from DB if set, else 'free'."""
    try:
        pool = await get_db_pool()
        await _ensure_tables(pool)
        # Use portable fetchone helper (supports both backends)
        row = await pool.fetchone("SELECT tier FROM audio_user_tiers WHERE user_id = ?", int(user_id))
        if row and row.get("tier"):
            return str(row["tier"]).strip()
        return "free"
    except _AUDIO_QUOTA_NONCRITICAL_EXCEPTIONS:
        logger.debug("get_user_tier failed")
        return "free"


async def set_user_tier(user_id: int, tier: str) -> None:
    """Set or update a user's audio tier in the DB."""
    try:
        pool = await get_db_pool()
        await _ensure_tables(pool)
        if pool.pool:
            await pool.execute(
                "INSERT INTO audio_user_tiers (user_id, tier) VALUES ($1, $2) ON CONFLICT (user_id) DO UPDATE SET tier = EXCLUDED.tier",
                int(user_id),
                tier,
            )
        else:
            await pool.execute(
                "INSERT INTO audio_user_tiers (user_id, tier) VALUES (?, ?) ON CONFLICT(user_id) DO UPDATE SET tier=excluded.tier",
                int(user_id),
                tier,
            )
    except _AUDIO_QUOTA_NONCRITICAL_EXCEPTIONS:
        logger.debug("set_user_tier failed")
        raise


STREAMS_KEY = "limits.audio_concurrent_streams"
# The stream slot the current request task holds. can_start_stream and finish_stream
# always run in the same handler task, so a task-local binds each release to its own slot.
_stream_slot: ContextVar[concurrency_quota.ConcurrencySlot | None] = ContextVar("audio_stream_slot", default=None)


# Every audio limit when usage quotas are off: no tier applies (spec 2).
_UNLIMITED_AUDIO_LIMITS: dict[str, float | None] = {
    "daily_minutes": None,
    "monthly_minutes": None,
    "concurrent_streams": None,
    "concurrent_jobs": None,
    "max_file_size_mb": None,
}


async def get_limits_for_user(user_id: int) -> dict[str, float | None]:
    """The user's audio limits (spec 2): their limits.* values; None is unlimited."""
    limits = dict(_UNLIMITED_AUDIO_LIMITS)
    if not usage_quotas_enabled():
        return limits
    uid = int(user_id)
    limits["daily_minutes"] = await user_quota(uid, "limits.audio_daily_minutes")
    limits["monthly_minutes"] = await user_quota(uid, "limits.transcription_minutes_per_month")
    limits["concurrent_jobs"] = await user_quota(uid, "limits.audio_concurrent_jobs")
    limits["concurrent_streams"] = await user_quota(uid, STREAMS_KEY)
    return limits


async def _monthly_seconds(user_id: int) -> int:
    """Read this UTC month's charges from the ledger that admits audio usage."""
    ledger = await _require_daily_ledger()
    today = datetime.now(timezone.utc).date()
    totals = await ledger.peek_range(
        "user", str(int(user_id)), "minutes", today.replace(day=1).isoformat(), today.isoformat()
    )
    return int(totals["total"])


async def _monthly_minutes_exhausted(user_id: int, monthly_limit: float | None, minutes_requested: float) -> bool:
    """True when this request would take the user past their calendar-month (UTC) minutes."""
    if monthly_limit is None:
        return False
    try:
        used_seconds = await _monthly_seconds(user_id)
    except AudioQuotaStoreUnavailable:
        # The counter cannot be trusted until legacy charges have been imported.
        raise
    except Exception:  # noqa: BLE001 - a counter failure must not block requests (spec 2 §2)
        logger.opt(exception=True).warning(
            "Audio monthly-minutes counter failed for user_id={}; treating month as not exhausted", user_id
        )
        return False
    return used_seconds + _audio_minutes_units(minutes_requested) > _audio_minutes_units(float(monthly_limit))


async def get_daily_minutes_used(user_id: int) -> float:
    """Audio minutes used today (UTC), from the resource ledger; 0.0 if it can't be read."""
    try:
        ledger = await _require_daily_ledger()
        return float(await ledger.total_for_day("user", str(int(user_id)), "minutes")) / 60.0
    except _AUDIO_QUOTA_NONCRITICAL_EXCEPTIONS:
        logger.debug("get_daily_minutes_used failed")
        return 0.0


async def get_monthly_minutes_used(user_id: int) -> float:
    """Audio minutes used this calendar month (UTC), from the resource ledger; 0.0 if it can't be read."""
    try:
        return float(await _monthly_seconds(user_id)) / 60.0
    except _AUDIO_QUOTA_NONCRITICAL_EXCEPTIONS:
        logger.debug("get_monthly_minutes_used failed")
        return 0.0


async def monthly_minutes_exhausted(user_id: int, minutes_requested: float) -> bool:
    """True when this request would take the user past a monthly minutes limit (False when none is set or the counter fails)."""
    limits = await get_limits_for_user(user_id)
    started_seconds = max(0, math.ceil(round(float(minutes_requested) * 60.0, 9)))
    try:
        return await _monthly_minutes_exhausted(user_id, limits.get("monthly_minutes"), started_seconds / 60.0)
    except AudioQuotaStoreUnavailable:
        logger.debug("monthly_minutes_exhausted unavailable; treating month as not exhausted")
        return False


_daily_ledger: ResourceDailyLedger | None = None  # type: ignore[assignment]
_ledger_locks: WeakKeyDictionary[DatabasePool, asyncio.Lock] = WeakKeyDictionary()
_legacy_backfill_day: date | None = None
_LEGACY_BATCH_SIZE = 128


async def _get_daily_ledger() -> ResourceDailyLedger | None:
    """Publish a ledger only after its pool's current UTC day has finished migrating."""
    global _daily_ledger, _legacy_backfill_day
    if ResourceDailyLedger is None or LedgerEntry is None:
        return None
    try:
        pool = await get_db_pool()
        async with _ledger_locks.setdefault(pool, asyncio.Lock()):
            now = datetime.now(timezone.utc)
            ledger = _daily_ledger
            if ledger is None or ledger.db_pool is not pool:
                ledger = ResourceDailyLedger(db_pool=pool)
                await ledger.initialize()
            elif _legacy_backfill_day == now.date():
                return ledger
            while True:
                await _backfill_audio_usage_daily_to_ledger(ledger, now)
                finished = datetime.now(timezone.utc)
                if finished.date() == now.date():
                    _daily_ledger, _legacy_backfill_day = ledger, now.date()
                    return ledger
                now = finished
    except _AUDIO_QUOTA_NONCRITICAL_EXCEPTIONS:
        logger.debug("Audio quotas ResourceDailyLedger init or legacy migration failed")
        return None


async def _backfill_audio_usage_daily_to_ledger(ledger: ResourceDailyLedger, now: datetime) -> None:
    """Copy missing legacy charges in pages; committed operation IDs survive retries."""
    pool = ledger.db_pool
    if pool is None:
        raise RuntimeError("Audio usage ledger database is not initialized")
    day = now.date()
    if pool.pool:
        # The legacy store is optional on PostgreSQL and serving roles may lack DDL rights.
        if not await pool.fetchval("SELECT to_regclass('public.audio_usage_daily') IS NOT NULL"):
            return
    else:
        await _ensure_tables(pool)

    query = """
        SELECT a.user_id, a.minutes_used FROM public.audio_usage_daily AS a
        WHERE a.day = ? AND a.minutes_used > 0
          AND (CAST(? AS BIGINT) IS NULL OR a.user_id > ?)
          AND NOT EXISTS (
              SELECT 1 FROM public.resource_daily_ledger AS l
              WHERE l.day_utc = a.day AND l.entity_scope = 'user'
                AND l.entity_value = CAST(a.user_id AS TEXT) AND l.category = 'minutes'
                AND l.op_id = 'audio-minutes-legacy:' || CAST(a.user_id AS TEXT) || ':' || ?
          )
        ORDER BY a.user_id LIMIT ?
    """
    if not pool.pool:
        query = query.replace("public.", "")
    after = None
    while True:
        rows = await pool.fetch(
            query, day if pool.pool else day.isoformat(), after, after, day.isoformat(), _LEGACY_BATCH_SIZE
        )
        for row in rows:
            after = int(row["user_id"])
            units = _audio_minutes_units(float(row["minutes_used"]))
            if units:
                await ledger.add(
                    LedgerEntry(
                        entity_scope="user", entity_value=str(after), category="minutes", units=units,
                        op_id=f"audio-minutes-legacy:{after}:{day}", occurred_at=now,
                    )
                )
        if len(rows) < _LEGACY_BATCH_SIZE:
            return


def _audio_minutes_units(minutes: float) -> int:
    """Convert fractional minutes into the integer second units used by the ledger."""
    return int(max(0, round(float(minutes) * 60.0)))


def _audio_minutes_op_id(user_id: int, day: str, units: int, operation_id: str | None = None) -> str:
    """Return a stable caller operation id or generate a unique audio-minute id."""
    if operation_id is not None:
        op_id = str(operation_id).strip()
        if op_id:
            return op_id
    return f"audio-minutes:{int(user_id)}:{day}:{int(units)}:{uuid.uuid4().hex}"


async def _require_daily_ledger() -> ResourceDailyLedger:
    """Return the canonical daily ledger or raise when quota storage is unavailable."""
    ledger = await _get_daily_ledger()
    if ledger is None or LedgerEntry is None:
        raise AudioQuotaStoreUnavailable("audio quota daily ledger is unavailable")
    return ledger


def _build_audio_minutes_entry(user_id: int, units: int, operation_id: str | None = None) -> LedgerEntry:
    """Build a daily-ledger entry for audio minute consumption."""
    now = datetime.now(timezone.utc)
    return LedgerEntry(  # type: ignore[call-arg, return-value]
        entity_scope="user",
        entity_value=str(int(user_id)),
        category="minutes",
        units=int(units),
        op_id=_audio_minutes_op_id(user_id=int(user_id), day=now.date().isoformat(), units=int(units), operation_id=operation_id),
        occurred_at=now,
    )


async def add_daily_minutes(
    user_id: int,
    minutes: float,
    *,
    operation_id: str | None = None,
    op_id: str | None = None,
) -> None:
    units = _audio_minutes_units(minutes)
    if units <= 0:
        return

    try:
        ledger = await _get_daily_ledger()
        if ledger is not None and LedgerEntry is not None:
            entry = _build_audio_minutes_entry(
                user_id=int(user_id),
                units=units,
                operation_id=operation_id or op_id,
            )
            try:
                await ledger.add(entry)
            except _AUDIO_QUOTA_NONCRITICAL_EXCEPTIONS:
                logger.debug("Audio quotas ResourceDailyLedger add failed; shadow-only")
    except _AUDIO_QUOTA_NONCRITICAL_EXCEPTIONS:
        logger.debug("Audio quotas: ResourceDailyLedger shadow path failed; ignoring")

    # Legacy audio_usage_daily writes have been removed; usage is tracked
    # solely via ResourceDailyLedger for new events.


@dataclass
class AudioMinutesReservation:
    """Only the inserting attempt owns the right to undo its pre-charge."""

    _charge: tuple[ResourceDailyLedger, LedgerEntry, int] | None = None

    def settle(self) -> None:
        """Keep the durable admission charge without writing it a second time."""
        self._charge = None

    async def release(self) -> None:
        """Undo a failed attempt, pinned to its original UTC day and row ID."""
        if self._charge is None:
            return
        ledger, entry, entry_id = self._charge
        try:
            await await_cancellation_safe_cleanup(
                ledger.discard_unpublished(entry, day_utc=entry.occurred_at.date().isoformat(), entry_id=entry_id)
            )
        except _AUDIO_QUOTA_NONCRITICAL_EXCEPTIONS:
            logger.warning("Could not release transcription minute reservation")
            return
        self._charge = None


async def reserve_daily_minutes(
    user_id: int, minutes: float, *, operation_id: str
) -> tuple[bool, AudioMinutesReservation | None]:
    """Pre-charge HTTP work, returning a refund handle only for a new charge."""
    # The ledger stores whole seconds. A short upload still uses a second.
    units = math.ceil(round(minutes * 60.0, 9))
    allowed, _, reservation = await _reserve_audio_seconds(user_id, units, operation_id=operation_id)
    return allowed, reservation


async def _reserve_audio_seconds(
    user_id: int, units: int, *, operation_id: str
) -> tuple[bool, float | None, AudioMinutesReservation | None]:
    """Refund an upload or stream frame cancelled while admission is pending."""
    reservation = AudioMinutesReservation()
    try:
        # Cancellation can race a committed insertion. Finish publishing its
        # row ID into the handle before unwinding the request.
        allowed, remaining = await await_cancellation_safe_cleanup(
            consume_daily_minutes(user_id, units / 60.0, operation_id=operation_id, reservation=reservation)
        )
    except asyncio.CancelledError:
        await reservation.release()
        raise
    return allowed, remaining, reservation if reservation._charge is not None else None


class StreamMinuteMeter:
    """Charge each started second once across sequential frames of one connection."""

    def __init__(self, user_id: int) -> None:
        self.user_id = user_id
        self.stream_id = uuid.uuid4().hex
        self.sequence = 0
        self.day: date | None = None
        self.credit_seconds = 0.0

    async def consume(self, seconds: float) -> tuple[bool, float | None]:
        """Allocate a server-owned operation ID and carry unused fractions forward."""
        today = datetime.now(timezone.utc).date()
        if self.day != today:
            self.day = today
            self.credit_seconds = 0.0
        self.sequence += 1
        # Round away floating point noise at whole-second boundaries.
        needed = round(float(seconds) - self.credit_seconds, 9)
        units = max(0, math.ceil(needed))
        if not units:
            self.credit_seconds = -needed
            return True, None
        # Bounded fail-open consumes the frame too, so a DB outage must
        # not let a later frame reuse the preceding fraction.
        self.credit_seconds = 0.0
        allowed, remaining, reservation = await _reserve_audio_seconds(
            self.user_id, units, operation_id=f"audio-frame:{self.stream_id}:{self.sequence}"
        )
        if allowed:
            if reservation is not None:
                reservation.settle()
            self.credit_seconds = units - needed
        return allowed, remaining


async def consume_daily_minutes(
    user_id: int,
    minutes_requested: float,
    *,
    operation_id: str | None = None,
    op_id: str | None = None,
    reservation: AudioMinutesReservation | None = None,
) -> tuple[bool, float | None]:
    """
    Atomically enforce and record audio daily-minute usage.

    Returns ``(allowed, remaining_after)``. ``remaining_after`` is ``None`` for
    unlimited tiers or a no-op request whose remaining quota cannot be computed.
    If the canonical ledger is unavailable for a positive consume, raises
    ``AudioQuotaStoreUnavailable`` so API layers can use bounded fail-open.
    """
    units = _audio_minutes_units(minutes_requested)
    if units <= 0:
        limits = await get_limits_for_user(user_id)
        limit = limits.get("daily_minutes")
        if limit is None:
            return True, None
        remaining = await _ledger_remaining_minutes(user_id=int(user_id), daily_limit_minutes=float(limit))
        if remaining is None:
            return True, None
        return True, remaining

    limits = await get_limits_for_user(user_id)
    limit = limits.get("daily_minutes")
    monthly_exhausted = await _monthly_minutes_exhausted(user_id, limits.get("monthly_minutes"), minutes_requested)
    if monthly_exhausted and not (operation_id or op_id):
        _metrics_increment("audio_quota_violations_total", {"type": "monthly_minutes"})
        return False, 0.0
    ledger = await _require_daily_ledger()
    entry = _build_audio_minutes_entry(user_id=int(user_id), units=units, operation_id=operation_id or op_id)
    cap_units = _audio_minutes_units(float(limit)) if limit is not None else None

    # A zero cap admits an existing operation but never a new charge.
    effective_cap = 0 if monthly_exhausted else cap_units
    try:
        if effective_cap is None:
            if reservation is None:
                await ledger.add(entry)
            else:
                entry_id = await ledger.add_with_id(entry)
                if entry_id is not None:
                    reservation._charge = (ledger, entry, entry_id)
            return True, None

        # HTTP reservations and metered frames must take the same DB lock.
        consume = getattr(ledger, "consume_if_within_cap", None)
        if callable(consume):
            result = await consume(entry, daily_cap=effective_cap)
            if not result.allowed:
                period = "monthly_minutes" if monthly_exhausted else "daily_minutes"
                _metrics_increment("audio_quota_violations_total", {"type": period})
                if monthly_exhausted:
                    return False, 0.0
            if reservation is not None and result.entry_id is not None:
                reservation._charge = (ledger, entry, result.entry_id)
            remaining = None if cap_units is None else max(0, cap_units - result.used) / 60.0
            return result.allowed, remaining

        # Compatibility path for lightweight counters without the atomic API.
        if monthly_exhausted:
            return False, 0.0
        consume_lock = await _get_audio_minutes_consume_lock(int(user_id))
        try:
            async with consume_lock:
                remaining_units = await ledger.remaining_for_day(
                    entity_scope="user",
                    entity_value=str(int(user_id)),
                    category="minutes",
                    daily_cap=effective_cap,
                )
                if units > remaining_units:
                    _metrics_increment("audio_quota_violations_total", {"type": "daily_minutes"})
                    return False, float(max(0, int(remaining_units))) / 60.0
                await ledger.add(entry)
                return True, float(max(0, int(remaining_units) - units)) / 60.0
        finally:
            await _cleanup_audio_minutes_consume_lock(int(user_id), consume_lock)
    except _AUDIO_QUOTA_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug("Audio quotas consume failed")
        raise AudioQuotaStoreUnavailable("audio quota daily ledger consume failed") from exc


async def consume_daily_minutes_if_allowed(
    user_id: int,
    minutes: float,
    *,
    op_id: str | None = None,
    operation_id: str | None = None,
) -> tuple[bool, float | None]:
    """Backward-compatible alias for atomic daily-minute consumption."""
    return await consume_daily_minutes(
        user_id=user_id,
        minutes_requested=minutes,
        operation_id=operation_id or op_id,
    )


async def _ledger_remaining_minutes(user_id: int, daily_limit_minutes: float) -> float | None:
    """
    Compute remaining minutes using the ResourceDailyLedger when available.

    Returns None when the ledger is unavailable; otherwise returns remaining
    minutes (float) based on a per-day cap (converted to seconds internally).
    """
    ledger = await _get_daily_ledger()
    if ledger is None:
        return None
    try:
        cap_units = int(max(0, round(daily_limit_minutes * 60.0)))
        remaining_units = await ledger.remaining_for_day(
            entity_scope="user",
            entity_value=str(int(user_id)),
            category="minutes",
            daily_cap=cap_units,
        )
        return float(remaining_units) / 60.0
    except _AUDIO_QUOTA_NONCRITICAL_EXCEPTIONS:
        logger.debug("Audio quotas ledger remaining check failed; fallback to legacy")
        return None


async def increment_jobs_started(user_id: int) -> None:
    pool = await get_db_pool()
    await _ensure_tables(pool)
    day = datetime.now(timezone.utc).date()
    try:
        if pool.pool:
            await pool.execute(
                """
                INSERT INTO audio_usage_daily (user_id, day, minutes_used, jobs_started)
                VALUES ($1, $2, 0, 1)
                ON CONFLICT (user_id, day) DO UPDATE SET jobs_started = audio_usage_daily.jobs_started + 1
                """,
                user_id,
                day,
            )
        else:
            await pool.execute(
                """
                INSERT INTO audio_usage_daily (user_id, day, minutes_used, jobs_started)
                VALUES (?, ?, 0, 1)
                ON CONFLICT(user_id, day) DO UPDATE SET jobs_started = jobs_started + 1
                """,
                user_id,
                day.isoformat(),
            )
    except _AUDIO_QUOTA_NONCRITICAL_EXCEPTIONS:
        logger.debug("increment_jobs_started failed")


async def can_start_job(user_id: int) -> tuple[bool, str]:
    """Always admits: queued audio jobs are limited by ``limits.audio_concurrent_jobs`` in the workers."""
    return True, "OK"


async def finish_job(user_id: int) -> None:
    """No-op hook: queued audio jobs are counted by the workers, not here."""
    return None


async def can_start_stream(user_id: int) -> tuple[bool, str]:
    """Hold one of the user's audio stream slots (``limits.audio_concurrent_streams``) for this task."""
    try:
        slot = await concurrency_quota.acquire_slot(user_id, STREAMS_KEY, "streams")
    except concurrency_quota.ConcurrencyQuotaExceeded as exc:
        _metrics_increment("audio_quota_violations_total", {"type": "concurrent_streams"})
        return False, f"Concurrent streams limit reached ({exc.limit})"
    _stream_slot.set(slot)
    return True, "OK"


async def finish_stream(user_id: int) -> None:
    """Give back the stream slot this task took in ``can_start_stream``; a no-op when it holds none."""
    slot = _stream_slot.get()
    _stream_slot.set(None)
    if slot is not None:
        await slot.release()


async def check_daily_minutes_allow(user_id: int, minutes_requested: float) -> tuple[bool, float | None]:
    """
    Check whether the requested daily transcription minutes can be consumed and report the remaining minutes.

    Parameters:
        user_id (int): ID of the user whose quota is being checked.
        minutes_requested (float): Minutes requested to consume from today's quota.

    Returns:
        Tuple[bool, Optional[float]]:
            allowed: `True` if the requested minutes can be consumed, `False` otherwise.
            remaining_after: Remaining minutes for the current UTC day after the request, or `None` if the user's daily limit is unlimited.

    Notes:
        When the request is denied due to insufficient remaining minutes, a quota violation metric is recorded.
    """
    limits = await get_limits_for_user(user_id)
    if await _monthly_minutes_exhausted(user_id, limits.get("monthly_minutes"), minutes_requested):
        _metrics_increment("audio_quota_violations_total", {"type": "monthly_minutes"})
        return False, 0.0
    limit = limits.get("daily_minutes")
    if limit is None:
        return True, None

    # Enforce new usage against the shared ResourceDailyLedger. Legacy
    # audio_usage_daily rows are backfilled into the ledger during
    # initialization and are not a safe fallback after new writes moved to the
    # ledger-only path.
    ledger_remaining = await _ledger_remaining_minutes(user_id=int(user_id), daily_limit_minutes=float(limit))
    if ledger_remaining is not None:
        if minutes_requested > ledger_remaining:
            _metrics_increment("audio_quota_violations_total", {"type": "daily_minutes"})
            return False, max(0.0, ledger_remaining)
        return True, ledger_remaining - minutes_requested

    raise AudioQuotaStoreUnavailable("audio quota daily ledger is unavailable")


def bytes_to_seconds(byte_count: int, sample_rate: int) -> float:
    # Float32 mono: 4 bytes per sample
    """
    Convert a byte count of Float32 mono audio into playback duration in seconds.

    Treats audio as mono Float32 (4 bytes per sample). Negative byte counts are treated as zero. If `sample_rate` is zero or otherwise falsy, a default sample rate of 16000 Hz is used.

    Parameters:
        byte_count (int): Number of bytes of audio data.
        sample_rate (int): Samples per second for the audio; if falsy, 16000 is used.

    Returns:
        float: Duration in seconds represented by the given byte count.
    """
    samples = max(0, int(byte_count // 4))
    return float(samples) / float(sample_rate or 16000)


async def heartbeat_stream(user_id: int) -> None:
    """No-op hook: a held stream slot renews its own lease (ConcurrencySlot)."""
    return None


def _get_job_ttl_seconds() -> int:
    """Determine TTL for RG job leases; defaults to 600 seconds."""
    val_env = os.getenv("AUDIO_JOB_TTL_SECONDS")
    if val_env:
        try:
            v = int(val_env)
            return max(30, min(3600, v))
        except (TypeError, ValueError):
            logger.debug("Audio job TTL: invalid AUDIO_JOB_TTL_SECONDS")
    try:
        from tldw_Server_API.app.core.config import load_comprehensive_config  # lazy import

        cfg = load_comprehensive_config()
        if cfg and cfg.has_section("Audio-Quota"):
            try:
                v = int(cfg.get("Audio-Quota", "job_ttl_seconds", fallback="600"))
            except (TypeError, ValueError, configparser.Error):
                logger.debug("Audio job TTL: invalid config value")
                v = 600
            return max(30, min(3600, v))
    except (OSError, RuntimeError, configparser.Error, TypeError, ValueError):
        logger.debug("Audio job TTL: failed to load config")
    return 600


def get_job_heartbeat_interval_seconds() -> int:
    """Return a safe heartbeat interval derived from the job TTL."""
    ttl = _get_job_ttl_seconds()
    if ttl <= 10:
        return ttl
    # Refresh roughly twice per TTL window while avoiding overly chatty loops.
    return max(10, ttl // 2)


async def heartbeat_jobs(user_id: int) -> None:
    """No-op hook: a held job slot renews its own lease (ConcurrencySlot)."""
    return None


_tier_overrides_deprecation_warned = False


def _apply_tier_overrides_from_config(base: dict[str, dict[str, float | None]]) -> dict[str, dict[str, float | None]]:
    """
    Merge a base per-tier limits mapping with overrides from the environment and configuration.

    Checks the AUDIO_TIER_LIMITS_JSON environment variable (JSON object mapping tier names to partial
    limit objects) first, then the application's [Audio-Quota] config section. Keys recognized per tier
    are: `daily_minutes`, `concurrent_streams`, `concurrent_jobs`, and `max_file_size_mb`. Only tiers
    present in the base mapping are updated; other entries in the environment JSON are ignored.

    Environment JSON takes precedence over config file values. For `daily_minutes`, the string values
    "none", "unlimited", or "-1" in the config are treated as `None` (unlimited).

    Parameters:
        base (Dict[str, Dict[str, Optional[float]]]): Original tier limits mapping to copy and merge into.

    Returns:
        Dict[str, Dict[str, Optional[float]]]: A new mapping with overrides applied.
    """
    merged = {k: v.copy() for k, v in base.items()}
    # Env JSON has priority
    import json as _json
    try:
        j = os.getenv("AUDIO_TIER_LIMITS_JSON")
        if j:
            data = _json.loads(j)
            if isinstance(data, dict):
                for tier, vals in data.items():
                    if tier in merged and isinstance(vals, dict):
                        merged[tier].update(vals)
    except _AUDIO_QUOTA_NONCRITICAL_EXCEPTIONS:
        logger.debug("AUDIO_TIER_LIMITS_JSON parse failed")
    # Config file overrides
    try:
        from tldw_Server_API.app.core.config import load_comprehensive_config
        cfg = load_comprehensive_config()
        if cfg and cfg.has_section('Audio-Quota'):
            for tier in ("free", "standard", "premium"):
                for key in ("daily_minutes", "concurrent_streams", "concurrent_jobs", "max_file_size_mb"):
                    opt = f"{tier}_{key}"
                    if cfg.has_option('Audio-Quota', opt):
                        val = cfg.get('Audio-Quota', opt)
                        # Coerce None for 'unlimited'
                        if str(val).strip().lower() in {"none", "unlimited", "-1"} and key == "daily_minutes":
                            merged[tier][key] = None
                        else:
                            try:
                                merged[tier][key] = float(val) if key == "daily_minutes" else int(val)
                            except (TypeError, ValueError):
                                logger.debug("Audio-Quota override parse failed")
    except _AUDIO_QUOTA_NONCRITICAL_EXCEPTIONS:
        logger.debug("Audio-Quota config overrides failed")

    global _tier_overrides_deprecation_warned
    if not _tier_overrides_deprecation_warned and merged != base:
        _tier_overrides_deprecation_warned = True
        logger.warning(
            "AUDIO_TIER_LIMITS_JSON / [Audio-Quota] {tier}_* no longer set limits; "
            "use the limits.audio_* UserProfiles values (spec 2)"
        )
    return merged


# Apply overrides on import
TIER_LIMITS = _apply_tier_overrides_from_config(TIER_LIMITS)
