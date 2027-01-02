"""
Per-user rate limiting for Evaluations module.

**Phase 2 Deprecation Notice**:
- When ``RG_ENABLED=true``, evaluations/minute and evaluations/tokens daily
  caps are enforced by the ResourceGovernor via ``_maybe_enforce_with_rg_evaluations``.
- Evaluation cost caps were removed; LLM spend is capped by the general
  ``limits.llm_cost_per_day_usd`` / ``limits.llm_cost_per_month_usd`` quotas,
  which apply only with ``USAGE_QUOTAS_ENABLED`` on (see Docs/Operations/Usage_Quotas.md).
- When RG is disabled or unavailable, the per-minute checks are skipped
  (fail-open with deprecation warning). The per-user daily evaluations/tokens
  quotas (``limits.evaluations_per_day``, ``limits.evaluation_tokens_per_day``)
  are still enforced locally by ``_reserve_request_usage``.
- CUSTOM tier bypasses RG with a deprecation warning.
- This shim will be removed in a future release.
"""

import asyncio
import contextlib
import json
import os
import sqlite3
import threading
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from functools import partial
from typing import Any, Optional

from loguru import logger

from tldw_Server_API.app.core.AuthNZ.exceptions import DatabaseError as AuthDatabaseError
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.sqlite_policy import configure_sqlite_connection
from tldw_Server_API.app.core.Evaluations.config_manager import (
    get_rate_limit_config,
)
from tldw_Server_API.app.core.Evaluations.identity import canonical_evaluations_user_scope
from tldw_Server_API.app.core.testing import is_test_mode
from tldw_Server_API.app.core.Usage.quota_checks import as_quota_user_id
from tldw_Server_API.app.core.Usage.quota_resolver import user_quota

# Narrowed exception tuple for BLE001 fixes
_USER_RATE_LIMIT_NONCRITICAL_EXCEPTIONS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    RuntimeError,
    AttributeError,
    ConnectionError,
    TimeoutError,
    asyncio.TimeoutError,
    sqlite3.Error,
    json.JSONDecodeError,
)

_LEDGER_ERRORS = _USER_RATE_LIMIT_NONCRITICAL_EXCEPTIONS + (AuthDatabaseError,)

# Optional Resource Governor integration (gated by global RG_ENABLED/config)
try:  # pragma: no cover - RG is optional
    from tldw_Server_API.app.core.config import rg_enabled  # type: ignore
    from tldw_Server_API.app.core.Resource_Governance import (  # type: ignore
        MemoryResourceGovernor,
        RedisResourceGovernor,
        RGRequest,
    )
    from tldw_Server_API.app.core.Resource_Governance.policy_loader import (  # type: ignore
        PolicyLoader,
        PolicyReloadConfig,
        default_policy_loader,
    )
except _USER_RATE_LIMIT_NONCRITICAL_EXCEPTIONS:  # pragma: no cover - safe fallback when RG not installed
    MemoryResourceGovernor = None  # type: ignore
    RedisResourceGovernor = None  # type: ignore
    RGRequest = None  # type: ignore
    PolicyLoader = None  # type: ignore
    PolicyReloadConfig = None  # type: ignore
    default_policy_loader = None  # type: ignore
    rg_enabled = None  # type: ignore

# Optional generic daily ledger integration (v1.1 shadow + enforcement)
try:  # pragma: no cover - ledger is optional during upgrades/tests
    from tldw_Server_API.app.core.DB_Management.Resource_Daily_Ledger import (  # type: ignore
        ResourceDailyLedger,
    )
except _USER_RATE_LIMIT_NONCRITICAL_EXCEPTIONS:  # pragma: no cover - safe fallback
    ResourceDailyLedger = None  # type: ignore

# Import connection pool
# from tldw_Server_API.app.core.Evaluations.connection_pool import get_connection  # unused

_EVALS_DEPRECATION_WARNED = False


def _emit_evals_legacy_deprecation(context: str) -> None:
    global _EVALS_DEPRECATION_WARNED
    if _EVALS_DEPRECATION_WARNED:
        return
    _EVALS_DEPRECATION_WARNED = True
    msg = (
        "Evaluations legacy rate limiter is deprecated (Phase 2). "
        f"Context: {context}. Enable RG_ENABLED=true for enforcement. "
        "This shim will be removed in a future release."
    )
    warnings.warn(msg, DeprecationWarning, stacklevel=3)
    logger.warning(msg)


class UserTier(Enum):
    """User subscription tiers."""
    FREE = "free"
    BASIC = "basic"
    PREMIUM = "premium"
    ENTERPRISE = "enterprise"
    CUSTOM = "custom"


@dataclass
class RateLimitConfig:
    """Rate limit configuration for a user tier."""
    tier: UserTier
    evaluations_per_minute: int
    batch_evaluations_per_minute: int
    evaluations_per_day: int
    total_tokens_per_day: int
    burst_size: int

    @classmethod
    def for_tier(cls, tier: UserTier) -> "RateLimitConfig":
        """Get configuration for a tier from external config."""
        # Try to get configuration from external config first
        tier_config = get_rate_limit_config(tier.value)

        if tier_config:
            return cls(
                tier=tier,
                evaluations_per_minute=tier_config.evaluations_per_minute,
                batch_evaluations_per_minute=tier_config.batch_evaluations_per_minute,
                evaluations_per_day=tier_config.evaluations_per_day,
                total_tokens_per_day=tier_config.total_tokens_per_day,
                burst_size=tier_config.burst_size,
            )

        # Fallback to hardcoded defaults if external config not available
        fallback_configs = {
            UserTier.FREE: cls(
                tier=UserTier.FREE,
                evaluations_per_minute=10,
                batch_evaluations_per_minute=2,
                evaluations_per_day=100,
                total_tokens_per_day=100_000,
                burst_size=5,
            ),
            UserTier.BASIC: cls(
                tier=UserTier.BASIC,
                evaluations_per_minute=30,
                batch_evaluations_per_minute=5,
                evaluations_per_day=1000,
                total_tokens_per_day=1_000_000,
                burst_size=10,
            ),
            UserTier.PREMIUM: cls(
                tier=UserTier.PREMIUM,
                evaluations_per_minute=100,
                batch_evaluations_per_minute=20,
                evaluations_per_day=10000,
                total_tokens_per_day=10_000_000,
                burst_size=25,
            ),
            UserTier.ENTERPRISE: cls(
                tier=UserTier.ENTERPRISE,
                evaluations_per_minute=500,
                batch_evaluations_per_minute=100,
                evaluations_per_day=100000,
                total_tokens_per_day=100_000_000,
                burst_size=100,
            ),
            UserTier.CUSTOM: cls(
                tier=UserTier.CUSTOM,
                evaluations_per_minute=10,
                batch_evaluations_per_minute=2,
                evaluations_per_day=100,
                total_tokens_per_day=100_000,
                burst_size=5,
            )
        }

        logger.warning(f"Using fallback configuration for tier {tier.value}")
        return fallback_configs.get(tier, fallback_configs[UserTier.FREE])


# Evaluations SQLite connections wait this long for a lock before failing.
_SQLITE_BUSY_TIMEOUT_MS = 10_000


class UserRateLimiter:
    """Per-user rate limiter with tier-based limits."""

    def __init__(self, db_path: Optional[str] = None):
        """
        Initialize user rate limiter.

        Args:
            db_path: Path to rate limiting database
        """
        if db_path is None:
            # Default to canonical per-user evaluations DB (single-user ID in legacy contexts)
            db_path = DatabasePaths.get_evaluations_db_path(DatabasePaths.get_single_user_id())

        self.db_path = str(db_path)
        self._init_database()

        # In-memory cache for rate limit data (with TTL)
        self._cache: dict[str, dict[str, tuple[RateLimitConfig, float]]] = {}
        self._cache_ttl = 60  # seconds

    def _connect(
        self,
        *,
        detect_types: int = 0,
        timeout: float | None = None,
    ) -> sqlite3.Connection:
        """Open a policy-configured connection to the evaluations database.

        Applies the shared pragma policy (WAL, ``synchronous=NORMAL``, a busy
        timeout). Without a busy timeout SQLite fails a contended statement
        immediately with "database is locked" rather than waiting, so these
        connections must never be opened raw.
        """
        kwargs: dict[str, Any] = {"check_same_thread": False}
        if detect_types:
            kwargs["detect_types"] = detect_types
        if timeout is not None:
            kwargs["timeout"] = timeout
        conn = sqlite3.connect(self.db_path, **kwargs)
        configure_sqlite_connection(conn, busy_timeout_ms=_SQLITE_BUSY_TIMEOUT_MS)
        return conn

    async def _run_db(
        self,
        work: Callable[[sqlite3.Connection], Any],
        *,
        detect_types: int = 0,
        timeout: float | None = None,
    ) -> Any:
        """Run a synchronous database callable off the event loop.

        These methods are awaited on the request path. Now that connections wait
        on locks instead of failing fast, running them inline would stall every
        other request in the worker for the duration of the wait.

        ``work`` receives an open connection; the surrounding context manager
        commits on success and rolls back on error, matching the previous
        ``with sqlite3.connect(...)`` semantics, and the connection is always
        closed.
        """

        def _invoke() -> Any:
            """Open a configured connection, run the callable, always close."""
            conn = self._connect(detect_types=detect_types, timeout=timeout)
            try:
                with conn:
                    return work(conn)
            finally:
                conn.close()

        return await asyncio.to_thread(_invoke)

    def _init_database(self):
        """Initialize rate limiting tables."""
        # Register explicit adapters to avoid deprecated defaults on Python 3.12+
        with contextlib.suppress(*_USER_RATE_LIMIT_NONCRITICAL_EXCEPTIONS):
            sqlite3.register_adapter(datetime, lambda d: d.isoformat(sep=" "))
        conn = self._connect(detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES)
        with contextlib.closing(conn), conn:
            # User rate limits table (created in migration)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS user_rate_limits (
                    user_id TEXT PRIMARY KEY,
                    tier TEXT NOT NULL DEFAULT 'free',
                    evaluations_per_minute INTEGER DEFAULT 10,
                    batch_evaluations_per_minute INTEGER DEFAULT 2,
                    evaluations_per_day INTEGER DEFAULT 100,
                    total_tokens_per_day INTEGER DEFAULT 100000,
                    burst_size INTEGER DEFAULT 5,
                    max_cost_per_day REAL DEFAULT 10.0,
                    max_cost_per_month REAL DEFAULT 100.0,
                    custom_limits TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    expires_at TEXT,
                    notes TEXT
                )
            """)

            # Rate limit tracking table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS rate_limit_tracking (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    tokens_used INTEGER DEFAULT 0,
                    settled_actual_tokens INTEGER,
                    cost REAL DEFAULT 0.0
                )
            """)

            # Create indexes separately
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tracking_user ON rate_limit_tracking(user_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tracking_time ON rate_limit_tracking(timestamp)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tracking_endpoint ON rate_limit_tracking(endpoint)")

            # Daily usage summary
            conn.execute("""
                CREATE TABLE IF NOT EXISTS daily_usage (
                    user_id TEXT NOT NULL,
                    date TEXT NOT NULL,
                    total_evaluations INTEGER DEFAULT 0,
                    total_tokens INTEGER DEFAULT 0,
                    total_cost REAL DEFAULT 0.0,
                    PRIMARY KEY (user_id, date)
                )
            """)

            # A committed local write remains discoverable until its exact revision is mirrored.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS evaluation_ledger_pending (
                    user_id TEXT NOT NULL, date TEXT NOT NULL, revision INTEGER NOT NULL,
                    PRIMARY KEY (user_id, date)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS evaluation_ledger_history (
                    user_id TEXT PRIMARY KEY, through_day TEXT
                )
            """)
            # Old and current writers both insert their tracking row before updating
            # daily_usage in the same transaction. Capture either writer at the source.
            mark_daily_pending = """
                ON daily_usage BEGIN
                    INSERT INTO evaluation_ledger_pending (user_id, date, revision)
                    VALUES (NEW.user_id, NEW.date, (SELECT COALESCE(MAX(id), 0) FROM rate_limit_tracking))
                    ON CONFLICT (user_id, date) DO UPDATE SET revision = excluded.revision;
                END
            """
            conn.execute("CREATE TRIGGER IF NOT EXISTS evaluation_ledger_daily_insert AFTER INSERT " + mark_daily_pending)
            conn.execute(
                "CREATE TRIGGER IF NOT EXISTS evaluation_ledger_daily_update AFTER UPDATE OF total_evaluations, total_tokens "
                + mark_daily_pending
            )
            if not self._has_settlement_column(conn):
                # Another provisioning step can already hold this transaction's writer lock.
                if not conn.in_transaction:
                    conn.execute("BEGIN IMMEDIATE")
                if not self._has_settlement_column(conn):
                    conn.execute("ALTER TABLE rate_limit_tracking ADD COLUMN settled_actual_tokens INTEGER")
            conn.commit()

    @staticmethod
    def _has_settlement_column(conn: sqlite3.Connection) -> bool:
        return any(row[1] == "settled_actual_tokens" for row in conn.execute("PRAGMA table_info(rate_limit_tracking)"))

    async def check_rate_limit(
        self,
        user_id: str,
        endpoint: str,
        is_batch: bool = False,
        tokens_requested: int = 0,
        evaluations_requested: int = 1,
    ) -> tuple[bool, dict[str, Any]]:
        """
        Check if user can make request based on their tier limits.

        Args:
            user_id: User identifier
            endpoint: API endpoint being accessed
            is_batch: Whether this is a batch evaluation
            tokens_requested: Estimated tokens for request
            evaluations_requested: How many evaluation units this call represents
                against the daily evaluations cap (e.g. item count for a batch)

        Returns:
            Tuple of (is_allowed, metadata)
            - is_allowed: Whether request is allowed
            - metadata: Rate limit information and headers
        """
        config = await self._get_user_config(user_id)

        quota_uid = as_quota_user_id(user_id)
        daily_caps = {
            "max_evaluations_per_day": await user_quota(quota_uid, "limits.evaluations_per_day"),
            "max_tokens_per_day": await user_quota(quota_uid, "limits.evaluation_tokens_per_day"),
        }

        if _rg_evaluations_enabled() and config.tier != UserTier.CUSTOM:
            policy_id = _policy_id_for_config(config, is_batch=is_batch)
            rg_decision = await _maybe_enforce_with_rg_evaluations(
                user_id=user_id,
                endpoint=endpoint,
                is_batch=is_batch,
                tokens_requested=tokens_requested,
                policy_id=policy_id,
            )
            if rg_decision is not None:
                if not rg_decision["allowed"]:
                    await self._flush_daily_usage(user_id)
                    retry_after = rg_decision.get("retry_after") or 1
                    return False, {
                        "error": "Rate limit exceeded (ResourceGovernor)",
                        "policy_id": rg_decision.get("policy_id", policy_id),
                        "retry_after": retry_after,
                        "rate_limit_source": "resource_governor",
                    }

                metadata: dict[str, Any] = {
                    "policy_id": rg_decision.get("policy_id", policy_id),
                    "rate_limit_source": "resource_governor",
                }
            else:
                _log_rg_evals_fallback("rg_decision_unavailable")
                _emit_evals_legacy_deprecation("rg_decision_unavailable")
                metadata = {
                    "rate_limit_source": "legacy_local",
                    "fallback_reason": "rg_decision_unavailable",
                    "tier": config.tier.value,
                }
        else:
            _emit_evals_legacy_deprecation("rg_disabled_or_custom_tier")
            metadata = {"rate_limit_source": "legacy_local", "tier": config.tier.value}

        # Every path still reserves its daily evaluation and token units locally.
        usage_ok, usage_meta = await self._reserve_request_usage(
            user_id,
            endpoint,
            tokens_requested,
            **daily_caps,
            evaluations_requested=evaluations_requested,
        )
        if not usage_ok:
            return False, usage_meta
        return True, {**metadata, **usage_meta}

    @staticmethod
    def _store_user_config(
        conn: sqlite3.Connection,
        user_id: str,
        tier: UserTier,
        config: RateLimitConfig,
        expires_at: datetime | None = None,
    ) -> None:
        """Store all effective tier limits together, preserving unrelated legacy columns."""
        conn.execute(
            """
            INSERT INTO user_rate_limits (
                user_id, tier, evaluations_per_minute, batch_evaluations_per_minute,
                evaluations_per_day, total_tokens_per_day, burst_size, expires_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                tier = excluded.tier, evaluations_per_minute = excluded.evaluations_per_minute,
                batch_evaluations_per_minute = excluded.batch_evaluations_per_minute,
                evaluations_per_day = excluded.evaluations_per_day,
                total_tokens_per_day = excluded.total_tokens_per_day, burst_size = excluded.burst_size,
                expires_at = excluded.expires_at, updated_at = CURRENT_TIMESTAMP
            """,
            (
                user_id,
                tier.value,
                config.evaluations_per_minute,
                config.batch_evaluations_per_minute,
                config.evaluations_per_day,
                config.total_tokens_per_day,
                config.burst_size,
                expires_at,
            ),
        )

    async def _get_user_config(self, user_id: str, *, provision: bool = True) -> RateLimitConfig:
        """Read the persisted entitlement and keep its cache lifetime within the grant."""
        def read_active(conn: sqlite3.Connection) -> tuple[RateLimitConfig, float | None] | None:
            row = conn.execute(
                """
                SELECT tier, evaluations_per_minute, batch_evaluations_per_minute,
                       evaluations_per_day, total_tokens_per_day, burst_size, expires_at
                FROM user_rate_limits WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()
            if row is None:
                return None
            expires_at = None
            if row[6]:
                try:
                    expiry = datetime.fromisoformat(row[6])
                    if expiry.tzinfo is None:
                        expiry = expiry.replace(tzinfo=timezone.utc)
                    expires_at = expiry.timestamp()
                except (ValueError, TypeError, OverflowError, OSError):
                    pass  # Historical malformed timestamps have no enforceable expiry.
            if expires_at is not None and expires_at <= time.time():
                return None
            return RateLimitConfig(UserTier(row[0]), *row[1:6]), expires_at

        if not provision:
            # Inspection must neither enroll the owner nor cache a default that skips later provisioning.
            active = await self._run_db(read_active)
            return active[0] if active is not None else RateLimitConfig.for_tier(UserTier.FREE)

        # An upgrade detaches this slot, including any reads still in flight.
        slot = self._cache.setdefault(str(user_id), {})
        cached = slot.get("entitlement")
        if cached is not None and time.time() < cached[1]:
            return cached[0]

        def load(conn: sqlite3.Connection) -> tuple[RateLimitConfig, float | None]:
            active = read_active(conn)
            if active is not None:
                return active

            # Recheck while holding the write lock: a renewal can commit after
            # our initial read. Active entitlements need only a normal SELECT.
            conn.execute("BEGIN IMMEDIATE")
            active = read_active(conn)
            if active is not None:
                return active
            config = RateLimitConfig.for_tier(UserTier.FREE)
            self._store_user_config(conn, user_id, UserTier.FREE, config)
            return config, None

        config, expires_at = await self._run_db(load)
        valid_until = time.time() + self._cache_ttl
        if expires_at is not None:
            valid_until = min(valid_until, expires_at)
        slot["entitlement"] = (config, valid_until)
        return config

    @staticmethod
    def _pending_daily_usage(conn: sqlite3.Connection, user_id: str) -> list[tuple[str, int, int, int]]:
        """Discover up to eight retained days per request, starting with today's cap."""
        progress_sql = "SELECT through_day FROM evaluation_ledger_history WHERE user_id = ?"
        progress = conn.execute(progress_sql, (user_id,)).fetchone()
        if progress is None or progress[0] is not None:
            # Recheck after acquiring the writer lock: two first readers can arrive together.
            conn.execute("BEGIN IMMEDIATE")
            progress = conn.execute(progress_sql, (user_id,)).fetchone()
            if progress is None or progress[0] is not None:
                through = progress[0] if progress else datetime.max.date().isoformat()
                days = conn.execute("""
                    SELECT date FROM daily_usage WHERE user_id = ? AND date <= ?
                    ORDER BY date DESC LIMIT 9
                """, (user_id, through)).fetchall()
                conn.executemany("""
                    INSERT INTO evaluation_ledger_pending (user_id, date, revision) VALUES (?, ?, 0)
                    ON CONFLICT (user_id, date) DO NOTHING
                """, ((user_id, day) for (day,) in days[:8]))
                cursor = days[8][0] if len(days) > 8 else None
                conn.execute("""
                    INSERT INTO evaluation_ledger_history (user_id, through_day) VALUES (?, ?)
                    ON CONFLICT (user_id) DO UPDATE SET through_day = excluded.through_day
                """, (user_id, cursor))
        return conn.execute("""
            SELECT p.date, p.revision, d.total_evaluations, d.total_tokens
            FROM evaluation_ledger_pending p
            JOIN daily_usage d ON d.user_id = p.user_id AND d.date = p.date
            WHERE p.user_id = ? ORDER BY p.date DESC LIMIT 8
        """, (user_id,)).fetchall()

    async def _flush_daily_usage(self, user_id: str) -> None:
        """Publish committed daily totals; leave interrupted revisions pending for the next request."""
        global _evals_daily_ledger
        if ResourceDailyLedger is None:
            return
        try:
            pending = await self._run_db(lambda conn: self._pending_daily_usage(conn, user_id))
            if not pending:
                return
            if _evals_daily_ledger is None:
                async with _evals_daily_ledger_lock:
                    if _evals_daily_ledger is None:
                        ledger = ResourceDailyLedger()
                        await ledger.initialize()
                        _evals_daily_ledger = ledger
            def clear_published(day: str, revision: int, conn: sqlite3.Connection) -> int:
                return conn.execute(
                    "DELETE FROM evaluation_ledger_pending WHERE user_id = ? AND date = ? AND revision = ?",
                    (user_id, day, revision),
                ).rowcount

            for day, revision, evaluations, tokens in pending:
                await _evals_daily_ledger.publish_evaluation_totals(
                    user_id, day, revision, evaluations, tokens
                )
                await self._run_db(partial(clear_published, day, revision))
        except _LEDGER_ERRORS as exc:
            logger.debug("Evaluations daily usage remains pending ({})", type(exc).__name__)

    async def _reserve_request_usage(
        self,
        user_id: str,
        endpoint: str,
        tokens_used: int,
        *,
        max_evaluations_per_day: float | None = None,
        max_tokens_per_day: float | None = None,
        evaluations_requested: int = 1,
    ) -> tuple[bool, dict[str, Any]]:
        """Atomically enforce the daily caps and record estimated request usage."""
        allowed, metadata = await asyncio.to_thread(
            self._reserve_request_usage_sync,
            user_id,
            endpoint,
            tokens_used,
            max_evaluations_per_day,
            max_tokens_per_day,
            evaluations_requested,
        )
        await self._flush_daily_usage(user_id)
        return allowed, metadata

    def _reserve_request_usage_sync(
        self,
        user_id: str,
        endpoint: str,
        tokens_used: int,
        max_evaluations_per_day: float | None = None,
        max_tokens_per_day: float | None = None,
        evaluations_requested: int = 1,
    ) -> tuple[bool, dict[str, Any]]:
        now = datetime.now(timezone.utc)
        today = now.date()
        normalized_tokens = max(0, int(tokens_used or 0))

        # Already dispatched to a worker thread by _reserve_request_usage();
        # keep it synchronous and only take the connection policy from _connect().
        conn = self._connect(timeout=30.0)
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                if max_evaluations_per_day is not None or max_tokens_per_day is not None:
                    cursor = conn.cursor()
                    cursor.execute(
                        "SELECT total_evaluations, total_tokens FROM daily_usage WHERE user_id = ? AND date = ?",
                        (user_id, str(today)),
                    )
                    row = cursor.fetchone()
                    used_evaluations = int(row[0] or 0) if row else 0
                    used_tokens = int(row[1] or 0) if row else 0
                    breach = None
                    if max_evaluations_per_day is not None and used_evaluations + evaluations_requested > max_evaluations_per_day:
                        breach = ("Daily evaluation limit exceeded", max_evaluations_per_day, used_evaluations)
                    elif max_tokens_per_day is not None and used_tokens + normalized_tokens > max_tokens_per_day:
                        breach = ("Daily evaluation token limit exceeded", max_tokens_per_day, used_tokens)
                    if breach is not None:
                        conn.rollback()
                        reset_at = datetime.combine(today + timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc)
                        return False, {
                            "error": breach[0],
                            "limit": breach[1],
                            "used": breach[2],
                            "retry_after": max(1, int((reset_at - datetime.now(timezone.utc)).total_seconds())),
                            "resets_at": reset_at.isoformat(),
                        }

                reservation_id = self._write_request_usage(
                    conn,
                    user_id=user_id,
                    endpoint=endpoint,
                    now=now,
                    today=today,
                    tokens_used=normalized_tokens,
                    evaluations_delta=evaluations_requested,
                )
                conn.commit()
            except _USER_RATE_LIMIT_NONCRITICAL_EXCEPTIONS:
                conn.rollback()
                raise
        finally:
            conn.close()

        return True, {"reservation_id": reservation_id}

    async def _record_request(
        self, user_id: str, endpoint: str, tokens_used: int, *,
        reserved_tokens: int = 0, reservation_id: int | None = None,
    ) -> None:
        await asyncio.to_thread(
            self._record_request_sync, user_id, endpoint, max(0, int(tokens_used or 0)),
            reserved_tokens, reservation_id,
        )
        await self._flush_daily_usage(user_id)

    def _record_request_sync(
        self,
        user_id: str,
        endpoint: str,
        tokens_used: int,
        reserved_tokens: int,
        reservation_id: int | None,
    ) -> None:
        now = datetime.now(timezone.utc)
        day = now.date().isoformat()
        conn = self._connect()
        with contextlib.closing(conn), conn:
            conn.execute("BEGIN IMMEDIATE")
            if reservation_id is not None:
                reservation = conn.execute(
                    """SELECT timestamp, tokens_used, settled_actual_tokens FROM rate_limit_tracking
                       WHERE id = ? AND user_id = ? AND endpoint = ?""",
                    (reservation_id, user_id, endpoint),
                ).fetchone()
                if reservation is None or reservation[2] is not None:
                    return
                conn.execute(
                    "UPDATE rate_limit_tracking SET settled_actual_tokens = ? WHERE id = ?",
                    (tokens_used, reservation_id),
                )
                day = datetime.fromisoformat(reservation[0]).date().isoformat()
                reserved_tokens = reservation[1]
            self._write_request_usage(
                conn, user_id=user_id, endpoint=endpoint, now=now, today=day,
                tokens_used=tokens_used - max(0, int(reserved_tokens or 0)), evaluations_delta=0,
            )

    @staticmethod
    def _write_request_usage(
        conn: sqlite3.Connection,
        *,
        user_id: str,
        endpoint: str,
        now: datetime,
        today: Any,
        tokens_used: int,
        evaluations_delta: int = 1,
    ) -> int:
        """Record one request's usage; `tokens_used`/`evaluations_delta` are deltas, not totals.

        `tokens_used` may be negative (e.g. an actual-usage correction replacing an
        estimate); the day's `total_tokens` is clamped so it never drops below 0.
        """
        # The tracking ID is a monotonically increasing revision across workers.
        cursor = conn.execute(
            "INSERT INTO rate_limit_tracking (user_id, endpoint, timestamp, tokens_used) VALUES (?, ?, ?, ?)",
            (user_id, endpoint, now.isoformat(), tokens_used)
        )

        # Update daily usage
        conn.execute("""
            INSERT INTO daily_usage (user_id, date, total_evaluations, total_tokens)
            VALUES (?, ?, ?, MAX(0, ?))
            ON CONFLICT(user_id, date) DO UPDATE SET
                total_evaluations = total_evaluations + ?,
                total_tokens = MAX(0, total_tokens + ?)
        """, (user_id, str(today), evaluations_delta, tokens_used, evaluations_delta, tokens_used))

        return int(cursor.lastrowid)

    def _generate_rate_limit_headers(
        self,
        user_id: str,
        config: RateLimitConfig,
        minute_metadata: dict[str, Any],
        daily_metadata: dict[str, Any]
    ) -> dict[str, Any]:
        """Generate rate limit headers for response."""
        return {
            "headers": {
                "X-RateLimit-Tier": config.tier.value,
                "X-RateLimit-Limit": str(minute_metadata.get("limit", 0)),
                "X-RateLimit-Remaining": str(minute_metadata.get("requests_remaining", 0)),
                # Align reset with computed remaining seconds in current window (clamped >= 1s)
                "X-RateLimit-Reset": str(
                    int(time.time())
                    + (
                        max(1, int(minute_metadata["reset_seconds"]))
                        if minute_metadata.get("reset_seconds") is not None
                        else 60
                    )
                ),
                "X-RateLimit-Daily-Limit": str(config.evaluations_per_day),
                "X-RateLimit-Daily-Remaining": str(daily_metadata.get("evaluations_remaining", 0)),
                "X-RateLimit-Tokens-Remaining": str(daily_metadata.get("tokens_remaining", 0)),
            },
            "tier": config.tier.value,
            "limits": {
                "per_minute": minute_metadata,
                "daily": daily_metadata
            }
        }

    async def upgrade_user_tier(
        self,
        user_id: str,
        new_tier: UserTier,
        expires_at: Optional[datetime] = None,
        custom_limits: Optional[dict[str, Any]] = None
    ) -> bool:
        """
        Upgrade a user's tier.

        Args:
            user_id: User identifier
            new_tier: New tier to assign
            expires_at: Optional expiration for temporary upgrades
            custom_limits: Optional custom limit overrides

        Returns:
            True if upgrade successful
        """
        try:
            config = RateLimitConfig.for_tier(new_tier)

            # Apply custom limits if provided
            if custom_limits:
                # If moving to CUSTOM with partial overrides, default to no burst unless specified
                if new_tier == UserTier.CUSTOM and 'burst_size' not in custom_limits:
                    config.burst_size = 0
                for key, value in custom_limits.items():
                    if hasattr(config, key):
                        setattr(config, key, value)
                    else:
                        # e.g. the removed max_cost_per_day / max_cost_per_month
                        logger.warning(f"Ignoring unknown custom limit {key!r} for user {user_id}")

            def _apply(conn: sqlite3.Connection) -> None:
                self._store_user_config(conn, user_id, new_tier, config, expires_at)
                conn.commit()
                # The SQLite worker can commit even when its awaiting request is cancelled.
                self._cache.pop(str(user_id), None)

            await self._run_db(_apply)

            logger.info(f"Upgraded user {user_id} to tier {new_tier.value}")
            return True

        except _USER_RATE_LIMIT_NONCRITICAL_EXCEPTIONS as e:
            logger.error(f"Failed to upgrade user tier: {e}")
            return False

    async def get_usage_summary(self, user_id: str, *, provision: bool = True) -> dict[str, Any]:
        """
        Get usage summary for a user.

        Args:
            user_id: User identifier
            provision: Persist the free tier for missing or expired grants. Disable for CLI inspection.

        Returns:
            Usage summary with current limits and consumption
        """
        config = await self._get_user_config(user_id, provision=provision)
        today = datetime.now(timezone.utc).date()

        def _summary(conn: sqlite3.Connection):
            cursor = conn.cursor()

            # Get today's usage
            cursor.execute("""
                SELECT total_evaluations, total_tokens
                FROM daily_usage
                WHERE user_id = ? AND date = ?
            """, (user_id, str(today)))

            row = cursor.fetchone()

            if row:
                total_evaluations, total_tokens = row
            else:
                total_evaluations = total_tokens = 0

            return total_evaluations, total_tokens

        total_evaluations, total_tokens = await self._run_db(_summary)

        quota_uid = as_quota_user_id(user_id)
        if quota_uid is None:
            evals_cap = tokens_cap = None
        else:
            evals_cap = await user_quota(quota_uid, "limits.evaluations_per_day")
            tokens_cap = await user_quota(quota_uid, "limits.evaluation_tokens_per_day")
        evals_cap = None if evals_cap is None else int(evals_cap)
        tokens_cap = None if tokens_cap is None else int(tokens_cap)

        return {
            "user_id": user_id,
            "tier": config.tier.value,
            "limits": {
                "per_minute": {
                    "evaluations": config.evaluations_per_minute,
                    "batch_evaluations": config.batch_evaluations_per_minute,
                    "burst_size": config.burst_size
                },
                "daily": {
                    "evaluations": evals_cap,
                    "tokens": tokens_cap
                }
            },
            "usage": {
                "today": {
                    "evaluations": total_evaluations,
                    "tokens": total_tokens
                }
            },
            "remaining": {
                "daily_evaluations": None if evals_cap is None else max(0, evals_cap - total_evaluations),
                "daily_tokens": None if tokens_cap is None else max(0, tokens_cap - total_tokens)
            }
        }

    async def record_actual_usage(
        self,
        user_id: str,
        endpoint: str,
        tokens_used: int,
        *,
        reserved_tokens: int = 0,
        reservation_id: int | None = None,
    ) -> None:
        """Settle a reservation on its original day; callers without a receipt use today's estimate."""
        try:
            await self._record_request(
                user_id, endpoint, tokens_used, reserved_tokens=reserved_tokens, reservation_id=reservation_id
            )
        except _USER_RATE_LIMIT_NONCRITICAL_EXCEPTIONS:
            pass


# Global instance
# Global default (legacy) instance
user_rate_limiter = UserRateLimiter()

# Per-user instances cache
_user_rate_limiter_instances: dict = {}
_user_rate_limiter_lock: Optional[threading.Lock] = None


def get_user_rate_limiter_for_user(user_id: str | int) -> UserRateLimiter:
    """Return a UserRateLimiter bound to the user's evaluations DB."""
    # In test environments, fall back to legacy global instance for compatibility with existing tests/mocks
    try:
        import os as _os
        if is_test_mode() or "PYTEST_CURRENT_TEST" in _os.environ:
            return user_rate_limiter
    except _USER_RATE_LIMIT_NONCRITICAL_EXCEPTIONS:
        pass
    global _user_rate_limiter_lock
    if _user_rate_limiter_lock is None:
        _user_rate_limiter_lock = threading.Lock()
    with _user_rate_limiter_lock:
        uid_key = canonical_evaluations_user_scope(user_id)
        inst = _user_rate_limiter_instances.get(uid_key)
        if inst is not None:
            return inst
        legacy_numeric_key: int | None = None
        try:
            legacy_numeric_key = int(uid_key)
        except _USER_RATE_LIMIT_NONCRITICAL_EXCEPTIONS:
            legacy_numeric_key = None
        # Temporary migration path: older in-process callers cached limiters under
        # numeric user ids before canonical string scopes landed. Remove this branch
        # after all callers and long-lived workers have restarted on string scopes.
        if legacy_numeric_key is not None:
            inst = _user_rate_limiter_instances.get(legacy_numeric_key)
            if inst is not None:
                _user_rate_limiter_instances[uid_key] = inst
                return inst
        db_path = str(DatabasePaths.get_evaluations_db_path(uid_key))
        inst = UserRateLimiter(db_path=db_path)
        _user_rate_limiter_instances[uid_key] = inst
        return inst


# --- Resource Governor plumbing (optional) ---------------------------------
_rg_evals_governor = None
_rg_evals_loader = None
_rg_evals_lock = asyncio.Lock()
_rg_evals_init_error: Optional[str] = None
_rg_evals_init_error_logged = False
_rg_evals_fallback_logged = False


def _rg_evals_context() -> dict[str, str]:
    policy_path = os.getenv(
        "RG_POLICY_PATH",
        "tldw_Server_API/Config_Files/resource_governor_policies.yaml",
    )
    try:
        policy_path_resolved = os.path.abspath(policy_path)
    except _USER_RATE_LIMIT_NONCRITICAL_EXCEPTIONS:
        policy_path_resolved = policy_path
    return {
        "backend": os.getenv("RG_BACKEND", "memory"),
        "policy_path": policy_path,
        "policy_path_resolved": policy_path_resolved,
        "policy_store": os.getenv("RG_POLICY_STORE", ""),
        "policy_reload_enabled": os.getenv("RG_POLICY_RELOAD_ENABLED", ""),
        "policy_reload_interval": os.getenv("RG_POLICY_RELOAD_INTERVAL_SEC", ""),
        "cwd": os.getcwd(),
    }


def _policy_id_for_config(config: RateLimitConfig, *, is_batch: bool) -> str:
    override = os.getenv("RG_EVALUATIONS_POLICY_ID")
    if override:
        return override
    tier = getattr(config.tier, "value", str(config.tier))
    suffix = "batch" if is_batch else None
    if tier:
        if suffix:
            return f"evals.{tier}.batch"
        return f"evals.{tier}"
    return "evals.default"


def _log_rg_evals_init_failure(exc: Exception) -> None:
    global _rg_evals_init_error, _rg_evals_init_error_logged
    _rg_evals_init_error = repr(exc)
    if _rg_evals_init_error_logged:
        return
    _rg_evals_init_error_logged = True
    ctx = _rg_evals_context()
    logger.exception(
        "Evaluations ResourceGovernor init failed; using local daily evaluation and token limits. "
        "backend={backend} policy_path={policy_path} policy_path_resolved={policy_path_resolved} "
        "policy_store={policy_store} reload_enabled={policy_reload_enabled} "
        "reload_interval={policy_reload_interval} cwd={cwd}",
        **ctx,
    )


def _log_rg_evals_fallback(reason: str) -> None:
    global _rg_evals_fallback_logged
    if _rg_evals_fallback_logged:
        return
    _rg_evals_fallback_logged = True
    ctx = _rg_evals_context()
    logger.error(
        "Evaluations ResourceGovernor unavailable; using local daily evaluation and token limits. "
        "reason={} init_error={} backend={backend} policy_path={policy_path} "
        "policy_path_resolved={policy_path_resolved} policy_store={policy_store} "
        "reload_enabled={policy_reload_enabled} reload_interval={policy_reload_interval} cwd={cwd}",
        reason,
        _rg_evals_init_error,
        **ctx,
    )


# --- Generic daily ledger plumbing (optional) ------------------------------
_evals_daily_ledger: Optional["ResourceDailyLedger"] = None  # type: ignore[name-defined]
_evals_daily_ledger_lock = asyncio.Lock()


def _rg_evaluations_enabled() -> bool:
    """Return True when RG should gate Evaluations requests."""
    if rg_enabled is not None:
        try:
            return bool(rg_enabled(True))  # type: ignore[func-returns-value]
        except _USER_RATE_LIMIT_NONCRITICAL_EXCEPTIONS:
            return False
    return False


async def _get_evaluations_rg_governor():
    """Lazily initialize a ResourceGovernor instance for Evaluations."""
    global _rg_evals_governor, _rg_evals_loader
    if not _rg_evaluations_enabled():
        return None
    if RGRequest is None or PolicyLoader is None:
        _log_rg_evals_fallback("rg_components_unavailable")
        return None
    if _rg_evals_governor is not None:
        return _rg_evals_governor
    async with _rg_evals_lock:
        if _rg_evals_governor is not None:
            return _rg_evals_governor
        try:
            loader = (
                default_policy_loader()
                if default_policy_loader
                else PolicyLoader(
                    os.getenv(
                        "RG_POLICY_PATH",
                        "tldw_Server_API/Config_Files/resource_governor_policies.yaml",
                    ),
                    PolicyReloadConfig(
                        enabled=True,
                        interval_sec=int(
                            os.getenv("RG_POLICY_RELOAD_INTERVAL_SEC", "10") or "10"
                        ),
                    ),
                )
            )
            await loader.load_once()
            _rg_evals_loader = loader
            backend = os.getenv("RG_BACKEND", "memory").lower()
            if backend == "redis" and RedisResourceGovernor is not None:
                gov = RedisResourceGovernor(policy_loader=loader)  # type: ignore[call-arg]
            else:
                gov = MemoryResourceGovernor(policy_loader=loader)  # type: ignore[call-arg]
            _rg_evals_governor = gov
            return gov
        except _USER_RATE_LIMIT_NONCRITICAL_EXCEPTIONS as exc:  # pragma: no cover - optional path
            _log_rg_evals_init_failure(exc)
            return None


async def _maybe_enforce_with_rg_evaluations(
    user_id: str,
    endpoint: str,
    is_batch: bool,
    tokens_requested: int,
    policy_id: str,
) -> Optional[dict[str, object]]:
    """
    Optionally enforce Evaluations request limits via ResourceGovernor.

    Returns a decision dict when RG is used, or None when RG is
    unavailable or disabled.
    """
    gov = await _get_evaluations_rg_governor()
    if gov is None:
        return None
    op_id = f"evals-{user_id}-{time.time_ns()}"
    try:
        categories: dict[str, dict[str, int]] = {
            "evaluations": {"units": 1},
        }
        try:
            tu = int(tokens_requested or 0)
        except _USER_RATE_LIMIT_NONCRITICAL_EXCEPTIONS:
            tu = 0
        if tu > 0:
            categories["tokens"] = {"units": tu}

        decision, handle = await gov.reserve(
            RGRequest(
                entity=f"user:{user_id}",
                categories=categories,
                tags={
                    "policy_id": policy_id,
                    "module": "evaluations",
                    "endpoint": endpoint,
                    "is_batch": str(bool(is_batch)).lower(),
                    "tokens_est": str(int(tu)),
                },
            ),
            op_id=op_id,
        )
        if decision.allowed:
            if handle:
                try:
                    await gov.commit(handle, None, op_id=op_id)
                except _USER_RATE_LIMIT_NONCRITICAL_EXCEPTIONS:
                    logger.debug("Evaluations RG commit failed", exc_info=True)
            # Expose decision details for callers that want legacy-style headers.
            details = {}
            try:
                details = dict(getattr(decision, "details", {}) or {})
            except _USER_RATE_LIMIT_NONCRITICAL_EXCEPTIONS:
                details = {}
            return {
                "allowed": True,
                "retry_after": None,
                "policy_id": policy_id,
                "details": details,
            }
        return {
            "allowed": False,
            "retry_after": decision.retry_after or 1,
            "policy_id": policy_id,
        }
    except _USER_RATE_LIMIT_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug(
            "Evaluations RG reserve failed: {}", exc
        )
        return None
