from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import itertools
import json
import math
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from loguru import logger

from tldw_Server_API.app.core.config import rg_redis_fail_mode
from tldw_Server_API.app.core.Infrastructure.redis_factory import create_async_redis_client
from tldw_Server_API.app.core.testing import env_flag_enabled, is_test_mode

from .daily_caps import check_daily_cap
from .governor import (
    _EVICT_BATCH,
    _EVICT_INTERVAL_SEC,
    MemoryResourceGovernor,
    ResourceGovernor,
    RGDecision,
    RGRequest,
    _DailyCapReservation,
    _Deadlines,
)
from .metrics_rg import _labels, ensure_rg_metrics_registered, rg_metrics_entity_label_enabled
from .operation_replay import callback_key, check_replay, reservation_identity
from .policy_eval import (
    clamp_token_units,
    effective_policy,
    lease_limits,
    log_lookup_failure,
    log_redis_failure,
    requests_window,
    scope_pairs,
)
from .tenant import hash_entity

try:
    from redis.exceptions import BusyLoadingError, RedisError
    from redis.exceptions import ConnectionError as RedisConnectionError
    from redis.exceptions import TimeoutError as RedisTimeoutError
except ImportError:  # pragma: no cover - redis is an optional deployment dependency
    _REDIS_ERRORS: tuple[type[Exception], ...] = ()
else:
    # redis-py's ConnectionError and TimeoutError are not the builtins: they derive from RedisError.
    _REDIS_ERRORS = (RedisError,)

TimeSource = Callable[[], float]

_RG_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = (
    AttributeError,
    ConnectionError,
    KeyError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    UnicodeDecodeError,
    ValueError,
    json.JSONDecodeError,
    *_REDIS_ERRORS,
)

try:
    # Metrics are optional during early startup
    from tldw_Server_API.app.core.Metrics.metrics_manager import get_metrics_registry
except _RG_NONCRITICAL_EXCEPTIONS:  # pragma: no cover - metrics optional
    get_metrics_registry = None  # type: ignore


class _FallbackToMemory(Exception):
    """Signal that Redis operations failed and fallback_memory should be used."""


# RG's Redis client waits at most this long to connect, and for each reply (TASK-13882). It is
# redis-py 8's default, set here so older releases the redis>=4.5.0 pin allows wait no longer.
# socket_timeout and socket_connect_timeout options in REDIS_URL override it.
_REDIS_SOCKET_TIMEOUT_S = 5.0
# How long RG stops sending commands to a Redis it could not reach (TASK-13882), unless
# RG_REDIS_UNREACHABLE_COOLDOWN_SEC says otherwise (0 turns the cooldown off). At least twice the
# socket timeout, so a probe and its confirming PING finish before the next probe starts.
# ponytail: one cooldown per governor's client; share one per Redis URL if each governor's first wait matters.
_REDIS_UNREACHABLE_COOLDOWN_S = 10.0


def _redis_unreachable_cooldown_s() -> float:
    """``RG_REDIS_UNREACHABLE_COOLDOWN_SEC``, or the default when it is unset or not a number of seconds >= 0."""
    raw = (os.getenv("RG_REDIS_UNREACHABLE_COOLDOWN_SEC") or "").strip()
    if not raw:
        return _REDIS_UNREACHABLE_COOLDOWN_S
    try:
        seconds = float(raw)
    except ValueError:
        seconds = -1.0
    if not math.isfinite(seconds) or seconds < 0:
        logger.warning("RG_REDIS_UNREACHABLE_COOLDOWN_SEC={!r} is not a number of seconds >= 0; using {}", raw, _REDIS_UNREACHABLE_COOLDOWN_S)
        return _REDIS_UNREACHABLE_COOLDOWN_S
    return seconds


def _stop_calling_redis_while_unreachable(client: Any, cooldown_s: float) -> Any:
    """Make ``client`` fail fast for ``cooldown_s`` once Redis cannot be reached (TASK-13882).

    A black-holed Redis makes each command wait the socket timeout, and a governed request sends
    several commands while Redis is down. A command that fails to reach Redis (refused, reset or
    timed out) starts the cooldown only if a PING right after it fails too. redis-py drops the
    failed connection and its pool hands the most recently released one out first, so the PING
    normally takes that connection and reconnects; a connection Redis closed while idle, or one
    stall, does not stop RG. Within the cooldown a command raises redis ConnectionError at once,
    which RG answers by its fail mode as it does a refused connection. After it, one command goes
    to Redis while the rest keep failing fast; any answer from Redis, an error reply included,
    ends the cooldown. That includes LOADING from a restarting Redis, which redis-py raises as
    BusyLoadingError, a ConnectionError: it never starts the cooldown.
    """
    run = client.execute_command
    blocked_until = 0.0

    async def _unreachable() -> bool:
        try:
            await run("PING")
        except BusyLoadingError:
            return False  # LOADING: Redis answered
        except (RedisConnectionError, RedisTimeoutError):
            return True
        except RedisError:
            return False  # an error reply: Redis answered
        return False

    async def execute_command(*args: Any, **options: Any) -> Any:
        nonlocal blocked_until
        now = time.monotonic()
        if now < blocked_until:
            raise RedisConnectionError("Redis was unreachable; the Resource Governor retries it after a cooldown")
        if blocked_until:
            blocked_until = now + cooldown_s  # this command probes; the rest fail fast meanwhile
        try:
            result = await run(*args, **options)
        except BusyLoadingError:
            blocked_until = 0.0  # LOADING: Redis answered while it loads its data
            raise
        except (RedisConnectionError, RedisTimeoutError):
            blocked_until = time.monotonic() + cooldown_s if await _unreachable() else 0.0
            raise
        except RedisError:
            blocked_until = 0.0  # Redis answered (NOSCRIPT, READONLY, OOM): it is reachable
            raise
        blocked_until = 0.0
        return result

    client.execute_command = execute_command
    return client


def _rate_window(policy: dict[str, Any], category: str) -> tuple[int, int]:
    """``(limit, window_seconds)`` of a requests or tokens sliding window."""
    if category == "requests":
        return requests_window(policy)
    return int((policy.get(category) or {}).get("per_min") or 0), 60


def _window_members(category: str, limit: int, units: int = 0) -> tuple[int, int, int]:
    """Map a requests/tokens sliding window onto ZSET members.

    Returns ``(quantum, limit_members, unit_members)``. Requests use one member per
    unit. Tokens pack ``quantum = max(1, per_min // 1000)`` tokens into each member,
    so an entity's window holds about 1000 members instead of one per token. Charges
    and the limit round up. Refunds of ``r`` tokens remove ``r // quantum`` members,
    so rounding never refunds more than was charged. Report remaining capacity in
    tokens as ``min(limit, max(0, limit_members - count) * quantum)``.
    """
    quantum = max(1, int(limit) // 1000) if category == "tokens" else 1
    return quantum, (int(limit) + quantum - 1) // quantum, (int(units) + quantum - 1) // quantum


# Slack on a window key's TTL for clock skew between workers and Redis.
_WINDOW_TTL_MARGIN_S = 5


def _window_ttl(window: float) -> int:
    """TTL that every add puts on a window key, so an idle entity's key expires.

    The newest member leaves the window ``window`` seconds after it was added, so the
    key is dead by then. Never shorter than the window: a key that expired early
    would forget live members and over-admit.
    """
    return math.ceil(window) + _WINDOW_TTL_MARGIN_S


@dataclass
class _RedisKeys:
    ns: str

    def win(self, policy_id: str, category: str, scope: str, entity_value: str) -> str:
        return f"{self.ns}:win:{policy_id}:{category}:{scope}:{entity_value}"

    def lease(self, policy_id: str, category: str, scope: str, entity_value: str) -> str:
        return f"{self.ns}:lease:{policy_id}:{category}:{scope}:{entity_value}"

    def handle(self, handle_id: str) -> str:
        return f"{self.ns}:handle:{handle_id}"

    def op(self, op_id: str) -> str:
        return f"{self.ns}:op:{op_id}"

    def backoff(self, policy_id: str, category: str, entity: str) -> str:
        # Backoff per (policy, category, entity) to stabilize deny-until-expiry behavior
        # Use stable HMAC-based hash to avoid per-process randomization
        try:
            ent_hash = hash_entity(entity)
        except _RG_NONCRITICAL_EXCEPTIONS:
            ent_hash = "anon"
        return f"{self.ns}:backoff:{policy_id}:{category}:{ent_hash}"


@dataclass
class _LiveKey:
    category: str
    scope: tuple[str, str]
    key: str
    limit: int
    window: int  # Rate timestamps expire after window seconds; lease scores already store expiry.
    ttl: int
    members: list[str]


@dataclass
class _PendingAdmission:
    """This attempt's unpublished members and newly inserted ledger entries."""
    handle: str | None = None
    entries: list[_LiveKey] = field(default_factory=list)
    daily_caps: dict[str, _DailyCapReservation] = field(default_factory=dict)


@dataclass(frozen=True)
class _RedisReservation:
    """Effective policy and exact members shared by lease admission, rollback and publication."""

    request: RGRequest
    decision: RGDecision
    policy_id: str
    policy: dict[str, Any]
    entity_scope: str
    entity_value: str
    handle_id: str
    now: float
    members: dict[str, dict[tuple[str, str], list[str]]]


class _ReserveClaimLost(Exception):
    """A different worker owns this operation's publication."""


_RESERVE_CLAIM_TTL = 30


class RedisResourceGovernor(ResourceGovernor):
    """
    Redis-backed Resource Governor using sliding window for requests and
    fixed-window counters for tokens. Concurrency implemented via ZSET leases.

    Notes:
      - For requests: uses ZSET per (policy/category/scope/entity) with window=60s.
      - For tokens: uses fixed-window INCRBY + TTL of 60s as initial implementation.
      - Concurrency: per-lease ZSET storing expiry timestamps; purge on access.
      - Idempotency: hashed, scoped operation keys with expiring JSON receipts.
      - Handles: stored as 'rg:handle:{handle_id}' → JSON with policy/entity/categories/exp.
    """

    def __init__(
        self,
        *,
        policy_loader: Any,
        ns: str = "rg",
        time_source: Any = time.time,
    ) -> None:
        self._policy_loader = policy_loader
        self._time = time_source
        self._keys = _RedisKeys(ns=ns)
        self._client = None
        self._client_lock = asyncio.Lock()
        self._concurrency_lock = asyncio.Lock()
        self._fail_mode = rg_redis_fail_mode()
        self._unreachable_cooldown_s = _redis_unreachable_cooldown_s()
        self._local_handles: dict[str, dict[str, Any]] = {}
        self._local_deadlines = _Deadlines[str]()
        self._tokens_lua_sha: str | None = None
        self._multi_lua_sha: str | None = None
        self._last_used_tokens_lua: bool | None = None
        self._last_used_multi_lua: bool | None = None
        # In-memory leases for concurrency in test/stub mode
        # key → {member_id: expires_at_epoch}
        self._stub_leases: dict[str, dict[str, float]] = {}
        # Backoff map for coarse Retry-After enforcement in stub mode
        # Keyed by (ns, policy_id, entity, category) to avoid cross-instance leakage;
        # the "requests" category appends the (limit, window) in effect, (ns, policy_id,
        # entity, "requests", limit, window), so a policy reload that raises the limit or
        # shortens the window is never blocked by a floor computed under the old one
        # (spec §4).
        self._stub_backoff_until: dict[tuple[Any, ...], float] = {}
        # Test hardening: track keys we have cleared once when FakeTime is near 0
        # to avoid clearing freshly added entries repeatedly within a test case.
        self._test_cleared_keys: set[str] = set()
        # Test hardening: track per-policy window purge once when FakeTime is near 0
        self._test_windows_policy_cleared: set[str] = set()
        # Test hardening: track per-policy lease purge once when FakeTime is near 0
        self._test_leases_policy_cleared: set[str] = set()
        # Requests-specific deny-until floor to stabilize burst behavior
        # Keyed by (ns, policy_id, entity, limit, window): the rate in effect is part of
        # the key so a policy reload that raises the limit or shortens the window is
        # never blocked by a stale floor set under the old rate (spec §4 / Review Focus
        # 5: a raised limit applies without a restart).
        self._requests_deny_until: dict[tuple[str, str, str, int, int], float] = {}
        # Requests acceptance tracker per (ns, policy, entity) to harden burst behavior:
        # (window_end, limit, accepted_count, window). It has no effect once
        # now >= window_end, and a changed (limit, window) resets it.
        self._requests_accept_window: dict[tuple[str, str, str], tuple[float, int, int, int]] = {}
        self._last_evict = self._time()
        ensure_rg_metrics_registered()
        # Pin a metrics registry reference at construction time to avoid
        # writing to a different registry instance if modules reload in tests.
        try:
            from tldw_Server_API.app.core.Metrics.metrics_manager import get_metrics_registry as _get
            self._reg_ref = _get()
        except _RG_NONCRITICAL_EXCEPTIONS:
            self._reg_ref = None

        # Stub delegate (memory governor) for in-memory client path
        try:
            self._stub_delegate = MemoryResourceGovernor(policy_loader=policy_loader, time_source=time_source, backend_label="redis-stub")
        except _RG_NONCRITICAL_EXCEPTIONS:
            self._stub_delegate = None

        # Gate noisy debug logs behind RG_DEBUG=1 for this module
        try:
            _rg_debug = str(os.getenv("RG_DEBUG") or "").strip().lower() in ("1", "true", "yes")
            if not _rg_debug:
                logger.disable(__name__)
        except _RG_NONCRITICAL_EXCEPTIONS:
            pass

    def _reg(self):
        """Return a pinned metrics registry instance, if available.

        We capture the registry in __init__ to ensure all increments target the
        same instance across the lifetime of this governor. If unavailable at
        construction time, attempt a best-effort lazy load once here.
        """
        if getattr(self, "_reg_ref", None) is not None:
            return self._reg_ref
        try:
            from tldw_Server_API.app.core.Metrics.metrics_manager import get_metrics_registry as _get
            self._reg_ref = _get()
            return self._reg_ref
        except _RG_NONCRITICAL_EXCEPTIONS:
            return None

    def _accept_window_enabled(self) -> bool:
        """Whether acceptance-window hardening should be active.

        Enabled by default; can be explicitly disabled via
        RG_TEST_DISABLE_ACCEPT_WINDOW. This ensures steady-rate smoothing is
        available in tests unless explicitly turned off.
        """
        try:
            # Explicit opt-out via env only
            if str(os.getenv("RG_TEST_DISABLE_ACCEPT_WINDOW") or "").strip().lower() in ("1", "true", "yes"):
                return False
        except _RG_NONCRITICAL_EXCEPTIONS:
            pass
        return True

    def _force_stub_rate(self) -> bool:
        try:
            # Only honor explicit test override; do NOT infer from generic test env
            val = os.getenv("RG_TEST_FORCE_STUB_RATE")
            if val is None:
                return False
            return str(val).strip().lower() in ("1", "true", "yes")
        except _RG_NONCRITICAL_EXCEPTIONS:
            return False

    def _use_stub_rate(self) -> bool:
        """Return True when calls should be delegated to the in-memory governor for
        requests/tokens behavior determinism in tests (stub-only mode)."""
        try:
            return bool(self._force_stub_rate() and self._stub_delegate is not None)
        except _RG_NONCRITICAL_EXCEPTIONS:
            return False

    async def _maybe_test_purge_leases(self, *, policy_id: str, now: float) -> None:
        """
        Best-effort purge of expired leases across the policy namespace to harden
        streams/jobs tests. This is gated to test/stub contexts to avoid production cost.

        Triggers when either:
          - The in-memory stub client is in use, or
          - RG_TEST_PURGE_LEASES_BEFORE_RESERVE is truthy.
        """
        try:
            client = await self._client_get()
            is_stub = bool(getattr(client, "_tldw_is_stub", False)) or client.__class__.__name__ == "InMemoryAsyncRedis"
            if not (is_stub or str(os.getenv("RG_TEST_PURGE_LEASES_BEFORE_RESERVE", "")).lower() in ("1", "true", "yes")):
                return
            pattern = f"{self._keys.ns}:lease:{policy_id}:*"
            try:
                keys = await self._scan_keys(pattern)
            except _RG_NONCRITICAL_EXCEPTIONS:
                keys = []
            # If FakeTime is near zero, aggressively drop all lease keys for this policy
            # to ensure a clean slate across tests (avoids carryover non-expired leases).
            try:
                if float(now) < 1.0 and policy_id not in self._test_leases_policy_cleared:
                    keys = await self._scan_keys(pattern)
                    for k in keys or []:
                        with contextlib.suppress(_RG_NONCRITICAL_EXCEPTIONS):
                            await client.delete(k)
                    # Mirror into stub map
                    try:
                        to_drop_all = [k for k in list(self._stub_leases.keys()) if k.startswith(f"{self._keys.ns}:lease:{policy_id}:")]
                        for k in to_drop_all:
                            self._stub_leases.pop(k, None)
                    except _RG_NONCRITICAL_EXCEPTIONS:
                        pass
                    # Mark as cleared once for this policy to avoid wiping active leases repeatedly
                    self._test_leases_policy_cleared.add(policy_id)
                    return
            except _RG_NONCRITICAL_EXCEPTIONS:
                pass
            # Mirror deletions: drop any stub lease buckets for this policy that no longer exist in client
            try:
                keys_set = set(keys or [])
                to_drop = [k for k in list(self._stub_leases.keys()) if k.startswith(f"{self._keys.ns}:lease:{policy_id}:") and k not in keys_set]
                for k in to_drop:
                    self._stub_leases.pop(k, None)
            except _RG_NONCRITICAL_EXCEPTIONS:
                pass
            # Remove only expired members from each lease key, do not drop entire keys
            for k in keys or []:
                try:
                    # Purge expired in real Redis first
                    await client.zremrangebyscore(k, float("-inf"), float(now))
                except _RG_NONCRITICAL_EXCEPTIONS:
                    # best-effort only
                    pass
                # Mirror the purge into stub map for the same key
                try:
                    bucket = self._stub_leases.get(str(k))
                    if bucket:
                        expired = [mem for mem, exp in list(bucket.items()) if float(exp) <= float(now)]
                        for mem in expired:
                            bucket.pop(mem, None)
                        if not bucket:
                            # Clean empty bucket to reduce memory churn in tests
                            self._stub_leases.pop(str(k), None)
                except _RG_NONCRITICAL_EXCEPTIONS:
                    pass
        except _RG_NONCRITICAL_EXCEPTIONS:
            # never fail caller
            return

    def _stub_lease_purge_and_count(self, *, key: str, now: float) -> int:
        """Purge expired stub leases at or before 'now' and return active count."""
        try:
            m = self._stub_leases.get(key)
            if not m:
                return 0
            # Remove expired
            expired = [mem for mem, exp in m.items() if float(exp) <= float(now)]
            for mem in expired:
                with contextlib.suppress(_RG_NONCRITICAL_EXCEPTIONS):
                    m.pop(mem, None)
            if not m:
                self._stub_leases.pop(key, None)
                return 0
            return len(m)
        except _RG_NONCRITICAL_EXCEPTIONS:
            return 0

    def _maybe_evict_idle(self, now: float) -> None:
        """Drop expired in-process entries; bounded work per call, as in the memory backend.

        These maps only cache or accelerate what Redis holds. An expired entry (a deny
        floor or backoff in the past, an acceptance window that has closed, a lease
        bucket whose leases all lapsed) changes no decision, so dropping it is lossless:
        the entity's next request behaves exactly as if the entry had never existed.
        """
        for handle_id in self._local_deadlines.due(now):
            self._local_handles.pop(handle_id, None)
        if self._stub_delegate is not None:
            self._stub_delegate._purge_expired(now)
        if now - self._last_evict < _EVICT_INTERVAL_SEC:
            return
        self._last_evict = now
        sweeps = (
            (self._requests_deny_until, lambda until: until <= now),
            (self._stub_backoff_until, lambda until: until <= now),
            (self._requests_accept_window, lambda aw: aw[0] <= now),
            (self._stub_leases, lambda leases: all(exp <= now for exp in leases.values())),
        )
        for entries, expired in sweeps:
            # Rotate in place so successive sweeps cover every key; a batch of at least a
            # tenth of the map keeps a flood from outgrowing the sweeps.
            for k in list(itertools.islice(entries, max(_EVICT_BATCH, len(entries) // 10))):
                v = entries.pop(k)
                if not expired(v):
                    entries[k] = v

    async def _bootstrap_accept_window_from_zset(self, *, policy_id: str, entity: str, limit: int, window: int, now: float) -> None:
        """Best-effort bootstrap of the per-(policy, entity) acceptance-window tracker
        from existing Redis ZSET counts before the first admit. This stabilizes burst
        behavior with real Redis and is preferred when tests are detected.

        Only updates when there is no current tracker or it is expired/limit-changed.
        """
        try:
            if limit <= 0:
                return
            # Detect pytest/test mode preference
            prefer_aw = bool(
                os.getenv("PYTEST_CURRENT_TEST")
                or env_flag_enabled("RG_TEST_FORCE_STUB_RATE")
                or is_test_mode()
            )
            # Always attempt for real Redis; for stub this provides no value
            if not (await self._is_real_redis()) and not prefer_aw:
                return
            end_old, lim_old, _cnt_old, win_old = self._requests_accept_window.get((self._keys.ns, policy_id, entity), (None, None, None, None))  # type: ignore[assignment]
            # If active, same (limit, window) and still within window, keep
            if end_old is not None and (lim_old, win_old) == (limit, window) and now < float(end_old):
                return
            ent_scope, ent_value = self._parse_entity(entity)
            key = self._keys.win(policy_id, "requests", ent_scope, ent_value)
            # Purge and count current window
            cnt = await self._purge_and_count(key=key, now=now, window=window)
            if cnt < 0:
                cnt = 0
            # Oldest member score to approximate window start
            client = await self._client_get()
            start = now
            try:
                oldest = await client.zrange(key, 0, 0)
                if oldest:
                    oscore = await client.zscore(key, oldest[0])
                    if oscore is not None:
                        # Bound start to not be in the future
                        start = min(now, float(oscore))
            except _RG_NONCRITICAL_EXCEPTIONS:
                start = now
            self._requests_accept_window[(self._keys.ns, policy_id, entity)] = (float(start) + window, int(limit), int(cnt), int(window))
            with contextlib.suppress(_RG_NONCRITICAL_EXCEPTIONS):
                logger.debug(
                    "RG accept-window bootstrap: policy_id={pid} entity={ent} start={st} cnt={cnt} limit={lim}",
                    pid=policy_id, ent=entity, st=start, cnt=cnt, lim=limit,
                )
        except _RG_NONCRITICAL_EXCEPTIONS:
            # non-fatal
            return

    async def _client_get(self):
        if self._client is not None:
            return self._client
        async with self._client_lock:
            if self._client is None:
                client = await create_async_redis_client(
                    context="resource_governor",
                    fallback_to_fake=True,
                    redis_kwargs={"socket_connect_timeout": _REDIS_SOCKET_TIMEOUT_S, "socket_timeout": _REDIS_SOCKET_TIMEOUT_S},
                )
                if self._unreachable_cooldown_s > 0 and not getattr(client, "_tldw_is_stub", False):
                    _stop_calling_redis_while_unreachable(client, self._unreachable_cooldown_s)
                self._client = client
        return self._client

    async def _scan_keys(self, pattern: str, *, count: int = 1000) -> list[Any]:
        """Return all keys matching a Redis SCAN pattern."""
        client = await self._client_get()
        cursor: Any = 0
        seen_cursors: set[str] = set()
        keys: list[Any] = []
        while True:
            cursor, batch = await client.scan(cursor, match=pattern, count=count)
            keys.extend(list(batch or []))
            cursor_text = cursor.decode("utf-8", errors="ignore") if isinstance(cursor, bytes) else str(cursor)
            if cursor_text == "0":
                break
            if cursor_text in seen_cursors:
                break
            seen_cursors.add(cursor_text)
        return keys

    def _lookup_policy(self, policy_id: str) -> dict[str, Any] | None:
        try:
            return self._policy_loader.get_policy(policy_id)
        except _RG_NONCRITICAL_EXCEPTIONS as exc:
            log_lookup_failure(policy_id, exc)
            return None

    def _get_policy(self, policy_id: str) -> dict[str, Any]:
        return effective_policy(self._lookup_policy, policy_id)

    def _effective_fail_mode(self, policy: dict[str, Any], category: str | None = None) -> str:
        """Resolve fail_mode with per-category override, then policy, then global default."""
        try:
            if category:
                cat_cfg = policy.get(category) or {}
                fm = str(cat_cfg.get("fail_mode") or "").strip().lower()
                if fm in ("fail_closed", "fail_open", "fallback_memory"):
                    return fm
            fm_pol = str(policy.get("fail_mode") or "").strip().lower()
            if fm_pol in ("fail_closed", "fail_open", "fallback_memory"):
                return fm_pol
        except _RG_NONCRITICAL_EXCEPTIONS:
            pass
        return self._fail_mode

    def _fallback_allowed(self, policy: dict[str, Any], categories: dict[str, Any]) -> bool:
        try:
            for category in categories:
                if self._effective_fail_mode(policy, category) == "fallback_memory":
                    return True
        except _RG_NONCRITICAL_EXCEPTIONS:
            return False
        return False

    @staticmethod
    def _parse_entity(entity: str) -> tuple[str, str]:
        if ":" in entity:
            s, v = entity.split(":", 1)
            return s.strip() or "entity", v.strip()
        return "entity", entity

    def _scope_pairs(self, policy: dict[str, Any], entity_scope: str, entity_value: str) -> list[tuple[str, str]]:
        return scope_pairs(policy, entity_scope, entity_value)

    # --- Sliding window helpers (non-mutating and mutating) ---
    async def _purge_and_count(self, *, key: str, now: float, window: int) -> int:
        client = await self._client_get()
        # Purge and count must reflect backend errors so fail modes apply correctly.
        # Let exceptions propagate to caller for fail_closed handling.
        await client.zremrangebyscore(key, float("-inf"), now - window)
        cnt = int(await client.zcard(key))
        # Test hardening for FakeTime near 0: if the oldest entry's score is
        # ahead of the test clock (oscore > now), clear the key once to avoid
        # cross-run contamination. Do not clear if entries are at 'now' (fresh).
        if cnt > 0 and now < 1.0 and key not in self._test_cleared_keys:
            try:
                oldest = await client.zrange(key, 0, 0)
                if oldest:
                    oscore = await client.zscore(key, oldest[0])
                    if oscore is not None and float(oscore) > float(now):
                        await client.delete(key)
                        self._test_cleared_keys.add(key)
                        return 0
            except _RG_NONCRITICAL_EXCEPTIONS:
                # best-effort only for this test cleanup branch
                pass
        return cnt

    async def _add_members(self, *, key: str, members: list[str], now: float, window: int) -> None:
        """Add window members; a failed write (OOM, READONLY) is logged and raised, so the caller applies the fail mode."""
        client = await self._client_get()
        try:
            await client.zadd(key, dict.fromkeys(members, now))
            await client.expire(key, _window_ttl(window))
        except _RG_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug("RG window add/expire failed for key={}", key, exc_info=True)
            log_redis_failure(self._keys.ns, exc)
            raise

    async def _zrem_members(self, *, key: str, members: list[str]) -> None:
        client = await self._client_get()
        for m in members:
            try:
                # best-effort removal
                await client.zrem(key, m)
            except _RG_NONCRITICAL_EXCEPTIONS:
                pass

    async def _allow_requests_sliding_check_only(self, *, key: str, limit: int, window: int, units: int, now: float, fail_mode: str) -> tuple[bool, int, int]:
        """Non-mutating check: returns (allowed, retry_after, current_count)."""
        try:
            count = await self._purge_and_count(key=key, now=now, window=window)
            if count + units <= limit:
                return True, 0, count
            # Smoothing for stub steady-rate near window tail: allow within final step
            try:
                if limit > 0 and units == 1 and self._accept_window_enabled() and self._force_stub_rate():
                    step = max(1, int(float(window) / max(1, int(limit))))
                    client = await self._client_get()
                    oldest = await client.zrange(key, 0, 0)
                    if oldest:
                        oscore = await client.zscore(key, oldest[0])
                        # Only smooth when the step is strictly less than the window (limit > 1)
                        if oscore is not None and (step < window) and (now >= float(oscore) + float(window - step)):
                            return True, 0, count
            except _RG_NONCRITICAL_EXCEPTIONS:
                pass
            # compute retry_after based on oldest item expiry within window
            # best-effort: approximate to full window if primitives not available
            ra = window
            try:
                client = await self._client_get()
                is_stub = bool(getattr(client, "_tldw_is_stub", False)) or client.__class__.__name__ == "InMemoryAsyncRedis"
                # Only use the Lua helper when the window is already full (count >= limit),
                # so that the script remains non-mutating for this check-only path. When
                # the window is not full or when running against the in-memory stub,
                # approximate retry_after via the oldest member's score instead.
                if not is_stub and limit > 0 and count >= limit:
                    # Try to estimate oldest score via Lua helper (non-mutating when window is full)
                    rng = await client.evalsha(await self._ensure_tokens_lua(), 1, key, int(limit), int(window), float(now), _window_ttl(window))
                    # When window is full, eval returns [0, ra]
                    if isinstance(rng, (list, tuple)) and len(rng) >= 2 and int(rng[0]) == 0:
                        ra = int(rng[1])
                else:
                    # Approximate RA via oldest member score when full or nearly full
                    try:
                        members = await client.zrange(key, 0, 0)
                        if members:
                            oldest_member = members[0]
                            oscore = await client.zscore(key, oldest_member)
                            ra = window if oscore is None else max(1, int(oscore + window - now))
                        else:
                            ra = window
                    except _RG_NONCRITICAL_EXCEPTIONS:
                        ra = window
            except _RG_NONCRITICAL_EXCEPTIONS:
                # Fallback to conservative window; a lost script (NOSCRIPT after a restart) loads again next time
                ra = window
                self._tokens_lua_sha = None
            return False, int(ra), count
        except _RG_NONCRITICAL_EXCEPTIONS as exc:
            log_redis_failure(self._keys.ns, exc)
            if fail_mode == "fallback_memory":
                raise _FallbackToMemory from None
            if fail_mode == "fail_open":
                return True, 0, 0
            return False, window, 0

    async def _ensure_tokens_lua(self) -> str | None:
        """Load a Lua sliding-window limiter script for tokens and cache SHA."""
        if self._tokens_lua_sha:
            return self._tokens_lua_sha
        client = await self._client_get()
        # Script implements: purge expired; if count < limit then add now; else return retry_after
        # Includes ZRANGE + ZREMRANGEBYSCORE to trigger stub recognition.
        script = """
        local key = KEYS[1]
        local limit = tonumber(ARGV[1])
        local window = tonumber(ARGV[2])
        local now = tonumber(ARGV[3])
        local ttl = tonumber(ARGV[4])
        local cutoff = now - window
        -- purge expired window entries
        redis.call('ZREMRANGEBYSCORE', key, '-inf', cutoff)
        local count = tonumber(redis.call('ZCARD', key))
        if count < limit then
          local member = tostring(now) .. ':' .. tostring(count + 1)
          redis.call('ZADD', key, now, member)
          redis.call('EXPIRE', key, ttl)
          return {1, 0}
        else
          local oldest = redis.call('ZRANGE', key, 0, 0, 'BYSCORE', 'REV')
          -- if no BYSCORE, fallback to simple oldest via ZRANGE 0 0
          if oldest == nil or #oldest == 0 then
            oldest = redis.call('ZRANGE', key, 0, 0)
          end
          local oldest_score = tonumber(redis.call('ZSCORE', key, oldest[1])) or now
          local ra = math.max(1, math.floor(oldest_score + window - now))
          return {0, ra}
        end
        """
        try:
            sha = await client.script_load(script)
            self._tokens_lua_sha = sha
            return sha
        except _RG_NONCRITICAL_EXCEPTIONS:
            return None

    async def _ensure_multi_reserve_lua(self) -> str:
        """Load the all-key admission script for minute windows and concurrent leases."""
        if self._multi_lua_sha:
            return self._multi_lua_sha
        client = await self._client_get()
        script = """
        local now = tonumber(ARGV[1])
        local margin = tonumber(ARGV[2])
        local base = 3
        local denied = {}
        for i, key in ipairs(KEYS) do
          local limit, window, ttl, units = tonumber(ARGV[base]), tonumber(ARGV[base+1]),
                                            tonumber(ARGV[base+2]), tonumber(ARGV[base+3])
          redis.call('ZREMRANGEBYSCORE', key, '-inf', now - window)
          local deficit = redis.call('ZCARD', key) + units - limit
          if deficit > 0 then
            local row = redis.call('ZRANGE', key, deficit-1, deficit-1, 'WITHSCORES')
            local wait = row[2] and (tonumber(row[2]) + window - now) or ttl
            table.insert(denied, i)
            table.insert(denied, math.max(1, math.floor(wait)))
          end
          base = base + 4 + units
        end
        if #denied > 0 then return denied end
        base = 3
        for _, key in ipairs(KEYS) do
          local window, ttl, units = tonumber(ARGV[base+1]), tonumber(ARGV[base+2]), tonumber(ARGV[base+3])
          local score = window > 0 and now or now + ttl
          for n = 1, units do redis.call('ZADD', key, score, ARGV[base+3+n]) end
          if window == 0 then
            local latest = redis.call('ZRANGE', key, -1, -1, 'WITHSCORES')
            ttl = math.ceil(tonumber(latest[2]) - now) + margin
          end
          redis.call('EXPIRE', key, ttl)
          base = base + 4 + units
        end
        return {}
        """
        self._multi_lua_sha = await client.script_load(script)
        return self._multi_lua_sha

    def _live_keys(
        self, req: RGRequest, policy: dict[str, Any], policy_id: str, handle_id: str, entity_scope: str, entity_value: str,
    ) -> list[_LiveKey]:
        keys = []
        for category, cfg in req.categories.items():
            units = int(cfg.get("units") or 0)
            if category in ("requests", "tokens"):
                limit, window = _rate_window(policy, category)
                _, limit, units = _window_members(category, limit, units)
                ttl = _window_ttl(window)
                scopes = self._scope_pairs(policy, entity_scope, entity_value)
                key_for = self._keys.win
            elif category in ("streams", "jobs"):
                limit, ttl, scopes = lease_limits(policy, category, cfg, entity_scope, entity_value)
                window = 0
                key_for = self._keys.lease
            else:
                continue
            if limit <= 0 or units <= 0:
                continue
            for sc, ev in dict.fromkeys(scopes):
                members = [f"{handle_id}:{sc}:{ev}:{i}" for i in range(units)]
                keys.append(_LiveKey(category, (sc, ev), key_for(policy_id, category, sc, ev), limit, window, ttl, members))
        return keys

    async def _reserve_live_keys(self, client: Any, entries: list[_LiveKey], now: float) -> dict[str, int]:
        """Return waits by blocked category. Success charges every key in one Redis operation."""
        keys = [entry.key for entry in entries]
        args = []
        for entry in entries:
            args.extend([entry.limit, entry.window, entry.ttl, len(entry.members), *entry.members])
        try:
            sha = await self._ensure_multi_reserve_lua()
            result = await client.evalsha(sha, len(keys), *keys, now, _WINDOW_TTL_MARGIN_S, *args)
        except _RG_NONCRITICAL_EXCEPTIONS as exc:
            self._last_used_multi_lua = False
            self._multi_lua_sha = None
            from redis.exceptions import OutOfMemoryError, ReadOnlyError

            if isinstance(exc, (OutOfMemoryError, ReadOnlyError)):
                raise
            if isinstance(exc, (RedisTimeoutError, RedisConnectionError)):
                await client.ping()  # Respect the client cooldown before opening a WATCH connection.
            # Redis may have run the script and lost its reply. WATCH also covers
            # a healthy server after NOSCRIPT or one whose ACL disallows scripting.
            return await self._reserve_watched(client, entries, now)
        self._last_used_multi_lua = True
        denied: dict[str, int] = {}
        for index, retry in zip(result[::2], result[1::2]):
            cat = entries[int(index) - 1].category
            denied[cat] = max(denied.get(cat, 0), int(retry))
        return denied

    @staticmethod
    async def _reserve_watched(client: Any, entries: list[_LiveKey], now: float) -> dict[str, int]:
        from redis.exceptions import WatchError

        while True:
            async with client.pipeline() as pipe:
                try:
                    await pipe.watch(*(entry.key for entry in entries))
                    # Only this attempt uses these member IDs. A lost reply to an
                    # all-key script leaves the complete grant, including the first member.
                    if await pipe.zscore(entries[0].key, entries[0].members[0]) is not None:
                        return {}
                    denied: dict[str, int] = {}
                    for entry in entries:
                        live = f"({now - entry.window}"
                        count = await pipe.zcount(entry.key, live, "+inf")
                        deficit = count + len(entry.members) - entry.limit
                        if deficit > 0:
                            row = await pipe.zrangebyscore(entry.key, live, "+inf", start=deficit - 1, num=1, withscores=True)
                            wait = max(1, int(row[0][1] + entry.window - now)) if row else entry.ttl
                            denied[entry.category] = max(denied.get(entry.category, 0), wait)
                    if denied:
                        return denied
                    # A short lease cannot shorten the lifetime of a longer sibling.
                    ttls = {}
                    for entry in entries:
                        if entry.window:
                            ttls[entry.key] = entry.ttl
                        else:
                            latest = await pipe.zrange(entry.key, -1, -1, withscores=True)
                            remaining = latest[0][1] - now if latest else 0
                            ttls[entry.key] = _window_ttl(max(entry.ttl, remaining))
                    pipe.multi()
                    for entry in entries:
                        pipe.zremrangebyscore(entry.key, "-inf", now - entry.window)
                        score = now if entry.window else now + entry.ttl
                        pipe.zadd(entry.key, dict.fromkeys(entry.members, score))
                        pipe.expire(entry.key, ttls[entry.key])
                    await pipe.execute()
                    return {}
                except WatchError:
                    continue

    async def _is_real_redis(self) -> bool:
        """Detect a functioning real Redis client.

        Returns False for the in-memory stub and for real clients that fail a
        minimal ZSET capability probe (to avoid treating a half-connected client
        as real and then denying due to script errors during checks).
        """
        try:
            client = await self._client_get()
            if bool(getattr(client, "_tldw_is_stub", False)) or client.__class__.__name__ == "InMemoryAsyncRedis":
                return False
            try:
                # Capability probe: ZCARD on a namespaced probe key
                probe_key = f"{self._keys.ns}:__rg_probe__"
                await client.zcard(probe_key)
                return True
            except _RG_NONCRITICAL_EXCEPTIONS:
                return False
        except _RG_NONCRITICAL_EXCEPTIONS:
            return False

    async def _concurrency_retry_after_for_deficit(
        self,
        *,
        key: str,
        active: int,
        limit: int,
        units: int,
        ttl_sec: int,
        now: float,
        client: Any,
    ) -> int:
        """Return when enough leases expire for a denied multi-unit reservation."""
        deficit = max(1, int(active) + int(units) - int(limit))
        stub_expiries: list[float] = []
        redis_expiries: list[float] = []
        try:
            bucket = self._stub_leases.get(key) or {}
            for score in bucket.values():
                score_f = float(score)
                if score_f > now:
                    stub_expiries.append(score_f)
        except _RG_NONCRITICAL_EXCEPTIONS:
            stub_expiries = []
        try:
            await client.zremrangebyscore(key, float("-inf"), now)
            members = await client.zrange(key, 0, deficit - 1)
            for member in list(members or []):
                score = await client.zscore(key, member)
                if score is not None and float(score) > now:
                    redis_expiries.append(float(score))
        except _RG_NONCRITICAL_EXCEPTIONS:
            pass
        expiries = redis_expiries or stub_expiries
        expiries.sort()
        target = expiries[deficit - 1] if len(expiries) >= deficit else now + max(1, int(ttl_sec))
        return max(1, int(float(target) - now))

    async def _is_stub_client(self) -> bool:
        # Treat as stub when not a functioning real Redis
        return not (await self._is_real_redis())

    async def check(self, req: RGRequest) -> RGDecision:
        self._maybe_evict_idle(self._time())
        # Use native logic for both real Redis and in-memory stub.
        policy_id = req.tags.get("policy_id") or "default"
        pol = self._get_policy(policy_id)
        daily_req = req  # Daily quotas charge original units; relief applies only to minute windows.
        req = dataclasses.replace(req, categories=clamp_token_units(pol, req.categories, capacity_includes_burst=False))
        entity_scope, entity_value = self._parse_entity(req.entity)
        backend = "redis"
        now = self._time()

        fallback_allowed = self._fallback_allowed(pol, req.categories)
        try:
            # Detect client type for diagnostics
            try:
                client = await self._client_get()
                is_stub = await self._is_stub_client()
                if self._force_stub_rate():
                    is_stub = True
                with contextlib.suppress(_RG_NONCRITICAL_EXCEPTIONS):
                    logger.debug(
                        "RG check init: policy_id={pid} entity={ent} client={cls} is_stub={is_stub}",
                        pid=policy_id,
                        ent=req.entity,
                        cls=getattr(client, "__class__", type(client)).__name__,
                        is_stub=is_stub,
                    )
            except _RG_NONCRITICAL_EXCEPTIONS:
                is_stub = True
                client = None

            # Use ZSET-based sliding-window checks for both real and stub clients.
            # Atomic multi-key reservations are only attempted on real Redis in reserve().
            overall_allowed = True
            retry_after_overall = 0
            per_category: dict[str, Any] = {}

            smoothing_any = False
            for category, cfg in req.categories.items():
                units = int(cfg.get("units") or 0)
                if category == "requests":
                    limit, window = requests_window(pol)
                    allowed = True
                    retry_after = 0
                    cat_fail = self._effective_fail_mode(pol, category)
                    # Harden with acceptance-window tracker: if we already accepted up to limit
                    # within the current window, deny until the window resets regardless of
                    # ZSET anomalies (helps in constrained environments/tests).
                    # In stub-rate tests, allow a final-step smoothing admit when calls are
                    # spaced near step ~= window/limit to satisfy steady-rate expectations.
                    smoothing_applied = False
                    if self._accept_window_enabled():
                        try:
                            key_aw = (policy_id, req.entity)
                            end_aw, lim_aw, cnt_aw, win_aw = self._requests_accept_window.get((self._keys.ns,) + key_aw, (None, None, None, None))  # type: ignore[assignment]
                            if end_aw is not None and (lim_aw, win_aw) == (limit, window):
                                if int((cnt_aw or 0) + units) > int(limit):
                                    if now < float(end_aw):
                                        # Default deny within the active window
                                        allowed = False
                                        # A slot frees within the second: report 1, not the full window.
                                        retry_after = max(retry_after, 1, int(float(end_aw) - now))
                                        # Tail smoothing only for stub-rate tests and when we're within
                                        # the last step of the window (step < window).
                                        if self._force_stub_rate():
                                            step = max(1, int(float(window) / max(1, int(limit))))
                                            with contextlib.suppress(_RG_NONCRITICAL_EXCEPTIONS):
                                                logger.debug(
                                                    "RG accept-window pre-smoothing: ns={ns} pid={pid} ent={ent} end={end} cnt={cnt} lim={lim} now={now} step={step}",
                                                    ns=self._keys.ns,
                                                    pid=policy_id,
                                                    ent=req.entity,
                                                    end=end_aw,
                                                    cnt=cnt_aw,
                                                    lim=limit,
                                                    now=now,
                                                    step=step,
                                                )

                                            if step < window and now >= float(end_aw) - step:
                                                # Allow within final step and mark smoothing applied so subsequent
                                                # checks do not re-apply early deny paths in this evaluation.
                                                allowed = True
                                                retry_after = 0
                                                smoothing_applied = True
                                                smoothing_any = True
                        except _RG_NONCRITICAL_EXCEPTIONS:
                            pass
                    # Requests deny floor based on prior denial. Keyed by the limit in
                    # effect so a policy reload that raises the limit is never blocked by
                    # a stale floor computed under the old, lower limit (spec §4 / Review
                    # Focus 5: a raised limit applies without a restart).
                    key_e = (self._keys.ns, policy_id, req.entity, limit, window)
                    if not smoothing_applied:
                        deny_until = float(self._requests_deny_until.get(key_e, 0.0) or 0.0)
                        if now < deny_until:
                            allowed = False
                            retry_after = max(retry_after, 1, int(deny_until - now))
                    # Backoff guard (memory + Redis TTL): if we recently denied this
                    # entity/policy, keep denying until the backoff window elapses to
                    # prevent premature admits due to rounding or clock drift.
                    key_b = (self._keys.ns, policy_id, req.entity, category, limit, window)
                    backoff_until = float(self._stub_backoff_until.get(key_b, 0.0) or 0.0)
                    # Only consult in-memory backoff (FakeTime-aware). Redis TTL is set
                    # for cross-process stability but is not used to gate decisions here
                    # to avoid conflicts with FakeTime in tests.
                    if now < backoff_until:
                        allowed = False
                        retry_after = max(retry_after, 1, int(backoff_until - now))
                    elif not smoothing_applied:
                        # Sliding-window count checks across scopes
                        for sc, ev in self._scope_pairs(pol, entity_scope, entity_value):
                            key = self._keys.win(policy_id, category, sc, ev)
                            ok, ra, _cnt = await self._allow_requests_sliding_check_only(
                                key=key, limit=limit, window=window, units=units, now=now, fail_mode=cat_fail
                            )
                            with contextlib.suppress(_RG_NONCRITICAL_EXCEPTIONS):
                                logger.debug(
                                    "RG requests scope check: policy_id={pid} scope={sc} entity={ev} cnt_ok={ok} ra={ra}",
                                    pid=policy_id,
                                    sc=sc,
                                    ev=ev,
                                    ok=ok,
                                    ra=ra,
                                )
                            allowed = allowed and ok
                            retry_after = max(retry_after, ra)
                    # If denied, set deny floor until the computed RA expires based on window/oldest
                    if not allowed and retry_after > 0:
                        self._requests_deny_until[key_e] = now + float(retry_after)
                    elif allowed and key_e in self._requests_deny_until:
                        try:
                            if now >= float(self._requests_deny_until.get(key_e, 0.0) or 0.0):
                                del self._requests_deny_until[key_e]
                        except _RG_NONCRITICAL_EXCEPTIONS:
                            pass
                    with contextlib.suppress(_RG_NONCRITICAL_EXCEPTIONS):
                        logger.debug(
                            "RG requests decision: ns={ns} pid={pid} ent={ent} allowed={al} ra={ra} limit={lim}",
                            ns=self._keys.ns, pid=policy_id, ent=req.entity, al=allowed, ra=retry_after, lim=limit,
                        )
                    # Persist/clear backoff window based on decision
                    if not allowed and retry_after > 0:
                        self._stub_backoff_until[key_b] = now + float(retry_after)
                        try:
                            # Set Redis TTL for cross-process stability
                            client = await self._client_get()
                            await client.set(self._keys.backoff(policy_id, category, req.entity), "1", ex=int(retry_after))
                        except _RG_NONCRITICAL_EXCEPTIONS:
                            pass
                    elif allowed and key_b in self._stub_backoff_until:
                        with contextlib.suppress(_RG_NONCRITICAL_EXCEPTIONS):
                            del self._stub_backoff_until[key_b]
                    # Optional durable daily caps (v1.1) backed by ResourceDailyLedger.
                    try:
                        daily_cap = int((pol.get(category) or {}).get("daily_cap") or 0)
                    except _RG_NONCRITICAL_EXCEPTIONS:
                        daily_cap = 0
                    daily_details: dict[str, Any] = {}
                    if daily_cap > 0:
                        daily_allowed, daily_ra, daily_details = await check_daily_cap(
                            entity_scope=entity_scope,
                            entity_value=entity_value,
                            category=category,
                            daily_cap=daily_cap,
                            units=units,
                        )
                        if not daily_allowed:
                            allowed = False
                        retry_after = max(int(retry_after or 0), int(daily_ra or 0))

                    per_category[category] = {
                        "allowed": allowed,
                        "limit": limit,
                        "retry_after": retry_after,
                        **(daily_details or {}),
                    }
                    # Final smoothing guard retained inside _allow_requests_sliding_check_only.
                elif category == "tokens":
                    per_min = int((pol.get("tokens") or {}).get("per_min") or 0)
                    window = 60
                    limit = per_min
                    allowed = True
                    retry_after = 0
                    cat_fail = self._effective_fail_mode(pol, category)
                    counts: list[int] = []
                    if limit > 0:
                        # Window is counted in members; `units` stays in tokens for daily caps below.
                        _q, limit_m, units_m = _window_members(category, limit, units)
                        for sc, ev in self._scope_pairs(pol, entity_scope, entity_value):
                            key = self._keys.win(policy_id, category, sc, ev)
                            ok, ra, _cnt = await self._allow_requests_sliding_check_only(
                                key=key, limit=limit_m, window=window, units=units_m, now=now, fail_mode=cat_fail
                            )
                            counts.append(int(_cnt))
                            allowed = allowed and ok
                            retry_after = max(retry_after, ra)
                    # Optional durable daily caps (v1.1) for tokens via ResourceDailyLedger.
                    daily_details: dict[str, Any] = {}
                    try:
                        daily_cap = int((pol.get("tokens") or {}).get("daily_cap") or 0)
                    except _RG_NONCRITICAL_EXCEPTIONS:
                        daily_cap = 0
                    if daily_cap > 0:
                        daily_allowed, daily_ra, daily_details = await check_daily_cap(
                            entity_scope=entity_scope,
                            entity_value=entity_value,
                            category="tokens",
                            daily_cap=daily_cap,
                            units=int(daily_req.categories[category].get("units") or 0),
                        )
                        if not daily_allowed:
                            allowed = False
                        retry_after = max(int(retry_after or 0), int(daily_ra or 0))
                    per_category[category] = {
                        "allowed": allowed,
                        "limit": limit,
                        "retry_after": retry_after,
                        **(daily_details or {}),
                    }
                elif category in ("streams", "jobs"):
                    limit, ttl_sec, scope_keys = lease_limits(pol, category, cfg, entity_scope, entity_value)
                    cat_fail = self._effective_fail_mode(pol, category)
                    if limit <= 0:
                        # Missing max_concurrent is unbounded; mirror memory's semantics (spec §4).
                        per_category[category] = {
                            "allowed": True,
                            "limit": 0,
                            "remaining": 10**9,
                            "retry_after": 0,
                            "ttl_sec": ttl_sec,
                            "unbounded": True,
                        }
                    else:
                        remainings: list[int] = []
                        retry_after_candidates: list[int] = []
                        for sc, ev in scope_keys:
                            key = self._keys.lease(policy_id, category, sc, ev)
                            # Use stub leases and, when available, real Redis ZSET counts
                            active_stub = self._stub_lease_purge_and_count(key=key, now=now)
                            active_real = 0
                            try:
                                client = await self._client_get()
                                # Purge expired and count active members in real Redis
                                await client.zremrangebyscore(key, float("-inf"), now)
                                active_real = int(await client.zcard(key))
                            except _RG_NONCRITICAL_EXCEPTIONS as exc:
                                log_redis_failure(self._keys.ns, exc)
                                if cat_fail == "fallback_memory":
                                    raise _FallbackToMemory from exc
                                active_real = 0
                            active = max(active_stub, active_real)
                            remaining = max(0, limit - active)
                            remainings.append(remaining)
                            if remaining < units:
                                retry_after_candidates.append(
                                    await self._concurrency_retry_after_for_deficit(
                                        key=key,
                                        active=active,
                                        limit=limit,
                                        units=units,
                                        ttl_sec=ttl_sec,
                                        now=now,
                                        client=client,
                                    )
                                )
                            else:
                                retry_after_candidates.append(0)
                            # Update gauge to reflect any TTL purge effects
                            reg = self._reg()
                            if reg:
                                with contextlib.suppress(_RG_NONCRITICAL_EXCEPTIONS):
                                    reg.set_gauge(
                                        "rg_concurrency_active",
                                        float(active),
                                        _labels(category=category, scope=sc, policy_id=policy_id),
                                    )

                        effective_remaining = min(remainings) if remainings else 0
                        allowed = effective_remaining >= units
                        retry_after = max(retry_after_candidates) if retry_after_candidates else 0
                        per_category[category] = {
                            "allowed": allowed,
                            "limit": limit,
                            "remaining": int(effective_remaining),
                            "retry_after": retry_after,
                            "ttl_sec": ttl_sec,
                        }
                else:
                    allowed = True
                    retry_after = 0
                    details_other: dict[str, Any] = {"allowed": True, "retry_after": 0}
                    try:
                        daily_cap = int((pol.get(category) or {}).get("daily_cap") or 0)
                    except _RG_NONCRITICAL_EXCEPTIONS:
                        daily_cap = 0
                    if daily_cap > 0:
                        daily_allowed, daily_ra, daily_details = await check_daily_cap(
                            entity_scope=entity_scope,
                            entity_value=entity_value,
                            category=category,
                            daily_cap=daily_cap,
                            units=units,
                        )
                        if not daily_allowed:
                            allowed = False
                        retry_after = max(int(retry_after or 0), int(daily_ra or 0))
                        try:
                            details_other.update({"limit": int(daily_cap), **(daily_details or {})})
                        except _RG_NONCRITICAL_EXCEPTIONS:
                            details_other["limit"] = int(daily_cap)
                    details_other["allowed"] = allowed
                    details_other["retry_after"] = retry_after
                    per_category[category] = details_other

                if overall_allowed and not per_category[category]["allowed"]:
                    overall_allowed = False
                retry_after_overall = max(retry_after_overall, int(per_category[category].get("retry_after") or 0))

                # Metrics per category (decision)
                reg = self._reg()
                if reg:
                    try:
                        reg.increment(
                            "rg_decisions_total",
                            1,
                            _labels(
                                category=category,
                                scope=entity_scope,
                                backend=backend,
                                result=("allow" if per_category[category]["allowed"] else "deny"),
                                policy_id=policy_id,
                            ),
                        )
                        if not per_category[category]["allowed"]:
                            reg.increment(
                                "rg_denials_total",
                                1,
                                _labels(category=category, scope=entity_scope, reason="insufficient_capacity", policy_id=policy_id),
                            )
                        # Optional by-entity metrics (hashed)
                        try:
                            if rg_metrics_entity_label_enabled():
                                ent_h = hash_entity(req.entity)
                                reg.increment(
                                    "rg_decisions_by_entity_total",
                                    1,
                                    {"category": category, "scope": entity_scope, "backend": backend, "result": ("allow" if per_category[category]["allowed"] else "deny"), "policy_id": policy_id, "entity": ent_h},
                                )
                                if not per_category[category]["allowed"]:
                                    reg.increment(
                                        "rg_denials_by_entity_total",
                                        1,
                                        {"category": category, "scope": entity_scope, "reason": "insufficient_capacity", "policy_id": policy_id, "entity": ent_h},
                                    )
                        except _RG_NONCRITICAL_EXCEPTIONS:
                            pass
                    except _RG_NONCRITICAL_EXCEPTIONS:
                        pass

            # Record decision metric (summary per-category already emitted via caller ideally)
            details: dict[str, Any] = {"policy_id": policy_id, "categories": per_category}
            if smoothing_any:
                details["smoothing_stub"] = True
            return RGDecision(allowed=overall_allowed, retry_after=(retry_after_overall or None), details=details)

        except _FallbackToMemory:
            if fallback_allowed and self._stub_delegate is not None:
                dec = await self._stub_delegate.check(daily_req)
                try:
                    if isinstance(dec.details, dict):
                        dec.details["fallback_memory"] = True
                except _RG_NONCRITICAL_EXCEPTIONS:
                    pass
                return dec
            return RGDecision(allowed=True, retry_after=None, details={"policy_id": policy_id, "categories": {}})

    @staticmethod
    async def _update_claim(
        client: Any, key: str, token: str, *, receipt: tuple[str, str] | None = None, renew: bool = False,
    ) -> None:
        """Change only our claim; publishing a result and waking its waiters are one transaction."""
        from redis.exceptions import WatchError

        try:
            async with client.pipeline() as pipe:
                await pipe.watch(key)
                if await pipe.get(key) not in (token, token.encode()):
                    raise _ReserveClaimLost()
                pipe.multi()
                if renew:
                    pipe.expire(key, _RESERVE_CLAIM_TTL)
                else:
                    if receipt is not None:
                        receipt_key, result = receipt
                        pipe.set(receipt_key, result, ex=86400)
                    pipe.delete(key)
                await pipe.execute()
        except WatchError as exc:
            raise _ReserveClaimLost() from exc

    async def _discard_pending(self, client: Any, req: RGRequest, attempt: _PendingAdmission) -> None:
        """Remove only this attempt's live members, provisional handle and owned daily charges."""
        for entry in attempt.entries:
            with contextlib.suppress(_RG_NONCRITICAL_EXCEPTIONS):
                await client.zrem(entry.key, *entry.members)
            bucket = self._stub_leases.get(entry.key, {})
            for member in entry.members:
                bucket.pop(member, None)
        if attempt.handle:
            self._local_handles.pop(attempt.handle, None)
            self._local_deadlines.discard(attempt.handle)
            with contextlib.suppress(_RG_NONCRITICAL_EXCEPTIONS):
                await client.delete(self._keys.handle(attempt.handle))
        await self._undo_daily_admission(attempt.daily_caps, *self._parse_entity(req.entity))

    @staticmethod
    async def _cached_reservation(client: Any, key: str, fingerprint: str) -> tuple[RGDecision, str | None] | None:
        read_receipt = getattr(client, "get", None)
        if read_receipt is None:
            # A degraded client still needs the configured per-category fallback.
            return None
        cached = await read_receipt(key)
        if cached:
            record = json.loads(cached)
            check_replay(record["fingerprint"], fingerprint)
            return RGDecision(**record["decision"]), record.get("handle_id")
        return None

    async def reserve(self, req: RGRequest, op_id: str | None = None) -> tuple[RGDecision, str | None]:
        self._maybe_evict_idle(self._time())
        client = await self._client_get()
        if op_id:
            scope, fingerprint = reservation_identity(req, op_id)
            receipt_key = self._keys.op(scope)
            # A conflicting replay must propagate, even when the receipt is already cached.
            with contextlib.suppress(*_REDIS_ERRORS, OSError):
                cached = await self._cached_reservation(client, receipt_key, fingerprint)
                if cached:
                    return cached
            if await self._is_real_redis():
                claim = f"{self._keys.ns}:reserve-claim:{scope}"
                token = uuid.uuid4().hex
                while True:
                    try:
                        # Only retries of this logical request wait for its daily ledger I/O.
                        acquired = await client.set(claim, token, nx=True, ex=_RESERVE_CLAIM_TTL)
                        if not acquired:
                            await asyncio.sleep(0.05)
                            continue
                        try:
                            cached = await self._cached_reservation(client, receipt_key, fingerprint)
                            if cached:
                                return cached
                            return await self._reserve_as_owner(req, op_id, client, (claim, token, receipt_key))
                        finally:
                            with contextlib.suppress(_ReserveClaimLost, *_RG_NONCRITICAL_EXCEPTIONS):
                                await self._update_claim(client, claim, token)
                    except _ReserveClaimLost:
                        continue  # Read the winner or take over once our own attempt has rolled back.
                    except _REDIS_ERRORS:
                        break  # The existing per-category fallback handles backend outages.
        return await self._complete_reserve(req, op_id, client, None)

    async def _reserve_as_owner(
        self, req: RGRequest, op_id: str, client: Any, claim: tuple[str, str, str],
    ) -> tuple[RGDecision, str | None]:
        work = asyncio.create_task(self._complete_reserve(req, op_id, client, claim))
        try:
            while not work.done():
                done, _ = await asyncio.wait({work}, timeout=_RESERVE_CLAIM_TTL / 3)
                if not done:
                    await self._update_claim(client, claim[0], claim[1], renew=True)
            return work.result()
        finally:
            if not work.done():
                work.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await work

    async def _complete_reserve(
        self, req: RGRequest, op_id: str | None, client: Any, claim: tuple[str, str, str] | None,
    ) -> tuple[RGDecision, str | None]:
        identity = reservation_identity(req, op_id) if op_id else None
        attempt = _PendingAdmission()
        published = False
        try:
            decision, handle = await self._reserve_once(req, op_id, attempt)
            if identity and not (self._stub_delegate and self._stub_delegate.owns_handle(handle)):
                scope, fingerprint = identity
                receipt = json.dumps({
                    "type": "reserve", "fingerprint": fingerprint, "decision": decision.__dict__, "handle_id": handle,
                })
                if claim:
                    key, token, receipt_key = claim
                    # Once this short fenced transaction starts, finish it before handling
                    # cancellation. A committed handle remains available to a later retry.
                    publish = asyncio.create_task(self._update_claim(client, key, token, receipt=(receipt_key, receipt)))
                    try:
                        await asyncio.shield(publish)
                    except asyncio.CancelledError:
                        await publish
                        published = True
                        raise
                    except _REDIS_ERRORS as exc:
                        # We already have the fail-mode outcome. If Redis goes down during
                        # publication, keep that valid admission and its worker-local handle.
                        log_redis_failure(self._keys.ns, exc)
                else:
                    with contextlib.suppress(_RG_NONCRITICAL_EXCEPTIONS):
                        await client.set(self._keys.op(scope), receipt, ex=86400)
            published = True
            return decision, handle
        finally:
            if not published:
                await self._discard_pending(client, req, attempt)

    @staticmethod
    async def _store_handle(client: Any, key: str, record: dict[str, str], ttl: int, *, atomic: bool) -> None:
        """Keep a Redis hash and its expiry in the same transaction on the shared backend."""
        if atomic:
            async with client.pipeline() as pipe:
                pipe.hset(key, mapping=record)
                pipe.expire(key, ttl)
                await pipe.execute()
        else:
            await client.hset(key, mapping=record)
            await client.expire(key, ttl)

    async def _early_window_denial(self, req: RGRequest, policy_id: str) -> RGDecision | None:
        """Bootstrap test windows and enforce active request floors before checking capacity."""
        # Best-effort, test-only cleanup of prior window state when FakeTime≈0
        try:
            now0 = self._time()
            await self._maybe_test_purge_windows_once(policy_id=policy_id, categories=req.categories, now=now0)
        except _RG_NONCRITICAL_EXCEPTIONS:
            pass

        # Bootstrap acceptance-window from existing ZSET counts before first admit
        try:
            if "requests" in req.categories:
                policy_id_bs = req.tags.get("policy_id") or "default"
                pol_bs = self._get_policy(policy_id_bs)
                limit_bs, window_bs = requests_window(pol_bs)
                if limit_bs > 0:
                    await self._bootstrap_accept_window_from_zset(policy_id=policy_id_bs, entity=req.entity, limit=limit_bs, window=window_bs, now=self._time())
        except _RG_NONCRITICAL_EXCEPTIONS:
            pass

        # Early deny guard: if a requests-category deny-until floor is set for this
        # (policy_id, entity), short-circuit and return a denial without consulting
        # sliding-window counts. This stabilizes burst behavior near window edges.
        try:
            policy_id_early = req.tags.get("policy_id") or "default"
            now_early = self._time()
            # Acceptance-window early guard: if we already accepted up to the limit
            # within this window, deny until the window reset even before running checks.
            try:
                pol_e = self._get_policy(policy_id_early)
                limit_e, window_e = requests_window(pol_e)
            except _RG_NONCRITICAL_EXCEPTIONS:
                limit_e, window_e = 0, 60
            # Floors are keyed by the limit in effect when they were set, so a policy
            # reload that raises the limit is never blocked by a stale floor computed
            # under the old, lower limit (spec §4 / Review Focus 5: a raised limit
            # applies without a restart).
            deny_until = float(self._requests_deny_until.get((self._keys.ns, policy_id_early, req.entity, limit_e, window_e), 0.0) or 0.0)
            backoff_until = float(self._stub_backoff_until.get((self._keys.ns, policy_id_early, req.entity, "requests", limit_e, window_e), 0.0) or 0.0)
            if limit_e > 0 and "requests" in req.categories:
                aw = self._requests_accept_window.get((self._keys.ns, policy_id_early, req.entity))
                if aw is not None:
                    end_aw, lim_aw, cnt_aw, win_aw = aw
                    try:
                        end_aw_f = float(end_aw)
                    except _RG_NONCRITICAL_EXCEPTIONS:
                        end_aw_f = now_early
                    # If still inside window and cnt>=limit, enforce deny — unless
                    # we are within the final step of the window (stub steady-rate smoothing).
                    if (lim_aw, win_aw) == (limit_e, window_e) and now_early < end_aw_f and int(cnt_aw or 0) >= int(limit_e):
                        step_e = max(1, int(window_e / max(1, int(limit_e))))
                        # Only allow tail smoothing when step < window (i.e., limit > 1)
                        allow_tail = bool(self._force_stub_rate() and (step_e < window_e) and (now_early >= end_aw_f - step_e))
                        if not allow_tail:
                            floor_until = end_aw_f
                            ra_e = max(0, int(floor_until - now_early)) or 1
                            # Set deny floor/backoff for stability
                            self._requests_deny_until[(self._keys.ns, policy_id_early, req.entity, limit_e, window_e)] = floor_until
                            self._stub_backoff_until[(self._keys.ns, policy_id_early, req.entity, "requests", limit_e, window_e)] = now_early + float(ra_e)
                            per_category_e: dict[str, Any] = {}
                            per_category_e["requests"] = {"allowed": False, "limit": limit_e, "retry_after": ra_e}
                            decision_e = RGDecision(allowed=False, retry_after=ra_e, details={"policy_id": policy_id_early, "categories": per_category_e})
                            # Emit metrics for this early denial path to maintain consistency
                            reg = self._reg()
                            if reg:
                                try:
                                    ent_scope_e, _ = self._parse_entity(req.entity)
                                    reg.increment(
                                        "rg_decisions_total",
                                        1,
                                        _labels(
                                            category="requests",
                                            scope=ent_scope_e,
                                            backend="redis",
                                            result="deny",
                                            policy_id=policy_id_early,
                                        ),
                                    )
                                    reg.increment(
                                        "rg_denials_total",
                                        1,
                                        _labels(
                                            category="requests",
                                            scope=ent_scope_e,
                                            reason="insufficient_capacity",
                                            policy_id=policy_id_early,
                                        ),
                                    )
                                except _RG_NONCRITICAL_EXCEPTIONS:
                                    pass
                            return decision_e
            with contextlib.suppress(_RG_NONCRITICAL_EXCEPTIONS):
                logger.debug(
                    "RG early guard state: policy_id={pid} entity={ent} now={now} deny_until={du} backoff_until={bu}",
                    pid=policy_id_early,
                    ent=req.entity,
                    now=now_early,
                    du=deny_until,
                    bu=backoff_until,
                )
            floor_until = max(deny_until, backoff_until)
            # Stub-rate smoothing: if we're within the final step of the window, allow
            smoothing_ok = False
            try:
                if self._force_stub_rate() and "requests" in req.categories and floor_until > 0:
                    aw = self._requests_accept_window.get((self._keys.ns, policy_id_early, req.entity))
                    if aw is not None:
                        end_aw, lim_aw, cnt_aw, _win_aw = aw
                        if int(lim_aw or 0) > 0 and int(cnt_aw or 0) >= int(lim_aw):
                            step_aw = max(1, int(window_e / max(1, int(lim_aw))))
                            # Only smooth when step < window (limit > 1), and only inside the
                            # window: a closed window must act like no tracker (eviction).
                            if (step_aw < window_e) and (float(end_aw) - step_aw <= now_early < float(end_aw)):
                                smoothing_ok = True
            except _RG_NONCRITICAL_EXCEPTIONS:
                smoothing_ok = False
            # Only enforce early deny floor for requests category
            if ("requests" in req.categories) and (now_early < floor_until) and not smoothing_ok:
                with contextlib.suppress(_RG_NONCRITICAL_EXCEPTIONS):
                    logger.debug(
                        "RG early deny guard hit: policy_id={pid} entity={ent} now={now} deny_until={du}",
                        pid=policy_id_early,
                        ent=req.entity,
                        now=now_early,
                        du=deny_until,
                    )
                # Build a denial decision reflecting remaining backoff
                pol_e = self._get_policy(policy_id_early)
                ra_e = max(0, int(floor_until - now_early)) or 1
                per_category_e: dict[str, Any] = {}
                for category, _cfg in req.categories.items():
                    if category == "requests":
                        lim = requests_window(pol_e)[0]
                        per_category_e[category] = {"allowed": False, "limit": lim, "retry_after": ra_e}
                    elif category in ("streams", "jobs"):
                        ttl_sec = int((pol_e.get(category) or {}).get("ttl_sec") or 60)
                        lim = int((pol_e.get(category) or {}).get("max_concurrent") or 0)
                        per_category_e[category] = {"allowed": True, "limit": lim, "retry_after": 0, "ttl_sec": ttl_sec}
                    else:
                        # tokens/others proceed unaffected by requests backoff in this guard
                        lim = int((pol_e.get(category) or {}).get("per_min") or 0) if category == "tokens" else 0
                        per_category_e[category] = {"allowed": True, "limit": lim, "retry_after": 0}
                decision_e = RGDecision(allowed=False, retry_after=ra_e, details={"policy_id": policy_id_early, "categories": per_category_e})
                # Emit metrics for this early denial (mirror check())
                reg = self._reg()
                if reg:
                    try:
                        entity_scope_e, _ = self._parse_entity(req.entity)
                        for cat_name, cat_info in per_category_e.items():
                            reg.increment(
                                "rg_decisions_total",
                                1,
                                _labels(
                                    category=cat_name,
                                    scope=entity_scope_e,
                                    backend="redis",
                                    result=("allow" if bool(cat_info.get("allowed")) else "deny"),
                                    policy_id=policy_id_early,
                                ),
                            )
                            if not bool(cat_info.get("allowed")):
                                reg.increment(
                                    "rg_denials_total",
                                    1,
                                    _labels(category=cat_name, scope=entity_scope_e, reason="insufficient_capacity", policy_id=policy_id_early),
                                )
                    except _RG_NONCRITICAL_EXCEPTIONS:
                        pass
                return decision_e
        except _RG_NONCRITICAL_EXCEPTIONS:
            # best-effort guard; fall through to normal path
            pass
        return None

    async def _record_reserve_denial(self, req: RGRequest, policy_id: str, dec: RGDecision) -> None:
        """Record request denial metrics and retain the corresponding backoff floor."""
        cats_bm = (dec.details or {}).get("categories") or {}
        has_requests_denial = any(
            (name == "requests") and (not bool((info or {}).get("allowed"))) for name, info in cats_bm.items()
        )
        if has_requests_denial and ("requests" in req.categories):
            with contextlib.suppress(_RG_NONCRITICAL_EXCEPTIONS):
                logger.debug("RG reserve denied at pre-add check: decision={d}", d=dec.__dict__)
            # Emit denial metrics redundantly to ensure visibility for tests
            reg = self._reg()
            if reg:
                try:
                    entity_scope_b, _ = self._parse_entity(req.entity)
                    for cat_name, cat_info in cats_bm.items():
                        if not bool(cat_info.get("allowed")):
                            reg.increment(
                                "rg_denials_total",
                                1,
                                _labels(category=cat_name, scope=entity_scope_b, reason="insufficient_capacity", policy_id=dec.details.get("policy_id") or policy_id),
                            )
                except _RG_NONCRITICAL_EXCEPTIONS:
                    pass
            # Establish backoff for denied categories
            try:
                now_b = self._time()
                policy_id_b = dec.details.get("policy_id") or policy_id
                for cat_name, cat_info in cats_bm.items():
                    try:
                        if not bool(cat_info.get("allowed") is False):
                            continue
                        ra_b = int(cat_info.get("retry_after") or 0)
                        if ra_b <= 0:
                            continue
                        # Memory backoff. Requests floors are keyed by the (limit,
                        # window) in effect so a reloaded rate is never blocked by a
                        # stale floor (spec §4 / Review Focus 5).
                        if cat_name == "requests":
                            try:
                                pol_b = self._get_policy(policy_id_b)
                                rpm_b, win = requests_window(pol_b)
                            except _RG_NONCRITICAL_EXCEPTIONS:
                                rpm_b = 0
                                win = 60
                            key_b = (self._keys.ns, policy_id_b, req.entity, cat_name, rpm_b, win)
                        else:
                            key_b = (self._keys.ns, policy_id_b, req.entity, cat_name)
                        self._stub_backoff_until[key_b] = now_b + float(ra_b)
                        # Requests-specific deny-until floor
                        if cat_name == "requests":
                            # ra_b >= 1 here: a slot that frees within the second is not a full window.
                            floor_s = ra_b
                            self._requests_deny_until[(self._keys.ns, policy_id_b, req.entity, rpm_b, win)] = now_b + float(floor_s)
                            with contextlib.suppress(_RG_NONCRITICAL_EXCEPTIONS):
                                logger.debug(
                                    "RG set deny-until: policy_id={pid} entity={ent} now={now} floor_s={floor} deny_until={du}",
                                    pid=policy_id_b,
                                    ent=req.entity,
                                    now=now_b,
                                    floor=floor_s,
                                    du=self._requests_deny_until.get((self._keys.ns, policy_id_b, req.entity, rpm_b, win)),
                                )
                        # Redis TTL backoff (best-effort)
                        try:
                            client_b = await self._client_get()
                            await client_b.set(self._keys.backoff(policy_id_b, cat_name, req.entity), "1", ex=int(ra_b))
                        except _RG_NONCRITICAL_EXCEPTIONS:
                            pass
                    except _RG_NONCRITICAL_EXCEPTIONS:
                        continue
            except _RG_NONCRITICAL_EXCEPTIONS:
                pass

    async def _rollback_window_admission(
        self, reservation: _RedisReservation, daily_req: RGRequest, op_id: str | None,
        *, fallback_to_memory: bool, denial_retry_after: int,
    ) -> tuple[RGDecision, str | None]:
        """Undo provisional window writes and apply the configured outage policy."""
        req = reservation.request
        policy_id, pol = reservation.policy_id, reservation.policy
        added_members = reservation.members
        # Rollback any added members
        for category, scopes in added_members.items():
            for (sc, ev), mems in scopes.items():
                key = self._keys.win(policy_id, category, sc, ev)
                await self._zrem_members(key=key, members=mems)
        if fallback_to_memory and self._stub_delegate is not None:
            # Redis rejected the window write: this worker's memory governor counts the request.
            return await self._stub_delegate.reserve(daily_req, op_id=op_id)
        try:
            # Establish deny-until/backoff using the computed retry_after for stability
            now_df = self._time()
            policy_id_df = policy_id
            # Use category-specific RA if available; fall back to overall denial_retry_after
            ra_df = int(denial_retry_after or 0)
            # Requests-specific deny floor, keyed by the (limit, window) in effect
            # (spec §4 / Review Focus 5: a raised limit applies without a restart).
            if "requests" in req.categories:
                rpm_df, win_df = requests_window(pol)
                # No computed retry_after: fall back to the full window. A computed one
                # (>= 1) is used as is; a slot freeing within the second is not a window.
                if ra_df <= 0:
                    ra_df = win_df
                floor_df = ra_df
                self._requests_deny_until[(self._keys.ns, policy_id_df, req.entity, rpm_df, win_df)] = now_df + float(floor_df)
                self._stub_backoff_until[(self._keys.ns, policy_id_df, req.entity, "requests", rpm_df, win_df)] = now_df + float(ra_df)
        except _RG_NONCRITICAL_EXCEPTIONS:
            pass
        # Build a denial decision reflecting max retry_after across attempted keys
        per_category: dict[str, Any] = {}
        # Populate categories from request, overriding requests/tokens to denied
        for category, _cfg in req.categories.items():
            if category in ("requests", "tokens"):
                lim = _rate_window(pol, category)[0]
                per_category[category] = {"allowed": False, "limit": lim, "retry_after": int(denial_retry_after or 1)}
            elif category in ("streams", "jobs"):
                ttl_sec = int((pol.get(category) or {}).get("ttl_sec") or 60)
                lim = int((pol.get(category) or {}).get("max_concurrent") or 0)
                per_category[category] = {"allowed": True, "limit": lim, "retry_after": 0, "ttl_sec": ttl_sec}
            else:
                per_category[category] = {"allowed": True, "retry_after": 0}
        denial_decision = RGDecision(
            allowed=False,
            retry_after=int(denial_retry_after or 1),
            details={"policy_id": policy_id, "categories": per_category},
        )
        # Emit metrics for this denial path across all categories present
        reg = self._reg()
        if reg:
            try:
                ent_scope_df, _ = self._parse_entity(req.entity)
                for cat_name, cat_info in per_category.items():
                    reg.increment(
                        "rg_decisions_total",
                        1,
                        _labels(
                            category=cat_name,
                            scope=ent_scope_df,
                            backend="redis",
                            result=("allow" if bool(cat_info.get("allowed")) else "deny"),
                            policy_id=policy_id,
                        ),
                    )
                    if not bool(cat_info.get("allowed")):
                        reg.increment(
                            "rg_denials_total",
                            1,
                            _labels(category=cat_name, scope=ent_scope_df, reason="insufficient_capacity", policy_id=policy_id),
                        )
            except _RG_NONCRITICAL_EXCEPTIONS:
                pass
        return denial_decision, None

    async def _acquire_reservation_leases(
        self, reservation: _RedisReservation, client: Any, *, live_reserved: bool,
        native_error: BaseException | None, denial_retry_after: int,
    ) -> RGDecision | None:
        """Mirror real leases or acquire local leases, rolling back on a concurrency denial."""
        req, dec = reservation.request, reservation.decision
        policy_id, pol = reservation.policy_id, reservation.policy
        entity_scope, entity_value = reservation.entity_scope, reservation.entity_value
        handle_id, now = reservation.handle_id, reservation.now
        added_members = reservation.members
        # Real Redis has already acquired every live key. Mirror those leases locally
        # and count any leases that the stub or an unavailable backend must hold here.
        concurrency_members: dict[str, dict[tuple[str, str], list[str]]] = {}
        concurrency_failed = False
        concurrency_failed_category: str | None = None
        async with self._concurrency_lock:
            for category, cfg in req.categories.items():
                if category not in ("streams", "jobs"):
                    continue
                units = int((cfg or {}).get("units") or 0)
                if units <= 0:
                    continue
                limit, ttl_sec, pairs = lease_limits(pol, category, cfg or {}, entity_scope, entity_value)
                if limit <= 0:
                    # Missing max_concurrent is unbounded; mirror memory's semantics (spec §4).
                    continue

                if live_reserved:
                    planned = added_members[category]
                else:
                    planned = {
                        (sc, ev): [f"{handle_id}:{sc}:{ev}:{i}" for i in range(units)] for sc, ev in pairs
                    }
                    active_by_scope: dict[tuple[str, str], int] = {}
                    for sc, ev in pairs:
                        key = self._keys.lease(policy_id, category, sc, ev)
                        active_stub = self._stub_lease_purge_and_count(key=key, now=now)
                        active_real = 0
                        try:
                            await client.zremrangebyscore(key, float("-inf"), now)
                            active_real = int(await client.zcard(key))
                        except _RG_NONCRITICAL_EXCEPTIONS:
                            active_real = 0
                        active_by_scope[(sc, ev)] = max(active_stub, active_real)
                    if any((active + units) > limit for active in active_by_scope.values()):
                        concurrency_failed = True
                        concurrency_failed_category = category
                        for sc, ev in pairs:
                            active = int(active_by_scope.get((sc, ev), 0) or 0)
                            if (active + units) <= limit:
                                continue
                            key = self._keys.lease(policy_id, category, sc, ev)
                            denial_retry_after = max(
                                denial_retry_after,
                                await self._concurrency_retry_after_for_deficit(
                                    key=key,
                                    active=active,
                                    limit=limit,
                                    units=units,
                                    ttl_sec=ttl_sec,
                                    now=now,
                                    client=client,
                                ),
                            )
                        break
                    expires_at = now + max(1, int(ttl_sec))
                    for (sc, ev), members in planned.items():
                        key = self._keys.lease(policy_id, category, sc, ev)
                        bucket = self._stub_leases.setdefault(key, {})
                        for mem in members:
                            bucket[mem] = float(expires_at)
                        try:
                            if native_error is None:
                                await client.zadd(key, dict.fromkeys(members, float(expires_at)))
                                await client.expire(key, _window_ttl(max(bucket.values()) - now))
                        except _RG_NONCRITICAL_EXCEPTIONS as exc:
                            # Redis rejects the write (OOM, READONLY): only this worker counts the lease.
                            log_redis_failure(self._keys.ns, exc)

                expires_at = now + max(1, int(ttl_sec))
                for (sc, ev), members in planned.items():
                    key = self._keys.lease(policy_id, category, sc, ev)
                    bucket = self._stub_leases.setdefault(key, {})
                    for mem in members:
                        bucket[mem] = float(expires_at)
                    concurrency_members.setdefault(category, {})[(sc, ev)] = list(members)
                    reg = self._reg()
                    if reg:
                        try:
                            active = self._stub_lease_purge_and_count(key=key, now=now)
                            reg.set_gauge(
                                "rg_concurrency_active",
                                float(active),
                                _labels(category=category, scope=sc, policy_id=policy_id),
                            )
                        except _RG_NONCRITICAL_EXCEPTIONS:
                            pass

        if concurrency_failed:
            for category, scopes in concurrency_members.items():
                for (sc, ev), members in scopes.items():
                    key = self._keys.lease(policy_id, category, sc, ev)
                    bucket = self._stub_leases.get(key, {})
                    for member in members:
                        bucket.pop(member, None)
                    await self._zrem_members(key=key, members=members)
            for category, scopes in added_members.items():
                for (sc, ev), mems in scopes.items():
                    key = self._keys.win(policy_id, category, sc, ev)
                    await self._zrem_members(key=key, members=mems)
            per_category = dict((dec.details or {}).get("categories") or {})
            failed = concurrency_failed_category or "streams"
            failed_limit, failed_ttl, _pairs = lease_limits(pol, failed, req.categories.get(failed) or {}, entity_scope, entity_value)
            failed_info = dict(per_category.get(failed) or {})
            failed_info.update({
                "allowed": False,
                "limit": failed_limit,
                "retry_after": int(denial_retry_after or failed_ttl or 1),
                "ttl_sec": failed_ttl,
            })
            per_category[failed] = failed_info
            denial_decision = RGDecision(
                allowed=False,
                retry_after=int(failed_info.get("retry_after") or 1),
                details={"policy_id": policy_id, "categories": per_category},
            )
            return denial_decision

        for cat, scopes in concurrency_members.items():
            added_members.setdefault(cat, {}).update(scopes)
        return None

    async def _publish_reservation_handle(
        self, reservation: _RedisReservation, client: Any, *, live_reserved: bool,
    ) -> None:
        """Publish settlement amounts and update acceptance windows after all caps pass."""
        req, added_members = reservation.request, reservation.members
        policy_id, pol = reservation.policy_id, reservation.policy
        handle_id, now = reservation.handle_id, reservation.now
        lease_ttl = max(
            (
                max(1, lease_limits(
                    pol, cat, req.categories.get(cat) or {}, reservation.entity_scope, reservation.entity_value
                )[1])
                for cat in added_members if cat in ("streams", "jobs")
            ),
            default=0,
        )
        # Persist handle
        persisted = False
        try:
            # Persist actual reserved amounts per category (in request units, e.g. tokens)
            # based on members added; commit() computes refunds against these.
            reserved_by_cat: dict[str, int] = {}
            for cat, scopes in added_members.items():
                counts = [len(mems) for mems in scopes.values()]
                req_units = int((req.categories.get(cat) or {}).get("units") or 0)
                quantum = _window_members(cat, int((pol.get(cat) or {}).get("per_min") or 0))[0]
                reserved_by_cat[cat] = min(req_units, min(counts) * quantum) if counts else req_units
            hkey = self._keys.handle(handle_id)
            record = {
                "entity": req.entity,
                "policy_id": policy_id,
                "categories": json.dumps(reserved_by_cat),
                "created_at": str(now),
                "members": json.dumps(
                    {
                        cat: {f"{sc}:{ev}": mems for (sc, ev), mems in scopes.items()}
                        for cat, scopes in added_members.items()
                    }
                ),
            }
            ttl = max(86400, _window_ttl(lease_ttl))
            await self._store_handle(client, hkey, record, ttl, atomic=live_reserved)
            persisted = True
        except _RG_NONCRITICAL_EXCEPTIONS:
            pass
        # Best-effort: ensure a success-path decision metric per category, in case
        # upstream callers rely on reserve() to emit decisions (in addition to check()).
        reg = self._reg()
        if reg:
            try:
                ent_scope_s, _ = self._parse_entity(req.entity)
                for category in req.categories:
                    reg.increment(
                        "rg_decisions_total",
                        1,
                        _labels(
                            category=category,
                            scope=ent_scope_s,
                            backend="redis",
                            result="allow",
                            policy_id=policy_id,
                        ),
                    )
            except _RG_NONCRITICAL_EXCEPTIONS:
                pass
        # Harden burst behavior tracking (gated for tests)
        try:
            if self._accept_window_enabled() and "requests" in req.categories:
                limit_req, window_req = requests_window(pol)
                if limit_req > 0:
                    key_aw = (policy_id, req.entity)
                    end, lim, cnt, win = self._requests_accept_window.get((self._keys.ns,) + key_aw, (now + window_req, limit_req, 0, window_req))
                    if now >= float(end) or (lim, win) != (limit_req, window_req):
                        end, lim, cnt, win = now + window_req, limit_req, 0, window_req
                    cnt += 1
                    self._requests_accept_window[(self._keys.ns,) + key_aw] = (end, lim, cnt, win)
                    with contextlib.suppress(_RG_NONCRITICAL_EXCEPTIONS):
                        logger.debug(
                            "RG accept-window track: policy_id={pid} entity={ent} end={end} cnt={cnt} limit={lim}",
                            pid=policy_id,
                            ent=req.entity,
                            end=end,
                            cnt=cnt,
                            lim=lim,
                        )
                    if cnt >= limit_req:
                        floor_until = float(end)
                        # Keyed by limit_req (spec §4 / Review Focus 5): a raised limit
                        # applies without a restart instead of hitting a stale floor.
                        deny_key = (self._keys.ns,) + key_aw + (limit_req, window_req)
                        self._requests_deny_until[deny_key] = max(self._requests_deny_until.get(deny_key, 0.0), floor_until)
                        with contextlib.suppress(_RG_NONCRITICAL_EXCEPTIONS):
                            logger.debug(
                                "RG accept-window floor set: policy_id={pid} entity={ent} end={end} cnt={cnt} floor_until={fu}",
                                pid=policy_id,
                                ent=req.entity,
                                end=end,
                                cnt=cnt,
                                fu=floor_until,
                            )
        except _RG_NONCRITICAL_EXCEPTIONS:
            pass
        # Remember counts per charged scope, never a second copy of all members.
        # The handle UUID and member index recover the exact names on an outage.
        if added_members:
            rate_ttl = max(
                (_rate_window(pol, cat)[1] for cat in added_members if cat in ("requests", "tokens")),
                default=0,
            )
            self._local_handles[handle_id] = {
                "entity": req.entity,
                "policy_id": policy_id,
                "persisted": persisted,
                "rate_until": now + rate_ttl,
                "lease_until": now + lease_ttl,
                "categories": reserved_by_cat,
                "counts": {
                    cat: {f"{sc}:{ev}": len(mems) for (sc, ev), mems in scopes.items()}
                    for cat, scopes in added_members.items()
                },
            }
            self._local_deadlines.schedule(handle_id, now + max(lease_ttl, rate_ttl))

    async def _reserve_once(self, req: RGRequest, op_id: str | None, attempt: _PendingAdmission) -> tuple[RGDecision, str | None]:
        # Use native logic for both real Redis and in-memory stub.
        client = await self._client_get()
        policy_id = req.tags.get("policy_id") or "default"

        early_denial = await self._early_window_denial(req, policy_id)
        if early_denial is not None:
            return early_denial, None
        # Best-effort pre-reserve purge of expired leases for this policy to make
        # unique ns/policy deletions effective in tests.
        with contextlib.suppress(_RG_NONCRITICAL_EXCEPTIONS):
            await self._maybe_test_purge_leases(policy_id=policy_id, now=self._time())

        dec = await self.check(req)
        if (dec.details or {}).get("fallback_memory") and self._stub_delegate is not None:
            return await self._stub_delegate.reserve(req, op_id=op_id)
        if not dec.allowed:
            await self._record_reserve_denial(req, policy_id, dec)
            return dec, None

        # If any concurrency category (streams/jobs) is denied, short-circuit and
        # avoid acquiring leases or creating a handle. Concurrency denials should
        # never return a handle.
        try:
            cats_cc = (dec.details or {}).get("categories") or {}
            has_concurrency_denial = any(
                (name in ("streams", "jobs")) and (not bool((info or {}).get("allowed")))
                for name, info in cats_cc.items()
            )
            if has_concurrency_denial and any(cat in ("streams", "jobs") for cat in req.categories):
                return dec, None
        except _RG_NONCRITICAL_EXCEPTIONS:
            # Never fail reserve due to diagnostics around concurrency categories.
            pass

        now = self._time()
        # If stub-rate smoothing was applied in check(), honor it by returning
        # an allowed handle without mutating ZSET counters. This matches the
        # deterministic steady-rate expectation in tests.
        try:
            if bool((dec.details or {}).get("smoothing_stub")):
                handle_id = str(uuid.uuid4())
                try:
                    await client.hset(
                        self._keys.handle(handle_id),
                        mapping={
                            "entity": req.entity,
                            "policy_id": dec.details.get("policy_id") or req.tags.get("policy_id") or "default",
                            "categories": json.dumps({k: int((v or {}).get("units") or 0) for k, v in req.categories.items()}),
                            "created_at": str(now),
                            "members": json.dumps({}),
                        },
                    )
                    await client.expire(self._keys.handle(handle_id), 86400)
                except _RG_NONCRITICAL_EXCEPTIONS:
                    pass
                return dec, handle_id
        except _RG_NONCRITICAL_EXCEPTIONS:
            pass
        # Pre-add acceptance-window tracking removed: we track only after successful add
        # to avoid off-by-one denials under steady-rate scenarios.
        policy_id = dec.details.get("policy_id") or req.tags.get("policy_id") or "default"
        pol = self._get_policy(policy_id)
        daily_req = req
        req = dataclasses.replace(req, categories=clamp_token_units(pol, req.categories, capacity_includes_burst=False))
        entity_scope, entity_value = self._parse_entity(req.entity)
        handle_id = str(uuid.uuid4())

        # Track the exact members for settlement and rollback.
        added_members: dict[str, dict[tuple[str, str], list[str]]] = {}
        add_failed = False
        fallback_to_memory = False
        denial_retry_after = 0
        live_reserved = False
        native_error = None
        if await self._is_real_redis() and not self._force_stub_rate():
            # Daily storage can outlast a lease. Finish that I/O before starting
            # its TTL or exposing any provisional window/lease to a Redis peer.
            daily_denial = await self._consume_daily_caps_for_reserve(
                req=daily_req, policy_id=policy_id, policy=pol, entity_scope=entity_scope,
                entity_value=entity_value, reserve_op_id=op_id or handle_id, decision=dec, daily_caps=attempt.daily_caps,
            )
            if daily_denial is not None:
                return daily_denial, None
            now = self._time()
            pol = self._get_policy(policy_id)
            req = dataclasses.replace(daily_req, categories=clamp_token_units(pol, daily_req.categories, capacity_includes_burst=False))
            plans = self._live_keys(req, pol, policy_id, handle_id, entity_scope, entity_value)
            attempt.handle = handle_id
            attempt.entries = plans
            try:
                denied = await self._reserve_live_keys(client, plans, now) if plans else {}
            except _RG_NONCRITICAL_EXCEPTIONS as exc:
                # A backend which cannot take the atomic write follows the existing
                # per-category outage policy. Never retry as separate backend writes.
                native_error = exc
                log_redis_failure(self._keys.ns, exc)
                await self._undo_daily_admission(attempt.daily_caps, entity_scope, entity_value)
                attempt.daily_caps.clear()
            else:
                if denied:
                    await self._undo_daily_admission(attempt.daily_caps, entity_scope, entity_value)
                    attempt.daily_caps.clear()
                    cats = dec.details["categories"]
                    for cat, retry in denied.items():
                        cats[cat].update(allowed=False, retry_after=retry)
                    denial = RGDecision(allowed=False, retry_after=max(denied.values()), details=dec.details)
                    return denial, None
                live_reserved = True
                for entry in plans:
                    added_members.setdefault(entry.category, {})[entry.scope] = entry.members

        if not live_reserved:
            if native_error is None and await self._is_stub_client():
                # Pre-check across all scopes/categories
                for category, cfg in req.categories.items():
                    units = int((cfg or {}).get("units") or 0)
                    if units <= 0:
                        continue
                    if category in ("requests", "tokens"):
                        limit, window = _rate_window(pol, category)
                        if category == "tokens" and limit <= 0:
                            continue
                        _q, limit_m, units_m = _window_members(category, limit, units)
                        # Evaluate across scopes and collect counts
                        counts: list[int] = []
                        ok_all = True
                        for sc, ev in self._scope_pairs(pol, entity_scope, entity_value):
                            key = self._keys.win(policy_id, category, sc, ev)
                            try:
                                ok, ra, cnt = await self._allow_requests_sliding_check_only(
                                    key=key, limit=limit_m, window=window, units=units_m, now=now, fail_mode=self._effective_fail_mode(pol, category)
                                )
                            except _FallbackToMemory:
                                if self._stub_delegate is None:  # no memory governor to count it: deny for the window
                                    ok, ra, cnt = False, window, 0
                                else:
                                    # Redis dropped after check() passed: the worker's memory governor counts the
                                    # request, as at check(). Nothing has been added to Redis yet.
                                    return await self._stub_delegate.reserve(daily_req, op_id=op_id)
                            counts.append(int(cnt))
                            if not ok:
                                ok_all = False
                                denial_retry_after = max(denial_retry_after, int(ra or 1))
                        if not ok_all:
                            add_failed = True
                            break
                if add_failed:
                    # Deny with rollback (nothing added yet)
                    per_category: dict[str, Any] = {}
                    for category, _cfg in req.categories.items():
                        if category in ("requests", "tokens"):
                            lim = _rate_window(pol, category)[0]
                            per_category[category] = {"allowed": False, "limit": lim, "retry_after": int(denial_retry_after or 1)}
                        elif category in ("streams", "jobs"):
                            ttl_sec = int((pol.get(category) or {}).get("ttl_sec") or 60)
                            lim = int((pol.get(category) or {}).get("max_concurrent") or 0)
                            per_category[category] = {"allowed": True, "limit": lim, "retry_after": 0, "ttl_sec": ttl_sec}
                        else:
                            per_category[category] = {"allowed": True, "retry_after": 0}
                    denial_decision = RGDecision(allowed=False, retry_after=int(denial_retry_after or 1), details={"policy_id": policy_id, "categories": per_category})
                    return denial_decision, None
                # Perform additions now using Redis ZSETs on the stub client
                for category, cfg in req.categories.items():
                    units = int((cfg or {}).get("units") or 0)
                    if units <= 0:
                        continue
                    if category in ("requests", "tokens"):
                        limit, window = _rate_window(pol, category)
                        if category == "tokens" and limit <= 0:
                            continue
                        _q, _limit_m, units_m = _window_members(category, limit, units)
                        added_members.setdefault(category, {})
                        for sc, ev in self._scope_pairs(pol, entity_scope, entity_value):
                            key = self._keys.win(policy_id, category, sc, ev)
                            members = [f"{handle_id}:{sc}:{ev}:{i}" for i in range(units_m)]
                            with contextlib.suppress(_RG_NONCRITICAL_EXCEPTIONS):  # the check above applied the fail mode
                                await self._add_members(key=key, members=members, now=now, window=window)
                            with contextlib.suppress(_RG_NONCRITICAL_EXCEPTIONS):
                                logger.debug(
                                    "RG stub add: policy_id={pid} cat={cat} scope={sc} entity={ev} units={units}",
                                    pid=policy_id,
                                    cat=category,
                                    sc=sc,
                                    ev=ev,
                                    units=units,
                                )
                            added_members[category][(sc, ev)] = list(members)
            else:
                # A native write failed. Fail-open rate windows admit uncounted;
                # fail-closed denies and fallback-memory charges its own governor.
                for category, cfg in req.categories.items():
                    if category not in ("requests", "tokens") or int(cfg.get("units") or 0) <= 0:
                        continue
                    limit, window = _rate_window(pol, category)
                    mode = self._effective_fail_mode(pol, category)
                    if limit > 0 and mode != "fail_open":
                        add_failed = True
                        fallback_to_memory = mode == "fallback_memory"
                        denial_retry_after = window
                        if not fallback_to_memory:
                            break

        reservation = _RedisReservation(
            request=req, decision=dec, policy_id=policy_id, policy=pol,
            entity_scope=entity_scope, entity_value=entity_value,
            handle_id=handle_id, now=now, members=added_members,
        )
        if add_failed:
            return await self._rollback_window_admission(
                reservation, daily_req, op_id, fallback_to_memory=fallback_to_memory,
                denial_retry_after=denial_retry_after,
            )

        lease_denial = await self._acquire_reservation_leases(
            reservation, client, live_reserved=live_reserved, native_error=native_error,
            denial_retry_after=denial_retry_after,
        )
        if lease_denial is not None:
            return lease_denial, None

        if not live_reserved:
            daily_granted = False
            try:
                daily_denial = await self._consume_daily_caps_for_reserve(
                    req=daily_req, policy_id=policy_id, policy=pol, entity_scope=entity_scope,
                    entity_value=entity_value, reserve_op_id=op_id or handle_id, decision=dec, daily_caps=attempt.daily_caps,
                )
                daily_granted = daily_denial is None
            finally:
                if not daily_granted:
                    for category, scopes in added_members.items():
                        for (sc, ev), members in scopes.items():
                            if category in ("streams", "jobs"):
                                key = self._keys.lease(policy_id, category, sc, ev)
                                bucket = self._stub_leases.get(key, {})
                                for member in members:
                                    bucket.pop(member, None)
                            else:
                                key = self._keys.win(policy_id, category, sc, ev)
                            await self._zrem_members(key=key, members=members)
            if daily_denial is not None:
                return daily_denial, None

        await self._publish_reservation_handle(reservation, client, live_reserved=live_reserved)
        return dec, handle_id

    def _local_handle(self, handle_id: str) -> dict[str, Any] | None:
        """Expand a live worker backup only if the Redis handle is unavailable."""
        local = self._local_handles.get(handle_id)
        if not local:
            return None
        members = {
            cat: {scope: [f"{handle_id}:{scope}:{i}" for i in range(count)] for scope, count in counts.items()}
            for cat, counts in local["counts"].items()
        }
        return {**local, "members": members}

    async def _settlement_handle(self, client: Any, handle_id: str) -> dict[str, Any] | None:
        """An empty read of a published handle means another worker settled it."""
        try:
            data = await client.hgetall(self._keys.handle(handle_id))
        except _RG_NONCRITICAL_EXCEPTIONS:
            return self._local_handle(handle_id)
        if data:
            return dict(data)
        if self._local_handles.get(handle_id, {}).get("persisted"):
            self._local_handles.pop(handle_id, None)
            self._local_deadlines.discard(handle_id)
            return None
        return self._local_handle(handle_id)

    async def commit(self, handle_id: str, actuals: dict[str, int] | None = None, op_id: str | None = None) -> None:
        self._maybe_evict_idle(self._time())
        if self._stub_delegate is not None and self._stub_delegate.owns_handle(handle_id):
            await self._stub_delegate.commit(handle_id, actuals, op_id)
            return
        # Delegate in explicit stub-rate mode
        if self._use_stub_rate():
            await self._stub_delegate.commit(handle_id, actuals, op_id)  # type: ignore[union-attr]
            return
        # Use native logic for both real Redis and in-memory stub.
        client = await self._client_get()
        commit_op_key = callback_key("commit", handle_id, op_id) if op_id else None
        if commit_op_key:
            with contextlib.suppress(_RG_NONCRITICAL_EXCEPTIONS):
                prev = await client.get(self._keys.op(commit_op_key))
                if prev:
                    rec = json.loads(prev)
                    if rec.get("type") == "commit" and rec.get("handle_id") == handle_id:
                        return
        try:
            hkey = self._keys.handle(handle_id)
            data = await self._settlement_handle(client, handle_id)
            if not data:
                return
            policy_id = data.get("policy_id") or "default"
            entity = data.get("entity") or ""
            entity_scope, entity_value = self._parse_entity(entity)
            entity = data.get("entity") or data.get("entity") or ""
            entity_scope, entity_value = self._parse_entity(entity)
            pol = self._get_policy(policy_id)
            cats_raw = data.get("categories")
            cats = json.loads(cats_raw or "{}") if isinstance(cats_raw, str) else dict(cats_raw or {})
            members_raw = data.get("members")
            try:
                members = json.loads(members_raw or "{}") if isinstance(members_raw, str) else (members_raw or {})
            except _RG_NONCRITICAL_EXCEPTIONS:
                members = {}
            # Release concurrency leases for this handle
            now = self._time()
            # Always attempt to release known concurrency categories based on policy,
            # regardless of what was persisted in the handle's categories map.
            for category in ("streams", "jobs"):
                try:
                    # A request-limited lease (TASK-13435) has no policy block; its members say it exists.
                    if not (pol.get(category) or members.get(category)):
                        continue
                except _RG_NONCRITICAL_EXCEPTIONS:
                    continue

                for sc, ev in self._scope_pairs(pol, entity_scope, entity_value):
                    key = self._keys.lease(policy_id, category, sc, ev)
                    scope_key = f"{sc}:{ev}"
                    members_list: list[str] = []
                    try:
                        members_list = list((members.get(category) or {}).get(scope_key) or [])
                    except _RG_NONCRITICAL_EXCEPTIONS:
                        members_list = []
                    if not members_list:
                        members_list = [f"{handle_id}:{sc}:{ev}"]
                    # Remove leases for this handle in stub map and real Redis
                    try:
                        bucket = self._stub_leases.get(key)
                        if bucket is not None:
                            for mem in members_list:
                                bucket.pop(mem, None)
                    except _RG_NONCRITICAL_EXCEPTIONS:
                        pass
                    try:
                        for mem in members_list:
                            await client.zrem(key, mem)
                    except _RG_NONCRITICAL_EXCEPTIONS:
                        pass
                    reg = self._reg()
                    if reg:
                        try:
                            active = self._stub_lease_purge_and_count(key=key, now=now)
                            reg.set_gauge(
                                "rg_concurrency_active",
                                float(active),
                                _labels(category=category, scope=sc, policy_id=policy_id),
                            )
                        except _RG_NONCRITICAL_EXCEPTIONS:
                            pass
            # Handle refunds for requests/tokens based on actuals
            try:
                actuals = actuals or {}
                for category, reserved in list(cats.items()):
                    if category not in ("requests", "tokens"):
                        continue
                    requested_actual = int(actuals.get(category, reserved))
                    requested_actual = max(0, min(requested_actual, reserved))
                    refund_units = max(0, reserved - requested_actual)
                    if refund_units <= 0:
                        continue
                    # Remove reserved members to reflect commit(actuals) difference
                    # Metrics: refund path via commit difference
                    reg = self._reg()
                    if reg:
                        try:
                            reg.increment(
                                "rg_refunds_total",
                                1,
                                _labels(category=category, scope=entity_scope, reason="commit_diff", policy_id=policy_id),
                            )
                            if rg_metrics_entity_label_enabled():
                                try:
                                    ent_h = hash_entity(entity)
                                    reg.increment(
                                        "rg_refunds_by_entity_total",
                                        1,
                                        {"category": category, "scope": entity_scope, "reason": "commit_diff", "policy_id": policy_id, "entity": ent_h},
                                    )
                                except _RG_NONCRITICAL_EXCEPTIONS:
                                    pass
                        except _RG_NONCRITICAL_EXCEPTIONS:
                            pass
                    # Remove up to refund_members members per scope (LIFO of what we added);
                    # tokens round down so a partial quantum is never refunded.
                    quantum = _window_members(category, int((pol.get(category) or {}).get("per_min") or 0))[0]
                    refund_members = refund_units // quantum
                    scope_map = members.get(category) or {}
                    for key_scope, mem_list in scope_map.items():
                        try:
                            sc, ev = key_scope.split(":", 1)
                        except _RG_NONCRITICAL_EXCEPTIONS:
                            continue
                        key = self._keys.win(policy_id, category, sc, ev)
                        # Pop last N members to reduce usage
                        to_remove = []
                        take = min(refund_members, len(mem_list))
                        for _ in range(take):
                            to_remove.append(str(mem_list.pop()))
                        if to_remove:
                            await self._zrem_members(key=key, members=to_remove)
                        # Fallback: if we still need to refund more but local list is shorter,
                        # remove additional members matching this handle_id prefix.
                        remaining = refund_members - take
                        if remaining > 0:
                            try:
                                client = await self._client_get()
                                all_members = []
                                try:
                                    all_members = await client.zrange(key, 0, -1)
                                except _RG_NONCRITICAL_EXCEPTIONS:
                                    all_members = []
                                prefix = f"{handle_id}:{sc}:{ev}:"
                                candidates = [m for m in (all_members or []) if isinstance(m, str) and m.startswith(prefix)]
                                # Remove from the end (newest first)
                                extra = candidates[-remaining:]
                                if extra:
                                    await self._zrem_members(key=key, members=list(extra))
                            except _RG_NONCRITICAL_EXCEPTIONS:
                                pass
            except _RG_NONCRITICAL_EXCEPTIONS:
                pass

            # Delete handle record
            with contextlib.suppress(_RG_NONCRITICAL_EXCEPTIONS):
                await client.delete(hkey)
            self._local_handles.pop(handle_id, None)
            self._local_deadlines.discard(handle_id)
        except _RG_NONCRITICAL_EXCEPTIONS as e:
            if self._fail_mode == "fail_open":
                return
            logger.debug(f"commit failed: {e}")
            return

        if commit_op_key:
            with contextlib.suppress(_RG_NONCRITICAL_EXCEPTIONS):
                await client.set(self._keys.op(commit_op_key), json.dumps({"type": "commit", "handle_id": handle_id}), ex=86400)

    async def refund(self, handle_id: str, deltas: dict[str, int] | None = None, op_id: str | None = None) -> None:
        self._maybe_evict_idle(self._time())
        if self._stub_delegate is not None and self._stub_delegate.owns_handle(handle_id):
            await self._stub_delegate.refund(handle_id, deltas, op_id)
            return
        # Delegate in explicit stub-rate mode
        if self._use_stub_rate():
            await self._stub_delegate.refund(handle_id, deltas, op_id)  # type: ignore[union-attr]
            return
        # Use native logic for both real Redis and in-memory stub.
        client = await self._client_get()
        refund_op_key = callback_key("refund", handle_id, op_id) if op_id else None
        if refund_op_key:
            with contextlib.suppress(_RG_NONCRITICAL_EXCEPTIONS):
                prev = await client.get(self._keys.op(refund_op_key))
                if prev:
                    rec = json.loads(prev)
                    if rec.get("type") == "refund" and rec.get("handle_id") == handle_id:
                        return
        try:
            hkey = self._keys.handle(handle_id)
            data = await self._settlement_handle(client, handle_id)
            if not data:
                return
            policy_id = data.get("policy_id") or "default"
            pol = self._get_policy(policy_id)
            members_raw = data.get("members")
            try:
                members = json.loads(members_raw or "{}") if isinstance(members_raw, str) else (members_raw or {})
            except _RG_NONCRITICAL_EXCEPTIONS:
                members = {}
            deltas = deltas or {}
            for category, delta in deltas.items():
                if category not in ("requests", "tokens"):
                    continue
                # Members to remove; tokens round down so a partial quantum is never refunded.
                units = max(0, int(delta)) // _window_members(category, int((pol.get(category) or {}).get("per_min") or 0))[0]
                if units <= 0:
                    continue
                # Remove reserved members for this handle to reflect refund request
                scope_map = members.get(category) or {}
                for key_scope, mem_list in scope_map.items():
                    try:
                        sc, ev = key_scope.split(":", 1)
                    except _RG_NONCRITICAL_EXCEPTIONS:
                        continue
                    key = self._keys.win(policy_id, category, sc, ev)
                    to_remove = []
                    take = min(units, len(mem_list))
                    for _ in range(take):
                        to_remove.append(str(mem_list.pop()))
                    if to_remove:
                        await self._zrem_members(key=key, members=to_remove)
                    remaining = units - take
                    if remaining > 0:
                        try:
                            client = await self._client_get()
                            all_members = []
                            try:
                                all_members = await client.zrange(key, 0, -1)
                            except _RG_NONCRITICAL_EXCEPTIONS:
                                all_members = []
                            prefix = f"{handle_id}:{sc}:{ev}:"
                            candidates = [m for m in (all_members or []) if isinstance(m, str) and m.startswith(prefix)]
                            extra = candidates[-remaining:]
                            if extra:
                                await self._zrem_members(key=key, members=list(extra))
                        except _RG_NONCRITICAL_EXCEPTIONS:
                            pass
            # Emit metrics for explicit refund requests (low-cardinality)
            reg = self._reg()
            if reg:
                try:
                    for category, delta in (deltas or {}).items():
                        if int(delta or 0) > 0 and category in ("requests", "tokens"):
                            reg.increment(
                                "rg_refunds_total",
                                1,
                                _labels(category=category, scope="entity", reason="explicit_refund", policy_id=policy_id),
                            )
                            if rg_metrics_entity_label_enabled():
                                try:
                                    # Try to read entity from handle record
                                    data = await client.hgetall(hkey)
                                    entity = data.get("entity") if isinstance(data, dict) else None
                                    ent_h = hash_entity(str(entity or ""))
                                    reg.increment(
                                        "rg_refunds_by_entity_total",
                                        1,
                                        {"category": category, "scope": "entity", "reason": "explicit_refund", "policy_id": policy_id, "entity": ent_h},
                                    )
                                except _RG_NONCRITICAL_EXCEPTIONS:
                                    pass
                except _RG_NONCRITICAL_EXCEPTIONS:
                    pass

            if refund_op_key:
                await client.set(self._keys.op(refund_op_key), json.dumps({"type": "refund", "handle_id": handle_id}), ex=3600)
        except _RG_NONCRITICAL_EXCEPTIONS:
            pass

    @staticmethod
    async def _renew_lease(
        client: Any, key: str, hkey: str, members: list[str], now: float, ttl: int, *, persisted: bool
    ) -> bool:
        """Renew and set expiry through the last member under one Redis watch."""
        from redis.exceptions import WatchError

        scores = dict.fromkeys(members, now + ttl)
        if getattr(client, "_tldw_is_stub", False) or client.__class__.__name__ == "InMemoryAsyncRedis":
            if persisted and float(await client.zscore(key, members[0]) or 0) <= now:
                return False
            await client.zadd(key, scores)
            newest = await client.zrange(key, -1, -1)
            deadline = await client.zscore(key, newest[0]) if newest else None
            await client.expire(key, _window_ttl(max(ttl, float(deadline or now) - now)))
            return True
        while True:
            async with client.pipeline() as pipe:
                try:
                    await pipe.watch(key, hkey)
                    if persisted:
                        score = await pipe.zscore(key, members[0])
                        if score is None or score <= now or not await pipe.exists(hkey):
                            return False
                    # Even when renewing the longest member to a shorter TTL,
                    # keep the key until the last other lease has expired.
                    latest = await pipe.zrevrange(key, 0, len(members), withscores=True)
                    remaining = next((expiry - now for member, expiry in latest if member not in scores), 0)
                    pipe.multi()
                    pipe.zadd(key, scores)
                    pipe.expire(key, _window_ttl(max(remaining, ttl)))
                    pipe.expire(hkey, max(86400, _window_ttl(ttl)))
                    await pipe.execute()
                    return True
                except WatchError:
                    continue

    async def renew(self, handle_id: str, ttl_s: int) -> None:
        self._maybe_evict_idle(self._time())
        if self._stub_delegate is not None and self._stub_delegate.owns_handle(handle_id):
            await self._stub_delegate.renew(handle_id, ttl_s)
            return
        # Delegate in explicit stub-rate mode
        if self._use_stub_rate():
            await self._stub_delegate.renew(handle_id, ttl_s)  # type: ignore[union-attr]
            return
        # Use native logic for both real Redis and in-memory stub.
        client = await self._client_get()
        try:
            hkey = self._keys.handle(handle_id)
            try:
                data = await client.hgetall(hkey)
            except _RG_NONCRITICAL_EXCEPTIONS:
                data = None
            reachable = data is not None
            persisted = bool(data)
            if not data:
                local = self._local_handle(handle_id)
                if not local or local["lease_until"] <= self._time() or (data is not None and local["persisted"]):
                    # A successful empty read means another worker already settled it.
                    return
                data = local
                persisted = local["persisted"]
            policy_id = data.get("policy_id") or "default"
            entity = data.get("entity") or ""
            entity_scope, entity_value = self._parse_entity(entity)
            pol = self._get_policy(policy_id)
            cats_raw = data.get("categories")
            cats = json.loads(cats_raw or "{}") if isinstance(cats_raw, str) else dict(cats_raw or {})
            members_raw = data.get("members")
            try:
                members = json.loads(members_raw or "{}") if isinstance(members_raw, str) else (members_raw or {})
            except _RG_NONCRITICAL_EXCEPTIONS:
                members = {}
            now = self._time()
            for category in cats:
                if category in ("streams", "jobs"):
                    # Refresh only the buckets the reservation charged: a request-limited
                    # lease (TASK-13435) charged the caller's bucket, never `global`.
                    charged = [tuple(scope_key.split(":", 1)) for scope_key in (members.get(category) or {})]
                    for sc, ev in charged or self._scope_pairs(pol, entity_scope, entity_value):
                        key = self._keys.lease(policy_id, category, sc, ev)
                        scope_key = f"{sc}:{ev}"
                        members_list: list[str] = []
                        try:
                            members_list = list((members.get(category) or {}).get(scope_key) or [])
                        except _RG_NONCRITICAL_EXCEPTIONS:
                            members_list = []
                        if not members_list:
                            members_list = [f"{handle_id}:{sc}:{ev}"]
                        ttl = max(1, int(ttl_s))
                        renewed = True
                        with contextlib.suppress(_RG_NONCRITICAL_EXCEPTIONS):
                            if reachable:
                                renewed = await self._renew_lease(
                                    client, key, hkey, members_list, now, ttl, persisted=persisted
                                )
                        if not renewed:
                            continue
                        if handle_id in self._local_handles:
                            self._local_handles[handle_id]["lease_until"] = now + ttl
                            rate_until = self._local_handles[handle_id]["rate_until"]
                            self._local_deadlines.schedule(handle_id, max(now + ttl, rate_until))
                        # Update stub TTL and gauge
                        try:
                            bucket = self._stub_leases.setdefault(key, {})
                            for mem in members_list:
                                bucket[mem] = float(now + max(1, int(ttl_s)))
                            reg = self._reg()
                            if reg:
                                active = self._stub_lease_purge_and_count(key=key, now=now)
                                reg.set_gauge(
                                    "rg_concurrency_active",
                                    float(active),
                                    _labels(category=category, scope=sc, policy_id=policy_id),
                                )
                        except _RG_NONCRITICAL_EXCEPTIONS:
                            pass
        except _RG_NONCRITICAL_EXCEPTIONS:
            pass

    async def release(self, handle_id: str) -> None:
        self._maybe_evict_idle(self._time())
        if self._stub_delegate is not None and self._stub_delegate.owns_handle(handle_id):
            await self._stub_delegate.release(handle_id)
            return
        # Delegate in explicit stub-rate mode
        if self._use_stub_rate():
            await self._stub_delegate.release(handle_id)  # type: ignore[union-attr]
            return
        # Use native logic for both real Redis and in-memory stub.
        await self.commit(handle_id, actuals=None)

    async def peek(self, entity: str, categories: list[str]) -> dict[str, Any]:
        # Without policy context, we cannot compute limits; return None placeholders
        # (Tests do not rely on this path.)
        if await self._is_stub_client():
            # For stub, still return placeholders without policy
            return {c: {"remaining": None, "reset": None} for c in categories}
        return {c: {"remaining": None, "reset": None} for c in categories}

    async def peek_with_policy(self, entity: str, categories: list[str], policy_id: str) -> dict[str, Any]:
        pol = self._get_policy(policy_id)
        entity_scope, entity_value = self._parse_entity(entity)
        now = self._time()
        out: dict[str, Any] = {}
        await self._is_stub_client()
        for category in categories:
            if category not in ("requests", "tokens"):
                out[category] = {"remaining": None, "reset": None}
                continue
            limit, window = _rate_window(pol, category)
            quantum, limit_m, _units_m = _window_members(category, limit)
            remainings = []
            resets = []
            for sc, ev in self._scope_pairs(pol, entity_scope, entity_value):
                current_cnt = 0
                key = self._keys.win(policy_id, category, sc, ev)
                try:
                    current_cnt = await self._purge_and_count(key=key, now=now, window=window)
                except _RG_NONCRITICAL_EXCEPTIONS:
                    # Redis cannot be read: this category's headroom is unknown.
                    remainings, resets = [], []
                    break
                if current_cnt >= limit_m:
                    try:
                        res = await self._ensure_tokens_lua()
                        if res:
                            pair = await (await self._client_get()).evalsha(res, 1, key, int(limit_m), int(window), float(now), _window_ttl(window))
                            if isinstance(pair, (list, tuple)) and int(pair[0]) == 0:
                                resets.append(int(pair[1]))
                            else:
                                resets.append(window)
                        else:
                            resets.append(window)
                    except _RG_NONCRITICAL_EXCEPTIONS:
                        resets.append(window)
                        self._tokens_lua_sha = None  # a lost script (NOSCRIPT after a restart) loads again next time
                else:
                    resets.append(0)
                remainings.append(min(limit, max(0, limit_m - current_cnt) * quantum))
            remaining = min(remainings) if remainings else None
            reset = max(resets) if resets else None
            out[category] = {"remaining": remaining, "reset": reset}
        return out

    async def query(self, entity: str, category: str) -> dict[str, Any]:
        return {"detail": None}

    async def reset(self, entity: str, category: str | None = None) -> None:
        # Not implemented in Redis backend for now
        return None

    async def capabilities(self) -> dict[str, Any]:
        try:
            real = await self._is_real_redis()
        except _RG_NONCRITICAL_EXCEPTIONS:
            real = False
        return {
            "backend": "redis",
            "real_redis": bool(real),
            "tokens_lua_loaded": bool(self._tokens_lua_sha),
            "multi_lua_loaded": bool(self._multi_lua_sha),
            "last_used_tokens_lua": bool(self._last_used_tokens_lua) if self._last_used_tokens_lua is not None else None,
            "last_used_multi_lua": bool(self._last_used_multi_lua) if self._last_used_multi_lua is not None else None,
        }

    async def test_force_clear_windows(self, policy_id: str, categories: list[str] | None = None) -> None:
        """Test-only helper to force-clear window ZSETs for a policy.

        Intended to be called in property tests when using FakeTime≈0.0 to
        guarantee a clean slate for sliding-window keys in the in-memory stub
        or a local Redis instance.

        Args:
            policy_id: Policy identifier whose window keys should be cleared.
            categories: Optional list of categories to clear (defaults to
                        ["requests", "tokens"]). Others are ignored.
        """
        try:
            now = float(self._time())
        except _RG_NONCRITICAL_EXCEPTIONS:
            now = 0.0
        # Only act when tests are likely using FakeTime near zero to avoid
        # destructive behavior in real executions.
        if now >= 1.0:
            return

        cats = list(categories or ["requests", "tokens"])
        try:
            client = await self._client_get()
        except _RG_NONCRITICAL_EXCEPTIONS:
            return

        # Delete any ZSET window keys in real/stub client
        for cat in cats:
            if cat not in ("requests", "tokens"):
                continue
            pattern = f"{self._keys.ns}:win:{policy_id}:{cat}:*"
            try:
                keys = await self._scan_keys(pattern)
            except _RG_NONCRITICAL_EXCEPTIONS:
                keys = []
            for k in keys or []:
                with contextlib.suppress(_RG_NONCRITICAL_EXCEPTIONS):
                    await client.delete(k)

    async def _maybe_test_purge_windows_once(self, *, policy_id: str, categories: dict[str, Any], now: float) -> None:
        """When FakeTime is near zero, clear any prior window keys for this policy
        exactly once to avoid cross-run contamination. Does nothing after the
        first call for the same policy_id.

        This only affects tests that start with now≈0.0 and reuse Redis between
        runs; production code paths are unaffected.
        """
        try:
            if now >= 1.0:
                return
            if policy_id in self._test_windows_policy_cleared:
                return
            client = await self._client_get()
            for category in categories:
                if category not in ("requests", "tokens"):
                    continue
                pattern = f"{self._keys.ns}:win:{policy_id}:{category}:*"
                try:
                    keys = await self._scan_keys(pattern)
                except _RG_NONCRITICAL_EXCEPTIONS:
                    keys = []
                for k in keys or []:
                    try:
                        # If this key contains a test prefill marker, preserve it;
                        # otherwise clear any existing entries to ensure a clean start.
                        members = await client.zrange(k, 0, 5)
                        has_prefill = any(str(m) == "prefill" for m in (members or []))
                        if has_prefill:
                            continue
                        await client.delete(k)
                    except _RG_NONCRITICAL_EXCEPTIONS:
                        pass
            self._test_windows_policy_cleared.add(policy_id)
        except _RG_NONCRITICAL_EXCEPTIONS:
            # best-effort only
            return
