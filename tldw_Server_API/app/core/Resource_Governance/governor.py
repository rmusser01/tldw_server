from __future__ import annotations

"""
Core Resource Governor (memory backend) with idempotency and metrics.

Implements a minimal in-process governor suitable for unit/integration tests
and single-node development. It provides:
  - Token bucket / sliding window for requests/tokens categories
  - Concurrency leases with TTL for streams/jobs categories
  - Idempotent reserve/commit/refund via op_id
  - Monotonic time source injection for deterministic tests
  - Basic policy resolution (policy_id → rules) and strictest-wins across
    global + entity scope

This module does not wire HTTP middleware; that integration happens in the
API layer. Durable daily-cap consumption and downward settlement are delegated
to the ResourceDailyLedger DAL through best-effort daily-cap helpers.
"""

import asyncio
import contextlib
import dataclasses
import itertools
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, TypedDict

from loguru import logger

from .daily_caps import check_daily_cap, consume_daily_cap, discard_unpublished_daily_cap, reconcile_daily_cap
from .metrics_rg import _labels, ensure_rg_metrics_registered, rg_metrics_entity_label_enabled
from .policy_eval import (
    clamp_token_units,
    effective_policy,
    lease_limits,
    log_lookup_failure,
    requests_window,
    scope_pairs,
)
from .tenant import hash_entity

if TYPE_CHECKING:
    from .policy_loader import PolicySnapshot

try:
    # Metrics are optional during early startup
    from tldw_Server_API.app.core.Metrics.metrics_manager import get_metrics_registry
except (ImportError, ModuleNotFoundError):  # pragma: no cover - metrics optional
    get_metrics_registry = None  # type: ignore


TimeSource = Callable[[], float]

# Idle-bucket eviction. A bucket that has refilled to capacity is indistinguishable
# from a fresh one, so dropping it is lossless.
_EVICT_IDLE_SEC = 600.0
_EVICT_INTERVAL_SEC = 60.0
_EVICT_BATCH = 5000
# The idempotency-record purge scans every op; run it at most this often, not per call.
_OPS_PURGE_INTERVAL_SEC = 5.0


@dataclass(frozen=True)
class RGRequest:
    entity: str  # format: "scope:value" (e.g., "user:123")
    categories: dict[str, dict[str, int]]  # e.g., {"requests": {"units": 1}}
    tags: dict[str, str] = field(default_factory=dict)  # endpoint, service, policy_id, etc.


@dataclass
class RGDecision:
    allowed: bool
    retry_after: int | None
    details: dict[str, Any]


class ResourceGovernor:
    @staticmethod
    async def _undo_daily_admission(daily_caps: dict[str, _DailyCapReservation], entity_scope: str, entity_value: str) -> None:
        """Return only charges inserted by this attempted admission."""
        for category, reservation in daily_caps.items():
            restored = await discard_unpublished_daily_cap(
                entity_scope=entity_scope, entity_value=entity_value, category=category,
                units=reservation.units, op_id=reservation.op_id, day_utc=reservation.day_utc, entry_id=reservation.entry_id,
            )
            if not restored:
                logger.warning("Resource Governor could not reverse the daily {} charge for a failed reservation", category)

    async def _consume_daily_caps_for_reserve(
        self,
        *,
        req: RGRequest,
        policy_id: str,
        policy: dict[str, Any],
        entity_scope: str,
        entity_value: str,
        reserve_op_id: str,
        decision: RGDecision,
        daily_caps: dict[str, _DailyCapReservation],
    ) -> RGDecision | None:
        try:
            categories = dict((decision.details or {}).get("categories") or {})
        except (AttributeError, TypeError, ValueError):
            categories = {}

        retry_after = int(decision.retry_after or 0)
        spent = False
        try:
            for category, cfg in req.categories.items():
                try:
                    units = int((cfg or {}).get("units") or 0)
                    daily_cap = int((policy.get(category) or {}).get("daily_cap") or 0)
                except (TypeError, ValueError):
                    continue
                if units <= 0 or daily_cap <= 0:
                    continue
                daily_op_id = f"{policy_id}:{reserve_op_id}:{category}"
                allowed, daily_ra, daily_details = await consume_daily_cap(
                    entity_scope=entity_scope,
                    entity_value=entity_value,
                    category=category,
                    daily_cap=daily_cap,
                    units=units,
                    op_id=daily_op_id,
                )
                retry_after = max(retry_after, int(daily_ra or 0))
                current = dict(categories.get(category) or {})
                current.update(daily_details or {})
                current["retry_after"] = max(int(current.get("retry_after") or 0), int(daily_ra or 0))
                if not allowed:
                    current["allowed"] = False
                    categories[category] = current
                    return RGDecision(
                        allowed=False,
                        retry_after=(retry_after or None),
                        details={"policy_id": policy_id, "categories": categories},
                    )
                if daily_details.get("daily_inserted") and daily_details.get("daily_day_utc"):
                    daily_caps[category] = _DailyCapReservation(
                        op_id=daily_op_id, day_utc=daily_details["daily_day_utc"], units=units,
                        entry_id=daily_details["daily_entry_id"],
                    )
                current.setdefault("allowed", True)
                categories[category] = current
            spent = True
            return None
        finally:
            if not spent:
                await self._undo_daily_admission(daily_caps, entity_scope, entity_value)
                daily_caps.clear()

    async def check(self, req: RGRequest) -> RGDecision:  # pragma: no cover - interface
        raise NotImplementedError

    async def reserve(self, req: RGRequest, op_id: str | None = None) -> tuple[RGDecision, str | None]:  # pragma: no cover - interface
        raise NotImplementedError

    async def commit(self, handle_id: str, actuals: dict[str, int] | None = None, op_id: str | None = None) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    async def refund(self, handle_id: str, deltas: dict[str, int] | None = None, op_id: str | None = None) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    async def renew(self, handle_id: str, ttl_s: int) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    async def release(self, handle_id: str) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    async def peek(self, entity: str, categories: list[str]) -> dict[str, Any]:  # pragma: no cover - interface
        raise NotImplementedError

    async def query(self, entity: str, category: str) -> dict[str, Any]:  # pragma: no cover - interface
        raise NotImplementedError

    async def reset(self, entity: str, category: str | None = None) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    async def capabilities(self) -> dict[str, Any]:  # pragma: no cover - interface
        """Return backend capability diagnostics for debugging.

        Implementations should include at least:
          - backend: str
          - real_redis: bool (if applicable)
          - tokens_lua_loaded / multi_lua_loaded: bool (if applicable)
        """
        return {"backend": "unknown"}


# --- Token bucket primitives ---


@dataclass
class _Bucket:
    capacity: float
    refill_per_sec: float
    tokens: float
    last_refill: float
    last_used: float = 0.0

    def refill(self, now: float) -> None:
        if now <= self.last_refill:
            return
        dt = now - self.last_refill
        self.tokens = min(self.capacity, self.tokens + dt * self.refill_per_sec)
        self.last_refill = now

    def resize(self, capacity: float, refill_per_sec: float, now: float) -> None:
        if self.capacity == capacity and self.refill_per_sec == refill_per_sec:
            return
        self.refill(now)
        self.tokens = min(capacity, self.tokens + max(0.0, capacity - self.capacity))
        self.capacity = capacity
        self.refill_per_sec = refill_per_sec

    def available(self, now: float) -> float:
        self.refill(now)
        return self.tokens

    def consume(self, units: float, now: float) -> bool:
        self.last_used = now
        self.refill(now)
        if self.tokens >= units:
            self.tokens -= units
            return True
        return False

    def retry_after(self, units: float, now: float) -> int:
        self.refill(now)
        if self.tokens >= units:
            return 0
        deficit = units - self.tokens
        if self.refill_per_sec <= 0:
            return 3600  # effectively unbounded wait
        sec = int((deficit / self.refill_per_sec) + 0.999)
        return max(1, sec)


# --- Concurrency leases ---


@dataclass
class _Lease:
    lease_id: str
    expires_at: float


# --- Reservation handle ---


@dataclass(frozen=True)
class _DailyCapReservation:
    """Identity and original ceiling of one durable daily charge."""

    op_id: str
    day_utc: str
    units: int  # original daily units, before minute-window relief
    entry_id: int


@dataclass
class _ReservationHandle:
    handle_id: str
    entity: str
    policy_id: str
    categories: dict[str, int]  # reserved units by category
    created_at: float
    expires_at: float
    daily_caps: dict[str, _DailyCapReservation] = field(default_factory=dict)
    state: str = "reserved"  # reserved|finalized


@dataclass
class _ReserveOperationLock:
    """One operation's active owner and queued callers share this lock."""

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    users: int = 0


class _HeadroomArgs(TypedDict):
    policy_id: str
    policy: dict[str, Any]
    category: str
    entity_scope: str
    entity_value: str
    units: int
    now: float


class MemoryResourceGovernor(ResourceGovernor):
    """
    In-memory Resource Governor implementation.

    Policy format example:
    {
      "chat.default": {
        "requests": {"rpm": 120, "burst": 2.0},
        "tokens": {"per_min": 60000, "burst": 1.5},
        "streams": {"max_concurrent": 2, "ttl_sec": 90},
        "scopes": ["global", "user"]
      }
    }
    """

    def __init__(
        self,
        *,
        policies: dict[str, dict[str, Any]] | None = None,
        policy_loader: Any | None = None,
        subscribe_to_policy_changes: bool = True,
        time_source: TimeSource = time.monotonic,
        backend_label: str = "memory",
        default_handle_ttl: int = 120,
    ) -> None:
        self._policies = policies or {}
        self._policy_loader = policy_loader
        self._time = time_source
        self._backend_label = backend_label
        self._default_handle_ttl = max(5, int(default_handle_ttl))
        self._op_ttl = max(60, int(default_handle_ttl))

        # Keyed by (policy_id, category, scope, entity_value)
        self._buckets: dict[tuple[str, str, str, str], _Bucket] = {}
        # Concurrency: (policy_id, category, scope, entity_value) → {lease_id: _Lease}
        self._leases: dict[tuple[str, str, str, str], dict[str, _Lease]] = {}
        # Handles and idempotency
        self._handles: dict[str, _ReservationHandle] = {}
        self._ops: dict[str, dict[str, Any]] = {}  # op_id → {type, handle_id}
        self._reserve_locks: dict[str, _ReserveOperationLock] = {}

        # Idle-bucket eviction and op-purge bookkeeping
        self._last_evict = self._time()
        self._last_ops_purge = self._last_evict

        self._published_policies: dict[str, Any] | None = None
        on_change = getattr(policy_loader, "add_on_change", None)
        if subscribe_to_policy_changes and callable(on_change):
            on_change(self._on_policy_change)

        # Metrics
        ensure_rg_metrics_registered()

    # --- Policy helpers ---
    def _lookup_policy(self, policy_id: str) -> dict[str, Any] | None:
        if self._policy_loader is not None:
            try:
                pol = self._policy_loader.get_policy(policy_id)  # type: ignore[attr-defined]
                if pol:
                    return pol
            except (AttributeError, RuntimeError, TypeError, ValueError) as e:
                log_lookup_failure(policy_id, e)
        return self._policies.get(policy_id)

    def _get_policy(self, policy_id: str) -> dict[str, Any]:
        return effective_policy(self._lookup_policy, policy_id)

    @staticmethod
    def _parse_entity(entity: str) -> tuple[str, str]:
        # entity of the form "scope:value" → (scope, value)
        if ":" in entity:
            s, v = entity.split(":", 1)
            return s.strip() or "entity", v.strip()
        return "entity", entity

    # --- Buckets ---
    def _bucket_key(self, policy_id: str, category: str, scope: str, entity_value: str) -> tuple[str, str, str, str]:
        return (policy_id, category, scope, entity_value)

    @staticmethod
    def _minute_bucket_limits(policy: dict[str, Any], category: str) -> tuple[float, float]:
        cfg = policy.get(category) or {}
        per_minute = float(cfg.get("rpm" if category == "requests" else "per_min") or 0)
        return per_minute * max(1.0, float(cfg.get("burst") or 1.0)), per_minute / 60.0

    def _on_policy_change(self, snapshot: PolicySnapshot) -> None:
        """Apply each published transition even to tenants idle between two snapshots."""
        if self._published_policies == snapshot.policies:
            return
        self._published_policies = snapshot.policies
        now = self._time()
        limits: dict[tuple[str, str], tuple[float, float] | None] = {}
        for (policy_id, category, _scope, _entity), bucket in self._buckets.items():
            key = (policy_id, category)
            if key not in limits:
                try:
                    limits[key] = self._minute_bucket_limits(self._get_policy(policy_id), category)
                except (AttributeError, TypeError, ValueError) as exc:
                    log_lookup_failure(policy_id, exc)
                    limits[key] = None
            parameters = limits[key]
            if parameters is not None:
                bucket.resize(*parameters, now)

    def _get_bucket(self, policy_id: str, category: str, scope: str, entity_value: str, *, capacity: float, refill_per_sec: float) -> _Bucket:
        k = self._bucket_key(policy_id, category, scope, entity_value)
        b = self._buckets.get(k)
        now = self._time()
        if b is None:
            if self._published_policies is not None:
                # A reservation can arrive here with a policy captured before daily-ledger I/O.
                capacity, refill_per_sec = self._minute_bucket_limits(self._get_policy(policy_id), category)
            b = _Bucket(capacity=capacity, refill_per_sec=refill_per_sec, tokens=capacity, last_refill=now, last_used=now)
            self._buckets[k] = b
        elif self._published_policies is None:
            # Lookup-only loaders have no publication event; observe their changes on access.
            b.resize(capacity, refill_per_sec, now)
        return b

    def _maybe_evict_idle(self, now: float) -> None:
        """Drop buckets that have refilled and sat idle; bounded work per call."""
        if now - self._last_evict < _EVICT_INTERVAL_SEC:
            return
        self._last_evict = now
        # Rotate in place: pop the oldest-visited keys and re-insert the survivors at
        # the end, so successive sweeps cover every key even as evictions shrink the dict.
        # A batch of at least a tenth of the map keeps a flood from outgrowing the sweeps.
        for k in list(itertools.islice(self._buckets, max(_EVICT_BATCH, len(self._buckets) // 10))):
            b = self._buckets.pop(k)
            if not (now - b.last_used >= _EVICT_IDLE_SEC and b.available(now) >= b.capacity):
                self._buckets[k] = b
        for k in list(itertools.islice(self._leases, max(_EVICT_BATCH, len(self._leases) // 10))):
            m = self._leases.pop(k)
            if m:
                self._leases[k] = m

    # --- Leases ---
    def _get_lease_map(self, policy_id: str, category: str, scope: str, entity_value: str) -> dict[str, _Lease]:
        k = self._bucket_key(policy_id, category, scope, entity_value)
        m = self._leases.get(k)
        if m is None:
            m = {}
            self._leases[k] = m
        return m

    def _purge_expired_leases(self, m: dict[str, _Lease], now: float) -> None:
        expired = [lid for lid, l in m.items() if l.expires_at <= now]
        for lid in expired:
            del m[lid]

    def _purge_expired_handles(self, now: float) -> None:
        expired = [hid for hid, h in self._handles.items() if h.expires_at <= now]
        for hid in expired:
            with contextlib.suppress(KeyError):
                del self._handles[hid]

    def _live_op(self, key: str | None, now: float) -> dict[str, Any] | None:
        """Return the idempotency record for ``key``; an expired one is dropped, never replayed."""
        rec = self._ops.get(key) if key else None
        if rec is not None and now - float(rec.get("created_at", now)) > self._op_ttl:
            del self._ops[key]
            return None
        return rec

    def _purge_expired_ops(self, now: float) -> None:
        if now - self._last_ops_purge < _OPS_PURGE_INTERVAL_SEC:
            return
        self._last_ops_purge = now
        ttl = self._op_ttl
        expired: list[str] = []
        for op_id, rec in self._ops.items():
            try:
                created_at = rec.get("created_at")
                if created_at is None:
                    continue
                if (now - float(created_at)) > float(ttl):
                    expired.append(op_id)
            except (OverflowError, TypeError, ValueError):
                continue
        for op_id in expired:
            with contextlib.suppress(KeyError):
                del self._ops[op_id]

    @staticmethod
    def _op_key(phase: str, op_id: str) -> str:
        return f"{phase}:{op_id}"

    # --- Core evaluation ---
    def _category_limits(self, policy: dict[str, Any], category: str) -> dict[str, Any]:
        return dict(policy.get(category, {}))

    def _compute_headroom_requests_tokens(
        self,
        *,
        policy_id: str,
        policy: dict[str, Any],
        category: str,
        entity_scope: str,
        entity_value: str,
        units: int,
        now: float,
    ) -> tuple[bool, int, dict[str, Any]]:
        cfg = self._category_limits(policy, category)
        capacity, refill_per_sec = self._minute_bucket_limits(policy, category)
        burst = float(cfg.get("burst") or 1.0)
        effective_limit = requests_window(policy)[0] if category == "requests" else int(float(cfg.get("per_min") or 0))

        if refill_per_sec <= 0 or capacity <= 0:
            # Missing/zero config disables this category. For tokens, treat as
            # unbounded unless a durable daily_cap denies later.
            if category == "tokens":
                return True, 0, {
                    "limit": 0,
                    "burst": float(burst),
                    "remaining": 10**9,
                    "retry_after": None,
                    "unbounded": True,
                }
            # Requests without config are denied by default.
            return False, 60, {"limit": 0, "used": 0, "remaining": 0}

        # Evaluate strictest across scopes: global + entity scope
        scope_keys = scope_pairs(policy, entity_scope, entity_value)

        remainings = []
        retry_after_candidates = []
        for sc, ev in scope_keys:
            b = self._get_bucket(policy_id, category, sc, ev, capacity=capacity, refill_per_sec=refill_per_sec)
            avail = b.available(now)
            remaining = max(0, int(avail))
            remainings.append(remaining)
            if avail >= units:
                retry_after_candidates.append(0)
            else:
                retry_after_candidates.append(b.retry_after(units, now))

        effective_remaining = min(remainings) if remainings else 0
        allowed = effective_remaining >= units
        retry_after = max(retry_after_candidates) if retry_after_candidates else None
        details = {
            "limit": int(effective_limit),
            "burst": float(burst),
            "remaining": int(effective_remaining),
            "retry_after": int(retry_after or 0) if retry_after is not None else None,
        }
        return allowed, int(retry_after or 0) if retry_after is not None else 0, details

    def _acquire_concurrency(
        self,
        *,
        policy_id: str,
        policy: dict[str, Any],
        category: str,
        entity_scope: str,
        entity_value: str,
        units: int,
        now: float,
        request_cfg: dict[str, Any],
    ) -> tuple[bool, int, dict[str, Any]]:
        limit, ttl_sec, scope_keys = lease_limits(policy, category, request_cfg, entity_scope, entity_value)
        if limit <= 0:
            return True, 0, {"limit": 0, "remaining": 10**9, "unbounded": True}

        remainings = []
        retry_after_candidates = []
        for sc, ev in scope_keys:
            m = self._get_lease_map(policy_id, category, sc, ev)
            self._purge_expired_leases(m, now)
            active = len(m)
            remaining = max(0, limit - active)
            remainings.append(remaining)
            retry_after_candidates.append(ttl_sec if remaining <= 0 else 0)

        effective_remaining = min(remainings) if remainings else 0
        allowed = effective_remaining >= units
        retry_after = max(retry_after_candidates) if retry_after_candidates else None
        details = {"limit": int(limit), "remaining": int(effective_remaining), "ttl_sec": ttl_sec, "retry_after": retry_after}
        return allowed, int(retry_after or 0) if retry_after is not None else 0, details

    def _live_headroom(
        self, category: str, cfg: dict[str, int], policy_id: str, policy: dict[str, Any],
        entity_scope: str, entity_value: str, now: float,
    ) -> tuple[bool, int, dict[str, Any]]:
        """Inspect the live buckets/leases using just the current in-process state."""
        args: _HeadroomArgs = {
            "policy_id": policy_id, "policy": policy, "category": category, "entity_scope": entity_scope,
            "entity_value": entity_value, "units": int(cfg.get("units") or 0), "now": now,
        }
        if category in ("requests", "tokens"):
            return self._compute_headroom_requests_tokens(**args)
        if category in ("streams", "jobs"):
            return self._acquire_concurrency(**args, request_cfg=cfg)
        return True, 0, {"remaining": 10**9}

    # --- Public API ---
    async def check(self, req: RGRequest) -> RGDecision:
        now = self._time()
        policy_id = req.tags.get("policy_id") or "default"
        pol = self._get_policy(policy_id)
        daily_req = req  # Daily quotas charge original units; relief applies only to minute windows.
        req = dataclasses.replace(req, categories=clamp_token_units(pol, req.categories, capacity_includes_burst=True))
        entity_scope, entity_value = self._parse_entity(req.entity)
        backend = self._backend_label

        overall_allowed = True
        per_category: dict[str, Any] = {}
        retry_after_overall = 0

        for category, cfg in req.categories.items():
            allowed, retry_after, details = self._live_headroom(
                category, cfg, policy_id, pol, entity_scope, entity_value, now
            )

            # Optional durable daily caps (v1.1) backed by ResourceDailyLedger.
            try:
                cat_cfg = self._category_limits(pol, category)
                daily_cap = int(cat_cfg.get("daily_cap") or 0)
            except (AttributeError, TypeError, ValueError):
                daily_cap = 0
            if daily_cap > 0:
                daily_allowed, daily_ra, daily_details = await check_daily_cap(
                    entity_scope=entity_scope,
                    entity_value=entity_value,
                    category=category,
                    daily_cap=daily_cap,
                    units=int(daily_req.categories[category].get("units") or 0),
                )
                if not daily_allowed:
                    allowed = False
                retry_after = max(int(retry_after or 0), int(daily_ra or 0))
                with contextlib.suppress(AttributeError, TypeError, ValueError):
                    details.update(daily_details or {})
                # Provide limit/remaining for daily-only categories
                try:
                    if not int(details.get("limit") or 0):
                        details["limit"] = int(daily_cap)
                except (TypeError, ValueError):
                    details["limit"] = int(daily_cap)
                try:
                    if details.get("remaining") is None:
                        details["remaining"] = int((daily_details or {}).get("daily_remaining") or 0)
                except (AttributeError, TypeError, ValueError):
                    pass
                with contextlib.suppress(TypeError, ValueError):
                    details["retry_after"] = int(retry_after or 0)

            per_category[category] = {"allowed": bool(allowed), **details}
            overall_allowed = overall_allowed and allowed
            retry_after_overall = max(retry_after_overall, int(details.get("retry_after") or 0))

            # Metrics per category (decision)
            if get_metrics_registry:
                get_metrics_registry().increment(
                    "rg_decisions_total",
                    1,
                    _labels(category=category, scope=entity_scope, backend=backend, result=("allow" if allowed else "deny"), policy_id=policy_id),
                )
                if not allowed:
                    get_metrics_registry().increment(
                        "rg_denials_total",
                        1,
                        _labels(category=category, scope=entity_scope, reason="insufficient_capacity", policy_id=policy_id),
                    )
                # Optional by-entity metrics (hashed)
                try:
                    if rg_metrics_entity_label_enabled():
                        ent_h = hash_entity(req.entity)
                        get_metrics_registry().increment(
                            "rg_decisions_by_entity_total",
                            1,
                            {"category": category, "scope": entity_scope, "backend": backend, "result": ("allow" if allowed else "deny"), "policy_id": policy_id, "entity": ent_h},
                        )
                        if not allowed:
                            get_metrics_registry().increment(
                                "rg_denials_by_entity_total",
                                1,
                                {"category": category, "scope": entity_scope, "reason": "insufficient_capacity", "policy_id": policy_id, "entity": ent_h},
                            )
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    pass

        return RGDecision(allowed=overall_allowed, retry_after=(retry_after_overall or None), details={"policy_id": policy_id, "categories": per_category})

    async def reserve(self, req: RGRequest, op_id: str | None = None) -> tuple[RGDecision, str | None]:
        """Serialize same-operation admission through cached-result publication."""
        if not op_id:
            return await self._reserve_once(req, op_id)

        reserve_key = self._op_key("reserve", op_id)
        operation = self._reserve_locks.get(reserve_key)
        if operation is None:
            operation = _ReserveOperationLock()
            self._reserve_locks[reserve_key] = operation
        operation.users += 1
        try:
            async with operation.lock:
                return await self._reserve_once(req, op_id)
        finally:
            # Count queued callers too, so a cancelled waiter cannot replace an
            # owner's lock. The final participant removes the registry entry.
            operation.users -= 1
            if operation.users == 0:
                self._reserve_locks.pop(reserve_key, None)

    async def _reserve_once(self, req: RGRequest, op_id: str | None) -> tuple[RGDecision, str | None]:
        """Admit and publish with any operation lock already held by the caller."""
        now_purge = self._time()
        self._purge_expired_handles(now_purge)
        self._purge_expired_ops(now_purge)
        self._maybe_evict_idle(now_purge)
        # Idempotency: return previous outcome for same op_id
        reserve_key = self._op_key("reserve", op_id) if op_id else None
        rec = self._live_op(reserve_key, now_purge)
        if rec is not None:
            return rec.get("decision"), rec.get("handle_id")  # type: ignore[return-value]

        daily_req = req
        dec = await self.check(req)
        if not dec.allowed:
            if reserve_key:
                self._ops[reserve_key] = {
                    "type": "reserve",
                    "decision": dec,
                    "handle_id": None,
                    "created_at": self._time(),
                }
            return dec, None

        # Consume from buckets / acquire leases
        now = self._time()
        policy_id = dec.details.get("policy_id") or req.tags.get("policy_id") or "default"
        pol = self._get_policy(policy_id)
        entity_scope, entity_value = self._parse_entity(req.entity)
        handle_id = str(uuid.uuid4())
        ttl = self._default_handle_ttl
        h = _ReservationHandle(
            handle_id=handle_id,
            entity=req.entity,
            policy_id=policy_id,
            categories={},
            created_at=now,
            expires_at=now + ttl,
        )

        daily_denial = await self._consume_daily_caps_for_reserve(
            req=daily_req,
            policy_id=policy_id,
            policy=pol,
            entity_scope=entity_scope,
            entity_value=entity_value,
            reserve_op_id=op_id or handle_id,
            decision=dec,
            daily_caps=h.daily_caps,
        )
        if daily_denial is not None:
            if reserve_key:
                self._ops[reserve_key] = {
                    "type": "reserve",
                    "decision": daily_denial,
                    "handle_id": None,
                    "created_at": self._time(),
                }
            return daily_denial, None

        # Daily I/O may outlast the TTL; start handle/result lifetime only once
        # admission is ready to publish, using fresh time for buckets and leases.
        now = self._time()
        h.created_at = now
        h.expires_at = now + ttl
        # No await between checking all live capacities and publishing all charges.
        # Another caller can have consumed any of them during the daily ledger I/O.
        pol = self._get_policy(policy_id)
        req = dataclasses.replace(req, categories=clamp_token_units(pol, req.categories, capacity_includes_burst=True))
        categories = dec.details["categories"]
        denied_retry = 0
        bounded_rates = set()
        for category, cfg in req.categories.items():
            allowed, retry, details = self._live_headroom(category, cfg, policy_id, pol, entity_scope, entity_value, now)
            if category in ("requests", "tokens") and not details.get("unbounded"):
                bounded_rates.add(category)
            if not allowed:
                categories[category].update(details, allowed=False)
                denied_retry = max(denied_retry, retry or 1)
        if denied_retry:
            dec = RGDecision(allowed=False, retry_after=denied_retry, details=dec.details)
            await self._undo_daily_admission(h.daily_caps, entity_scope, entity_value)
            if reserve_key:
                self._ops[reserve_key] = {"type": "reserve", "decision": dec, "handle_id": None, "created_at": self._time()}
            return dec, None

        for category, cfg in req.categories.items():
            units = int(cfg.get("units") or 0)
            h.categories[category] = units
            if units <= 0:
                continue
            if category in bounded_rates:
                for sc, ev in dict.fromkeys(scope_pairs(pol, entity_scope, entity_value)):
                    bucket = self._buckets[self._bucket_key(policy_id, category, sc, ev)]
                    bucket.consume(units, now)

            elif category in ("streams", "jobs"):
                limit, ttl_sec, lease_scopes = lease_limits(pol, category, cfg, entity_scope, entity_value)
                # Acquire for global and entity scopes (when configured)
                for sc, ev in lease_scopes:
                    if limit <= 0:
                        continue
                    m = self._get_lease_map(policy_id, category, sc, ev)
                    for i in range(units):
                        lid = f"{handle_id}:{sc}:{ev}:{i}"
                        m[lid] = _Lease(lease_id=lid, expires_at=now + ttl_sec)
                    # Gauge update (best-effort)
                    if get_metrics_registry:
                        get_metrics_registry().set_gauge(
                            "rg_concurrency_active",
                            float(len(m)),
                            {"category": category, "scope": sc, "policy_id": policy_id},
                        )

        self._handles[handle_id] = h
        if reserve_key:
            self._ops[reserve_key] = {"type": "reserve", "decision": dec, "handle_id": handle_id, "created_at": now}
        return dec, handle_id

    async def commit(self, handle_id: str, actuals: dict[str, int] | None = None, op_id: str | None = None) -> None:
        now_purge = self._time()
        self._purge_expired_handles(now_purge)
        self._purge_expired_ops(now_purge)
        # Idempotent per op_id
        commit_key = self._op_key("commit", op_id) if op_id else None
        rec = self._live_op(commit_key, now_purge)
        if rec is not None and rec.get("type") == "commit" and rec.get("handle_id") == handle_id:
            return
        h = self._handles.get(handle_id)
        if not h:
            return
        now = self._time()
        entity_scope, entity_value = self._parse_entity(h.entity)
        pol = self._get_policy(h.policy_id)

        actuals = actuals or {}
        daily_actuals = {
            category: max(0, min(int(actuals.get(category, reservation.units)), reservation.units))
            for category, reservation in h.daily_caps.items()
        }
        for category, reserved in list(h.categories.items()):
            actual = int(actuals.get(category, reserved))
            actual = max(0, min(actual, reserved))
            refund_units = reserved - actual
            if refund_units > 0:
                # return difference to buckets
                if category in ("requests", "tokens"):
                    cfg = self._category_limits(pol, category)
                    if category == "requests":
                        rpm = float(cfg.get("rpm") or 0)
                        burst = float(cfg.get("burst") or 1.0)
                        refill_per_sec = rpm / 60.0
                        capacity = rpm * max(1.0, burst)
                    else:
                        per_min = float(cfg.get("per_min") or 0)
                        burst = float(cfg.get("burst") or 1.0)
                        refill_per_sec = per_min / 60.0
                        capacity = per_min * max(1.0, burst)
                    # Refund exactly the buckets reserve() charged.
                    for sc, ev in scope_pairs(pol, entity_scope, entity_value):
                        b = self._get_bucket(h.policy_id, category, sc, ev, capacity=capacity, refill_per_sec=refill_per_sec)
                        b.refill(now)
                        b.tokens = min(b.capacity, b.tokens + refund_units)
                    if get_metrics_registry:
                        get_metrics_registry().increment(
                            "rg_refunds_total",
                            1,
                            _labels(category=category, scope=entity_scope, reason="commit_diff", policy_id=h.policy_id),
                        )
                        try:
                            if rg_metrics_entity_label_enabled():
                                ent_h = hash_entity(h.entity)
                                get_metrics_registry().increment(
                                    "rg_refunds_by_entity_total",
                                    1,
                                    {"category": category, "scope": entity_scope, "reason": "commit_diff", "policy_id": h.policy_id, "entity": ent_h},
                                )
                        except (AttributeError, RuntimeError, TypeError, ValueError):
                            pass
                # concurrency: nothing to refund here

        # Release any concurrency leases
        for category in list(h.categories.keys()):
            if category in ("streams", "jobs"):
                for sc, ev in scope_pairs(pol, entity_scope, entity_value):
                    m = self._get_lease_map(h.policy_id, category, sc, ev)
                    self._purge_expired_leases(m, now)
                    # Remove leases for this handle
                    to_del = [lid for lid in list(m.keys()) if lid.startswith(f"{handle_id}:")]
                    for lid in to_del:
                        del m[lid]
                    if get_metrics_registry:
                        get_metrics_registry().set_gauge(
                            "rg_concurrency_active",
                            float(len(m)),
                            {"category": category, "scope": sc, "policy_id": h.policy_id},
                        )

        h.state = "finalized"
        self._handles.pop(handle_id, None)
        if commit_key:
            self._ops[commit_key] = {"type": "commit", "handle_id": handle_id, "created_at": now}

        # Finalize in memory before the first ledger await: duplicate callbacks
        # must not refund buckets again while durable settlement is in flight.
        for category, reservation in h.daily_caps.items():
            await reconcile_daily_cap(
                entity_scope=entity_scope,
                entity_value=entity_value,
                category=category,
                units=daily_actuals[category],
                op_id=reservation.op_id,
                day_utc=reservation.day_utc,
            )

    async def refund(self, handle_id: str, deltas: dict[str, int] | None = None, op_id: str | None = None) -> None:
        now_purge = self._time()
        self._purge_expired_handles(now_purge)
        self._purge_expired_ops(now_purge)
        # Idempotent per op_id
        refund_key = self._op_key("refund", op_id) if op_id else None
        rec = self._live_op(refund_key, now_purge)
        if rec is not None and rec.get("type") == "refund" and rec.get("handle_id") == handle_id:
            return
        h = self._handles.get(handle_id)
        if not h:
            return
        now = self._time()
        entity_scope, entity_value = self._parse_entity(h.entity)
        pol = self._get_policy(h.policy_id)
        deltas = deltas or {}

        for category, reserved in list(h.categories.items()):
            refund_units = int(deltas.get(category, reserved))
            refund_units = max(0, min(refund_units, reserved))
            if refund_units <= 0:
                continue
            if category in ("requests", "tokens"):
                cfg = self._category_limits(pol, category)
                if category == "requests":
                    rpm = float(cfg.get("rpm") or 0)
                    burst = float(cfg.get("burst") or 1.0)
                    refill_per_sec = rpm / 60.0
                    capacity = rpm * max(1.0, burst)
                else:
                    per_min = float(cfg.get("per_min") or 0)
                    burst = float(cfg.get("burst") or 1.0)
                    refill_per_sec = per_min / 60.0
                    capacity = per_min * max(1.0, burst)
                # Refund exactly the buckets reserve() charged.
                for sc, ev in scope_pairs(pol, entity_scope, entity_value):
                    b = self._get_bucket(h.policy_id, category, sc, ev, capacity=capacity, refill_per_sec=refill_per_sec)
                    b.refill(now)
                    b.tokens = min(b.capacity, b.tokens + refund_units)
                if get_metrics_registry:
                    get_metrics_registry().increment(
                        "rg_refunds_total",
                        1,
                        _labels(category=category, scope=entity_scope, reason="explicit_refund", policy_id=h.policy_id),
                    )
                    try:
                        if rg_metrics_entity_label_enabled():
                            ent_h = hash_entity(h.entity)
                            get_metrics_registry().increment(
                                "rg_refunds_by_entity_total",
                                1,
                                {"category": category, "scope": entity_scope, "reason": "explicit_refund", "policy_id": h.policy_id, "entity": ent_h},
                            )
                    except (AttributeError, RuntimeError, TypeError, ValueError):
                        pass

        if refund_key:
            self._ops[refund_key] = {"type": "refund", "handle_id": handle_id, "created_at": now}

    async def renew(self, handle_id: str, ttl_s: int) -> None:
        h = self._handles.get(handle_id)
        if not h:
            return
        now = self._time()
        h.expires_at = now + max(1, int(ttl_s))
        entity_scope, entity_value = self._parse_entity(h.entity)
        pol = self._get_policy(h.policy_id)
        for category in list(h.categories.keys()):
            if category in ("streams", "jobs"):
                for sc, ev in scope_pairs(pol, entity_scope, entity_value):
                    m = self._get_lease_map(h.policy_id, category, sc, ev)
                    # Renew leases for this handle
                    for lid, lease in list(m.items()):
                        if lid.startswith(f"{handle_id}:"):
                            lease.expires_at = now + max(1, int(ttl_s))

    async def release(self, handle_id: str) -> None:
        """Release all reserved categories explicitly, including daily charges."""
        handle = self._handles.get(handle_id)
        if handle is None:
            return
        actuals = dict.fromkeys(handle.categories.keys() | handle.daily_caps.keys(), 0)
        await self.commit(handle_id, actuals=actuals)

    async def peek(self, entity: str, categories: list[str]) -> dict[str, Any]:
        now = self._time()
        result: dict[str, Any] = {}
        # Peeks without policy context assume a synthetic policy_id 'default'
        policy_id = "default"
        entity_scope, entity_value = self._parse_entity(entity)
        for category in categories:
            # We report remaining based on current bucket tokens if present
            remainings = []
            for sc, ev in (("global", "*"), (entity_scope, entity_value)):
                b = self._buckets.get(self._bucket_key(policy_id, category, sc, ev))
                if b:
                    remainings.append(int(b.available(now)))
            result[category] = {"remaining": (min(remainings) if remainings else None), "reset": 0}
        return result

    async def peek_with_policy(self, entity: str, categories: list[str], policy_id: str) -> dict[str, Any]:
        now = self._time()
        entity_scope, entity_value = self._parse_entity(entity)
        pol = self._get_policy(policy_id)
        out: dict[str, Any] = {}
        for category in categories:
            if category in ("requests", "tokens"):
                cfg = self._category_limits(pol, category)
                if category == "requests":
                    rpm = float(cfg.get("rpm") or 0)
                    burst = float(cfg.get("burst") or 1.0)
                    refill_per_sec = rpm / 60.0
                    capacity = rpm * max(1.0, burst)
                else:
                    per_min = float(cfg.get("per_min") or 0)
                    burst = float(cfg.get("burst") or 1.0)
                    refill_per_sec = per_min / 60.0
                    capacity = per_min * max(1.0, burst)
                remainings = []
                for sc, ev in scope_pairs(pol, entity_scope, entity_value):
                    b = self._get_bucket(policy_id, category, sc, ev, capacity=capacity, refill_per_sec=refill_per_sec)
                    remainings.append(int(b.available(now)))
                out[category] = {"remaining": (min(remainings) if remainings else None), "reset": 0}
            else:
                out[category] = {"remaining": None, "reset": 0}
        return out

    async def query(self, entity: str, category: str) -> dict[str, Any]:
        now = self._time()
        policy_id = "default"
        entity_scope, entity_value = self._parse_entity(entity)
        b_global = self._buckets.get(self._bucket_key(policy_id, category, "global", "*"))
        b_entity = self._buckets.get(self._bucket_key(policy_id, category, entity_scope, entity_value))
        return {
            "global": {"available": int(b_global.available(now))} if b_global else None,
            "entity": {"available": int(b_entity.available(now))} if b_entity else None,
        }

    async def reset(self, entity: str, category: str | None = None) -> None:
        entity_scope, entity_value = self._parse_entity(entity)
        keys = list(self._buckets.keys())
        for (pol, cat, sc, ev) in keys:
            if category and cat != category:
                continue
            if sc == entity_scope and ev == entity_value:
                with contextlib.suppress(KeyError):
                    del self._buckets[(pol, cat, sc, ev)]

    async def capabilities(self) -> dict[str, Any]:
        return {
            "backend": self._backend_label,
            "real_redis": False,
            "tokens_lua_loaded": False,
            "multi_lua_loaded": False,
            "last_used_tokens_lua": False,
            "last_used_multi_lua": False,
        }
