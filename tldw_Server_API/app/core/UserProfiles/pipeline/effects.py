"""Closed mutation-coupled effects; no transport, audit, or schema ownership.

Required writes are fenced and killable, but are not distributed transactions:
an applied evaluations write survives a subsequent AuthNZ commit failure.
Postcommit invalidation is best effort, not a durable outbox.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable, Callable, Iterable
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.Evaluations.rate_limit_config_models import (
    AppliedConfigWrite,
    RateLimitConfig,
    ReservedConfigWrite,
)

from .contracts import InvalidateStorageQuotaCache, PlanAccepted, SetEvaluationLimits

Observation = Callable[[str, dict[str, str]], None]
EffectHandler = Callable[[Any], Awaitable[object]]


def discard_observation(name: str, labels: dict[str, str]) -> None:
    """Default injectable sink for isolated command consumers."""


def record(observe: Observation, name: str, labels: dict[str, str]) -> None:
    """Observability failure must not relabel a committed command."""
    try:
        observe(name, labels)
    except BaseException as error:
        if not isinstance(error, Exception):
            raise
        logger.warning("Profile observation failed")


class EffectRegistryConfigurationError(RuntimeError):
    """A missing, duplicate, or non-closed effect handler is a configuration bug."""

    def __init__(self) -> None:
        super().__init__("Invalid profile effect configuration")


class RequiredEffectFailed(RuntimeError):
    """Sanitized required-effect failure, mapped only after AuthNZ rollback."""

    def __init__(self) -> None:
        super().__init__("Required profile effect failed")


class EvaluationLimitsHandler:
    """One ordered reservation/apply through the real bounded process gateway.

    The repository reads current state and folds changes in its conditional apply
    transaction, avoiding a parent read/merge race. The supplied fallback config is
    resolved once at composition, never looked up under the AuthNZ lock.
    """

    def __init__(self, for_user: Callable[[int], Any], default_config: RateLimitConfig) -> None:
        self._for_user = for_user
        self._default_config = default_config

    async def __call__(self, effect: SetEvaluationLimits) -> bool:
        gateway = self._for_user(effect.user_id)
        reserved = await gateway.reserve(str(effect.user_id), effect.changes)
        if type(reserved) is not ReservedConfigWrite or reserved.changes != effect.changes:
            raise RequiredEffectFailed()
        applied = await gateway.apply(reserved, intent="limits", config=self._default_config)
        if type(applied) is not AppliedConfigWrite or applied.generation != reserved.generation:
            raise RequiredEffectFailed()
        return True


class ProfileEffectDispatcher:
    """Validate before writes; execute required effects before commit, others after."""

    def __init__(
        self,
        *,
        handlers: Iterable[tuple[type, EffectHandler]],
        observe: Observation = discard_observation,
        required_timeout: float = 15.0,
        best_effort_timeout: float = 1.0,
    ) -> None:
        if any(not math.isfinite(value) or value <= 0 for value in (required_timeout, best_effort_timeout)):
            raise EffectRegistryConfigurationError()
        self._handlers: dict[type, EffectHandler] = {}
        for kind, handler in handlers:
            if (
                kind not in (SetEvaluationLimits, InvalidateStorageQuotaCache)
                or kind in self._handlers
                or not callable(handler)
            ):
                raise EffectRegistryConfigurationError()
            self._handlers[kind] = handler
        self._observe = observe
        self._required_timeout = required_timeout
        self._best_effort_timeout = best_effort_timeout

    def validate_plan(self, plan: PlanAccepted) -> None:
        """Fail closed for hand-built plans as well as planner output."""
        if type(plan) is not PlanAccepted or any(type(effect) not in self._handlers for effect in plan.effects):
            raise EffectRegistryConfigurationError()

    async def run_required(self, plan: PlanAccepted) -> None:
        """Coalesce changes at their first position; cleanup precedes failure return."""
        self.validate_plan(plan)
        changes = tuple(
            change for effect in plan.effects if type(effect) is SetEvaluationLimits for change in effect.changes
        )
        ran_evaluations = False
        for effect in plan.effects:
            if type(effect) is not SetEvaluationLimits or ran_evaluations:
                continue
            ran_evaluations = True
            combined = SetEvaluationLimits(user_id=effect.user_id, changes=changes)
            try:
                async with asyncio.timeout(self._required_timeout):
                    outcome = await self._handlers[SetEvaluationLimits](combined)
                    if outcome is not True:
                        raise RequiredEffectFailed()
            except BaseException as error:
                if not isinstance(error, Exception):
                    raise
                # CancelledError and fatal unreaped-worker BaseException bypass this.
                raise RequiredEffectFailed() from None

    async def run_best_effort(self, plan: PlanAccepted) -> None:
        """Only a confirmed-commit caller may invoke this ordered phase."""
        self.validate_plan(plan)
        for effect in plan.effects:
            if type(effect) is not InvalidateStorageQuotaCache:
                continue
            try:
                async with asyncio.timeout(self._best_effort_timeout):
                    await self._handlers[InvalidateStorageQuotaCache](effect)
            except BaseException as error:
                if not isinstance(error, Exception):
                    raise
                record(self._observe, "profile_best_effort_failure_total", {"effect": "invalidate_storage_quota_cache"})
                logger.warning("Profile best-effort effect failed: invalidate_storage_quota_cache")


async def invalidate_storage_quota(effect: InvalidateStorageQuotaCache) -> None:
    """Evict quotas and already-created storage caches without initializing stores."""
    import sys

    from tldw_Server_API.app.core.Usage.quota_resolver import invalidate_user

    invalidate_user(effect.user_id)
    module = sys.modules.get("tldw_Server_API.app.services.storage_quota_service")
    seen = set()
    for name in ("_quota_service", "_storage_service"):
        instance = getattr(module, name, None)
        if instance is not None and id(instance) not in seen:
            instance.invalidate_user_cache(effect.user_id)
            seen.add(id(instance))
