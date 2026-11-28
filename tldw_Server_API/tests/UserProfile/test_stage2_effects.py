"""Closed dispatch, real fenced writes, and cancellation ownership controls."""

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.Evaluations.rate_limit_config_models import (
    AppliedConfigWrite,
    EvaluationLimitChange,
    RateLimitConfig,
    ReservedConfigWrite,
    StaleConfigWriteError,
    UserTier,
)
from tldw_Server_API.app.core.UserProfiles.pipeline.contracts import (
    ExecutionContext,
    InvalidateStorageQuotaCache,
    OverrideUpsertMutation,
    PlanAccepted,
    SetEvaluationLimits,
    TouchUserVersionMutation,
)
from tldw_Server_API.app.core.UserProfiles.pipeline.effects import (
    EffectRegistryConfigurationError,
    EvaluationLimitsHandler,
    ProfileEffectDispatcher,
    RequiredEffectFailed,
)

pytestmark = pytest.mark.unit


def effect_plan(effects):
    return PlanAccepted(
        context=ExecutionContext(actor_user_id=1, target_user_id=2),
        accepted_keys=("preferences.ui.theme",),
        mutations=(
            OverrideUpsertMutation(key="preferences.ui.theme", ordinal=0, value="paper"),
            TouchUserVersionMutation(),
        ),
        effects=effects,
    )


def evaluation(value):
    return SetEvaluationLimits(user_id=2, changes=(EvaluationLimitChange(field="burst_size", value=value),))


def test_closed_registry_rejects_duplicate_unknown_and_missing_handlers():
    handler = AsyncMock()
    for handlers in (
        ((SetEvaluationLimits, handler), (SetEvaluationLimits, handler)),
        ((str, handler),),
        ((SetEvaluationLimits, None),),
    ):
        with pytest.raises(EffectRegistryConfigurationError):
            ProfileEffectDispatcher(handlers=handlers)
    dispatcher = ProfileEffectDispatcher(handlers=())
    with pytest.raises(EffectRegistryConfigurationError):
        dispatcher.validate_plan(effect_plan((evaluation(2),)))
    with pytest.raises(EffectRegistryConfigurationError):
        dispatcher.validate_plan(object())


@pytest.mark.asyncio
async def test_required_coalesces_ordered_changes_once_and_keeps_postcommit_separate():
    required, best = AsyncMock(return_value=True), AsyncMock()
    dispatcher = ProfileEffectDispatcher(
        handlers=((SetEvaluationLimits, required), (InvalidateStorageQuotaCache, best))
    )
    plan = effect_plan((evaluation(3), InvalidateStorageQuotaCache(user_id=2), evaluation(7)))
    await dispatcher.run_required(plan)
    assert required.await_count == 1
    assert [change.value for change in required.await_args.args[0].changes] == [3, 7]
    assert best.await_count == 0
    await dispatcher.run_best_effort(plan)
    assert best.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [False, None, RuntimeError("private-detail"), StaleConfigWriteError("secret")])
async def test_required_rejects_false_and_sanitizes_ordinary_errors(failure):
    handler = AsyncMock(side_effect=failure) if isinstance(failure, Exception) else AsyncMock(return_value=failure)
    dispatcher = ProfileEffectDispatcher(handlers=((SetEvaluationLimits, handler),))
    with pytest.raises(RequiredEffectFailed) as caught:
        await dispatcher.run_required(effect_plan((evaluation(2),)))
    assert str(caught.value) == "Required profile effect failed"
    assert caught.value.__cause__ is None


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", [SetEvaluationLimits, InvalidateStorageQuotaCache])
@pytest.mark.parametrize("failure", [asyncio.CancelledError, GeneratorExit])
async def test_effects_never_swallow_baseexceptions(kind, failure):
    dispatcher = ProfileEffectDispatcher(handlers=((kind, AsyncMock(side_effect=failure)),))
    effect = evaluation(2) if kind is SetEvaluationLimits else InvalidateStorageQuotaCache(user_id=2)
    operation = dispatcher.run_required if kind is SetEvaluationLimits else dispatcher.run_best_effort
    with pytest.raises(failure):
        await operation(effect_plan((effect,)))


@pytest.mark.asyncio
async def test_best_effort_failure_is_nonfatal_private_and_bounded(caplog):
    events = []
    dispatcher = ProfileEffectDispatcher(
        handlers=((InvalidateStorageQuotaCache, AsyncMock(side_effect=TimeoutError("secret /private/db"))),),
        observe=lambda name, labels: events.append((name, labels)),
    )
    await dispatcher.run_best_effort(effect_plan((InvalidateStorageQuotaCache(user_id=2),)))
    assert events == [("profile_best_effort_failure_total", {"effect": "invalidate_storage_quota_cache"})]
    assert "secret" not in caplog.text


@pytest.mark.asyncio
async def test_evaluation_handler_uses_one_real_reservation_and_write(tmp_path):
    from tldw_Server_API.app.core.Evaluations.rate_limit_config_process import ConfigWriteGateway
    from tldw_Server_API.app.core.Evaluations.rate_limit_config_repo import RateLimitConfigRepository
    from tldw_Server_API.app.core.Evaluations.user_rate_limiter import UserRateLimiter

    path = tmp_path / "evaluations.db"
    limiter = UserRateLimiter(str(path))
    config = RateLimitConfig(UserTier.BASIC, 30, 5, 1000, 1000000, 10)
    gateway = ConfigWriteGateway(str(path), evict=limiter._evict_config)
    await gateway.write("2", intent="tier", config=config)
    before = RateLimitConfigRepository(str(path)).read("2")
    dispatcher = ProfileEffectDispatcher(
        handlers=((SetEvaluationLimits, EvaluationLimitsHandler(lambda _: gateway, config)),)
    )
    await dispatcher.run_required(effect_plan((evaluation(3), evaluation(7))))
    after = RateLimitConfigRepository(str(path)).read("2")
    assert after.reserved_generation == before.reserved_generation + 1
    assert after.applied_generation == after.reserved_generation
    assert after.config == replace(config, burst_size=7)


@pytest.mark.asyncio
async def test_handler_rejects_non_applied_gateway_outcome():
    config = RateLimitConfig(UserTier.FREE, 10, 2, 100, 100000, 5)
    gateway = AsyncMock()
    gateway.reserve.return_value = ReservedConfigWrite("2", 1, evaluation(2).changes)
    gateway.apply.return_value = False
    handler = EvaluationLimitsHandler(lambda _: gateway, config)
    with pytest.raises(RequiredEffectFailed):
        await handler(evaluation(2))
    gateway.apply.return_value = AppliedConfigWrite(0, config)
    with pytest.raises(RequiredEffectFailed):
        await handler(evaluation(2))


@pytest.mark.asyncio
async def test_required_outer_deadline_waits_for_handler_cleanup():
    cleaned = []

    async def handler(effect):
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.append(True)

    dispatcher = ProfileEffectDispatcher(handlers=((SetEvaluationLimits, handler),), required_timeout=0.01)
    with pytest.raises(RequiredEffectFailed) as caught:
        await dispatcher.run_required(effect_plan((evaluation(2),)))
    assert cleaned == [True]
    assert str(caught.value) == "Required profile effect failed" and caught.value.__cause__ is None


@pytest.mark.asyncio
async def test_passive_storage_invalidation_clears_both_existing_singletons(monkeypatch):
    import sys

    from tldw_Server_API.app.core.Usage import quota_resolver
    from tldw_Server_API.app.core.UserProfiles.pipeline.effects import invalidate_storage_quota
    from tldw_Server_API.app.services import storage_quota_service as storage

    first, second = storage.StorageQuotaService(), storage.StorageQuotaService()
    for instance in (first, second):
        instance.quota_cache["quota:2"] = {"value": 3}
        instance.storage_cache["storage_calc:2"] = {"value": 4}
    monkeypatch.setattr(storage, "_quota_service", first)
    monkeypatch.setattr(storage, "_storage_service", second)
    monkeypatch.setitem(quota_resolver._cache, 2, (float("inf"), {"value": 5}))
    await invalidate_storage_quota(InvalidateStorageQuotaCache(user_id=2))
    assert first.quota_cache == first.storage_cache == second.quota_cache == second.storage_cache == {}
    assert 2 not in quota_resolver._cache
    monkeypatch.delitem(sys.modules, storage.__name__)
    await invalidate_storage_quota(InvalidateStorageQuotaCache(user_id=2))
    assert storage.__name__ not in sys.modules
