"""Production root with explicit pool-bound startup publication.

Construction resolves settings and dependencies once with no store acquisition.
Explicit readiness checks migrated schema and existing evaluations stores, never
provisions either. A newly cold evaluations target fails closed in its gateway.
"""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tldw_Server_API.app.core.AuthNZ.postgres_profile_version_schema import (
    _PROFILE_METADATA_SQL,
    _validate_ready_metadata,
)
from tldw_Server_API.app.core.AuthNZ.profile_candidate_schema import (
    validate_postgres_profile_candidate_schema,
    validate_sqlite_profile_candidate_schema,
)
from tldw_Server_API.app.core.AuthNZ.repos.orgs_teams_repo import AuthnzOrgsTeamsRepo
from tldw_Server_API.app.core.AuthNZ.settings import get_settings
from tldw_Server_API.app.core.AuthNZ.sqlite_profile_version_schema import validate_sqlite_profile_version_readiness
from tldw_Server_API.app.core.AuthNZ.transaction_policy import get_authnz_transaction_policy
from tldw_Server_API.app.core.Evaluations.rate_limit_config_models import RateLimitConfig, UserTier
from tldw_Server_API.app.core.Evaluations.rate_limit_config_process import workers_ready
from tldw_Server_API.app.core.Evaluations.rate_limit_config_routing import ExistingEvaluationStores
from tldw_Server_API.app.core.UserProfiles.backend import resolve_profile_backend
from tldw_Server_API.app.core.UserProfiles.transaction_gateway import ProfileTransactionGateway
from tldw_Server_API.app.core.UserProfiles.user_profile_catalog import load_user_profile_catalog
from tldw_Server_API.app.core.UserProfiles.version_gateway import ProfileVersionGateway

from .command_service import ProfileCommandService
from .contracts import (
    AccountLockStateMutation,
    ExecutionContext,
    InvalidateStorageQuotaCache,
    LockoutConfiguration,
    OrgRoleMutation,
    OverrideDeleteMutation,
    OverrideUpsertMutation,
    PlanAccepted,
    SetEvaluationLimits,
    TeamMembershipMutation,
    TeamRoleMutation,
    TouchUserVersionMutation,
    UserFieldMutation,
)
from .effects import EvaluationLimitsHandler, Observation, ProfileEffectDispatcher, invalidate_storage_quota
from .executor import MutationExecutorRegistry
from .planner import ProfileUpdatePlanner


class ProfileCompositionNotReady(RuntimeError):
    """Readiness is absent or failed; no request-time bootstrap fallback."""

    def __init__(self) -> None:
        super().__init__("Profile pipeline is not ready")


def _production_observer() -> Observation:
    from tldw_Server_API.app.core.Metrics.metrics_manager import MetricDefinition, MetricType, get_metrics_registry

    registry = get_metrics_registry()
    definitions = {
        "profile_planner_rejection_total": ["code"],
        "profile_version_conflict_total": ["phase"],
        "profile_concurrency_conflict_total": ["phase"],
        "profile_required_effect_failure_total": ["effect"],
        "profile_rollback_total": ["code"],
        "profile_database_busy_total": ["phase"],
        "profile_commit_failure_total": ["code"],
        "profile_transaction_failure_total": ["phase", "code"],
        "profile_best_effort_failure_total": ["effect"],
    }
    for name, labels in definitions.items():
        registry.register_metric(
            MetricDefinition(name, MetricType.COUNTER, "Typed profile command failure", labels=labels), persistent=False
        )

    def observe(name: str, labels: dict[str, str]) -> None:
        registry.increment(name, labels=labels)

    return observe


def _verify_sqlite(path: str) -> None:
    """Use a read-only connection: even failed readiness cannot create a store."""
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        validate_sqlite_profile_version_readiness(conn)
        validate_sqlite_profile_candidate_schema(conn)
        conn.execute(
            "SELECT identifier, attempt_type, attempt_count, window_start FROM main.failed_attempts WHERE FALSE"
        )
        conn.execute("SELECT identifier, attempt_type, locked_until, reason FROM main.account_lockouts WHERE FALSE")


class ProfilePipelineComposition:
    """One assembled service and its explicit fail-closed readiness capability."""

    def __init__(self, pool: Any, stores: Any, executors: Any, effects: Any) -> None:
        self._pool = pool
        self._stores = stores
        self._executors = executors
        self._effects = effects
        self.ready = False
        self.service: ProfileCommandService

    def require_ready(self) -> None:
        if not self.ready or not getattr(self._pool, "_initialized", False) or not workers_ready():
            raise ProfileCompositionNotReady()

    async def verify_ready(self) -> None:
        """Verify existing owner migrations, closed handler coverage, and workers."""
        self.ready = False
        try:
            if not getattr(self._pool, "_initialized", False) or not workers_ready():
                raise ProfileCompositionNotReady()
            if resolve_profile_backend(self._pool) == "sqlite":
                await asyncio.to_thread(_verify_sqlite, self._pool._sqlite_fs_path)
            else:
                async with self._pool.acquire() as conn:
                    _validate_ready_metadata(await conn.fetchrow(_PROFILE_METADATA_SQL))
                    await validate_postgres_profile_candidate_schema(conn)
                    await conn.fetch("SELECT profile_version FROM public.users WHERE FALSE")
                    await conn.fetch(
                        "SELECT identifier, attempt_type, attempt_count, window_start FROM public.failed_attempts WHERE FALSE"
                    )
                    await conn.fetch(
                        "SELECT identifier, attempt_type, locked_until, reason FROM public.account_lockouts WHERE FALSE"
                    )
            # Readiness checks the entire closed registry, not just an empty plan.
            mutation_types = {
                UserFieldMutation,
                AccountLockStateMutation,
                OverrideUpsertMutation,
                OverrideDeleteMutation,
                OrgRoleMutation,
                TeamRoleMutation,
                TeamMembershipMutation,
                TouchUserVersionMutation,
            }
            if set(self._executors._handlers) != mutation_types or set(self._effects._handlers) != {
                SetEvaluationLimits,
                InvalidateStorageQuotaCache,
            }:
                raise ProfileCompositionNotReady()
            self._executors.validate_plan(PlanAccepted(context=ExecutionContext(actor_user_id=None, target_user_id=1)))
            await self._stores.verify_ready()
        except BaseException as error:
            if not isinstance(error, Exception):
                raise
            raise ProfileCompositionNotReady() from None
        self.ready = True


def compose_profile_pipeline(
    pool: Any, *, evaluation_stores: Any | None = None, observe: Observation | None = None
) -> ProfilePipelineComposition:
    """Build once without wiring adapters, startup hooks, flags, or alternate APIs."""
    settings = get_settings()
    policy = get_authnz_transaction_policy()
    stores = evaluation_stores if evaluation_stores is not None else ExistingEvaluationStores()
    observer = observe if observe is not None else _production_observer()
    versions = ProfileVersionGateway(pool)
    executors = MutationExecutorRegistry.for_pool(pool)
    effects = ProfileEffectDispatcher(
        handlers=(
            (SetEvaluationLimits, EvaluationLimitsHandler(stores.for_user, RateLimitConfig.for_tier(UserTier.FREE))),
            (InvalidateStorageQuotaCache, invalidate_storage_quota),
        ),
        observe=observer,
    )
    root = ProfilePipelineComposition(pool, stores, executors, effects)
    root.service = ProfileCommandService(
        transactions=ProfileTransactionGateway(pool, policy=policy),
        versions=versions,
        planner=ProfileUpdatePlanner(
            catalog=load_user_profile_catalog().entries, memberships=AuthnzOrgsTeamsRepo(pool)
        ),
        executors=executors,
        effects=effects,
        clock=lambda: datetime.now(timezone.utc),
        lockout=LockoutConfiguration(
            lockout_threshold=settings.MAX_LOGIN_ATTEMPTS, lockout_duration_minutes=settings.LOCKOUT_DURATION_MINUTES
        ),
        retry_after_seconds=policy.busy_retry_after_seconds,
        observe=observer,
        require_ready=root.require_ready,
    )
    return root


async def initialize_profile_pipeline(pool: Any) -> ProfilePipelineComposition:
    """Verify at startup and publish exactly one capability on its owning pool."""
    if not getattr(pool, "_initialized", False):
        raise ProfileCompositionNotReady()
    lock = getattr(pool, "_profile_pipeline_startup_lock", None)
    if lock is None:
        lock = asyncio.Lock()
        pool._profile_pipeline_startup_lock = lock
    async with lock:
        try:
            root = getattr(pool, "_profile_pipeline_root", None)
            if root is None:
                root = compose_profile_pipeline(pool)
            elif root._pool is not pool:
                raise ProfileCompositionNotReady()
            if not root.ready:
                await root.verify_ready()
            root.require_ready()
            pool._profile_pipeline_root = root
            return root
        except BaseException as error:
            if not isinstance(error, Exception):
                raise
            raise ProfileCompositionNotReady() from None


def get_initialized_profile_service(pool: Any) -> ProfileCommandService:
    """Read only: never compose, ensure, acquire, or open a transaction."""
    root = getattr(pool, "_profile_pipeline_root", None)
    if root is None or getattr(root, "_pool", None) is not pool or not getattr(pool, "_initialized", False):
        raise ProfileCompositionNotReady()
    root.require_ready()
    return root.service


def invalidate_profile_pipeline(pool: Any) -> None:
    """Revoke the capability after worker quiescence, even under test close policy."""
    root = getattr(pool, "_profile_pipeline_root", None)
    if root is not None and root._pool is pool:
        root.ready = False


async def initialize_standalone_profile_pipeline() -> ProfilePipelineComposition:
    """Run the AuthNZ owner before either standalone Chatbooks polling loop."""
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.services.startup_auth import AuthStartupError, init_auth_services

    try:
        pool = await get_db_pool()
        if getattr(pool, "_profile_pipeline_root", None) is not None:
            return await initialize_profile_pipeline(pool)
        pool = await init_auth_services()
        return await initialize_profile_pipeline(pool)
    except ProfileCompositionNotReady:
        raise AuthStartupError("PROFILE_PIPELINE_STARTUP_FAILED") from None
