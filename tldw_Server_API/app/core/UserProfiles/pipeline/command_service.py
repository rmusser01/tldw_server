"""Dormant transaction-owning typed command API with no connection bridge.

The gateway is the sole transaction owner. All normal body failures raise a
private rollback signal; no failure result is returned from an open transaction.
Applied external configuration cannot be undone if AuthNZ commit later fails.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

from tldw_Server_API.app.core.AuthNZ.profile_version import ProfileVersionNotFound, normalize_profile_version
from tldw_Server_API.app.core.exceptions import (
    ProfileDatabaseBusy,
    ProfileUpdateConcurrencyConflict,
    RollbackSignal,
)

from .contracts import (
    EmailChangeReceipt,
    LockoutConfiguration,
    PlanAccepted,
    PlanRejected,
    ProfileCommandResult,
    ProfileUpdateCommand,
    UserFieldMutation,
)
from .effects import Observation, RequiredEffectFailed, discard_observation, record
from .error_mapping import ProfileFailureCode, ProfileOutcome
from .executor import ProfileExecutionError

_FAILURE_OUTCOMES = {
    ProfileFailureCode.VERSION_MISMATCH: ProfileOutcome.VERSION_CONFLICT,
    ProfileFailureCode.CONCURRENCY_CONFLICT: ProfileOutcome.CONCURRENCY_CONFLICT,
    ProfileFailureCode.DATABASE_BUSY: ProfileOutcome.DATABASE_BUSY,
    ProfileFailureCode.REQUIRED_EFFECT_FAILED: ProfileOutcome.REQUIRED_EFFECT_FAILED,
}


class _ProfileRollback(RollbackSignal):
    """Carry domain data through rollback without exposing storage exceptions."""

    def __init__(self, failure: ProfileCommandResult) -> None:
        super().__init__(failure.failure_code.value)
        self.failure = failure


class ProfileCommandService:
    """Coordinate one sample, one plan, one transaction, and one final touch."""

    def __init__(
        self,
        *,
        transactions: Any,
        versions: Any,
        planner: Any,
        executors: Any,
        effects: Any,
        clock: Callable[[], datetime],
        lockout: LockoutConfiguration,
        retry_after_seconds: int,
        observe: Observation = discard_observation,
        require_ready: Callable[[], None] | None = None,
    ) -> None:
        if type(retry_after_seconds) is not int or retry_after_seconds < 0:
            raise ValueError("Invalid profile retry interval")
        self._transactions = transactions
        self._versions = versions
        self._planner = planner
        self._executors = executors
        self._effects = effects
        self._clock = clock
        self._lockout = lockout
        self._retry_after_seconds = retry_after_seconds
        self._observe = observe
        self._require_ready = require_ready

    def _failure(self, error: Exception, *, accepted_keys: tuple[str, ...] = ()) -> ProfileCommandResult:
        code = ProfileFailureCode.EXECUTION_FAILED
        retry = None
        rejections = ()
        if isinstance(error, ProfileExecutionError):
            code = error.failure_code
            rejections = (error.rejection,) if error.rejection is not None else ()
        elif isinstance(error, ProfileDatabaseBusy):
            code, retry = ProfileFailureCode.DATABASE_BUSY, error.retry_after_seconds
        elif isinstance(error, ProfileUpdateConcurrencyConflict) or getattr(error, "sqlstate", None) in {
            "40001",
            "40P01",
        }:
            code = ProfileFailureCode.CONCURRENCY_CONFLICT
        elif isinstance(error, ProfileVersionNotFound):
            code = ProfileFailureCode.NOT_FOUND
        elif isinstance(error, RequiredEffectFailed):
            code = ProfileFailureCode.REQUIRED_EFFECT_FAILED
        if code is ProfileFailureCode.DATABASE_BUSY and retry is None:
            retry = self._retry_after_seconds
        return ProfileCommandResult(
            outcome=_FAILURE_OUTCOMES.get(code, ProfileOutcome.EXECUTION_FAILED),
            accepted_keys=accepted_keys,
            rejections=rejections,
            failure_code=code,
            retry_after_seconds=retry,
        )

    def _observe_failure(self, result: ProfileCommandResult, phase: str, *, rollback: bool = False) -> None:
        code = result.failure_code.value
        if rollback:
            record(self._observe, "profile_rollback_total", {"code": code})
        if result.outcome is ProfileOutcome.VERSION_CONFLICT:
            record(self._observe, "profile_version_conflict_total", {"phase": phase})
        elif result.outcome is ProfileOutcome.CONCURRENCY_CONFLICT:
            record(self._observe, "profile_concurrency_conflict_total", {"phase": phase})
        elif result.outcome is ProfileOutcome.DATABASE_BUSY:
            record(self._observe, "profile_database_busy_total", {"phase": phase})
        elif result.outcome is ProfileOutcome.REQUIRED_EFFECT_FAILED:
            record(self._observe, "profile_required_effect_failure_total", {"effect": "set_evaluation_limits"})
        if phase == "commit":
            record(self._observe, "profile_commit_failure_total", {"code": code})
        elif phase in {"entry", "body"}:
            record(self._observe, "profile_transaction_failure_total", {"phase": phase, "code": code})

    @staticmethod
    def _mismatch(version: datetime, accepted_keys: tuple[str, ...] = ()) -> ProfileCommandResult:
        return ProfileCommandResult(
            outcome=ProfileOutcome.VERSION_CONFLICT,
            failure_code=ProfileFailureCode.VERSION_MISMATCH,
            profile_version=version,
            accepted_keys=accepted_keys,
        )

    async def apply(self, command: ProfileUpdateCommand) -> ProfileCommandResult:
        """Apply without caller-owned connections, mapping only after context exit."""
        if self._require_ready is not None:
            self._require_ready()
        operation_time = normalize_profile_version(self._clock())
        observed = None
        try:
            if command.expected_version is not None:
                observed = await self._versions.read(command.target_user_id)
                if observed != command.expected_version:
                    result = self._mismatch(observed)
                    self._observe_failure(result, "precheck")
                    return result
            plan = await self._planner.plan(command, operation_time=operation_time, lockout=self._lockout)
        except BaseException as error:
            if not isinstance(error, Exception):
                raise
            result = self._failure(error)
            self._observe_failure(result, "planning")
            return result
        if type(plan) is PlanRejected:
            record(self._observe, "profile_planner_rejection_total", {"code": plan.failure_code.value})
            return ProfileCommandResult(
                outcome=ProfileOutcome.PLAN_REJECTED,
                accepted_keys=plan.accepted_keys,
                rejections=plan.rejections,
                failure_code=plan.failure_code,
            )
        if type(plan) is not PlanAccepted or plan.context.target_user_id != command.target_user_id:
            raise ValueError("Invalid profile plan context")
        self._executors.validate_plan(plan)
        self._effects.validate_plan(plan)
        if command.dry_run:
            try:
                if observed is None:
                    observed = await self._versions.read(command.target_user_id)
            except BaseException as error:
                if not isinstance(error, Exception):
                    raise
                return self._failure(error, accepted_keys=plan.accepted_keys)
            return ProfileCommandResult(
                outcome=ProfileOutcome.DRY_RUN_ACCEPTED, accepted_keys=plan.accepted_keys, profile_version=observed
            )
        phase = "entry"

        async def execute(conn: Any) -> tuple[datetime, EmailChangeReceipt | None]:
            nonlocal phase
            phase = "body"
            email_receipt = None
            try:
                users_locked = await self._executors.lock_membership_users(conn, plan)
                before = await self._versions.read_in_transaction(
                    conn, command.target_user_id, lock_user=not users_locked
                )
                if command.expected_version is not None and before != command.expected_version:
                    raise _ProfileRollback(self._mismatch(before, plan.accepted_keys))
                previous_email = None
                if command.actor_user_id == command.target_user_id and "identity.email" in plan.accepted_keys:
                    normalized_emails = tuple(
                        str(mutation.value)
                        for mutation in plan.mutations
                        if type(mutation) is UserFieldMutation and mutation.column == "email"
                    )
                    # Preserve the submitted-form reauthentication rule and check
                    # the actual write addresses against recovery reservations.
                    submitted_emails = (str(value) for key, value in command.updates if key == "identity.email")
                    new_emails = tuple(dict.fromkeys((*submitted_emails, *normalized_emails)))
                    previous_email = await self._executors.authorize_own_email_change(
                        conn,
                        user_id=command.target_user_id,
                        new_emails=new_emails,
                        current_password=command.current_password,
                    )
                memberships = await self._executors.prepare_memberships(conn, plan, operation_time=operation_time)
                if plan.mutations:
                    state = await self._executors.execute_non_touch(
                        conn, plan, operation_time=operation_time, memberships=memberships
                    )
                    if previous_email:
                        new_email = await self._executors.read_email(conn, command.target_user_id)
                        if new_email and previous_email.strip().lower() != new_email.strip().lower():
                            email_receipt = EmailChangeReceipt(previous_email=previous_email, new_email=new_email)
                    after = await self._versions.read_in_transaction(conn, command.target_user_id, lock_user=False)
                    floor = max(before, after, state.floor_for(command.target_user_id) or before)
                    touch = max(operation_time, floor + timedelta(microseconds=1))
                    await self._executors.execute_touch(conn, plan.mutations[-1], touch, user_id=command.target_user_id)
                    await self._effects.run_required(plan)
                    version = await self._versions.read_in_transaction(conn, command.target_user_id, lock_user=False)
                else:
                    version = before
            except _ProfileRollback:
                raise
            except BaseException as error:
                if not isinstance(error, Exception):
                    raise
                raise _ProfileRollback(self._failure(error, accepted_keys=plan.accepted_keys)) from None
            phase = "commit"
            return version, email_receipt

        try:
            version, email_receipt = await self._transactions.run(execute)
        except _ProfileRollback as rollback:
            self._observe_failure(rollback.failure, "body", rollback=True)
            return rollback.failure
        except BaseException as error:
            if not isinstance(error, Exception):
                raise
            result = self._failure(error, accepted_keys=plan.accepted_keys)
            self._observe_failure(result, phase)
            return result
        # Only a successful gateway return confirms context exit and commit.
        result = ProfileCommandResult(
            outcome=ProfileOutcome.SUCCESS,
            profile_version=version,
            accepted_keys=plan.accepted_keys,
            applied_keys=plan.accepted_keys,
            email_change=email_receipt,
        )
        await self._effects.run_best_effort(plan)
        return result
