"""Chat macro execution orchestration."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, cast

from loguru import logger
from pydantic import ValidationError

from tldw_Server_API.app.core.Agent_Client_Protocol.linked_models import BranchRef, SourceCut
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.exceptions import LLMPolicyRefusal

from .acp_adapter import resolve_acp_branch_capability, select_branch_strategy
from .branch_runner import BranchExecutionContext, BranchPromptResult, BranchPromptRunner
from .context_snapshot import MacroContextSnapshot, redact_sensitive_text, snapshot_from_mapping
from .exceptions import MacroExecutionError, MacroStorageError
from .models import MacroBranchRecord, MacroDefinition, MacroRunRecord, MacroStep
from .output_profiles import (
    DEFAULT_OUTPUT_PROFILE,
    MacroOutputProfile,
    render_output_profile,
)
from .repository import ChatMacroRepository
from .settings import RetentionSource, resolve_retention_intent

MacroLoader = Callable[[MacroRunRecord], MacroDefinition]
ModelAvailable = Callable[[dict[str, Any]], bool]
MergeRunner = Callable[..., str | Awaitable[str]]
PostBack = Callable[..., str | Awaitable[str]]

_TERMINAL_RUN_STATUSES = {"completed", "failed", "cancelled"}


@dataclass(slots=True)
class MacroExecutorSettings:
    """Runtime caps for one macro executor instance."""

    max_branches: int = 6
    max_concurrency: int = 3
    max_total_estimated_tokens: int = 12_000
    sync_max_branches: int = 3
    sync_max_estimated_tokens: int = 4_000
    retain_scratch_branches: bool = False
    output_profiles: dict[str, MacroOutputProfile] = field(
        default_factory=lambda: {"default": DEFAULT_OUTPUT_PROFILE}
    )


class ChatMacroExecutor:
    """Execute a stored macro run using fakeable branch, merge, and post seams."""

    def __init__(
        self,
        *,
        repository: ChatMacroRepository,
        macro_loader: MacroLoader,
        branch_runner: BranchPromptRunner,
        acp_branch_runner: BranchPromptRunner | None = None,
        acp_runtime_eligible: bool | None = None,
        user_retain_preference: bool = False,
        settings: MacroExecutorSettings | None = None,
        model_available: ModelAvailable | None = None,
        merge_runner: MergeRunner | None = None,
        post_back: PostBack | None = None,
    ) -> None:
        self.repository = repository
        self.macro_loader = macro_loader
        self.branch_runner = branch_runner
        self.acp_branch_runner = acp_branch_runner
        self.acp_runtime_eligible = (
            False
            if acp_branch_runner is None and acp_runtime_eligible is None
            else acp_runtime_eligible
        )
        self.user_retain_preference = bool(user_retain_preference)
        self.settings = settings or MacroExecutorSettings()
        self.model_available = model_available or _default_model_available
        self.merge_runner = merge_runner
        self.post_back = post_back

    async def execute_run(self, run_id: str) -> MacroRunRecord:
        """Execute one pending macro run and return the saved run record."""
        run = await self._repo_call("get_run", run_id)
        if run is None:
            raise MacroStorageError(f"macro run not found: {run_id}")
        if run.status == "completed":
            return await self._post_final_output_if_needed(run)
        if run.status in _TERMINAL_RUN_STATUSES:
            return run
        if run.status == "cancel_requested" or run.cancel_requested_at:
            return await self._repo_call(
                "update_run_status",
                run_id,
                status="cancelled",
                error_code="cancelled",
                error_message="Macro run was cancelled before execution started.",
            )

        macro = await asyncio.to_thread(chacha_operation(independent=True)(self.macro_loader), run)
        snapshot = snapshot_from_mapping(run.context_snapshot)
        model_selection = dict(run.model_selection or snapshot.model_selection or {})
        try:
            planned_steps = _planned_branch_steps(macro, run.normalized_args, self.settings)
        except MacroExecutionError as exc:
            return await self._repo_call(
                "update_run_status",
                run_id,
                status="failed",
                error_code="branch_limit_exceeded",
                error_message=str(exc),
            )
        if not planned_steps:
            return await self._repo_call(
                "update_run_status",
                run_id,
                status="failed",
                error_code="no_branches_planned",
                error_message="Macro run does not contain any branch prompts.",
            )
        profile = self._resolve_output_profile(run, macro)
        estimated_tokens = _estimated_total_tokens(snapshot, planned_steps)

        if not self.model_available(model_selection):
            return await self._repo_call(
                "update_run_status",
                run_id,
                status="failed",
                error_code="model_unavailable",
                error_message="No usable model is available for this macro run.",
            )
        if estimated_tokens > self.settings.max_total_estimated_tokens:
            return await self._repo_call(
                "update_run_status",
                run_id,
                status="failed",
                error_code="token_cap_exceeded",
                error_message="Macro run exceeds the configured token cap.",
            )
        if _sync_requested(run.normalized_args) and (
            len(planned_steps) > self.settings.sync_max_branches
            or estimated_tokens > self.settings.sync_max_estimated_tokens
        ):
            return await self._repo_call(
                "update_run_status",
                run_id,
                status="failed",
                error_code="sync_limit_exceeded",
                error_message="Macro run is too large for synchronous execution.",
            )

        started = await self._repo_call("update_run_status", run_id, status="running")
        if started.status == "cancel_requested":
            return await self._repo_call(
                "update_run_status",
                run_id,
                status="cancelled",
                error_code="cancelled",
                error_message="Macro run was cancelled before execution started.",
            )
        if started.status != "running":
            return started
        try:
            branches = await self._run_branches(
                run_id=run_id,
                user_id=run.user_id,
                macro=macro,
                steps=planned_steps,
                snapshot=snapshot,
                model_selection=model_selection,
                normalized_args=run.normalized_args,
            )
        except Exception:  # noqa: BLE001 - persistence failures must terminally fail the run
            return await self._repo_call(
                "update_run_status",
                run_id,
                status="failed",
                error_code="branch_persistence_failed",
                error_message="A branch result could not be persisted.",
            )

        if any(branch.status not in _TERMINAL_RUN_STATUSES for branch in branches):
            return cast(MacroRunRecord, await self._repo_call("get_run", run_id) or started)

        completed = [branch for branch in branches if branch.status == "completed"]
        failed = [branch for branch in branches if branch.status != "completed"]
        latest = await self._repo_call("get_run", run_id)
        if (
            latest is not None
            and (latest.status == "cancel_requested" or latest.cancel_requested_at)
        ) or (branches and all(branch.status == "cancelled" for branch in branches)):
            await self._repo_call(
                "store_final_output",
                run_id,
                final_output="Macro run cancelled.",
                final_output_format="markdown",
            )
            return await self._repo_call(
                "update_run_status",
                run_id,
                status="cancelled",
                error_code="cancelled",
                error_message="Macro run was cancelled.",
            )
        if not completed:
            final_output = _all_failed_report(failed)
            await self._repo_call(
                "store_final_output",
                run_id,
                final_output=final_output,
                final_output_format="markdown",
            )
            return await self._repo_call(
                "update_run_status",
                run_id,
                status="failed",
                error_code="all_branches_failed",
                error_message="All branch prompts failed.",
            )

        outputs = {branch.step_id: branch.output_text or "" for branch in completed}
        try:
            final_output = await self._merge_outputs(
                profile=profile,
                outputs=outputs,
                failed_branches=failed,
                branch_outputs=completed if _include_branch_outputs(run.normalized_args, profile) else [],
            )
        except Exception as exc:  # noqa: BLE001 - merge failure should preserve branch detail
            if await self._run_cancel_requested(run_id):
                await self._repo_call(
                    "store_final_output",
                    run_id,
                    final_output="Macro run cancelled.",
                    final_output_format="markdown",
                )
                return await self._repo_call(
                    "update_run_status",
                    run_id,
                    status="cancelled",
                    error_code="cancelled",
                    error_message="Macro run was cancelled during merge.",
                )
            final_output = _merge_failed_report(exc, completed)
            await self._repo_call(
                "store_final_output",
                run_id,
                final_output=final_output,
                final_output_format="markdown",
            )
            return await self._repo_call(
                "update_run_status",
                run_id,
                status="failed",
                error_code="merge_failed",
                error_message="Macro merge failed.",
            )

        await self._repo_call(
            "store_final_output",
            run_id,
            final_output=final_output,
            final_output_format="markdown",
        )
        cancelled = await self._cancelled_run_if_requested(
            run_id,
            message="Macro run was cancelled before final post.",
        )
        if cancelled is not None:
            return cancelled

        completed_run = await self._repo_call("update_run_status", run_id, status="completed")
        if completed_run.status == "cancel_requested" or completed_run.cancel_requested_at:
            return await self._repo_call(
                "update_run_status",
                run_id,
                status="cancelled",
                error_code="cancelled",
                error_message="Macro run was cancelled before final post.",
            )
        if completed_run.status != "completed":
            return completed_run

        return await self._post_final_output_if_needed(completed_run)

    async def _run_branches(
        self,
        *,
        run_id: str,
        user_id: str,
        macro: MacroDefinition,
        steps: list[MacroStep],
        snapshot: MacroContextSnapshot,
        model_selection: dict[str, Any],
        normalized_args: dict[str, Any],
    ) -> list[MacroBranchRecord]:
        if self.acp_branch_runner is None:
            effective_eligible = False
        elif self.acp_runtime_eligible is not None:
            effective_eligible = bool(self.acp_runtime_eligible)
        else:
            probe = getattr(self.acp_branch_runner, "is_runtime_eligible", None)
            effective_eligible = bool(probe()) if callable(probe) else True
        capability = resolve_acp_branch_capability(
            snapshot,
            runtime_eligible=effective_eligible,
            require_source_cut=(self.acp_branch_runner is not None),
        )
        retain_history, retention_source = _resolve_run_retention(
            snapshot=snapshot,
            normalized_args=normalized_args,
            macro=macro,
            user_preference=self.user_retain_preference or self.settings.retain_scratch_branches,
        )
        semaphore = asyncio.Semaphore(max(1, min(self.settings.max_concurrency, macro.execution.max_concurrency)))

        async def run_step(step: MacroStep) -> MacroBranchRecord:
            cancelled_branch = await self._cancelled_branch_if_requested(run_id, step)
            if cancelled_branch is not None:
                return cancelled_branch

            decision = select_branch_strategy(
                step_strategy=step.branch_strategy,
                macro_strategy=macro.execution.branch_strategy,
                capability=capability,
            )
            strategy_metadata = decision.model_dump(mode="json")
            if decision.required_failed:
                return await self._repo_call(
                    "upsert_branch",
                    run_id,
                    step_id=step.id,
                    label=step.label,
                    status="failed",
                    attempt_count=0,
                    prompt_digest=_digest(step.prompt or ""),
                    usage={"branch_strategy": strategy_metadata},
                    retained=retain_history,
                    execution_strategy=(
                        "acp_fork"
                        if (step.branch_strategy or macro.execution.branch_strategy) == "acp_fork"
                        else "auto"
                    ),
                    fallback_reason=str(decision.metadata.get("reason") or decision.error_code or "failed"),
                    retention_intent=retain_history,
                    retention_source=retention_source,
                    error_code=decision.error_code,
                    error_message=str(decision.metadata.get("reason") or decision.error_code or "failed"),
                )

            async with semaphore:
                cancelled_branch = await self._cancelled_branch_if_requested(run_id, step)
                if cancelled_branch is not None:
                    return cancelled_branch
                return await self._run_branch_with_retries(
                    run_id=run_id,
                    user_id=user_id,
                    step=step,
                    snapshot=snapshot,
                    model_selection=model_selection,
                    macro=macro,
                    strategy=decision.strategy,
                    fallback_reason=(
                        str(decision.metadata.get("reason") or "acp_unavailable")
                        if decision.fallback
                        else None
                    ),
                    strategy_metadata=strategy_metadata,
                    retain_history=retain_history,
                    retention_source=retention_source,
                )

        results = await asyncio.gather(*(run_step(step) for step in steps), return_exceptions=True)
        failures = [result for result in results if isinstance(result, BaseException)]
        if failures:
            raise MacroStorageError("one or more branch results could not be persisted") from failures[0]
        return [result for result in results if isinstance(result, MacroBranchRecord)]

    async def _cancelled_branch_if_requested(
        self,
        run_id: str,
        step: MacroStep,
        *,
        branch_id: str | None = None,
        attempt_count: int = 0,
        retained: bool = False,
        execution_strategy: str | None = None,
        retention_intent: bool | None = None,
        retention_source: RetentionSource | None = None,
        min_acp_generation: int | None = None,
    ) -> MacroBranchRecord | None:
        current = await self._repo_call("get_run", run_id)
        if current is None or (current.status != "cancel_requested" and not current.cancel_requested_at):
            return None
        return await self._repo_call(
            "upsert_branch",
            run_id,
            step_id=step.id,
            branch_id=branch_id,
            label=step.label,
            status="cancelled",
            attempt_count=attempt_count,
            retained=retained,
            execution_strategy=execution_strategy,
            retention_intent=retention_intent,
            retention_source=retention_source,
            error_code="cancelled",
            error_message="Macro run was cancelled before this branch started.",
            min_acp_generation=min_acp_generation,
        )

    async def _cancelled_run_if_requested(
        self,
        run_id: str,
        *,
        message: str,
    ) -> MacroRunRecord | None:
        if not await self._run_cancel_requested(run_id):
            return None
        return await self._repo_call(
            "update_run_status",
            run_id,
            status="cancelled",
            error_code="cancelled",
            error_message=message,
        )

    async def _run_cancel_requested(self, run_id: str) -> bool:
        current = await self._repo_call("get_run", run_id)
        return current is not None and (
            current.status == "cancel_requested" or bool(current.cancel_requested_at)
        )

    async def _repo_call(self, method_name: str, *args: Any, **kwargs: Any) -> Any:
        """Run one synchronous repository operation outside the event-loop thread.

        Branches call this concurrently, so each call owns its ChaCha operation, and with
        it its own connection and transaction, and returns the checkout when it returns.
        """
        method = getattr(self.repository, method_name)
        return await asyncio.to_thread(chacha_operation(independent=True)(method), *args, **kwargs)

    async def _post_final_output_if_needed(self, run: MacroRunRecord) -> MacroRunRecord:
        if self.post_back is None or run.final_output is None:
            return run
        post_idempotency_key = f"chat_macro:{run.run_id}:final"
        final_message_id = await _maybe_await(
            self.post_back(
                run_id=run.run_id,
                final_output=run.final_output,
                post_idempotency_key=post_idempotency_key,
            )
        )
        if final_message_id:
            return await self._repo_call(
                "mark_final_posted",
                run.run_id,
                final_message_id=str(final_message_id),
                post_idempotency_key=post_idempotency_key,
            )
        return await self._repo_call("get_run", run.run_id) or run

    async def _run_branch_with_retries(
        self,
        *,
        run_id: str,
        user_id: str,
        step: MacroStep,
        snapshot: MacroContextSnapshot,
        model_selection: dict[str, Any],
        macro: MacroDefinition,
        strategy: str,
        fallback_reason: str | None,
        strategy_metadata: dict[str, Any],
        retain_history: bool,
        retention_source: RetentionSource,
    ) -> MacroBranchRecord:
        if strategy == "acp_fork":
            return await self._run_acp_branch_with_retries(
                run_id=run_id,
                user_id=user_id,
                step=step,
                snapshot=snapshot,
                model_selection=model_selection,
                macro=macro,
                strategy_metadata=strategy_metadata,
                retain_history=retain_history,
                retention_source=retention_source,
            )

        attempts = 0
        last_error = "branch failed"
        last_error_code = "branch_failed"
        max_attempts = max(1, macro.execution.retries_per_branch + 1)
        prompt = step.prompt or ""
        for _ in range(max_attempts):
            cancelled_branch = await self._cancelled_branch_if_requested(run_id, step)
            if cancelled_branch is not None:
                return cancelled_branch
            attempts += 1
            try:
                result = await asyncio.wait_for(
                    self.branch_runner.run_branch(
                        prompt=prompt,
                        snapshot=snapshot,
                        model_selection=model_selection,
                    ),
                    timeout=macro.execution.timeout_seconds,
                )
            except TimeoutError:
                last_error_code = "timeout"
                last_error = f"Branch timed out after {macro.execution.timeout_seconds} seconds."
            except LLMPolicyRefusal as exc:  # moderation is deterministic: a failed branch, never retried
                last_error_code, last_error = "llm_policy_refused", str(exc.detail)
                break
            except Exception as exc:  # noqa: BLE001 - branch failures are recorded per branch
                last_error_code = "branch_failed"
                last_error = redact_sensitive_text(str(exc) or type(exc).__name__)
            else:
                if result.status != "completed":
                    last_error_code = result.error_code or "branch_failed"
                    last_error = redact_sensitive_text(
                        result.error_message or result.error_code or "branch failed"
                    )
                else:
                    usage = dict(result.usage)
                    usage["branch_strategy"] = strategy_metadata
                    return await self._repo_call(
                        "upsert_branch",
                        run_id,
                        step_id=step.id,
                        label=step.label,
                        status="completed",
                        output_text=result.text,
                        attempt_count=attempts,
                        prompt_digest=_digest(prompt),
                        citations=result.citations,
                        usage=usage,
                        acp_child_session_id=result.acp_child_session_id,
                        retained=retain_history,
                        execution_strategy="chat_native",
                        fallback_reason=fallback_reason,
                        retention_intent=retain_history,
                        retention_source=retention_source,
                    )
            if attempts < max_attempts:
                cancelled_branch = await self._cancelled_branch_if_requested(run_id, step)
                if cancelled_branch is not None:
                    return cancelled_branch
                await asyncio.sleep(min(2.0, 0.25 * (2 ** (attempts - 1))))

        return await self._repo_call(
            "upsert_branch",
            run_id,
            step_id=step.id,
            label=step.label,
            status="failed",
            attempt_count=attempts,
            prompt_digest=_digest(prompt),
            usage={"branch_strategy": strategy_metadata},
            retained=retain_history,
            execution_strategy="chat_native",
            fallback_reason=fallback_reason,
            retention_intent=retain_history,
            retention_source=retention_source,
            error_code=last_error_code,
            error_message=last_error,
        )

    async def _run_acp_branch_with_retries(
        self,
        *,
        run_id: str,
        user_id: str,
        step: MacroStep,
        snapshot: MacroContextSnapshot,
        model_selection: dict[str, Any],
        macro: MacroDefinition,
        strategy_metadata: dict[str, Any],
        retain_history: bool,
        retention_source: RetentionSource,
    ) -> MacroBranchRecord:
        prompt = step.prompt or ""
        if self.acp_branch_runner is None or snapshot.source_cut is None:
            return cast(
                MacroBranchRecord,
                await self._repo_call(
                    "upsert_branch",
                    run_id,
                    step_id=step.id,
                    label=step.label,
                    status="failed",
                    attempt_count=0,
                    prompt_digest=_digest(prompt),
                    usage={"branch_strategy": strategy_metadata},
                    retained=retain_history,
                    execution_strategy="acp_fork",
                    retention_intent=retain_history,
                    retention_source=retention_source,
                    error_code="acp_unavailable" if self.acp_branch_runner is None else "source_cut_unavailable",
                    error_message="ACP execution is unavailable for this branch.",
                    min_acp_generation=0,
                ),
            )

        try:
            owner_id = int(user_id)
        except (TypeError, ValueError):
            owner_id = -1
        if isinstance(user_id, bool) or owner_id < 0 or owner_id > (1 << 63) - 1:
            return cast(
                MacroBranchRecord,
                await self._repo_call(
                    "upsert_branch",
                    run_id,
                    step_id=step.id,
                    label=step.label,
                    status="failed",
                    attempt_count=0,
                    prompt_digest=_digest(prompt),
                    usage={"branch_strategy": strategy_metadata},
                    retained=retain_history,
                    execution_strategy="acp_fork",
                    retention_intent=retain_history,
                    retention_source=retention_source,
                    error_code="invalid_owner_id",
                    error_message="Invalid branch owner identifier.",
                    min_acp_generation=0,
                ),
            )

        try:
            source_cut = SourceCut.model_validate(snapshot.source_cut)
            BranchRef(user_id=owner_id, run_id=run_id, branch_id="validate")
        except ValidationError:
            return cast(
                MacroBranchRecord,
                await self._repo_call(
                    "upsert_branch",
                    run_id,
                    step_id=step.id,
                    label=step.label,
                    status="failed",
                    attempt_count=0,
                    prompt_digest=_digest(prompt),
                    usage={"branch_strategy": strategy_metadata},
                    retained=retain_history,
                    execution_strategy="acp_fork",
                    retention_intent=retain_history,
                    retention_source=retention_source,
                    error_code="source_cut_unavailable",
                    error_message="ACP source cut is invalid or unavailable.",
                    min_acp_generation=0,
                ),
            )

        branch_record: MacroBranchRecord = await self._repo_call(
            "upsert_branch",
            run_id,
            step_id=step.id,
            label=step.label,
            status="running",
            attempt_count=0,
            prompt_digest=_digest(prompt),
            usage={"branch_strategy": strategy_metadata},
            retained=retain_history,
            execution_strategy="acp_fork",
            retention_intent=retain_history,
            retention_source=retention_source,
            min_acp_generation=0,
        )
        if branch_record.acp_generation > 0 and branch_record.status in _TERMINAL_RUN_STATUSES:
            return branch_record
        branch_ref = BranchRef(user_id=owner_id, run_id=run_id, branch_id=branch_record.branch_id)
        max_attempts = max(1, macro.execution.retries_per_branch + 1)
        attempts = max(0, min(max_attempts, branch_record.attempt_count))
        last_error_code = "branch_failed"
        last_error = "branch failed"
        last_result: BranchPromptResult | None = None
        completed_stopped_generations: set[int] = set()
        attempt_min_gen = branch_record.acp_generation
        if branch_record.acp_generation > 0 and attempts >= max_attempts:
            last_result = self._inspect_attempt_state(
                BranchExecutionContext(
                    branch=branch_ref,
                    attempt=attempts,
                    create_key=_bounded_key(f"macro:{run_id}:{branch_record.branch_id}:a{attempts}:create"),
                    prompt_key=_bounded_key(f"macro:{run_id}:{branch_record.branch_id}:a{attempts}:prompt"),
                    source_cut=source_cut,
                    strategy="acp_fork",
                    retain_history=retain_history,
                    retention_source=retention_source,
                )
            )
            if last_result is not None:
                if last_result.error_code:
                    last_error_code = last_result.error_code
                if last_result.error_message:
                    last_error = redact_sensitive_text(last_result.error_message)
                if last_result.acp_generation is not None:
                    attempt_min_gen = max(attempt_min_gen, last_result.acp_generation)
                    if last_result.acp_generation >= 1 and last_result.acp_runtime_status == "stopped":
                        completed_stopped_generations.add(last_result.acp_generation)

        for _ in range(max_attempts - attempts):
            cancelled_branch = await self._cancelled_branch_if_requested(
                run_id,
                step,
                branch_id=branch_record.branch_id,
                attempt_count=attempts,
                retained=retain_history,
                execution_strategy="acp_fork",
                retention_intent=retain_history,
                retention_source=retention_source,
                min_acp_generation=branch_record.acp_generation,
            )
            if cancelled_branch is not None:
                self._reconcile_generations(branch_ref, completed_stopped_generations)
                return cancelled_branch
            attempts += 1
            pre_gen = branch_record.acp_generation
            pre_rev = branch_record.acp_history_revision
            attempt_min_gen = pre_gen
            execution_context = BranchExecutionContext(
                branch=branch_ref,
                attempt=attempts,
                create_key=_bounded_key(f"macro:{run_id}:{branch_record.branch_id}:a{attempts}:create"),
                prompt_key=_bounded_key(f"macro:{run_id}:{branch_record.branch_id}:a{attempts}:prompt"),
                source_cut=source_cut,
                strategy="acp_fork",
                retain_history=retain_history,
                retention_source=retention_source,
            )
            try:
                result = await asyncio.wait_for(
                    self.acp_branch_runner.run_branch(
                        prompt=prompt,
                        snapshot=snapshot,
                        model_selection=model_selection,
                        execution_context=execution_context,
                    ),
                    timeout=macro.execution.timeout_seconds,
                )
            except TimeoutError:
                last_error_code = "timeout"
                last_error = f"Branch timed out after {macro.execution.timeout_seconds} seconds."
                last_result = self._inspect_attempt_state(execution_context)
                if last_result is not None and last_result.acp_generation is not None:
                    attempt_min_gen = max(pre_gen, last_result.acp_generation)
                if (
                    last_result is not None
                    and last_result.acp_generation is not None
                    and last_result.acp_generation >= 1
                    and last_result.acp_runtime_status == "stopped"
                ):
                    completed_stopped_generations.add(last_result.acp_generation)
                break
            except asyncio.CancelledError:
                inspected = self._inspect_attempt_state(execution_context)
                inspected_gen = inspected.acp_generation if (inspected and inspected.acp_generation is not None) else 0
                if inspected is not None and inspected.acp_generation is not None and inspected.acp_generation >= 1:
                    if inspected.acp_runtime_status == "stopped":
                        completed_stopped_generations.add(inspected.acp_generation)
                await self._repo_call(
                    "upsert_branch",
                    run_id,
                    step_id=step.id,
                    branch_id=branch_record.branch_id,
                    label=step.label,
                    status="cancelled",
                    attempt_count=attempts,
                    prompt_digest=_digest(prompt),
                    usage=self._acp_failure_usage(strategy_metadata, inspected),
                    acp_child_session_id=inspected.acp_child_session_id if inspected else None,
                    acp_root_session_id=inspected.acp_root_session_id if inspected else None,
                    acp_latest_session_id=inspected.acp_latest_session_id if inspected else None,
                    acp_generation=inspected.acp_generation if inspected else None,
                    acp_history_revision=inspected.acp_history_revision if inspected else None,
                    acp_history_status=self._safe_retry_history_status(branch_record, inspected),
                    acp_runtime_status=inspected.acp_runtime_status if inspected else None,
                    acp_active_receipt_id=inspected.acp_active_receipt_id if inspected else None,
                    acp_cleanup_receipt_id=inspected.acp_cleanup_receipt_id if inspected else None,
                    retained=retain_history,
                    execution_strategy="acp_fork",
                    retention_intent=retain_history,
                    retention_source=retention_source,
                    error_code="cancelled",
                    error_message="ACP branch execution was cancelled.",
                    min_acp_generation=max(pre_gen, inspected_gen),
                )
                self._reconcile_generations(branch_ref, completed_stopped_generations)
                raise
            except Exception as exc:  # noqa: BLE001 - uncertain ACP outcome never retries or falls back native
                last_error_code = "recovery_required"
                last_error = redact_sensitive_text(str(exc) or type(exc).__name__)
                last_result = self._inspect_attempt_state(execution_context)
                if last_result is not None and last_result.acp_generation is not None:
                    attempt_min_gen = max(pre_gen, last_result.acp_generation)
                    if last_result.acp_generation >= 1 and last_result.acp_runtime_status == "stopped":
                        completed_stopped_generations.add(last_result.acp_generation)
                break

            result_gen = result.acp_generation if result.acp_generation is not None else 0
            attempt_min_gen = max(pre_gen, result_gen)
            if (
                result.acp_generation is not None
                and result.acp_generation >= 1
                and result.acp_runtime_status == "stopped"
            ):
                completed_stopped_generations.add(result.acp_generation)

            if result.acp_generation is not None and result.acp_generation < branch_record.acp_generation:
                existing = await self._get_branch_by_id(run_id, branch_record.branch_id)
                if existing is not None:
                    self._reconcile_generations(branch_ref, completed_stopped_generations)
                    return existing

            last_result = result
            if result.status == "completed":
                usage = dict(result.usage)
                usage["branch_strategy"] = strategy_metadata
                if result.cleanup_error_code:
                    usage["cleanup_error_code"] = result.cleanup_error_code
                head_advanced = True
                if (
                    retain_history
                    and result.acp_history_status == "saved"
                    and result.acp_latest_session_id
                    and result.acp_active_receipt_id
                    and result.acp_generation is not None
                    and result.acp_generation >= pre_gen
                    and result.acp_generation >= 1
                ):
                    head_advanced = bool(
                        await self._repo_call(
                            "advance_acp_head",
                            run_id,
                            branch_record.branch_id,
                            pre_gen,
                            pre_rev,
                            result.acp_latest_session_id,
                            result.acp_active_receipt_id,
                            new_generation=result.acp_generation,
                            root_session_id=result.acp_root_session_id,
                            user_id=user_id,
                        )
                    )
                if not head_advanced:
                    existing = await self._get_branch_by_id(run_id, branch_record.branch_id)
                    if existing is not None:
                        self._reconcile_generations(branch_ref, completed_stopped_generations)
                        return existing
                saved_branch = cast(
                    MacroBranchRecord,
                    await self._repo_call(
                        "upsert_branch",
                        run_id,
                        step_id=step.id,
                        branch_id=branch_record.branch_id,
                        label=step.label,
                        status="completed",
                        output_text=result.text,
                        attempt_count=attempts,
                        prompt_digest=_digest(prompt),
                        citations=result.citations,
                        usage=usage,
                        acp_child_session_id=None if retain_history and result.acp_history_status == "saved" else result.acp_child_session_id,
                        acp_root_session_id=None if retain_history and result.acp_history_status == "saved" else result.acp_root_session_id,
                        acp_latest_session_id=result.acp_latest_session_id,
                        acp_generation=result.acp_generation,
                        acp_history_revision=result.acp_history_revision,
                        acp_history_status=result.acp_history_status,
                        acp_runtime_status=result.acp_runtime_status,
                        acp_active_receipt_id=result.acp_active_receipt_id,
                        acp_cleanup_receipt_id=result.acp_cleanup_receipt_id,
                        acp_history_expires_at=result.acp_history_expires_at,
                        retained=retain_history,
                        execution_strategy="acp_fork",
                        retention_intent=retain_history,
                        retention_source=retention_source,
                        min_acp_generation=attempt_min_gen,
                    ),
                )
                self._reconcile_generations(branch_ref, completed_stopped_generations)
                return saved_branch

            last_error_code = result.error_code or "branch_failed"
            last_error = redact_sensitive_text(
                result.error_message or result.error_code or "branch failed"
            )
            branch_record = await self._repo_call(
                "upsert_branch",
                run_id,
                step_id=step.id,
                branch_id=branch_record.branch_id,
                label=step.label,
                status="running",
                attempt_count=attempts,
                prompt_digest=_digest(prompt),
                usage={"branch_strategy": strategy_metadata},
                acp_child_session_id=result.acp_child_session_id,
                acp_root_session_id=result.acp_root_session_id,
                acp_latest_session_id=result.acp_latest_session_id,
                acp_generation=result.acp_generation,
                acp_history_revision=result.acp_history_revision,
                acp_history_status=self._safe_retry_history_status(branch_record, result),
                acp_runtime_status=result.acp_runtime_status,
                acp_active_receipt_id=result.acp_active_receipt_id,
                acp_cleanup_receipt_id=result.acp_cleanup_receipt_id,
                retained=retain_history,
                execution_strategy="acp_fork",
                retention_intent=retain_history,
                retention_source=retention_source,
                min_acp_generation=attempt_min_gen,
            )
            if branch_record.acp_generation > attempt_min_gen:
                self._reconcile_generations(branch_ref, completed_stopped_generations)
                return branch_record
            if result.retry_disposition not in {"retryable_prelaunch", "retryable_after_stop"}:
                break
            if attempts < max_attempts:
                cancelled_branch = await self._cancelled_branch_if_requested(
                    run_id,
                    step,
                    branch_id=branch_record.branch_id,
                    attempt_count=attempts,
                    retained=retain_history,
                    execution_strategy="acp_fork",
                    retention_intent=retain_history,
                    retention_source=retention_source,
                    min_acp_generation=branch_record.acp_generation,
                )
                if cancelled_branch is not None:
                    self._reconcile_generations(branch_ref, completed_stopped_generations)
                    return cancelled_branch
                await asyncio.sleep(min(2.0, 0.25 * (2 ** (attempts - 1))))

        final_usage = self._acp_failure_usage(strategy_metadata, last_result)
        failed_branch = cast(
            MacroBranchRecord,
            await self._repo_call(
                "upsert_branch",
                run_id,
                step_id=step.id,
                branch_id=branch_record.branch_id,
                label=step.label,
                status="failed",
                attempt_count=attempts,
                prompt_digest=_digest(prompt),
                usage=final_usage,
                acp_child_session_id=last_result.acp_child_session_id if last_result else None,
                acp_root_session_id=last_result.acp_root_session_id if last_result else None,
                acp_latest_session_id=last_result.acp_latest_session_id if last_result else None,
                acp_generation=last_result.acp_generation if last_result else None,
                acp_history_revision=last_result.acp_history_revision if last_result else None,
                acp_history_status=self._safe_retry_history_status(branch_record, last_result),
                acp_runtime_status=last_result.acp_runtime_status if last_result else None,
                acp_active_receipt_id=last_result.acp_active_receipt_id if last_result else None,
                acp_cleanup_receipt_id=last_result.acp_cleanup_receipt_id if last_result else None,
                retained=retain_history,
                execution_strategy="acp_fork",
                retention_intent=retain_history,
                retention_source=retention_source,
                error_code=last_error_code,
                error_message=last_error,
                min_acp_generation=attempt_min_gen,
            ),
        )
        self._reconcile_generations(branch_ref, completed_stopped_generations)
        return failed_branch

    def _inspect_attempt_state(self, execution_context: BranchExecutionContext) -> BranchPromptResult | None:
        inspector = getattr(self.acp_branch_runner, "inspect_attempt_state", None)
        if not callable(inspector):
            return None
        try:
            inspected = inspector(execution_context)
        except Exception as exc:  # noqa: BLE001 - best-effort durable inspection after timeout/cancel
            logger.warning(
                "Chat macro failed to inspect ACP attempt state run={} branch={} attempt={}: {}",
                execution_context.branch.run_id,
                execution_context.branch.branch_id,
                execution_context.attempt,
                type(exc).__name__,
            )
            return None
        return inspected if isinstance(inspected, BranchPromptResult) else None

    def _reconcile_generations(self, branch: BranchRef, generations: set[int]) -> None:
        reconciler = getattr(self.acp_branch_runner, "reconcile_branch_receipts", None)
        if not callable(reconciler):
            return
        for generation in sorted(generations):
            try:
                reconciler(branch, generation)
            except Exception as exc:  # noqa: BLE001 - receipt reconciliation failure leaves rows safe for retry
                logger.warning(
                    "Chat macro failed to reconcile ACP receipts run={} branch={} generation={}: {}",
                    branch.run_id,
                    branch.branch_id,
                    generation,
                    type(exc).__name__,
                )

    async def _get_branch_by_id(self, run_id: str, branch_id: str) -> MacroBranchRecord | None:
        branches = cast(list[MacroBranchRecord], await self._repo_call("list_branches", run_id))
        return next((b for b in branches if b.branch_id == branch_id), None)

    @staticmethod
    def _safe_retry_history_status(
        branch_record: MacroBranchRecord,
        result: BranchPromptResult | None,
    ) -> str | None:
        if result is None:
            return None
        # Do not create a mixed-generation chimera (prior retained session ID + "none").
        if (
            result.acp_latest_session_id is None
            and result.acp_history_status == "none"
            and branch_record.acp_latest_session_id is not None
        ):
            return None
        return result.acp_history_status

    @staticmethod
    def _acp_failure_usage(
        strategy_metadata: dict[str, Any],
        result: BranchPromptResult | None,
    ) -> dict[str, Any]:
        usage: dict[str, Any] = dict(result.usage) if result is not None else {}
        usage["branch_strategy"] = strategy_metadata
        if result is not None and result.cleanup_error_code:
            usage["cleanup_error_code"] = result.cleanup_error_code
        if result is not None and result.retry_disposition:
            usage["retry_disposition"] = result.retry_disposition
        return usage

    async def _merge_outputs(
        self,
        *,
        profile: MacroOutputProfile,
        outputs: Mapping[str, str],
        failed_branches: list[MacroBranchRecord],
        branch_outputs: list[MacroBranchRecord],
    ) -> str:
        failed_payloads = [branch.model_dump(mode="json") for branch in failed_branches]
        branch_payloads = [branch.model_dump(mode="json") for branch in branch_outputs]
        if self.merge_runner is not None:
            return str(
                await _maybe_await(
                    self.merge_runner(
                        profile=profile,
                        outputs=dict(outputs),
                        failed_branches=failed_payloads,
                        branch_outputs=branch_payloads,
                    )
                )
            )
        return render_output_profile(
            profile,
            outputs,
            failed_branches=failed_payloads,
            branch_outputs=branch_payloads,
        )

    def _resolve_output_profile(
        self,
        run: MacroRunRecord,
        macro: MacroDefinition,
    ) -> MacroOutputProfile:
        profile_name = run.output_profile or run.normalized_args.get("output_profile") or macro.output_profile
        return self.settings.output_profiles.get(str(profile_name), self.settings.output_profiles["default"])


def _planned_branch_steps(
    macro: MacroDefinition,
    normalized_args: dict[str, Any],
    settings: MacroExecutorSettings,
) -> list[MacroStep]:
    if macro.command == "wrapup" and normalized_args.get("preset") == "dev_handoff":
        steps = _dev_handoff_steps()
    else:
        steps = [step for step in macro.steps if step.type == "branch_prompt"]
    for index, question in enumerate(normalized_args.get("question") or [], start=1):
        steps.append(
            MacroStep(
                id=f"custom_{index}",
                type="branch_prompt",
                label=f"Custom {index}",
                output=f"custom_{index}",
                prompt=str(question),
            )
        )
    max_branches = max(1, min(settings.max_branches, macro.execution.max_branches))
    if len(steps) > max_branches:
        raise MacroExecutionError("macro branch count exceeds configured limit")
    return steps


def _dev_handoff_steps() -> list[MacroStep]:
    return [
        MacroStep(
            id="summary",
            type="branch_prompt",
            label="Summary",
            output="summary",
            prompt="Summarize the implementation state for developer handoff.",
        ),
        MacroStep(
            id="changes",
            type="branch_prompt",
            label="Changes",
            output="changes",
            prompt="List the concrete code, test, and documentation changes.",
        ),
        MacroStep(
            id="verification",
            type="branch_prompt",
            label="Verification",
            output="verification",
            prompt="Summarize verification commands, results, and remaining skips.",
        ),
        MacroStep(
            id="risks",
            type="branch_prompt",
            label="Risks",
            output="risks",
            prompt="Identify risks, assumptions, and likely follow-up review points.",
        ),
        MacroStep(
            id="next_steps",
            type="branch_prompt",
            label="Next steps",
            output="next_steps",
            prompt="List the next steps needed to continue the work.",
        ),
    ]


def _default_model_available(selection: dict[str, Any]) -> bool:
    del selection
    return True


def _sync_requested(args: dict[str, Any]) -> bool:
    return bool(args.get("sync")) or str(args.get("mode") or "").lower() == "sync"


def _include_branch_outputs(args: dict[str, Any], profile: MacroOutputProfile) -> bool:
    return bool(args.get("include_branches")) and profile.include_branch_outputs


def _resolve_run_retention(
    *,
    snapshot: MacroContextSnapshot,
    normalized_args: dict[str, Any],
    macro: MacroDefinition,
    user_preference: bool,
) -> tuple[bool, RetentionSource]:
    if snapshot.retention_intent is not None and snapshot.retention_source is not None:
        return snapshot.retention_intent, snapshot.retention_source
    return resolve_retention_intent(
        normalized_args,
        frozenset(snapshot.supplied_args),
        macro,
        user_preference,
    )


def _bounded_key(raw: str) -> str:
    if len(raw) <= 256:
        return raw
    return f"macro:{hashlib.sha256(raw.encode('utf-8')).hexdigest()}"


def _estimated_total_tokens(snapshot: MacroContextSnapshot, steps: list[MacroStep]) -> int:
    prompt_tokens = sum(max(1, len(step.prompt or "") // 4) for step in steps)
    return (int(snapshot.token_estimate or 0) * len(steps)) + prompt_tokens


def _all_failed_report(branches: list[MacroBranchRecord]) -> str:
    lines = ["All branch prompts failed."]
    for branch in branches:
        label = branch.label or branch.step_id
        error = redact_sensitive_text(branch.error_message or branch.error_code or "failed")
        lines.append(f"- {label}: {error}")
    return "\n".join(lines)


def _merge_failed_report(exc: Exception, branches: list[MacroBranchRecord]) -> str:
    blocks = [f"Merge failed: {type(exc).__name__}"]
    for branch in branches:
        if branch.output_text:
            blocks.append(f"## {branch.label or branch.step_id}\n\n{branch.output_text}")
    return "\n\n".join(blocks)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value
