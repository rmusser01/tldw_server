"""Execute a single frozen bootstrap candidate under the owning Jobs lease."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from ...DB_Management.prompt_studio_db.repositories.bootstrap import lease_guard
from ...exceptions import SanitizedProviderStreamError
from ..optimization_model_config import bootstrap_options
from ..structured_prompts.assembler import render_example_messages
from .bootstrap_examples import select_diverse
from .bootstrap_holdout import RENDERER_VERSION, fingerprint
from .comparison_scores import held_out_report, side_outcome
from .program_evaluator import ProgramEvaluator
from .prompt_executor import PromptExecutor
from .test_runner import TestRunner


class _FrozenRunData:
    """Serve frozen rendering and grading inputs while keeping permissions and run storage live."""

    def __init__(self, db: Any, snapshot: dict, validate: Callable[[], bool]):
        self.db = db
        self.snapshot = snapshot
        self.validate = validate
        self.client_id = db.client_id
        sources = snapshot.get("sources") or {"original": snapshot["prompt"]}
        self.project_id = sources["original"]["project_id"]
        self.prompts = {source["id"]: source for source in sources.values()}

    def get_prompt(self, prompt_id: int) -> dict | None:
        if not self.validate():
            raise RuntimeError("Bootstrap execution lease is unavailable")
        live = self.db.get_prompt(prompt_id)
        if not live or live["project_id"] != self.project_id:
            raise ValueError("A selected prompt is unavailable")
        return self.prompts.get(prompt_id)

    def get_test_case(self, case_id: int) -> dict:
        if not self.validate():
            raise RuntimeError("Bootstrap execution lease is unavailable")
        live = self.db.get_test_case(case_id)
        if not live or live["project_id"] != self.project_id:
            raise ValueError("A selected case is unavailable")
        frozen: dict = self.snapshot["cases"][str(case_id)]
        return frozen

    def get_signature(self, signature_id: int) -> dict | None:
        signature: dict | None = self.snapshot.get("signature") or self.snapshot.get("signatures", {}).get(str(signature_id))
        if signature and signature["id"] == signature_id:
            return signature
        return None

    def get_project(self, project_id: int) -> dict | None:
        project: dict | None = self.db.get_project(project_id)
        return project

    def create_test_run(self, **kwargs: Any) -> dict:
        with lease_guard(self.validate):
            if not self.validate():
                raise RuntimeError("Bootstrap execution lease is unavailable")
            run: dict = self.db.create_test_run(**kwargs)
            return run


async def _prepare_execution(
    db: Any,
    optimization_id: int,
    *,
    attempt: int,
    lease: str,
    validate_lease: Callable[[], bool],
    validate_access: Callable[[str], Awaitable[None]] | None = None,
    model_config: dict,
    provider_credentials: Any,
    on_provider_success: Callable[[], Awaitable[None]] | None,
    renderer_version: str,
) -> tuple:
    """Claim one attempt and share live authority, inference and error handling."""

    def validate() -> None:
        if not validate_lease():
            raise RuntimeError("Bootstrap execution lease is unavailable")

    validate()
    if not db.claim_bootstrap_attempt(optimization_id, attempt=attempt, lease=lease, validate_lease=validate_lease):
        raise RuntimeError("Bootstrap execution lease changed")
    # A previous attempt may have checkpointed while this attempt was taking ownership.
    state = db.get_bootstrap_state(optimization_id)
    snapshot = state["snapshot"]

    async def check_authority() -> None:
        validate()
        if state.get("version") == 1 and not db.bootstrap.active(optimization_id, attempt, lease):
            raise RuntimeError("Ablation lease lost")
        if validate_access is not None:
            await validate_access(snapshot["actor"])
            validate()

    await check_authority()
    if snapshot["renderer_version"] != renderer_version:
        raise ValueError("Unsupported bootstrap renderer version")
    data = _FrozenRunData(db, snapshot, validate_lease)
    runner = TestRunner(data)

    async def after_provider() -> None:
        if state.get("version") == 1 and not state["provider_succeeded"]:
            await check_authority()
            db.bootstrap.provider_succeeded(
                optimization_id, attempt=attempt, lease=lease, validate_lease=validate_lease
            )
            state["provider_succeeded"] = True
        if on_provider_success is not None:
            await on_provider_success()
        await check_authority()

    async def execute(version: int, case_id: int, *, binding: dict | None = None) -> dict:
        await check_authority()
        prompt = data.prompts[version]
        if prompt.get("signature_id") and not db.get_signature(prompt["signature_id"]):
            raise ValueError("The selected signature is unavailable")
        if not db.get_project(prompt["project_id"]):
            raise ValueError("The selected project is unavailable")
        if snapshot["graders"][str(case_id)] == "python":
            if not ProgramEvaluator.is_enabled_for_project(db, prompt["project_id"]):
                raise ValueError("Program evaluation is no longer enabled")
            if ProgramEvaluator().execution_settings() != snapshot.get("program_settings"):
                raise ValueError("Program evaluation settings changed after admission")
        try:
            options: dict[str, Any] = {"ablation_binding": binding} if binding else {}
            result = await runner.run_single_test(
                prompt_id=version,
                test_case_id=case_id,
                model_config=model_config,
                provider_credentials=provider_credentials,
                on_provider_success=after_provider,
                strict_provider_errors=True,
                **options,
            )
        except SanitizedProviderStreamError as error:
            await check_authority()
            if error.code not in {"provider_unavailable", "provider_output_limit"}:
                raise
            result = {"actual": {"error_code": error.code}, "success": False}
        await check_authority()
        return result

    return state, data, validate, check_authority, execute


async def run_held_out(
    db: Any,
    optimization_id: int,
    *,
    attempt: int,
    lease: str,
    validate_lease: Callable[[], bool],
    validate_access: Callable[[str], Awaitable[None]] | None = None,
    model_config: dict,
    provider_credentials: Any,
    on_provider_success: Callable[[], Awaitable[None]] | None,
) -> dict:
    """Build one candidate, resume missing held-out sides, and compute a paired decision."""

    state, data, validate, check_authority, execute = await _prepare_execution(
        db,
        optimization_id,
        attempt=attempt,
        lease=lease,
        validate_lease=validate_lease,
        validate_access=validate_access,
        model_config=model_config,
        provider_credentials=provider_credentials,
        on_provider_success=on_provider_success,
        renderer_version=RENDERER_VERSION,
    )
    snapshot = state["snapshot"]
    prompt = snapshot["prompt"]
    baseline = prompt["id"]
    preview = snapshot["preview"]
    target_metric = preview["target_metric"]
    sides = state["sides"]
    candidate = state.get("candidate_id")
    demos = state.get("demonstrations") or []
    if candidate is None and preview["ready"] and not state.get("training_exhausted"):
        settings = bootstrap_options(snapshot["config"])
        demo_limit = settings.get("max_examples_per_prompt", 3)
        training = preview["training_ids"][: settings.get("num_samples")]
        # All eligible answers tie at a full pass. Break ties in frozen order
        # for "best", or shuffle reproducibly across redelivery for "random".
        method = settings.get("selection_method", "best")
        if method == "random":
            training.sort(key=lambda case_id: fingerprint([preview["digest"], case_id]))
        for case_id in training:
            key = str(case_id)
            case = data.get_test_case(case_id)
            if case.get("grading_mode") == "exact_response":
                answer = case["expected_outputs"]["response"]
            else:
                result = await execute(baseline, case_id)
                grade = side_outcome(result)
                if grade["outcome"] != "graded" or grade["score"] != 1 or not result.get("success"):
                    continue
                answer = (result.get("actual") or {}).get("response")
                if not isinstance(answer, str) or not answer.strip():
                    continue
            demos.append(
                {
                    "source_case_id": case_id,
                    "source_task_digest": (snapshot.get("task_digests") or {}).get(key),
                    "inputs": {"messages": snapshot["messages"][key]},
                    "outputs": {"response": answer},
                }
            )
            if len(demos) >= demo_limit and (method != "diverse" or demo_limit == 1):
                break
        if method == "diverse":
            demos = select_diverse(demos, demo_limit)

        def create_candidate() -> dict:
            validate()
            candidate: dict = db.create_prompt_version(
                baseline,
                name=f"{prompt['name']} (Bootstrap)",
                change_description="Add reviewed training examples",
                allow_historical_parent=True,
                frozen_signature=snapshot.get("signature"),
                prompt_format=prompt.get("prompt_format") or "legacy",
                prompt_schema_version=prompt.get("prompt_schema_version"),
                prompt_definition=prompt.get("prompt_definition"),
                system_prompt=prompt.get("system_prompt"),
                user_prompt=prompt.get("user_prompt"),
                modules_config=prompt.get("modules_config"),
                few_shot_examples=[*(prompt.get("few_shot_examples") or []), *demos],
            )
            return candidate

        await check_authority()
        if demos:
            candidate = db.ensure_bootstrap_candidate(
                optimization_id,
                attempt=attempt,
                lease=lease,
                demonstrations=demos,
                create=create_candidate,
                validate_lease=validate_lease,
            )
        else:
            db.bootstrap.finish_without_candidate(
                optimization_id, attempt=attempt, lease=lease, validate_lease=validate_lease
            )

    if candidate is not None:
        data.prompts[candidate] = {
            **prompt,
            "id": candidate,
            "few_shot_examples": [*(prompt.get("few_shot_examples") or []), *demos],
        }
        demo_length = sum(len(m["content"]) for m in render_example_messages(demos))
        for case_id in preview["held_out_ids"]:
            base_length = sum(len(m["content"]) for m in snapshot["messages"][str(case_id)])
            pair = sides.setdefault(str(case_id), {})
            for side, version in (("baseline", baseline), ("candidate", candidate)):
                if (pair.get(side) or {}).get("outcome") in {"graded", "failed"}:
                    continue
                if side == "candidate" and base_length + demo_length > PromptExecutor.MAX_TOTAL_PROMPT_LENGTH:
                    # A truncated question would compare two different tasks.
                    await check_authority()
                    data.get_test_case(case_id)
                    data.get_prompt(version)
                    outcome = {"outcome": "failed", "score": None, "reason": "prompt_length_limit", "run_id": None}
                else:
                    raw = await execute(version, case_id)
                    outcome = side_outcome(raw, metric=target_metric)
                validate()
                if not db.checkpoint_bootstrap_side(
                    optimization_id,
                    attempt=attempt,
                    lease=lease,
                    case_id=case_id,
                    side=side,
                    outcome=outcome,
                    validate_lease=validate_lease,
                ):
                    raise RuntimeError("Bootstrap checkpoint lost its lease")
                pair[side] = outcome

    reason = (
        None if candidate is not None else ("no_usable_demonstrations" if preview["ready"] else "insufficient_groups")
    )
    report = held_out_report(snapshot, sides, candidate_id=candidate, reason=reason)
    preferred = report["recommended_prompt_id"]
    initial = report["baseline_mean"]
    final = report["candidate_mean"] if preferred == candidate else initial
    await check_authority()
    return {
        "optimized_prompt_id": preferred,
        "initial_score": initial,
        "final_score": final,
        "improvement": final - initial if final is not None and initial is not None else 0.0,
        "iterations": int(candidate is not None),
        "final_metrics": {"held_out": report},
    }
