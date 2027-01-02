# optimization_engine.py
# MIPRO-style optimization engine for Prompt Studio

import json
import random
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from enum import Enum
from typing import Any, Optional

import numpy as np
from loguru import logger

from tldw_Server_API.app.core.DB_Management.PromptStudioDatabase import PromptStudioDatabase
from tldw_Server_API.app.core.Logging.log_context import log_context
from tldw_Server_API.app.core.Prompt_Management.prompt_studio import ws_connections
from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
    ProviderCallCredentials,
)

from ..optimization_model_config import (
    bootstrap_options,
    normalize_durable_optimization_config,
    optimization_execution_strategy,
    reconcile_optimization_strategy,
    strip_sensitive_optimization_config,
)
from . import mcts_optimizer as mcts_optimizer_module
from .bootstrap_examples import example_diversity, example_output, select_diverse
from .comparison_scores import CaseScores, report_evaluation_failures, reviewed_grading_mode
from .evaluation_metrics import EvaluationMetrics
from .mcts_optimizer import MCTSOptimizer
from .optimization_budget import OptimizationTokenBudget
from .optimization_strategies import IterativeRefinementOptimizer
from .prompt_executor import PromptExecutor
from .test_runner import TestRunner
from .types_common import MetricType

########################################################################################################################
# Metric Types
# Moved to types_common.py to avoid circular imports. Re-imported here for API stability.

########################################################################################################################
# Optimization Strategies

class OptimizationStrategy(str, Enum):
    """Optimization strategies available."""

    MIPRO = "mipro"  # Multi-Instruction Prompt Optimization
    BOOTSTRAP = "bootstrap"  # Bootstrap few-shot examples
    ITERATIVE = "iterative"  # Iterative refinement
    GENETIC = "genetic"  # Genetic algorithm
    BAYESIAN = "bayesian"  # Bayesian optimization
    GRID_SEARCH = "grid_search"  # Grid search
    RANDOM_SEARCH = "random_search"  # Random search


def _next_variant_version(cursor, project_id: int, variant_name: str, base_version: Any) -> int:
    cursor.execute(
        """
            SELECT COALESCE(MAX(version_number), 0)
            FROM prompt_studio_prompts
            WHERE project_id = ? AND name = ?
        """,
        (project_id, variant_name),
    )
    row = cursor.fetchone()
    existing_max = int(row[0] or 0) if row else 0
    return max(existing_max, int(base_version or 0)) + 1

########################################################################################################################
# MIPRO Optimizer

class MIPROOptimizer:
    """
    Multi-Instruction Prompt Optimization (MIPRO) implementation.
    Based on DSPy's MIPRO approach for optimizing prompt instructions.
    """

    def __init__(self, db: PromptStudioDatabase, test_runner: TestRunner):
        """
        Initialize MIPRO optimizer.

        Args:
            db: Database instance
            test_runner: Test runner for evaluations
        """
        self.db = db
        self.test_runner = test_runner
        self.executor = PromptExecutor(db)
        self.metrics = EvaluationMetrics()
        # Optional context populated by callers (e.g., JobProcessor)
        self.optimization_id: Optional[int] = None

    @report_evaluation_failures
    async def optimize(self, initial_prompt_id: int, test_case_ids: list[int],
                       model_config: dict[str, Any], max_iterations: int = 20,
                       target_metric: MetricType = MetricType.ACCURACY,
                       min_improvement: float = 0.01,
                       provider_credentials: ProviderCallCredentials | None = None,
                       on_provider_success: Callable[[], Awaitable[None]] | None = None,
                       is_cancelled: Callable[[], bool] | None = None,
                       ) -> dict[str, Any]:
        """
        Optimize a prompt using MIPRO strategy.

        Args:
            initial_prompt_id: Starting prompt ID
            test_case_ids: Test cases for evaluation
            model_config: Model configuration
            max_iterations: Maximum optimization iterations
            target_metric: Metric to optimize
            min_improvement: Minimum improvement to continue

        Returns:
            Optimization results
        """
        with log_context(ps_component="opt_engine", strategy="mipro", prompt_id=initial_prompt_id, optimization_id=getattr(self, "optimization_id", None)):
            logger.info("Starting MIPRO optimization for prompt {}", initial_prompt_id)

        # Initialize
        current_prompt_id = initial_prompt_id
        best_prompt_id = initial_prompt_id
        best_score = await self._evaluate_prompt(
            initial_prompt_id,
            test_case_ids,
            model_config,
            target_metric,
            provider_credentials=provider_credentials,
            is_cancelled=is_cancelled,
            on_provider_success=on_provider_success,
        )

        initial_score = best_score
        iteration_history = []
        no_improvement_count = 0

        for iteration in range(max_iterations):
            if is_cancelled and is_cancelled():
                break
            logger.info("MIPRO iteration {}/{}", iteration + 1, max_iterations)

            # Generate instruction candidates
            candidates = await self._generate_instruction_candidates(
                current_prompt_id,
                best_score,
                iteration,
                model_config=model_config,
                provider_credentials=provider_credentials,
                is_cancelled=is_cancelled,
                on_provider_success=on_provider_success,
            )

            # Evaluate candidates
            candidate_scores = []
            for candidate in candidates:
                if is_cancelled and is_cancelled():
                    break
                # Create new prompt with candidate instruction
                new_prompt_id = await self._create_prompt_variant(
                    current_prompt_id, candidate
                )

                # Evaluate
                score = await self._evaluate_prompt(
                    new_prompt_id,
                    test_case_ids,
                    model_config,
                    target_metric,
                    provider_credentials=provider_credentials,
                    is_cancelled=is_cancelled,
                    on_provider_success=on_provider_success,
                )

                # Never compare a partially evaluated candidate with a full baseline.
                if is_cancelled and is_cancelled():
                    break
                candidate_scores.append((new_prompt_id, score, candidate))

            # Select best candidate
            if candidate_scores:
                candidate_scores.sort(key=lambda x: x[1], reverse=True)
                new_prompt_id, new_score, best_candidate = candidate_scores[0]

                # Track iteration
                iteration_data = {
                    "iteration": iteration + 1,
                    "prompt_id": new_prompt_id,
                    "score": new_score,
                    "improvement": new_score - best_score,
                    "instruction": best_candidate
                }
                iteration_history.append(iteration_data)

                # Check for improvement
                if new_score > best_score + min_improvement:
                    logger.info(f"Improvement found: {best_score:.3f} -> {new_score:.3f}")
                    best_score = new_score
                    best_prompt_id = new_prompt_id
                    current_prompt_id = new_prompt_id
                    no_improvement_count = 0
                else:
                    no_improvement_count += 1

                    # Early stopping
                    if no_improvement_count >= 3:
                        logger.info("Early stopping: No improvement for 3 iterations")
                        break

            # Check convergence
            if await self._check_convergence(iteration_history):
                logger.info("Convergence detected")
                break

        # Return optimization results
        return {
            "initial_prompt_id": initial_prompt_id,
            "optimized_prompt_id": best_prompt_id,
            "initial_score": initial_score,
            "final_score": best_score,
            "improvement": best_score - initial_score,
            "iterations": len(iteration_history),
            "iteration_history": iteration_history,
            "strategy": "MIPRO"
        }

    async def _generate_instruction_candidates(self, prompt_id: int,
                                              current_score: float,
                                              iteration: int,
                                              *,
                                              model_config: dict[str, Any],
                                              provider_credentials: ProviderCallCredentials | None = None,
                                              on_provider_success: Callable[[], Awaitable[None]] | None = None,
                                              is_cancelled: Callable[[], bool] | None = None,
                                              ) -> list[str]:
        """
        Generate instruction candidates for MIPRO.

        Args:
            prompt_id: Current prompt ID
            current_score: Current best score
            iteration: Current iteration number

        Returns:
            List of instruction candidates
        """
        # Get current prompt
        prompt = self._get_prompt(prompt_id)
        current_instruction = prompt.get("system_prompt", "")

        candidates = []

        # Strategy 1: Rephrase current instruction
        rephrased = await self._rephrase_instruction(
            current_instruction,
            model_config=model_config,
            provider_credentials=provider_credentials,
            on_provider_success=on_provider_success,
        )
        if rephrased:
            candidates.append(rephrased)

        if is_cancelled and is_cancelled():
            return candidates
        # Strategy 2: Add clarifying details
        detailed = await self._add_details(
            current_instruction,
            current_score,
            model_config=model_config,
            provider_credentials=provider_credentials,
            on_provider_success=on_provider_success,
        )
        if detailed:
            candidates.append(detailed)

        # Strategy 3: Simplify instruction
        if iteration > 5:  # Try simplification after some iterations
            if is_cancelled and is_cancelled():
                return candidates
            simplified = await self._simplify_instruction(
                current_instruction,
                model_config=model_config,
                provider_credentials=provider_credentials,
                on_provider_success=on_provider_success,
            )
            if simplified:
                candidates.append(simplified)

        # Strategy 4: Add examples
        with_examples = await self._add_examples(current_instruction)
        if with_examples:
            candidates.append(with_examples)

        # Strategy 5: Combine successful patterns
        if iteration > 10:
            combined = await self._combine_patterns(current_instruction)
            if combined:
                candidates.append(combined)

        return candidates[:5]  # Limit to 5 candidates per iteration

    async def _call_internal_llm(
        self,
        prompt: str,
        *,
        model_config: dict[str, Any],
        parameter_overrides: dict[str, Any],
        provider_credentials: ProviderCallCredentials | None = None,
        on_provider_success: Callable[[], Awaitable[None]] | None = None,
    ) -> str:
        parameters = dict(model_config.get("parameters") or {})
        parameters.update(parameter_overrides)
        result = await self.executor._call_llm(
            provider=str(model_config["provider"]),
            model=str(model_config["model"]),
            prompt=prompt,
            parameters=parameters,
            api_key_override=model_config.get("api_key"),
            app_config=model_config.get("app_config"),
            credentials_resolved=model_config.get("credentials_resolved") is True,
            provider_credentials=provider_credentials,
            timeout_seconds=parameters.get("timeout_seconds"),
            on_provider_success=on_provider_success,
        )
        return result["content"].strip()

    async def _rephrase_instruction(
        self,
        instruction: str,
        *,
        model_config: dict[str, Any],
        provider_credentials: ProviderCallCredentials | None = None,
        on_provider_success: Callable[[], Awaitable[None]] | None = None,
    ) -> Optional[str]:
        """Rephrase instruction using LLM."""
        prompt = f"""Rephrase the following instruction to be clearer and more effective.
Keep the same intent but improve clarity and specificity.

Original instruction:
{instruction}

Rephrased instruction:"""

        return await self._call_internal_llm(
            prompt,
            model_config=model_config,
            parameter_overrides={"temperature": 0.7, "max_tokens": 500},
            provider_credentials=provider_credentials,
            on_provider_success=on_provider_success,
        )

    async def _add_details(
        self,
        instruction: str,
        current_score: float,
        *,
        model_config: dict[str, Any],
        provider_credentials: ProviderCallCredentials | None = None,
        on_provider_success: Callable[[], Awaitable[None]] | None = None,
    ) -> Optional[str]:
        """Add clarifying details to instruction."""
        prompt = f"""The following instruction achieves {current_score:.1%} accuracy.
Add specific details and constraints to improve its effectiveness.

Current instruction:
{instruction}

Enhanced instruction with more details:"""

        return await self._call_internal_llm(
            prompt,
            model_config=model_config,
            parameter_overrides={"temperature": 0.8, "max_tokens": 500},
            provider_credentials=provider_credentials,
            on_provider_success=on_provider_success,
        )

    async def _simplify_instruction(
        self,
        instruction: str,
        *,
        model_config: dict[str, Any],
        provider_credentials: ProviderCallCredentials | None = None,
        on_provider_success: Callable[[], Awaitable[None]] | None = None,
    ) -> Optional[str]:
        """Simplify instruction by removing unnecessary complexity."""
        prompt = f"""Simplify the following instruction while keeping its core requirements.
Remove unnecessary words and complexity.

Complex instruction:
{instruction}

Simplified instruction:"""

        return await self._call_internal_llm(
            prompt,
            model_config=model_config,
            parameter_overrides={"temperature": 0.5, "max_tokens": 300},
            provider_credentials=provider_credentials,
            on_provider_success=on_provider_success,
        )

    async def _add_examples(self, instruction: str) -> Optional[str]:
        """Add few-shot examples to instruction."""
        # This would ideally use actual successful examples from test runs
        enhanced = f"""{instruction}

Here are some examples of the expected format:
- Example 1: [Input] -> [Expected Output]
- Example 2: [Input] -> [Expected Output]

Follow these examples for consistency."""

        return enhanced

    async def _combine_patterns(self, instruction: str) -> Optional[str]:
        """Combine successful patterns from history."""
        # This would analyze successful prompts and combine patterns
        # For now, return a variation
        return f"""Follow these guidelines:
1. {instruction}
2. Be precise and consistent
3. Validate your output before responding"""

    async def _evaluate_prompt(self, prompt_id: int, test_case_ids: list[int],
                              model_config: dict[str, Any],
                              target_metric: MetricType,
                              *,
                              provider_credentials: ProviderCallCredentials | None = None,
                              on_provider_success: Callable[[], Awaitable[None]] | None = None,
                              is_cancelled: Callable[[], bool] | None = None,
                              ) -> float:
        """Evaluate a prompt and return target metric score."""
        scores = CaseScores(prompt_id)

        for test_case_id in test_case_ids:
            if is_cancelled and is_cancelled():
                break
            runner_kwargs: dict[str, Any] = {
                "prompt_id": prompt_id,
                "test_case_id": test_case_id,
                "model_config": model_config,
                "metrics": [target_metric],
            }
            if provider_credentials is not None:
                runner_kwargs["provider_credentials"] = provider_credentials
            if on_provider_success is not None:
                runner_kwargs.update(
                    strict_provider_errors=True,
                    on_provider_success=on_provider_success,
                )
            result = await self.test_runner.run_single_test(**runner_kwargs)

            scores.add(test_case_id, result, target_metric.value)

        if not scores.validated and on_provider_success is not None:
            if not (is_cancelled and is_cancelled()):
                raise ValueError("Optimization requires one validated baseline result")
        return scores.mean

    async def _create_prompt_variant(self, base_prompt_id: int,
                                    new_instruction: str) -> int:
        """Create a new prompt variant with updated instruction."""
        # Get base prompt
        prompt = self._get_prompt(base_prompt_id)

        # Create new prompt variant: update system_prompt (instructions), preserve user_prompt
        with self.db.transaction() as conn:
            cursor = conn.cursor()
            variant_name = f"{prompt['name']} (Optimized)"
            version_number = _next_variant_version(
                cursor,
                int(prompt["project_id"]),
                variant_name,
                prompt.get("version_number"),
            )

            candidate = self.db.create_prompt(
                prompt["project_id"],
                variant_name,
                signature_id=prompt.get("signature_id"),
                system_prompt=new_instruction,
                user_prompt=prompt.get("user_prompt"),
                version_number=version_number,
                parent_version_id=base_prompt_id,
            )
        return candidate["id"]

    async def _check_convergence(self, history: list[dict[str, Any]]) -> bool:
        """Check if optimization has converged."""
        if len(history) < 5:
            return False

        # Check if last 5 scores are very similar
        recent_scores = [h["score"] for h in history[-5:]]
        std_dev = np.std(recent_scores)

        return std_dev < 0.001

    def _get_prompt(self, prompt_id: int) -> dict[str, Any]:
        """Get prompt from database."""
        with self.db.transaction() as conn:
            cursor = conn.cursor()

            cursor.execute("SELECT * FROM prompt_studio_prompts WHERE id = ?", (prompt_id,))
            row = cursor.fetchone()

            if row:
                return self.db._row_to_dict(cursor, row)
        return {}

########################################################################################################################
# Bootstrap Optimizer

class BootstrapOptimizer:
    """
    Bootstrap optimization for few-shot learning.
    Automatically selects best examples from test runs.
    """

    def __init__(self, db: PromptStudioDatabase, test_runner: TestRunner):
        """Initialize Bootstrap optimizer."""
        self.db = db
        self.test_runner = test_runner
        self.executor = PromptExecutor(db)
        self.optimization_id: Optional[int] = None

    @report_evaluation_failures
    async def optimize(self, prompt_id: int, test_case_ids: list[int],
                       model_config: dict[str, Any],
                       num_examples: int = 3,
                       selection_strategy: str = "diverse",
                       *,
                       quality_threshold: float | None = None,
                       provider_credentials: ProviderCallCredentials | None = None,
                       on_provider_success: Callable[[], Awaitable[None]] | None = None,
                       is_cancelled: Callable[[], bool] | None = None,
                       ) -> dict[str, Any]:
        """
        Optimize prompt by bootstrapping few-shot examples.

        Args:
            prompt_id: Base prompt ID
            test_case_ids: Test cases to use
            model_config: Model configuration
            num_examples: Number of examples to include
            selection_strategy: How to select examples (best, diverse, random)
            quality_threshold: Minimum grade, or None for historical fallback selection

        Returns:
            Optimization results
        """
        with log_context(ps_component="opt_engine", strategy="bootstrap", prompt_id=prompt_id, optimization_id=getattr(self, "optimization_id", None)):
            logger.info("Starting Bootstrap optimization for prompt {}", prompt_id)

        # Run initial evaluation to get examples
        test_runs = []
        original_scores = CaseScores(prompt_id)
        for test_case_id in test_case_ids:
            if is_cancelled and is_cancelled():
                break
            runner_kwargs = {
                "prompt_id": prompt_id,
                "test_case_id": test_case_id,
                "model_config": model_config,
            }
            if provider_credentials is not None:
                runner_kwargs["provider_credentials"] = provider_credentials
            if on_provider_success is not None:
                runner_kwargs.update(
                    strict_provider_errors=True,
                    on_provider_success=on_provider_success,
                )
            result = await self.test_runner.run_single_test(**runner_kwargs)
            test_runs.append(result)
            original_scores.add(test_case_id, result)

        if is_cancelled and is_cancelled():
            return self._partial_result(prompt_id, original_scores)

        # Select best examples
        examples = self._select_examples(test_runs, num_examples, selection_strategy, quality_threshold)
        if not examples and quality_threshold is not None:
            if not original_scores.validated and on_provider_success is not None:
                raise ValueError("Optimization requires one validated baseline result")
            return {
                "initial_prompt_id": prompt_id,
                "optimized_prompt_id": prompt_id,
                "initial_score": original_scores.mean,
                "final_score": original_scores.mean,
                "improvement": 0.0,
                "iterations": 0,
                "num_examples": 0,
                "strategy": "Bootstrap",
            }

        # Create new prompt with examples
        new_prompt_id = await self._create_prompt_with_examples(prompt_id, examples)

        # Evaluate new prompt
        new_scores = CaseScores(new_prompt_id)
        for test_case_id in test_case_ids:
            if is_cancelled and is_cancelled():
                break
            runner_kwargs = {
                "prompt_id": new_prompt_id,
                "test_case_id": test_case_id,
                "model_config": model_config,
            }
            if provider_credentials is not None:
                runner_kwargs["provider_credentials"] = provider_credentials
            if on_provider_success is not None:
                runner_kwargs.update(
                    strict_provider_errors=True,
                    on_provider_success=on_provider_success,
                )
            result = await self.test_runner.run_single_test(**runner_kwargs)

            new_scores.add(test_case_id, result)

        if is_cancelled and is_cancelled():
            return self._partial_result(prompt_id, original_scores)

        # Calculate improvement
        if not original_scores.validated and on_provider_success is not None:
            raise ValueError("Optimization requires one validated baseline result")

        original_mean = original_scores.mean
        new_mean = new_scores.mean

        results = {
            "initial_prompt_id": prompt_id,
            "optimized_prompt_id": new_prompt_id,
            "initial_score": original_mean,
            "final_score": new_mean,
            "improvement": new_mean - original_mean,
            "num_examples": len(examples),
            "strategy": "Bootstrap"
        }
        if new_scores.validated < new_scores.attempted and new_mean < original_mean:
            results.update(optimized_prompt_id=prompt_id, final_score=original_mean, improvement=0.0)
            results["final_metrics"] = {"candidate_prompt_id": new_prompt_id, "candidate_score": new_mean}
        return results

    @staticmethod
    def _partial_result(prompt_id: int, scores: CaseScores) -> dict[str, Any]:
        """Keep the observed baseline and never promote an incomplete comparison."""
        return {
            "initial_prompt_id": prompt_id,
            "optimized_prompt_id": prompt_id,
            "initial_score": scores.mean,
            "final_score": scores.mean,
            "improvement": 0.0,
            "iterations": 0,
            "strategy": "Bootstrap",
        }

    @staticmethod
    def _aggregate_score(run: dict[str, Any]) -> float | None:
        scores = run.get("scores")
        if not isinstance(scores, dict):
            return None
        score = scores.get("aggregate_score")
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            return float(score)
        return None

    def _select_examples(self, test_runs: list[dict[str, Any]],
                        num_examples: int,
                        strategy: str,
                        quality_threshold: float | None = None) -> list[dict[str, Any]]:
        """Select examples based on strategy."""
        test_runs = [run for run in test_runs if reviewed_grading_mode(run) != "human_review"]
        successes = [run for run in test_runs if run.get("success")]
        if quality_threshold is None:
            # Old requests preferred high scores but accepted successful runs as a fallback.
            good_runs = [
                run for run in successes
                if (score := self._aggregate_score(run)) is not None and score > 0.8
            ] or successes
        else:
            good_runs = [
                run for run in successes
                if (score := self._aggregate_score(run)) is not None
                and quality_threshold <= score <= 1.0
            ]

        if strategy == "best":
            # Select top scoring examples
            good_runs.sort(
                key=lambda x: self._aggregate_score(x) or 0.0,
                reverse=True,
            )
            return good_runs[:num_examples]

        elif strategy == "diverse":
            return select_diverse(good_runs, num_examples)

        random.shuffle(good_runs)
        return good_runs[:num_examples]

    _calculate_diversity = staticmethod(example_diversity)

    async def _create_prompt_with_examples(self, base_prompt_id: int,
                                          examples: list[dict[str, Any]]) -> int:
        """Create new prompt with few-shot examples."""
        with self.db.transaction() as conn:
            cursor = conn.cursor()

            # Get base prompt
            cursor.execute("SELECT * FROM prompt_studio_prompts WHERE id = ?", (base_prompt_id,))
            row = cursor.fetchone()
            prompt = self.db._row_to_dict(cursor, row)

            # Build examples text
            examples_text = "Here are some examples:\n\n"
            for i, example in enumerate(examples, 1):
                examples_text += f"Example {i}:\n"
                examples_text += f"Input: {json.dumps(example.get('inputs', {}), indent=2)}\n"
                examples_text += f"Output: {json.dumps(example_output(example), indent=2)}\n\n"

            # Add examples to user prompt (preserve system_prompt)
            base_user_prompt = prompt.get("user_prompt") or ""
            new_user_prompt = f"{examples_text}{base_user_prompt}"

            # Create new prompt
            variant_name = f"{prompt['name']} (Bootstrap)"
            version_number = _next_variant_version(
                cursor,
                int(prompt["project_id"]),
                variant_name,
                prompt.get("version_number"),
            )
            candidate = self.db.create_prompt(
                prompt["project_id"],
                variant_name,
                signature_id=prompt.get("signature_id"),
                system_prompt=prompt.get("system_prompt"),
                user_prompt=new_user_prompt,
                version_number=version_number,
                parent_version_id=base_prompt_id,
            )
        return candidate["id"]

########################################################################################################################
# Main Optimization Engine

class OptimizationEngine:
    """Main optimization engine coordinating different strategies."""

    def __init__(self, db: PromptStudioDatabase):
        """
        Initialize OptimizationEngine.

        Args:
            db: Database instance
        """
        self.db = db
        self.test_runner = TestRunner(db)

        # Initialize optimizers
        self.mipro = MIPROOptimizer(db, self.test_runner)
        self.bootstrap = BootstrapOptimizer(db, self.test_runner)
        self.mcts = MCTSOptimizer(db, self.test_runner)
        self.iterative = IterativeRefinementOptimizer(db, self.test_runner)

    @staticmethod
    def _coerce_json_value(value: Any, default: Any) -> Any:
        if value is None:
            return default
        if isinstance(value, (dict, list)):
            return value
        if isinstance(value, (bytes, bytearray, memoryview)):
            try:
                value = bytes(value).decode("utf-8")
            except Exception:
                return default
        if isinstance(value, str):
            try:
                return json.loads(value)
            except Exception:
                return default
        return default

    @staticmethod
    def _terminal_optimization_result(
        optimization_id: int,
        optimization: dict[str, Any],
    ) -> dict[str, Any]:
        """Return the persisted terminal state without starting provider work."""
        return {
            "optimization_id": optimization_id,
            "optimized_prompt_id": optimization.get("optimized_prompt_id")
            or optimization.get("initial_prompt_id"),
            "iterations": int(optimization.get("iterations_completed") or 0),
            "status": str(optimization.get("status") or "").lower(),
        }

    async def _run_bootstrap_optimization(
        self,
        *,
        config: dict[str, Any],
        optimization: dict[str, Any],
        test_case_ids: list[int],
        model_config: dict[str, Any],
        is_cancelled: Callable[[], bool],
        provider_credentials: ProviderCallCredentials | None,
        on_provider_success: Callable[[], Awaitable[None]] | None,
    ) -> dict[str, Any]:
        settings = bootstrap_options(config)
        if not settings and optimization.get("bootstrap_samples") is not None:
            settings = bootstrap_options({"num_samples": optimization["bootstrap_samples"]})
        return await self.bootstrap.optimize(
            is_cancelled=is_cancelled,
            prompt_id=optimization["initial_prompt_id"],
            test_case_ids=test_case_ids[: settings.get("num_samples")],
            model_config=model_config,
            num_examples=settings.get("max_examples_per_prompt", 3),
            selection_strategy=settings.get("selection_method", "diverse"),
            quality_threshold=settings.get("quality_threshold"),
            provider_credentials=provider_credentials,
            on_provider_success=on_provider_success,
        )

    async def optimize(
        self,
        optimization_id: int,
        *,
        runtime_model_config: dict[str, Any] | None = None,
        provider_credentials: ProviderCallCredentials | None = None,
        on_provider_success: Callable[[], Awaitable[None]] | None = None,
        runtime_scorer_model_config: dict[str, Any] | None = None,
        scorer_provider_credentials: ProviderCallCredentials | None = None,
        on_scorer_provider_success: Callable[[], Awaitable[None]] | None = None,
        holdout_attempt: tuple[int, str] | None = None,
        validate_holdout_lease: Callable[[], bool] | None = None,
        validate_holdout_access: Callable[[str], Awaitable[None]] | None = None,
        job_cancelled: Callable[[], bool] | None = None,
        before_finalize: Callable[[], Awaitable[bool]] | None = None,
        before_completion: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        on_completion_applied: Callable[[], None] | None = None,
        manage_failure_status: bool = True,
        emit_completion_event: bool = True,
    ) -> dict[str, Any]:
        """
        Run optimization based on configuration.

        Args:
            optimization_id: Optimization ID from database

        Returns:
            Optimization results
        """
        # Get optimization config
        optimization = self._get_optimization(optimization_id)
        if not optimization:
            raise ValueError(f"Optimization {optimization_id} not found")
        optimization_uuid = str(optimization.get("uuid") or "").strip()

        # Parse configuration
        raw_config = self._coerce_json_value(
            optimization.get("optimization_config") or optimization.get("optimizer_config"),
            {},
        )
        try:
            config = normalize_durable_optimization_config(
                raw_config,
                reject_sensitive=False,
            )
        except ValueError:
            scrubbed = strip_sensitive_optimization_config(raw_config)
            scrubbed.pop("model_config", None)
            scrubbed.pop("model_configuration", None)
            self.db.update_optimization(
                optimization_id,
                {"optimization_config": scrubbed},
            )
            raise
        requested_strategy = reconcile_optimization_strategy(
            optimization.get("optimizer_type"),
            config.get("optimizer_type"),
            config.get("strategy"),
        )
        config["optimizer_type"] = requested_strategy
        config.pop("strategy", None)
        if config != raw_config:
            optimization = self.db.update_optimization(
                optimization_id,
                {"optimization_config": config},
            )
        if str(optimization.get("status") or "").lower() in {
            "cancelled",
            "completed",
        }:
            return self._terminal_optimization_result(optimization_id, optimization)
        strategy = optimization_execution_strategy(requested_strategy)
        if strategy != requested_strategy:
            logger.info(
                "Optimization compatibility strategy {} uses provider-bound engine {}",
                requested_strategy,
                strategy,
            )

        test_case_ids = self._coerce_json_value(
            optimization.get("test_case_ids")
            if optimization.get("test_case_ids") is not None
            else config.get("test_case_ids"),
            [],
        )
        if not isinstance(test_case_ids, list):
            test_case_ids = []

        model_config = runtime_model_config or config["model_config"]

        if not test_case_ids:
            raise ValueError("Optimization requires at least one test case")

        holdout_state = None
        if strategy == "bootstrap" and callable(getattr(self.db, "get_bootstrap_state", None)):
            holdout_state = self.db.get_bootstrap_state(optimization_id)
        measured = isinstance(holdout_state, dict)
        lease = None
        metrics = optimization.get("final_metrics")
        held = metrics.get("held_out") if isinstance(metrics, dict) else None
        expected = held.get("protocol") if isinstance(held, dict) else None
        if measured or expected in ("studio_ablation_v1", "bootstrap_holdout_v1"):
            protocol = ((holdout_state or {}).get("snapshot") or {}).get("protocol")
            if (
                not isinstance(holdout_state, dict)
                or protocol != expected
                or protocol not in ("studio_ablation_v1", "bootstrap_holdout_v1")
                or (protocol == "studio_ablation_v1") != (holdout_state.get("version") == 1)
            ):
                raise ValueError("Missing or invalid held-out checkpoint")
            if holdout_attempt is None or validate_holdout_lease is None:
                raise ValueError("Held-out bootstrap requires an active Jobs lease")
            lease = (holdout_attempt, validate_holdout_lease)

        def is_cancelled() -> bool:
            """Check the current run before dispatch, including Jobs-only cancellation."""
            if job_cancelled and job_cancelled():
                return True
            current = self._get_optimization(optimization_id)
            if not current or str(current.get("uuid") or "").strip() != optimization_uuid:
                raise RuntimeError("Optimization identity changed during execution")
            return current.get("status") == "cancelled"

        def transition():
            if lease is not None:
                return self.db.bootstrap.worker_transition(optimization_id, lease[1])
            return nullcontext()

        with transition():
            started_optimization = self._update_optimization_status(optimization_id, "running")
        if not isinstance(started_optimization, dict):
            # Compatibility for legacy database doubles/adapters that predate
            # the status method's authoritative-row return contract.
            started_optimization = self._get_optimization(optimization_id) or {}
        started_status = str(started_optimization.get("status") or "").lower()
        if started_status in {"cancelled", "completed"}:
            return self._terminal_optimization_result(
                optimization_id,
                started_optimization,
            )
        if started_status != "running":
            raise RuntimeError("Optimization failed to enter running state")

        try:
            # Run optimization based on strategy
            if strategy == "mipro":
                results = await self.mipro.optimize(
                    is_cancelled=is_cancelled,
                    initial_prompt_id=optimization["initial_prompt_id"],
                    test_case_ids=test_case_ids,
                    model_config=model_config,
                    max_iterations=optimization["max_iterations"],
                    target_metric=MetricType(config.get("target_metric", "accuracy")),
                    provider_credentials=provider_credentials,
                    on_provider_success=on_provider_success,
                )

            elif lease is not None:
                attempt, validate = lease
                execute_holdout: Callable[..., Awaitable[dict]]
                if protocol == "studio_ablation_v1":
                    from .ablation_worker import run_ablation

                    execute_holdout = run_ablation
                elif protocol == "bootstrap_holdout_v1":
                    from .held_out_worker import run_held_out

                    execute_holdout = run_held_out
                else:
                    raise ValueError("Unsupported held-out protocol")

                results = await execute_holdout(
                    self.db,
                    optimization_id,
                    attempt=attempt[0],
                    lease=attempt[1],
                    validate_lease=validate,
                    validate_access=validate_holdout_access,
                    model_config=model_config,
                    provider_credentials=provider_credentials,
                    on_provider_success=on_provider_success,
                )
            elif strategy == "bootstrap":
                results = await self._run_bootstrap_optimization(
                    config=config,
                    optimization=optimization,
                    test_case_ids=test_case_ids,
                    model_config=model_config,
                    is_cancelled=is_cancelled,
                    provider_credentials=provider_credentials,
                    on_provider_success=on_provider_success,
                )

            elif strategy == "mcts":
                results = await self.mcts.optimize(
                    initial_prompt_id=optimization["initial_prompt_id"],
                    optimization_id=optimization_id,
                    test_case_ids=test_case_ids,
                    model_config=model_config,
                    # Treat max_iterations as fallback simulations; allow override via strategy_params
                    max_iterations=optimization.get("max_iterations", 20),
                    target_metric=MetricType(config.get("target_metric", "accuracy")),
                    strategy_params=config.get("strategy_params", {}),
                    provider_credentials=provider_credentials,
                    on_provider_success=on_provider_success,
                    scorer_model_config=runtime_scorer_model_config,
                    scorer_provider_credentials=scorer_provider_credentials,
                    on_scorer_provider_success=on_scorer_provider_success,
                    emit_completion_event=False,
                )

            elif strategy == "iterative":
                # Count both the grader calls and the refinement request.
                usage = OptimizationTokenBudget(limit=0)
                refinement = self.iterative.optimize(
                    prompt_id=optimization["initial_prompt_id"],
                    test_case_ids=test_case_ids,
                    model_config=model_config,
                    max_iterations=optimization["max_iterations"],
                    optimization_id=optimization_id,
                    provider_credentials=provider_credentials,
                    on_provider_success=on_provider_success,
                )
                results = await usage.run(refinement)
                if usage.responses:
                    results["total_tokens"] = usage.total_tokens
                    results["total_cost"] = usage.total_cost

            else:
                raise ValueError(f"Unknown optimization strategy: {strategy}")

            cancellation_requested = (
                bool(await before_finalize())
                if before_finalize is not None
                else False
            )
            latest = self._get_optimization(optimization_id) or {}
            if (
                cancellation_requested
                and str(latest.get("status") or "").lower()
                not in {"completed", "failed", "cancelled"}
            ):
                latest = self._update_optimization_status(
                    optimization_id,
                    "cancelled",
                    "Cancelled by Jobs runtime",
                ) or self._get_optimization(optimization_id) or {}
            if str(latest.get("status") or "").lower() != "cancelled":
                if before_completion is not None:
                    await before_completion(results)
                if isinstance(holdout_state, dict) and validate_holdout_access is not None:
                    await validate_holdout_access(holdout_state["snapshot"]["actor"])
                with transition():
                    if lease is not None and protocol == "studio_ablation_v1":
                        from .ablation_worker import publish

                        saved = self.db.get_bootstrap_state(optimization_id)
                        if saved is None:
                            raise ValueError("Missing held-out checkpoint at publication")
                        if saved["status"] != "running":
                            return self._terminal_optimization_result(
                                optimization_id, self._get_optimization(optimization_id) or {}
                            )
                        results = publish(self.db, saved, *lease)
                    latest, completion_applied = self._update_optimization_results(optimization_id, results)
                # The guarded completion can lose after the last status check.
                if measured and not completion_applied:
                    return self._terminal_optimization_result(optimization_id, latest)
                if completion_applied and on_completion_applied is not None:
                    on_completion_applied()
                if (
                    strategy == "mcts"
                    and emit_completion_event
                    and completion_applied
                ):
                    await self._broadcast_mcts_completion(
                        optimization_id,
                        results,
                        expected_optimization_uuid=optimization_uuid,
                    )

            if latest.get("status") == "cancelled":
                if measured:
                    return self._terminal_optimization_result(optimization_id, latest)
                self._update_cancelled_optimization_results(optimization_id, results, optimization_uuid)
                results["status"] = "cancelled"
            return results

        except Exception as e:
            logger.error("Optimization failed; error_type={}", type(e).__name__)
            if manage_failure_status:
                with transition():
                    terminal = self._update_optimization_status(optimization_id, "failed", str(e))
                if terminal and terminal.get("status") == "cancelled":
                    return self._terminal_optimization_result(optimization_id, terminal)
            raise

    def _get_optimization(self, optimization_id: int) -> Optional[dict[str, Any]]:
        """Get optimization from database."""
        return self.db.get_optimization(optimization_id)

    def _update_optimization_status(
        self,
        optimization_id: int,
        status: str,
        error_message: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """Update optimization status."""
        mark_started = status == "running"
        mark_completed = status in {"failed", "cancelled"}
        return self.db.set_optimization_status(
            optimization_id,
            status,
            error_message=error_message,
            mark_started=mark_started,
            mark_completed=mark_completed,
        )

    @staticmethod
    def _build_final_metrics(results: dict[str, Any]) -> dict[str, Any]:
        final_metrics: dict[str, Any] = {"score": results.get("final_score", 0)}
        if isinstance(results.get("final_metrics"), dict):
            try:
                # Do not overwrite score if present in extra metrics without intent
                extra = dict(results.get("final_metrics") or {})
                if "score" in extra and extra["score"] is None:
                    extra.pop("score")
                final_metrics.update(extra)
            except Exception as metric_merge_error:
                logger.debug("Optimization engine failed to merge extra metric payload", exc_info=metric_merge_error)
        return final_metrics

    def _update_optimization_results(
        self,
        optimization_id: int,
        results: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        """Return the authoritative row and whether this execution won completion."""

        final_metrics = self._build_final_metrics(results)
        completion_kwargs = {
            "optimized_prompt_id": results.get("optimized_prompt_id"),
            "iterations_completed": results.get("iterations", 1),
            "initial_metrics": {"score": results.get("initial_score", 0)},
            "final_metrics": final_metrics,
            "improvement_percentage": None
            if results.get("improvement", 0) is None
            else results.get("improvement", 0) * 100,
            "total_tokens": results.get("total_tokens"),
            "total_cost": results.get("total_cost"),
        }
        complete_with_transition = getattr(
            self.db,
            "complete_optimization_with_transition",
            None,
        )
        if callable(complete_with_transition):
            transition: tuple[dict[str, Any], bool] = complete_with_transition(
                optimization_id,
                **completion_kwargs,
            )
            return transition
        row = self.db.complete_optimization(
            optimization_id,
            **completion_kwargs,
        )
        if isinstance(row, tuple):
            return row
        # Legacy adapters may have no return value or no transition flag.
        return row or {}, not row or row.get("status") == "completed"

    async def _broadcast_mcts_completion(
        self,
        optimization_id: int,
        results: dict[str, Any],
        *,
        expected_optimization_uuid: str,
    ) -> None:
        """Publish MCTS completion only after the durable completion write."""

        expected_uuid = str(expected_optimization_uuid or "").strip()
        if not expected_uuid:
            logger.warning(
                "Optimization completion broadcast rejected missing row identity; "
                "optimization_id={}",
                optimization_id,
            )
            return
        connection_manager = ws_connections.current()
        if connection_manager is None:
            return
        latest = self._get_optimization(optimization_id) or {}
        latest_status = str(latest.get("status") or "").lower()
        if latest_status != "completed":
            return
        latest_uuid = str(latest.get("uuid") or "").strip()
        if latest_uuid != expected_uuid:
            logger.warning(
                "Optimization completion broadcast rejected stale row identity; "
                "optimization_id={}",
                optimization_id,
            )
            return
        try:
            broadcaster = mcts_optimizer_module.EventBroadcaster(
                connection_manager,
                self.db,
            )
            await broadcaster.broadcast_event(
                event_type=mcts_optimizer_module.EventType.OPTIMIZATION_COMPLETED,
                data={
                    "optimization_id": optimization_id,
                    "optimization_uuid": latest_uuid,
                    "strategy": "mcts",
                    "status": latest_status,
                    "iterations": int(
                        latest.get("iterations_completed")
                        or results.get("iterations")
                        or 0
                    ),
                    "final_score": results.get("final_score"),
                    "tokens_spent": results.get("total_tokens"),
                },
                project_id=latest.get("project_id"),
            )
        except Exception as broadcast_exc:  # noqa: BLE001
            logger.warning(
                "Optimization completion broadcast failed; "
                "optimization_id={} error_type={}",
                optimization_id,
                type(broadcast_exc).__name__,
            )

    def _update_cancelled_optimization_results(
        self, optimization_id: int, results: dict[str, Any], optimization_uuid: str
    ) -> None:
        """Persist partial metrics for a cancelled optimization without reviving it."""
        updates: dict[str, Any] = {
            "optimized_prompt_id": results.get("optimized_prompt_id"),
            "iterations_completed": results.get("iterations", 0),
            "initial_metrics": {"score": results.get("initial_score", 0)},
            "final_metrics": self._build_final_metrics(results),
            "improvement_percentage": results.get("improvement", 0) * 100,
            "total_tokens": results.get("total_tokens"),
            "total_cost": results.get("total_cost"),
        }
        updates = {k: v for k, v in updates.items() if v is not None}
        self.db.update_optimization(
            optimization_id,
            updates,
            expected_statuses=("cancelled",),
            expected_uuid=optimization_uuid or None,
        )
