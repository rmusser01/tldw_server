# test_runner.py
# Runs test cases against prompts

import asyncio
import json
import math
import time
from collections.abc import Awaitable, Callable
from typing import Any, Optional

from loguru import logger

from ....core.Chat.bounded_daemon import (
    SYNC_ADAPTER_CALL_POOL,
    await_bounded_sync_call,
    await_owned_worker,
)
from ....core.Chat.Chat_Deps import ChatConfigurationError
from ....core.Chat.streaming_utils import (
    normalize_provider_stream_error,
    provider_result_contains_error,
    sanitized_provider_stream_exception,
)
from ....core.DB_Management.prompt_studio_db.repositories.test_runs import AblationRunParams
from ....core.exceptions import LLMPolicyRefusal, LLMQuotaExceededError, raise_detached_error
from ....core.LLM_Calls.adapter_utils import (
    ensure_app_config,
    normalize_provider,
    resolve_provider_api_key_from_config,
    resolve_provider_model,
    split_system_message,
)
from ....core.Provider_Credentials.provider_credential_runtime import (
    PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY,
    ProviderCallCredentials,
    is_runtime_issued_provider_call_credentials,
)
from ....core.Usage.llm_usage_normalizer import normalize_llm_usage
from ..structured_prompts import StructuredPromptAssemblyError
from .execution_selection import execution_selection, require_case_project
from .gateway_call import call_prompt_studio_llm
from .optimization_budget import (
    OptimizationBudgetExhausted,
    OptimizationTokenBudget,
    check_provider_budget,
    measured_totals,
)
from .program_evaluator import ProgramEvaluator
from .prompt_executor import PromptExecutor

REFUSAL_ERROR_CODE = LLMPolicyRefusal.failure_code  # a refused case is a sample error, never a score


class _BoundedProviderResponseError(RuntimeError):
    """Carry one canonical provider code through the legacy RuntimeError seam."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__("Provider returned an error response")


def _validate_binding(binding: dict, prompt_id: int, case_id: int) -> None:
    """Reject substituted IDs or extra worker metadata before inference."""
    from .ablation import PROTOCOL
    from .ablation_scores import VARIANTS

    if (
        set(binding) != {"optimization_uuid", "protocol", "variant", "case_id", "prompt_id", "preview_digest"}
        or binding["protocol"] != PROTOCOL
        or binding["variant"] not in VARIANTS
        or type(binding["case_id"]) is not int
        or binding["case_id"] != case_id
        or type(binding["prompt_id"]) is not int
        or binding["prompt_id"] != prompt_id
        or not all(isinstance(binding[key], str) and binding[key] for key in ("optimization_uuid", "preview_digest"))
    ):
        raise ValueError("Invalid ablation binding")


def _observed_usage(provider: str, response: Any, latency_ms: float) -> dict:
    """Keep observed counts and actual charges only, distinguishing missing values from zero."""
    result: dict[str, Any] = {"latency_ms": latency_ms}
    if isinstance(response, list) and response:
        response = response[0]
    if not isinstance(response, dict):
        return result
    usage = response.get("usage") or response.get("usageMetadata")
    if not isinstance(usage, dict):
        return result
    # Estimates may be marked on the whole response or on its usage block.
    if any(
        item.get("estimated")
        or item.get("is_estimated")
        or item.get("is_estimate")
        or item.get("estimate_source") not in (None, "provider_usage")
        for item in (response, usage)
    ):
        return result
    for key in ("prompt_tokens", "input_tokens", "promptTokenCount", "prompt_token_count"):
        value = usage.get(key)
        if type(value) is int and 0 <= value <= 2**63 - 1:
            result["input_tokens"] = value
            break
    if any(
        item.get("cost_estimated")
        or item.get("cost_is_estimated")
        or item.get("is_cost_estimated")
        or item.get("estimated_cost")
        or item.get("cost_estimate")
        or "estimat" in str(item.get("cost_source", "")).lower()
        for item in (response, usage)
    ):
        return result
    cost = usage.get("cost")
    currency = usage.get("currency")
    if "openrouter" in provider.lower():
        cost = normalize_llm_usage(provider=provider, usage=usage).reported_cost_usd
        currency = "USD"
    if (
        cost is not None
        and type(cost) in (float, int)
        and 0 <= cost <= 1e100
        and isinstance(currency, str)
        and len(currency) == 3
        and currency.isascii()
        and currency.isalpha()
        and currency.isupper()
    ):
        result.update(cost=cost, currency=currency)
    return result


def _normalized_json_value(value: Any) -> Any:
    """Normalize finite integral floats to int while keeping booleans distinct."""
    if isinstance(value, dict):
        return {k: _normalized_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_normalized_json_value(item) for item in value]
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return value


def _score_named_fields(expected: dict[str, Any], text: str) -> float:
    """Compare the output fields captured when the case was generated, with equal weight."""
    single_text = len(expected) == 1 and isinstance(next(iter(expected.values())), str)
    if single_text and text.strip() == next(iter(expected.values())):
        # Literal translations such as "null" are also valid JSON tokens.
        return 1.0
    try:
        answer = json.loads(text)
    except json.JSONDecodeError:
        if single_text:
            return 0.0
        raise

    if not isinstance(answer, dict):
        if len(expected) != 1:
            raise ValueError("Multiple output fields require a JSON object")
        answer = {next(iter(expected)): answer}

    # Canonical JSON distinguishes booleans from numbers even inside arrays and
    # nested objects. Missing fields cannot match an explicit null.
    matches = sum(
        name in answer
        and json.dumps(_normalized_json_value(answer[name]), sort_keys=True, allow_nan=False)
        == json.dumps(_normalized_json_value(reference), sort_keys=True, allow_nan=False)
        for name, reference in expected.items()
    )
    return matches / len(expected)


class TestRunner:
    """Runs test cases against prompts using LLM."""

    MAX_PERSISTED_OUTPUT_CHARS = 4000

    def __init__(self, db_manager):
        """
        Initialize test runner.

        Args:
            db_manager: Database manager instance
        """
        self.db = db_manager

    @classmethod
    def _stored_response(cls, params: dict, actual: dict, binding: dict | None, *, truncate: bool) -> tuple[dict, dict]:
        """Compute output state from the uncut answer. Keep legacy truncation markers on ordinary runs."""
        limit = cls.MAX_PERSISTED_OUTPUT_CHARS
        if binding is None:
            return params, cls._truncate_value(actual, limit) if truncate else actual
        answer = actual.get("response")
        state = "unavailable"
        outputs = {}
        if isinstance(answer, str):
            state = "truncated" if len(answer) > limit else "complete"
            outputs["response"] = answer[:limit]
        return AblationRunParams(params, ablation=dict(binding), output_limit=limit, output_state=state), outputs

    def _call_adapter(
        self,
        *,
        provider: str,
        model: Optional[str],
        messages_payload: list[dict[str, Any]],
        system_message: Optional[str],
        temperature: float,
        max_tokens: int,
        app_config: Optional[dict[str, Any]] = None,
        api_key_override: Optional[str] = None,
        credentials_resolved: bool = False,
        provider_credentials: ProviderCallCredentials | None = None,
        timeout_seconds: Optional[float] = None,
        budget: OptimizationTokenBudget | None = None,
    ) -> Any:
        provider_name = normalize_provider(provider)
        if not provider_name:
            raise ChatConfigurationError(provider=provider, message="LLM provider is required.")
        if provider_credentials is not None:
            if not is_runtime_issued_provider_call_credentials(
                provider_credentials,
                provider=provider_name,
            ):
                raise ChatConfigurationError(
                    provider=provider_name,
                    message="Provider credential context is invalid.",
                )
            cfg = provider_credentials.app_config or {}
            resolved_api_key = provider_credentials.api_key
            resolved_credentials = True
        else:
            cfg = (
                (app_config or {})
                if credentials_resolved
                else ensure_app_config(app_config)
            )
            resolved_api_key = (
                api_key_override
                if credentials_resolved
                else api_key_override
                or resolve_provider_api_key_from_config(provider_name, cfg)
            )
            resolved_credentials = credentials_resolved
        resolved_model = model or resolve_provider_model(provider_name, cfg)
        if not resolved_model:
            raise ChatConfigurationError(provider=provider_name, message="Model is required for provider.")
        sys_msg = system_message
        cleaned_messages = messages_payload
        if not sys_msg:
            sys_msg, cleaned_messages = split_system_message(messages_payload)
        request: dict[str, Any] = {
            "messages": cleaned_messages,
            "system_message": sys_msg,
            "model": resolved_model,
            "api_key": resolved_api_key,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "app_config": cfg,
            "credentials_resolved": resolved_credentials,
        }
        if provider_credentials is not None:
            request[PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY] = provider_credentials
        return call_prompt_studio_llm(provider_name, request, timeout=timeout_seconds, budget=budget)

    async def run_test_case(
        self,
        prompt_id: int,
        test_case_id: int,
        model: str = "gpt-3.5-turbo",
        temperature: float = 0.7,
        max_tokens: int = 1000,
        provider: str = "openai",
        app_config: Optional[dict[str, Any]] = None,
        api_key_override: Optional[str] = None,
        credentials_resolved: bool = False,
        provider_credentials: ProviderCallCredentials | None = None,
        timeout_seconds: Optional[float] = None,
        persist_run: bool | None = True,
        on_provider_success: Callable[[], Awaitable[None]] | None = None,
        strict_provider_errors: bool = False,
        ablation_binding: dict | None = None,
    ) -> dict[str, Any]:
        """
        Run a single test case against a prompt.

        Args:
            prompt_id: ID of the prompt
            test_case_id: ID of the test case
            model: LLM model to use
            temperature: Temperature setting
            max_tokens: Maximum tokens

        Returns:
            Test run result
        """
        if ablation_binding is not None:
            _validate_binding(ablation_binding, prompt_id, test_case_id)
        start_time = time.time()
        _log = logger.bind(ps_component="test_runner", prompt_id=prompt_id, test_case_id=test_case_id, model=model)
        _log.info("PS testrun.start temperature={} max_tokens={}", temperature, max_tokens)
        prompt = self.db.get_prompt(prompt_id)
        if not prompt or prompt.get("deleted") or prompt.get("project_id") is None:
            raise ValueError(f"Prompt {prompt_id} not found")

        test_case = self.db.get_test_case(test_case_id)
        if not test_case:
            raise ValueError(f"Test case {test_case_id} not found")

        project_id = prompt["project_id"]
        require_case_project(test_case, project_id)
        inputs = test_case.get("inputs") or {}
        expected = test_case.get("expected_outputs") or {}

        # Assembly errors are input failures; provider errors stay sanitized.
        prompt_request = None
        tokens_used = None
        usage = {}
        cost_estimate = None
        budget = check_provider_budget()
        try:
            signature = None
            if prompt.get("signature_id"):
                signature = self.db.get_signature(prompt["signature_id"])
                if signature and signature.get("deleted"):
                    signature = None

            prompt_request = PromptExecutor._build_prompt_request(
                prompt, signature, inputs, strict=ablation_binding is not None
            )
            messages_payload = prompt_request.get("messages") or [
                {"role": "user", "content": prompt_request.get("prompt", "")}
            ]

            async def _dispatch_and_extract() -> tuple[str, int | None, float | None]:
                adapter_kwargs: dict[str, Any] = {
                    "provider": provider,
                    "model": model,
                    "messages_payload": messages_payload,
                    "system_message": prompt_request.get("system_prompt"),
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "app_config": app_config,
                    "api_key_override": api_key_override,
                    "credentials_resolved": credentials_resolved,
                    "timeout_seconds": timeout_seconds,
                }
                if budget is not None:
                    adapter_kwargs["budget"] = budget
                if provider_credentials is not None:
                    adapter_kwargs["provider_credentials"] = provider_credentials

                def call_adapter() -> Any:
                    """Measure only the adapter call, excluding queueing, grading and writes."""
                    if ablation_binding is None:
                        return self._call_adapter(**adapter_kwargs)
                    started = time.perf_counter()
                    response = self._call_adapter(**adapter_kwargs)
                    usage.update(_observed_usage(provider, response, (time.perf_counter() - started) * 1000))
                    return response

                response = await await_bounded_sync_call(
                    call_adapter,
                    pool=SYNC_ADAPTER_CALL_POOL,
                    exhaustion_message="Prompt Studio adapter capacity is exhausted",
                )
                text = self._extract_response_text(response)
                tokens, cost = measured_totals(provider, response)
                if budget is not None:
                    budget.estimate_unreported(tokens, text)
                return text, tokens, cost

            response_text, tokens_used, cost_estimate = await await_owned_worker(
                _dispatch_and_extract(),
                on_cancel_success=on_provider_success,
            )
            if ablation_binding is None and on_provider_success is not None:
                await await_owned_worker(on_provider_success())

            actual_output = {"response": response_text}
            _log.info("PS testrun.llm.done time_ms={}", int((time.time() - start_time) * 1000))

        except (LLMQuotaExceededError, OptimizationBudgetExhausted):
            raise  # the user's limit: neither a provider outage nor a failed run scored 0.0
        except LLMPolicyRefusal as refusal:
            # Moderation is deterministic: never retried. A job fails; otherwise the case is a sample error.
            if strict_provider_errors:
                raise
            _log.warning("PS testrun.llm.refused time_ms={}", int((time.time() - start_time) * 1000))
            actual_output = {"error": str(refusal.detail), "error_code": REFUSAL_ERROR_CODE}
        except Exception as e:
            if ablation_binding is not None and (prompt_request is None or isinstance(e, PermissionError)):
                raise
            if prompt_request is None and isinstance(e, StructuredPromptAssemblyError):
                if strict_provider_errors:
                    raise
                actual_output = {
                    "error": (
                        "Required prompt inputs are missing or empty."
                        if e.code == "missing_required_variable"
                        else "The prompt template could not be assembled."
                    ),
                    "error_code": e.code,
                }
            else:
                safe_error = sanitized_provider_stream_exception(e)
                _log.error(
                    "PS testrun.llm.error error_code={} time_ms={}",
                    safe_error.code,
                    int((time.time() - start_time) * 1000),
                )
                if strict_provider_errors:
                    raise_detached_error(safe_error)
                actual_output = {
                    "error": str(safe_error),
                    "error_code": safe_error.code,
                }

        else:
            # Lease/access failures in this callback must never become provider errors.
            if ablation_binding is not None and on_provider_success is not None:
                await await_owned_worker(on_provider_success())

        execution_time_ms = int((time.time() - start_time) * 1000)

        review_scores = None
        mode = test_case.get("grading_mode")
        if mode in ("human_review", "exact_response"):
            score = None
            if "error" in actual_output:
                outcome = "execution_error"
            elif mode == "human_review":
                outcome = "human_review"
            else:
                reference = expected.get("response")
                if not isinstance(reference, str) or not reference.strip():
                    if ablation_binding is None:
                        raise ValueError("An exact-response case requires a nonblank reference answer")
                    outcome = "grading_failed"
                else:
                    score = float(actual_output["response"].strip() == reference.strip())
                    outcome = "passed" if score == 1 else "failed"
            review_scores = {"grading_mode": mode, "outcome": outcome, "aggregate_score": score}

        stored_run: dict[str, Any] = {}
        # Optimizers pass None to defer the single write until the correct grader has run.
        if persist_run is True or (persist_run is None and review_scores is not None):
            # The prompt or case may have been removed while inference was in flight.
            execution_selection(self.db, prompt_id, [test_case_id], project_id=project_id)
            params, outputs = self._stored_response(
                {"provider": provider, "temperature": temperature, "max_tokens": max_tokens},
                actual_output,
                ablation_binding,
                truncate=review_scores is not None,
            )
            stored_run = self.db.create_test_run(
                project_id=project_id,
                prompt_id=prompt_id,
                test_case_id=test_case_id,
                model_name=model,
                model_params=params,
                inputs=inputs,
                outputs=outputs,
                expected_outputs=expected,
                **({"scores": review_scores} if review_scores else {}),
                execution_time_ms=execution_time_ms,
                tokens_used=tokens_used,
                cost_estimate=cost_estimate,
                client_id=self.db.client_id,
            )
            if ablation_binding is None:
                _log.info("PS testrun.persisted id={} exec_ms={}", stored_run.get("id"), execution_time_ms)

        return {
            "id": stored_run.get("id"),
            **({"_project_id": project_id} if persist_run is None and review_scores is None else {}),
            "test_case_id": stored_run.get("test_case_id", test_case_id) if stored_run else test_case_id,
            "prompt_id": stored_run.get("prompt_id", prompt_id) if stored_run else prompt_id,
            "inputs": stored_run.get("inputs", inputs) if stored_run else inputs,
            "expected": stored_run.get("expected_outputs", expected) if stored_run else expected,
            "actual": actual_output
            if review_scores
            else (stored_run.get("outputs", actual_output) if stored_run else actual_output),
            **({"scores": review_scores, "success": "error" not in actual_output} if review_scores else {}),
            "model": stored_run.get("model_name", model) if stored_run else model,
            "execution_time_ms": execution_time_ms,
            "tokens_used": tokens_used,
            "cost_estimate": cost_estimate,
            **({"usage": usage} if ablation_binding is not None else {}),
            **(
                {"grading_failed": True, "success": False}
                if (review_scores or {}).get("outcome") == "grading_failed"
                else {}
            ),
        }

    @staticmethod
    def _truncate_value(value: Any, max_chars: int) -> Any:
        if isinstance(value, str):
            if len(value) <= max_chars:
                return value
            return value[:max_chars] + "...(truncated)"
        if isinstance(value, dict):
            return {k: TestRunner._truncate_value(v, max_chars) for k, v in value.items()}
        if isinstance(value, list):
            return [TestRunner._truncate_value(v, max_chars) for v in value]
        return value

    @staticmethod
    def _provider_response_error(response: Any) -> BaseException | None:
        if not provider_result_contains_error(response, legacy_error_prefix=True):
            return None

        seen: set[int] = set()

        def find_normalized(item: Any) -> Any:
            normalized = normalize_provider_stream_error(item)
            if normalized is not None:
                return normalized
            if isinstance(item, (list, tuple)):
                identity = id(item)
                if identity in seen:
                    return None
                seen.add(identity)
                for nested_item in item:
                    nested = find_normalized(nested_item)
                    if nested is not None:
                        return nested
                return None
            if not isinstance(item, dict):
                return None

            identity = id(item)
            if identity in seen:
                return None
            seen.add(identity)
            for field in ("choices", "message", "delta", "content"):
                if field in item:
                    nested = find_normalized(item[field])
                    if nested is not None:
                        return nested
            if item.get("type") in {"text", "output_text"} and "text" in item:
                return find_normalized(item["text"])
            return None

        normalized = find_normalized(response)
        return _BoundedProviderResponseError(
            normalized.code if normalized is not None else "provider_unavailable"
        )

    @staticmethod
    def _is_sse_framed_response(value: str) -> bool:
        return any(
            line.lstrip("\ufeff\u200b\u200c\u200d\u2060").strip().startswith(
                ("data:", "event:", "id:", "retry:", ":")
            )
            for line in value.splitlines()
            if line.strip()
        )

    @staticmethod
    def _extract_response_text(response: Any) -> str:
        provider_error = TestRunner._provider_response_error(response)
        if provider_error is not None:
            raise provider_error from None

        text: str | None = None
        if isinstance(response, str):
            if response.lstrip().lower().startswith("error:"):
                raise _BoundedProviderResponseError("provider_unavailable")
            if TestRunner._is_sse_framed_response(response):
                raise _BoundedProviderResponseError("provider_unavailable")
            text = response
        if isinstance(response, list) and response:
            if isinstance(response[0], (str, dict)):
                return TestRunner._extract_response_text(response[0])
        if isinstance(response, dict):
            if response.get("error") not in (None, False, ""):
                raise _BoundedProviderResponseError("provider_unavailable")
            choices = response.get("choices")
            if isinstance(choices, list):
                for choice in choices:
                    if not isinstance(choice, dict):
                        continue
                    message = choice.get("message")
                    if not isinstance(message, dict):
                        message = {}
                    content = message.get("content")
                    if isinstance(content, list):
                        parts = [
                            part["text"]
                            for part in content
                            if isinstance(part, dict) and isinstance(part.get("text"), str)
                        ]
                        content = "".join(parts)
                    if isinstance(content, str):
                        text = content
                        break
                    delta = choice.get("delta")
                    if not isinstance(delta, dict):
                        delta = {}
                    delta_content = delta.get("content")
                    if isinstance(delta_content, list):
                        parts = [
                            part["text"]
                            for part in delta_content
                            if isinstance(part, dict) and isinstance(part.get("text"), str)
                        ]
                        delta_content = "".join(parts)
                    if isinstance(delta_content, str):
                        text = delta_content
                        break
            if text is None:
                content = response.get("content")
                if isinstance(content, list):
                    parts = [
                        part["text"]
                        for part in content
                        if isinstance(part, dict) and isinstance(part.get("text"), str)
                    ]
                    content = "".join(parts)
                if isinstance(content, str):
                    text = content
        if isinstance(text, str) and text.strip():
            if (
                normalize_provider_stream_error(text) is not None
                or text.lstrip().lower().startswith("error:")
            ):
                raise _BoundedProviderResponseError("provider_unavailable")
            return text
        raise RuntimeError("Provider returned an empty or malformed response")

    async def run_single_test(
        self,
        *,
        prompt_id: int,
        test_case_id: int,
        model_config: dict[str, Any],
        metrics: Optional[list[Any]] = None,
        provider_credentials: ProviderCallCredentials | None = None,
        on_provider_success: Callable[[], Awaitable[None]] | None = None,
        strict_provider_errors: bool = False,
        ablation_binding: dict | None = None,
    ) -> dict[str, Any]:
        """Compatibility wrapper used by optimizers.

        Executes a single test case using model_config and returns a dict that
        includes a simple 'scores' map for downstream selection logic.
        """
        if ablation_binding is not None:
            ablation_binding = dict(ablation_binding)
        params = (model_config or {}).get("parameters", {})
        model = (model_config or {}).get("model", "gpt-3.5-turbo")
        provider = (model_config or {}).get("provider") or (model_config or {}).get("api_name") or "openai"
        api_key_override = (model_config or {}).get("api_key")
        app_config = (model_config or {}).get("app_config")
        credentials_resolved = (model_config or {}).get("credentials_resolved") is True
        timeout_seconds = (model_config or {}).get("timeout_seconds") or params.get(
            "timeout_seconds"
        )
        temperature = float(params.get("temperature", 0.7)) if params is not None else 0.7
        max_tokens = int(params.get("max_tokens", 1000)) if params is not None else 1000

        _log = logger.bind(ps_component="test_runner", prompt_id=prompt_id, test_case_id=test_case_id, model=model)
        _log.info("PS single_test.start provider={} temperature={} max_tokens={}", provider, temperature, max_tokens)
        t0 = time.perf_counter()
        result = await self.run_test_case(
            prompt_id=prompt_id,
            test_case_id=test_case_id,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            provider=provider,
            app_config=app_config,
            api_key_override=api_key_override,
            credentials_resolved=credentials_resolved,
            provider_credentials=provider_credentials,
            timeout_seconds=timeout_seconds,
            persist_run=None,
            on_provider_success=on_provider_success,
            strict_provider_errors=strict_provider_errors,
            **({"ablation_binding": ablation_binding} if ablation_binding is not None else {}),
        )
        if (result.get("scores") or {}).get("grading_mode") in ("exact_response", "human_review"):
            return result

        # Bind deferred grading to the project that supplied the provider inputs.
        prompt, (test_case,) = execution_selection(
            self.db, prompt_id, [test_case_id], project_id=result.pop("_project_id", None)
        )
        project_id = prompt["project_id"]
        expected = result.get("expected")
        if expected is None:
            expected = test_case.get("expected_outputs") or {}
        fields = expected if isinstance(expected, dict) else {}
        inputs = result.get("inputs")
        if inputs is None:
            inputs = test_case.get("inputs") or {}
        runner_hint = fields.get("runner") or fields.get("_runner") or inputs.get("runner") or inputs.get("_runner")

        eval_res = None
        reward = None
        grading_failed = False
        run_success = "error" not in (result.get("actual") or {})
        if str(runner_hint or "").lower() == "python":
            # Sandboxed program evaluator (feature-gated per project)
            pe = ProgramEvaluator()
            try:
                eval_res = pe.evaluate(
                    project_id=project_id,
                    db=self.db,
                    llm_output=result.get("actual", {}).get("response", ""),
                    spec=fields,
                )
            except (ValueError, TypeError, ArithmeticError):
                if ablation_binding is None:
                    raise
                grading_failed = True
                run_success = False
                score = None
            else:
                if ablation_binding is not None and eval_res.metrics.get("mode") != "sandbox":
                    raise PermissionError("Program evaluation is no longer enabled")
                reward = eval_res.reward
                score = max(0.0, min(1.0, reward / 10.0))
                run_success = bool(eval_res.success)
                _log.info("PS single_test.code_eval reward={} score={}", round(reward, 3), round(score, 3))
            # Even a failed ablation grade can persist a run after a long evaluation.
            execution_selection(self.db, prompt_id, [test_case_id], project_id=project_id)
        elif not run_success:
            score = 0.0
        elif not fields or any(not isinstance(key, str) or not key.strip() for key in fields):
            score = 0.0
            run_success = False
            result["actual"].update(
                error_code="unsupported_expected_output",
                error="Expected outputs must be a nonempty object with named fields.",
            )
        elif fields.keys() != {"response"} or isinstance(fields["response"], (dict, list)):
            try:
                score = _score_named_fields(fields, result["actual"]["response"])
            except (ValueError, RecursionError):
                score = 0.0
                run_success = False
                result["actual"].update(
                    error_code="invalid_structured_output",
                    error="Expected a JSON object with the declared output fields.",
                )
        else:
            # Preserve the original scalar response overlap grader.
            actual = result.get("actual", {}) or {}
            exp = str(fields["response"]).lower()
            act = str(actual.get("response", "")).lower()
            if not exp and not act:
                score = 0.0
            elif exp == act:
                score = 1.0
            elif exp and act and (exp in act or act in exp):
                score = 0.5
            else:
                # very rough token overlap
                ew = set(exp.split())
                aw = set(act.split())
                score = (len(ew & aw) / max(1, len(ew))) if ew else 0.0

        outputs_for_storage = result.get("actual") or {}
        if eval_res is not None and ablation_binding is None:
            outputs_for_storage = {
                "program_eval": {
                    "success": bool(eval_res.success),
                    "return_code": eval_res.return_code,
                    "reward": float(eval_res.reward),
                    "error": eval_res.error,
                    "stdout": eval_res.stdout,
                    "stderr": eval_res.stderr,
                    "metrics": eval_res.metrics,
                },
                "response_preview": (result.get("actual") or {}).get("response", ""),
            }
        model_params, outputs_for_storage = self._stored_response(
            {"provider": provider, "temperature": temperature, "max_tokens": max_tokens},
            outputs_for_storage,
            ablation_binding,
            truncate=True,
        )

        scores_payload: dict[str, Any] = {"aggregate_score": score}
        sample_error = (result.get("actual") or {}).get("error_code") in (
            REFUSAL_ERROR_CODE, "unsupported_expected_output",
        )
        if sample_error:
            scores_payload["sample_error"] = True
        if reward is not None:
            scores_payload["reward"] = float(reward)
        if eval_res is not None:
            scores_payload["program_eval_success"] = bool(eval_res.success)

        stored_run = self.db.create_test_run(
            project_id=project_id,
            prompt_id=prompt_id,
            test_case_id=test_case_id,
            model_name=model,
            model_params=model_params,
            inputs=result.get("inputs") or {},
            outputs=outputs_for_storage,
            expected_outputs=result.get("expected") or {},
            scores=scores_payload,
            execution_time_ms=result.get("execution_time_ms"),
            tokens_used=result.get("tokens_used"),
            cost_estimate=result.get("cost_estimate"),
            client_id=self.db.client_id,
        )

        result = dict(result)
        result["id"] = stored_run.get("id")
        result["success"] = bool(run_success)
        result["scores"] = {"aggregate_score": score}
        if grading_failed:
            result["grading_failed"] = True
        if sample_error:
            result["scores"]["sample_error"] = True
        if reward is not None:
            result["scores"]["reward"] = float(reward)
        if eval_res is not None:
            result["program_eval"] = {
                "success": bool(eval_res.success),
                "return_code": eval_res.return_code,
                "stdout": eval_res.stdout,
                "stderr": eval_res.stderr,
                "metrics": eval_res.metrics,
                "reward": float(eval_res.reward),
                "error": eval_res.error,
            }
        if ablation_binding is not None:
            return result
        _log.info(
            "PS single_test.done aggregate_score={} success={} duration_ms={} test_run_id={}",
            round(float(score), 3) if score is not None else None,
            bool(run_success),
            int((time.perf_counter() - t0) * 1000),
            stored_run.get("id"),
        )
        return result

    async def run_multiple_tests(
        self,
        prompt_id: int,
        test_case_ids: list[int],
        model: str = "gpt-3.5-turbo",
        temperature: float = 0.7,
        max_tokens: int = 1000,
        parallel: bool = False,
        provider: str = "openai",
        app_config: Optional[dict[str, Any]] = None,
        api_key_override: Optional[str] = None,
        credentials_resolved: bool = False,
        provider_credentials: ProviderCallCredentials | None = None,
        timeout_seconds: Optional[float] = None,
        strict_provider_errors: bool = False,
        on_provider_success: Callable[[], Awaitable[None]] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Run multiple test cases.

        Args:
            prompt_id: ID of the prompt
            test_case_ids: List of test case IDs
            model: LLM model to use
            temperature: Temperature setting
            max_tokens: Maximum tokens
            parallel: Run tests in parallel

        Returns:
            List of test run results
        """
        # Keep intentional repetitions and error positions stable while provider calls yield.
        test_case_ids = list(test_case_ids)
        execution_selection(self.db, prompt_id, test_case_ids)
        if parallel:
            # Run tests concurrently
            _log = logger.bind(ps_component="test_runner", prompt_id=prompt_id, total_tests=len(test_case_ids))
            _log.info("PS testrun.multi.start mode=parallel total_tests={}", len(test_case_ids))
            tasks = [
                self.run_test_case(
                    prompt_id=prompt_id,
                    test_case_id=test_id,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    provider=provider,
                    app_config=app_config,
                    api_key_override=api_key_override,
                    credentials_resolved=credentials_resolved,
                    provider_credentials=provider_credentials,
                    timeout_seconds=timeout_seconds,
                    persist_run=True,
                    on_provider_success=on_provider_success,
                    strict_provider_errors=strict_provider_errors,
                )
                for test_id in test_case_ids
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            # Handle exceptions
            processed_results = []
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    if strict_provider_errors:
                        raise result
                    logger.error(f"Test case {test_case_ids[i]} failed: {result}")
                    processed_results.append({
                        "test_case_id": test_case_ids[i],
                        "error": str(result)
                    })
                else:
                    processed_results.append(result)

            _log.info("PS testrun.multi.done mode=parallel ok={} failed={}", sum(1 for r in processed_results if not isinstance(r, dict) or not r.get("error")), sum(1 for r in processed_results if isinstance(r, dict) and r.get("error")))
            return processed_results
        else:
            # Run tests sequentially
            results = []
            _log = logger.bind(ps_component="test_runner", prompt_id=prompt_id, total_tests=len(test_case_ids))
            _log.info("PS testrun.multi.start mode=sequential total_tests={}", len(test_case_ids))
            for test_id in test_case_ids:
                try:
                    result = await self.run_test_case(
                        prompt_id=prompt_id,
                        test_case_id=test_id,
                        model=model,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        provider=provider,
                        app_config=app_config,
                        api_key_override=api_key_override,
                        credentials_resolved=credentials_resolved,
                        provider_credentials=provider_credentials,
                        timeout_seconds=timeout_seconds,
                        persist_run=True,
                        on_provider_success=on_provider_success,
                        strict_provider_errors=strict_provider_errors,
                    )
                    results.append(result)
                except Exception as e:
                    if strict_provider_errors:
                        raise
                    _log.error("PS testrun.multi.error test_case_id={} error={}", test_id, e)
                    results.append({
                        "test_case_id": test_id,
                        "error": str(e)
                    })
            ok = sum(1 for r in results if isinstance(r, dict) and not r.get("error"))
            failed = sum(1 for r in results if isinstance(r, dict) and r.get("error"))
            _log.info("PS testrun.multi.done mode=sequential ok={} failed={}", ok, failed)
            return results
