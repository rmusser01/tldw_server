# response_quality_evaluator.py - Response Quality Evaluation Module
"""
Evaluation module for assessing the quality of generated responses.

Evaluates:
- Relevance to prompt
- Completeness
- Accuracy
- Format compliance
- Clarity and coherence
- Custom criteria
"""

import asyncio
import json
import math
import re
from functools import partial
from typing import Any, Optional

from loguru import logger

from tldw_Server_API.app.core.Chat.bounded_daemon import (
    SYNC_ADAPTER_CALL_POOL,
    DaemonCapacityError,
    await_bounded_sync_call,
    await_owned_worker,
)
from tldw_Server_API.app.core.Evaluations.circuit_breaker import llm_circuit_breaker
from tldw_Server_API.app.core.Evaluations.response_quality_plan import QualityCheck, quality_checks
from tldw_Server_API.app.core.Evaluations.scoring import normalize_likert
from tldw_Server_API.app.core.exceptions import LLMQuotaExceededError
from tldw_Server_API.app.core.LLM_Calls.Summarization_General_Lib import (
    SummaryProviderError,
    analyze,
)
from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
    ProviderCallCredentials,
)


def _parse_quality_rating(text: str) -> tuple[float, Optional[str]]:
    """Read an evidence-based rating while retaining legacy numeric responses."""
    rating = json.loads(text.strip())
    rationale = None
    if isinstance(rating, dict):
        rationale = rating["explanation"]
        if not isinstance(rationale, str) or not rationale.strip():
            raise ValueError("A structured rating requires an explanation")
        rationale = rationale.strip()
        rating = rating["score"]
    if isinstance(rating, bool):
        raise ValueError("A rating must be numeric")
    raw_score = float(rating)
    if not math.isfinite(raw_score) or not 1 <= raw_score <= 5:
        raise ValueError("A rating must be finite and between 1 and 5")
    return raw_score, rationale


async def _run_bounded_quality_analyze(*args: Any, **kwargs: Any) -> Any:
    """Run a sync quality adapter inside the breaker's single deadline."""
    return await await_bounded_sync_call(
        partial(analyze, *args, **{**kwargs, "llm_surface": "internal.eval_judge"}),  # judge: exempt (owner 2026-11-26)
        pool=SYNC_ADAPTER_CALL_POOL,
        exhaustion_message="Response quality provider capacity is exhausted",
    )


class ResponseQualityEvaluator:
    """Evaluator for response quality assessment"""

    async def evaluate(
        self,
        prompt: str,
        response: str,
        expected_format: Optional[str] = None,
        custom_criteria: Optional[dict[str, str]] = None,
        api_name: str = "openai",
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        app_config: Optional[dict[str, Any]] = None,
        credentials_resolved: bool = False,
        provider_credentials: ProviderCallCredentials | None = None,
    ) -> dict[str, Any]:
        """
        Evaluate the quality of a generated response.

        Args:
            prompt: Original prompt
            response: Generated response
            expected_format: Expected response format/structure
            custom_criteria: Additional evaluation criteria
            api_name: LLM API to use
            app_config: Provider configuration captured with the API key
            credentials_resolved: Whether the key/config snapshot is authoritative

        Returns:
            Evaluation results with metrics and suggestions
        """
        checks = list(quality_checks(prompt, response, expected_format, custom_criteria))
        judge = partial(
            self._judge,
            response=response,
            api_name=api_name,
            api_key=api_key,
            model=model,
            app_config=app_config,
            credentials_resolved=credentials_resolved,
            provider_credentials=provider_credentials,
        )
        # Authenticate once before starting the bounded fan-out on the shared
        # sync adapter pool. Drain siblings before releasing credentials.
        first = await judge(checks[0])
        remaining = await await_owned_worker(
            asyncio.gather(*(judge(check) for check in checks[1:]), return_exceptions=True)
        )
        metrics = {}
        unavailable = []
        scores = []
        compliant: bool | None = True
        issues = []
        for outcome in [first, *remaining]:
            if isinstance(outcome, BaseException):
                raise outcome
            key, data = outcome
            if data is None:
                unavailable.append(key)
                if key == "format_compliance":
                    compliant = None
            elif key == "format_compliance":
                compliant = data["compliant"]
                issues = data["issues"]
            else:
                metrics[key] = data
                if not key.startswith("custom_"):
                    scores.append(data["score"])

        results = {
            "metrics": metrics,
            "overall_quality": sum(scores) / len(scores) if scores else None,
            "format_compliance": compliant,
            "issues": issues,
            "status": "unavailable" if not scores else "partial" if unavailable else "completed",
            "unavailable_metrics": unavailable,
        }
        results["improvements"] = self._generate_improvements(results) if scores else []
        return results

    async def _evaluate_relevance(
        self,
        prompt: str,
        response: str,
        api_name: str,
        api_key: Optional[str],
        model: Optional[str] = None,
        app_config: Optional[dict[str, Any]] = None,
        credentials_resolved: bool = False,
        provider_credentials: ProviderCallCredentials | None = None,
    ) -> tuple:
        """Run the first judgment alone for callers of the relevance probe."""
        return await self._judge(
            next(quality_checks(prompt, response)),
            response,
            api_name,
            api_key,
            model,
            app_config,
            credentials_resolved,
            provider_credentials,
        )

    async def _judge(
        self,
        check: QualityCheck,
        response: str,
        api_name: str,
        api_key: Optional[str],
        model: Optional[str],
        app_config: Optional[dict[str, Any]],
        credentials_resolved: bool,
        provider_credentials: ProviderCallCredentials | None,
    ) -> tuple[str, dict[str, Any] | None]:
        """Return only measured judgments. Preserve policy and capacity failures."""
        try:
            text = await llm_circuit_breaker.call_with_breaker(
                api_name,
                _run_bounded_quality_analyze,
                api_name,
                response,
                check.rubric,
                api_key,
                check.system,
                0.1,
                model_override=model,
                app_config=app_config,
                credentials_resolved=credentials_resolved,
                provider_credentials=provider_credentials,
                raise_on_error=True,
            )
            if check.key == "format_compliance":
                match = re.search(r"^\s*compliant:[ \t]*(yes|no)\b", text, re.I | re.M)
                if not match:
                    raise ValueError("Missing compliance verdict")
                compliant = match[1].lower() == "yes"
                issues = []
                if not compliant and "issues:" in text.lower():
                    details = text.lower().split("issues:", 1)[1].strip()
                    if "none" not in details:
                        issues = [issue.strip() for issue in details.split(",") if issue.strip()]
                return check.key, {"compliant": compliant, "issues": issues}
            raw_score, rationale = _parse_quality_rating(text)
            return check.key, {
                "name": check.key.removeprefix("custom_"),
                "score": normalize_likert(raw_score),
                "raw_score": raw_score,
                "rationale": rationale,
                "rubric": check.rubric,
                "explanation": check.explanation,
            }
        except (DaemonCapacityError, LLMQuotaExceededError):
            raise
        except SummaryProviderError as exc:
            if exc.code != "provider_failure":
                raise
            logger.warning("Quality provider unavailable")
        except Exception as exc:
            logger.warning("Quality judgment unavailable error_type={}", type(exc).__name__)
        return check.key, None

    def _generate_improvements(self, results: dict[str, Any]) -> list[str]:
        """Generate improvement suggestions based on evaluation results"""
        improvements = []

        metrics = results.get("metrics", {})

        # Check relevance
        if "relevance" in metrics and metrics["relevance"]["score"] < 0.7:
            improvements.append("Improve response relevance by better understanding the prompt intent")

        # Check completeness
        if "completeness" in metrics and metrics["completeness"]["score"] < 0.7:
            improvements.append("Ensure all aspects of the prompt are addressed comprehensively")

        # Check clarity
        if "clarity" in metrics and metrics["clarity"]["score"] < 0.7:
            improvements.append("Enhance clarity by using simpler language and better structure")

        # Check accuracy
        if "accuracy" in metrics and metrics["accuracy"]["score"] < 0.7:
            improvements.append("Verify factual information and reduce speculative content")

        # Check format compliance
        if results.get("format_compliance") is False:
            improvements.append("Follow the specified format requirements more closely")

        # Overall quality
        if results.get("overall_quality", 0) < 0.6:
            improvements.append("Consider regenerating the response with refined prompting")

        return improvements
