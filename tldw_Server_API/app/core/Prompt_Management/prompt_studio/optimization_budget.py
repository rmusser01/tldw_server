"""Per-run usage accounting at Prompt Studio's provider execution boundaries."""

from collections.abc import Awaitable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, TypeVar

from tldw_Server_API.app.core.Usage.llm_usage_normalizer import (
    NormalizedLLMUsage,
    normalize_llm_usage,
    usage_with_service_tier,
)

_Result = TypeVar("_Result")


class OptimizationBudgetExhausted(Exception):
    """The next provider call would start after the run has spent its budget."""


@dataclass
class OptimizationTokenBudget:
    """Track serial provider calls, allowing the final response to exceed the limit."""

    limit: int
    spent: int = 0
    responses: int = 0
    total_tokens: int | None = 0
    total_cost: float | None = 0.0

    @property
    def exhausted(self) -> bool:
        return self.limit > 0 and self.spent >= self.limit

    def record_response(self, provider: str, response: Any) -> None:
        """Charge reported usage before response validation or content filtering."""
        tokens, cost = measured_totals(provider, response)
        self.spent += tokens or 0
        # Keep the budget's estimates out of reported totals. A partial sum
        # cannot stand in for a missing measurement.
        self.responses += 1
        if self.total_tokens is not None:
            self.total_tokens = self.total_tokens + tokens if tokens is not None else None
        if self.total_cost is not None:
            self.total_cost = self.total_cost + cost if cost is not None else None

    def estimate_unreported(self, tokens: int | None, text: str) -> None:
        """Use the existing completion-length estimate only if the provider omitted usage."""
        if tokens is None:
            self.spent += int(len(text.split()) * 1.3)

    async def run(self, work: Awaitable[_Result]) -> _Result:
        """Share this meter with nested async work for this search only."""
        token = _active_budget.set(self)
        try:
            return await work
        finally:
            _active_budget.reset(token)


_active_budget: ContextVar[OptimizationTokenBudget | None] = ContextVar("optimization_token_budget", default=None)


def measured_totals(provider: str, response: Any) -> tuple[int | None, float | None]:
    """Keep reported USD independent of whether the provider sent token counts."""
    if isinstance(response, list) and response:
        response = response[0]
    if isinstance(response, tuple) and len(response) == 2 and type(response[1]) is int and response[1] < 0:
        return None, None
    measured = reported_usage(provider, response)
    if measured is not None:
        return measured.total_tokens, measured.reported_cost_usd
    # OpenRouter can return a bill without token counters.
    if isinstance(response, Mapping) and "openrouter" in provider.lower():
        usage = usage_with_service_tier(response) or response.get("usageMetadata")
        if isinstance(usage, Mapping) and usage:
            return None, normalize_llm_usage(provider=provider, usage=usage).reported_cost_usd
    return None, None


def check_provider_budget() -> OptimizationTokenBudget | None:
    """Check before dispatch, after any optimizer cache lookup."""
    budget = _active_budget.get()
    if budget is not None and budget.exhausted:
        raise OptimizationBudgetExhausted
    return budget


def reported_usage(provider: str, response: Any) -> NormalizedLLMUsage | None:
    """Read provider counts and pricing details without estimating missing measurements."""
    if isinstance(response, list) and response:
        response = response[0]
    if isinstance(response, tuple) and len(response) == 2 and type(response[1]) is int:
        return NormalizedLLMUsage(total_tokens=max(0, response[1]), estimate_source="provider_usage")
    if isinstance(response, Mapping):
        usage = usage_with_service_tier(response) or response.get("usageMetadata")
        if isinstance(usage, Mapping) and usage:
            normalized = normalize_llm_usage(provider=provider, usage=usage)
            if normalized.total_tokens:
                return normalized
            # The normalizer defaults absent and invalid counters to zero for arithmetic.
            # Persist zero only if the provider actually sent a zero counter.
            for key in (
                "total_tokens",
                "totalTokenCount",
                "total_token_count",
                "prompt_tokens",
                "input_tokens",
                "promptTokenCount",
                "prompt_token_count",
                "completion_tokens",
                "output_tokens",
                "candidatesTokenCount",
                "candidates_token_count",
            ):
                value = usage.get(key)
                if not isinstance(value, bool) and value in (0, "0"):
                    return normalized
    return None


def reported_tokens(provider: str, response: Any) -> int | None:
    """Return the provider total, including an explicit zero."""
    usage = reported_usage(provider, response)
    return usage.total_tokens if usage is not None else None
