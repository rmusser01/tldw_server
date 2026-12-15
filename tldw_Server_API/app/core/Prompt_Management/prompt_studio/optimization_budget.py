"""Per-run usage accounting at Prompt Studio's provider execution boundaries."""

from collections.abc import Awaitable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, TypeVar

from tldw_Server_API.app.core.Usage.llm_usage_normalizer import normalize_llm_usage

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
        tokens, cost = reported_usage(provider, response)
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


def check_provider_budget() -> OptimizationTokenBudget | None:
    """Check before dispatch, after any optimizer cache lookup."""
    budget = _active_budget.get()
    if budget is not None and budget.exhausted:
        raise OptimizationBudgetExhausted
    return budget


def reported_tokens(provider: str, response: Any) -> int | None:
    """Read reported usage from supported Prompt Studio response shapes."""
    return reported_usage(provider, response)[0]


def reported_usage(provider: str, response: Any) -> tuple[int | None, float | None]:
    """Return provider-reported tokens and USD cost independently of budget estimates."""
    if isinstance(response, list) and response:
        response = response[0]
    if isinstance(response, tuple) and len(response) == 2 and type(response[1]) is int:
        return (response[1] if response[1] >= 0 else None), None
    if isinstance(response, Mapping):
        usage = response.get("usage") or response.get("usageMetadata")
        if isinstance(usage, Mapping) and usage:
            normalized = normalize_llm_usage(provider=provider, usage=usage)
            tokens = normalized.total_tokens
            # The normalizer defaults absent counts to zero even for a cost-only block.
            explicit_zero = any(
                type(usage.get(key)) is int and usage[key] == 0
                for key in ("total_tokens", "totalTokenCount", "total_token_count")
            )
            return (tokens if tokens or explicit_zero else None), normalized.reported_cost_usd
    return None, None
