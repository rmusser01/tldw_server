"""Display estimates for Chat and Prompt Studio. Leave measured usage and accounting unchanged."""

from dataclasses import dataclass

from .llm_usage_normalizer import NormalizedLLMUsage
from .usage_tracker import compute_costs


@dataclass(frozen=True)
class CostEstimate:
    """USD amount with separate indicators for uncertain rates and input/output counts."""

    usd: float
    rate_estimated: bool
    token_split_estimated: bool


def estimate_usage_cost(provider: str, model: str, usage: NormalizedLLMUsage) -> CostEstimate:
    """Apply Usage pricing, assigning an odd token to output when only a total is available."""
    prompt, completion = usage.input_tokens, usage.output_tokens
    split_estimated = prompt == completion == 0
    if split_estimated:
        prompt = usage.total_tokens // 2
        completion = usage.total_tokens - prompt
    _, _, cost, rate_estimated = compute_costs(
        provider,
        model,
        prompt,
        completion,
        cache_read_input_tokens=usage.cache_read_input_tokens,
        cache_write_input_tokens=usage.cache_write_input_tokens,
        cache_write_1h_input_tokens=usage.cache_write_1h_input_tokens,
        speed=usage.speed,
        inference_geo=usage.inference_geo,
        service_tier=usage.service_tier,
        reported_cost_usd=usage.reported_cost_usd,
    )
    return CostEstimate(cost, rate_estimated, split_estimated)
