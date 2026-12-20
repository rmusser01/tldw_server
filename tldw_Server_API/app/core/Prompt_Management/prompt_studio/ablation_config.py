"""Strict, secret-free provider settings for a saved-version comparison."""

import math

from ..optimization_model_config import normalize_optimization_model_config


def effective_model_config(value: object) -> dict:
    """Validate the narrow v1 wire contract before normalizing the provider identity."""
    if not isinstance(value, dict) or value.keys() - {"provider", "model", "parameters"}:
        raise ValueError("Unsupported ablation model setting")
    params = value.get("parameters", {})
    if not isinstance(params, dict) or params.keys() - {"temperature", "max_tokens", "timeout_seconds"}:
        raise ValueError("Unsupported ablation model parameter")
    params = {"temperature": 0.7, "max_tokens": 1000, **params}
    temperature = params["temperature"]
    if type(temperature) not in (float, int) or not 0 <= temperature <= 2:
        raise ValueError("temperature must be between 0 and 2")
    params["temperature"] = float(temperature) if temperature else 0.0
    tokens = params["max_tokens"]
    if type(tokens) is not int or not 1 <= tokens <= 100000:
        raise ValueError("max_tokens must be a positive integer within Studio limits")
    if "timeout_seconds" in params:
        seconds = params["timeout_seconds"]
        if type(seconds) not in (float, int) or not 0 < seconds <= 3600 or not math.isfinite(seconds):
            raise ValueError("timeout_seconds must be positive and within Studio limits")
        params["timeout_seconds"] = float(seconds)
    return normalize_optimization_model_config(
        {**value, "parameters": params}, allow_default=False, reject_sensitive=True
    )
