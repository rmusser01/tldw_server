"""Invoke a chunking analyzer once, preserving its credential context and legacy positional contract."""

import inspect
from collections.abc import Callable
from typing import Any

LLM_USAGE_TRACKER_KEY = "_provider_usage_tracker"
LLM_USAGE_SUCCEEDED_KEY = "provider_succeeded"


def call_chunk_analyzer(
    callback: Callable[..., Any], config: dict[str, Any], args: tuple[Any, ...], *, include_default_model: bool = False
) -> str | None:
    """Pass supported model/budget settings by name and recognize legacy error results."""
    kwargs: dict[str, object] = {
        key: config[key] for key in ("app_config", "credentials_resolved", "provider_credentials") if key in config
    }
    parameters = inspect.signature(callback).parameters
    variadic = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values())
    options = {
        "model_override": config.get("model_override") or config.get("model"),
        "max_tokens": config.get("max_tokens"),
    }
    for name, value in options.items():
        parameter = parameters.get(name)
        accepts_keyword = (
            variadic
            if parameter is None
            else parameter.kind
            in (
                inspect.Parameter.KEYWORD_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.VAR_KEYWORD,
            )
        )
        send_default = name == "model_override" and (include_default_model or parameter is not None)
        if accepts_keyword and (value is not None or send_default):
            kwargs[name] = value
    if "raise_on_error" in parameters:
        kwargs["raise_on_error"] = True
    result = callback(*args, **kwargs)
    if isinstance(result, tuple) and result:
        result = result[0]
    if not isinstance(result, str) or not result.strip() or result.lstrip().casefold().startswith("error:"):
        return None
    return result
